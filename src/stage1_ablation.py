"""Dual-View TAES ablation for Stage 1 HVAC physics features and leak-free Q2-Q3 household priors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, scores
    from compare_viewa_splits import TAES_CFG
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from fe_v3_experiment import fit_predict_lgbm_v3
    from hvac_stage1_features import (
        build_hvac_physics_groups,
        build_leakfree_hh_priors,
        build_v2_nodoy_base,
    )
except ImportError:
    from src.baseline import ROOT, TARGETS, scores
    from src.compare_viewa_splits import TAES_CFG
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.fe_v3_experiment import fit_predict_lgbm_v3
    from src.hvac_stage1_features import (
        build_hvac_physics_groups,
        build_leakfree_hh_priors,
        build_v2_nodoy_base,
    )


LOCKED_BASE_VA = {
    "indoor_temperature": 0.90616,
    "cooling_energy": 0.57124,
    "heating_energy": 2.39086,
    "fan_energy": 3.09851,
    "weighted_mae": 1.57458,
}
LOCKED_BASE_VC = {
    "indoor_temperature": 1.00206,
    "cooling_energy": 3.13243,
    "heating_energy": 0.08750,
    "fan_energy": 3.66756,
    "weighted_mae": 1.77832,
}

EXOG_GROUPS = ["G_rc_deg", "G_solar_dtr", "G_smart_rec", "G_psychro", "G_balance"]
PRIOR_GROUPS = ["P_fan_equip", "P_thermal_load"]

PRESET_VARIANTS: dict[str, list[str]] = {
    "base_v2": [],
    "plus_rc_deg": ["G_rc_deg"],
    "plus_solar_dtr": ["G_solar_dtr"],
    "plus_smart_rec": ["G_smart_rec"],
    "plus_psychro": ["G_psychro"],
    "plus_balance": ["G_balance"],
    "plus_all_exog": EXOG_GROUPS,
    "plus_priors_fan": ["P_fan_equip"],
    "plus_priors_thermal": ["P_thermal_load"],
    "plus_all_priors": PRIOR_GROUPS,
    "plus_all_combined": EXOG_GROUPS + PRIOR_GROUPS,
}


def compute_audit_b_test_gap(
    test_df: pd.DataFrame,
    pred_test: pd.DataFrame,
    has_q1_hhs: set[int],
    region_map: dict[int, int],
) -> dict:
    """Measure Test Q4 Q1-66 vs non-Q1-134 predicted means overall and in matched 30-50F band."""
    t_eval = pd.DataFrame(
        {
            "household_id": test_df["household_id"].to_numpy(dtype=int),
            "out_temp": test_df["Outdoor_Temperature"].to_numpy(dtype=np.float64),
            "region": test_df["household_id"].map(region_map).to_numpy(dtype=int),
            "has_q1": test_df["household_id"].isin(has_q1_hhs).to_numpy(dtype=bool),
        },
        index=test_df.index,
    )
    for tgt in TARGETS:
        t_eval[tgt] = pred_test[tgt].to_numpy(dtype=np.float64)

    def _pair_summary(sub: pd.DataFrame) -> dict:
        q1 = sub[sub["has_q1"]]
        no = sub[~sub["has_q1"]]
        out = {
            "n_q1": int(len(q1)),
            "n_nonq1": int(len(no)),
            "out_temp_q1": round(float(q1["out_temp"].mean()), 3) if len(q1) else None,
            "out_temp_nonq1": round(float(no["out_temp"].mean()), 3) if len(no) else None,
        }
        for tgt in TARGETS:
            m1 = float(q1[tgt].mean()) if len(q1) else float("nan")
            m0 = float(no[tgt].mean()) if len(no) else float("nan")
            pct = float(100.0 * (m0 - m1) / max(1e-6, m1)) if len(q1) and len(no) else float("nan")
            out[tgt] = {"q1": round(m1, 4), "nonq1": round(m0, 4), "pct_diff": round(pct, 2)}
        return out

    band3050 = t_eval[(t_eval["out_temp"] >= 30.0) & (t_eval["out_temp"] < 50.0)]
    per_region_3050 = {}
    for reg in [2, 3, 4, 5, 6, 8]:
        r_sub = band3050[band3050["region"] == reg]
        if len(r_sub):
            per_region_3050[f"R{reg}"] = _pair_summary(r_sub)

    return {
        "overall_q4": _pair_summary(t_eval),
        "band_30_50f": _pair_summary(band3050),
        "band_30_50f_by_region": per_region_3050,
    }


def eval_variant_on_split(
    variant_name: str,
    view_name: str,
    split_spec: dict,
    x_train_full: pd.DataFrame,
    train: pd.DataFrame,
    target_cols_map: dict[str, list[str]],
    colsample: float,
    n_jobs: int,
    x_test_full: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame | None]:
    """Evaluate a variant across all folds of split_spec using locked TAES and colsample/subsample=0.8."""
    t0 = time.time()
    eval_idx = split_spec["eval_idx"]
    oof = pd.DataFrame(index=eval_idx, columns=TARGETS, dtype=float)
    fold_scores: list[float] = []
    fold_target_maes: dict[str, list[float]] = {t: [] for t in TARGETS}
    fold_best_iters: dict[str, list[int]] = {t: [] for t in TARGETS}
    fold_test_preds: list[pd.DataFrame] = []
    collect_test = x_test_full is not None and test is not None

    # Check if all 4 targets share the same feature list -> single call per fold!
    same_cols = len({tuple(cols) for cols in target_cols_map.values()}) == 1
    common_cols = target_cols_map[TARGETS[0]]

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        if same_cols:
            pred, test_pred, best_iters = fit_predict_lgbm_v3(
                x_train_full.loc[fit_idx, common_cols],
                train.loc[fit_idx],
                x_train_full.loc[val_idx, common_cols],
                n_jobs=n_jobs,
                target_cfg=TAES_CFG,
                y_val=train.loc[val_idx],
                x_test=x_test_full[common_cols] if collect_test else None,
                colsample_bytree=colsample,
                subsample=0.8,
                subsample_freq=1,
            )
        else:
            val_out = {}
            test_out = {} if collect_test else None
            best_iters = {}
            for tgt in TARGETS:
                cols_t = target_cols_map[tgt]
                max_iter, es_rounds = TAES_CFG[tgt]
                y_fit = train.loc[fit_idx, tgt]
                m_fit = y_fit.notna()
                model = lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=max_iter,
                    learning_rate=0.05,
                    num_leaves=31,
                    force_col_wise=True,
                    colsample_bytree=colsample,
                    subsample=0.8,
                    subsample_freq=1,
                    verbosity=-1,
                    n_jobs=n_jobs,
                    random_state=42,
                )
                if es_rounds > 0:
                    y_val_s = train.loc[val_idx, tgt]
                    m_val = y_val_s.notna()
                    model.fit(
                        x_train_full.loc[y_fit.index[m_fit], cols_t],
                        y_fit.loc[m_fit],
                        eval_set=[(x_train_full.loc[y_val_s.index[m_val], cols_t], y_val_s.loc[m_val])],
                        eval_metric="l1",
                        callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
                    )
                    best_iters[tgt] = int(model.best_iteration_ or max_iter)
                else:
                    model.fit(x_train_full.loc[y_fit.index[m_fit], cols_t], y_fit.loc[m_fit])
                    best_iters[tgt] = int(max_iter)
                p = model.predict(x_train_full.loc[val_idx, cols_t])
                val_out[tgt] = p if tgt == TARGETS[0] else np.maximum(p, 0.0)
                if collect_test:
                    assert x_test_full is not None
                    tp = model.predict(x_test_full[cols_t])
                    test_out[tgt] = tp if tgt == TARGETS[0] else np.maximum(tp, 0.0)
            pred = pd.DataFrame(val_out, index=val_idx)
            test_pred = pd.DataFrame(test_out, index=x_test_full.index) if collect_test else None

        oof.loc[val_idx, TARGETS] = pred[TARGETS]
        f_score = scores(train.loc[val_idx], pred)
        fold_scores.append(f_score["weighted_mae"])
        for t in TARGETS:
            fold_target_maes[t].append(f_score[t])
            fold_best_iters[t].append(best_iters[t])
        if collect_test:
            assert test_pred is not None and test is not None
            tp_df = test_pred.copy()
            tp_df.index = test.index
            fold_test_preds.append(tp_df)
        print(
            f"  [{variant_name} | {view_name}] fold {f['fold']} -> "
            f"w={f_score['weighted_mae']:.5f}, iters={best_iters}",
            flush=True,
        )

    elapsed = time.time() - t0
    overall = scores(train.loc[eval_idx], oof)
    f_arr = np.asarray(fold_scores, dtype=np.float64)
    ref = LOCKED_BASE_VA if view_name == "region_load_viewA" else LOCKED_BASE_VC
    deltas = {k: round(float(overall[k]) - ref[k], 5) for k in TARGETS + ["weighted_mae"]}

    metrics = {
        "view": view_name,
        "elapsed_sec": round(elapsed, 2),
        "n_features": {t: len(target_cols_map[t]) for t in TARGETS},
        "pooled": {k: round(float(v), 5) for k, v in overall.items()},
        "delta_vs_locked_v2": deltas,
        "fold_weighted_maes": [round(float(v), 5) for v in fold_scores],
        "fold_std_ddof0": round(float(f_arr.std(ddof=0)), 5),
        "best_iters": {
            t: {
                "per_fold": fold_best_iters[t],
                "mean": round(float(np.mean(fold_best_iters[t])), 2),
            }
            for t in TARGETS
        },
    }

    agg_test_df: pd.DataFrame | None = None
    if collect_test:
        agg_test_df = sum(fold_test_preds) / len(fold_test_preds)
        for col in TARGETS[1:]:
            agg_test_df[col] = np.maximum(agg_test_df[col], 0.0)

    return metrics, agg_test_df


def _parse_custom_specs(custom_args: list[str], all_groups: dict[str, list[str]], base_cols: list[str]) -> dict[str, dict[str, list[str]]]:
    """Parse --custom-groups specs of form name:g1+g2 OR name::target=g1+g2;target2=..."""
    specs: dict[str, dict[str, list[str]]] = {}
    for raw in custom_args:
        if "::" in raw:
            name, route_str = raw.split("::", 1)
            tmap: dict[str, list[str]] = {t: list(base_cols) for t in TARGETS}
            for item in route_str.split(";"):
                if not item.strip():
                    continue
                tgt, grp_str = item.split("=", 1)
                cols = list(base_cols)
                if grp_str.strip() and grp_str.strip() != "none":
                    for g in grp_str.split("+"):
                        cols.extend(all_groups[g.strip()])
                tmap[tgt.strip()] = cols
            specs[name.strip()] = tmap
        else:
            name, grp_str = raw.split(":", 1)
            cols = list(base_cols)
            if grp_str.strip() and grp_str.strip() != "none":
                for g in grp_str.split("+"):
                    cols.extend(all_groups[g.strip()])
            specs[name.strip()] = {t: cols for t in TARGETS}
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=str, default="base_v2")
    parser.add_argument("--custom-groups", nargs="*", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--colsample", type=float, default=0.8)
    parser.add_argument("--check-test-gap", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=72)
    args = parser.parse_args()

    t_init = time.time()
    print("Loading train.csv and test.csv...", flush=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    combined = pd.concat([train, test], ignore_index=True)

    print("Building locked v2_nodoy base (62 cols) and HVAC physics groups (35 cols)...", flush=True)
    x_base_comb, base_cols = build_v2_nodoy_base(combined)
    x_phys_comb, exog_groups = build_hvac_physics_groups(combined, x_base_comb)

    print("Building strictly leak-free LOMO Q2-Q3 household priors (view_a, view_c, test_q4)...", flush=True)
    pr_va_df, prior_groups = build_leakfree_hh_priors(train, train, mode="view_a")
    pr_vc_df, _ = build_leakfree_hh_priors(train, train, mode="view_c")
    pr_te_df, _ = build_leakfree_hh_priors(train, test, mode="test_q4")

    all_groups = {**exog_groups, **prior_groups}
    print(
        f"Feature counts | base={len(base_cols)} | exog={ {k: len(v) for k, v in exog_groups.items()} } "
        f"| priors={ {k: len(v) for k, v in prior_groups.items()} } | init={time.time() - t_init:.1f}s",
        flush=True,
    )

    # Assemble clean full feature matrices (keeping exact aligned indices)
    test_comb_idx = combined.index[len(train) :]
    x_tr_va = pd.concat([x_base_comb.loc[train.index], x_phys_comb.loc[train.index], pr_va_df], axis=1)
    x_tr_vc = pd.concat([x_base_comb.loc[train.index], x_phys_comb.loc[train.index], pr_vc_df], axis=1)
    x_te_q4 = pd.concat(
        [
            x_base_comb.loc[test_comb_idx].reset_index(drop=True),
            x_phys_comb.loc[test_comb_idx].reset_index(drop=True),
            pr_te_df.reset_index(drop=True),
        ],
        axis=1,
    )
    x_te_q4.index = test.index

    assert x_tr_va.shape == (len(train), 115), f"Unexpected x_tr_va shape {x_tr_va.shape}"
    assert x_tr_vc.shape == (len(train), 115), f"Unexpected x_tr_vc shape {x_tr_vc.shape}"
    assert x_te_q4.shape == (len(test), 115), f"Unexpected x_te_q4 shape {x_te_q4.shape}"

    if args.verify_only:
        assert len(base_cols) == 62
        assert sum(len(v) for v in exog_groups.values()) == 35
        assert sum(len(v) for v in prior_groups.values()) == 18
        print("Verification checks PASSED cleanly (including 115-col matrix alignment).", flush=True)
        return

    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vc_split = build_splits(train)["sep_forward"]

    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())

    # Resolve variants to run
    variant_specs: dict[str, dict[str, list[str]]] = {}
    for v_name in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if v_name == "NONE":
            continue
        if v_name not in PRESET_VARIANTS:
            raise ValueError(f"Unknown preset variant: {v_name}")
        cols = list(base_cols)
        for g in PRESET_VARIANTS[v_name]:
            cols.extend(all_groups[g])
        variant_specs[v_name] = {t: cols for t in TARGETS}

    if args.custom_groups:
        variant_specs.update(_parse_custom_specs(args.custom_groups, all_groups, base_cols))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for v_name, t_cols_map in variant_specs.items():
        print(f"\n=== Running Variant: {v_name} (colsample={args.colsample}) ===", flush=True)
        m_va, test_pred = eval_variant_on_split(
            variant_name=v_name,
            view_name="region_load_viewA",
            split_spec=va_split,
            x_train_full=x_tr_va,
            train=train,
            target_cols_map=t_cols_map,
            colsample=args.colsample,
            n_jobs=args.n_jobs,
            x_test_full=x_te_q4 if args.check_test_gap else None,
            test=test if args.check_test_gap else None,
        )
        m_vc, _ = eval_variant_on_split(
            variant_name=v_name,
            view_name="sep_forward",
            split_spec=vc_split,
            x_train_full=x_tr_vc,
            train=train,
            target_cols_map=t_cols_map,
            colsample=args.colsample,
            n_jobs=args.n_jobs,
        )
        out_obj = {
            "variant": v_name,
            "colsample_bytree": args.colsample,
            "target_cols": t_cols_map,
            "region_load_viewA": m_va,
            "sep_forward": m_vc,
        }
        if args.check_test_gap and test_pred is not None:
            out_obj["audit_b_test_gap"] = compute_audit_b_test_gap(test, test_pred, has_q1_hhs, region_map)

        out_path = args.out_dir / f"{v_name}.json"
        out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False))
        print(
            f"[DONE {v_name}] VA wMAE={m_va['pooled']['weighted_mae']:.5f} ({m_va['delta_vs_locked_v2']['weighted_mae']:+.5f}) "
            f"| VC wMAE={m_vc['pooled']['weighted_mae']:.5f} ({m_vc['delta_vs_locked_v2']['weighted_mae']:+.5f}) -> {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
