"""FE v3 ablation (raw & regularized) and TAES submission on region_load_viewA + View C."""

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
    from compare_viewa_splits import (
        FIXED_300_CFG,
        TAES_CFG,
        build_and_validate_submission,
        compare_predictions,
    )
    from cv_eval import build_splits
    from cv_stratified import (
        build_stratified_view_a_folds,
        compute_climate_regions,
        compute_climate_space,
        impute_outdoor_weather,
    )
    from fe_v2_experiment import build_v2_features
except ImportError:
    from src.baseline import ROOT, TARGETS, scores
    from src.compare_viewa_splits import (
        FIXED_300_CFG,
        TAES_CFG,
        build_and_validate_submission,
        compare_predictions,
    )
    from src.cv_eval import build_splits
    from src.cv_stratified import (
        build_stratified_view_a_folds,
        compute_climate_regions,
        compute_climate_space,
        impute_outdoor_weather,
    )
    from src.fe_v2_experiment import build_v2_features


ABLATION_RECIPES = [
    ("v2_base", {"impute": False, "climate": False, "hhprof": "combined", "keep_doy": True}),
    ("v2_imp", {"impute": True, "climate": False, "hhprof": "combined", "keep_doy": True}),
    ("v2_imp_climate", {"impute": True, "climate": True, "hhprof": "combined", "keep_doy": True}),
    ("v2_imp_no_hhprof", {"impute": True, "climate": False, "hhprof": "none", "keep_doy": True}),
    ("v2_imp_q4_hhprof", {"impute": True, "climate": False, "hhprof": "q4", "keep_doy": True}),
    ("v2_imp_no_doy", {"impute": True, "climate": False, "hhprof": "combined", "keep_doy": False}),
]

ABLATION_REG_RECIPES = [
    ("v2_base_reg", {"impute": False, "climate": False, "hhprof": "combined", "keep_doy": True}),
    ("v2_imp_reg", {"impute": True, "climate": False, "hhprof": "combined", "keep_doy": True}),
    ("v2_raw_q4_reg", {"impute": False, "climate": False, "hhprof": "q4", "keep_doy": True}),
    ("v2_imp_q4_reg", {"impute": True, "climate": False, "hhprof": "q4", "keep_doy": True}),
    ("v2_raw_climate_q4_reg", {"impute": False, "climate": True, "hhprof": "q4", "keep_doy": True}),
    ("v2_raw_no_hhprof_reg", {"impute": False, "climate": False, "hhprof": "none", "keep_doy": True}),
]


def _build_q4_hh_profile(combined_df: pd.DataFrame, train_len: int) -> pd.DataFrame:
    """Compute debiased household profile strictly on shared-window Q4 test rows."""
    test_slice = combined_df.iloc[train_len:]
    deadband_q4 = test_slice["Indoor_CoolSetpoint"] - test_slice["Indoor_HeatSetpoint"]
    hh_stats = (
        pd.DataFrame(
            {
                "household_id": test_slice["household_id"],
                "cool_sp": test_slice["Indoor_CoolSetpoint"],
                "heat_sp": test_slice["Indoor_HeatSetpoint"],
                "deadband": deadband_q4,
                "outdoor": test_slice["Outdoor_Temperature"],
            },
            index=test_slice.index,
        )
        .groupby("household_id")
        .agg(
            hh_q4_cool_sp_mean=("cool_sp", "mean"),
            hh_q4_heat_sp_mean=("heat_sp", "mean"),
            hh_q4_deadband_med=("deadband", "median"),
            hh_q4_cool_sp_std=("cool_sp", "std"),
            hh_q4_heat_sp_std=("heat_sp", "std"),
            hh_q4_outdoor_mean=("outdoor", "mean"),
        )
    )
    out = pd.DataFrame(index=combined_df.index)
    hh_s = combined_df["household_id"]
    for col in hh_stats.columns:
        out[col] = hh_s.map(hh_stats[col]).astype(np.float32)
    out["cool_sp_rel_hh_q4"] = (
        combined_df["Indoor_CoolSetpoint"] - out["hh_q4_cool_sp_mean"]
    ).astype(np.float32)
    out["heat_sp_rel_hh_q4"] = (
        combined_df["Indoor_HeatSetpoint"] - out["hh_q4_heat_sp_mean"]
    ).astype(np.float32)
    out["outdoor_rel_hh_q4"] = (
        combined_df["Outdoor_Temperature"] - out["hh_q4_outdoor_mean"]
    ).astype(np.float32)
    return out


def build_v3_feature_store(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Build raw and imputed v2 bases plus climate-space and raw/imputed Q4 profile tables."""
    train_len = len(train)
    combined_raw = pd.concat([train, test], ignore_index=True)
    x_raw, v2_variants = build_v2_features(combined_raw)

    combined_imp, imp_stats = impute_outdoor_weather(combined_raw, test, train_len=train_len)
    x_imp, _ = build_v2_features(combined_imp)

    climate_space = compute_climate_space(test)
    climate_df = pd.DataFrame(index=combined_raw.index)
    reg_vals = combined_raw["household_id"].map(climate_space["region_id"]).astype(int)
    climate_df["region_id"] = pd.Categorical(
        reg_vals, categories=sorted(climate_space["region_id"].unique().tolist())
    )
    climate_df["mds_1"] = combined_raw["household_id"].map(climate_space["mds_1"]).astype(np.float32)
    climate_df["mds_2"] = combined_raw["household_id"].map(climate_space["mds_2"]).astype(np.float32)

    q4_hh_prof_raw = _build_q4_hh_profile(combined_raw, train_len=train_len)
    q4_hh_prof_imp = _build_q4_hh_profile(combined_imp, train_len=train_len)

    v2_all_cols = list(v2_variants["all_v2"])
    hh_prof_cols = [
        c
        for c in v2_all_cols
        if c not in v2_variants["plus_inertia"] and c not in v2_variants["plus_sp_dyn"]
    ]
    assert len(hh_prof_cols) == 9, f"Expected 9 hh_prof cols, got {len(hh_prof_cols)}"
    no_hh_prof_cols = [c for c in v2_all_cols if c not in hh_prof_cols]
    assert len(no_hh_prof_cols) == 54, f"Expected 54 no_hh_prof cols, got {len(no_hh_prof_cols)}"

    return {
        "train_idx": train.index,
        "test_idx": combined_raw.index[train_len:],
        "x_raw": x_raw,
        "x_imp": x_imp,
        "climate_df": climate_df,
        "q4_hh_prof_raw": q4_hh_prof_raw,
        "q4_hh_prof_imp": q4_hh_prof_imp,
        "imp_stats": imp_stats,
        "v2_all_cols": v2_all_cols,
        "no_hh_prof_cols": no_hh_prof_cols,
        "climate_cols": ["region_id", "mds_1", "mds_2"],
        "q4_hh_prof_cols": list(q4_hh_prof_raw.columns),
    }


def assemble_recipe(
    store: dict,
    impute: bool,
    climate: bool,
    hhprof: str,
    keep_doy: bool,
    drop: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Select and slice (x_train, x_test, cols) for a given FE v3 configuration."""
    base_df = store["x_imp"] if impute else store["x_raw"]

    if hhprof == "combined":
        base_cols = list(store["v2_all_cols"])
        extra_parts: list[pd.DataFrame] = []
        extra_cols: list[str] = []
    elif hhprof == "none":
        base_cols = list(store["no_hh_prof_cols"])
        extra_parts = []
        extra_cols = []
    elif hhprof == "q4":
        base_cols = list(store["no_hh_prof_cols"])
        q4_df = store["q4_hh_prof_imp"] if impute else store["q4_hh_prof_raw"]
        extra_parts = [q4_df]
        extra_cols = list(store["q4_hh_prof_cols"])
    else:
        raise ValueError(f"Unsupported hhprof mode: {hhprof}")

    if not keep_doy:
        base_cols = [c for c in base_cols if c != "dayofyear"]
    missing = [c for c in drop if c not in base_cols]
    if missing:
        raise ValueError(f"--drop columns not in feature set: {missing}")
    base_cols = [c for c in base_cols if c not in drop]

    if climate:
        extra_parts.append(store["climate_df"])
        extra_cols.extend(store["climate_cols"])

    cols = base_cols + extra_cols
    if extra_parts:
        x_full = pd.concat([base_df[base_cols]] + extra_parts, axis=1)
    else:
        x_full = base_df[base_cols]

    x_train = x_full.loc[store["train_idx"], cols]
    x_test = x_full.loc[store["test_idx"], cols]
    return x_train, x_test, cols


def fit_predict_lgbm_v3(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
    x_val: pd.DataFrame,
    n_jobs: int,
    target_cfg: dict[str, tuple[int, int]],
    y_val: pd.DataFrame | None = None,
    x_test: pd.DataFrame | None = None,
    colsample_bytree: float = 1.0,
    subsample: float = 1.0,
    subsample_freq: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, int]]:
    """Train L1 LightGBM per target with optional colsample/bagging regularization."""
    val_out = {}
    test_out = {} if x_test is not None else None
    best_iters: dict[str, int] = {}

    for target in TARGETS:
        max_iter, es_rounds = target_cfg[target]
        mask = y_train[target].notna()
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=max_iter,
            learning_rate=0.05,
            num_leaves=31,
            force_col_wise=True,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        if es_rounds > 0 and y_val is not None:
            val_mask = y_val[target].notna()
            model.fit(
                x_train.loc[mask],
                y_train.loc[mask, target],
                eval_set=[(x_val.loc[val_mask], y_val.loc[val_mask, target])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            best_iters[target] = int(model.best_iteration_ or max_iter)
        else:
            model.fit(x_train.loc[mask], y_train.loc[mask, target])
            best_iters[target] = int(max_iter)

        pred = model.predict(x_val)
        val_out[target] = pred if target == TARGETS[0] else np.maximum(pred, 0.0)
        if x_test is not None:
            tp = model.predict(x_test)
            test_out[target] = tp if target == TARGETS[0] else np.maximum(tp, 0.0)

    val_df = pd.DataFrame(val_out, index=x_val.index)
    test_df = pd.DataFrame(test_out, index=x_test.index) if x_test is not None else None
    return val_df, test_df, best_iters


def evaluate_split_mode_v3(
    scheme_name: str,
    mode_name: str,
    split_spec: dict,
    target_cfg: dict[str, tuple[int, int]],
    x_train: pd.DataFrame,
    train: pd.DataFrame,
    n_jobs: int,
    colsample_bytree: float = 1.0,
    subsample: float = 1.0,
    subsample_freq: int = 0,
    x_test: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame | None]:
    """Run CV evaluation for a recipe using fit_predict_lgbm_v3."""
    t0 = time.time()
    eval_idx = split_spec["eval_idx"]
    oof = pd.DataFrame(index=eval_idx, columns=TARGETS, dtype=float)
    fold_scores: list[float] = []
    fold_target_maes: dict[str, list[float]] = {t: [] for t in TARGETS}
    fold_best_iters: dict[str, list[int]] = {t: [] for t in TARGETS}
    fold_test_preds: list[pd.DataFrame] = []
    collect_test = x_test is not None and test is not None

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        use_es = any(es > 0 for _, es in target_cfg.values())
        pred, test_pred, best_iters = fit_predict_lgbm_v3(
            x_train.loc[fit_idx],
            train.loc[fit_idx],
            x_train.loc[val_idx],
            n_jobs=n_jobs,
            target_cfg=target_cfg,
            y_val=train.loc[val_idx] if use_es else None,
            x_test=x_test if collect_test else None,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
        )
        oof.loc[val_idx, TARGETS] = pred[TARGETS]
        f_score = scores(train.loc[val_idx], pred)
        fold_scores.append(f_score["weighted_mae"])
        for t in TARGETS:
            fold_target_maes[t].append(f_score[t])
            fold_best_iters[t].append(best_iters[t])
        if collect_test:
            assert test_pred is not None
            tp = test_pred.copy()
            tp.index = test.index
            fold_test_preds.append(tp)
        print(
            f"  [{scheme_name} | {mode_name}] fold {f['fold']} -> "
            f"weighted={f_score['weighted_mae']:.5f}, best_iters={best_iters}",
            flush=True,
        )

    elapsed = time.time() - t0
    overall = scores(train.loc[eval_idx], oof)
    f_arr = np.asarray(fold_scores, dtype=np.float64)
    iter_stats = {}
    for t in TARGETS:
        it_arr = np.asarray(fold_best_iters[t], dtype=np.float64)
        iter_stats[t] = {
            "per_fold": fold_best_iters[t],
            "mean": round(float(it_arr.mean()), 2),
            "std_ddof0": round(float(it_arr.std(ddof=0)), 2),
            "min": int(it_arr.min()),
            "max": int(it_arr.max()),
        }

    metrics = {
        "scheme": scheme_name,
        "mode": mode_name,
        "elapsed_sec": round(elapsed, 2),
        "pooled": {k: round(float(v), 5) for k, v in overall.items()},
        "fold_weighted_maes": [round(float(v), 5) for v in fold_scores],
        "fold_mean": round(float(f_arr.mean()), 5),
        "fold_std_ddof0": round(float(f_arr.std(ddof=0)), 5),
        "fold_min": round(float(f_arr.min()), 5),
        "fold_max": round(float(f_arr.max()), 5),
        "fold_range": round(float(f_arr.max() - f_arr.min()), 5),
        "fold_target_maes": {
            t: [round(float(v), 5) for v in fold_target_maes[t]] for t in TARGETS
        },
        "best_iters": iter_stats,
    }

    agg_test_df: pd.DataFrame | None = None
    if collect_test:
        stacked = np.stack([d[TARGETS].to_numpy() for d in fold_test_preds], axis=0)
        agg_test_df = pd.DataFrame(np.mean(stacked, axis=0), index=test.index, columns=TARGETS)
        for col in TARGETS[1:]:
            agg_test_df[col] = np.maximum(agg_test_df[col], 0.0)

    print(
        f"  => {scheme_name:22s} | {mode_name:11s} | pooled={overall['weighted_mae']:.5f} "
        f"(indoor={overall['indoor_temperature']:.5f}, cool={overall['cooling_energy']:.5f}, "
        f"heat={overall['heating_energy']:.5f}, fan={overall['fan_energy']:.5f}) | "
        f"fold_std={metrics['fold_std_ddof0']:.5f} | range={metrics['fold_range']:.5f} | {elapsed:.1f}s",
        flush=True,
    )
    return metrics, agg_test_df


def run_ablate(
    mode_name: str,
    recipes: list[tuple[str, dict]],
    store: dict,
    train: pd.DataFrame,
    splits: dict,
    n_jobs: int,
    colsample_bytree: float,
    subsample: float,
    subsample_freq: int,
    out_json: str | None = None,
) -> None:
    """Evaluate a list of FE v3 recipes on region_load_viewA + sep_forward (fixed 300 trees)."""
    t_start = time.time()
    results: list[dict] = []
    summary_rows: list[dict] = []
    base_va: float | None = None
    base_vc: float | None = None
    reg_cfg = {
        "colsample_bytree": colsample_bytree,
        "subsample": subsample,
        "subsample_freq": subsample_freq,
    }

    print("\n" + "=" * 88)
    print(f"RUNNING FE V3 {mode_name.upper()} (fixed 300 trees, n_jobs={n_jobs}, reg={reg_cfg})")
    print("=" * 88, flush=True)

    for name, cfg in recipes:
        x_train, _, cols = assemble_recipe(store, **cfg)
        print(f"\n>>> Variant: {name} ({len(cols)} features) cfg={cfg} <<<", flush=True)
        m_va, _ = evaluate_split_mode_v3(
            scheme_name=name,
            mode_name="va_fixed300",
            split_spec=splits["region_load_viewA"],
            target_cfg=FIXED_300_CFG,
            x_train=x_train,
            train=train,
            n_jobs=n_jobs,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
        )
        m_vc, _ = evaluate_split_mode_v3(
            scheme_name=name,
            mode_name="vc_fixed300",
            split_spec=splits["sep_forward"],
            target_cfg=FIXED_300_CFG,
            x_train=x_train,
            train=train,
            n_jobs=n_jobs,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
        )
        va_w = m_va["pooled"]["weighted_mae"]
        vc_w = m_vc["pooled"]["weighted_mae"]
        if base_va is None:
            base_va, base_vc = va_w, vc_w
        delta_va = round(va_w - base_va, 5)
        delta_vc = round(vc_w - base_vc, 5)

        results.append(
            {
                "variant": name,
                "n_features": len(cols),
                "recipe": cfg,
                "view_a": m_va,
                "view_c": m_vc,
                "delta_va_vs_base": delta_va,
                "delta_vc_vs_base": delta_vc,
            }
        )
        summary_rows.append(
            {
                "variant": name,
                "n_feat": len(cols),
                "va_wmae": va_w,
                "d_va": delta_va,
                "va_indoor": m_va["pooled"]["indoor_temperature"],
                "va_cool": m_va["pooled"]["cooling_energy"],
                "va_heat": m_va["pooled"]["heating_energy"],
                "va_fan": m_va["pooled"]["fan_energy"],
                "va_std": m_va["fold_std_ddof0"],
                "va_range": m_va["fold_range"],
                "vc_wmae": vc_w,
                "d_vc": delta_vc,
            }
        )

    print("\n" + "=" * 88)
    print(f"FE V3 {mode_name.upper()} SUMMARY (Main CV: region_load_viewA + Control: sep_forward)")
    print("=" * 88)
    print(pd.DataFrame(summary_rows).to_string(index=False))

    payload = {
        "mode": mode_name,
        "n_jobs": n_jobs,
        "reg_params": reg_cfg,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "imp_stats": store["imp_stats"],
        "results": results,
    }
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\nWrote ablation JSON to {out_path}")
    print("\nJSON_FE_V3_ABLATE=" + json.dumps(payload, ensure_ascii=False))


def run_submit(
    name: str,
    cfg: dict,
    store: dict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample_sub: pd.DataFrame,
    splits: dict,
    n_jobs: int,
    colsample_bytree: float,
    subsample: float,
    subsample_freq: int,
    run_fixed300: bool,
    out_json: str | None = None,
) -> None:
    """Evaluate a composed FE v3 recipe with TAES on region_load_viewA + View C and write submission."""
    t_start = time.time()
    x_train, x_test, cols = assemble_recipe(store, **cfg)
    reg_cfg = {
        "colsample_bytree": colsample_bytree,
        "subsample": subsample,
        "subsample_freq": subsample_freq,
    }
    print("\n" + "=" * 88)
    print(f"RUNNING FE V3 SUBMIT '{name}' ({len(cols)} features, n_jobs={n_jobs}, reg={reg_cfg})")
    print(f"Recipe: {cfg}")
    print("=" * 88, flush=True)

    fixed_metrics: dict | None = None
    if run_fixed300:
        f_va, _ = evaluate_split_mode_v3(
            scheme_name=name,
            mode_name="va_fixed300",
            split_spec=splits["region_load_viewA"],
            target_cfg=FIXED_300_CFG,
            x_train=x_train,
            train=train,
            n_jobs=n_jobs,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
        )
        f_vc, _ = evaluate_split_mode_v3(
            scheme_name=name,
            mode_name="vc_fixed300",
            split_spec=splits["sep_forward"],
            target_cfg=FIXED_300_CFG,
            x_train=x_train,
            train=train,
            n_jobs=n_jobs,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
        )
        fixed_metrics = {"view_a": f_va, "view_c": f_vc}

    m_va, test_pred_df = evaluate_split_mode_v3(
        scheme_name=name,
        mode_name="va_taes",
        split_spec=splits["region_load_viewA"],
        target_cfg=TAES_CFG,
        x_train=x_train,
        train=train,
        n_jobs=n_jobs,
        colsample_bytree=colsample_bytree,
        subsample=subsample,
        subsample_freq=subsample_freq,
        x_test=x_test,
        test=test,
    )
    m_vc, _ = evaluate_split_mode_v3(
        scheme_name=name,
        mode_name="vc_taes",
        split_spec=splits["sep_forward"],
        target_cfg=TAES_CFG,
        x_train=x_train,
        train=train,
        n_jobs=n_jobs,
        colsample_bytree=colsample_bytree,
        subsample=subsample,
        subsample_freq=subsample_freq,
    )

    assert test_pred_df is not None
    sub_df = build_and_validate_submission(test, test_pred_df, sample_sub)
    sub_dir = ROOT / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_path = sub_dir / f"lightgbm_{name}_region_load_5fold_taes.csv"
    sub_df.to_csv(sub_path, index=False)

    test_means = {t: round(float(sub_df[t].mean()), 5) for t in TARGETS}
    print(f"\nSaved {sub_path} ({sub_path.stat().st_size:,} bytes)", flush=True)
    print(f"Test Q4 prediction means: {test_means}", flush=True)

    test_comparisons: dict = {}
    for ref_name in [
        "lightgbm_all_v2_region_load_5fold_taes.csv",
        "lightgbm_all_v2_viewA_5fold_taes.csv",
    ]:
        ref_path = sub_dir / ref_name
        if ref_path.exists():
            ref_df = pd.read_csv(ref_path)
            diff = compare_predictions(sub_df, ref_df)
            test_comparisons[ref_name] = diff
            print(f"\n--- Difference vs submissions/{ref_name} ---")
            for t, vals in diff.items():
                print(
                    f"  {t:20s}: MAD={vals['mad']:.5f} | mean_cur={vals['mean_a']:.5f} | "
                    f"mean_ref={vals['mean_b']:.5f} | diff={vals['mean_diff']:+.5f}"
                )

    payload = {
        "mode": "submit",
        "name": name,
        "n_features": len(cols),
        "features": cols,
        "recipe": cfg,
        "reg_params": reg_cfg,
        "n_jobs": n_jobs,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "imp_stats": store["imp_stats"],
        "fixed300": fixed_metrics,
        "taes": {"view_a": m_va, "view_c": m_vc},
        "submission_path": str(sub_path),
        "submission_bytes": int(sub_path.stat().st_size),
        "test_pred_means": test_means,
        "test_comparisons": test_comparisons,
    }
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\nWrote submit JSON to {out_path}")
    print("\nJSON_FE_V3_SUBMIT=" + json.dumps(payload, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="FE v3 weather imputation, climate space & ablation.")
    parser.add_argument("--mode", choices=["ablate", "ablate_reg", "submit"], required=True)
    parser.add_argument("--n-jobs", type=int, default=36)
    parser.add_argument("--name", type=str, default="fe_v3")
    parser.add_argument("--impute", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--climate", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hhprof", choices=["combined", "q4", "none"], default="combined")
    parser.add_argument("--doy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--colsample", type=float, default=1.0)
    parser.add_argument("--subsample", type=float, default=1.0)
    parser.add_argument("--subsample-freq", type=int, default=0)
    parser.add_argument("--drop", type=str, default="", help="Comma-separated base feature columns to drop.")
    parser.add_argument("--run-fixed300", action="store_true")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    t_load = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    sample_sub = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])

    store = build_v3_feature_store(train, test)
    print(f"Built FE v3 feature store in {time.time() - t_load:.1f}s", flush=True)
    print(f"Weather imputation stats: {store['imp_stats']}", flush=True)

    region_map = compute_climate_regions(test)
    splits = {
        "region_load_viewA": build_stratified_view_a_folds(train, region_map, use_targets=True),
        "sep_forward": build_splits(train)["sep_forward"],
    }

    if args.mode == "ablate":
        run_ablate(
            mode_name="ablate",
            recipes=ABLATION_RECIPES,
            store=store,
            train=train,
            splits=splits,
            n_jobs=args.n_jobs,
            colsample_bytree=args.colsample,
            subsample=args.subsample,
            subsample_freq=args.subsample_freq,
            out_json=args.out_json,
        )
    elif args.mode == "ablate_reg":
        run_ablate(
            mode_name="ablate_reg",
            recipes=ABLATION_REG_RECIPES,
            store=store,
            train=train,
            splits=splits,
            n_jobs=args.n_jobs,
            colsample_bytree=args.colsample,
            subsample=args.subsample,
            subsample_freq=args.subsample_freq,
            out_json=args.out_json,
        )
    else:
        cfg = {
            "impute": bool(args.impute),
            "climate": bool(args.climate),
            "hhprof": args.hhprof,
            "keep_doy": bool(args.doy),
            "drop": tuple(c for c in args.drop.split(",") if c),
        }
        run_submit(
            name=args.name,
            cfg=cfg,
            store=store,
            train=train,
            test=test,
            sample_sub=sample_sub,
            splits=splits,
            n_jobs=args.n_jobs,
            colsample_bytree=args.colsample,
            subsample=args.subsample,
            subsample_freq=args.subsample_freq,
            run_fixed300=bool(args.run_fixed300),
            out_json=args.out_json,
        )


if __name__ == "__main__":
    main()
