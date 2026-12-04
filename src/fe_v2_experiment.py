"""Feature engineering v2 ablation and Target-Aware Early Stopping experiment."""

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
    from hvac_features_experiment import make_features
    from cv_eval import build_splits
except ImportError:
    from src.baseline import ROOT, TARGETS, scores
    from src.hvac_features_experiment import make_features
    from src.cv_eval import build_splits


def build_v2_features(combined: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Compute hvac_all features plus 3 exogenous v2 feature groups without target leakage."""
    x = make_features(combined)
    hvac_all_cols = list(x.columns)

    time_utc = pd.to_datetime(combined["timestamp"], utc=True)
    order = pd.DataFrame(
        {"household_id": combined["household_id"], "time": time_utc},
        index=combined.index,
    ).sort_values(["household_id", "time"])
    idx = order.index
    groups = order["household_id"]
    previous = order["time"].groupby(groups).diff().eq(pd.Timedelta(minutes=30))
    segments = (~previous).cumsum()

    # --- Group 1: inertia_season (long thermal inertia + cyclical season + local solar phase) ---
    g1 = pd.DataFrame(index=idx)
    out_s = x.loc[idx, "Outdoor_Temperature"]
    cool_d_s = x.loc[idx, "cool_delta"]
    heat_d_s = x.loc[idx, "heat_delta"]

    seg_out = out_s.groupby(segments)
    seg_cd = cool_d_s.groupby(segments)
    seg_hd = heat_d_s.groupby(segments)

    for label, w in [("6h", 12), ("12h", 24), ("24h", 48), ("72h", 144)]:
        g1[f"outdoor_{label}_mean"] = seg_out.transform(
            lambda s, win=w: s.rolling(win, min_periods=1).mean()
        )
    r48 = seg_out.rolling(48, min_periods=1)
    g1["outdoor_24h_std"] = r48.std().reset_index(level=0, drop=True)
    g1["outdoor_24h_min"] = r48.min().reset_index(level=0, drop=True)
    g1["outdoor_24h_max"] = r48.max().reset_index(level=0, drop=True)

    for label, w in [("6h", 12), ("12h", 24), ("24h", 48)]:
        g1[f"cool_delta_{label}"] = seg_cd.transform(
            lambda s, win=w: s.rolling(win, min_periods=1).mean()
        )
        g1[f"heat_delta_{label}"] = seg_hd.transform(
            lambda s, win=w: s.rolling(win, min_periods=1).mean()
        )

    g1["outdoor_diff_1h"] = out_s - seg_out.shift(2)
    g1["outdoor_diff_3h"] = out_s - seg_out.shift(6)

    doy = x.loc[idx, "dayofyear"]
    hr = x.loc[idx, "hour"]
    g1["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    g1["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    g1["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)

    utc_int_hr = order["time"].dt.hour
    hh_hr_mean = (
        pd.DataFrame(
            {
                "household_id": order["household_id"],
                "utc_hr": utc_int_hr,
                "out": out_s,
            }
        )
        .groupby(["household_id", "utc_hr"])["out"]
        .mean()
    )
    peak_hr_map = hh_hr_mean.groupby(level=0).idxmax().apply(lambda k: k[1])
    hh_peak_hr = order["household_id"].map(peak_hr_map).astype(float)
    local_solar_hr = (hr - hh_peak_hr + 14.0) % 24.0
    g1["hh_peak_utc_hour"] = hh_peak_hr
    g1["local_solar_hour"] = local_solar_hr
    g1["local_solar_sin"] = np.sin(2.0 * np.pi * local_solar_hr / 24.0)
    g1["local_solar_cos"] = np.cos(2.0 * np.pi * local_solar_hr / 24.0)

    # --- Group 2: setpoint_dynamics (multi-step setpoint changes + steps since change + exog leads) ---
    g2 = pd.DataFrame(index=idx)
    cool_sp_s = x.loc[idx, "Indoor_CoolSetpoint"]
    heat_sp_s = x.loc[idx, "Indoor_HeatSetpoint"]
    seg_csp = cool_sp_s.groupby(segments)
    seg_hsp = heat_sp_s.groupby(segments)

    for label, k in [("1h", 2), ("2h", 4), ("4h", 8)]:
        g2[f"cool_sp_chg_{label}"] = cool_sp_s - seg_csp.shift(k)
        g2[f"heat_sp_chg_{label}"] = heat_sp_s - seg_hsp.shift(k)

    sched_raw = combined.loc[idx, "Schedule"]
    prev_sched = sched_raw.groupby(segments).shift(1)
    g2["schedule_changed"] = (
        sched_raw.notna() & prev_sched.notna() & (sched_raw != prev_sched)
    ).astype(np.float32)

    actual_chg = (x.loc[idx, "cool_sp_change"].fillna(0.0) != 0.0) | (
        x.loc[idx, "heat_sp_change"].fillna(0.0) != 0.0
    )
    pos = np.arange(len(idx), dtype=np.float64)
    chg_pos = pd.Series(np.where(actual_chg, pos, np.nan), index=idx)
    last_chg_pos = chg_pos.groupby(segments).ffill().to_numpy()
    g2["steps_since_sp_change"] = np.minimum(pos - last_chg_pos, 48.0)

    g2["cool_sp_lead_1"] = seg_csp.shift(-1) - cool_sp_s
    g2["heat_sp_lead_1"] = seg_hsp.shift(-1) - heat_sp_s
    g2["cool_sp_lead_2"] = seg_csp.shift(-2) - cool_sp_s
    g2["heat_sp_lead_2"] = seg_hsp.shift(-2) - heat_sp_s
    g2["outdoor_lead_2"] = seg_out.shift(-2) - out_s
    g2["outdoor_lead_4"] = seg_out.shift(-4) - out_s

    # --- Group 3: household_profile (non-target household exogenous stats & relative offsets) ---
    hh_stats = (
        pd.DataFrame(
            {
                "household_id": order["household_id"],
                "cool_sp": cool_sp_s,
                "heat_sp": heat_sp_s,
                "deadband": x.loc[idx, "deadband"],
                "outdoor": out_s,
            }
        )
        .groupby("household_id")
        .agg(
            hh_cool_sp_mean=("cool_sp", "mean"),
            hh_heat_sp_mean=("heat_sp", "mean"),
            hh_deadband_med=("deadband", "median"),
            hh_cool_sp_std=("cool_sp", "std"),
            hh_heat_sp_std=("heat_sp", "std"),
            hh_outdoor_mean=("outdoor", "mean"),
        )
    )
    g3 = pd.DataFrame(index=idx)
    for col in hh_stats.columns:
        g3[col] = order["household_id"].map(hh_stats[col]).astype(np.float64)
    g3["cool_sp_rel_hh"] = cool_sp_s - g3["hh_cool_sp_mean"]
    g3["heat_sp_rel_hh"] = heat_sp_s - g3["hh_heat_sp_mean"]
    g3["outdoor_rel_hh"] = out_s - g3["hh_outdoor_mean"]

    x_full = pd.concat([x, g1.loc[x.index], g2.loc[x.index], g3.loc[x.index]], axis=1)
    for col in x_full.columns:
        if x_full[col].dtype.name != "category":
            x_full[col] = x_full[col].astype(np.float32)
    g1_cols = list(g1.columns)
    g2_cols = list(g2.columns)
    g3_cols = list(g3.columns)

    variants = {
        "plus_inertia": hvac_all_cols + g1_cols,
        "plus_sp_dyn": hvac_all_cols + g2_cols,
        "plus_hh_prof": hvac_all_cols + g3_cols,
        "all_v2": hvac_all_cols + g1_cols + g2_cols + g3_cols,
        "all_v2_no_doy": [c for c in (hvac_all_cols + g1_cols + g2_cols + g3_cols) if c != "dayofyear"],
    }
    return x_full, variants


def fit_predict_target_aware(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
    x_val: pd.DataFrame,
    n_jobs: int,
    target_cfg: dict[str, tuple[int, int]],
    y_val: pd.DataFrame | None = None,
    x_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, int]]:
    """Train L1 LightGBM per target with per-target (max_iter, early_stopping_rounds)."""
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


def run_ablate(
    x_train_all: pd.DataFrame,
    train: pd.DataFrame,
    splits: dict,
    variants: dict[str, list[str]],
    n_jobs: int,
) -> None:
    """Evaluate 5 v2 feature variants on View A and View C with fixed 300 trees."""
    fixed_cfg = {t: (300, 0) for t in TARGETS}
    eval_views = ["q1_group_ood", "sep_forward"]
    rows = []
    full_json: dict = {}

    print("\n" + "=" * 88)
    print("RUNNING FE V2 ABLATION (View A + View C, fixed 300 trees)")
    print("=" * 88, flush=True)

    for var_name, cols in variants.items():
        t0 = time.time()
        print(f"\n[Variant: {var_name}] ({len(cols)} features)", flush=True)
        full_json[var_name] = {}
        for view_key in eval_views:
            spec = splits[view_key]
            eval_idx = spec["eval_idx"]
            oof = pd.DataFrame(index=eval_idx, columns=TARGETS, dtype=float)
            fold_scores = []
            for f in spec["folds"]:
                fit_idx, val_idx = f["fit_idx"], f["val_idx"]
                pred, _, _ = fit_predict_target_aware(
                    x_train_all.loc[fit_idx, cols],
                    train.loc[fit_idx],
                    x_train_all.loc[val_idx, cols],
                    n_jobs=n_jobs,
                    target_cfg=fixed_cfg,
                )
                oof.loc[val_idx, TARGETS] = pred[TARGETS]
                fold_scores.append(scores(train.loc[val_idx], pred)["weighted_mae"])
            overall = scores(train.loc[eval_idx], oof)
            overall["fold_weighted_maes"] = [round(v, 5) for v in fold_scores]
            full_json[var_name][view_key] = overall
            rows.append(
                {
                    "variant": var_name,
                    "n_features": len(cols),
                    "view": view_key,
                    "indoor_mae": overall["indoor_temperature"],
                    "cool_mae": overall["cooling_energy"],
                    "heat_mae": overall["heating_energy"],
                    "fan_mae": overall["fan_energy"],
                    "weighted_mae": overall["weighted_mae"],
                }
            )
            print(
                f"  {var_name:16s} | {view_key:13s} | weighted={overall['weighted_mae']:.5f} "
                f"(indoor={overall['indoor_temperature']:.5f}, cool={overall['cooling_energy']:.5f}, "
                f"heat={overall['heating_energy']:.5f}, fan={overall['fan_energy']:.5f})",
                flush=True,
            )
        print(f"  -> finished '{var_name}' in {time.time() - t0:.1f}s", flush=True)

    print("\n" + "=" * 88)
    print("FE V2 ABLATION SUMMARY (Reference hvac_all: View A=1.66290, View C=1.93219)")
    print("=" * 88)
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    print("\nJSON_ABLATION=" + json.dumps(full_json, ensure_ascii=False))


def run_submit_taes(
    var_name: str,
    cols: list[str],
    x_train_all: pd.DataFrame,
    x_test_all: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    splits: dict,
    n_jobs: int,
) -> None:
    """Evaluate best variant with Target-Aware ES on View A + View C and write submission."""
    taes_cfg = {
        "indoor_temperature": (2000, 50),
        "cooling_energy": (400, 0),
        "heating_energy": (2000, 50),
        "fan_energy": (2000, 50),
    }
    print("\n" + "=" * 88)
    print(f"RUNNING TARGET-AWARE ES FOR '{var_name}' ({len(cols)} features)")
    print(f"Config: {taes_cfg}")
    print("=" * 88, flush=True)

    t0 = time.time()
    results = {}
    for view_key in ["q1_group_ood", "sep_forward"]:
        spec = splits[view_key]
        eval_idx = spec["eval_idx"]
        oof = pd.DataFrame(index=eval_idx, columns=TARGETS, dtype=float)
        fold_scores = []
        fold_best_iters: dict[str, list[int]] = {t: [] for t in TARGETS}
        fold_test_preds: list[pd.DataFrame] = []
        collect_test = view_key == "q1_group_ood"

        for f in spec["folds"]:
            fit_idx, val_idx = f["fit_idx"], f["val_idx"]
            pred, test_pred, best_iters = fit_predict_target_aware(
                x_train_all.loc[fit_idx, cols],
                train.loc[fit_idx],
                x_train_all.loc[val_idx, cols],
                n_jobs=n_jobs,
                target_cfg=taes_cfg,
                y_val=train.loc[val_idx],
                x_test=x_test_all[cols] if collect_test else None,
            )
            oof.loc[val_idx, TARGETS] = pred[TARGETS]
            fold_w = scores(train.loc[val_idx], pred)["weighted_mae"]
            fold_scores.append(fold_w)
            print(
                f"  [{view_key}] fold {f['fold']} done: val_weighted={fold_w:.5f} best_iters={best_iters}",
                flush=True,
            )
            for t in TARGETS:
                fold_best_iters[t].append(best_iters[t])
            if collect_test:
                assert test_pred is not None
                tp = test_pred.copy()
                tp.index = test.index
                fold_test_preds.append(tp)

        overall = scores(train.loc[eval_idx], oof)
        overall["fold_weighted_maes"] = [round(v, 5) for v in fold_scores]
        overall["best_iter_means"] = {
            t: round(float(np.mean(fold_best_iters[t])), 1) for t in TARGETS
        }
        overall["best_iterations"] = fold_best_iters
        results[view_key] = overall
        print(
            f"  {var_name:16s} | {view_key:13s} | weighted={overall['weighted_mae']:.5f} "
            f"(indoor={overall['indoor_temperature']:.5f}, cool={overall['cooling_energy']:.5f}, "
            f"heat={overall['heating_energy']:.5f}, fan={overall['fan_energy']:.5f})",
            flush=True,
        )
        print(
            f"    best_iters mean={overall['best_iter_means']} | per_fold={fold_best_iters}",
            flush=True,
        )

        if collect_test:
            stacked = np.stack([d[TARGETS].to_numpy() for d in fold_test_preds], axis=0)
            agg_df = pd.DataFrame(np.mean(stacked, axis=0), index=test.index, columns=TARGETS)
            for col in TARGETS[1:]:
                agg_df[col] = np.maximum(agg_df[col], 0.0)

            submission = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
            if not test["id"].is_unique or not submission["id"].is_unique:
                raise ValueError("IDs must be unique")
            out = submission.merge(
                pd.concat([test[["id"]], agg_df], axis=1),
                on="id",
                how="left",
                validate="one_to_one",
            )
            if (
                len(out) != len(test)
                or not np.isfinite(out[TARGETS].to_numpy()).all()
                or (out[TARGETS[1:]] < 0).any().any()
            ):
                raise ValueError("Invalid submission output")

            sub_dir = ROOT / "submissions"
            sub_dir.mkdir(parents=True, exist_ok=True)
            out_path = sub_dir / f"lightgbm_{var_name}_viewA_5fold_taes.csv"
            out.to_csv(out_path, index=False)
            print(f"\nSaved {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)
            print("\n--- Test Prediction Means (TAES) ---")
            print(out[TARGETS].mean().round(5).to_string())

            for ref_name in [
                "lightgbm_hvac_all_viewA_5fold_es.csv",
                "lightgbm_hvac_all_viewA_5fold.csv",
            ]:
                ref_path = sub_dir / ref_name
                if ref_path.exists():
                    ref = pd.read_csv(ref_path)
                    merged = out.merge(
                        ref, on="id", suffixes=("_taes", "_ref"), validate="one_to_one"
                    )
                    print(f"\n--- Difference vs submissions/{ref_name} ---")
                    for t in TARGETS:
                        mad = float((merged[f"{t}_taes"] - merged[f"{t}_ref"]).abs().mean())
                        m_cur = float(merged[f"{t}_taes"].mean())
                        m_ref = float(merged[f"{t}_ref"].mean())
                        print(
                            f"  {t:20s}: MAD={mad:.5f} | mean_cur={m_cur:.5f} | mean_ref={m_ref:.5f}"
                        )

    print(f"\nFinished Target-Aware ES in {time.time() - t0:.1f}s", flush=True)
    print("\nJSON_TAES=" + json.dumps(results, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="FE v2 ablation and Target-Aware ES submission.")
    parser.add_argument("--mode", choices=["ablate", "submit"], required=True)
    parser.add_argument(
        "--variant",
        choices=["plus_inertia", "plus_sp_dyn", "plus_hh_prof", "all_v2", "all_v2_no_doy"],
        default="all_v2_no_doy",
    )
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    combined = pd.concat([train, test], ignore_index=True)

    t_feat = time.time()
    x_combined, variants = build_v2_features(combined)
    x_train_all = x_combined.loc[train.index]
    x_test_all = x_combined.loc[combined.index[len(train):]]
    print(
        f"Prepared v2 features shape={x_train_all.shape} in {time.time() - t_feat:.1f}s",
        flush=True,
    )

    splits = build_splits(train)
    if args.mode == "ablate":
        run_ablate(x_train_all, train, splits, variants, args.n_jobs)
    else:
        run_submit_taes(
            args.variant,
            variants[args.variant],
            x_train_all,
            x_test_all,
            train,
            test,
            splits,
            args.n_jobs,
        )


if __name__ == "__main__":
    main()
