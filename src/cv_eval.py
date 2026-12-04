"""Multi-view CV framework for HVAC regression (Q1 Group OOD, Q1 Time Extrap, Sep Forward).

Reuses feature engineering and scoring definitions from src/baseline.py and
src/hvac_features_experiment.py so local validation aligns with prior baselines
while exposing cold-season and unseen-winter household generalization.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, WEIGHTS, features, scores
    from hvac_features_experiment import make_features
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS, features, scores
    from src.hvac_features_experiment import make_features


ALL_VARIANTS = {
    "baseline": lambda base_cols, all_cols: list(base_cols),
    "baseline_no_doy": lambda base_cols, all_cols: [
        c for c in base_cols if c != "dayofyear"
    ],
    "hvac_all": lambda base_cols, all_cols: list(all_cols),
    "hvac_all_no_doy": lambda base_cols, all_cols: [
        c for c in all_cols if c != "dayofyear"
    ],
}


def build_splits(train: pd.DataFrame) -> dict:
    """Build deterministic View A (5-fold Q1 Group OOD), View B (Q1 time), View C (Sep)."""
    dates = pd.to_datetime(train["timestamp"], utc=True)
    q1_mask = dates < "2017-04-01"
    sep_mask = dates >= "2017-09-01"

    # View A: 66 households with Q1 data, balanced across 5 folds by (q1_rows, household_id)
    q1_hh_stats = (
        train.loc[q1_mask]
        .groupby("household_id")
        .size()
        .reset_index(name="q1_rows")
        .sort_values(["q1_rows", "household_id"])
        .reset_index(drop=True)
    )
    q1_hh_stats["fold"] = q1_hh_stats.index % 5

    view_a_folds = []
    for k in range(5):
        val_hh = q1_hh_stats.loc[q1_hh_stats["fold"] == k, "household_id"].to_numpy()
        val_mask = q1_mask & train["household_id"].isin(val_hh)
        fit_mask = ~val_mask
        view_a_folds.append(
            {
                "fold": k,
                "n_val_hh": int(len(val_hh)),
                "fit_idx": train.index[fit_mask],
                "val_idx": train.index[val_mask],
            }
        )

    return {
        "q1_group_ood": {
            "label": "View A: Q1 跨戶 OOD 5-Fold (主指標)",
            "folds": view_a_folds,
            "eval_idx": train.index[q1_mask],
        },
        "q1_time_extrap": {
            "label": "View B: Q2-Q3 → Q1 純冷季時間外推",
            "folds": [
                {
                    "fold": 0,
                    "n_val_hh": int(train.loc[q1_mask, "household_id"].nunique()),
                    "fit_idx": train.index[~q1_mask],
                    "val_idx": train.index[q1_mask],
                }
            ],
            "eval_idx": train.index[q1_mask],
        },
        "sep_forward": {
            "label": "View C: 1-8月 → 9月 前向對照",
            "folds": [
                {
                    "fold": 0,
                    "n_val_hh": int(train.loc[sep_mask, "household_id"].nunique()),
                    "fit_idx": train.index[~sep_mask],
                    "val_idx": train.index[sep_mask],
                }
            ],
            "eval_idx": train.index[sep_mask],
        },
    }


def print_split_summary(train: pd.DataFrame, splits: dict) -> None:
    """Print row counts, valid target counts, and household counts for each view."""
    print("=" * 88)
    print("VALIDATION SPLIT SUMMARY")
    print("=" * 88)
    for view_key, spec in splits.items():
        print(f"\n[{view_key}] {spec['label']}")
        for f in spec["folds"]:
            fit_df = train.loc[f["fit_idx"]]
            val_df = train.loc[f["val_idx"]]
            fit_valid = int(fit_df[TARGETS[0]].notna().sum())
            val_valid = int(val_df[TARGETS[0]].notna().sum())
            print(
                f"  fold {f['fold']}: fit_rows={len(fit_df):7,} (valid={fit_valid:7,}, hh={fit_df['household_id'].nunique():3d}) | "
                f"val_rows={len(val_df):6,} (valid={val_valid:6,}, hh={val_df['household_id'].nunique():3d})"
            )


def fit_predict_lgbm(
    x_train: pd.DataFrame,
    y_train: pd.DataFrame,
    x_val: pd.DataFrame,
    iterations: int,
    n_jobs: int,
) -> pd.DataFrame:
    """Fit independent L1 LightGBM regressors per target and predict on validation."""
    output = {}
    for target in TARGETS:
        mask = y_train[target].notna()
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=iterations,
            learning_rate=0.05,
            num_leaves=31,
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        model.fit(x_train.loc[mask], y_train.loc[mask, target])
        pred = model.predict(x_val)
        output[target] = pred if target == TARGETS[0] else np.maximum(pred, 0.0)
    return pd.DataFrame(output, index=x_val.index)


def evaluate_variant(
    name: str,
    cols: list[str],
    x_train_all: pd.DataFrame,
    train: pd.DataFrame,
    splits: dict,
    iterations: int,
    n_jobs: int,
) -> dict[str, dict]:
    """Evaluate a feature set across View A, View B, and View C."""
    results: dict[str, dict] = {}
    t0 = time.time()
    for view_key, spec in splits.items():
        eval_idx = spec["eval_idx"]
        oof = pd.DataFrame(index=eval_idx, columns=TARGETS, dtype=float)
        fold_scores = []
        for f in spec["folds"]:
            fit_idx = f["fit_idx"]
            val_idx = f["val_idx"]
            pred = fit_predict_lgbm(
                x_train_all.loc[fit_idx, cols],
                train.loc[fit_idx],
                x_train_all.loc[val_idx, cols],
                iterations=iterations,
                n_jobs=n_jobs,
            )
            oof.loc[val_idx, TARGETS] = pred[TARGETS]
            fs = scores(train.loc[val_idx], pred)
            fold_scores.append(fs["weighted_mae"])
        overall = scores(train.loc[eval_idx], oof)
        overall["fold_weighted_maes"] = [round(v, 5) for v in fold_scores]
        results[view_key] = overall
        print(
            f"  {name:16s} | {view_key:15s} | weighted={overall['weighted_mae']:.5f} "
            f"(indoor={overall['indoor_temperature']:.5f}, cool={overall['cooling_energy']:.5f}, "
            f"heat={overall['heating_energy']:.5f}, fan={overall['fan_energy']:.5f})",
            flush=True,
        )
    print(f"  -> finished variant '{name}' ({len(cols)} features) in {time.time() - t0:.1f}s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-view CV benchmark for HVAC features.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(ALL_VARIANTS.keys()),
        choices=list(ALL_VARIANTS.keys()),
        help="Feature variants to evaluate.",
    )
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    combined = pd.concat([train, test], ignore_index=True)

    t_feat = time.time()
    x_combined = make_features(combined)
    x_train_all = x_combined.loc[train.index]
    print(f"Prepared features shape={x_train_all.shape} in {time.time() - t_feat:.1f}s", flush=True)

    base_cols = list(features(train).columns)
    all_cols = list(x_train_all.columns)

    splits = build_splits(train)
    print_split_summary(train, splits)

    print("\n" + "=" * 88)
    print("RUNNING MULTI-VIEW CV BENCHMARK")
    print("=" * 88, flush=True)

    summary_rows = []
    full_json: dict = {}
    for var_name in args.variants:
        cols = ALL_VARIANTS[var_name](base_cols, all_cols)
        print(f"\n[Variant: {var_name}] ({len(cols)} features)", flush=True)
        res = evaluate_variant(
            var_name, cols, x_train_all, train, splits, args.iterations, args.n_jobs
        )
        full_json[var_name] = res
        for view_key, sc in res.items():
            summary_rows.append(
                {
                    "variant": var_name,
                    "n_features": len(cols),
                    "view": view_key,
                    "indoor_mae": sc["indoor_temperature"],
                    "cool_mae": sc["cooling_energy"],
                    "heat_mae": sc["heating_energy"],
                    "fan_mae": sc["fan_energy"],
                    "weighted_mae": sc["weighted_mae"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 88)
    print("SUMMARY TABLE")
    print("=" * 88)
    print(summary_df.round(5).to_string(index=False))
    print("\nJSON_RESULTS=" + json.dumps(full_json, ensure_ascii=False))


if __name__ == "__main__":
    main()
