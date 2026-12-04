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
    y_val: pd.DataFrame | None = None,
    early_stopping_rounds: int = 0,
    x_test: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, int]]:
    """Fit independent L1 LightGBM regressors per target and predict on val/test."""
    val_out = {}
    test_out = {} if x_test is not None else None
    best_iters: dict[str, int] = {}
    use_es = early_stopping_rounds > 0 and y_val is not None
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
        if use_es:
            val_mask = y_val[target].notna()
            model.fit(
                x_train.loc[mask],
                y_train.loc[mask, target],
                eval_set=[(x_val.loc[val_mask], y_val.loc[val_mask, target])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
            )
            best_iters[target] = int(model.best_iteration_ or iterations)
        else:
            model.fit(x_train.loc[mask], y_train.loc[mask, target])
            best_iters[target] = int(iterations)

        pred = model.predict(x_val)
        val_out[target] = pred if target == TARGETS[0] else np.maximum(pred, 0.0)
        if x_test is not None:
            t_pred = model.predict(x_test)
            test_out[target] = t_pred if target == TARGETS[0] else np.maximum(t_pred, 0.0)
    val_df = pd.DataFrame(val_out, index=x_val.index)
    test_df = pd.DataFrame(test_out, index=x_test.index) if x_test is not None else None
    return val_df, test_df, best_iters


def write_view_a_submission(
    variant: str,
    fold_test_preds: list[pd.DataFrame],
    test: pd.DataFrame,
    agg: str,
    early_stopping_rounds: int,
) -> Path:
    """Aggregate View A 5-fold test predictions, verify integrity, save CSV, and log diffs."""
    stacked = np.stack([df[TARGETS].to_numpy() for df in fold_test_preds], axis=0)
    agg_arr = np.median(stacked, axis=0) if agg == "median" else np.mean(stacked, axis=0)
    agg_df = pd.DataFrame(agg_arr, index=test.index, columns=TARGETS)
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
    suffix = "_es" if early_stopping_rounds > 0 else ""
    out_path = sub_dir / f"lightgbm_{variant}_viewA_5fold{suffix}.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)

    print("\n--- Test Prediction Means ---")
    print(out[TARGETS].mean().round(5).to_string())

    ref_names = ["lightgbm_hvac_all.csv"]
    if early_stopping_rounds > 0:
        ref_names.append(f"lightgbm_{variant}_viewA_5fold.csv")
    for ref_name in ref_names:
        ref_path = sub_dir / ref_name
        if ref_path.exists():
            ref = pd.read_csv(ref_path)
            merged = out.merge(
                ref, on="id", suffixes=("_cur", "_ref"), validate="one_to_one"
            )
            print(f"\n--- Difference vs submissions/{ref_name} ---")
            for t in TARGETS:
                mad = float((merged[f"{t}_cur"] - merged[f"{t}_ref"]).abs().mean())
                mean_cur = float(merged[f"{t}_cur"].mean())
                mean_ref = float(merged[f"{t}_ref"].mean())
                print(
                    f"  {t:20s}: MAD={mad:.5f} | mean_cur={mean_cur:.5f} | mean_ref={mean_ref:.5f}"
                )
    return out_path


def evaluate_variant(
    name: str,
    cols: list[str],
    x_train_all: pd.DataFrame,
    train: pd.DataFrame,
    splits: dict,
    iterations: int,
    n_jobs: int,
    early_stopping_rounds: int = 0,
    x_test_all: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
    save_view_a_sub: bool = False,
    agg: str = "mean",
) -> dict[str, dict]:
    """Evaluate a feature set across View A, View B, and View C (optional ES & View A sub)."""
    results: dict[str, dict] = {}
    t0 = time.time()
    for view_key, spec in splits.items():
        eval_idx = spec["eval_idx"]
        oof = pd.DataFrame(index=eval_idx, columns=TARGETS, dtype=float)
        fold_scores = []
        fold_best_iters: dict[str, list[int]] = {t: [] for t in TARGETS}
        collect_test = save_view_a_sub and view_key == "q1_group_ood" and x_test_all is not None and test is not None
        fold_test_preds: list[pd.DataFrame] = []

        for f in spec["folds"]:
            fit_idx = f["fit_idx"]
            val_idx = f["val_idx"]
            pred, test_pred, best_iters = fit_predict_lgbm(
                x_train_all.loc[fit_idx, cols],
                train.loc[fit_idx],
                x_train_all.loc[val_idx, cols],
                iterations=iterations,
                n_jobs=n_jobs,
                y_val=train.loc[val_idx],
                early_stopping_rounds=early_stopping_rounds,
                x_test=x_test_all[cols] if collect_test else None,
            )
            oof.loc[val_idx, TARGETS] = pred[TARGETS]
            fs = scores(train.loc[val_idx], pred)
            fold_scores.append(fs["weighted_mae"])
            for t in TARGETS:
                fold_best_iters[t].append(best_iters[t])
            if collect_test:
                assert test_pred is not None
                tp = test_pred.copy()
                tp.index = test.index
                fold_test_preds.append(tp)

        overall = scores(train.loc[eval_idx], oof)
        overall["fold_weighted_maes"] = [round(v, 5) for v in fold_scores]
        overall["best_iterations"] = fold_best_iters
        overall["best_iter_means"] = {
            t: round(float(np.mean(fold_best_iters[t])), 1) for t in TARGETS
        }
        results[view_key] = overall
        print(
            f"  {name:16s} | {view_key:15s} | weighted={overall['weighted_mae']:.5f} "
            f"(indoor={overall['indoor_temperature']:.5f}, cool={overall['cooling_energy']:.5f}, "
            f"heat={overall['heating_energy']:.5f}, fan={overall['fan_energy']:.5f})",
            flush=True,
        )
        if early_stopping_rounds > 0:
            print(
                f"    best_iters mean={overall['best_iter_means']} | per_fold={fold_best_iters}",
                flush=True,
            )
        if collect_test:
            write_view_a_submission(
                name, fold_test_preds, test, agg, early_stopping_rounds
            )

    print(f"  -> finished variant '{name}' ({len(cols)} features) in {time.time() - t0:.1f}s", flush=True)
    return results


def run_submit_view_a(
    variant: str,
    cols: list[str],
    x_train_all: pd.DataFrame,
    x_test_all: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    splits: dict,
    iterations: int,
    n_jobs: int,
    agg: str,
    early_stopping_rounds: int = 0,
) -> None:
    """Train View A 5-fold models, verify OOF, aggregate test predictions, and write submission."""
    spec = splits["q1_group_ood"]
    eval_idx = spec["eval_idx"]
    oof = pd.DataFrame(index=eval_idx, columns=TARGETS, dtype=float)
    fold_test_preds: list[pd.DataFrame] = []
    fold_scores: list[float] = []
    fold_best_iters: dict[str, list[int]] = {t: [] for t in TARGETS}

    t0 = time.time()
    for f in spec["folds"]:
        fit_idx = f["fit_idx"]
        val_idx = f["val_idx"]
        val_pred, test_pred, best_iters = fit_predict_lgbm(
            x_train_all.loc[fit_idx, cols],
            train.loc[fit_idx],
            x_train_all.loc[val_idx, cols],
            iterations=iterations,
            n_jobs=n_jobs,
            y_val=train.loc[val_idx],
            early_stopping_rounds=early_stopping_rounds,
            x_test=x_test_all[cols],
        )
        oof.loc[val_idx, TARGETS] = val_pred[TARGETS]
        fs = scores(train.loc[val_idx], val_pred)
        fold_scores.append(fs["weighted_mae"])
        for t in TARGETS:
            fold_best_iters[t].append(best_iters[t])
        assert test_pred is not None
        test_pred_reset = test_pred.copy()
        test_pred_reset.index = test.index
        fold_test_preds.append(test_pred_reset)
        print(
            f"  fold {f['fold']} done: val_weighted={fs['weighted_mae']:.5f} best_iters={best_iters}",
            flush=True,
        )

    overall = scores(train.loc[eval_idx], oof)
    print(
        f"\n[View A 5-Fold OOF | {variant}] weighted={overall['weighted_mae']:.5f} "
        f"(indoor={overall['indoor_temperature']:.5f}, cool={overall['cooling_energy']:.5f}, "
        f"heat={overall['heating_energy']:.5f}, fan={overall['fan_energy']:.5f})",
        flush=True,
    )
    print(f"Fold weighted MAEs: {[round(v, 5) for v in fold_scores]}", flush=True)
    if early_stopping_rounds > 0:
        means = {t: round(float(np.mean(fold_best_iters[t])), 1) for t in TARGETS}
        print(f"Best iterations mean={means} | per_fold={fold_best_iters}", flush=True)

    write_view_a_submission(
        variant, fold_test_preds, test, agg, early_stopping_rounds
    )
    print(f"Total elapsed: {time.time() - t0:.1f}s", flush=True)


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
    parser.add_argument(
        "--submit-view-a",
        choices=list(ALL_VARIANTS.keys()),
        default=None,
        help="Generate View A 5-fold ensemble submission for a specific variant.",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=0,
        help="Early stopping rounds on each fold's validation set (0 disables).",
    )
    parser.add_argument(
        "--save-view-a-sub",
        action="store_true",
        help="While running multi-view eval, also save View A 5-fold ensemble submission for the evaluated variant(s).",
    )
    parser.add_argument(
        "--agg",
        choices=["mean", "median"],
        default="mean",
        help="Aggregation across View A 5 folds for test predictions.",
    )
    args = parser.parse_args()

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    combined = pd.concat([train, test], ignore_index=True)

    t_feat = time.time()
    x_combined = make_features(combined)
    x_train_all = x_combined.loc[train.index]
    x_test_all = x_combined.loc[combined.index[len(train):]]
    print(f"Prepared features shape={x_train_all.shape} in {time.time() - t_feat:.1f}s", flush=True)

    base_cols = list(features(train).columns)
    all_cols = list(x_train_all.columns)

    splits = build_splits(train)
    print_split_summary(train, splits)

    if args.submit_view_a is not None:
        cols = ALL_VARIANTS[args.submit_view_a](base_cols, all_cols)
        print(
            f"\nGenerating View A 5-fold ({args.agg}, es={args.early_stopping}) submission for '{args.submit_view_a}' ({len(cols)} features)...",
            flush=True,
        )
        run_submit_view_a(
            args.submit_view_a,
            cols,
            x_train_all,
            x_test_all,
            train,
            test,
            splits,
            args.iterations,
            args.n_jobs,
            args.agg,
            early_stopping_rounds=args.early_stopping,
        )
        return

    print("\n" + "=" * 88)
    print(f"RUNNING MULTI-VIEW CV BENCHMARK (max_iter={args.iterations}, early_stopping={args.early_stopping})")
    print("=" * 88, flush=True)

    summary_rows = []
    full_json: dict = {}
    for var_name in args.variants:
        cols = ALL_VARIANTS[var_name](base_cols, all_cols)
        print(f"\n[Variant: {var_name}] ({len(cols)} features)", flush=True)
        res = evaluate_variant(
            var_name,
            cols,
            x_train_all,
            train,
            splits,
            args.iterations,
            args.n_jobs,
            early_stopping_rounds=args.early_stopping,
            x_test_all=x_test_all,
            test=test,
            save_view_a_sub=args.save_view_a_sub,
            agg=args.agg,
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
