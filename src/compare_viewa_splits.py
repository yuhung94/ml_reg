"""Controlled apples-to-apples comparison of View A 5-fold split schemes on all_v2 features."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, scores
    from cv_eval import build_splits
    from cv_stratified import (
        build_stratified_view_a_folds,
        compute_climate_regions,
        summarize_view_a_folds,
    )
    from fe_v2_experiment import build_v2_features, fit_predict_target_aware
except ImportError:
    from src.baseline import ROOT, TARGETS, scores
    from src.cv_eval import build_splits
    from src.cv_stratified import (
        build_stratified_view_a_folds,
        compute_climate_regions,
        summarize_view_a_folds,
    )
    from src.fe_v2_experiment import build_v2_features, fit_predict_target_aware


FIXED_300_CFG = {t: (300, 0) for t in TARGETS}
TAES_CFG = {
    "indoor_temperature": (2000, 50),
    "cooling_energy": (400, 0),
    "heating_energy": (2000, 50),
    "fan_energy": (2000, 50),
}

SUBMISSION_FILENAMES = {
    "region_only_viewA": "lightgbm_all_v2_region_only_5fold_taes.csv",
    "region_load_viewA": "lightgbm_all_v2_region_load_5fold_taes.csv",
}


def evaluate_split_mode(
    scheme_name: str,
    mode_name: str,
    split_spec: dict,
    target_cfg: dict[str, tuple[int, int]],
    x_train: pd.DataFrame,
    train: pd.DataFrame,
    n_jobs: int,
    x_test: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame | None]:
    """Run 5-fold CV for one split scheme under a target_cfg and optionally collect Test Q4 mean preds."""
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
        pred, test_pred, best_iters = fit_predict_target_aware(
            x_train.loc[fit_idx],
            train.loc[fit_idx],
            x_train.loc[val_idx],
            n_jobs=n_jobs,
            target_cfg=target_cfg,
            y_val=train.loc[val_idx] if use_es else None,
            x_test=x_test if collect_test else None,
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
        f"  => {scheme_name:18s} | {mode_name:9s} | pooled={overall['weighted_mae']:.5f} "
        f"(indoor={overall['indoor_temperature']:.5f}, cool={overall['cooling_energy']:.5f}, "
        f"heat={overall['heating_energy']:.5f}, fan={overall['fan_energy']:.5f}) | "
        f"fold_std={metrics['fold_std_ddof0']:.5f} | range={metrics['fold_range']:.5f} | {elapsed:.1f}s",
        flush=True,
    )
    return metrics, agg_test_df


def build_and_validate_submission(
    test: pd.DataFrame,
    pred_df: pd.DataFrame,
    sample_sub: pd.DataFrame,
) -> pd.DataFrame:
    """Align predictions to sample_submission IDs and run integrity checks."""
    if not test["id"].is_unique or not sample_sub["id"].is_unique:
        raise ValueError("IDs must be unique")
    out = sample_sub.merge(
        pd.concat([test[["id"]], pred_df], axis=1),
        on="id",
        how="left",
        validate="one_to_one",
    )
    if (
        len(out) != len(test)
        or not np.isfinite(out[TARGETS].to_numpy()).all()
        or (out[TARGETS[1:]] < 0).any().any()
    ):
        raise ValueError("Invalid submission output: length, finiteness, or non-negativity failed")
    return out


def compare_predictions(a_df: pd.DataFrame, b_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute row-wise MAD and mean comparison between two aligned submission DataFrames."""
    merged = a_df.merge(b_df, on="id", suffixes=("_a", "_b"), validate="one_to_one")
    out = {}
    for t in TARGETS:
        diff = merged[f"{t}_a"] - merged[f"{t}_b"]
        out[t] = {
            "mad": round(float(diff.abs().mean()), 5),
            "mean_a": round(float(merged[f"{t}_a"].mean()), 5),
            "mean_b": round(float(merged[f"{t}_b"].mean()), 5),
            "mean_diff": round(float(diff.mean()), 5),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled comparison of View A 5-fold CV splits on all_v2 features."
    )
    parser.add_argument("--n-jobs", type=int, default=64)
    parser.add_argument(
        "--save-submissions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save stratified TAES submission CSVs under submissions/ (never overwrites old_viewA).",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="Optional file path to write JSON comparison summary.",
    )
    args = parser.parse_args()

    t_start = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    sample_sub = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
    combined = pd.concat([train, test], ignore_index=True)

    t_feat = time.time()
    x_combined, variants = build_v2_features(combined)
    cols = variants["all_v2"]
    x_train = x_combined.loc[train.index, cols]
    x_test = x_combined.loc[combined.index[len(train) :], cols]
    print(
        f"Prepared all_v2 features: train={x_train.shape}, test={x_test.shape} in {time.time() - t_feat:.1f}s",
        flush=True,
    )

    region_map = compute_climate_regions(test)
    reg_counts = pd.Series(region_map).value_counts().sort_index().to_dict()
    print(f"Computed {len(reg_counts)} climate regions across {len(region_map)} households: {reg_counts}", flush=True)

    split_schemes = {
        "old_viewA": build_splits(train)["q1_group_ood"],
        "region_only_viewA": build_stratified_view_a_folds(train, region_map, use_targets=False),
        "region_load_viewA": build_stratified_view_a_folds(train, region_map, use_targets=True),
    }

    fold_summaries = {}
    print("\n" + "=" * 88)
    print("VIEW A FOLD DISTRIBUTION SUMMARIES")
    print("=" * 88)
    for name, spec in split_schemes.items():
        summary_df = summarize_view_a_folds(train, spec, region_map)
        fold_summaries[name] = summary_df.reset_index().to_dict(orient="records")
        print(f"\n--- {name}: {spec['label']} ---")
        print(summary_df.to_string())

    all_results: list[dict] = []
    taes_submissions: dict[str, pd.DataFrame] = {}

    print("\n" + "=" * 88)
    print(f"CONTROLLED EVALUATION ON all_v2 (63 features, n_jobs={args.n_jobs})")
    print("=" * 88, flush=True)

    for scheme_name, spec in split_schemes.items():
        print(f"\n>>> Scheme: {scheme_name} <<<", flush=True)
        m_fixed, _ = evaluate_split_mode(
            scheme_name=scheme_name,
            mode_name="fixed_300",
            split_spec=spec,
            target_cfg=FIXED_300_CFG,
            x_train=x_train,
            train=train,
            n_jobs=args.n_jobs,
        )
        all_results.append(m_fixed)

        m_taes, test_pred_df = evaluate_split_mode(
            scheme_name=scheme_name,
            mode_name="taes",
            split_spec=spec,
            target_cfg=TAES_CFG,
            x_train=x_train,
            train=train,
            n_jobs=args.n_jobs,
            x_test=x_test,
            test=test,
        )
        assert test_pred_df is not None
        sub_df = build_and_validate_submission(test, test_pred_df, sample_sub)
        taes_submissions[scheme_name] = sub_df
        m_taes["test_pred_means"] = {
            t: round(float(sub_df[t].mean()), 5) for t in TARGETS
        }
        all_results.append(m_taes)

        if args.save_submissions and scheme_name in SUBMISSION_FILENAMES:
            sub_dir = ROOT / "submissions"
            sub_dir.mkdir(parents=True, exist_ok=True)
            out_path = sub_dir / SUBMISSION_FILENAMES[scheme_name]
            sub_df.to_csv(out_path, index=False)
            print(f"  Saved {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)

    # Test Q4 comparisons against saved LB 1.93369 baseline & pairwise
    test_comparisons: dict[str, dict] = {}
    ref_path = ROOT / "submissions/lightgbm_all_v2_viewA_5fold_taes.csv"
    print("\n" + "=" * 88)
    print("TEST Q4 PREDICTION MEANS & DIFFERENCES (TAES)")
    print("=" * 88)
    for scheme_name, sub_df in taes_submissions.items():
        means = {t: round(float(sub_df[t].mean()), 5) for t in TARGETS}
        print(f"  {scheme_name:18s} means: {means}")

    if ref_path.exists():
        ref_df = pd.read_csv(ref_path)
        for scheme_name, sub_df in taes_submissions.items():
            key = f"{scheme_name}_vs_saved_lb193369"
            diff = compare_predictions(sub_df, ref_df)
            test_comparisons[key] = diff
            print(f"\n  [{key}]")
            for t, vals in diff.items():
                print(
                    f"    {t:20s}: MAD={vals['mad']:.5f} | mean_cur={vals['mean_a']:.5f} | "
                    f"mean_ref={vals['mean_b']:.5f} | diff={vals['mean_diff']:+.5f}"
                )

    pair_diff = compare_predictions(
        taes_submissions["region_load_viewA"],
        taes_submissions["region_only_viewA"],
    )
    test_comparisons["region_load_vs_region_only"] = pair_diff
    print("\n  [region_load_viewA vs region_only_viewA]")
    for t, vals in pair_diff.items():
        print(
            f"    {t:20s}: MAD={vals['mad']:.5f} | mean_load={vals['mean_a']:.5f} | "
            f"mean_only={vals['mean_b']:.5f} | diff={vals['mean_diff']:+.5f}"
        )

    # Consolidated summary table
    summary_rows = []
    for r in all_results:
        summary_rows.append(
            {
                "scheme": r["scheme"],
                "mode": r["mode"],
                "pooled_wmae": r["pooled"]["weighted_mae"],
                "indoor": r["pooled"]["indoor_temperature"],
                "cool": r["pooled"]["cooling_energy"],
                "heat": r["pooled"]["heating_energy"],
                "fan": r["pooled"]["fan_energy"],
                "fold_mean": r["fold_mean"],
                "fold_std": r["fold_std_ddof0"],
                "fold_range": r["fold_range"],
                "heat_iter_min_max": f"{r['best_iters']['heating_energy']['min']}-{r['best_iters']['heating_energy']['max']}",
                "fan_iter_min_max": f"{r['best_iters']['fan_energy']['min']}-{r['best_iters']['fan_energy']['max']}",
                "sec": r["elapsed_sec"],
            }
        )

    print("\n" + "=" * 88)
    print("CONSOLIDATED SPLIT COMPARISON SUMMARY")
    print("=" * 88)
    print(pd.DataFrame(summary_rows).to_string(index=False))

    payload = {
        "n_jobs": args.n_jobs,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "region_household_counts": {int(k): int(v) for k, v in reg_counts.items()},
        "fold_summaries": fold_summaries,
        "results": all_results,
        "test_comparisons": test_comparisons,
    }
    if args.out_json:
        out_json_path = Path(args.out_json)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\nWrote JSON summary to {out_json_path}")

    print("\nJSON_SPLIT_COMPARE=" + json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
