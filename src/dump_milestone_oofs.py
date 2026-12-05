"""Extract exact View A & View C OOF arrays and gain feature importances for milestone models."""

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
    from compare_viewa_splits import FIXED_300_CFG, TAES_CFG
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from hvac_features_experiment import make_features
    from p1_two_stage import (
        _compute_all_s1_derived,
        _load_va_stage1_arrays,
        build_v2_nodoy_features,
        get_s2_cols,
    )
except ImportError:
    from src.baseline import ROOT, TARGETS, scores
    from src.compare_viewa_splits import FIXED_300_CFG, TAES_CFG
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.hvac_features_experiment import make_features
    from src.p1_two_stage import (
        _compute_all_s1_derived,
        _load_va_stage1_arrays,
        build_v2_nodoy_features,
        get_s2_cols,
    )


def _fit_target_oof(
    split_spec: dict,
    x_train_t: pd.DataFrame,
    train: pd.DataFrame,
    target: str,
    max_iter: int,
    es_rounds: int,
    n_jobs: int,
    colsample_bytree: float,
    subsample: float,
    subsample_freq: int,
    force_col_wise: bool = True,
) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Fit one target over folds, returning ordered OOF array, fold iters, and mean gain importances."""
    eval_idx = split_spec["eval_idx"]
    oof = pd.Series(index=eval_idx, dtype=float)
    fold_iters: list[int] = []
    gains = np.zeros(x_train_t.shape[1], dtype=np.float64)

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        mask = train.loc[fit_idx, target].notna()
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=max_iter,
            learning_rate=0.05,
            num_leaves=31,
            force_col_wise=force_col_wise,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        if es_rounds > 0:
            val_mask = train.loc[val_idx, target].notna()
            model.fit(
                x_train_t.loc[fit_idx].loc[mask],
                train.loc[fit_idx].loc[mask, target],
                eval_set=[(x_train_t.loc[val_idx].loc[val_mask], train.loc[val_idx].loc[val_mask, target])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            best_iter = int(model.best_iteration_ or max_iter)
        else:
            model.fit(
                x_train_t.loc[fit_idx].loc[mask],
                train.loc[fit_idx].loc[mask, target],
            )
            best_iter = int(max_iter)

        pred = model.predict(x_train_t.loc[val_idx])
        if target != TARGETS[0]:
            pred = np.maximum(pred, 0.0)
        oof.loc[val_idx] = pred
        fold_iters.append(best_iter)
        gains += model.booster_.feature_importance(importance_type="gain").astype(np.float64)

    gains /= len(split_spec["folds"])
    return oof.to_numpy(dtype=np.float32), fold_iters, gains


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract milestone OOF predictions & feature importances.")
    parser.add_argument("--model", choices=["hvac_all", "v2_nodoy_reg", "p1_calib_core_col07"], required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--p1-dir", type=str, default="/var/tmp/b13902103/ml_reg/p1_work")
    parser.add_argument("--n-jobs", type=int, default=72)
    args = parser.parse_args()

    t0 = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    combined = pd.concat([train, test], ignore_index=True)

    region_map = compute_climate_regions(test)
    splits = {
        "region_load_viewA": build_stratified_view_a_folds(train, region_map, use_targets=True),
        "sep_forward": build_splits(train)["sep_forward"],
    }
    va_idx = splits["region_load_viewA"]["eval_idx"].to_numpy()
    vc_idx = splits["sep_forward"]["eval_idx"].to_numpy()

    if args.model == "hvac_all":
        x_comb = make_features(combined)
        x_tr_base = x_comb.loc[train.index]
        target_cfg = FIXED_300_CFG
        colsample, subsample, subsample_freq = 1.0, 1.0, 0
        x_va_by_target = {t: x_tr_base for t in TARGETS}
        x_vc_by_target = {t: x_tr_base for t in TARGETS}
    elif args.model == "v2_nodoy_reg":
        x_comb, _ = build_v2_nodoy_features(combined)
        x_tr_base = x_comb.loc[train.index]
        target_cfg = TAES_CFG
        colsample, subsample, subsample_freq = 0.8, 0.8, 1
        x_va_by_target = {t: x_tr_base for t in TARGETS}
        x_vc_by_target = {t: x_tr_base for t in TARGETS}
    else:
        p1_dir = Path(args.p1_dir)
        x_comb, _ = build_v2_nodoy_features(combined)
        x_tr_base = x_comb.loc[train.index]
        s1_va_train, s1_va_test = _load_va_stage1_arrays(
            p1_dir / "s1_calib_va_q1.npz",
            p1_dir / "s1_calib_va_q23.npz",
            train_len=len(train),
            test_s1_key="test_mean",
        )
        s1_vc_train = np.load(p1_dir / "s1_calib_vc.npz")["train_oof"].astype(np.float32)
        d_va_comb = _compute_all_s1_derived(np.vstack([s1_va_train, s1_va_test]), combined)
        d_va_train = d_va_comb.loc[train.index]
        d_vc_train = _compute_all_s1_derived(s1_vc_train, train)

        target_cfg = TAES_CFG
        colsample, subsample, subsample_freq = 0.7, 0.8, 1
        x_va_by_target = {
            t: pd.concat([x_tr_base, d_va_train[get_s2_cols(t, "core")]], axis=1) for t in TARGETS
        }
        x_vc_by_target = {
            t: pd.concat([x_tr_base, d_vc_train[get_s2_cols(t, "core")]], axis=1) for t in TARGETS
        }

    va_oof = np.empty((len(va_idx), len(TARGETS)), dtype=np.float32)
    vc_oof = np.empty((len(vc_idx), len(TARGETS)), dtype=np.float32)
    va_iters: dict[str, list[int]] = {}
    vc_iters: dict[str, list[int]] = {}
    top_gain: dict[str, dict] = {}

    for i, t in enumerate(TARGETS):
        max_iter, es_rounds = target_cfg[t]
        x_va_t = x_va_by_target[t]
        va_arr, it_va, gains = _fit_target_oof(
            split_spec=splits["region_load_viewA"],
            x_train_t=x_va_t,
            train=train,
            target=t,
            max_iter=max_iter,
            es_rounds=es_rounds,
            n_jobs=args.n_jobs,
            colsample_bytree=colsample,
            subsample=subsample,
            subsample_freq=subsample_freq,
        )
        vc_arr, it_vc, _ = _fit_target_oof(
            split_spec=splits["sep_forward"],
            x_train_t=x_vc_by_target[t],
            train=train,
            target=t,
            max_iter=max_iter,
            es_rounds=es_rounds,
            n_jobs=args.n_jobs,
            colsample_bytree=colsample,
            subsample=subsample,
            subsample_freq=subsample_freq,
        )
        va_oof[:, i] = va_arr
        vc_oof[:, i] = vc_arr
        va_iters[t] = it_va
        vc_iters[t] = it_vc

        total_g = float(gains.sum())
        order = np.argsort(gains)[::-1]
        cols_t = list(x_va_t.columns)
        top_gain[t] = {
            "total_gain": round(total_g, 2),
            "n_features": len(cols_t),
            "top25": [
                {
                    "feature": cols_t[idx],
                    "gain": round(float(gains[idx]), 2),
                    "share_pct": round(float(gains[idx] / total_g * 100.0) if total_g > 0 else 0.0, 2),
                }
                for idx in order[:25]
            ],
            "all_gains": {cols_t[idx]: round(float(gains[idx]), 2) for idx in order},
        }
        print(f"  [{args.model} | {t}] va_iters={it_va}, vc_iters={it_vc}", flush=True)

    va_scores = scores(train.loc[va_idx], pd.DataFrame(va_oof, index=va_idx, columns=TARGETS))
    vc_scores = scores(train.loc[vc_idx], pd.DataFrame(vc_oof, index=vc_idx, columns=TARGETS))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{args.model}_oof.npz"
    meta_path = out_dir / f"{args.model}_meta.json"
    np.savez(npz_path, va_idx=va_idx, va_oof=va_oof, vc_idx=vc_idx, vc_oof=vc_oof)

    meta = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t0, 2),
        "view_a_scores": {k: round(v, 5) for k, v in va_scores.items()},
        "view_c_scores": {k: round(v, 5) for k, v in vc_scores.items()},
        "va_iters": va_iters,
        "vc_iters": vc_iters,
        "feature_importance_gain": top_gain,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[{args.model}] VA={meta['view_a_scores']} | VC={meta['view_c_scores']} | {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
