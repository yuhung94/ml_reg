"""Proxy experiment: does a full-data refit beat the current 5-fold-model average for test? (2026-12-10)

Every pipeline stage predicts test by averaging the 5 View-A fold models. Each of those
models misses the Q1 winter rows of 1/5 of the 66 Q1 households. A full refit would use all
of them. This script measures that effect on View A with a nested design:

for an outer fold k (val_k = Q1 rows of the fold-k households, fit_k = its fit rows):
  foldavg4 : average of 4 sub-models, sub-model j trained on fit_k minus val_j (j != k)
             -> mimics the current test procedure (each model misses one more fold of winter)
  single   : mean MAE of the individual sub-models
  full_s0  : one model trained on all of fit_k (seed 0)
  full_s01 : average of full models with seeds 0 and 1 (seed averaging on top of refit)
All models use the P4 XGBoost settings with a fixed tree count (iter_mean of the P4 run),
so only the training data and seeds differ.

Run (one job per target / outer fold):
  OMP_NUM_THREADS=36 .venv/bin/python src/refit_proxy.py --target heat_nohh --folds 0,1,2,3,4 \
      --work-root /var/tmp/b13902103/agy_scratch --n-jobs 36 --out results/refit_proxy
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_features import build_gbdt_target_data, detect_cat_cols, load_p4_context, prep_for_xgboost  # noqa: E402

# target key -> (P4 target, design matrix key, sym_nohh depth rule, fixed trees from P4 xgboost summary iter_mean)
SPEC = {
    "indoor": ("indoor_temperature", "x_va", False, 1645),
    "heat_whh": ("heating_energy", "x_whh_va", False, 1496),
    "heat_nohh": ("heating_energy", "x_nohh_va", True, 952),
}


def fit_predict(x_tr, y, fit_rows, pred_rows, cat_cols, sym_nohh, n_trees, seed, n_jobs):
    import xgboost as xgb

    fr = fit_rows[np.isfinite(y[fit_rows])]
    xf, xp = prep_for_xgboost([x_tr.loc[fr], x_tr.loc[pred_rows]], cat_cols)
    mdl = xgb.XGBRegressor(
        objective="reg:absoluteerror", tree_method="hist", enable_categorical=True,
        max_cat_to_onehot=8, max_cat_threshold=32, max_bin=256, n_estimators=n_trees,
        learning_rate=0.04, max_depth=6 if sym_nohh else 7, min_child_weight=50,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0, reg_alpha=1.0,
        n_jobs=n_jobs, random_state=seed, verbosity=0,
    )
    mdl.fit(xf, y[fr], verbose=False)
    return mdl.predict(xp).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=list(SPEC), required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--n-jobs", type=int, default=36)
    ap.add_argument("--out", default="results/refit_proxy")
    a = ap.parse_args()

    tgt, xkey, sym, n_trees = SPEC[a.target]
    ctx = load_p4_context(a.work_root)
    data = build_gbdt_target_data(ctx, tgt)
    x_tr = data[xkey]
    cat_cols = detect_cat_cols(x_tr)
    y = ctx.train[tgt].to_numpy(dtype=np.float64)
    folds = ctx.va_split["folds"]
    vals = [f["val_idx"].to_numpy() for f in folds]
    clip = (lambda p: np.clip(p, 0.0, 60.0)) if tgt != "indoor_temperature" else (lambda p: p)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for k in [int(s) for s in a.folds.split(",")]:
        t0 = time.time()
        fit_k = folds[k]["fit_idx"].to_numpy()
        val_k = vals[k]
        ok = np.isfinite(y[val_k])
        yv = y[val_k][ok]
        mae = lambda p: float(np.mean(np.abs(yv - clip(p)[ok])))
        subs = []
        for j in range(len(folds)):
            if j == k:
                continue
            fit_kj = np.setdiff1d(fit_k, vals[j], assume_unique=False)
            subs.append(fit_predict(x_tr, y, fit_kj, val_k, cat_cols, sym, n_trees, 42 + j, a.n_jobs))
            print(f"[{a.target} k={k}] sub j={j} rows={fit_kj.size} mae={mae(subs[-1]):.5f} ({time.time()-t0:.0f}s)", flush=True)
        full0 = fit_predict(x_tr, y, fit_k, val_k, cat_cols, sym, n_trees, 42, a.n_jobs)
        full1 = fit_predict(x_tr, y, fit_k, val_k, cat_cols, sym, n_trees, 1042, a.n_jobs)
        res = {
            "target": a.target, "fold": k, "n_val": int(ok.sum()), "n_trees": n_trees,
            "single_mean": float(np.mean([mae(s) for s in subs])),
            "foldavg4": mae(np.mean(subs, axis=0)),
            "full_s0": mae(full0),
            "full_s1": mae(full1),
            "full_s01": mae(0.5 * (full0 + full1)),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(json.dumps(res), flush=True)
        (out / f"{a.target}_fold{k}.json").write_text(json.dumps(res, indent=2))
        np.savez(out / f"{a.target}_fold{k}.npz", val_idx=val_k, subs=np.stack(subs).astype(np.float32),
                 full0=full0.astype(np.float32), full1=full1.astype(np.float32))


if __name__ == "__main__":
    main()
