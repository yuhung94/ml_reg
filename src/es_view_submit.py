"""Submissions that differ only in which validation view chose the tree counts (2026-12-10).

For one honest_cv configuration, train one LightGBM L1 model per target on ALL train rows with
n_estimators = mean early-stopping iteration of a view's folds (ES on the validation fold, mode
``val``), then predict test. Everything else (features, params, seed) is identical, so the LB
difference between the files only reflects the view used for early stopping:

  A : region-load View A (Q1 rows of held-out households)      results/honest_cv/<cfg>__A__val.json
  D : time block Jan + Jun–Sep -> Feb–May                      results/honest_cv_de/<cfg>__D__val.json
  E : household-masked Feb–May                                 results/honest_cv_de/<cfg>__E__val.json

Run:
  OMP_NUM_THREADS=32 .venv/bin/python src/es_view_submit.py --config v2_nodoy_reg --views A,D,E --n-jobs 32
Output: submissions/esview_<cfg>_<view>.csv and results/honest_cv_de/esview_<cfg>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from honest_cv import CONFIGS, TARGETS, _model, load_data  # noqa: E402
from fe_v3_experiment import assemble_recipe, build_v3_feature_store  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = {"A": ROOT / "results/honest_cv", "D": ROOT / "results/honest_cv_de", "E": ROOT / "results/honest_cv_de"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="v2_nodoy_reg")
    ap.add_argument("--views", default="A,D,E")
    ap.add_argument("--n-jobs", type=int, default=32)
    a = ap.parse_args()
    cfg = CONFIGS[a.config]
    assert "recipe" in cfg, "only recipe configs are supported"
    train, test = load_data()
    store = build_v3_feature_store(train, test)
    x_tr, x_te, _ = assemble_recipe(store, **cfg["recipe"])
    drop = cfg.get("drop", [])
    x_tr = x_tr[[c for c in x_tr.columns if c not in drop]]
    x_te = x_te[x_tr.columns]
    x_tr.index = train.index
    report = {}
    for v in a.views.split(","):
        res = json.loads((SRC[v] / f"{a.config}__{v}__val.json").read_text())
        iters = {t: int(round(np.mean([f[t] for f in res["fold_iters"]]))) for t in TARGETS}
        out = pd.DataFrame({"id": test["id"].to_numpy()})
        for t in TARGETS:
            ok = train[t].notna().to_numpy()
            mdl = _model(iters[t], cfg["params"], a.n_jobs).fit(x_tr.loc[ok], train.loc[ok, t])
            p = mdl.predict(x_te)
            out[t] = p if t == TARGETS[0] else np.maximum(p, 0.0)
        assert np.isfinite(out[TARGETS].to_numpy()).all()
        path = ROOT / f"submissions/esview_{a.config}_{v}.csv"
        out.to_csv(path, index=False)
        report[v] = {"iters": iters, "view_cv": res["pooled"]["weighted_mae"],
                     "test_means": {t: round(float(out[t].mean()), 4) for t in TARGETS}, "file": str(path.relative_to(ROOT))}
        print(v, json.dumps(report[v]), flush=True)
    (ROOT / f"results/honest_cv_de/esview_{a.config}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
