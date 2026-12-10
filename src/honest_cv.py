"""Honest validation harness: inner early stopping and leaderboard-agreement check across CV views.

The legacy TAES protocol early-stops on the validation fold that is then scored, which makes OOF
scores optimistic. This module re-scores the LB-submitted feature configurations under:

* ES mode ``val``: legacy behaviour (early stopping on the scored fold) for reference.
* ES mode ``inner``: early stopping on an inner split carved from the fit rows only, chosen to
  mirror the outer task, then refit on all fit rows with that iteration count.

Views (all on train.csv only):

* ``A``: region-load stratified View A (val = Q1 rows of held-out households; others' Q1 in fit).
* ``B``: Q2–Q3 -> Q1 (no household has same-season targets in fit; cold-season extrapolation).
* ``C``: Jan–Aug -> September (forward in time).
* ``D``: Jan + Jun–Sep -> Feb–May (time block; Feb–May is the most test-like period by adversarial
  validation, see communications/experiments/2026-12-10-postprocess-refit-av.md). No household has
  same-period targets in fit, as in the real task.
* ``E``: household-masked Feb–May: 5 folds over households active by May; fold households lose all
  Jan–May rows from fit (they are seen only in summer) and are scored on Feb–May. Other households'
  Feb–May rows stay in fit, so same-period cross-household information is available (optimistic).

Usage::

    python src/honest_cv.py run --config v2_nodoy_reg --views A,B,C --modes val,inner \
        --out-dir results/honest_cv --n-jobs 36
    python src/honest_cv.py report --out-dir results/honest_cv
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
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from hvac_features_experiment import make_features
    from fe_v3_experiment import assemble_recipe, build_v3_feature_store
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS, features, scores
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.hvac_features_experiment import make_features
    from src.fe_v3_experiment import assemble_recipe, build_v3_feature_store

# Legacy TAES budget: (max_iter, es_rounds); cooling stays fixed at 400 trees in every mode.
TAES_CFG = {
    "indoor_temperature": (2000, 50),
    "cooling_energy": (400, 0),
    "heating_energy": (2000, 50),
    "fan_energy": (2000, 50),
}
REG = {"colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1}
NOREG = {"colsample_bytree": 1.0, "subsample": 1.0, "subsample_freq": 0}

# Feature configurations that were actually submitted, with their best public LB score.
# hvac_all LB is the 5-fold TAES submission (viewA_5fold_es); baseline LB is the single 300-tree model.
CONFIGS: dict[str, dict] = {
    "baseline": {"cols": "baseline", "params": NOREG, "lb": 2.15367},
    "hvac_all": {"cols": "hvac_all", "params": NOREG, "lb": 2.10320},
    "all_v2": {"recipe": dict(impute=False, climate=False, hhprof="combined", keep_doy=True),
               "params": NOREG, "lb": 1.91667},
    "v3_q4_doy_reg": {"recipe": dict(impute=True, climate=False, hhprof="q4", keep_doy=True),
                      "params": REG, "lb": 1.90012},
    "v2_nodoy_reg": {"recipe": dict(impute=False, climate=False, hhprof="combined", keep_doy=False),
                     "params": REG, "lb": 1.84887},
    "v3_clim_q4_nodoy_reg": {"recipe": dict(impute=True, climate=True, hhprof="q4", keep_doy=False),
                             "params": REG, "lb": 1.84985},
    # Ablation of the remaining seasonal-phase feature in the locked base (Kaggle ref 59448881).
    "v2_nodoy_nocos_reg": {"recipe": dict(impute=False, climate=False, hhprof="combined", keep_doy=False),
                           "drop": ["doy_cos"], "params": REG, "lb": 1.85682},
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    return train, test


def build_matrix(name: str, train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Return the train feature matrix for a configuration (index aligned with train)."""
    cfg = CONFIGS[name]
    store = build_v3_feature_store(train, test)
    if "recipe" in cfg:
        x_train, _, cols = assemble_recipe(store, **cfg["recipe"])
    else:
        x_raw = store["x_raw"]
        sample = train.head(50)
        cols = list(features(sample).columns if cfg["cols"] == "baseline" else make_features(sample).columns)
        x_train = x_raw.loc[store["train_idx"], cols]
    drop = cfg.get("drop", [])
    x_train = x_train[[c for c in x_train.columns if c not in drop]]
    x_train.index = train.index
    return x_train


def build_views(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, list[dict]]:
    """Each fold: fit_idx, val_idx, inner_fit_idx, inner_val_idx (inner split uses fit rows only)."""
    ts = pd.to_datetime(train["timestamp"], utc=True)
    q1 = (ts < "2017-04-01").to_numpy()
    apr = ((ts >= "2017-04-01") & (ts < "2017-05-01")).to_numpy()
    aug = ((ts >= "2017-08-01") & (ts < "2017-09-01")).to_numpy()
    sep = (ts >= "2017-09-01").to_numpy()
    idx = train.index.to_numpy()

    region_map = compute_climate_regions(test)
    va = build_stratified_view_a_folds(train, region_map, use_targets=True)
    folds_a = []
    n_a = len(va["folds"])
    hh = train["household_id"].to_numpy()
    for k, f in enumerate(va["folds"]):
        inner_hh = va["folds"][(k + 1) % n_a]["val_hh"]
        fit_mask = np.zeros(len(train), bool)
        fit_mask[train.index.get_indexer(f["fit_idx"])] = True
        inner_val = fit_mask & q1 & np.isin(hh, inner_hh)
        folds_a.append({
            "fold": k,
            "fit_idx": f["fit_idx"].to_numpy(),
            "val_idx": f["val_idx"].to_numpy(),
            "inner_fit_idx": idx[fit_mask & ~inner_val],
            "inner_val_idx": idx[inner_val],
        })

    feb_may = ((ts >= "2017-02-01") & (ts < "2017-06-01")).to_numpy()
    jan_may = (ts < "2017-06-01").to_numpy()
    jun = ((ts >= "2017-06-01") & (ts < "2017-07-01")).to_numpy()
    fit_d = ~feb_may
    folds_d = [{
        "fold": 0,
        "fit_idx": idx[fit_d],
        "val_idx": idx[feb_may],
        "inner_fit_idx": idx[fit_d & ~jun],
        "inner_val_idx": idx[jun],
    }]
    hh_fm = np.array(sorted(set(hh[feb_may])))
    reg = np.array([region_map.get(int(h), -1) for h in hh_fm])
    order_e = hh_fm[np.lexsort((hh_fm, reg))]
    fold_of = {int(h): i % 5 for i, h in enumerate(order_e)}
    folds_e = []
    for k in range(5):
        val_hh = [h for h, f in fold_of.items() if f == k]
        inner_hh = [h for h, f in fold_of.items() if f == (k + 1) % 5]
        in_val = np.isin(hh, val_hh)
        in_inner = np.isin(hh, inner_hh)
        fit_mask = ~(in_val & jan_may)
        folds_e.append({
            "fold": k,
            "fit_idx": idx[fit_mask],
            "val_idx": idx[in_val & feb_may],
            "inner_fit_idx": idx[fit_mask & ~(in_inner & jan_may)],
            "inner_val_idx": idx[fit_mask & in_inner & feb_may],
        })

    fit_b = ~q1
    folds_b = [{
        "fold": 0,
        "fit_idx": idx[fit_b],
        "val_idx": idx[q1],
        "inner_fit_idx": idx[fit_b & ~apr],
        "inner_val_idx": idx[apr],
    }]
    fit_c = ~sep
    folds_c = [{
        "fold": 0,
        "fit_idx": idx[fit_c],
        "val_idx": idx[sep],
        "inner_fit_idx": idx[fit_c & ~aug],
        "inner_val_idx": idx[aug],
    }]
    for folds in (folds_a, folds_b, folds_c, folds_d, folds_e):
        for f in folds:
            assert np.intersect1d(f["fit_idx"], f["val_idx"]).size == 0
            assert np.isin(f["inner_fit_idx"], f["fit_idx"]).all()
            assert np.isin(f["inner_val_idx"], f["fit_idx"]).all()
            assert np.intersect1d(f["inner_fit_idx"], f["inner_val_idx"]).size == 0
    return {"A": folds_a, "B": folds_b, "C": folds_c, "D": folds_d, "E": folds_e}


def _model(n_estimators: int, params: dict, n_jobs: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        force_col_wise=True,
        verbosity=-1,
        n_jobs=n_jobs,
        random_state=42,
        **params,
    )


def fit_predict_fold(x: pd.DataFrame, train: pd.DataFrame, fold: dict, mode: str,
                     params: dict, n_jobs: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """Train per-target L1 LightGBM for one fold; return val predictions and iteration counts."""
    preds, iters = {}, {}
    x_val = x.loc[fold["val_idx"]]
    for target in TARGETS:
        max_iter, es = TAES_CFG[target]
        y = train[target]
        fit = fold["fit_idx"][y.loc[fold["fit_idx"]].notna().to_numpy()]
        if es == 0:
            n_iter = max_iter
            mdl = _model(n_iter, params, n_jobs).fit(x.loc[fit], y.loc[fit])
        elif mode == "val":
            ev = fold["val_idx"][y.loc[fold["val_idx"]].notna().to_numpy()]
            mdl = _model(max_iter, params, n_jobs)
            mdl.fit(x.loc[fit], y.loc[fit], eval_set=[(x.loc[ev], y.loc[ev])], eval_metric="l1",
                    callbacks=[lgb.early_stopping(es, verbose=False)])
            n_iter = int(mdl.best_iteration_ or max_iter)
        elif mode == "inner":
            ifit = fold["inner_fit_idx"][y.loc[fold["inner_fit_idx"]].notna().to_numpy()]
            iev = fold["inner_val_idx"][y.loc[fold["inner_val_idx"]].notna().to_numpy()]
            probe = _model(max_iter, params, n_jobs)
            probe.fit(x.loc[ifit], y.loc[ifit], eval_set=[(x.loc[iev], y.loc[iev])], eval_metric="l1",
                      callbacks=[lgb.early_stopping(es, verbose=False)])
            n_iter = int(probe.best_iteration_ or max_iter)
            mdl = _model(n_iter, params, n_jobs).fit(x.loc[fit], y.loc[fit])
        else:
            raise ValueError(mode)
        p = mdl.predict(x_val, num_iteration=n_iter)
        preds[target] = p if target == TARGETS[0] else np.maximum(p, 0.0)
        iters[target] = n_iter
    return pd.DataFrame(preds, index=x_val.index), iters


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test = load_data()
    t0 = time.time()
    x = build_matrix(args.config, train, test)
    views = build_views(train, test)
    print(f"[{args.config}] features={x.shape[1]} built in {time.time() - t0:.1f}s", flush=True)
    for view in args.views.split(","):
        for mode in args.modes.split(","):
            out_path = out_dir / f"{args.config}__{view}__{mode}.json"
            if out_path.exists() and not args.overwrite:
                print(f"skip {out_path.name}", flush=True)
                continue
            t1 = time.time()
            oof, fold_scores, fold_iters = [], [], []
            for fold in views[view]:
                pred, iters = fit_predict_fold(x, train, fold, mode, CONFIGS[args.config]["params"], args.n_jobs)
                oof.append(pred)
                fold_scores.append(scores(train.loc[pred.index], pred)["weighted_mae"])
                fold_iters.append(iters)
                print(f"  {args.config} {view} {mode} fold {fold['fold']}: "
                      f"{fold_scores[-1]:.5f} iters={iters}", flush=True)
            oof_df = pd.concat(oof).sort_index()
            pooled = scores(train.loc[oof_df.index], oof_df)
            res = {
                "config": args.config,
                "view": view,
                "mode": mode,
                "n_features": int(x.shape[1]),
                "pooled": {k: round(v, 5) for k, v in pooled.items()},
                "fold_weighted": [round(v, 5) for v in fold_scores],
                "fold_iters": fold_iters,
                "lb": CONFIGS[args.config]["lb"],
                "elapsed_sec": round(time.time() - t1, 1),
            }
            out_path.write_text(json.dumps(res, indent=2))
            print(f"=> {args.config} {view} {mode}: {pooled['weighted_mae']:.5f} "
                  f"({res['elapsed_sec']}s)", flush=True)


def _rank_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    spearman = float(np.corrcoef(ra, rb)[0, 1])
    n, conc, disc = len(a), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            conc += s > 0
            disc += s < 0
    kendall = float((conc - disc) / max(conc + disc, 1))
    return spearman, kendall


def report(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*__*__*.json"))]
    if not rows:
        raise SystemExit("no results")
    df = pd.DataFrame([{
        "config": r["config"], "view": r["view"], "mode": r["mode"], "lb": r["lb"],
        "wmae": r["pooled"]["weighted_mae"], **{t: r["pooled"][t] for t in TARGETS},
    } for r in rows])
    table = df.pivot_table(index="config", columns=["view", "mode"], values="wmae")
    table.columns = [f"{v}_{m}" for v, m in table.columns]
    order = [c for c in CONFIGS if c in table.index]
    table = table.loc[order]
    table.insert(0, "LB", [CONFIGS[c]["lb"] for c in order])
    print(table.round(5).to_string())

    lb_mask = table["LB"].notna()
    agree = {}
    for col in table.columns[1:]:
        sub = table.loc[lb_mask, ["LB", col]].dropna()
        if len(sub) < 3:
            continue
        sp, kd = _rank_corr(sub[col].to_numpy(), sub["LB"].to_numpy())
        pear = float(np.corrcoef(sub[col], sub["LB"])[0, 1])
        agree[col] = {"n": len(sub), "spearman": round(sp, 3), "kendall": round(kd, 3),
                                "pearson": round(pear, 3)}
    print("\nAgreement with public LB (LB-scored configs only):")
    print(pd.DataFrame(agree).T.to_string())

    # The decisive pair: dayofyear removal improved LB by 0.05 while View A said the opposite.
    pair = ("v3_q4_doy_reg", "v2_nodoy_reg")
    if all(p in table.index for p in pair):
        print("\nDelta nodoy - doy (LB = %.5f):" % (CONFIGS[pair[1]]["lb"] - CONFIGS[pair[0]]["lb"]))
        print((table.loc[pair[1]] - table.loc[pair[0]]).drop("LB").round(5).to_string())

    per_target = df.pivot_table(index="config", columns=["view", "mode"], values=TARGETS).round(5)
    summary = {
        "wmae_table": table.to_dict(orient="index"),
        "lb_agreement": agree,
        "per_target": {f"{t}|{v}|{m}": per_target[(t, v, m)].dropna().to_dict()
                       for (t, v, m) in per_target.columns},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {out_dir / 'summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", choices=list(CONFIGS), required=True)
    r.add_argument("--views", default="A,B,C")
    r.add_argument("--modes", default="val,inner")
    r.add_argument("--out-dir", default=str(ROOT / "results/honest_cv"))
    r.add_argument("--n-jobs", type=int, default=8)
    r.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--out-dir", default=str(ROOT / "results/honest_cv"))
    args = parser.parse_args()
    run(args) if args.cmd == "run" else report(args)


if __name__ == "__main__":
    main()
