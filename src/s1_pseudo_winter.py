"""Stage 1 heating with synthetic winter rows (pseudo labels) for households lacking winter data.

Usage:
    ES_MODE=inner python src/s1_pseudo_winter.py --teacher {none,nohh,donor,phys,blend} \
        --out-dir DIR [--weights 0.5,1.0] [--test-stride 4] [--n-jobs 48]

Student: the routed Stage 1 heating model WITH household_id (86 columns, L1 LightGBM,
TAES 2000 trees / 50 rounds, colsample 0.8, subsample 0.8; early stopping per ES_MODE, pseudo
rows join the ES fit and the refit but never the ES eval set).

Synthetic rows ("pseudo rows") use the households' own real winter inputs:
  - test Q4 rows (every --test-stride-th row) of the households with no Q1 rows in the fold's
    fit set (the 134 non-Q1 households; in VA_SM also the held-out households);
  - VA_SM only: the masked Jan-May train rows of the held-out households (inputs only).
Labels come from a teacher fitted on the fold's fit rows only:
  nohh  : no-ID symmetric L1 LightGBM (make_symmetric_nohh_df, 375 trees, colsample 0.7)
  donor : with-ID L1 LightGBM (375 trees, colsample 0.8) predicting each pseudo row with its
          household_id swapped to each of the k=5 nearest donor households (Q1 households in the
          fit set, same climate region when >= 5 exist; distance on standardized per-household
          fingerprints + leak-free summer cooling slope), averaged
  phys  : k_hh * max(0, HeatSetpoint - Outdoor), k_hh = (sum heat_hh + M k_region) /
          (sum hdh_hh + M) over the fit rows, M = 500 degree-steps, clipped to [0, 60]
  blend : mean of the three
Views: View A (Q1 households held out; in `va` they also get synthetic rows, in `va_fix` the
scored households get none, matching test time where Q1 households get no synthetic rows), VA_SM (held-out households keep Jun-Sep rows, Jan-May
masked; mirrors the non-Q1 test households), View C (September).
Writes DIR/<teacher>.json and DIR/<teacher>_preds.npz.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import es_policy
    from baseline import ROOT
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from dag_p2_stage2 import _make_lgb_regressor, build_routed_exog_features
    from p3_kalman_symmetry_pseudo import (
        HH_FINGERPRINT_COLS,
        build_summer_masked_view_a_folds,
        compute_sym_cool_per_deg,
        make_symmetric_nohh_df,
    )
    from stage1_ablation import compute_audit_b_test_gap
except ImportError:
    from src import es_policy
    from src.baseline import ROOT
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.dag_p2_stage2 import _make_lgb_regressor, build_routed_exog_features
    from src.p3_kalman_symmetry_pseudo import (
        HH_FINGERPRINT_COLS,
        build_summer_masked_view_a_folds,
        compute_sym_cool_per_deg,
        make_symmetric_nohh_df,
    )
    from src.stage1_ablation import compute_audit_b_test_gap

TGT = "heating_energy"
MAX_ITER, ES_ROUNDS = 2000, 50
TEACHER_TREES = 375
PHYS_M = 500.0
Y_MAX = 60.0
K_DONOR = 5
HH_CONST_FP = ["hh_peak_utc_hour", "hh_cool_sp_mean", "hh_heat_sp_mean", "hh_deadband_med",
               "hh_cool_sp_std", "hh_heat_sp_std", "hh_outdoor_mean"]
TEACHERS = ("none", "nohh", "donor", "phys", "blend")
BINS = [(-99, 20), (20, 25), (25, 35), (35, 50), (50, 200)]


def _hdh(df: pd.DataFrame) -> np.ndarray:
    h = (df["Indoor_HeatSetpoint"] - df["Outdoor_Temperature"]).to_numpy(dtype=np.float64)
    return np.where(np.isfinite(h), np.maximum(h, 0.0), 0.0)


class Ctx:
    """Data shared by all folds."""

    def __init__(self, n_jobs: int, test_stride: int):
        self.n_jobs = n_jobs
        self.train = pd.read_csv(ROOT / "data/raw/train.csv")
        self.test = pd.read_csv(ROOT / "data/raw/test.csv")
        x_tr, x_te, routed = build_routed_exog_features(self.train, self.test)
        self.cols = routed[TGT]
        assert "household_id" in self.cols
        self.x_tr, self.x_te = x_tr[self.cols], x_te[self.cols]
        self.region_map = compute_climate_regions(self.test)
        self.xn_tr = make_symmetric_nohh_df(x_tr, self.cols, self.train["household_id"], self.region_map, True, True)
        self.xn_te = make_symmetric_nohh_df(x_te, self.cols, self.test["household_id"], self.region_map, True, True)
        assert "household_id" not in self.xn_tr.columns
        self.y = self.train[TGT].to_numpy(dtype=np.float64)
        self.hh_tr = self.train["household_id"].to_numpy(dtype=int)
        self.hh_te = self.test["household_id"].to_numpy(dtype=int)
        self.t_tr = self.train["Outdoor_Temperature"].to_numpy(dtype=np.float64)
        self.hdh_tr, self.hdh_te = _hdh(self.train), _hdh(self.test)
        ts = pd.to_datetime(self.train["timestamp"], utc=True)
        self.pre_june = (ts < "2017-06-01").to_numpy()
        self.is_q1_row = (ts < "2017-04-01").to_numpy()
        self.q1_hhs = set(int(h) for h in self.hh_tr[self.is_q1_row])
        self.te_stride = np.zeros(len(self.test), dtype=bool)
        self.te_stride[::test_stride] = True
        # per-household constant fingerprints (inputs only; identical on train and test rows)
        fp = pd.concat([x_tr[HH_CONST_FP].assign(hh=self.hh_tr), x_te[HH_CONST_FP].assign(hh=self.hh_te)])
        self.fp = fp.groupby("hh")[HH_CONST_FP].first().astype(float)
        self.splits = {  # va_fix: same folds as va, synthetic rows only for non-scored households
            "va": build_stratified_view_a_folds(self.train, self.region_map, use_targets=True),
            "vasm": build_summer_masked_view_a_folds(self.train, self.region_map),
            "vc": build_splits(self.train)["sep_forward"],
        }
        self.splits["va_fix"] = self.splits["va"]


def pseudo_rows(ctx: Ctx, view: str, fold: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_row_positions, test_row_positions, target_households) for a fold's pseudo set."""
    fit = np.asarray(fold["fit_idx"])
    fit_q1 = set(int(h) for h in ctx.hh_tr[fit[ctx.is_q1_row[fit]]])
    targets = np.array(sorted(set(int(h) for h in np.unique(ctx.hh_te)) - fit_q1))
    tr_pos = np.array([], dtype=int)
    if view == "va_fix":  # scored households get no synthetic rows (as the Q1 households at test time)
        targets = np.setdiff1d(targets, np.array([int(h) for h in fold["val_hh"]]))
    if view == "vasm":
        val_hh = np.array([int(h) for h in fold["val_hh"]])
        tr_pos = np.flatnonzero(np.isin(ctx.hh_tr, val_hh) & ctx.pre_june)
        assert not np.isin(tr_pos, fit).any(), "masked rows leaked into fit"
    te_pos = np.flatnonzero(np.isin(ctx.hh_te, targets) & ctx.te_stride)
    return tr_pos, te_pos, targets


def _fit_fixed(x: pd.DataFrame, y: np.ndarray, colsample: float, n_jobs: int):
    m = _make_lgb_regressor(n_estimators=TEACHER_TREES, colsample=colsample, n_jobs=n_jobs)
    m.fit(x, y)
    return m


def teacher_nohh(ctx: Ctx, fit: np.ndarray, tr_pos, te_pos) -> np.ndarray:
    m = _fit_fixed(ctx.xn_tr.iloc[fit], ctx.y[fit], 0.7, ctx.n_jobs)
    xp = pd.concat([ctx.xn_tr.iloc[tr_pos], ctx.xn_te.iloc[te_pos]], ignore_index=True)
    return m.predict(xp)


def _donor_map(ctx: Ctx, fit: np.ndarray, targets: np.ndarray) -> dict[int, list[int]]:
    fit_q1 = sorted(set(int(h) for h in ctx.hh_tr[fit[ctx.is_q1_row[fit]]]))
    hh_all = np.array(sorted(set(fit_q1) | set(int(t) for t in targets)))
    feat = ctx.fp.loc[hh_all].copy()
    feat["cool_slope"] = compute_sym_cool_per_deg(ctx.train, ctx.train.index[fit], [pd.Series(hh_all)])[0]
    z = ((feat - feat.mean()) / feat.std(ddof=0).replace(0, 1)).fillna(0.0)
    reg = {h: ctx.region_map.get(h, 0) for h in hh_all}
    out = {}
    for t in targets:
        t = int(t)
        cand = [h for h in fit_q1 if h != t and reg[h] == reg[t]]
        if len(cand) < K_DONOR:
            cand = [h for h in fit_q1 if h != t]
        d = np.sqrt(((z.loc[cand].to_numpy() - z.loc[t].to_numpy()) ** 2).sum(axis=1))
        out[t] = [cand[i] for i in np.argsort(d)[:K_DONOR]]
    return out


def teacher_donor(ctx: Ctx, fit: np.ndarray, tr_pos, te_pos, targets) -> tuple[np.ndarray, dict]:
    m = _fit_fixed(ctx.x_tr.iloc[fit], ctx.y[fit], 0.8, ctx.n_jobs)
    dmap = _donor_map(ctx, fit, targets)
    fit_q1 = set(int(h) for h in ctx.hh_tr[fit[ctx.is_q1_row[fit]]])
    assert all(d in fit_q1 for ds in dmap.values() for d in ds), "donor without Q1 fit rows"
    xp = pd.concat([ctx.x_tr.iloc[tr_pos], ctx.x_te.iloc[te_pos]], ignore_index=True)
    hh_p = np.concatenate([ctx.hh_tr[tr_pos], ctx.hh_te[te_pos]])
    cat = xp["household_id"].dtype
    pred = np.zeros(len(xp))
    for k in range(K_DONOR):
        donor = np.array([dmap[int(h)][k] for h in hh_p])
        xk = xp.copy()
        xk["household_id"] = pd.Categorical(donor, dtype=cat)
        pred += m.predict(xk)
    return pred / K_DONOR, dmap


def teacher_phys(ctx: Ctx, fit: np.ndarray, tr_pos, te_pos) -> np.ndarray:
    fi = fit[np.isfinite(ctx.y[fit])]
    y, h, hh = ctx.y[fi], ctx.hdh_tr[fi], ctx.hh_tr[fi]
    reg = pd.Series(hh).map(ctx.region_map).fillna(0).astype(int).to_numpy()
    k_glob = y.sum() / max(h.sum(), 1e-9)
    df = pd.DataFrame({"hh": hh, "reg": reg, "y": y, "h": h})
    k_reg = (df.groupby("reg")["y"].sum() / df.groupby("reg")["h"].sum().clip(lower=1e-9)).to_dict()
    g = df.groupby("hh").agg(y=("y", "sum"), h=("h", "sum"))
    k_hh = {}
    for hid, r in g.iterrows():
        kr = k_reg.get(ctx.region_map.get(int(hid), 0), k_glob)
        k_hh[int(hid)] = (r["y"] + PHYS_M * kr) / (r["h"] + PHYS_M)

    def _k(hids):
        return np.array([k_hh.get(int(x), k_reg.get(ctx.region_map.get(int(x), 0), k_glob)) for x in hids])

    lab = np.concatenate([_k(ctx.hh_tr[tr_pos]) * ctx.hdh_tr[tr_pos], _k(ctx.hh_te[te_pos]) * ctx.hdh_te[te_pos]])
    return np.clip(lab, 0.0, Y_MAX)


def fit_student(ctx: Ctx, split: dict, fold: dict, xp: pd.DataFrame | None, yp: np.ndarray | None, w: float):
    fit, val = np.asarray(fold["fit_idx"]), np.asarray(fold["val_idx"])
    fit_v = fit[np.isfinite(ctx.y[fit])]
    val_v = val[np.isfinite(ctx.y[val])]
    es_fit, es_val, keep = es_policy.es_rows(split, fold, fit_v, val_v)

    def _xy(rows):
        x, y, sw = ctx.x_tr.iloc[rows], ctx.y[rows], np.ones(len(rows))
        if xp is not None:
            x = pd.concat([x, xp], ignore_index=True)
            y = np.concatenate([y, yp])
            sw = np.concatenate([sw, np.full(len(yp), w)])
        return x, y, sw

    m = _make_lgb_regressor(n_estimators=MAX_ITER, colsample=0.8, n_jobs=ctx.n_jobs)
    import lightgbm as lgb
    x, y, sw = _xy(es_fit)
    m.fit(x, y, sample_weight=sw, eval_set=[(ctx.x_tr.iloc[es_val], ctx.y[es_val])], eval_metric="l1",
          callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
    best = int(m.best_iteration_ or MAX_ITER)
    if keep is not None:
        m.set_params(n_estimators=best)
        x, y, sw = _xy(fit_v)
        m.fit(x, y, sample_weight=sw)
    return m, best


def _bins(y: np.ndarray, p: np.ndarray, t: np.ndarray) -> list[dict]:
    out = []
    for lo, hi in BINS:
        m = (t >= lo) & (t < hi) & np.isfinite(y)
        out.append({"bin": f"[{lo},{hi})", "n": int(m.sum()), "mae": round(float(np.abs(y[m] - p[m]).mean()), 5),
                    "bias": round(float((p[m] - y[m]).mean()), 4)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", choices=TEACHERS, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--weights", default="0.5,1.0")
    ap.add_argument("--test-stride", type=int, default=4)
    ap.add_argument("--n-jobs", type=int, default=48)
    ap.add_argument("--views", default="va,vasm,vc")
    ap.add_argument("--max-folds", type=int, default=0, help="smoke test: only the first N folds per view")
    args = ap.parse_args()
    t0 = time.time()
    ctx = Ctx(args.n_jobs, args.test_stride)
    weights = [0.0] if args.teacher == "none" else [float(w) for w in args.weights.split(",")]
    views = [v for v in args.views.split(",") if v]
    print(f"[{args.teacher}] init {time.time() - t0:.0f}s es_mode={es_policy.mode()} weights={weights}", flush=True)

    res: dict = {"teacher": args.teacher, "es_mode": es_policy.mode(), "test_stride": args.test_stride,
                 "weights": weights, "views": {}, "teacher_quality": {}, "donors": {}}
    arrays: dict = {}
    te_acc = {w: [] for w in weights}
    for view in views:
        split = ctx.splits[view]
        folds = split["folds"][: args.max_folds] if args.max_folds else split["folds"]
        eval_idx = np.concatenate([np.asarray(f["val_idx"]) for f in folds])
        oof = {w: pd.Series(np.nan, index=eval_idx) for w in weights}
        iters = {w: [] for w in weights}
        tq = []
        for fi, fold in enumerate(folds):
            fit = np.asarray(fold["fit_idx"])
            xp = yp = None
            if args.teacher != "none":
                tr_pos, te_pos, targets = pseudo_rows(ctx, view, fold)
                assert not np.isin(tr_pos, fit).any()
                labs = {}
                if args.teacher in ("nohh", "blend"):
                    labs["nohh"] = teacher_nohh(ctx, fit, tr_pos, te_pos)
                if args.teacher in ("donor", "blend"):
                    labs["donor"], dmap = teacher_donor(ctx, fit, tr_pos, te_pos, targets)
                    res["donors"].setdefault(view, {})[str(fi)] = {str(k): v for k, v in list(dmap.items())[:10]}
                if args.teacher in ("phys", "blend"):
                    labs["phys"] = teacher_phys(ctx, fit, tr_pos, te_pos)
                yp = np.clip(np.mean(np.stack(list(labs.values())), axis=0), 0.0, Y_MAX)
                xp = pd.concat([ctx.x_tr.iloc[tr_pos], ctx.x_te.iloc[te_pos]], ignore_index=True)
                # teacher label quality on the masked rows that are also scored (VA_SM val Q1 rows)
                if view == "vasm":
                    val = np.asarray(fold["val_idx"])
                    sel = np.isin(tr_pos, val) & np.isfinite(ctx.y[tr_pos])
                    for k, lab in {**labs, "used": yp}.items():
                        tq.append({"fold": fi, "teacher": k, "n": int(sel.sum()),
                                   "sum_abs": float(np.abs(lab[: len(tr_pos)][sel] - ctx.y[tr_pos][sel]).sum()),
                                   "sum_bias": float((lab[: len(tr_pos)][sel] - ctx.y[tr_pos][sel]).sum())})
                print(f"  [{view} f{fi}] pseudo rows {len(yp)} (train-masked {len(tr_pos)}, test {len(te_pos)}, "
                      f"{len(targets)} hh) label mean {yp.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
            for w in weights:
                m, best = fit_student(ctx, split, fold, xp, yp, w)
                val = np.asarray(fold["val_idx"])
                oof[w].loc[val] = np.clip(m.predict(ctx.x_tr.iloc[val]), 0.0, None)
                iters[w].append(best)
                if view in ("va", "va_fix"):
                    te_acc[w].append(np.clip(m.predict(ctx.x_te), 0.0, None))
                print(f"  [{view} f{fi} w={w}] iters {best} ({time.time() - t0:.0f}s)", flush=True)
        yv, tv = ctx.y[eval_idx], ctx.t_tr[eval_idx]
        vres = {}
        for w in weights:
            p = oof[w].to_numpy()
            ok = np.isfinite(yv)
            vres[str(w)] = {"mae": round(float(np.abs(yv[ok] - p[ok]).mean()), 5),
                            "bias": round(float((p[ok] - yv[ok]).mean()), 4),
                            "iters": iters[w], "bins": _bins(yv, p, tv)}
            arrays[f"{view}_oof_w{w}"] = p
        arrays[f"{view}_idx"] = eval_idx
        res["views"][view] = vres
        if tq:
            df = pd.DataFrame(tq).groupby("teacher")[["n", "sum_abs", "sum_bias"]].sum()
            res["teacher_quality"]["vasm_val_rows"] = {k: {"mae": round(r.sum_abs / r.n, 5), "bias": round(r.sum_bias / r.n, 4), "n": int(r.n)}
                                                       for k, r in df.iterrows()}
        print(f"[{args.teacher}] {view}: " + ", ".join(f"w={w} {vres[str(w)]['mae']}" for w in weights), flush=True)

    if "va" in views or "va_fix" in views:
        res["test"] = {}
        for w in weights:
            te = np.mean(np.stack(te_acc[w]), axis=0)
            arrays[f"test_w{w}"] = te
            pdf = pd.DataFrame({"indoor_temperature": 0.0, "cooling_energy": 0.0, TGT: te, "fan_energy": 0.0}, index=ctx.test.index)
            ab = compute_audit_b_test_gap(ctx.test, pdf, ctx.q1_hhs, ctx.region_map)
            res["test"][str(w)] = {"mean": round(float(te.mean()), 5),
                                   "audit_b_30_50": ab["band_30_50f"][TGT], "audit_b_overall": ab["overall_q4"][TGT]}
    res["elapsed_sec"] = round(time.time() - t0, 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / f"{args.teacher}_preds.npz", **arrays)
    (args.out_dir / f"{args.teacher}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"[DONE {args.teacher}] {json.dumps({v: {w: r['mae'] for w, r in d.items()} for v, d in res['views'].items()})} "
          f"({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
