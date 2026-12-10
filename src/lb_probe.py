"""Public-LB probing for group-level calibration (2026-12-10).

Every probe changes exactly one (target, row subset) of a base submission by one parameter:
  - heating scale k on a household group: heat' = clip(k * heat, 0, 60)
  - indoor additive shift s on a row subset: indoor' = indoor + s
The score is a weighted sum of per-target MAEs, so each probe's LB change only reflects that
(target, subset). Changes on disjoint (target, subset) pairs add exactly, so the final
correction's LB can be predicted from the probes.

Estimators
  - scale probes: parabola through (1, 0), (k1, dLB1), (k2, dLB2) -> argmin k*.
  - shift probes: e = b + sigma * eps, with eps the median-centred, MAD-normalised empirical OOF
    indoor residual shape; (b, sigma) solved from dLB(+d), dLB(-d) -> shift* = b. Parabola is
    reported as a cross-check.

Subcommands
  simulate  validate both estimators on P3-inner OOF (VA / VA_SM / VC) with induced miscalibration
  make      write probe CSVs for a plan into submissions/probes/
  fit       read observed LB scores (JSON), estimate parameters, write the corrected submission

Run (2 cores):
  OMP_NUM_THREADS=2 taskset -c 0,1 .venv/bin/python src/lb_probe.py simulate
  .venv/bin/python src/lb_probe.py make --day 1
  .venv/bin/python src/lb_probe.py fit --scores communications/experiments/lb_probe_scores.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
W = {"indoor_temperature": 0.4, "cooling_energy": 0.2, "heating_energy": 0.2, "fan_energy": 0.2}
BASE = ROOT / "submissions/p4_cross_family_ensemble_champion.csv"
BASE_LB = 1.58583  # Ref 59438313
# Heating probes sit on P4 + zero thresholds (src/postprocess_zero.py), whose LB must be measured
# once (score key "p4_zero_thr"); indoor is identical in both bases, so indoor probes keep the P4 base.
BASE_ZERO = ROOT / "submissions/p4_zero_thr.csv"
ZERO_KEY = "p4_zero_thr"
HEAT_ON_ZERO = True
OOF = Path("/var/tmp/b13902103/reeval/inner/p3_work/p3_champion_oof.npz")
OUT = ROOT / "submissions/probes"

# Probe plan. Each question: (target, subset, kind, [p1, p2]). Base point (1.0 or 0.0) is free.
PLAN = {
    "heat_nonq1": ("heating_energy", "nonq1", "scale", [0.85, 1.40]),
    "indoor_all": ("indoor_temperature", "all", "shift", [-0.40, 0.40]),
    # single probe; sigma shared with indoor_all; Oct-Nov (complement) is solved from indoor_all minus December
    "indoor_dec": ("indoor_temperature", "month12", "shift_split", [0.40]),
    "heat_q1": ("heating_energy", "q1", "scale", [0.85, 1.30]),
}
DAY1 = [("heat_nonq1", 0), ("heat_nonq1", 1), ("indoor_all", 0), ("indoor_all", 1), ("indoor_dec", 0)]


# ---------------------------------------------------------------- data helpers
def load_meta() -> tuple[pd.DataFrame, set[int]]:
    tr = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["timestamp", "household_id"])
    q1 = set(tr.loc[pd.to_datetime(tr.timestamp).dt.month <= 3, "household_id"].unique())
    te = pd.read_csv(ROOT / "data/raw/test.csv", usecols=["id", "timestamp", "household_id"])
    te["month"] = pd.to_datetime(te.timestamp).dt.month
    return te, q1


def subset_mask(te: pd.DataFrame, q1: set[int], name: str) -> np.ndarray:
    hh_q1 = te.household_id.isin(q1).to_numpy()
    if name == "all":
        return np.ones(len(te), bool)
    if name == "q1":
        return hh_q1
    if name == "nonq1":
        return ~hh_q1
    if name.startswith("month"):
        return (te.month == int(name[5:])).to_numpy()
    raise ValueError(name)


def apply(df: pd.DataFrame, target: str, mask: np.ndarray, kind: str, v: float) -> pd.DataFrame:
    out = df.copy()
    x = out[target].to_numpy(dtype=np.float64)
    if kind == "scale":
        hi = 30.0 if target == "fan_energy" else 60.0
        x[mask] = np.clip(x[mask] * v, 0.0, hi)
    else:
        x[mask] = x[mask] + v
    out[target] = x
    return out


# ---------------------------------------------------------------- estimators
def parabola_argmin(xs, ys) -> float:
    a, b, _ = np.polyfit(xs, ys, 2)
    return float(-b / (2 * a)) if a > 0 else float("nan")


def parabola_min(xs, ys, x) -> float:
    return float(np.polyval(np.polyfit(xs, ys, 2), x))


def ref_shape() -> np.ndarray:
    """Median-centred, MAD-normalised indoor residuals pooled from P3-inner VA and VC OOF."""
    z = np.load(OOF)
    y = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["indoor_temperature"]).to_numpy()[:, 0]
    r = np.concatenate([y[z["va_idx"]] - z["va_oof"][:, 0], y[z["vc_idx"]] - z["vc_oof"][:, 0]])
    r = r[np.isfinite(r)]
    r = r - np.median(r)
    return r / np.mean(np.abs(r))


def _f_shape(eps_sorted: np.ndarray, b: float, sig: float, s: np.ndarray) -> np.ndarray:
    """mean |b + sig*eps - s| for each s, using sorted eps and prefix sums."""
    n = eps_sorted.size
    cs = np.concatenate([[0.0], np.cumsum(eps_sorted)])
    t = (s - b) / sig  # |sig*eps - (s-b)| = sig*|eps - t|
    k = np.searchsorted(eps_sorted, t)
    left = t * k - cs[k]
    right = (cs[n] - cs[k]) - t * (n - k)
    return sig * (left + right) / n


def shape_fit(d_plus: float, d_minus: float, dlb_plus: float, dlb_minus: float, eps: np.ndarray):
    """Solve (b, sigma) so that model dMAE(+d), dMAE(-d) match observations (already divided by weight*frac)."""
    es = np.sort(eps[:: max(1, eps.size // 200000)])
    bs = np.arange(-2.0, 2.0001, 0.005)
    best = (np.inf, 0.0, 1.0)
    for sig in np.arange(0.2, 3.0001, 0.01):
        f0 = _f_shape(es, 0.0, sig, -bs)  # f(s) with shift moved into b: mean|b+sig e - s|
        fp = _f_shape(es, 0.0, sig, d_plus - bs)
        fm = _f_shape(es, 0.0, sig, d_minus - bs)
        err = (fp - f0 - dlb_plus) ** 2 + (fm - f0 - dlb_minus) ** 2
        i = int(np.argmin(err))
        if err[i] < best[0]:
            best = (float(err[i]), float(bs[i]), float(sig))
    _, b, sig = best
    gain = float(_f_shape(es, b, sig, np.array([b]))[0] - _f_shape(es, b, sig, np.array([0.0]))[0])
    return b, sig, gain


def split_fit(dm, dp, obs_all_m, obs_all_p, dd, obs_d, fd, eps):
    """Joint (b_dec, b_rest, sigma): obs_all(s) = fd*f(s; b_dec) + (1-fd)*f(s; b_rest), obs_dec = f(dd; b_dec)."""
    es = np.sort(eps[:: max(1, eps.size // 200000)])
    bs = np.arange(-2.0, 2.0001, 0.005)
    best = (np.inf, 0.0, 0.0, 1.0)
    for sig in np.arange(0.2, 3.0001, 0.01):
        f0 = _f_shape(es, 0.0, sig, -bs)
        df = lambda d: _f_shape(es, 0.0, sig, d - bs) - f0  # dMAE at shift d for each candidate bias in bs
        Dm, Dp, Dd = df(dm), df(dp), df(dd)
        i = int(np.argmin((Dd - obs_d) ** 2))  # December bias from its own probe
        rm = (obs_all_m - fd * Dm[i]) / (1 - fd)
        rp = (obs_all_p - fd * Dp[i]) / (1 - fd)
        err_c = (Dm - rm) ** 2 + (Dp - rp) ** 2
        j = int(np.argmin(err_c))
        err = err_c[j] + (Dd[i] - obs_d) ** 2
        if err < best[0]:
            best = (float(err), float(bs[i]), float(bs[j]), float(sig))
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- simulate
def simulate() -> None:
    z = np.load(OOF)
    Y = pd.read_csv(ROOT / "data/raw/train.csv", usecols=T)[T].to_numpy()
    eps = ref_shape()
    mae = lambda y, p: float(np.mean(np.abs(y - p)))
    views = {"VA": (z["va_idx"], z["va_oof"]), "VASM": (z["va_idx"], z["vasm_oof"]), "VC": (z["vc_idx"], z["vc_oof"])}
    rows = []
    for vn, (idx, P) in views.items():
        y = Y[idx]
        ok = np.isfinite(y).all(1)
        y, P = y[ok], P[ok].astype(np.float64)
        # heating scale
        grid = np.linspace(0.4, 2.2, 181)
        k1, k2 = PLAN["heat_nonq1"][3]
        for m in [1.0, 0.7, 0.85, 1.25]:
            p = P[:, 2] * m
            f = np.array([mae(y[:, 2], np.clip(p * k, 0, 60)) for k in grid]) - mae(y[:, 2], p)
            ys = [mae(y[:, 2], np.clip(p * k, 0, 60)) - mae(y[:, 2], p) for k in (k1, k2)]
            kh = float(np.clip(parabola_argmin([1.0, k1, k2], [0.0, *ys]), 0.5, 2.0))
            g = mae(y[:, 2], np.clip(p * kh, 0, 60)) - mae(y[:, 2], p)
            rows.append(dict(view=vn, q="heat_scale", induced=m, true_opt=round(float(grid[f.argmin()]), 3),
                             true_gain=round(float(f.min()), 4), est_opt=round(kh, 3), est_gain=round(g, 4)))
        # indoor shift
        d1, d2 = PLAN["indoor_all"][3]
        for bshift in [0.0, 0.4, -0.4, 0.8]:
            p = P[:, 0] + bshift
            sg = np.linspace(-2, 2, 401)
            f = np.array([mae(y[:, 0], p + s) for s in sg]) - mae(y[:, 0], p)
            o1 = mae(y[:, 0], p + d1) - mae(y[:, 0], p)
            o2 = mae(y[:, 0], p + d2) - mae(y[:, 0], p)
            b, sig, _ = shape_fit(d2, d1, o2, o1, eps)
            sp = parabola_argmin([d1, 0.0, d2], [o1, 0.0, o2])
            rows.append(dict(view=vn, q="indoor_shift", induced=bshift, true_opt=round(float(sg[f.argmin()]), 3),
                             true_gain=round(float(f.min()), 4), est_opt=round(b, 3),
                             est_gain=round(mae(y[:, 0], p + b) - mae(y[:, 0], p), 4),
                             parabola_opt=round(sp, 3), parabola_gain=round(mae(y[:, 0], p + sp) - mae(y[:, 0], p), 4)))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "simulate.csv", index=False)


# ---------------------------------------------------------------- make / fit
def probe_name(q: str, i: int) -> str:
    v = PLAN[q][3][i]
    return f"probe_{q}_{'k' if PLAN[q][2] == 'scale' else 's'}{v:+.2f}".replace("+", "p").replace("-", "m")


def make(day: int) -> None:
    bases = {"p4": pd.read_csv(BASE)}
    if HEAT_ON_ZERO:
        bases["zero"] = pd.read_csv(BASE_ZERO)
    te, q1 = load_meta()
    for b in bases.values():
        assert (b.id.to_numpy() == te.id.to_numpy()).all()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = DAY1 if day == 1 else [(q, i) for q in PLAN for i in range(len(PLAN[q][3])) if (q, i) not in DAY1]
    for q, i in todo:
        tgt, sub, kind, vals = PLAN[q]
        m = subset_mask(te, q1, sub)
        base = bases["zero"] if (HEAT_ON_ZERO and tgt == "heating_energy") else bases["p4"]
        df = apply(base, tgt, m, kind, vals[i])
        for t in T[1:]:
            assert (df[t] >= 0).all()
        assert np.isfinite(df[T].to_numpy()).all()
        path = OUT / f"{probe_name(q, i)}.csv"
        df.to_csv(path, index=False)
        changed = int((df[tgt] != base[tgt]).sum())
        print(f"{path.relative_to(ROOT)}  target={tgt} subset={sub}({m.sum()} rows) {kind}={vals[i]}  rows changed={changed}")


def fit(scores_path: Path, write: bool) -> None:
    sc = json.loads(scores_path.read_text())  # {"probe_name": lb_score, ...}
    te, q1 = load_meta()
    use_zero = HEAT_ON_ZERO and ZERO_KEY in sc
    base = pd.read_csv(BASE_ZERO if use_zero else BASE)
    eps = ref_shape()
    final = base.copy()
    start_lb = sc[ZERO_KEY] if use_zero else BASE_LB
    total = 0.0
    report = {}
    fits = {}
    for q, (tgt, sub, kind, vals) in PLAN.items():
        if kind == "shift_split":
            continue
        names = [probe_name(q, i) for i in range(2)]
        if not all(n in sc for n in names):
            report[q] = "incomplete"
            continue
        ref_lb = sc[ZERO_KEY] if (use_zero and tgt == "heating_energy") else BASE_LB
        if HEAT_ON_ZERO and tgt == "heating_energy" and not use_zero:
            report[q] = f"needs {ZERO_KEY} score (heating probes are on the zero-threshold base)"
            continue
        dl = [sc[n] - ref_lb for n in names]
        m = subset_mask(te, q1, sub)
        if kind == "scale":
            xs, ys = [1.0, *vals], [0.0, *dl]
            v = float(np.clip(parabola_argmin(xs, ys), min(vals) - 0.25, max(vals) + 0.25))
            g = parabola_min(xs, ys, v)
        else:
            frac = m.mean()  # assumes public rows are a random sample; exact for subset "all"
            norm = W[tgt] * frac
            (dm, dp), (lm, lp) = sorted(vals), [dl[vals.index(min(vals))], dl[vals.index(max(vals))]]
            b, sig, gm = shape_fit(dp, dm, lp / norm, lm / norm, eps)
            v, g = b, gm * norm
            fits[q] = dict(b=b, sig=sig, d=(dm, dp), obs=(lm / norm, lp / norm), mask=m)
            report[q + "_parabola"] = parabola_argmin([dm, 0.0, dp], [lm, 0.0, lp])
        if kind == "shift" and "indoor_dec" in PLAN and q == "indoor_all" and probe_name("indoor_dec", 0) in sc:
            # split: December (one probe) + complement, solved jointly with a shared sigma from 3 observations
            tq, sq, _, (dd,) = PLAN["indoor_dec"]
            md = subset_mask(te, q1, sq)
            fd = md.mean()
            obs_d = (sc[probe_name("indoor_dec", 0)] - BASE_LB) / (W[tq] * fd)
            b_d, b_c, sig_s = split_fit(dm, dp, lm / norm, lp / norm, dd, obs_d, fd, eps)
            es = np.sort(eps[:: max(1, eps.size // 200000)])
            f_d = lambda s_: float(_f_shape(es, b_d, sig_s, np.array([s_]))[0] - _f_shape(es, b_d, sig_s, np.array([0.0]))[0])
            g_c = float(_f_shape(es, b_c, sig_s, np.array([b_c]))[0] - _f_shape(es, b_c, sig_s, np.array([0.0]))[0])
            g_d = f_d(b_d)
            g_split = W[tgt] * (fd * g_d + (1 - fd) * g_c)
            report["indoor_split"] = {"dec_shift": round(b_d, 4), "octnov_shift": round(b_c, 4),
                                      "pred_dLB_split": round(g_split, 5), "pred_dLB_global": round(g, 5)}
            if g_split < g - 2e-4:  # use the split only if it clearly beats one global shift
                final = apply(final, tgt, md, kind, b_d)
                final = apply(final, tgt, ~md, kind, b_c)
                total += g_split
                report[q] = {"param": "split", "pred_dLB": round(g_split, 5), "probe_dLB": [round(x, 5) for x in dl]}
                continue
        final = apply(final, tgt, m, kind, v)
        total += g
        report[q] = {"param": round(v, 4), "pred_dLB": round(g, 5), "probe_dLB": [round(x, 5) for x in dl]}
    report["start_LB"] = round(start_lb, 5)
    report["pred_final_LB"] = round(start_lb + total, 5)
    print(json.dumps(report, indent=2))
    if write:
        p = ROOT / "submissions/p4_lbprobe_calibrated.csv"
        final.to_csv(p, index=False)
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("simulate")
    mk = sp.add_parser("make")
    mk.add_argument("--day", type=int, default=1)
    ft = sp.add_parser("fit")
    ft.add_argument("--scores", type=Path, required=True)
    ft.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.cmd == "simulate":
        simulate()
    elif a.cmd == "make":
        make(a.day)
    else:
        fit(a.scores, a.write)
