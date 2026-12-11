"""Re-run the P4 indoor Kalman v2 branch with other lambda values (2026-12-11).

P4 indoor = 0.5 * P3 indoor + 0.5 * Kalman(direct blend, lam=0.35), where
direct blend = 0.8 * P2.5 indoor + 0.2 * PyTorch raw indoor, and Kalman output per step is
(1 - lam) * dynamics_prediction + lam * direct.  Smaller lam = lean more on the state-space rollout.

The LB rewarded the Kalman step ~3.6x more than view C predicted, so this script scores smaller
lambdas (and a larger Kalman share in the final blend) on VA / VA_SM / VC and writes test
predictions.  It first checks that lam=0.35 with weight 0.5 reproduces the P4 champion indoor column.

  python src/kalman_lambda.py --work-root <scratch> --n-jobs 32
Outputs: results/kalman_lambda/{summary.json, test_indoor.npz}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p4_ensemble import CachedKalmanV2Runner  # noqa: E402
from p4_features import DEFAULT_SCRATCH_ROOT, load_p4_context  # noqa: E402

LAMS = [(0.35, 0.35), (0.25, 0.25), (0.20, 0.20), (0.15, 0.15), (0.10, 0.10)]
KAL_W = [0.5, 0.75, 1.0]


def mae(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    return float(np.abs(y[ok] - p[ok]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=str(DEFAULT_SCRATCH_ROOT))
    ap.add_argument("--n-jobs", type=int, default=16)
    a = ap.parse_args()
    out_dir = ROOT / "results/kalman_lambda"
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_p4_context(a.work_root)
    p25 = np.load(ctx.p25_dir / "p25_champion_oof.npz")
    pt = np.load(ctx.p4_dir / "pytorch_seq_oof.npz")
    d = {
        "va": 0.8 * p25["va_oof"][:, 0] + 0.2 * pt["raw_va"][:, 0],
        "vasm": 0.8 * p25["va_oof"][:, 0] + 0.2 * pt["raw_vasm"][:, 0],
        "vc": 0.8 * p25["vc_oof"][:, 0] + 0.2 * pt["raw_vc"][:, 0],
        "te": 0.8 * p25["test_preds"][:, 0] + 0.2 * pt["raw_te"][:, 0],
    }
    p3 = {"va": ctx.p3_va[:, 0], "vasm": ctx.p3_vasm[:, 0], "vc": ctx.p3_vc[:, 0], "te": ctx.p3_te[:, 0]}
    y_va = ctx.train.loc[ctx.va_idx, "indoor_temperature"].to_numpy(np.float64)
    y_vc = ctx.train.loc[ctx.vc_idx, "indoor_temperature"].to_numpy(np.float64)

    runner = CachedKalmanV2Runner(ctx, n_jobs=a.n_jobs)
    res = runner.apply_grid(d["va"], d["vasm"], d["vc"], d["te"], LAMS)

    champ = pd.read_csv(ROOT / "submissions/p4_cross_family_ensemble_champion.csv")["indoor_temperature"].to_numpy()
    summary, te_out = {"rows": []}, {}
    for lp, (kva, ksm, kvc, kte) in res.items():
        for w in KAL_W:
            f = {k: (1 - w) * p3[k] + w * v for k, v in zip(["va", "vasm", "vc", "te"], [kva, ksm, kvc, kte])}
            row = {"lam": lp[0], "kal_w": w, "VA": mae(y_va, f["va"]), "VA_SM": mae(y_va, f["vasm"]), "VC": mae(y_vc, f["vc"]),
                   "te_mean": float(np.nanmean(f["te"])), "te_mean_abs_diff_vs_p4": float(np.nanmean(np.abs(f["te"] - champ)))}
            summary["rows"].append(row)
            te_out[f"lam{lp[0]:.2f}_w{w:.2f}"] = f["te"].astype(np.float64)
            print(row, flush=True)
    ref = te_out["lam0.35_w0.50"]
    summary["repro_max_abs_diff_vs_p4"] = float(np.nanmax(np.abs(ref - champ)))
    print("repro max abs diff vs P4 champion indoor:", summary["repro_max_abs_diff_vs_p4"], flush=True)
    np.savez_compressed(out_dir / "test_indoor.npz", **te_out)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
