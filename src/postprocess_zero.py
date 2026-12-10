"""Zero-threshold post-processing for blended L1 predictions (2026-12-10).

A blend of L1 models averages several conditional medians. On rows where most models
predict "off" (0), a few positive models leave a small positive value, which is worse
than 0 under MAE. Setting predictions below a per-target threshold to 0 fixes this.

Thresholds were picked on the P4 OOF (VA / VA_SM / VC) as the largest value that improves
all three views (scan in communications/experiments/2026-12-10-postprocess-and-refit.md):
  cooling < 1.5, heating < 2.0, fan < 1.5  -> 0

Run:
  .venv/bin/python src/postprocess_zero.py --oof           # re-score on P4 OOF
  .venv/bin/python src/postprocess_zero.py --sub submissions/p4_cross_family_ensemble_champion.csv \
      --out submissions/p4_zero_thr.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
W = np.array([0.4, 0.2, 0.2, 0.2])
THR = {"cooling_energy": 1.5, "heating_energy": 2.0, "fan_energy": 1.5}
P4_OOF = Path("/var/tmp/b13902103/agy/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/p4_work/p4_ensemble_oof.npz")


def apply_thr(P: np.ndarray, thr: dict[str, float] = THR) -> np.ndarray:
    out = P.copy()
    for t, v in thr.items():
        j = T.index(t)
        col = out[:, j]
        col[col < v] = 0.0
    return out


def score_oof() -> None:
    z = np.load(P4_OOF)
    Y = pd.read_csv(ROOT / "data/raw/train.csv", usecols=T)[T].to_numpy()
    for vn, idx, key in [("VA", "va_idx", "va_oof"), ("VA_SM", "va_idx", "vasm_oof"), ("VC", "vc_idx", "vc_oof")]:
        y = Y[z[idx]]
        P = z[key].astype(np.float64)
        ok = np.isfinite(y).all(1) & np.isfinite(P).all(1)
        y, P = y[ok], P[ok]
        m0 = np.abs(y - P).mean(0)
        m1 = np.abs(y - apply_thr(P)).mean(0)
        print(f"{vn:6s} WMAE {m0 @ W:.5f} -> {m1 @ W:.5f} ({(m1 - m0) @ W:+.5f}) per-target dMAE {np.round(m1 - m0, 5)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", action="store_true")
    ap.add_argument("--sub", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.oof:
        score_oof()
    if a.sub:
        df = pd.read_csv(a.sub)
        P = df[T].to_numpy(dtype=np.float64)
        Q = apply_thr(P)
        for j, t in enumerate(T):
            ch = P[:, j] != Q[:, j]
            print(f"{t}: changed {ch.sum()} rows ({ch.mean():.2%}), mean {P[:, j].mean():.4f} -> {Q[:, j].mean():.4f}")
        df[T] = Q
        assert np.isfinite(Q).all() and (Q[:, 1:] >= 0).all()
        df.to_csv(a.out, index=False)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
