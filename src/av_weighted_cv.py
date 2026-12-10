"""Re-score LB-submitted models' OOF with adversarial-validation weights and compare with public LB (2026-12-10).

Weights: results/adversarial_validation/train_weights.npz (w = p/(1-p) * n_train/n_test from src/adversarial_validation.py).
Views: VA (Q1 rows of 66 households), VA_SM (where saved), VC (September), and VA+VC pooled.
Run: .venv/bin/python src/av_weighted_cv.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
A = "/var/tmp/b13902103/agy/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch"
MODELS = {  # name: (OOF file, public LB of the submission whose test preds equal this file's test_preds)
    "s3_val": (A + "/s3_work/stage3_all4_champion_oof.npz", 1.68806),
    "s3_inner": ("/var/tmp/b13902103/reeval/inner/s3_work/stage3_all4_champion_oof.npz", 1.69316),
    "p25_val": (A + "/p25_work/p25_champion_oof.npz", 1.65101),
    "p3_val": (A + "/p3_work/p3_champion_oof.npz", 1.59451),
    "p3_inner": ("/var/tmp/b13902103/reeval/inner/p3_work/p3_champion_oof.npz", 1.60031),
    "p4": (A + "/p4_work/p4_ensemble_oof.npz", 1.58583),
}
T = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
W = np.array([0.4, 0.2, 0.2, 0.2])


def wmae(y, p, w):
    ok = np.isfinite(y).all(1) & np.isfinite(p).all(1)
    y, p, w = y[ok], p[ok], w[ok]
    return float((np.abs(y - p) * w[:, None]).sum(0) / w.sum() @ W)


def main():
    Y = pd.read_csv(ROOT / "data/raw/train.csv", usecols=T)[T].to_numpy()
    wz = np.load(ROOT / "results/adversarial_validation/train_weights.npz")
    w_av = wz["w_all"].astype(np.float64)
    rows = []
    for name, (f, lb) in MODELS.items():
        z = np.load(f)
        r = {"model": name, "LB": lb}
        for vn, idx, key in [("VA", "va_idx", "va_oof"), ("VC", "vc_idx", "vc_oof")]:
            ii = z[idx]
            P = z[key].astype(np.float64)
            r[vn] = wmae(Y[ii], P, np.ones(len(ii)))
            r[vn + "_av"] = wmae(Y[ii], P, w_av[ii])
        ii = np.concatenate([z["va_idx"], z["vc_idx"]])
        P = np.vstack([z["va_oof"], z["vc_oof"]]).astype(np.float64)
        r["VA+VC"] = wmae(Y[ii], P, np.ones(len(ii)))
        r["VA+VC_av"] = wmae(Y[ii], P, w_av[ii])
        rows.append(r)
    d = pd.DataFrame(rows).set_index("model")
    print(d.round(5).to_string())
    print("\nagreement with LB across", len(d), "models (Spearman rho / Pearson r):")
    for c in d.columns[1:]:
        print(f"  {c:9s} rho={spearmanr(d[c], d.LB)[0]:+.3f}  r={pearsonr(d[c], d.LB)[0]:+.3f}  "
              f"slope dLB/dCV={np.polyfit(d[c], d.LB, 1)[0]:+.2f}")
    # weight mass of each view
    z = np.load(MODELS["p4"][0])
    tot = w_av.sum()
    print(f"\nAV weight mass: VA rows {w_av[z['va_idx']].sum()/tot:.3f}, VC rows {w_av[z['vc_idx']].sum()/tot:.3f}, "
          f"other train rows {1 - (w_av[z['va_idx']].sum() + w_av[z['vc_idx']].sum())/tot:.3f}")


if __name__ == "__main__":
    main()
