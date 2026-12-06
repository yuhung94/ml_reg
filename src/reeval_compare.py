"""Score Stage 2/3 champions and their components from one or more re-evaluation roots.

Usage:
    python src/reeval_compare.py --run recorded=DIR_WITH_s2_work_s3_work --run val=... --run inner=... \
        --out results/honest_reeval/stage23_compare.json

Each DIR must contain s2_work/ and s3_work/ as written by src/reeval_stage23.sh
(the recorded artifacts use the same layout). Scores are pooled MAE per target on
View A (Q1 rows of held-out households) and View C (September), plus WMAE with
weights 0.4/0.2/0.2/0.2. Also reports mean |test difference| versus the first run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
W = np.array([0.4, 0.2, 0.2, 0.2])

COMPONENTS = {
    "s2_work": {
        "s2_in_col08_nohh_temp": 0, "s2_daga_dr_med": 0,
        "s2_cool_col08_prob_hurdle": 1, "s2_cool_col07_prob_hurdle": 1,
        "s2_heat_col07_nohh_hurdle": 2, "s2_heat_lt_huber_nohh": 2,
        "s2_daga_clean_col08": 3,
    },
    "s3_work": {"s3_resid_phys_withfeat_col07": None, "s3_direct_s2_nophys": None, "s3_direct_s2_withphys_col08": None},
}


def _mae(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.abs(y[m] - p[m]).mean())


def score_matrix(y: np.ndarray, idx: np.ndarray, pred: np.ndarray) -> dict:
    yy = y[idx]
    per = {t: round(_mae(yy[:, j], pred[:, j]), 5) for j, t in enumerate(TARGETS)}
    per["wmae"] = round(float(sum(W[j] * per[t] for j, t in enumerate(TARGETS))), 5)
    return per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=dir")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    y = pd.read_csv(ROOT / "data/raw/train.csv", usecols=TARGETS)[TARGETS].to_numpy(np.float64)
    runs = [(r.split("=", 1)[0], Path(r.split("=", 1)[1])) for r in args.run]
    out: dict = {"champions": {}, "components": {}, "test_mad_vs_first": {}}
    first_test: dict[str, np.ndarray] = {}

    for label, d in runs:
        for stage, fname in (("stage2", "s2_work/s2_champion_oof.npz"), ("stage3", "s3_work/stage3_all4_champion_oof.npz")):
            z = np.load(d / fname)
            res = {"va": score_matrix(y, z["va_idx"], z["va_oof"]), "vc": score_matrix(y, z["vc_idx"], z["vc_oof"])}
            if stage == "stage2":  # fan column is only a placeholder at Stage 2
                for v in ("va", "vc"):
                    res[v].pop("wmae")
            out["champions"].setdefault(stage, {})[label] = res
            te = z["test_preds"].astype(np.float64)
            key = stage
            if key not in first_test:
                first_test[key] = te
            else:
                out["test_mad_vs_first"].setdefault(stage, {})[label] = {
                    t: round(float(np.abs(te[:, j] - first_test[key][:, j]).mean()), 5) for j, t in enumerate(TARGETS)
                }
                out["test_mad_vs_first"][stage][label]["mean_diff"] = {
                    t: round(float((te[:, j] - first_test[key][:, j]).mean()), 5) for j, t in enumerate(TARGETS)
                }
        for sub, comps in COMPONENTS.items():
            for name, col in comps.items():
                z = np.load(d / sub / f"{name}_oof.npz")
                row = {}
                for v in ("va", "vc"):
                    p = z[f"{v}_oof"]
                    j = 3 if col is None else col
                    p = p if p.ndim == 1 else p[:, j]
                    row[v] = round(_mae(y[z[f"{v}_idx"], j], p), 5)
                out["components"].setdefault(name, {})[label] = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["champions"], indent=1))
    print(json.dumps(out["components"], indent=1))


if __name__ == "__main__":
    main()
