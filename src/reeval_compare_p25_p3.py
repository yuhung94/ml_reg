"""Score P2.5 / P3 champions from one or more re-evaluation roots.

Usage:
    python src/reeval_compare_p25_p3.py --run recorded=DIR --run val=DIR --run inner=DIR \
        --out results/honest_reeval/p25_p3_compare.json

Each DIR holds p25_work/ (p25_champion_oof.npz, p25_champion_summary.json) and
p3_work/ (p3_champion_oof.npz, p3_champion_summary.json, kalman_v2_ablation.json,
sym_heat_summary.json). Scores are pooled MAE per target on View A (Q1 rows of held-out
households), VA_SM (P3 only, summer-masked View A) and View C (September), plus WMAE
(0.4/0.2/0.2/0.2). P2.5 also reports the Kalman-anchored View C from its summary.
Test differences are reported against the first run.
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


def _score(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for j, t in enumerate(TARGETS):
        m = np.isfinite(y[:, j]) & np.isfinite(pred[:, j])
        out[t] = round(float(np.abs(y[m, j] - pred[m, j]).mean()), 5)
    out["wmae"] = round(float(sum(W[j] * out[t] for j, t in enumerate(TARGETS))), 5)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=dir")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    y = pd.read_csv(ROOT / "data/raw/train.csv", usecols=TARGETS)[TARGETS].to_numpy(np.float64)
    runs = [(r.split("=", 1)[0], Path(r.split("=", 1)[1])) for r in args.run]
    out: dict = {"p25": {}, "p3": {}, "test_vs_first": {}}
    first: dict[str, np.ndarray] = {}

    for label, d in runs:
        z = np.load(d / "p25_work/p25_champion_oof.npz")
        s = json.loads((d / "p25_work/p25_champion_summary.json").read_text())
        va, vc = _score(y[z["va_idx"]], z["va_oof"]), _score(y[z["vc_idx"]], z["vc_oof"])
        kal = s.get("kalman_info") or {}
        out["p25"][label] = {
            "va": va, "vc": vc,
            "vc_kalman": {"indoor_temperature": kal.get("vc_indoor_mae"), "wmae": kal.get("vc_wmae"), "lam": kal.get("best_lam")},
            "chosen": s["chosen_per_target"],
            "audit_b_heat_30_50f": s.get("audit_b_test_gap", {}).get("q1_vs_nonq1_30_50f", {}).get("heating_energy"),
        }
        tests = {"p25_direct": z["test_preds"].astype(np.float64)}
        kp = d / "p25_work/p25_kalman_preds.npz"
        if kp.exists():
            t = tests["p25_direct"].copy()
            t[:, 0] = np.load(kp)["q4_kalman"]
            tests["p25_kalman"] = t

        z = np.load(d / "p3_work/p3_champion_oof.npz")
        s = json.loads((d / "p3_work/p3_champion_summary.json").read_text())
        kal3 = json.loads((d / "p3_work/kalman_v2_ablation.json").read_text()).get("gate1a_winner", {})
        sym = json.loads((d / "p3_work/sym_heat_summary.json").read_text()).get("gate1b_winner", {})
        out["p3"][label] = {
            "va": _score(y[z["va_idx"]], z["va_oof"]),
            "vasm": _score(y[z["va_idx"]], z["vasm_oof"]),
            "vc": _score(y[z["vc_idx"]], z["vc_oof"]),
            "kalman_winner": {k: kal3.get(k) for k in ("variant", "lam", "alpha_dt", "w")},
            "heat_winner": sym.get("name"),
            "audit_b_heat_30_50f": s["p3_champion_metrics"].get("audit_b", {}).get("q1_vs_nonq1_30_50f", {}).get("heating_energy"),
        }
        tests["p3"] = z["test_preds"].astype(np.float64)

        for k, te in tests.items():
            if k not in first:
                first[k] = te
                continue
            out["test_vs_first"].setdefault(k, {})[label] = {
                "mean_abs_diff": {t: round(float(np.abs(te[:, j] - first[k][:, j]).mean()), 5) for j, t in enumerate(TARGETS)},
                "mean_diff": {t: round(float((te[:, j] - first[k][:, j]).mean()), 5) for j, t in enumerate(TARGETS)},
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
