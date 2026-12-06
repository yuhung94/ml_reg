"""Rebuild the Stage 2 / Stage 3 champion OOF bundles from their component npz files.

Closes the reproducibility gap noted in the code-review audit (F7): the repo read
`s2_champion_oof.npz` and `stage3_all4_champion_oof.npz` but never produced them.
Recipes are those recorded under `composition` in the champion summary JSONs.

Usage:
    python src/assemble_champions.py --s1-dir S2_WORK --s2-dir S2_WORK --s3-dir S3_WORK \
        --out-dir OUT [--verify-against S2_WORK/s2_champion_oof.npz,S3_WORK/stage3_all4_champion_oof.npz]

`--s1-dir` holds s1_calib_v2_{va_q1,vc}.npz and s1_heat_prob_nohh_{va_q1,vc}.npz;
`--s2-dir` holds the Stage 2 candidate `*_oof.npz`; `--s3-dir` the Stage 3 candidates.
Output keys mirror the originals: va_idx, va_oof (N,4), vc_idx, vc_oof (N,4), test_preds (N,4).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPLITS = ("va", "vc", "te")

# Stage 2 recipe (s2_champion_summary.json "composition").
S2_INDOOR = (("s2_in_col08_nohh_temp", 0.80), ("s2_daga_dr_med", 0.20))
S2_COOL = (("s2_cool_col08_prob_hurdle", 0.50), ("s2_cool_col07_prob_hurdle", 0.50))
S2_HEAT = (("s2_heat_col07_nohh_hurdle", 0.50), ("s2_heat_lt_huber_nohh", 0.50))
S2_FAN_PLACEHOLDER = "s2_daga_clean_col08"
COOL_GATE = 0.40
HEAT_GATE = 0.35

# Stage 3 fan recipe (stage3_all4_champion_summary.json "composition").
S3_FAN = (("s3_resid_phys_withfeat_col07", 0.70), ("s3_direct_s2_nophys", 0.30))
S3_CLS = "s3_direct_s2_withphys_col08"
P_POS_ZERO = 0.20
P_SAT30 = 0.65
FAN_SAT = 30.0


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _split_arrays(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"va": d["va_oof"], "vc": d["vc_oof"], "te": d["test_preds"]}


def _blend(cands: dict[str, dict], recipe, col: int | None) -> dict[str, np.ndarray]:
    out = {}
    for s in SPLITS:
        acc = None
        for name, w in recipe:
            arr = cands[name][s]
            arr = arr[:, col] if col is not None else arr
            acc = w * arr if acc is None else acc + w * arr
        out[s] = acc
    return out


def stage1_gates(s1_dir: Path, vc_idx: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Stage 1 on-probabilities aligned to va (Q1 rows), vc (September rows) and test."""
    va = _load(s1_dir / "s1_calib_v2_va_q1.npz")
    vc = _load(s1_dir / "s1_calib_v2_vc.npz")
    va_h = _load(s1_dir / "s1_heat_prob_nohh_va_q1.npz")
    vc_h = _load(s1_dir / "s1_heat_prob_nohh_vc.npz")
    return {
        "cool": {"va": va["q1_prob"][:, 0], "vc": vc["train_prob"][vc_idx, 0], "te": va["test_prob_mean"][:, 0]},
        "heat": {"va": va_h["q1_prob_nohh"], "vc": vc_h["train_prob_nohh"][vc_idx], "te": va_h["test_prob_nohh_mean"]},
    }


def assemble_stage2(s1_dir: Path, s2_dir: Path) -> dict[str, np.ndarray]:
    names = {n for n, _ in S2_INDOOR + S2_COOL + S2_HEAT} | {S2_FAN_PLACEHOLDER}
    raw = {n: _load(s2_dir / f"{n}_oof.npz") for n in names}
    ref = raw[S2_FAN_PLACEHOLDER]
    for n, d in raw.items():
        assert np.array_equal(d["va_idx"], ref["va_idx"]) and np.array_equal(d["vc_idx"], ref["vc_idx"]), n
    cands = {n: _split_arrays(d) for n, d in raw.items()}
    gates = stage1_gates(s1_dir, ref["vc_idx"])

    indoor = _blend(cands, S2_INDOOR, 0)
    cool = _blend(cands, S2_COOL, 1)
    heat = _blend(cands, S2_HEAT, 2)
    fan = {s: cands[S2_FAN_PLACEHOLDER][s][:, 3] for s in SPLITS}
    out = {"va_idx": ref["va_idx"], "vc_idx": ref["vc_idx"]}
    for s, key in zip(SPLITS, ("va_oof", "vc_oof", "test_preds")):
        c = cool[s] * (gates["cool"][s] >= COOL_GATE)
        h = heat[s] * (gates["heat"][s] >= HEAT_GATE)
        out[key] = np.column_stack([indoor[s], c, h, fan[s]])
    return out


def assemble_stage3(s2: dict[str, np.ndarray], s3_dir: Path) -> dict[str, np.ndarray]:
    raw = {n: _load(s3_dir / f"{n}_oof.npz") for n, _ in S3_FAN}
    for n, d in raw.items():
        assert np.array_equal(d["va_idx"], s2["va_idx"]) and np.array_equal(d["vc_idx"], s2["vc_idx"]), n
    cands = {n: _split_arrays(d) for n, d in raw.items()}
    cls = _load(s3_dir / f"{S3_CLS}_cls.npz")
    fan = _blend(cands, S3_FAN, None)
    out = {"va_idx": s2["va_idx"], "vc_idx": s2["vc_idx"]}
    for s, key in zip(SPLITS, ("va_oof", "vc_oof", "test_preds")):
        f = fan[s].copy()
        # Order matters: saturation gate first, zero gate wins on overlap, then 0.25 grid.
        f[cls[f"p_sat30_{s}"] >= P_SAT30] = FAN_SAT
        f[cls[f"p_pos_{s}"] < P_POS_ZERO] = 0.0
        f = np.round(f * 4.0) / 4.0
        arr = s2[key].copy()
        arr[:, 3] = f
        out[key] = arr
    return out


def compare(built: dict[str, np.ndarray], ref_path: Path) -> dict[str, float]:
    ref = _load(ref_path)
    res = {}
    for k in ("va_idx", "vc_idx", "va_oof", "vc_oof", "test_preds"):
        a, b = built[k], ref[k]
        assert a.shape == b.shape, (k, a.shape, b.shape)
        res[k] = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--s1-dir", required=True, type=Path)
    ap.add_argument("--s2-dir", required=True, type=Path)
    ap.add_argument("--s3-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--verify-against", default="", help="s2_ref.npz,s3_ref.npz")
    ap.add_argument("--stage2-only", action="store_true", help="write s2_champion_oof.npz only")
    args = ap.parse_args()

    s2 = assemble_stage2(args.s1_dir, args.s2_dir)
    if args.stage2_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_dir / "s2_champion_oof.npz", **s2)
        print(f"Wrote {args.out_dir}/s2_champion_oof.npz")
        return
    s3 = assemble_stage3(s2, args.s3_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "s2_champion_oof.npz", **s2)
    np.savez_compressed(args.out_dir / "stage3_all4_champion_oof.npz", **s3)
    print(f"Wrote {args.out_dir}/s2_champion_oof.npz and stage3_all4_champion_oof.npz")

    if args.verify_against:
        r2, r3 = (Path(p) for p in args.verify_against.split(","))
        report = {"stage2": compare(s2, r2), "stage3": compare(s3, r3)}
        print(json.dumps(report, indent=1))
        assert all(v == 0.0 for d in report.values() for v in d.values()), "mismatch vs reference"
        print("VERIFY OK: bit-exact match")


if __name__ == "__main__":
    main()
