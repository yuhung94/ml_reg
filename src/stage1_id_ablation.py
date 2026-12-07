"""Stage 1 household-identity ablation: routed_core_col08 direct models with vs without household ID.

Usage:
    ES_MODE=inner python src/stage1_id_ablation.py --variant VARIANT --out-dir DIR [--n-jobs 48]

Variants (feature lists start from the routed Stage 1 columns, build_routed_exog_features):
    with_id            routed columns as used by the pipeline (household_id is a categorical feature)
    no_id              drop household_id only (the 10 per-household fingerprint columns stay)
    no_id_region       drop household_id, add climate_region (8-level categorical)
    no_id_nofp_region  drop household_id and the 10 fingerprint columns (HH_FINGERPRINT_COLS),
                       add climate_region (the P3 make_symmetric_nohh_df recipe)

Each target is fitted with _eval_split_taes_flexible (TAES caps, colsample 0.8, subsample 0.8,
early stopping per ES_MODE; inner = holdout from the fit rows, then refit on all fit rows) on
View A (region-stratified 5-fold by household, Q1 rows scored) and View C (September forward).
Test predictions are the View A fold average; Audit B reports the Test Q4 Q1-household vs
non-Q1-household predicted-mean gap (overall and matched 30-50F band).
Writes DIR/VARIANT.json and DIR/VARIANT_oof.npz.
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
    from baseline import ROOT, TARGETS
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from dag_p2_stage2 import _eval_split_taes_flexible, build_routed_exog_features
    from p3_kalman_symmetry_pseudo import CLIM_REG_DTYPE, HH_FINGERPRINT_COLS
    from stage1_ablation import compute_audit_b_test_gap
except ImportError:
    from src import es_policy
    from src.baseline import ROOT, TARGETS
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.dag_p2_stage2 import _eval_split_taes_flexible, build_routed_exog_features
    from src.p3_kalman_symmetry_pseudo import CLIM_REG_DTYPE, HH_FINGERPRINT_COLS
    from src.stage1_ablation import compute_audit_b_test_gap

W = {"indoor_temperature": 0.4, "cooling_energy": 0.2, "heating_energy": 0.2, "fan_energy": 0.2}
VARIANTS = ("with_id", "no_id", "no_id_region", "no_id_nofp_region")


def variant_cols(variant: str, cols: list[str]) -> list[str]:
    if variant == "with_id":
        return list(cols)
    drop = {"household_id"}
    if variant == "no_id_nofp_region":
        drop.update(HH_FINGERPRINT_COLS)
    out = [c for c in cols if c not in drop]
    if variant in ("no_id_region", "no_id_nofp_region"):
        out.append("climate_region")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=48)
    ap.add_argument("--colsample", type=float, default=0.8)
    args = ap.parse_args()
    t0 = time.time()

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_tr, x_te, routed = build_routed_exog_features(train, test)
    region_map = compute_climate_regions(test)
    x_tr["climate_region"] = pd.Series(train["household_id"].map(region_map).astype(int).to_numpy(), index=x_tr.index, dtype=CLIM_REG_DTYPE)
    x_te["climate_region"] = pd.Series(test["household_id"].map(region_map).astype(int).to_numpy(), index=x_te.index, dtype=CLIM_REG_DTYPE)

    va = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vc = build_splits(train)["sep_forward"]
    dates = pd.to_datetime(train["timestamp"], utc=True)
    has_q1 = set(int(h) for h in train.loc[dates < "2017-04-01", "household_id"].unique())

    va_idx, vc_idx = va["eval_idx"].to_numpy(), vc["eval_idx"].to_numpy()
    va_oof = np.full((len(va_idx), 4), np.nan)
    vc_oof = np.full((len(vc_idx), 4), np.nan)
    te_pred = np.full((len(test), 4), np.nan)
    res: dict = {"variant": args.variant, "es_mode": es_policy.mode(), "colsample": args.colsample,
                 "n_features": {}, "va": {}, "vc": {}, "va_iters": {}, "vc_iters": {}}
    for j, tgt in enumerate(TARGETS):
        cols = variant_cols(args.variant, routed[tgt])
        res["n_features"][tgt] = len(cols)
        print(f"[{args.variant}] {tgt}: {len(cols)} features, household_id={'household_id' in cols}", flush=True)
        i_va, o_va, t_clip, _ = _eval_split_taes_flexible(va, tgt, x_tr[cols], train, args.n_jobs, args.colsample, x_test_t=x_te[cols])
        i_vc, o_vc, _, _ = _eval_split_taes_flexible(vc, tgt, x_tr[cols], train, args.n_jobs, args.colsample)
        va_oof[:, j], vc_oof[:, j], te_pred[:, j] = o_va, o_vc, t_clip
        res["va"][tgt], res["vc"][tgt] = i_va["pooled_mae"], i_vc["pooled_mae"]
        res["va_iters"][tgt], res["vc_iters"][tgt] = i_va.get("fold_iters"), i_vc.get("fold_iters")
        print(f"[{args.variant}] {tgt}: VA {i_va['pooled_mae']:.5f} VC {i_vc['pooled_mae']:.5f} ({time.time() - t0:.0f}s)", flush=True)
    for v in ("va", "vc"):
        res[v]["wmae"] = round(sum(W[t] * res[v][t] for t in TARGETS), 5)
    te_df = pd.DataFrame(te_pred, columns=TARGETS, index=test.index)
    res["audit_b"] = compute_audit_b_test_gap(test, te_df, has_q1, region_map)
    res["test_mean"] = {t: round(float(te_df[t].mean()), 5) for t in TARGETS}
    res["elapsed_sec"] = round(time.time() - t0, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / f"{args.variant}_oof.npz", va_idx=va_idx, va_oof=va_oof, vc_idx=vc_idx, vc_oof=vc_oof, test_preds=te_pred)
    (args.out_dir / f"{args.variant}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"[DONE {args.variant}] VA {res['va']['wmae']} VC {res['vc']['wmae']} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
