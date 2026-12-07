"""Stage 2A/2B (s1_calib_v2 OOF + clean DAG-A + P2 Cold-Tail Weighting / linear_tree / Hurdle) on exp/hvac-dag-p2."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, WEIGHTS, scores
    from compare_viewa_splits import TAES_CFG
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from hvac_stage1_features import build_hvac_physics_groups, build_v2_nodoy_base
    from p1_two_stage import build_all_hh_group5_folds
    from stage1_ablation import compute_audit_b_test_gap
    import es_policy
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS, scores
    from src.compare_viewa_splits import TAES_CFG
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.hvac_stage1_features import build_hvac_physics_groups, build_v2_nodoy_base
    from src.p1_two_stage import build_all_hh_group5_folds
    from src.stage1_ablation import compute_audit_b_test_gap
    from src import es_policy


# Locked Stage 1 Champion (`routed_core_col08`) feature routing per target
ROUTED_CORE_GROUPS: dict[str, list[str]] = {
    "indoor_temperature": ["G_rc_deg", "G_smart_rec", "G_psychro"],
    "cooling_energy": ["G_smart_rec", "G_psychro"],
    "heating_energy": ["G_rc_deg", "G_smart_rec", "G_balance"],
    "fan_energy": [],
}

# Fixed Stage 1 tree budget calibrated to routed_core_col08 TAES View A mean iterations
S1_V2_FIXED_CFG: dict[str, int] = {
    "indoor_temperature": 900,
    "cooling_energy": 400,
    "heating_energy": 375,
    "fan_energy": 350,
}
S1_V2_CLF_ITERS = 300
S1_V2_REG = {"colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1}

# Compact non-collinear subset for regularized linear_tree=True experiments
LT_COMPACT_BASE_COLS = [
    "household_id",
    "Schedule",
    "Outdoor_Temperature",
    "Outdoor_Humidity",
    "Indoor_CoolSetpoint",
    "Indoor_HeatSetpoint",
    "cool_delta",
    "heat_delta",
    "deadband",
    "out_ewm_6h",
    "out_ewm_24h",
    "out_minus_ewm24",
    "hdh_pos",
    "hdh_24h_mean",
    "cold_hinge_45",
    "cold_hinge_35",
    "cold_hinge_20",
    "heat_sp_change",
    "heat_sp_lead_1",
    "steps_since_sp_change",
    "local_solar_sin",
    "local_solar_cos",
    "doy_cos",
]

# Reference benchmarks for Dual-View comparison
LOCKED_ROUTED_S1_VA = {
    "indoor_temperature": 0.89981,
    "cooling_energy": 0.56691,
    "heating_energy": 2.32142,
    "fan_energy": 3.09851,
    "weighted_mae": 1.55729,
}
LOCKED_ROUTED_S1_VC = {
    "indoor_temperature": 0.99596,
    "cooling_energy": 3.11102,
    "heating_energy": 0.08648,
    "fan_energy": 3.66756,
    "weighted_mae": 1.77140,
}
LOCKED_P1_VA = {
    "indoor_temperature": 0.90278,
    "cooling_energy": 0.51991,
    "heating_energy": 2.30890,
    "fan_energy": 2.89353,
    "weighted_mae": 1.50558,
}
LOCKED_P1_VC = {
    "indoor_temperature": 0.99711,
    "cooling_energy": 3.11480,
    "heating_energy": 0.08692,
    "fan_energy": 3.66427,
    "weighted_mae": 1.77204,
}

# Stage 1 derived signal group definitions
S1_IN_INST = [
    "s1_indoor",
    "s1_in_minus_cool_sp",
    "s1_heat_sp_minus_in",
    "s1_in_minus_out",
    "s1_in_pos_in_db",
]
S1_IN_TEMP = [
    "s1_indoor_2h_mean",
    "s1_indoor_diff_1h",
    "s1_indoor_lag1",
    "s1_indoor_lead1",
]
S1_CH_INST = [
    "s1_cool",
    "s1_heat",
    "s1_hvac_sum",
    "s1_hvac_max",
    "s1_hvac_diff",
    "s1_cool_cap30",
    "s1_heat_cap30",
]
S1_CH_TEMP = [
    "s1_hvac_sum_2h",
    "s1_hvac_sum_4h",
    "s1_hvac_sum_diff_1h",
    "s1_hvac_sum_lead_1",
]
S1_PROB_COLS = ["s1_p_cool_on", "s1_p_heat_on"]
S1_PROB_NOHH_COLS = ["s1_p_cool_on", "s1_p_heat_nohh"]


def build_routed_exog_features(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Build combined exogenous matrix (97 cols) and routed per-target column lists."""
    combined = pd.concat([train, test], ignore_index=True)
    x_base_comb, base_cols = build_v2_nodoy_base(combined)
    x_phys_comb, exog_groups = build_hvac_physics_groups(combined, x_base_comb)
    x_full_comb = pd.concat([x_base_comb, x_phys_comb], axis=1)

    train_idx = train.index
    test_comb_idx = combined.index[len(train) :]
    x_train_exog = x_full_comb.loc[train_idx].reset_index(drop=True)
    x_train_exog.index = train.index
    x_test_exog = x_full_comb.loc[test_comb_idx].reset_index(drop=True)
    x_test_exog.index = test.index

    routed_cols: dict[str, list[str]] = {}
    for tgt in TARGETS:
        cols = list(base_cols)
        for g in ROUTED_CORE_GROUPS[tgt]:
            cols.extend(exog_groups[g])
        routed_cols[tgt] = cols

    assert len(routed_cols["indoor_temperature"]) == 87
    assert len(routed_cols["cooling_energy"]) == 77
    assert len(routed_cols["heating_energy"]) == 86
    assert len(routed_cols["fan_energy"]) == 62
    assert len(x_train_exog) == len(train) and len(x_test_exog) == len(test)
    return x_train_exog, x_test_exog, routed_cols


def get_s2_cols(
    target: str,
    s2_spec: str,
    use_s1_prob: bool,
    prob_mode: str | None = None,
) -> list[str]:
    """Return clean DAG-A Stage 2 derived features (strictly zero s1_fan & zero self-target)."""
    if s2_spec == "daga_clean":
        spec_map = {
            "indoor_temperature": ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"],
            "cooling_energy": S1_IN_INST + S1_IN_TEMP + ["s1_heat"],
            "heating_energy": S1_IN_INST + ["s1_cool"],
            "fan_energy": S1_IN_INST + ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"],
        }
    elif s2_spec == "daga_in_temp":
        spec_map = {
            "indoor_temperature": ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"] + S1_CH_TEMP,
            "cooling_energy": S1_IN_INST + S1_IN_TEMP + ["s1_heat"],
            "heating_energy": S1_IN_INST + ["s1_cool"],
            "fan_energy": S1_IN_INST + ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"],
        }
    elif s2_spec == "daga_inst":
        spec_map = {
            "indoor_temperature": ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"],
            "cooling_energy": S1_IN_INST + ["s1_heat"],
            "heating_energy": S1_IN_INST + ["s1_cool"],
            "fan_energy": S1_IN_INST + ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"],
        }
    elif s2_spec == "daga_heat_temp":
        spec_map = {
            "indoor_temperature": ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"],
            "cooling_energy": S1_IN_INST + S1_IN_TEMP + ["s1_heat"],
            "heating_energy": S1_IN_INST + S1_IN_TEMP + ["s1_cool"],
            "fan_energy": S1_IN_INST + ["s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"],
        }
    else:
        raise ValueError(f"Unknown s2_spec: {s2_spec}")

    cols = list(spec_map[target])
    eff_prob = prob_mode if prob_mode is not None else ("both" if use_s1_prob else "none")
    if eff_prob == "none":
        pass
    elif eff_prob == "both":
        cols.extend(S1_PROB_COLS)
    elif eff_prob == "cool_only":
        cols.append("s1_p_cool_on")
    elif eff_prob == "nohh_heat":
        cols.extend(S1_PROB_NOHH_COLS)
    else:
        raise ValueError(f"Unknown prob_mode: {eff_prob}")

    self_tag = "s1_indoor" if target == "indoor_temperature" else f"s1_{target.split('_')[0]}"
    assert "s1_fan" not in cols, f"Forbidden s1_fan entered {target}!"
    assert self_tag not in cols, f"Self-target {self_tag} leaked into {target}!"
    return cols


def _compute_s1_v2_derived(
    s1_arr: np.ndarray,
    prob_arr: np.ndarray | None,
    frame: pd.DataFrame,
    heat_prob_col: str = "s1_p_heat_on",
) -> pd.DataFrame:
    """Compute consecutive 30-min segment Stage 1 derived signals aligned cleanly to frame.index."""
    time_utc = pd.to_datetime(frame["timestamp"], utc=True)
    order = pd.DataFrame(
        {"household_id": frame["household_id"], "time": time_utc},
        index=frame.index,
    ).sort_values(["household_id", "time"])
    idx = order.index
    previous = order["time"].groupby(order["household_id"]).diff().eq(pd.Timedelta(minutes=30))
    segments = (~previous).cumsum()

    s1_df = pd.DataFrame(
        s1_arr, index=frame.index, columns=["s1_indoor", "s1_cool", "s1_heat", "s1_fan"]
    ).loc[idx]
    csp = frame.loc[idx, "Indoor_CoolSetpoint"].astype(np.float32)
    hsp = frame.loc[idx, "Indoor_HeatSetpoint"].astype(np.float32)
    out_t = frame.loc[idx, "Outdoor_Temperature"].astype(np.float32)
    deadband = np.maximum(csp - hsp, np.float32(0.5))

    d = pd.DataFrame(index=idx)
    d["s1_indoor"] = s1_df["s1_indoor"]
    d["s1_in_minus_cool_sp"] = s1_df["s1_indoor"] - csp
    d["s1_heat_sp_minus_in"] = hsp - s1_df["s1_indoor"]
    d["s1_in_minus_out"] = s1_df["s1_indoor"] - out_t
    d["s1_in_pos_in_db"] = (s1_df["s1_indoor"] - hsp) / deadband

    seg_in = d["s1_indoor"].groupby(segments)
    d["s1_indoor_2h_mean"] = seg_in.transform(lambda s: s.rolling(4, min_periods=1).mean())
    d["s1_indoor_diff_1h"] = d["s1_indoor"] - seg_in.shift(2)
    d["s1_indoor_lag1"] = seg_in.shift(1)
    d["s1_indoor_lead1"] = seg_in.shift(-1)

    d["s1_cool"] = s1_df["s1_cool"]
    d["s1_heat"] = s1_df["s1_heat"]
    d["s1_hvac_sum"] = s1_df["s1_cool"] + s1_df["s1_heat"]
    d["s1_hvac_max"] = np.maximum(s1_df["s1_cool"], s1_df["s1_heat"])
    d["s1_hvac_diff"] = s1_df["s1_cool"] - s1_df["s1_heat"]
    d["s1_cool_cap30"] = np.clip(s1_df["s1_cool"], np.float32(0.0), np.float32(30.0))
    d["s1_heat_cap30"] = np.clip(s1_df["s1_heat"], np.float32(0.0), np.float32(30.0))

    seg_hvac = d["s1_hvac_sum"].groupby(segments)
    d["s1_hvac_sum_2h"] = seg_hvac.transform(lambda s: s.rolling(4, min_periods=1).mean())
    d["s1_hvac_sum_4h"] = seg_hvac.transform(lambda s: s.rolling(8, min_periods=1).mean())
    d["s1_hvac_sum_diff_1h"] = d["s1_hvac_sum"] - seg_hvac.shift(2)
    d["s1_hvac_sum_lead_1"] = seg_hvac.shift(-1) - d["s1_hvac_sum"]

    if prob_arr is not None:
        p_df = pd.DataFrame(prob_arr, index=frame.index, columns=["s1_p_cool_on", heat_prob_col]).loc[idx]
        d["s1_p_cool_on"] = p_df["s1_p_cool_on"]
        d[heat_prob_col] = p_df[heat_prob_col]

    for col in d.columns:
        d[col] = d[col].astype(np.float32)
    out = d.loc[frame.index]
    assert out.index.equals(frame.index)
    return out


# ---------------------------------------------------------------------------
# Stage 1 v2 (Calibrated Zero-Leakage OOF + Binary Activation Probs)
# ---------------------------------------------------------------------------
def _fit_predict_s1_v2_routed(
    x_fit: pd.DataFrame,
    y_fit: pd.DataFrame,
    x_eval_list: list[pd.DataFrame],
    routed_cols: dict[str, list[str]],
    n_jobs: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fit routed Stage 1 regressors + (cool>0, heat>0) classifiers and return (regs, probs)."""
    reg_cols_out = [[] for _ in x_eval_list]
    for tgt in TARGETS:
        cols_t = routed_cols[tgt]
        y_s = y_fit[tgt]
        m = y_s.notna()
        mdl = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=S1_V2_FIXED_CFG[tgt],
            learning_rate=0.05,
            num_leaves=31,
            force_col_wise=True,
            colsample_bytree=S1_V2_REG["colsample_bytree"],
            subsample=S1_V2_REG["subsample"],
            subsample_freq=S1_V2_REG["subsample_freq"],
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        mdl.fit(x_fit.loc[m, cols_t], y_s.loc[m])
        for i, xv in enumerate(x_eval_list):
            p = mdl.predict(xv[cols_t])
            if tgt != TARGETS[0]:
                p = np.maximum(p, 0.0)
            reg_cols_out[i].append(p.astype(np.float32))

    prob_cols_out = [[] for _ in x_eval_list]
    for clf_tgt in ["cooling_energy", "heating_energy"]:
        cols_t = routed_cols[clf_tgt]
        y_s = y_fit[clf_tgt]
        m = y_s.notna()
        y_bin = (y_s.loc[m] > 0.0).astype(np.int32)
        if y_bin.nunique() < 2:
            const_p = float(y_bin.mean()) if len(y_bin) else 0.0
            for i, xv in enumerate(x_eval_list):
                prob_cols_out[i].append(np.full(len(xv), const_p, dtype=np.float32))
            continue
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=S1_V2_CLF_ITERS,
            learning_rate=0.05,
            num_leaves=31,
            force_col_wise=True,
            colsample_bytree=S1_V2_REG["colsample_bytree"],
            subsample=S1_V2_REG["subsample"],
            subsample_freq=S1_V2_REG["subsample_freq"],
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        clf.fit(x_fit.loc[m, cols_t], y_bin)
        for i, xv in enumerate(x_eval_list):
            pr = clf.predict_proba(xv[cols_t])[:, 1]
            prob_cols_out[i].append(np.clip(pr, 0.0, 1.0).astype(np.float32))

    reg_mats = [np.column_stack(c).astype(np.float32) for c in reg_cols_out]
    prob_mats = [np.column_stack(c).astype(np.float32) for c in prob_cols_out]
    return reg_mats, prob_mats


def _score_matrix(actual_df: pd.DataFrame, pred_arr: np.ndarray) -> dict[str, float]:
    pred_df = pd.DataFrame(pred_arr, index=actual_df.index, columns=TARGETS)
    return {k: round(v, 5) for k, v in scores(actual_df, pred_df).items()}


def run_stage1(job: str, out_npz: Path, n_jobs: int) -> None:
    """Execute one zero-leakage Stage 1 v2 OOF + binary activation job."""
    t0 = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_train, x_test, routed_cols = build_routed_exog_features(train, test)

    dates = pd.to_datetime(train["timestamp"], utc=True)
    months = dates.dt.month
    q1_mask = dates < "2017-04-01"
    pre_sep_mask = dates < "2017-09-01"
    sep_mask = dates >= "2017-09-01"

    region_map = compute_climate_regions(test)
    _, va_spec = build_all_hh_group5_folds(train, region_map)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1 v2: {job}] routed_dims={ {k: len(v) for k, v in routed_cols.items()} }, n_jobs={n_jobs}", flush=True)

    if job == "calib_va_q1":
        q1_idx = train.index[q1_mask].to_numpy()
        q1_oof = np.full((len(q1_idx), 4), np.nan, dtype=np.float32)
        q1_prob = np.full((len(q1_idx), 2), np.nan, dtype=np.float32)
        q1_pos_map = {int(orig_idx): i for i, orig_idx in enumerate(q1_idx)}
        test_fold_regs: list[np.ndarray] = []
        test_fold_probs: list[np.ndarray] = []

        for f in va_spec["folds"]:
            fit_idx, val_idx = f["fit_idx"], f["val_idx"]
            reg_mats, prob_mats = _fit_predict_s1_v2_routed(
                x_train.loc[fit_idx],
                train.loc[fit_idx],
                [x_train.loc[val_idx], x_test],
                routed_cols,
                n_jobs=n_jobs,
            )
            p_val, p_te = reg_mats
            pr_val, pr_te = prob_mats
            pos = [q1_pos_map[int(i)] for i in val_idx]
            q1_oof[pos] = p_val
            q1_prob[pos] = pr_val
            test_fold_regs.append(p_te)
            test_fold_probs.append(pr_te)
            print(
                f"  [calib_va_q1] fold {f['fold']}: fit={len(fit_idx):,}, val={len(val_idx):,}, "
                f"q1_val={_score_matrix(train.loc[val_idx], p_val)}",
                flush=True,
            )

        test_mean = np.mean(np.stack(test_fold_regs, axis=0), axis=0).astype(np.float32)
        test_mean[:, 1:] = np.maximum(test_mean[:, 1:], 0.0)
        test_prob_mean = np.clip(np.mean(np.stack(test_fold_probs, axis=0), axis=0), 0.0, 1.0).astype(np.float32)

        assert np.isfinite(q1_oof).all() and (q1_oof[:, 1:] >= 0).all()
        assert np.isfinite(test_mean).all() and (test_mean[:, 1:] >= 0).all()
        assert np.isfinite(q1_prob).all() and (q1_prob >= 0).all() and (q1_prob <= 1).all()
        assert np.isfinite(test_prob_mean).all() and (test_prob_mean >= 0).all() and (test_prob_mean <= 1).all()
        print("  [calib_va_q1] POOLED Q1:", _score_matrix(train.loc[q1_idx], q1_oof), flush=True)
        np.savez(
            out_npz,
            q1_idx=q1_idx,
            q1_oof=q1_oof,
            q1_prob=q1_prob,
            test_mean=test_mean,
            test_prob_mean=test_prob_mean,
        )

    elif job == "calib_va_q23":
        q23_idx = train.index[~q1_mask].to_numpy()
        q23_oof = np.full((len(q23_idx), 4), np.nan, dtype=np.float32)
        q23_prob = np.full((len(q23_idx), 2), np.nan, dtype=np.float32)
        q23_pos_map = {int(orig_idx): i for i, orig_idx in enumerate(q23_idx)}

        for m in [4, 5, 6, 7, 8, 9]:
            val_mask = months == m
            fit_mask = (~q1_mask) & (months != m)
            assert not (q1_mask & fit_mask).any(), "Q1 leaked into calib_va_q23!"
            assert not (fit_mask & val_mask).any()
            reg_mats, prob_mats = _fit_predict_s1_v2_routed(
                x_train.loc[fit_mask],
                train.loc[fit_mask],
                [x_train.loc[val_mask]],
                routed_cols,
                n_jobs=n_jobs,
            )
            p_val = reg_mats[0]
            pr_val = prob_mats[0]
            val_idx = train.index[val_mask]
            pos = [q23_pos_map[int(i)] for i in val_idx]
            q23_oof[pos] = p_val
            q23_prob[pos] = pr_val
            print(
                f"  [calib_va_q23] month {m}: fit={int(fit_mask.sum()):,}, val={len(val_idx):,}, "
                f"val={_score_matrix(train.loc[val_idx], p_val)}",
                flush=True,
            )

        assert np.isfinite(q23_oof).all() and (q23_oof[:, 1:] >= 0).all()
        assert np.isfinite(q23_prob).all() and (q23_prob >= 0).all() and (q23_prob <= 1).all()
        print("  [calib_va_q23] POOLED Q2-Q3:", _score_matrix(train.loc[q23_idx], q23_oof), flush=True)
        np.savez(out_npz, q23_idx=q23_idx, q23_oof=q23_oof, q23_prob=q23_prob)

    elif job == "calib_vc":
        train_oof = np.full((len(train), 4), np.nan, dtype=np.float32)
        train_prob = np.full((len(train), 2), np.nan, dtype=np.float32)
        blocks = [(1, 2), (3, 4), (5, 6), (7, 8)]
        for m1, m2 in blocks:
            val_mask = months.isin([m1, m2])
            fit_mask = pre_sep_mask & (~val_mask)
            assert not (sep_mask & fit_mask).any(), "Sep leaked into calib_vc!"
            reg_mats, prob_mats = _fit_predict_s1_v2_routed(
                x_train.loc[fit_mask],
                train.loc[fit_mask],
                [x_train.loc[val_mask]],
                routed_cols,
                n_jobs=n_jobs,
            )
            train_oof[val_mask.to_numpy()] = reg_mats[0]
            train_prob[val_mask.to_numpy()] = prob_mats[0]
            print(
                f"  [calib_vc] block {m1}-{m2}: fit={int(fit_mask.sum()):,}, val={int(val_mask.sum()):,}, "
                f"val={_score_matrix(train.loc[val_mask], reg_mats[0])}",
                flush=True,
            )

        reg_sep, prob_sep = _fit_predict_s1_v2_routed(
            x_train.loc[pre_sep_mask],
            train.loc[pre_sep_mask],
            [x_train.loc[sep_mask]],
            routed_cols,
            n_jobs=n_jobs,
        )
        train_oof[sep_mask.to_numpy()] = reg_sep[0]
        train_prob[sep_mask.to_numpy()] = prob_sep[0]

        assert np.isfinite(train_oof).all() and (train_oof[:, 1:] >= 0).all()
        assert np.isfinite(train_prob).all() and (train_prob >= 0).all() and (train_prob <= 1).all()
        print("  [calib_vc] POOLED Jan-Aug:", _score_matrix(train.loc[pre_sep_mask], train_oof[pre_sep_mask.to_numpy()]), flush=True)
        print("  [calib_vc] POOLED Sep    :", _score_matrix(train.loc[sep_mask], train_oof[sep_mask.to_numpy()]), flush=True)
        np.savez(out_npz, train_oof=train_oof, train_prob=train_prob)

    else:
        raise ValueError(f"Unknown job: {job}")

    print(f"[Stage 1 v2: {job}] saved {out_npz} in {time.time() - t0:.1f}s", flush=True)


def run_stage1_heat_nohh(job: str, out_npz: Path, n_jobs: int) -> None:
    """Fit household_id-free Stage 1 binary heating activation classifier for Q1/non-Q1 symmetry."""
    from sklearn.metrics import log_loss, roc_auc_score

    t0 = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_train, x_test, routed_cols = build_routed_exog_features(train, test)

    heat_nohh_cols = [c for c in routed_cols["heating_energy"] if c != "household_id"]
    assert "household_id" not in heat_nohh_cols and len(heat_nohh_cols) == 85

    dates = pd.to_datetime(train["timestamp"], utc=True)
    months = dates.dt.month
    q1_mask = dates < "2017-04-01"
    pre_sep_mask = dates < "2017-09-01"
    sep_mask = dates >= "2017-09-01"

    region_map = compute_climate_regions(test)
    _, va_spec = build_all_hh_group5_folds(train, region_map)

    def _fit_pred(fit_mask_idx, eval_dfs: list[pd.DataFrame]) -> list[np.ndarray]:
        y_s = train.loc[fit_mask_idx, "heating_energy"]
        m = y_s.notna()
        valid_i = y_s.index[m]
        y_bin = (y_s.loc[valid_i] > 0.0).astype(np.int32)
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=S1_V2_CLF_ITERS,
            learning_rate=0.05,
            num_leaves=31,
            force_col_wise=True,
            colsample_bytree=S1_V2_REG["colsample_bytree"],
            subsample=S1_V2_REG["subsample"],
            subsample_freq=S1_V2_REG["subsample_freq"],
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        clf.fit(x_train.loc[valid_i, heat_nohh_cols], y_bin)
        return [np.clip(clf.predict_proba(df[heat_nohh_cols])[:, 1], 0.0, 1.0).astype(np.float32) for df in eval_dfs]

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1 Heat NOHH: {job}] features={len(heat_nohh_cols)} (no household_id), n_jobs={n_jobs}", flush=True)

    if job == "calib_va_q1":
        q1_idx = train.index[q1_mask].to_numpy()
        q1_prob_nohh = np.full(len(q1_idx), np.nan, dtype=np.float32)
        q1_pos_map = {int(orig_idx): i for i, orig_idx in enumerate(q1_idx)}
        te_folds: list[np.ndarray] = []
        for f in va_spec["folds"]:
            fit_idx, val_idx = f["fit_idx"], f["val_idx"]
            p_val, p_te = _fit_pred(fit_idx, [x_train.loc[val_idx], x_test])
            pos = [q1_pos_map[int(i)] for i in val_idx]
            q1_prob_nohh[pos] = p_val
            te_folds.append(p_te)
        test_prob_nohh_mean = np.clip(np.mean(np.stack(te_folds, axis=0), axis=0), 0.0, 1.0).astype(np.float32)
        assert np.isfinite(q1_prob_nohh).all() and np.isfinite(test_prob_nohh_mean).all()

        yv = train.loc[q1_idx, "heating_energy"].to_numpy()
        mv = np.isfinite(yv)
        yb = (yv[mv] > 0.0).astype(int)
        print(
            f"  [calib_va_q1 NOHH] Q1 AUC={roc_auc_score(yb, q1_prob_nohh[mv]):.5f}, "
            f"logloss={log_loss(yb, np.clip(q1_prob_nohh[mv], 1e-6, 1 - 1e-6)):.5f}",
            flush=True,
        )
        np.savez(out_npz, q1_idx=q1_idx, q1_prob_nohh=q1_prob_nohh, test_prob_nohh_mean=test_prob_nohh_mean)

    elif job == "calib_va_q23":
        q23_idx = train.index[~q1_mask].to_numpy()
        q23_prob_nohh = np.full(len(q23_idx), np.nan, dtype=np.float32)
        q23_pos_map = {int(orig_idx): i for i, orig_idx in enumerate(q23_idx)}
        for m in [4, 5, 6, 7, 8, 9]:
            val_mask = months == m
            fit_mask = (~q1_mask) & (months != m)
            assert not (q1_mask & fit_mask).any(), "Q1 leaked into calib_va_q23!"
            [p_val] = _fit_pred(train.index[fit_mask], [x_train.loc[val_mask]])
            val_idx = train.index[val_mask]
            pos = [q23_pos_map[int(i)] for i in val_idx]
            q23_prob_nohh[pos] = p_val
        assert np.isfinite(q23_prob_nohh).all()
        yv = train.loc[q23_idx, "heating_energy"].to_numpy()
        mv = np.isfinite(yv)
        yb = (yv[mv] > 0.0).astype(int)
        print(
            f"  [calib_va_q23 NOHH] Q2-Q3 AUC={roc_auc_score(yb, q23_prob_nohh[mv]):.5f}, "
            f"logloss={log_loss(yb, np.clip(q23_prob_nohh[mv], 1e-6, 1 - 1e-6)):.5f}",
            flush=True,
        )
        np.savez(out_npz, q23_idx=q23_idx, q23_prob_nohh=q23_prob_nohh)

    elif job == "calib_vc":
        train_prob_nohh = np.full(len(train), np.nan, dtype=np.float32)
        for m1, m2 in [(1, 2), (3, 4), (5, 6), (7, 8)]:
            val_mask = months.isin([m1, m2])
            fit_mask = pre_sep_mask & (~val_mask)
            assert not (sep_mask & fit_mask).any(), "Sep leaked into calib_vc!"
            [p_val] = _fit_pred(train.index[fit_mask], [x_train.loc[val_mask]])
            train_prob_nohh[val_mask.to_numpy()] = p_val
        [p_sep] = _fit_pred(train.index[pre_sep_mask], [x_train.loc[sep_mask]])
        train_prob_nohh[sep_mask.to_numpy()] = p_sep
        assert np.isfinite(train_prob_nohh).all()
        for nm, msk in [("Jan-Aug", pre_sep_mask.to_numpy()), ("Sep Blind", sep_mask.to_numpy())]:
            yv = train.loc[msk, "heating_energy"].to_numpy()
            mv = np.isfinite(yv)
            yb = (yv[mv] > 0.0).astype(int)
            p_sub = train_prob_nohh[msk][mv]
            print(f"  [calib_vc NOHH] {nm:9s} AUC={roc_auc_score(yb, p_sub):.5f}, logloss={log_loss(yb, np.clip(p_sub, 1e-6, 1 - 1e-6)):.5f}", flush=True)
        np.savez(out_npz, train_prob_nohh=train_prob_nohh)

    print(f"[Stage 1 Heat NOHH: {job}] saved {out_npz} in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# P2 Helpers: Covariate Density Ratio Weighting & linear_tree Safeguards
# ---------------------------------------------------------------------------
def _compute_temp_density_weights(
    fit_temps: np.ndarray,
    target_temps: np.ndarray,
    clip_low: float,
    clip_high: float,
) -> np.ndarray:
    """Smooth 2F-bin histogram density ratio w(T) = clip(P_test(T)/P_train(T), low, high), mean=1."""
    edges = np.arange(-20.0, 122.0, 2.0, dtype=np.float64)
    ft = np.asarray(fit_temps, dtype=np.float64)
    tt = np.asarray(target_temps, dtype=np.float64)
    ft_valid = ft[np.isfinite(ft)]
    tt_valid = tt[np.isfinite(tt)]

    h_fit, _ = np.histogram(ft_valid, bins=edges)
    h_tgt, _ = np.histogram(tt_valid, bins=edges)

    kx = np.arange(-4, 5, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / 1.5) ** 2)
    kern /= kern.sum()

    p_fit = np.convolve(h_fit.astype(np.float64), kern, mode="same")
    p_tgt = np.convolve(h_tgt.astype(np.float64), kern, mode="same")
    p_fit = np.maximum(p_fit / max(p_fit.sum(), 1.0), 1e-5)
    p_tgt = np.maximum(p_tgt / max(p_tgt.sum(), 1.0), 1e-5)

    bin_idx = np.clip(np.searchsorted(edges, ft, side="right") - 1, 0, len(p_fit) - 1)
    ratio = p_tgt[bin_idx] / p_fit[bin_idx]
    w = np.clip(ratio, clip_low, clip_high)
    w = np.where(np.isfinite(ft), w, 1.0)
    w = w / np.mean(w)
    return w.astype(np.float32)


def _select_lt_cols(cols: list[str], lt_compact: bool) -> list[str]:
    """Filter quadratic feature (always) and optionally restrict to compact non-collinear subset."""
    filtered = [c for c in cols if c != "heat_delta_pos_sq"]
    if not lt_compact:
        return filtered
    allowed_set = set(LT_COMPACT_BASE_COLS) | set(S1_IN_INST) | set(S1_IN_TEMP) | {"s1_cool", "s1_heat", "s1_hvac_sum", "s1_hvac_max", "s1_hvac_diff"} | set(S1_PROB_COLS) | set(S1_PROB_NOHH_COLS)
    out = [c for c in filtered if c in allowed_set]
    return out


def _safe_clip_target(arr: np.ndarray, target: str) -> np.ndarray:
    """Apply safe physical bounds for prediction outputs (especially linear_tree cold extrapolation)."""
    if target == "indoor_temperature":
        return np.clip(arr, 40.0, 100.0)
    if target == "fan_energy":
        return np.clip(arr, 0.0, 30.0)
    if target in ("cooling_energy", "heating_energy"):
        return np.clip(arr, 0.0, 60.0)
    return arr


def _cold_q4_sanity_stats(
    raw_pred: np.ndarray,
    clipped_pred: np.ndarray,
    test_out_temps: np.ndarray,
    temp_thresh: float = 2.0,
) -> dict:
    """Inspect unclipped & clipped quantiles on extreme Test Q4 temperatures (< train min 2.0F)."""
    m = np.isfinite(test_out_temps) & (test_out_temps < temp_thresh)
    if not m.any():
        return {"n": 0}
    r = raw_pred[m].astype(np.float64)
    c = clipped_pred[m].astype(np.float64)
    pct_clipped = float(100.0 * (np.abs(r - c) > 1e-6).mean())
    return {
        "n": int(m.sum()),
        "raw_min": round(float(np.min(r)), 3),
        "raw_p05": round(float(np.quantile(r, 0.05)), 3),
        "raw_p50": round(float(np.quantile(r, 0.50)), 3),
        "raw_p95": round(float(np.quantile(r, 0.95)), 3),
        "raw_max": round(float(np.max(r)), 3),
        "raw_mean": round(float(np.mean(r)), 3),
        "clipped_mean": round(float(np.mean(c)), 3),
        "pct_clipped": round(pct_clipped, 2),
    }


def _make_lgb_regressor(
    n_estimators: int,
    colsample: float,
    n_jobs: int,
    linear_tree: bool = False,
    lt_objective: str = "regression_l1",
    lt_lambda: float = 10.0,
    lt_min_child: int = 200,
    lt_max_depth: int = 6,
    lt_num_leaves: int = 31,
    lt_huber_alpha: float = 5.0,
    random_state: int = 42,
) -> lgb.LGBMRegressor:
    """Construct either standard L1 LGBM or regularized linear_tree LGBM regressor."""
    kwargs: dict = {
        "n_estimators": int(n_estimators),
        "learning_rate": 0.05,
        "colsample_bytree": float(colsample),
        "subsample": 0.8,
        "subsample_freq": 1,
        "force_col_wise": True,
        "verbosity": -1,
        "n_jobs": int(n_jobs),
        "random_state": int(random_state),
    }
    if linear_tree:
        kwargs["objective"] = lt_objective
        if lt_objective == "huber":
            kwargs["alpha"] = float(lt_huber_alpha)
        kwargs["linear_tree"] = True
        kwargs["linear_lambda"] = float(lt_lambda)
        kwargs["min_child_samples"] = int(lt_min_child)
        kwargs["max_depth"] = int(lt_max_depth)
        kwargs["num_leaves"] = int(lt_num_leaves)
    else:
        kwargs["objective"] = "regression_l1"
        kwargs["num_leaves"] = 31
    return lgb.LGBMRegressor(**kwargs)


# ---------------------------------------------------------------------------
# Pure Cold-Tail Extrapolation Slice Benchmark (`T >= 25F -> T < 25F & < 20F`)
# ---------------------------------------------------------------------------
def run_cold_slice(out_json: Path, n_jobs: int) -> None:
    """Benchmark P2 density-ratio & linear_tree pure cold-tail extrapolation on T < 25F / < 20F."""
    t0 = time.time()
    print("[Cold-Tail Slice] Loading train.csv and test.csv...", flush=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)

    tr_out = train["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    te_out = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)

    fit_mask = np.isfinite(tr_out) & (tr_out >= 25.0)
    val25_mask = np.isfinite(tr_out) & (tr_out < 25.0)
    val20_mask = np.isfinite(tr_out) & (tr_out < 20.0)
    print(
        f"[Cold-Tail Slice] fit(T>=25F)={int(fit_mask.sum()):,} | "
        f"val(T<25F)={int(val25_mask.sum()):,} | val(T<20F)={int(val20_mask.sum()):,} | "
        f"test(T<2F)={int((np.isfinite(te_out) & (te_out < 2.0)).sum()):,}",
        flush=True,
    )

    slice_specs = [
        {"name": "std_l1_base", "linear_tree": False, "dr": None},
        {"name": "std_l1_dr_soft", "linear_tree": False, "dr": (0.5, 2.0)},
        {"name": "std_l1_dr_med", "linear_tree": False, "dr": (0.3, 3.0)},
        {"name": "lt_l1_full_lam1", "linear_tree": True, "obj": "regression_l1", "lam": 1.0, "compact": False, "dr": None},
        {"name": "lt_l1_full_lam10", "linear_tree": True, "obj": "regression_l1", "lam": 10.0, "compact": False, "dr": None},
        {"name": "lt_l1_full_lam50", "linear_tree": True, "obj": "regression_l1", "lam": 50.0, "compact": False, "dr": None},
        {"name": "lt_huber_full_lam10", "linear_tree": True, "obj": "huber", "lam": 10.0, "compact": False, "dr": None},
        {"name": "lt_huber_full_lam50", "linear_tree": True, "obj": "huber", "lam": 50.0, "compact": False, "dr": None},
        {"name": "lt_l1_compact_lam10", "linear_tree": True, "obj": "regression_l1", "lam": 10.0, "compact": True, "dr": None},
        {"name": "lt_huber_compact_lam10", "linear_tree": True, "obj": "huber", "lam": 10.0, "compact": True, "dr": None},
    ]

    results: dict[str, dict] = {}
    for target in ["heating_energy", "indoor_temperature"]:
        y_all = train[target].to_numpy(dtype=np.float64)
        valid_fit = fit_mask & np.isfinite(y_all)
        valid_25 = val25_mask & np.isfinite(y_all)
        valid_20 = val20_mask & np.isfinite(y_all)
        h_alpha = 5.0 if target == "heating_energy" else 2.0
        n_est = S1_V2_FIXED_CFG[target]

        t_res: dict[str, dict] = {
            "meta": {
                "n_fit": int(valid_fit.sum()),
                "n_lt25": int(valid_25.sum()),
                "true_mean_lt25": round(float(y_all[valid_25].mean()), 4),
                "n_lt20": int(valid_20.sum()),
                "true_mean_lt20": round(float(y_all[valid_20].mean()), 4),
            },
            "models": {},
            "blends_with_base": {},
        }
        base_v25 = None
        base_te_clip = None

        print(f"\n--- Cold-Tail Slice Target: {target} (n_est={n_est}) ---", flush=True)
        for cfg in slice_specs:
            tc = time.time()
            cols = list(routed_cols[target])
            if cfg["linear_tree"]:
                cols = _select_lt_cols(cols, lt_compact=cfg["compact"])

            sw = None
            if cfg["dr"] is not None:
                sw = _compute_temp_density_weights(tr_out[valid_fit], te_out, cfg["dr"][0], cfg["dr"][1])

            mdl = _make_lgb_regressor(
                n_estimators=n_est,
                colsample=0.8,
                n_jobs=n_jobs,
                linear_tree=cfg["linear_tree"],
                lt_objective=cfg.get("obj", "regression_l1"),
                lt_lambda=cfg.get("lam", 10.0),
                lt_min_child=200,
                lt_max_depth=6,
                lt_num_leaves=31,
                lt_huber_alpha=h_alpha,
            )
            mdl.fit(x_tr_exog.loc[valid_fit, cols], y_all[valid_fit], sample_weight=sw)
            raw_v25 = mdl.predict(x_tr_exog.loc[valid_25, cols])
            clip_v25 = _safe_clip_target(raw_v25, target)
            raw_te = mdl.predict(x_te_exog[cols])
            clip_te = _safe_clip_target(raw_te, target)

            # Evaluate on <25F and <20F (using matching subset of val25 predictions)
            is_20_in_25 = tr_out[valid_25] < 20.0
            y25 = y_all[valid_25]
            y20 = y25[is_20_in_25]
            p25 = clip_v25
            p20 = clip_v25[is_20_in_25]

            mae25 = float(np.abs(y25 - p25).mean())
            bias25 = float((p25 - y25).mean())
            mae20 = float(np.abs(y20 - p20).mean())
            bias20 = float((p20 - y20).mean())
            q4_lt2 = _cold_q4_sanity_stats(raw_te, clip_te, te_out, temp_thresh=2.0)

            entry = {
                "n_features": len(cols),
                "elapsed_sec": round(time.time() - tc, 2),
                "lt25_mae": round(mae25, 5),
                "lt25_bias": round(bias25, 5),
                "lt25_pred_mean": round(float(p25.mean()), 4),
                "lt20_mae": round(mae20, 5),
                "lt20_bias": round(bias20, 5),
                "lt20_pred_mean": round(float(p20.mean()), 4),
                "q4_lt2f": q4_lt2,
                "q4_all_mean": round(float(clip_te.mean()), 5),
            }
            t_res["models"][cfg["name"]] = entry
            print(
                f"  [{cfg['name']:22s}] ({len(cols):2d}f, {entry['elapsed_sec']:5.1f}s) | "
                f"<25F MAE={mae25:.5f} (bias={bias25:+.3f}) | "
                f"<20F MAE={mae20:.5f} (bias={bias20:+.3f}) | "
                f"Q4<2F raw=[{q4_lt2['raw_min']:.1f}, {q4_lt2['raw_max']:.1f}]",
                flush=True,
            )

            if cfg["name"] == "std_l1_base":
                base_v25 = clip_v25
                base_te_clip = clip_te
            elif cfg["linear_tree"] and base_v25 is not None and base_te_clip is not None:
                for w_lt in (0.3, 0.5):
                    b25 = (1.0 - w_lt) * base_v25 + w_lt * clip_v25
                    b20 = b25[is_20_in_25]
                    bte = (1.0 - w_lt) * base_te_clip + w_lt * clip_te
                    b_name = f"blend_{int(round(w_lt * 100)):02d}_{cfg['name']}"
                    t_res["blends_with_base"][b_name] = {
                        "lt25_mae": round(float(np.abs(y25 - b25).mean()), 5),
                        "lt25_bias": round(float((b25 - y25).mean()), 5),
                        "lt20_mae": round(float(np.abs(y20 - b20).mean()), 5),
                        "lt20_bias": round(float((b20 - y20).mean()), 5),
                        "q4_lt2f_clipped_mean": round(float(bte[te_out < 2.0].mean()), 3),
                        "q4_all_mean": round(float(bte.mean()), 5),
                    }
        results[target] = t_res

    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {"total_elapsed_sec": round(time.time() - t0, 2), "results": results}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n[Cold-Tail Slice] Saved {out_json} in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 2 Evaluation (DAG-A + P2 Density Weighting / linear_tree / Hurdle)
# ---------------------------------------------------------------------------
def _load_s1_v2_arrays(
    va_q1_npz: Path,
    va_q23_npz: Path,
    vc_npz: Path,
    train_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    va1 = np.load(va_q1_npz)
    va23 = np.load(va_q23_npz)
    vc = np.load(vc_npz)

    s1_va_tr = np.full((train_len, 4), np.nan, dtype=np.float32)
    s1_va_pr = np.full((train_len, 2), np.nan, dtype=np.float32)
    s1_va_tr[va1["q1_idx"]] = va1["q1_oof"]
    s1_va_tr[va23["q23_idx"]] = va23["q23_oof"]
    s1_va_pr[va1["q1_idx"]] = va1["q1_prob"]
    s1_va_pr[va23["q23_idx"]] = va23["q23_prob"]

    s1_va_te = va1["test_mean"].astype(np.float32)
    s1_va_te_pr = va1["test_prob_mean"].astype(np.float32)
    s1_vc_tr = vc["train_oof"].astype(np.float32)
    s1_vc_pr = vc["train_prob"].astype(np.float32)

    for arr in [s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr]:
        assert np.isfinite(arr).all(), "Non-finite entries found in Stage 1 v2 OOF arrays!"
    assert len(s1_vc_tr) == train_len
    return s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr


def _eval_split_taes_flexible(
    split_spec: dict,
    target: str,
    x_train_t: pd.DataFrame,
    train: pd.DataFrame,
    n_jobs: int,
    colsample: float,
    x_test_t: pd.DataFrame | None = None,
    dr_clip: tuple[float, float] | None = None,
    test_out_temps: np.ndarray | None = None,
    linear_tree: bool = False,
    lt_objective: str = "regression_l1",
    lt_lambda: float = 10.0,
    lt_min_child: int = 200,
    lt_max_depth: int = 6,
    lt_num_leaves: int = 31,
    lt_huber_alpha: float = 5.0,
    extra_params: dict | None = None,
    resid_fn=None,
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Fit TAES LGBM (standard or linear_tree, optional density-ratio sample_weight).

    ``extra_params`` are passed to ``LGBMRegressor.set_params`` (e.g. monotone constraints).
    ``resid_fn(fit_idx) -> (base_train, base_test)`` turns the model into a residual model
    on ``y - base`` (base fitted on the fold's fit rows only); predictions add the base back.
    """
    t0 = time.time()
    max_iter, es_rounds = TAES_CFG[target]
    eval_idx = split_spec["eval_idx"]
    oof = pd.Series(index=eval_idx, dtype=float)
    fold_maes: list[float] = []
    fold_iters: list[int] = []
    fold_test_raw: list[np.ndarray] = []

    tr_out_all = train["Outdoor_Temperature"].to_numpy(dtype=np.float64)

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        y_fit = train.loc[fit_idx, target]
        m_fit = y_fit.notna()
        valid_fit_idx = y_fit.index[m_fit]
        base_tr = base_te = None
        y_work = train[target]
        if resid_fn is not None:
            base_tr, base_te = resid_fn(np.asarray(valid_fit_idx))
            y_work = train[target] - pd.Series(base_tr, index=train.index)
            y_fit = y_work.loc[fit_idx]

        sw = None
        if dr_clip is not None:
            assert test_out_temps is not None
            sw = _compute_temp_density_weights(
                tr_out_all[valid_fit_idx], test_out_temps, dr_clip[0], dr_clip[1]
            )

        mdl = _make_lgb_regressor(
            n_estimators=max_iter,
            colsample=colsample,
            n_jobs=n_jobs,
            linear_tree=linear_tree,
            lt_objective=lt_objective,
            lt_lambda=lt_lambda,
            lt_min_child=lt_min_child,
            lt_max_depth=lt_max_depth,
            lt_num_leaves=lt_num_leaves,
            lt_huber_alpha=lt_huber_alpha,
        )
        if extra_params:
            mdl.set_params(**extra_params)
        if es_rounds > 0:
            y_val_s = train.loc[val_idx, target]
            m_val = y_val_s.notna()
            valid_val_idx = y_val_s.index[m_val]
            # ES_MODE=val: legacy (scored fold). ES_MODE=inner: holdout from fit rows, then refit.
            es_fit_idx, es_val_idx, keep = es_policy.es_rows(split_spec, f, valid_fit_idx, valid_val_idx)
            sw_es = sw if (sw is None or keep is None) else sw[keep]
            # Keep eval_set strictly unweighted for honest Target-Aware Early Stopping!
            mdl.fit(
                x_train_t.loc[es_fit_idx],
                y_work.loc[es_fit_idx],
                sample_weight=sw_es,
                eval_set=[(x_train_t.loc[es_val_idx], y_work.loc[es_val_idx])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            best_iter = int(mdl.best_iteration_ or max_iter)
            if keep is not None:
                mdl.set_params(n_estimators=best_iter)
                mdl.fit(x_train_t.loc[valid_fit_idx], y_fit.loc[valid_fit_idx], sample_weight=sw)
        else:
            mdl.fit(x_train_t.loc[valid_fit_idx], y_fit.loc[valid_fit_idx], sample_weight=sw)
            best_iter = int(max_iter)

        raw_val = mdl.predict(x_train_t.loc[val_idx])
        if base_tr is not None:
            raw_val = raw_val + base_tr[np.asarray(val_idx)]
        p_val = _safe_clip_target(raw_val, target)
        oof.loc[val_idx] = p_val
        fold_maes.append(round(float((train.loc[val_idx, target] - p_val).abs().mean()), 5))
        fold_iters.append(best_iter)
        if x_test_t is not None:
            raw_te = mdl.predict(x_test_t).astype(np.float64)
            if base_te is not None:
                raw_te = raw_te + base_te
            fold_test_raw.append(raw_te)

    pooled_mae = round(float((train.loc[eval_idx, target] - oof).abs().mean()), 5)
    test_raw_mean: np.ndarray | None = None
    test_clip_mean: np.ndarray | None = None
    if x_test_t is not None:
        raw_stack = np.stack(fold_test_raw, axis=0)
        test_raw_mean = np.mean(raw_stack, axis=0).astype(np.float32)
        test_clip_mean = _safe_clip_target(np.mean(np.stack([_safe_clip_target(a, target) for a in raw_stack], axis=0), axis=0), target).astype(np.float32)

    info = {
        "pooled_mae": pooled_mae,
        "fold_maes": fold_maes,
        "fold_iters": fold_iters,
        "iter_mean": round(float(np.mean(fold_iters)), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return info, oof.to_numpy(dtype=np.float32), test_clip_mean, test_raw_mean


def _fit_hurdle_pair_on_split(
    split_spec: dict,
    target: str,
    x_train_t: pd.DataFrame,
    train: pd.DataFrame,
    n_jobs: int,
    colsample: float,
    x_test_t: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Fit Stage 2 binary activation classifier P(y>0) + positive L1 regressor E[y|y>0]."""
    eval_idx = split_spec["eval_idx"]
    p_oof = pd.Series(index=eval_idx, dtype=np.float32)
    m_oof = pd.Series(index=eval_idx, dtype=np.float32)
    p_te_folds: list[np.ndarray] = []
    m_te_folds: list[np.ndarray] = []

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        y_fit = train.loc[fit_idx, target]
        y_val = train.loc[val_idx, target]
        mf = y_fit.notna()
        mv = y_val.notna()
        fi, vi = y_fit.index[mf], y_val.index[mv]

        yb_fit = (y_fit.loc[fi] > 0.0).astype(np.int32)
        yb_val = (y_val.loc[vi] > 0.0).astype(np.int32)

        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=colsample,
            subsample=0.8,
            subsample_freq=1,
            force_col_wise=True,
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        clf.fit(
            x_train_t.loc[fi],
            yb_fit,
            eval_set=[(x_train_t.loc[vi], yb_val)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_oof.loc[val_idx] = np.clip(clf.predict_proba(x_train_t.loc[val_idx])[:, 1], 0.0, 1.0).astype(np.float32)
        if x_test_t is not None:
            p_te_folds.append(np.clip(clf.predict_proba(x_test_t)[:, 1], 0.0, 1.0))

        # Positive L1 conditional regressor on y > 0
        pos_fi = fi[y_fit.loc[fi].to_numpy() > 0.0]
        pos_vi = vi[y_val.loc[vi].to_numpy() > 0.0]
        reg = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=colsample,
            subsample=0.8,
            subsample_freq=1,
            force_col_wise=True,
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        if len(pos_vi) >= 20:
            reg.fit(
                x_train_t.loc[pos_fi],
                y_fit.loc[pos_fi],
                eval_set=[(x_train_t.loc[pos_vi], y_val.loc[pos_vi])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        else:
            reg.set_params(n_estimators=200)
            reg.fit(x_train_t.loc[pos_fi], y_fit.loc[pos_fi])
        m_oof.loc[val_idx] = _safe_clip_target(reg.predict(x_train_t.loc[val_idx]), target).astype(np.float32)
        if x_test_t is not None:
            m_te_folds.append(_safe_clip_target(reg.predict(x_test_t), target))

    p_te = np.mean(np.stack(p_te_folds, axis=0), axis=0).astype(np.float32) if x_test_t is not None else None
    m_te = np.mean(np.stack(m_te_folds, axis=0), axis=0).astype(np.float32) if x_test_t is not None else None
    return p_oof.to_numpy(dtype=np.float32), m_oof.to_numpy(dtype=np.float32), p_te, m_te


def run_stage2(args: argparse.Namespace) -> None:
    """Run clean DAG-A Stage 2A/2B evaluation across View A and View C + P2 & Hurdle analysis."""
    t_start = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)

    region_map = compute_climate_regions(test)
    splits = {
        "region_load_viewA": build_stratified_view_a_folds(train, region_map, use_targets=True),
        "sep_forward": build_splits(train)["sep_forward"],
    }

    s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr = _load_s1_v2_arrays(
        Path(args.s1_va_npz),
        Path(args.s1_va_q23_npz),
        Path(args.s1_vc_npz),
        train_len=len(train),
    )

    eff_prob = args.prob_mode if args.prob_mode is not None else ("both" if args.use_s1_prob else "none")
    heat_prob_col = "s1_p_heat_nohh" if eff_prob == "nohh_heat" else "s1_p_heat_on"
    if eff_prob == "nohh_heat":
        nohh_dir = Path(args.s1_heat_nohh_dir)
        nh1 = np.load(nohh_dir / "s1_heat_prob_nohh_va_q1.npz")
        nh23 = np.load(nohh_dir / "s1_heat_prob_nohh_va_q23.npz")
        nhvc = np.load(nohh_dir / "s1_heat_prob_nohh_vc.npz")

        s1_va_pr = s1_va_pr.copy()
        s1_va_pr[nh1["q1_idx"], 1] = nh1["q1_prob_nohh"]
        s1_va_pr[nh23["q23_idx"], 1] = nh23["q23_prob_nohh"]
        s1_va_te_pr = s1_va_te_pr.copy()
        s1_va_te_pr[:, 1] = nh1["test_prob_nohh_mean"]
        s1_vc_pr = s1_vc_pr.copy()
        s1_vc_pr[:, 1] = nhvc["train_prob_nohh"]

        assert "household_id" not in [c for c in routed_cols["heating_energy"] if c != "household_id"]
        for arr in [s1_va_pr, s1_va_te_pr, s1_vc_pr]:
            assert np.isfinite(arr).all()

    print("Building Stage 1 v2 derived cross-target signals (View A combined & View C train-only)...", flush=True)
    combined = pd.concat([train, test], ignore_index=True)
    d_va_comb = _compute_s1_v2_derived(
        np.vstack([s1_va_tr, s1_va_te]),
        np.vstack([s1_va_pr, s1_va_te_pr]),
        combined,
        heat_prob_col=heat_prob_col,
    )
    d_va_tr = d_va_comb.loc[train.index].reset_index(drop=True)
    d_va_tr.index = train.index
    d_va_te = d_va_comb.loc[combined.index[len(train) :]].reset_index(drop=True)
    d_va_te.index = test.index

    d_vc_tr = _compute_s1_v2_derived(s1_vc_tr, s1_vc_pr, train, heat_prob_col=heat_prob_col)

    target_list = TARGETS if args.targets.strip().lower() == "all" else [t.strip() for t in args.targets.split(",") if t.strip()]
    dr_clip: tuple[float, float] | None = None
    if args.dr_clip:
        parts = [float(x.strip()) for x in args.dr_clip.split(",")]
        assert len(parts) == 2
        dr_clip = (parts[0], parts[1])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    te_out_temps = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)

    va_idx = splits["region_load_viewA"]["eval_idx"].to_numpy()
    vc_idx = splits["sep_forward"]["eval_idx"].to_numpy()
    va_oof_mat = np.full((len(va_idx), 4), np.nan, dtype=np.float32)
    vc_oof_mat = np.full((len(vc_idx), 4), np.nan, dtype=np.float32)
    test_clip_mat = np.full((len(test), 4), np.nan, dtype=np.float32)
    test_raw_mat = np.full((len(test), 4), np.nan, dtype=np.float32)

    va_results: dict[str, dict] = {}
    vc_results: dict[str, dict] = {}
    q4_sanity: dict[str, dict] = {}
    hurdle_results: dict[str, dict] = {}
    hurdle_arrays: dict[str, np.ndarray] = {"va_idx": va_idx, "vc_idx": vc_idx}

    print("\n" + "=" * 92)
    print(
        f"STAGE 2 '{args.name}' | spec={args.s2_spec} | colsample={args.colsample} | "
        f"prob_mode={eff_prob} | dr_clip={dr_clip} | lt={args.linear_tree} | "
        f"targets={target_list}"
    )
    print("=" * 92, flush=True)

    for target in target_list:
        t_pos = TARGETS.index(target)
        exog_cols_t = list(routed_cols[target])
        s2_cols_t = get_s2_cols(target, args.s2_spec, args.use_s1_prob, prob_mode=eff_prob)

        if args.linear_tree:
            exog_cols_t = _select_lt_cols(exog_cols_t, lt_compact=args.lt_compact)
            s2_cols_t = _select_lt_cols(s2_cols_t, lt_compact=args.lt_compact)

        x_va_tr = pd.concat([x_tr_exog[exog_cols_t], d_va_tr[s2_cols_t]], axis=1)
        x_va_te = pd.concat([x_te_exog[exog_cols_t], d_va_te[s2_cols_t]], axis=1)
        x_vc_tr = pd.concat([x_tr_exog[exog_cols_t], d_vc_tr[s2_cols_t]], axis=1)

        h_alpha = args.lt_huber_alpha if args.lt_huber_alpha > 0 else (5.0 if target == "heating_energy" else 2.0)

        info_va, oof_va, te_clip, te_raw = _eval_split_taes_flexible(
            split_spec=splits["region_load_viewA"],
            target=target,
            x_train_t=x_va_tr,
            train=train,
            n_jobs=args.n_jobs,
            colsample=args.colsample,
            x_test_t=x_va_te,
            dr_clip=dr_clip,
            test_out_temps=te_out_temps,
            linear_tree=args.linear_tree,
            lt_objective=args.lt_objective,
            lt_lambda=args.lt_lambda,
            lt_min_child=args.lt_min_child,
            lt_max_depth=args.lt_max_depth,
            lt_num_leaves=args.lt_num_leaves,
            lt_huber_alpha=h_alpha,
        )
        info_vc, oof_vc, _, _ = _eval_split_taes_flexible(
            split_spec=splits["sep_forward"],
            target=target,
            x_train_t=x_vc_tr,
            train=train,
            n_jobs=args.n_jobs,
            colsample=args.colsample,
            x_test_t=None,
            dr_clip=dr_clip,
            test_out_temps=te_out_temps,
            linear_tree=args.linear_tree,
            lt_objective=args.lt_objective,
            lt_lambda=args.lt_lambda,
            lt_min_child=args.lt_min_child,
            lt_max_depth=args.lt_max_depth,
            lt_num_leaves=args.lt_num_leaves,
            lt_huber_alpha=h_alpha,
        )

        info_va["n_features"] = int(len(x_va_tr.columns))
        info_va["delta_vs_routed_s1"] = round(info_va["pooled_mae"] - LOCKED_ROUTED_S1_VA[target], 5)
        info_va["delta_vs_p1_col07"] = round(info_va["pooled_mae"] - LOCKED_P1_VA[target], 5)

        info_vc["n_features"] = int(len(x_vc_tr.columns))
        info_vc["delta_vs_routed_s1"] = round(info_vc["pooled_mae"] - LOCKED_ROUTED_S1_VC[target], 5)
        info_vc["delta_vs_p1_col07"] = round(info_vc["pooled_mae"] - LOCKED_P1_VC[target], 5)

        va_results[target] = info_va
        vc_results[target] = info_vc

        va_oof_mat[:, t_pos] = oof_va
        vc_oof_mat[:, t_pos] = oof_vc
        assert te_clip is not None and te_raw is not None
        test_clip_mat[:, t_pos] = te_clip
        test_raw_mat[:, t_pos] = te_raw
        q4_sanity[target] = {
            "all_mean_clipped": round(float(te_clip.mean()), 5),
            "lt2f": _cold_q4_sanity_stats(te_raw, te_clip, te_out_temps, temp_thresh=2.0),
        }

        print(
            f"  [{target:18s}] ({len(x_va_tr.columns):3d}f) | "
            f"VA={info_va['pooled_mae']:.5f} (vsS1 {info_va['delta_vs_routed_s1']:+.5f}, vsP1 {info_va['delta_vs_p1_col07']:+.5f}) | "
            f"VC={info_vc['pooled_mae']:.5f} (vsS1 {info_vc['delta_vs_routed_s1']:+.5f}, vsP1 {info_vc['delta_vs_p1_col07']:+.5f})",
            flush=True,
        )

        if args.hurdle_eval and target in ("cooling_energy", "heating_energy"):
            th = time.time()
            p_va, m_va, p_te, m_te = _fit_hurdle_pair_on_split(
                splits["region_load_viewA"], target, x_va_tr, train, args.n_jobs, args.colsample, x_va_te
            )
            p_vc, m_vc, _, _ = _fit_hurdle_pair_on_split(
                splits["sep_forward"], target, x_vc_tr, train, args.n_jobs, args.colsample, None
            )
            y_va = train.loc[va_idx, target].to_numpy(dtype=np.float64)
            y_vc = train.loc[vc_idx, target].to_numpy(dtype=np.float64)
            valid_va = np.isfinite(y_va)
            valid_vc = np.isfinite(y_vc)

            pm_va = p_va * m_va
            pm_vc = p_vc * m_vc
            gate_table = {}
            for tau_p in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
                g_va = np.where(p_va >= tau_p, oof_va, 0.0)
                g_vc = np.where(p_vc >= tau_p, oof_vc, 0.0)
                mae_g_va = float(np.abs(y_va[valid_va] - g_va[valid_va]).mean())
                mae_g_vc = float(np.abs(y_vc[valid_vc] - g_vc[valid_vc]).mean())
                gate_table[f"{tau_p:.2f}"] = {
                    "va": round(mae_g_va, 5),
                    "d_va": round(mae_g_va - info_va["pooled_mae"], 5),
                    "vc": round(mae_g_vc, 5),
                    "d_vc": round(mae_g_vc - info_vc["pooled_mae"], 5),
                }

            blend_table = {}
            for w in [0.1, 0.2, 0.3, 0.5]:
                b_va = (1.0 - w) * oof_va + w * pm_va
                b_vc = (1.0 - w) * oof_vc + w * pm_vc
                blend_table[f"{w:.1f}"] = {
                    "va": round(float(np.abs(y_va[valid_va] - b_va[valid_va]).mean()), 5),
                    "vc": round(float(np.abs(y_vc[valid_vc] - b_vc[valid_vc]).mean()), 5),
                }

            hurdle_results[target] = {
                "elapsed_sec": round(time.time() - th, 2),
                "base_l1_va": info_va["pooled_mae"],
                "base_l1_vc": info_vc["pooled_mae"],
                "expected_pm_va": round(float(np.abs(y_va[valid_va] - pm_va[valid_va]).mean()), 5),
                "expected_pm_vc": round(float(np.abs(y_vc[valid_vc] - pm_vc[valid_vc]).mean()), 5),
                "bayes_gate": gate_table,
                "pm_blend": blend_table,
            }
            tag = target.split("_")[0]
            hurdle_arrays[f"{tag}_p_va"] = p_va
            hurdle_arrays[f"{tag}_m_va"] = m_va
            hurdle_arrays[f"{tag}_p_vc"] = p_vc
            hurdle_arrays[f"{tag}_m_vc"] = m_vc
            assert p_te is not None and m_te is not None
            hurdle_arrays[f"{tag}_p_te"] = p_te
            hurdle_arrays[f"{tag}_m_te"] = m_te
            print(
                f"    [Hurdle {target}] p*m: VA={hurdle_results[target]['expected_pm_va']:.5f}, "
                f"VC={hurdle_results[target]['expected_pm_vc']:.5f} ({time.time() - th:.1f}s)",
                flush=True,
            )

    # Audit B Test Q4 gap (plugging in Test predictions for evaluated targets, 0 placeholder only on untouched targets)
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    pred_test_df = pd.DataFrame(np.nan_to_num(test_clip_mat, nan=0.0), index=test.index, columns=TARGETS)
    audit_b_full = compute_audit_b_test_gap(test, pred_test_df, has_q1_hhs, region_map)

    # Compute weighted MAE summary using routed Stage 1 reference for any unevaluated targets (e.g. fan_energy)
    va_with_ref_s1 = sum(
        (va_results[t]["pooled_mae"] if t in va_results else LOCKED_ROUTED_S1_VA[t]) * float(w)
        for t, w in zip(TARGETS, WEIGHTS)
    )
    vc_with_ref_s1 = sum(
        (vc_results[t]["pooled_mae"] if t in vc_results else LOCKED_ROUTED_S1_VC[t]) * float(w)
        for t, w in zip(TARGETS, WEIGHTS)
    )
    va_with_p1_fan = sum(
        (va_results[t]["pooled_mae"] if t in va_results else LOCKED_P1_VA[t]) * float(w)
        for t, w in zip(TARGETS, WEIGHTS)
    )
    vc_with_p1_fan = sum(
        (vc_results[t]["pooled_mae"] if t in vc_results else LOCKED_P1_VC[t]) * float(w)
        for t, w in zip(TARGETS, WEIGHTS)
    )

    summary = {
        "evaluated_targets": target_list,
        "va_wmae_with_routed_s1_rest": round(float(va_with_ref_s1), 5),
        "vc_wmae_with_routed_s1_rest": round(float(vc_with_ref_s1), 5),
        "va_wmae_with_p1_rest": round(float(va_with_p1_fan), 5),
        "vc_wmae_with_p1_rest": round(float(vc_with_p1_fan), 5),
    }

    oof_npz_path = out_dir / f"{args.name}_oof.npz"
    np.savez(
        oof_npz_path,
        va_idx=va_idx,
        va_oof=va_oof_mat,
        vc_idx=vc_idx,
        vc_oof=vc_oof_mat,
        test_preds=test_clip_mat,
        test_raw=test_raw_mat,
    )
    if args.hurdle_eval and len(hurdle_arrays) > 2:
        np.savez(out_dir / f"{args.name}_hurdle.npz", **hurdle_arrays)

    payload = {
        "name": args.name,
        "s2_spec": args.s2_spec,
        "colsample": args.colsample,
        "use_s1_prob": bool(args.use_s1_prob),
        "prob_mode": eff_prob,
        "dr_clip": dr_clip,
        "linear_tree": bool(args.linear_tree),
        "lt_cfg": {
            "objective": args.lt_objective,
            "lambda": args.lt_lambda,
            "min_child_samples": args.lt_min_child,
            "max_depth": args.lt_max_depth,
            "num_leaves": args.lt_num_leaves,
            "compact": bool(args.lt_compact),
        }
        if args.linear_tree
        else None,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "view_a": va_results,
        "view_c": vc_results,
        "summary": summary,
        "q4_sanity": q4_sanity,
        "hurdle": hurdle_results if args.hurdle_eval else None,
        "audit_b_test_gap": audit_b_full,
        "oof_npz": str(oof_npz_path),
    }
    json_path = out_dir / f"{args.name}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n[DONE {args.name}] summary={summary} -> {json_path}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2B Kalman-Anchored State-Space Fusion Verification on View C & Test Q4
# ---------------------------------------------------------------------------
def _assemble_kalman_ar_matrix(
    sub_df: pd.DataFrame,
    sub_x: pd.DataFrame,
    t_prev_vec: np.ndarray,
) -> pd.DataFrame:
    """Build Stage 1 v2 exog + clean (s1_cool, s1_heat) + dynamic T_prev features (zero s1_fan!)."""
    m = sub_x.copy()
    m["s1_cool"] = sub_df["s1_cool"].to_numpy(dtype=np.float32)
    m["s1_heat"] = sub_df["s1_heat"].to_numpy(dtype=np.float32)
    tp = t_prev_vec.astype(np.float32)
    out_t = sub_df["Outdoor_Temperature"].to_numpy(dtype=np.float32)
    csp = sub_df["Indoor_CoolSetpoint"].to_numpy(dtype=np.float32)
    hsp = sub_df["Indoor_HeatSetpoint"].to_numpy(dtype=np.float32)
    db = np.maximum(csp - hsp, np.float32(0.5))
    m["T_prev"] = tp
    m["out_minus_Tprev"] = out_t - tp
    m["csp_minus_Tprev"] = csp - tp
    m["hsp_minus_Tprev"] = hsp - tp
    m["Tprev_pos_db"] = (tp - hsp) / db
    return m


def _run_kalman_rollout(
    future_df: pd.DataFrame,
    x_future_exog: pd.DataFrame,
    init_states: np.ndarray,
    direct_preds: np.ndarray,
    mdl_noisy: lgb.LGBMRegressor,
    lambdas: list[float],
) -> tuple[dict[float, np.ndarray], np.ndarray]:
    """Step-by-step rollout across sorted future timestamps."""
    all_hids = np.arange(1, 201)
    hh_to_pos = {int(h): i for i, h in enumerate(all_hids)}

    u_ts = np.sort(future_df["ts"].unique())
    ts_groups = future_df.groupby("ts", sort=True).indices
    step_idx_of_row = np.empty(len(future_df), dtype=np.int32)
    for st_i, tval in enumerate(u_ts):
        step_idx_of_row[ts_groups[tval]] = st_i

    hid_arr = future_df["household_id"].to_numpy(dtype=int)
    pred_kal = {lam: np.full(len(future_df), np.nan, dtype=np.float64) for lam in lambdas}
    state_kal = {lam: init_states.copy() for lam in lambdas}

    def _fill_init(vec: np.ndarray, pos: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        vals = vec[pos].copy()
        miss = ~np.isfinite(vals)
        if miss.any():
            vals[miss] = fallback[miss]
        return vals

    for tval in u_ts:
        ridx = ts_groups[tval]
        sub_df = future_df.iloc[ridx]
        sub_x = x_future_exog.iloc[ridx]
        pos = np.array([hh_to_pos[int(h)] for h in hid_arr[ridx]], dtype=int)
        d_step = direct_preds[ridx]

        for lam in lambdas:
            tp_k = _fill_init(state_kal[lam], pos, d_step)
            x_k = _assemble_kalman_ar_matrix(sub_df, sub_x, tp_k)
            pred_state = np.clip(tp_k + mdl_noisy.predict(x_k), 40.0, 100.0)
            p_k = (1.0 - lam) * pred_state + lam * d_step
            pred_kal[lam][ridx] = p_k
            state_kal[lam][pos] = p_k

    return pred_kal, step_idx_of_row


def run_kalman_check(
    s2_oof_npz: Path,
    s1_va_npz: Path,
    s1_vc_npz: Path,
    out_json: Path,
    n_jobs: int,
) -> None:
    """Verify noisy-lag Kalman-Anchored AR State-Space Fusion on Stage 2B View C & Test Q4."""
    t0 = time.time()
    print("[Kalman Check] Loading datasets and Stage 1/Stage 2 OOFs...", flush=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    in_cols = routed_cols["indoor_temperature"]

    s2 = np.load(s2_oof_npz)
    s1_vc = np.load(s1_vc_npz)["train_oof"].astype(np.float32)
    s1_va_te = np.load(s1_va_npz)["test_mean"].astype(np.float32)

    df_tr = train.copy()
    df_tr["ts"] = pd.to_datetime(df_tr["timestamp"], utc=True)
    df_tr["s1_cool"] = s1_vc[:, 1]
    df_tr["s1_heat"] = s1_vc[:, 2]

    direct_vc_series = pd.Series(np.nan, index=train.index, dtype=np.float64)
    direct_vc_series.iloc[s2["vc_idx"]] = s2["vc_oof"][:, 0]
    df_tr["direct_s2"] = direct_vc_series

    df_tr = df_tr.sort_values(["household_id", "ts"]).copy()
    x_tr_sorted = x_tr_exog.loc[df_tr.index, in_cols].copy()
    dt_min = df_tr.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
    consec = dt_min == 30.0
    t_prev_tr = df_tr.groupby("household_id")["indoor_temperature"].shift(1)
    dT_tr = df_tr["indoor_temperature"] - t_prev_tr

    pre_mask = df_tr["ts"] < "2017-09-01"
    sep_mask = df_tr["ts"] >= "2017-09-01"
    fit_pre_mask = pre_mask & consec & dT_tr.notna() & t_prev_tr.notna()

    rng = np.random.default_rng(42)
    tp_fit = t_prev_tr.loc[fit_pre_mask].to_numpy(dtype=np.float64)
    tp_noisy = tp_fit + rng.normal(0.0, 0.5, size=len(tp_fit))
    y_noisy = df_tr.loc[fit_pre_mask, "indoor_temperature"].to_numpy(dtype=np.float64) - tp_noisy
    x_fit_pre = _assemble_kalman_ar_matrix(df_tr.loc[fit_pre_mask], x_tr_sorted.loc[fit_pre_mask], tp_noisy)

    mdl_pre = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        force_col_wise=True,
        n_jobs=n_jobs,
        random_state=43,
        verbosity=-1,
    )
    mdl_pre.fit(x_fit_pre, y_noisy)
    mdl_pre.set_params(n_jobs=1)

    pre_last = df_tr.loc[pre_mask].groupby("household_id").last()
    sep_df = df_tr.loc[sep_mask].copy().reset_index(drop=True)
    x_sep = x_tr_sorted.loc[df_tr.loc[sep_mask].index].copy().reset_index(drop=True)
    sep_first = sep_df.groupby("household_id").first()

    cont_hhs = sorted(
        int(h)
        for h in sep_first.index
        if h in pre_last.index
        and np.isfinite(pre_last.loc[h, "indoor_temperature"])
        and abs((sep_first.loc[h, "ts"] - pre_last.loc[h, "ts"]).total_seconds() / 60.0 - 30.0) < 1e-6
    )
    init_sep = np.full(200, np.nan, dtype=np.float64)
    for h in cont_hhs:
        init_sep[h - 1] = float(pre_last.loc[h, "indoor_temperature"])

    lambdas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    sep_direct = sep_df["direct_s2"].to_numpy(dtype=np.float64)
    pred_kal_sep, step_sep = _run_kalman_rollout(sep_df, x_sep, init_sep, sep_direct, mdl_pre, lambdas)

    sep_true = sep_df["indoor_temperature"].to_numpy(dtype=np.float64)
    sep_hid = sep_df["household_id"].to_numpy(dtype=int)
    valid_eval = np.isfinite(sep_true) & np.isfinite(sep_direct)
    cont_mask = valid_eval & np.isin(sep_hid, cont_hhs)
    direct_all_mae = float(np.abs(sep_true[valid_eval] - sep_direct[valid_eval]).mean())
    direct_cont_mae = float(np.abs(sep_true[cont_mask] - sep_direct[cont_mask]).mean())

    lam_sweep = []
    for lam in lambdas:
        pk = pred_kal_sep[lam]
        mae_all = float(np.abs(sep_true[valid_eval] - pk[valid_eval]).mean())
        mae_cont = float(np.abs(sep_true[cont_mask] - pk[cont_mask]).mean())
        m_05h = cont_mask & (step_sep == 0)
        m_4h = cont_mask & (step_sep <= 7)
        m_24h = cont_mask & (step_sep <= 47)
        m_d2_30 = cont_mask & (step_sep > 47)
        lam_sweep.append(
            {
                "lambda": lam,
                "mae_all200_30d": round(mae_all, 5),
                "delta_vs_direct_all": round(mae_all - direct_all_mae, 5),
                "mae_cont178_30d": round(mae_cont, 5),
                "mae_05h": round(float(np.abs(sep_true[m_05h] - pk[m_05h]).mean()), 5),
                "mae_4h": round(float(np.abs(sep_true[m_4h] - pk[m_4h]).mean()), 5),
                "mae_24h": round(float(np.abs(sep_true[m_24h] - pk[m_24h]).mean()), 5),
                "mae_day2_30": round(float(np.abs(sep_true[m_d2_30] - pk[m_d2_30]).mean()), 5),
            }
        )
    best_row = min(lam_sweep, key=lambda r: r["mae_all200_30d"])
    best_lam = best_row["lambda"]

    # Also verify full 92-day Test Q4 rollout starting cleanly from train Sep 30 23:30 actuals
    fit_all_mask = consec & dT_tr.notna() & t_prev_tr.notna()
    tp_all = t_prev_tr.loc[fit_all_mask].to_numpy(dtype=np.float64)
    tp_all_noisy = tp_all + rng.normal(0.0, 0.5, size=len(tp_all))
    y_all_noisy = df_tr.loc[fit_all_mask, "indoor_temperature"].to_numpy(dtype=np.float64) - tp_all_noisy
    x_fit_all = _assemble_kalman_ar_matrix(df_tr.loc[fit_all_mask], x_tr_sorted.loc[fit_all_mask], tp_all_noisy)
    mdl_full = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        force_col_wise=True,
        n_jobs=n_jobs,
        random_state=43,
        verbosity=-1,
    )
    mdl_full.fit(x_fit_all, y_all_noisy)
    mdl_full.set_params(n_jobs=1)

    tr_last = df_tr.groupby("household_id").last()
    init_q4 = np.array([float(tr_last.loc[h, "indoor_temperature"]) for h in range(1, 201)], dtype=np.float64)
    assert np.isfinite(init_q4).all(), "Missing train Sep 30 handoff temperature for Test Q4!"

    df_te = test[["household_id", "timestamp", "Outdoor_Temperature", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]].copy()
    df_te["orig_pos"] = np.arange(len(test), dtype=np.int64)
    df_te["ts"] = pd.to_datetime(df_te["timestamp"], utc=True)
    df_te["s1_cool"] = s1_va_te[:, 1]
    df_te["s1_heat"] = s1_va_te[:, 2]
    df_te["direct_s2"] = s2["test_preds"][:, 0].astype(np.float64)
    df_te = df_te.sort_values(["household_id", "ts"]).copy()
    x_te_sorted = x_te_exog.loc[df_te["orig_pos"].to_numpy(), in_cols].reset_index(drop=True)
    df_te = df_te.reset_index(drop=True)

    pred_kal_q4, step_q4 = _run_kalman_rollout(
        df_te, x_te_sorted, init_q4, df_te["direct_s2"].to_numpy(), mdl_full, [best_lam]
    )
    q4_kal_sorted = pred_kal_q4[best_lam]
    q4_dir_sorted = df_te["direct_s2"].to_numpy()
    assert np.isfinite(q4_kal_sorted).all()

    # Align View C Kalman predictions back to train.index[vc_idx]
    sep_orig_idx = df_tr.loc[sep_mask].index.to_numpy()
    sep_kal_series = pd.Series(pred_kal_sep[best_lam], index=sep_orig_idx, dtype=np.float32)
    vc_idx_sorted = np.sort(sep_orig_idx)
    vc_kal_aligned = sep_kal_series.loc[vc_idx_sorted].to_numpy(dtype=np.float32)

    q4_kal_aligned = np.empty(len(test), dtype=np.float32)
    q4_kal_aligned[df_te["orig_pos"].to_numpy()] = q4_kal_sorted.astype(np.float32)

    q4_sanity = {
        "n_test": int(len(test)),
        "best_lambda": best_lam,
        "kalman_min": round(float(q4_kal_sorted.min()), 4),
        "kalman_max": round(float(q4_kal_sorted.max()), 4),
        "kalman_mean": round(float(q4_kal_sorted.mean()), 5),
        "direct_mean": round(float(q4_dir_sorted.mean()), 5),
        "abs_diff_vs_direct_all": round(float(np.abs(q4_kal_sorted - q4_dir_sorted).mean()), 5),
        "abs_diff_vs_direct_first_24h": round(float(np.abs(q4_kal_sorted[step_q4 <= 47] - q4_dir_sorted[step_q4 <= 47]).mean()), 5),
    }

    payload = {
        "total_elapsed_sec": round(time.time() - t0, 2),
        "direct_s2_vc_all200": round(direct_all_mae, 5),
        "direct_s2_vc_cont178": round(direct_cont_mae, 5),
        "best_lambda": best_lam,
        "best_kalman_vc": best_row,
        "lambda_sweep_vc": lam_sweep,
        "test_q4_rollout_sanity": q4_sanity,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    np.savez(
        out_json.parent / "s2_kalman_preds.npz",
        vc_idx=vc_idx_sorted,
        vc_kalman=vc_kal_aligned,
        best_lam=np.array([best_lam], dtype=np.float32),
        q4_kalman=q4_kal_aligned,
    )
    print(f"[Kalman Check] Best lam={best_lam} -> VC MAE={best_row['mae_all200_30d']:.5f} ({best_row['delta_vs_direct_all']:+.5f} vs Direct) | Q4={q4_sanity}", flush=True)


def run_verify_only() -> None:
    """Fast alignment, feature-count, NaN/Inf, and anti-leakage verification check."""
    print("[Verify] Loading raw datasets and running alignment assertions...", flush=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_tr, x_te, routed_cols = build_routed_exog_features(train, test)

    assert x_tr.index.equals(train.index), "Train index mismatch!"
    assert x_te.index.equals(test.index), "Test index mismatch!"
    for c in x_tr.columns:
        if x_tr[c].dtype.kind == "f":
            assert not np.isinf(x_tr[c].to_numpy()).any(), f"Inf in train col {c}"
            assert not np.isinf(x_te[c].to_numpy()).any(), f"Inf in test col {c}"

    # Verify Stage 2 derived feature alignment & DAG-A safety on combined vs train
    dummy_va_tr = np.zeros((len(train), 4), dtype=np.float32)
    dummy_pr_tr = np.full((len(train), 2), 0.5, dtype=np.float32)
    dummy_va_te = np.zeros((len(test), 4), dtype=np.float32)
    dummy_pr_te = np.full((len(test), 2), 0.5, dtype=np.float32)
    combined = pd.concat([train, test], ignore_index=True)
    d_comb = _compute_s1_v2_derived(
        np.vstack([dummy_va_tr, dummy_va_te]),
        np.vstack([dummy_pr_tr, dummy_pr_te]),
        combined,
    )
    d_te = d_comb.loc[combined.index[len(train) :]].reset_index(drop=True)
    d_te.index = test.index
    assert d_te.index.equals(test.index) and len(d_te) == len(test)

    for spec in ["daga_clean", "daga_in_temp", "daga_inst", "daga_heat_temp"]:
        for pmode in ["none", "both", "cool_only", "nohh_heat"]:
            for tgt in TARGETS:
                cols = get_s2_cols(tgt, spec, use_s1_prob=False, prob_mode=pmode)
                assert "s1_fan" not in cols

    # Verify sample weight & linear_tree quick sanity
    w = _compute_temp_density_weights(
        train["Outdoor_Temperature"].to_numpy()[:1000],
        test["Outdoor_Temperature"].to_numpy()[:1000],
        0.5,
        2.0,
    )
    assert len(w) == 1000 and np.isfinite(w).all() and abs(float(w.mean()) - 1.0) < 1e-4

    # Smoke-test linear_tree=True (L1 + Huber) on real slice with categoricals + NaNs
    for obj in ("regression_l1", "huber"):
        cols_smoke = _select_lt_cols(routed_cols["heating_energy"], lt_compact=True)
        m_smoke = _make_lgb_regressor(
            n_estimators=5,
            colsample=0.8,
            n_jobs=4,
            linear_tree=True,
            lt_objective=obj,
            lt_lambda=10.0,
            lt_min_child=50,
            lt_max_depth=5,
            lt_num_leaves=15,
            lt_huber_alpha=5.0,
        )
        m_smoke.fit(x_tr.loc[:999, cols_smoke], train["heating_energy"].fillna(0.0).iloc[:1000])
        p_smoke = m_smoke.predict(x_te.loc[:99, cols_smoke])
        assert np.isfinite(p_smoke).all()

    print(
        f"[Verify PASSED] routed_cols={ {k: len(v) for k, v in routed_cols.items()} }, "
        f"train={x_tr.shape}, test={x_te.shape}, d_te={d_te.shape}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["verify", "stage1", "stage1_heat_nohh", "cold_slice", "stage2", "kalman_check"], default="verify")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--job", choices=["calib_va_q1", "calib_va_q23", "calib_vc"])
    parser.add_argument("--out-npz", type=str)
    parser.add_argument("--out-json", type=str)
    parser.add_argument("--out-dir", type=str, default="s2_work")
    parser.add_argument("--name", type=str)
    parser.add_argument("--s1-va-npz", type=str, default="s2_work/s1_calib_v2_va_q1.npz")
    parser.add_argument("--s1-va-q23-npz", type=str, default="s2_work/s1_calib_v2_va_q23.npz")
    parser.add_argument("--s1-vc-npz", type=str, default="s2_work/s1_calib_v2_vc.npz")
    parser.add_argument("--s1-heat-nohh-dir", type=str, default="s2_work")
    parser.add_argument("--s2-oof-npz", type=str)
    parser.add_argument("--s2-spec", choices=["daga_clean", "daga_in_temp", "daga_inst", "daga_heat_temp"], default="daga_clean")
    parser.add_argument("--targets", type=str, default="indoor_temperature,cooling_energy,heating_energy")
    parser.add_argument("--colsample", type=float, default=0.8)
    parser.add_argument("--use-s1-prob", action="store_true")
    parser.add_argument("--prob-mode", choices=["none", "both", "cool_only", "nohh_heat"], default=None)
    parser.add_argument("--dr-clip", type=str, default=None)
    parser.add_argument("--linear-tree", action="store_true")
    parser.add_argument("--lt-objective", choices=["regression_l1", "huber"], default="regression_l1")
    parser.add_argument("--lt-lambda", type=float, default=10.0)
    parser.add_argument("--lt-min-child", type=int, default=200)
    parser.add_argument("--lt-max-depth", type=int, default=6)
    parser.add_argument("--lt-num-leaves", type=int, default=31)
    parser.add_argument("--lt-huber-alpha", type=float, default=-1.0)
    parser.add_argument("--lt-compact", action="store_true")
    parser.add_argument("--hurdle-eval", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=72)
    args = parser.parse_args()

    if args.verify_only or args.mode == "verify":
        run_verify_only()
        return

    if args.mode == "stage1":
        if not args.job or not args.out_npz:
            parser.error("--mode stage1 requires --job and --out-npz")
        run_stage1(args.job, Path(args.out_npz), n_jobs=args.n_jobs)
    elif args.mode == "stage1_heat_nohh":
        if not args.job or not args.out_npz:
            parser.error("--mode stage1_heat_nohh requires --job and --out-npz")
        run_stage1_heat_nohh(args.job, Path(args.out_npz), n_jobs=args.n_jobs)
    elif args.mode == "cold_slice":
        if not args.out_json:
            parser.error("--mode cold_slice requires --out-json")
        run_cold_slice(Path(args.out_json), n_jobs=args.n_jobs)
    elif args.mode == "stage2":
        if not args.name:
            parser.error("--mode stage2 requires --name")
        run_stage2(args)
    elif args.mode == "kalman_check":
        if not args.s2_oof_npz or not args.out_json:
            parser.error("--mode kalman_check requires --s2-oof-npz and --out-json")
        run_kalman_check(
            Path(args.s2_oof_npz),
            Path(args.s1_va_npz),
            Path(args.s1_vc_npz),
            Path(args.out_json),
            n_jobs=args.n_jobs,
        )


if __name__ == "__main__":
    main()
