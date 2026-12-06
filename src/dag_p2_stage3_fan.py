"""Stage 3 fan_energy optimization via downstream Stage 2 chaining and leak-free fan physics."""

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
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from hvac_stage1_features import build_v2_nodoy_base
    from stage1_ablation import compute_audit_b_test_gap
    import es_policy
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS, scores
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.hvac_stage1_features import build_v2_nodoy_base
    from src.stage1_ablation import compute_audit_b_test_gap
    from src import es_policy


# Locked reference benchmarks for Stage 3 fan_energy comparisons
LOCKED_S2_VA = {
    "indoor_temperature": 0.87358,
    "cooling_energy": 0.43489,
    "heating_energy": 2.09546,
}
LOCKED_S2_VC = {
    "indoor_temperature": 0.97981,
    "cooling_energy": 2.79005,
    "heating_energy": 0.08486,
}
LOCKED_P1_FAN_VA = 2.89353
LOCKED_P1_FAN_VC = 3.66427
LOCKED_V2_FAN_VA = 3.09851
LOCKED_V2_FAN_VC = 3.66756

CORE_S3_COLS = [
    "hat_indoor",
    "hat_cool",
    "hat_heat",
    "hat_cool_cap30",
    "hat_heat_cap30",
    "hat_hvac_sum",
    "hat_hvac_max",
    "hat_hvac_diff",
    "hat_in_minus_csp",
    "hat_hsp_minus_in",
    "hat_in_minus_out",
    "hat_in_pos_db",
    "s1_p_cool_on",
    "s1_p_heat_nohh",
]

TEMPORAL_S3_COLS = [
    "hat_cool_lag1",
    "hat_cool_lead1",
    "hat_heat_lag1",
    "hat_heat_lead1",
    "hat_hvac_max_lag1",
    "hat_hvac_max_lead1",
    "hat_hvac_sum_2h",
    "hat_hvac_sum_4h",
    "hat_indoor_diff_1h",
]

PHYS_S3_COLS = [
    "fan_phys_hat",
    "fan_phys_eq0",
    "fan_phys_ge295",
    "fan_phys_minus_hvac_max",
]


def _prepare_meta(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"], utc=True)
    meta = pd.DataFrame(
        {
            "household_id": df["household_id"].to_numpy(dtype=np.int32),
            "Schedule_clean": df["Schedule"].fillna("__MISSING__").astype(str).to_numpy(),
            "month": ts.dt.month.to_numpy(dtype=np.int32),
            "hr4": (ts.dt.hour // 4).to_numpy(dtype=np.int32),
            "ts": ts,
        },
        index=df.index,
    )
    return meta


def _fit_fan_params_ext(hist: pd.DataFrame, meta_hist: pd.DataFrame, use_hr4: bool) -> dict:
    """Fit leak-free household fan control and cool/heat wiring parameters on hist only."""
    valid = hist[["cooling_energy", "heating_energy", "fan_energy"]].notna().all(axis=1).to_numpy()
    h = hist.loc[valid]
    mh = meta_hist.loc[valid]

    c = h["cooling_energy"].to_numpy(dtype=np.float64)
    he = h["heating_energy"].to_numpy(dtype=np.float64)
    f = h["fan_energy"].to_numpy(dtype=np.float64)
    hids = mh["household_id"].to_numpy(dtype=int)
    sched = mh["Schedule_clean"].to_numpy()
    hr4 = mh["hr4"].to_numpy(dtype=int)

    off = (c == 0.0) & (he == 0.0)
    off_df = pd.DataFrame({"hh": hids[off], "sched": sched[off], "hr4": hr4[off], "f": f[off]})
    glob_off = off_df.groupby("hh")["f"].median().to_dict()

    sc_agg = off_df.groupby(["hh", "sched"])["f"].agg(["count", "median"])
    sched_off = {
        (int(k[0]), str(k[1])): float(v)
        for k, v in sc_agg.loc[sc_agg["count"] >= 20, "median"].items()
    }
    hr4_off: dict[tuple[int, str, int], float] = {}
    if use_hr4:
        hr_agg = off_df.groupby(["hh", "sched", "hr4"])["f"].agg(["count", "median"])
        hr4_off = {
            (int(k[0]), str(k[1]), int(k[2])): float(v)
            for k, v in hr_agg.loc[hr_agg["count"] >= 20, "median"].items()
        }

    co = (c > 0.0) & (he == 0.0)
    co_df = pd.DataFrame({"hh": hids[co], "c": c[co], "f": f[co]})
    c_over: dict[int, float] = {}
    c_2s_ratio: dict[int, float] = {}
    for hid, grp in co_df.groupby("hh"):
        if len(grp) >= 10:
            ca = grp["c"].to_numpy()
            fa = grp["f"].to_numpy()
            c_over[int(hid)] = float(np.clip(np.median(fa - np.minimum(ca, 30.0)), 0.0, 3.0))
            c2 = ca > 30.01
            if c2.sum() >= 5:
                c_2s_ratio[int(hid)] = float(np.clip(np.median(fa[c2] / np.minimum(ca[c2], 60.0)), 0.4, 1.0))

    ho = (he > 0.0) & (c == 0.0)
    ho_df = pd.DataFrame({"hh": hids[ho], "h": he[ho], "f": f[ho]})
    h_zero: dict[int, bool] = {}
    h_over: dict[int, float] = {}
    for hid, grp in ho_df.groupby("hh"):
        if len(grp) >= 10:
            ha = grp["h"].to_numpy()
            fa = grp["f"].to_numpy()
            h_zero[int(hid)] = bool((fa == 0.0).mean() > 0.70)
            h_over[int(hid)] = float(np.clip(np.median(fa - np.minimum(ha, 30.0)), -12.0, 3.0))

    return {
        "glob_off": glob_off,
        "sched_off": sched_off,
        "hr4_off": hr4_off,
        "c_over": c_over,
        "c_2s_ratio": c_2s_ratio,
        "h_zero": h_zero,
        "h_over": h_over,
        "use_hr4": use_hr4,
    }


def _apply_fan_physics_ext(
    meta_sub: pd.DataFrame,
    c_pred: np.ndarray,
    h_pred: np.ndarray,
    params: dict,
    smooth: bool,
    ch_thresh: float,
) -> np.ndarray:
    """Apply deterministic fan equipment & control equation to predicted cool/heat."""
    hids = meta_sub["household_id"].to_numpy(dtype=int)
    scheds = meta_sub["Schedule_clean"].to_numpy()
    hr4s = meta_sub["hr4"].to_numpy(dtype=int)
    glob_off = params["glob_off"]
    sched_off = params["sched_off"]
    hr4_off = params["hr4_off"]
    use_hr4 = params["use_hr4"]

    if use_hr4:
        base = np.array(
            [
                hr4_off.get(
                    (int(hh), sc, int(h4)),
                    sched_off.get((int(hh), sc), glob_off.get(int(hh), 0.0)),
                )
                for hh, sc, h4 in zip(hids, scheds, hr4s)
            ],
            dtype=np.float64,
        )
    else:
        base = np.array(
            [sched_off.get((int(hh), sc), glob_off.get(int(hh), 0.0)) for hh, sc in zip(hids, scheds)],
            dtype=np.float64,
        )

    c_ov = np.array([params["c_over"].get(int(hh), 0.75) for hh in hids], dtype=np.float64)
    c_2s = np.array([params["c_2s_ratio"].get(int(hh), 1.0) for hh in hids], dtype=np.float64)
    h_zero = np.array([params["h_zero"].get(int(hh), False) for hh in hids], dtype=bool)
    h_ov = np.array([params["h_over"].get(int(hh), 0.75) for hh in hids], dtype=np.float64)

    c_pos = np.maximum(np.asarray(c_pred, dtype=np.float64), 0.0)
    h_pos = np.maximum(np.asarray(h_pred, dtype=np.float64), 0.0)

    if not smooth:
        c_term = np.where(c_pos > ch_thresh, np.minimum(c_pos, 30.0) + c_ov, 0.0)
        h_term = np.where(
            (h_pos > ch_thresh) & (~h_zero),
            np.maximum(0.0, np.minimum(h_pos, 30.0) + h_ov),
            0.0,
        )
    else:
        c_ramp = np.clip((c_pos - ch_thresh) / max(5.0 - ch_thresh, 0.5), 0.0, 1.0)
        c_base = np.where(
            c_pos > 30.0,
            np.minimum(30.0, np.maximum(np.minimum(c_pos, 30.0), c_pos * c_2s)),
            c_pos,
        )
        c_term = np.where(c_pos > ch_thresh, c_base + c_ov * c_ramp, 0.0)
        h_ramp = np.clip((h_pos - ch_thresh) / max(5.0 - ch_thresh, 0.5), 0.0, 1.0)
        h_term = np.where(
            (h_pos > ch_thresh) & (~h_zero),
            np.maximum(0.0, np.minimum(h_pos, 30.0) + h_ov * h_ramp),
            0.0,
        )

    out = np.clip(np.maximum.reduce([base, c_term, h_term]), 0.0, 30.0)
    assert np.isfinite(out).all()
    return out.astype(np.float32)


def _build_leakfree_fan_phys(
    train: pd.DataFrame,
    test: pd.DataFrame,
    va_hat_ch: np.ndarray,
    vc_hat_ch: np.ndarray,
    te_hat_ch: np.ndarray,
    use_hr4: bool,
    smooth: bool,
    ch_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly zero-leakage fan_phys_hat for View A, View C, Test Full, and Test Q2-Q3."""
    m_tr = _prepare_meta(train)
    m_te = _prepare_meta(test)
    q1_mask = (m_tr["month"] <= 3).to_numpy()
    sep_mask = (m_tr["month"] == 9).to_numpy()
    pre_sep_mask = ~sep_mask
    months = m_tr["month"].to_numpy()

    # 1. View A train fan_phys (Q1 from Q2-Q3 only; Q2-Q3 via LOMO excluding month m & Q1)
    fp_va_tr = np.full(len(train), np.nan, dtype=np.float32)
    q23_pool_m = ~q1_mask
    assert not (m_tr.loc[q23_pool_m, "month"] <= 3).any(), "Leakage: Q1 in View A param pool!"
    params_q23_all = _fit_fan_params_ext(train.loc[q23_pool_m], m_tr.loc[q23_pool_m], use_hr4=use_hr4)
    fp_va_tr[q1_mask] = _apply_fan_physics_ext(
        m_tr.loc[q1_mask], va_hat_ch[q1_mask, 0], va_hat_ch[q1_mask, 1], params_q23_all, smooth, ch_thresh
    )
    for m in [4, 5, 6, 7, 8, 9]:
        val_m = months == m
        fit_m = (~q1_mask) & (months != m)
        assert not (m_tr.loc[fit_m, "month"] <= 3).any(), "Q1 leaked into Q2-Q3 LOMO pool!"
        assert not (m_tr.loc[fit_m, "month"] == m).any(), f"Month {m} leaked into LOMO!"
        p_m = _fit_fan_params_ext(train.loc[fit_m], m_tr.loc[fit_m], use_hr4=use_hr4)
        fp_va_tr[val_m] = _apply_fan_physics_ext(
            m_tr.loc[val_m], va_hat_ch[val_m, 0], va_hat_ch[val_m, 1], p_m, smooth, ch_thresh
        )

    # 2. View C train fan_phys (Sep from Jan-Aug only; Jan-Aug via 2-month LOBO excluding Sep)
    fp_vc_tr = np.full(len(train), np.nan, dtype=np.float32)
    assert not (m_tr.loc[pre_sep_mask, "month"] == 9).any(), "Sep leaked into View C pool!"
    params_pre_sep = _fit_fan_params_ext(train.loc[pre_sep_mask], m_tr.loc[pre_sep_mask], use_hr4=use_hr4)
    fp_vc_tr[sep_mask] = _apply_fan_physics_ext(
        m_tr.loc[sep_mask], vc_hat_ch[sep_mask, 0], vc_hat_ch[sep_mask, 1], params_pre_sep, smooth, ch_thresh
    )
    for m1, m2 in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        val_m = np.isin(months, [m1, m2])
        fit_m = pre_sep_mask & (~val_m)
        assert not (m_tr.loc[fit_m, "month"] == 9).any(), "Sep leaked into Jan-Aug LOBO!"
        assert not np.isin(m_tr.loc[fit_m, "month"], [m1, m2]).any(), "Block leaked into LOBO!"
        p_b = _fit_fan_params_ext(train.loc[fit_m], m_tr.loc[fit_m], use_hr4=use_hr4)
        fp_vc_tr[val_m] = _apply_fan_physics_ext(
            m_tr.loc[val_m], vc_hat_ch[val_m, 0], vc_hat_ch[val_m, 1], p_b, smooth, ch_thresh
        )

    # 3. Test Q4 fan_phys: both full historical train (Q1-Q3) AND Q2-Q3-only (for Audit B comparison)
    params_full = _fit_fan_params_ext(train, m_tr, use_hr4=use_hr4)
    fp_te_full = _apply_fan_physics_ext(m_te, te_hat_ch[:, 0], te_hat_ch[:, 1], params_full, smooth, ch_thresh)
    fp_te_q23 = _apply_fan_physics_ext(m_te, te_hat_ch[:, 0], te_hat_ch[:, 1], params_q23_all, smooth, ch_thresh)

    for arr in [fp_va_tr, fp_vc_tr, fp_te_full, fp_te_q23]:
        assert np.isfinite(arr).all() and (arr >= 0.0).all() and (arr <= 30.0).all()
    return fp_va_tr, fp_vc_tr, fp_te_full, fp_te_q23


def _build_upstream_arrays(
    train: pd.DataFrame,
    test: pd.DataFrame,
    s2_dir: Path,
) -> dict[str, np.ndarray]:
    """Assemble exact aligned Stage 2 + gated Stage 1 upstream arrays for View A, Test Q4, and View C."""
    n_tr = len(train)
    n_te = len(test)
    s2 = np.load(s2_dir / "s2_champion_oof.npz")
    va1 = np.load(s2_dir / "s1_calib_v2_va_q1.npz")
    va23 = np.load(s2_dir / "s1_calib_v2_va_q23.npz")
    vc1 = np.load(s2_dir / "s1_calib_v2_vc.npz")
    nh1 = np.load(s2_dir / "s1_heat_prob_nohh_va_q1.npz")
    nh23 = np.load(s2_dir / "s1_heat_prob_nohh_va_q23.npz")
    nhvc = np.load(s2_dir / "s1_heat_prob_nohh_vc.npz")

    va_idx = s2["va_idx"]
    q23_idx = va23["q23_idx"]
    vc_idx = s2["vc_idx"]
    assert len(va_idx) + len(q23_idx) == n_tr
    assert len(np.intersect1d(va_idx, q23_idx)) == 0

    # View A train upstream (N_tr, 3) + probs (N_tr, 2)
    up_va_tr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    up_va_tr[va_idx] = s2["va_oof"][:, :3].astype(np.float32)
    q23_in = va23["q23_oof"][:, 0].astype(np.float32)
    q23_cool = np.where(va23["q23_prob"][:, 0] >= 0.40, va23["q23_oof"][:, 1], 0.0).astype(np.float32)
    q23_heat = np.where(nh23["q23_prob_nohh"] >= 0.35, va23["q23_oof"][:, 2], 0.0).astype(np.float32)
    up_va_tr[q23_idx] = np.column_stack([q23_in, q23_cool, q23_heat]).astype(np.float32)

    pr_va_tr = np.full((n_tr, 2), np.nan, dtype=np.float32)
    pr_va_tr[va_idx, 0] = va1["q1_prob"][:, 0]
    pr_va_tr[va_idx, 1] = nh1["q1_prob_nohh"]
    pr_va_tr[q23_idx, 0] = va23["q23_prob"][:, 0]
    pr_va_tr[q23_idx, 1] = nh23["q23_prob_nohh"]

    # Test Q4 upstream (N_te, 3) + probs (N_te, 2)
    up_te = s2["test_preds"][:, :3].astype(np.float32)
    assert len(up_te) == n_te
    pr_te = np.column_stack([va1["test_prob_mean"][:, 0], nh1["test_prob_nohh_mean"]]).astype(np.float32)

    # View C train upstream (N_tr, 3) + probs (N_tr, 2) - ZERO Test Q4 touch!
    up_vc_tr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    up_vc_tr[:, 0] = vc1["train_oof"][:, 0].astype(np.float32)
    up_vc_tr[:, 1] = np.where(vc1["train_prob"][:, 0] >= 0.40, vc1["train_oof"][:, 1], 0.0).astype(np.float32)
    up_vc_tr[:, 2] = np.where(nhvc["train_prob_nohh"] >= 0.35, vc1["train_oof"][:, 2], 0.0).astype(np.float32)
    up_vc_tr[vc_idx] = s2["vc_oof"][:, :3].astype(np.float32)
    pr_vc_tr = np.column_stack([vc1["train_prob"][:, 0], nhvc["train_prob_nohh"]]).astype(np.float32)

    for arr in [up_va_tr, up_te, up_vc_tr, pr_va_tr, pr_te, pr_vc_tr]:
        assert np.isfinite(arr).all(), "Non-finite entries in upstream Stage 2 arrays!"
    assert (up_va_tr[:, 1:] >= 0.0).all() and (up_te[:, 1:] >= 0.0).all() and (up_vc_tr[:, 1:] >= 0.0).all()

    return {
        "va_idx": va_idx,
        "vc_idx": vc_idx,
        "up_va_tr": up_va_tr,
        "pr_va_tr": pr_va_tr,
        "up_te": up_te,
        "pr_te": pr_te,
        "up_vc_tr": up_vc_tr,
        "pr_vc_tr": pr_vc_tr,
    }


def _build_s3_derived(
    up_arr: np.ndarray,
    prob_arr: np.ndarray,
    fan_phys_arr: np.ndarray,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Compute consecutive 30-min Stage 3 derived features aligned to frame.index."""
    time_utc = pd.to_datetime(frame["timestamp"], utc=True)
    order = pd.DataFrame(
        {"household_id": frame["household_id"], "time": time_utc},
        index=frame.index,
    ).sort_values(["household_id", "time"])
    idx = order.index
    previous = order["time"].groupby(order["household_id"]).diff().eq(pd.Timedelta(minutes=30))
    segments = (~previous).cumsum()

    up_df = pd.DataFrame(up_arr, index=frame.index, columns=["hat_indoor", "hat_cool", "hat_heat"]).loc[idx]
    pr_df = pd.DataFrame(prob_arr, index=frame.index, columns=["s1_p_cool_on", "s1_p_heat_nohh"]).loc[idx]
    fp_s = pd.Series(fan_phys_arr, index=frame.index, dtype=np.float32).loc[idx]

    csp = frame.loc[idx, "Indoor_CoolSetpoint"].astype(np.float32)
    hsp = frame.loc[idx, "Indoor_HeatSetpoint"].astype(np.float32)
    out_t = frame.loc[idx, "Outdoor_Temperature"].astype(np.float32)
    db = np.maximum(csp - hsp, np.float32(0.5))

    d = pd.DataFrame(index=idx)
    d["hat_indoor"] = up_df["hat_indoor"]
    d["hat_cool"] = up_df["hat_cool"]
    d["hat_heat"] = up_df["hat_heat"]
    d["hat_cool_cap30"] = np.clip(up_df["hat_cool"], np.float32(0.0), np.float32(30.0))
    d["hat_heat_cap30"] = np.clip(up_df["hat_heat"], np.float32(0.0), np.float32(30.0))
    d["hat_hvac_sum"] = up_df["hat_cool"] + up_df["hat_heat"]
    d["hat_hvac_max"] = np.maximum(up_df["hat_cool"], up_df["hat_heat"])
    d["hat_hvac_diff"] = up_df["hat_cool"] - up_df["hat_heat"]
    d["hat_in_minus_csp"] = up_df["hat_indoor"] - csp
    d["hat_hsp_minus_in"] = hsp - up_df["hat_indoor"]
    d["hat_in_minus_out"] = up_df["hat_indoor"] - out_t
    d["hat_in_pos_db"] = (up_df["hat_indoor"] - hsp) / db
    d["s1_p_cool_on"] = pr_df["s1_p_cool_on"]
    d["s1_p_heat_nohh"] = pr_df["s1_p_heat_nohh"]

    # Consecutive-segment temporal spillover features
    seg_c = d["hat_cool"].groupby(segments)
    seg_h = d["hat_heat"].groupby(segments)
    seg_m = d["hat_hvac_max"].groupby(segments)
    seg_s = d["hat_hvac_sum"].groupby(segments)
    seg_i = d["hat_indoor"].groupby(segments)

    d["hat_cool_lag1"] = seg_c.shift(1)
    d["hat_cool_lead1"] = seg_c.shift(-1)
    d["hat_heat_lag1"] = seg_h.shift(1)
    d["hat_heat_lead1"] = seg_h.shift(-1)
    d["hat_hvac_max_lag1"] = seg_m.shift(1)
    d["hat_hvac_max_lead1"] = seg_m.shift(-1)
    d["hat_hvac_sum_2h"] = seg_s.transform(lambda s: s.rolling(4, min_periods=1).mean())
    d["hat_hvac_sum_4h"] = seg_s.transform(lambda s: s.rolling(8, min_periods=1).mean())
    d["hat_indoor_diff_1h"] = d["hat_indoor"] - seg_i.shift(2)

    # Physics indicators
    d["fan_phys_hat"] = fp_s
    d["fan_phys_eq0"] = (fp_s < 0.05).astype(np.float32)
    d["fan_phys_ge295"] = (fp_s >= 29.5).astype(np.float32)
    d["fan_phys_minus_hvac_max"] = fp_s - np.minimum(d["hat_hvac_max"], np.float32(30.0))

    for col in d.columns:
        d[col] = d[col].astype(np.float32)
    out = d.loc[frame.index]
    assert out.index.equals(frame.index)
    return out


def _audit_b_fan(
    test: pd.DataFrame,
    fan_pred: np.ndarray,
    has_q1_hhs: set[int],
    region_map: dict[int, int],
) -> dict:
    """Compute Audit B Test Q4 overall & 30-50F fan_energy gap + Q4<2F stats."""
    pred_df = pd.DataFrame({t: np.zeros(len(test), dtype=np.float32) for t in TARGETS}, index=test.index)
    pred_df["fan_energy"] = np.clip(np.asarray(fan_pred, dtype=np.float32), 0.0, 30.0)
    ab = compute_audit_b_test_gap(test, pred_df, has_q1_hhs, region_map)
    out_t = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    lt2 = np.isfinite(out_t) & (out_t < 2.0)
    return {
        "overall_q4": ab["overall_q4"]["fan_energy"],
        "band_30_50f": ab["band_30_50f"]["fan_energy"],
        "band_30_50f_by_region": {r: v["fan_energy"] for r, v in ab["band_30_50f_by_region"].items()},
        "test_all_mean": round(float(pred_df["fan_energy"].mean()), 5),
        "test_lt2f_mean": round(float(pred_df.loc[lt2, "fan_energy"].mean()), 4),
    }


def _eval_stage3_split(
    split_spec: dict,
    x_tr: pd.DataFrame,
    y_fan: np.ndarray,
    fp_tr: np.ndarray,
    x_te: pd.DataFrame | None,
    fp_te: np.ndarray | None,
    target_mode: str,
    colsample: float,
    lr: float,
    max_iter: int,
    es_rounds: int,
    n_jobs: int,
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Train direct or residual Stage 3 fan_energy model using TAES."""
    t0 = time.time()
    eval_idx = split_spec["eval_idx"].to_numpy()
    oof = pd.Series(index=eval_idx, dtype=np.float32)
    fold_maes: list[float] = []
    fold_iters: list[int] = []
    fold_te_preds: list[np.ndarray] = []

    y_obj_all = (y_fan - fp_tr) if target_mode == "residual" else y_fan

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        mf = np.isfinite(y_fan[fit_idx])
        mv = np.isfinite(y_fan[val_idx])
        fi = fit_idx[mf]
        vi = val_idx[mv]

        mdl = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=max_iter,
            learning_rate=lr,
            num_leaves=31,
            colsample_bytree=colsample,
            subsample=0.8,
            subsample_freq=1,
            force_col_wise=True,
            verbosity=-1,
            n_jobs=n_jobs,
            random_state=42,
        )
        if es_rounds > 0:
            es_fi, es_vi, keep = es_policy.es_rows(split_spec, f, fi, vi)
            mdl.fit(
                x_tr.loc[es_fi],
                y_obj_all[es_fi],
                eval_set=[(x_tr.loc[es_vi], y_obj_all[es_vi])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            best_iter = int(mdl.best_iteration_ or max_iter)
            if keep is not None:
                mdl.set_params(n_estimators=best_iter)
                mdl.fit(x_tr.loc[fi], y_obj_all[fi])
        else:
            mdl.fit(x_tr.loc[fi], y_obj_all[fi])
            best_iter = int(max_iter)

        raw_val = mdl.predict(x_tr.loc[val_idx])
        p_val = np.clip((fp_tr[val_idx] + raw_val) if target_mode == "residual" else raw_val, 0.0, 30.0).astype(np.float32)
        oof.loc[val_idx] = p_val

        yv_true = y_fan[val_idx]
        valid_v = np.isfinite(yv_true)
        fold_maes.append(round(float(np.abs(yv_true[valid_v] - p_val[valid_v]).mean()), 5))
        fold_iters.append(best_iter)

        if x_te is not None:
            raw_te = mdl.predict(x_te)
            if target_mode == "residual":
                assert fp_te is not None
                p_te = np.clip(fp_te + raw_te, 0.0, 30.0)
            else:
                p_te = np.clip(raw_te, 0.0, 30.0)
            fold_te_preds.append(p_te.astype(np.float64))

    y_ev = y_fan[eval_idx]
    valid_ev = np.isfinite(y_ev)
    oof_arr = oof.to_numpy(dtype=np.float32)
    pooled_mae = round(float(np.abs(y_ev[valid_ev] - oof_arr[valid_ev]).mean()), 5)
    te_mean = np.clip(np.mean(np.stack(fold_te_preds, axis=0), axis=0), 0.0, 30.0).astype(np.float32) if x_te is not None else None

    info = {
        "pooled_mae": pooled_mae,
        "fold_maes": fold_maes,
        "fold_iters": fold_iters,
        "iter_mean": round(float(np.mean(fold_iters)), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return info, oof_arr, te_mean


def _fit_boundary_classifiers(
    split_va: dict,
    split_vc: dict,
    x_va_tr: pd.DataFrame,
    x_va_te: pd.DataFrame,
    x_vc_tr: pd.DataFrame,
    y_fan: np.ndarray,
    colsample: float,
    n_jobs: int,
) -> dict[str, np.ndarray]:
    """Fit OOF binary classifiers for P(fan > 0) and P(fan >= 29.5) on View A and View C."""
    from sklearn.metrics import roc_auc_score

    out: dict[str, np.ndarray] = {}
    for cls_name, pos_fn in [("pos", lambda y: y > 0.0), ("sat30", lambda y: y >= 29.5)]:
        for view_tag, sp, xtr, xte in [
            ("va", split_va, x_va_tr, x_va_te),
            ("vc", split_vc, x_vc_tr, None),
        ]:
            ev_idx = sp["eval_idx"].to_numpy()
            oof_p = pd.Series(index=ev_idx, dtype=np.float32)
            te_folds: list[np.ndarray] = []
            for f in sp["folds"]:
                fit_idx, val_idx = f["fit_idx"], f["val_idx"]
                mf = np.isfinite(y_fan[fit_idx])
                mv = np.isfinite(y_fan[val_idx])
                fi, vi = fit_idx[mf], val_idx[mv]
                yb_f = pos_fn(y_fan[fi]).astype(np.int32)
                yb_v = pos_fn(y_fan[vi]).astype(np.int32)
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
                es_fi, es_vi, keep = es_policy.es_rows(sp, f, fi, vi)
                clf.fit(
                    xtr.loc[es_fi],
                    pos_fn(y_fan[es_fi]).astype(np.int32),
                    eval_set=[(xtr.loc[es_vi], pos_fn(y_fan[es_vi]).astype(np.int32))],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                if keep is not None:
                    clf.set_params(n_estimators=int(clf.best_iteration_ or 1000))
                    clf.fit(xtr.loc[fi], yb_f)
                oof_p.loc[val_idx] = np.clip(clf.predict_proba(xtr.loc[val_idx])[:, 1], 0.0, 1.0).astype(np.float32)
                if xte is not None:
                    te_folds.append(np.clip(clf.predict_proba(xte)[:, 1], 0.0, 1.0).astype(np.float32))

            p_arr = oof_p.to_numpy(dtype=np.float32)
            out[f"p_{cls_name}_{view_tag}"] = p_arr
            mv_ev = np.isfinite(y_fan[ev_idx])
            auc = roc_auc_score(pos_fn(y_fan[ev_idx][mv_ev]).astype(int), p_arr[mv_ev])
            print(f"    [Boundary Clf {cls_name:5s} | {view_tag.upper()}] AUC={auc:.5f}", flush=True)
            if xte is not None:
                out[f"p_{cls_name}_te"] = np.clip(np.mean(np.stack(te_folds, axis=0), axis=0), 0.0, 1.0).astype(np.float32)
    return out


def _combined_wmae(fan_va: float, fan_vc: float) -> tuple[float, float]:
    va_w = 0.4 * LOCKED_S2_VA["indoor_temperature"] + 0.2 * LOCKED_S2_VA["cooling_energy"] + 0.2 * LOCKED_S2_VA["heating_energy"] + 0.2 * fan_va
    vc_w = 0.4 * LOCKED_S2_VC["indoor_temperature"] + 0.2 * LOCKED_S2_VC["cooling_energy"] + 0.2 * LOCKED_S2_VC["heating_energy"] + 0.2 * fan_vc
    return round(float(va_w), 5), round(float(vc_w), 5)


def run_phys_check(s2_dir: Path, out_dir: Path) -> None:
    """Fast zero-training ablation of leak-free fan_phys_hat variants on Stage 2 upstream."""
    t0 = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    up = _build_upstream_arrays(train, test, s2_dir)

    va_idx, vc_idx = up["va_idx"], up["vc_idx"]
    y_fan = train["fan_energy"].to_numpy(dtype=np.float64)
    m_va = np.isfinite(y_fan[va_idx])
    m_vc = np.isfinite(y_fan[vc_idx])

    region_map = compute_climate_regions(test)
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())

    variants = []
    for use_hr4 in [False, True]:
        for smooth in [False, True]:
            for ch_thresh in [0.0, 0.25, 0.5, 1.0]:
                fp_va_tr, fp_vc_tr, fp_te_full, fp_te_q23 = _build_leakfree_fan_phys(
                    train,
                    test,
                    up["up_va_tr"][:, 1:3],
                    up["up_vc_tr"][:, 1:3],
                    up["up_te"][:, 1:3],
                    use_hr4=use_hr4,
                    smooth=smooth,
                    ch_thresh=ch_thresh,
                )
                va_mae = round(float(np.abs(y_fan[va_idx][m_va] - fp_va_tr[va_idx][m_va]).mean()), 5)
                vc_mae = round(float(np.abs(y_fan[vc_idx][m_vc] - fp_vc_tr[vc_idx][m_vc]).mean()), 5)
                ab_full = _audit_b_fan(test, fp_te_full, has_q1_hhs, region_map)
                ab_q23 = _audit_b_fan(test, fp_te_q23, has_q1_hhs, region_map)
                row = {
                    "use_hr4": use_hr4,
                    "smooth": smooth,
                    "ch_thresh": ch_thresh,
                    "va_fan_mae": va_mae,
                    "vc_fan_mae": vc_mae,
                    "sum_va_vc": round(va_mae + vc_mae, 5),
                    "wmae_pair": _combined_wmae(va_mae, vc_mae),
                    "audit_b_full_3050": ab_full["band_30_50f"],
                    "audit_b_q23_3050": ab_q23["band_30_50f"],
                }
                variants.append(row)
                print(
                    f"  [phys_check hr4={str(use_hr4):5s} sm={str(smooth):5s} thr={ch_thresh:4.2f}] "
                    f"VA={va_mae:.5f} | VC={vc_mae:.5f} | sum={va_mae+vc_mae:.5f} | "
                    f"AB_full={ab_full['band_30_50f']['pct_diff']:+.2f}% | AB_q23={ab_q23['band_30_50f']['pct_diff']:+.2f}%",
                    flush=True,
                )

    best_dual = min(variants, key=lambda r: r["sum_va_vc"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "s3_phys_check.json"
    out_json.write_text(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "best_by_va_vc_sum": best_dual,
                "variants": variants,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"\n[phys_check DONE] best={best_dual} -> {out_json}", flush=True)


def run_verify_only(s2_dir: Path) -> None:
    """Verify upstream alignment, zero-leakage fan_phys bounds, and Test index matching."""
    print("[Verify Stage 3] Loading datasets and upstream Stage 2 arrays...", flush=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    up = _build_upstream_arrays(train, test, s2_dir)

    combined = pd.concat([train, test], ignore_index=True)
    x_base_comb, base_cols = build_v2_nodoy_base(combined)
    fp_va_tr, fp_vc_tr, fp_te_full, _ = _build_leakfree_fan_phys(
        train, test, up["up_va_tr"][:, 1:3], up["up_vc_tr"][:, 1:3], up["up_te"][:, 1:3],
        use_hr4=False, smooth=False, ch_thresh=0.5,
    )

    d_va_comb = _build_s3_derived(
        np.vstack([up["up_va_tr"], up["up_te"]]),
        np.vstack([up["pr_va_tr"], up["pr_te"]]),
        np.concatenate([fp_va_tr, fp_te_full]),
        combined,
    )
    x_va_tr = pd.concat([x_base_comb.loc[train.index, base_cols], d_va_comb.loc[train.index]], axis=1)
    test_comb_idx = combined.index[len(train) :]
    x_te_base = x_base_comb.loc[test_comb_idx, base_cols].reset_index(drop=True)
    x_te_base.index = test.index
    d_te = d_va_comb.loc[test_comb_idx].reset_index(drop=True)
    d_te.index = test.index
    x_va_te = pd.concat([x_te_base, d_te], axis=1)

    d_vc_tr = _build_s3_derived(up["up_vc_tr"], up["pr_vc_tr"], fp_vc_tr, train)
    x_vc_tr = pd.concat([x_base_comb.loc[train.index, base_cols], d_vc_tr], axis=1)

    assert x_va_tr.index.equals(train.index) and x_vc_tr.index.equals(train.index)
    assert x_va_te.index.equals(test.index) and len(x_va_te) == len(test)
    expected_dim = len(base_cols) + len(CORE_S3_COLS) + len(TEMPORAL_S3_COLS) + len(PHYS_S3_COLS)
    assert x_va_tr.shape == (len(train), expected_dim)
    assert x_va_te.shape == (len(test), expected_dim)
    print(f"[Verify PASSED] x_va_tr={x_va_tr.shape}, x_va_te={x_va_te.shape}, x_vc_tr={x_vc_tr.shape}", flush=True)


def run_train_variant(args: argparse.Namespace) -> None:
    """Train one Stage 3 fan_energy model (direct or residual) with Dual-View TAES."""
    t0 = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    s2_dir = Path(args.s2_dir)
    up = _build_upstream_arrays(train, test, s2_dir)

    combined = pd.concat([train, test], ignore_index=True)
    x_base_comb, base_cols = build_v2_nodoy_base(combined)
    fp_va_tr, fp_vc_tr, fp_te_full, fp_te_q23 = _build_leakfree_fan_phys(
        train, test, up["up_va_tr"][:, 1:3], up["up_vc_tr"][:, 1:3], up["up_te"][:, 1:3],
        use_hr4=args.use_hr4, smooth=args.phys_smooth, ch_thresh=args.ch_thresh,
    )

    d_va_comb = _build_s3_derived(
        np.vstack([up["up_va_tr"], up["up_te"]]),
        np.vstack([up["pr_va_tr"], up["pr_te"]]),
        np.concatenate([fp_va_tr, fp_te_full]),
        combined,
    )
    d_vc_tr = _build_s3_derived(up["up_vc_tr"], up["pr_vc_tr"], fp_vc_tr, train)

    s3_cols = list(CORE_S3_COLS)
    if args.include_temporal:
        s3_cols.extend(TEMPORAL_S3_COLS)
    if args.include_phys_feats:
        s3_cols.extend(PHYS_S3_COLS)
    all_cols = base_cols + s3_cols

    test_comb_idx = combined.index[len(train) :]
    x_va_tr = pd.concat([x_base_comb.loc[train.index, base_cols], d_va_comb.loc[train.index, s3_cols]], axis=1)[all_cols]
    x_te_base = x_base_comb.loc[test_comb_idx, base_cols].reset_index(drop=True)
    x_te_base.index = test.index
    d_te_s3 = d_va_comb.loc[test_comb_idx, s3_cols].reset_index(drop=True)
    d_te_s3.index = test.index
    x_va_te = pd.concat([x_te_base, d_te_s3], axis=1)[all_cols]
    x_vc_tr = pd.concat([x_base_comb.loc[train.index, base_cols], d_vc_tr[s3_cols]], axis=1)[all_cols]

    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vc_split = build_splits(train)["sep_forward"]
    y_fan = train["fan_energy"].to_numpy(dtype=np.float64)

    print("\n" + "=" * 90)
    print(
        f"STAGE 3 '{args.name}' | mode={args.target_mode} | cols={len(all_cols)} "
        f"(phys={args.include_phys_feats}, temp={args.include_temporal}) | col={args.colsample} lr={args.lr} es={args.es_rounds} | "
        f"phys(hr4={args.use_hr4}, sm={args.phys_smooth}, thr={args.ch_thresh})"
    )
    print("=" * 90, flush=True)

    info_va, oof_va, te_mean = _eval_stage3_split(
        va_split, x_va_tr, y_fan, fp_va_tr, x_va_te, fp_te_full,
        args.target_mode, args.colsample, args.lr, args.max_iter, args.es_rounds, args.n_jobs,
    )
    info_vc, oof_vc, _ = _eval_stage3_split(
        vc_split, x_vc_tr, y_fan, fp_vc_tr, None, None,
        args.target_mode, args.colsample, args.lr, args.max_iter, args.es_rounds, args.n_jobs,
    )

    assert te_mean is not None
    va_idx, vc_idx = up["va_idx"], up["vc_idx"]
    m_va = np.isfinite(y_fan[va_idx])
    m_vc = np.isfinite(y_fan[vc_idx])
    fp_va_mae = round(float(np.abs(y_fan[va_idx][m_va] - fp_va_tr[va_idx][m_va]).mean()), 5)
    fp_vc_mae = round(float(np.abs(y_fan[vc_idx][m_vc] - fp_vc_tr[vc_idx][m_vc]).mean()), 5)

    info_va["delta_vs_p1_fan"] = round(info_va["pooled_mae"] - LOCKED_P1_FAN_VA, 5)
    info_va["delta_vs_phys"] = round(info_va["pooled_mae"] - fp_va_mae, 5)
    info_vc["delta_vs_p1_fan"] = round(info_vc["pooled_mae"] - LOCKED_P1_FAN_VC, 5)
    info_vc["delta_vs_phys"] = round(info_vc["pooled_mae"] - fp_vc_mae, 5)

    wmae_va, wmae_vc = _combined_wmae(info_va["pooled_mae"], info_vc["pooled_mae"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.train_cls:
        cls_out = _fit_boundary_classifiers(va_split, vc_split, x_va_tr, x_va_te, x_vc_tr, y_fan, args.colsample, args.n_jobs)
        np.savez(out_dir / f"{args.name}_cls.npz", va_idx=va_idx, vc_idx=vc_idx, **cls_out)

    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    audit_b = _audit_b_fan(test, te_mean, has_q1_hhs, region_map)

    oof_path = out_dir / f"{args.name}_oof.npz"
    np.savez(
        oof_path,
        va_idx=va_idx,
        va_oof=oof_va,
        vc_idx=vc_idx,
        vc_oof=oof_vc,
        test_preds=te_mean,
        fp_va=fp_va_tr[va_idx],
        fp_vc=fp_vc_tr[vc_idx],
        fp_te_full=fp_te_full,
        fp_te_q23=fp_te_q23,
    )

    payload = {
        "name": args.name,
        "target_mode": args.target_mode,
        "n_features": len(all_cols),
        "include_phys_feats": bool(args.include_phys_feats),
        "include_temporal": bool(args.include_temporal),
        "colsample": args.colsample,
        "lr": args.lr,
        "max_iter": args.max_iter,
        "es_rounds": args.es_rounds,
        "phys_cfg": {"use_hr4": bool(args.use_hr4), "smooth": bool(args.phys_smooth), "ch_thresh": args.ch_thresh},
        "zero_train_phys_mae": {"va": fp_va_mae, "vc": fp_vc_mae},
        "view_a": info_va,
        "view_c": info_vc,
        "combined_wmae": {"view_a": wmae_va, "view_c": wmae_vc},
        "audit_b_fan": audit_b,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "oof_npz": str(oof_path),
    }
    json_path = out_dir / f"{args.name}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(
        f"[DONE {args.name}] fan VA={info_va['pooled_mae']:.5f} (vsP1 {info_va['delta_vs_p1_fan']:+.5f}, iters={info_va['fold_iters']}) | "
        f"fan VC={info_vc['pooled_mae']:.5f} (vsP1 {info_vc['delta_vs_p1_fan']:+.5f}, iters={info_vc['fold_iters']}) | "
        f"ALL4 WMAE=({wmae_va:.5f} / {wmae_vc:.5f})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["verify", "phys_check", "train_variant"], default="verify")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--s2-dir", type=str, default="s2_work")
    parser.add_argument("--out-dir", type=str, default="s3_work")
    parser.add_argument("--name", type=str)
    parser.add_argument("--target-mode", choices=["direct", "residual"], default="residual")
    parser.add_argument("--include-phys-feats", action="store_true")
    parser.add_argument("--include-temporal", action="store_true")
    parser.add_argument("--use-hr4", action="store_true")
    parser.add_argument("--phys-smooth", action="store_true")
    parser.add_argument("--ch-thresh", type=float, default=0.5)
    parser.add_argument("--colsample", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--es-rounds", type=int, default=100)
    parser.add_argument("--train-cls", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=72)
    args = parser.parse_args()

    if args.verify_only or args.mode == "verify":
        run_verify_only(Path(args.s2_dir))
    elif args.mode == "phys_check":
        run_phys_check(Path(args.s2_dir), Path(args.out_dir))
    elif args.mode == "train_variant":
        if not args.name:
            parser.error("--mode train_variant requires --name")
        run_train_variant(args)


if __name__ == "__main__":
    main()
