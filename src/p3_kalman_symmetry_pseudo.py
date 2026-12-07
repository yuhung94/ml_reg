"""P3: Kalman-Backbone Cold-Season Symmetry Cleanup & Leak-Free Masked Curriculum Pseudo-Labeling."""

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
    from compare_viewa_splits import TAES_CFG, build_and_validate_submission
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from dag_p2_stage2 import (
        S1_V2_CLF_ITERS,
        S1_V2_FIXED_CFG,
        S1_V2_REG,
        _assemble_kalman_ar_matrix,
        _cold_q4_sanity_stats,
        _compute_s1_v2_derived,
        _compute_temp_density_weights,
        _eval_split_taes_flexible,
        _make_lgb_regressor,
        _run_kalman_rollout,
        _safe_clip_target,
        _select_lt_cols,
        build_routed_exog_features,
        get_s2_cols,
    )
    from dag_p2_stage3_fan import (
        CORE_S3_COLS,
        PHYS_S3_COLS,
        TEMPORAL_S3_COLS,
        _apply_fan_physics_ext,
        _audit_b_fan,
        _build_s3_derived,
        _eval_stage3_split,
        _fit_boundary_classifiers,
        _fit_fan_params_ext,
        _prepare_meta,
    )
    from hvac_stage1_features import build_v2_nodoy_base
    from p1_two_stage import build_all_hh_group5_folds
    from p25_episode_trajectory import (
        E1_COLS,
        E2_COLS,
        E3_COLS,
        E4_COLS,
        EP_FAN_COLS,
        EP_HEAT_LT_COLS,
        _assemble_direct_anchor_matrix,
        _build_all_episode_views,
        _build_cum_hat_ep_cols,
        _build_rollout_base_features,
        _load_s1_with_nohh,
        build_episode_features,
    )
    from stage1_ablation import compute_audit_b_test_gap
    import es_policy
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS, scores
    from src.compare_viewa_splits import TAES_CFG, build_and_validate_submission
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.dag_p2_stage2 import (
        S1_V2_CLF_ITERS,
        S1_V2_FIXED_CFG,
        S1_V2_REG,
        _assemble_kalman_ar_matrix,
        _cold_q4_sanity_stats,
        _compute_s1_v2_derived,
        _compute_temp_density_weights,
        _eval_split_taes_flexible,
        _make_lgb_regressor,
        _run_kalman_rollout,
        _safe_clip_target,
        _select_lt_cols,
        build_routed_exog_features,
        get_s2_cols,
    )
    from src.dag_p2_stage3_fan import (
        CORE_S3_COLS,
        PHYS_S3_COLS,
        TEMPORAL_S3_COLS,
        _apply_fan_physics_ext,
        _audit_b_fan,
        _build_s3_derived,
        _eval_stage3_split,
        _fit_boundary_classifiers,
        _fit_fan_params_ext,
        _prepare_meta,
    )
    from src.hvac_stage1_features import build_v2_nodoy_base
    from src.p1_two_stage import build_all_hh_group5_folds
    from src.p25_episode_trajectory import (
        E1_COLS,
        E2_COLS,
        E3_COLS,
        E4_COLS,
        EP_FAN_COLS,
        EP_HEAT_LT_COLS,
        _assemble_direct_anchor_matrix,
        _build_all_episode_views,
        _build_cum_hat_ep_cols,
        _build_rollout_base_features,
        _load_s1_with_nohh,
        build_episode_features,
    )
    from src.stage1_ablation import compute_audit_b_test_gap
    from src import es_policy


DEFAULT_SCRATCH_ROOT = Path(
    "/home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch"
)

# Locked P2.5 benchmarks (LB Direct 1.65101 / LB Kalman 1.61464)
LOCKED_P25_VA = {
    "indoor_temperature": 0.81426,
    "cooling_energy": 0.43148,
    "heating_energy": 2.08270,
    "fan_energy": 2.49678,
    "weighted_mae": 1.32790,
}
LOCKED_P25_VC_DIRECT = {
    "indoor_temperature": 0.96488,
    "cooling_energy": 2.76229,
    "heating_energy": 0.08457,
    "fan_energy": 3.45740,
    "weighted_mae": 1.64680,
}
LOCKED_P25_VC_KALMAN = {
    "indoor_temperature": 0.93993,
    "cooling_energy": 2.76229,
    "heating_energy": 0.08457,
    "fan_energy": 3.45740,
    "weighted_mae": 1.63682,
}



def refresh_locked_p25(work_root: Path) -> None:
    """Overwrite LOCKED_P25_* (in place) with the P2.5 champion summary under ``work_root``."""
    p = Path(work_root) / "p25_work" / "p25_champion_summary.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    LOCKED_P25_VA.update(d["view_a"])
    LOCKED_P25_VC_DIRECT.update(d["view_c_direct"])
    LOCKED_P25_VC_KALMAN.update(d["view_c_direct"])
    kal = d.get("kalman_info") or {}
    if "vc_indoor_mae" in kal and "vc_wmae" in kal:
        LOCKED_P25_VC_KALMAN["indoor_temperature"] = kal["vc_indoor_mae"]
        LOCKED_P25_VC_KALMAN["weighted_mae"] = kal["vc_wmae"]
    print(f"[locked P2.5 from {p}] VA={LOCKED_P25_VA} VC={LOCKED_P25_VC_DIRECT} VC_kal={LOCKED_P25_VC_KALMAN}", flush=True)


STD_SCHEDS = ["Home", "Sleep", "Away", "Awake", "__MISSING__", "__CUSTOM__"]
STD_SCHED_DTYPE = pd.CategoricalDtype(categories=STD_SCHEDS, ordered=False)
CLIM_REG_DTYPE = pd.CategoricalDtype(categories=list(range(1, 9)), ordered=False)

HH_FINGERPRINT_COLS = [
    "hh_peak_utc_hour",
    "hh_cool_sp_mean",
    "hh_heat_sp_mean",
    "hh_deadband_med",
    "hh_cool_sp_std",
    "hh_heat_sp_std",
    "hh_outdoor_mean",
    "cool_sp_rel_hh",
    "heat_sp_rel_hh",
    "outdoor_rel_hh",
]

EP_KAL_COLS = [
    "sp_step",
    "sp_csp_jump_start",
    "sp_hsp_jump_start",
    "cool_ep_active",
    "heat_ep_active",
    "float_ep_active",
    "float_ep_step",
    "float_ep_cum_out_drift",
]


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.abs(y_true[m] - y_pred[m]).mean())


def build_summer_masked_view_a_folds(train: pd.DataFrame, region_map: dict[int, int]) -> dict:
    """Build View A-SummerMask (VA_SM): drops held-out Q1 households' Jan-May rows from fit_idx.

    Mirrors Test Q4's 89 Jun-Sep households (which have zero Jan-May observations in train.csv)
    while keeping val_idx identical to region_load_viewA for exact apples-to-apples comparisons.
    """
    base_va = build_stratified_view_a_folds(train, region_map, use_targets=True)
    ts = pd.to_datetime(train["timestamp"], utc=True)
    pre_june = (ts < "2017-06-01").to_numpy()
    hh_arr = train["household_id"].to_numpy(dtype=np.int32)

    folds_sm = []
    for f in base_va["folds"]:
        val_hh = set(int(h) for h in f["val_hh"])
        in_val_hh = np.isin(hh_arr, list(val_hh))
        drop_mask = in_val_hh & pre_june
        fit_mask = (~np.isin(train.index.to_numpy(), f["val_idx"])) & (~drop_mask)
        fit_idx = train.index[fit_mask]
        val_idx = f["val_idx"]

        # Strict assertions
        assert len(np.intersect1d(fit_idx.to_numpy(), val_idx.to_numpy())) == 0
        assert not (in_val_hh[fit_idx.to_numpy()] & pre_june[fit_idx.to_numpy()]).any()
        assert (in_val_hh[fit_idx.to_numpy()]).any(), f"Fold {f['fold']} val_hh lost all Jun-Sep rows!"

        folds_sm.append(
            {
                "fold": f["fold"],
                "n_val_hh": f["n_val_hh"],
                "val_hh": f["val_hh"],
                "fit_idx": fit_idx,
                "val_idx": val_idx,
            }
        )

    return {
        "label": "View A-SummerMask (Jun-Sep only for val_hh)",
        "folds": folds_sm,
        "eval_idx": base_va["eval_idx"],
        "hh_fold_map": base_va["hh_fold_map"],
    }


def make_symmetric_nohh_df(
    df: pd.DataFrame,
    cols: list[str],
    household_series: pd.Series,
    region_map: dict[int, int],
    drop_hh_fingerprints: bool = True,
    add_climate_region: bool = True,
) -> pd.DataFrame:
    """Create cold-season symmetric feature matrix free of household_id & join-month fingerprints."""
    drop_set = {"household_id"}
    if drop_hh_fingerprints:
        drop_set.update(HH_FINGERPRINT_COLS)
    keep_cols = [c for c in cols if c not in drop_set]
    out = pd.DataFrame(index=df.index)
    for c in keep_cols:
        if c == "Schedule":
            s_raw = df["Schedule"].astype(object).fillna("__MISSING__").astype(str)
            s_clean = np.where(s_raw.isin(["Home", "Sleep", "Away", "Awake", "__MISSING__"]), s_raw, "__CUSTOM__")
            out["Schedule"] = pd.Series(s_clean, index=df.index, dtype=STD_SCHED_DTYPE)
        else:
            out[c] = df[c]
    if add_climate_region:
        reg_vals = household_series.map(region_map).astype(np.int32)
        out["climate_region"] = pd.Series(reg_vals.to_numpy(), index=df.index, dtype=CLIM_REG_DTYPE)
    return out


# ---------------------------------------------------------------------------
# P2 cold-season variants for the nohh heating base models (used by run_sym_heat)
# ---------------------------------------------------------------------------
# Physical monotone direction of heating demand w.r.t. each temperature feature.
MONO_HEAT_SIGNS = {
    "Outdoor_Temperature": -1, "Indoor_HeatSetpoint": 1,
    "heat_delta": 1, "heat_delta_2h": 1, "heat_delta_4h": 1, "heat_delta_6h": 1, "heat_delta_12h": 1, "heat_delta_24h": 1,
    "outdoor_6h_mean": -1, "outdoor_12h_mean": -1, "outdoor_24h_mean": -1, "outdoor_72h_mean": -1,
    "outdoor_24h_min": -1, "outdoor_24h_max": -1, "out_ewm_6h": -1, "out_ewm_24h": -1, "out_ewm_48h": -1,
    "hdh_pos": 1, "hdh_24h_mean": 1, "hdh_ewm_24h": 1,
    "cold_hinge_45": 1, "cold_hinge_35": 1, "cold_hinge_20": 1,
}
HEAT_VARIANTS = ("base", "dr", "mono", "phys")


def make_hdh_resid_fn(train: pd.DataFrame, test: pd.DataFrame, region_map: dict[int, int]):
    """Residual base heat ~= k_region * max(0, HeatSetpoint - Outdoor), k fitted on the fold's fit rows.

    k_region = sum(heating) / sum(hdh) over the fit rows of each climate region (global k as
    fallback). The base grows linearly as it gets colder, so the tree only models the residual.
    """
    def _hdh(df: pd.DataFrame) -> np.ndarray:
        h = (df["Indoor_HeatSetpoint"] - df["Outdoor_Temperature"]).to_numpy(dtype=np.float64)
        return np.where(np.isfinite(h), np.maximum(h, 0.0), 0.0)

    h_tr, h_te = _hdh(train), _hdh(test)
    r_tr = train["household_id"].map(region_map).fillna(0).astype(int).to_numpy()
    r_te = test["household_id"].map(region_map).fillna(0).astype(int).to_numpy()
    y = train["heating_energy"].to_numpy(dtype=np.float64)
    n_reg = int(max(r_tr.max(), r_te.max())) + 1

    def _fn(fit_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fi = np.asarray(fit_idx)
        fi = fi[np.isfinite(y[fi])]
        k_glob = float(y[fi].sum() / max(h_tr[fi].sum(), 1e-9))
        k = np.full(n_reg, k_glob, dtype=np.float64)
        for r in np.unique(r_tr[fi]):
            m = r_tr[fi] == r
            if h_tr[fi][m].sum() > 0:
                k[r] = float(y[fi][m].sum() / h_tr[fi][m].sum())
        return k[r_tr] * h_tr, k[r_te] * h_te

    return _fn


def heat_variant_kwargs(variant: str, cols: list[str], train: pd.DataFrame, test: pd.DataFrame,
                        region_map: dict[int, int], test_out_temps: np.ndarray, linear_tree: bool) -> dict:
    """Trainer kwargs for one P2 heating variant (see HEAT_VARIANTS)."""
    if variant == "base":
        return {}
    if variant == "dr":
        return {"dr_clip": (0.3, 3.0), "test_out_temps": test_out_temps}
    if variant == "mono":
        if linear_tree:  # monotone constraints are not combined with linear leaves
            return {}
        # LightGBM rejects monotone constraints with regression_l1, so the L1 models switch to
        # huber (alpha 5, as the heating linear-tree model); this objective change is part of the variant
        return {"extra_params": {"objective": "huber", "alpha": 5.0,
                                 "monotone_constraints": [MONO_HEAT_SIGNS.get(c, 0) for c in cols],
                                 "monotone_constraints_method": "advanced"}}
    if variant == "phys":
        return {"resid_fn": make_hdh_resid_fn(train, test, region_map)}
    raise ValueError(variant)


def build_cold_tail_split(va_split: dict, train: pd.DataFrame, thresh: float = 25.0) -> dict:
    """View A household folds restricted to a cold-tail extrapolation test.

    Fit rows: the fold's fit rows with Outdoor >= thresh. Eval rows: the fold's held-out
    rows with Outdoor < thresh. Inner ES holdout: the next fold's held-out rows with
    Outdoor >= thresh (so early stopping never sees cold rows).
    """
    t = train["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    warm = np.isfinite(t) & (t >= thresh)
    cold = np.isfinite(t) & (t < thresh)
    src = va_split["folds"]
    folds = []
    for k, f in enumerate(src):
        fi = f["fit_idx"].to_numpy()
        vi = f["val_idx"].to_numpy()
        nxt = src[(k + 1) % len(src)]["val_idx"].to_numpy()
        vi_c = vi[cold[vi]]
        if vi_c.size == 0:
            continue
        folds.append({
            "fit_idx": pd.Index(fi[warm[fi]]),
            "val_idx": pd.Index(vi_c),
            "inner_hold_idx": nxt[warm[nxt]],
        })
    eval_idx = pd.Index(np.concatenate([f["val_idx"].to_numpy() for f in folds]))
    return {"folds": folds, "eval_idx": eval_idx}


def compute_sym_cool_per_deg(
    train: pd.DataFrame,
    fit_idx: np.ndarray,
    eval_hhs_list: list[pd.Series],
    temp_thresh: float = 72.0,
    shrink_m: float = 50.0,
) -> list[np.ndarray]:
    """Compute leak-free warm-season (Out>=72F) Bayesian-shrunk cooling slope from fit_idx only."""
    sub = train.loc[fit_idx, ["household_id", "Outdoor_Temperature", "Indoor_CoolSetpoint", "cooling_energy"]]
    m = sub["Outdoor_Temperature"].notna() & (sub["Outdoor_Temperature"] >= temp_thresh) & sub["cooling_energy"].notna()
    hot = sub.loc[m].copy()
    if len(hot) == 0:
        return [np.zeros(len(s), dtype=np.float32) for s in eval_hhs_list]
    hot["cd"] = np.maximum(hot["Outdoor_Temperature"] - hot["Indoor_CoolSetpoint"], 1.0)
    glob_slope = float(hot["cooling_energy"].mean() / max(hot["cd"].mean(), 1.0))

    grp = hot.groupby("household_id").agg(n=("cooling_energy", "size"), c_sum=("cooling_energy", "sum"), cd_sum=("cd", "sum"))
    hh_slope = (grp["c_sum"] + shrink_m * glob_slope) / (grp["cd_sum"] + shrink_m)
    slope_map = hh_slope.to_dict()
    return [s.map(slope_map).fillna(glob_slope).to_numpy(dtype=np.float32) for s in eval_hhs_list]


def compute_audit_b_detailed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    pred_df: pd.DataFrame,
    region_map: dict[int, int],
) -> dict:
    """Compute Audit B Test Q4 30-50F symmetry for both Q1-66 vs nonQ1-134 AND Q1-66 vs JunSep-89."""
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    first_ts = train.groupby("household_id")["timestamp"].apply(lambda s: pd.to_datetime(s, utc=True).min())
    q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    junsep_hhs = set(int(h) for h, t0 in first_ts.items() if t0 >= pd.Timestamp("2017-06-01", tz="UTC"))
    assert len(q1_hhs) == 66 and len(junsep_hhs) == 89

    ab_std = compute_audit_b_test_gap(test, pred_df, q1_hhs, region_map)

    band = test["Outdoor_Temperature"].between(30.0, 50.0, inclusive="left").to_numpy()
    hids = test["household_id"].to_numpy(dtype=int)
    m_q1 = band & np.isin(hids, list(q1_hhs))
    m_js = band & np.isin(hids, list(junsep_hhs))

    junsep_3050 = {"n_q1": int(m_q1.sum()), "n_junsep89": int(m_js.sum())}
    for tgt in TARGETS:
        vals = pred_df[tgt].to_numpy(dtype=np.float64)
        v1 = float(vals[m_q1].mean())
        vjs = float(vals[m_js].mean())
        junsep_3050[tgt] = {
            "q1_66": round(v1, 4),
            "junsep_89": round(vjs, 4),
            "pct_diff": round(100.0 * (vjs - v1) / max(abs(v1), 1e-6), 2),
        }

    return {
        "q1_vs_nonq1_overall": ab_std["overall_q4"],
        "q1_vs_nonq1_30_50f": ab_std["band_30_50f"],
        "q1_vs_junsep89_30_50f": junsep_3050,
        "by_region_30_50f": ab_std["band_30_50f_by_region"],
    }


def _df_to_booster_float64(df: pd.DataFrame) -> np.ndarray:
    """Convert DataFrame (with float and pandas Categorical columns) to contiguous float64 matrix for Booster."""
    arr = np.empty((len(df), df.shape[1]), dtype=np.float64)
    for j, col in enumerate(df.columns):
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            codes = s.cat.codes.to_numpy(dtype=np.int32)
            vals = codes.astype(np.float64)
            vals[codes < 0] = np.nan
            arr[:, j] = vals
        else:
            arr[:, j] = s.to_numpy(dtype=np.float64)
    return arr


def _build_kalman_design_df(
    sub_df: pd.DataFrame,
    sub_x: pd.DataFrame,
    t_prev_vec: np.ndarray,
    ep_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Build full Kalman dT DataFrame cleanly matching exact training/inference schema."""
    m = _assemble_kalman_ar_matrix(sub_df, sub_x, t_prev_vec)
    if ep_cols:
        for col in ep_cols:
            m[col] = sub_df[col].to_numpy(dtype=np.float32)
    return m


def _run_kalman_rollout_fast(
    future_df: pd.DataFrame,
    x_future_exog: pd.DataFrame,
    init_states: np.ndarray,
    direct_preds: np.ndarray,
    mdl_a_list: list[lgb.LGBMRegressor],
    lam_pairs: list[tuple[float, float]],
    ep_cols: list[str] | None = None,
    any_act_arr: np.ndarray | None = None,
    mdl_b_list: list[lgb.LGBMRegressor] | None = None,
    x_future_exog_b: pd.DataFrame | None = None,
    ep_cols_b: list[str] | None = None,
    alpha_a: float = 1.0,
) -> tuple[dict[tuple[float, float], np.ndarray], np.ndarray]:
    """Fast vectorized batched-lambda Kalman state-space rollout using Booster C++ prediction."""
    n = len(future_df)
    n_lam = len(lam_pairs)
    all_hids = np.arange(1, 201)
    hh_to_pos = {int(h): i for i, h in enumerate(all_hids)}

    u_ts = np.sort(future_df["ts"].unique())
    ts_groups = future_df.groupby("ts", sort=True).indices
    step_idx_of_row = np.empty(n, dtype=np.int32)
    for st_i, tval in enumerate(u_ts):
        step_idx_of_row[ts_groups[tval]] = st_i

    hid_pos_all = np.array([hh_to_pos[int(h)] for h in future_df["household_id"].to_numpy(dtype=int)], dtype=int)
    out_t_all = future_df["Outdoor_Temperature"].to_numpy(dtype=np.float32)
    csp_all = future_df["Indoor_CoolSetpoint"].to_numpy(dtype=np.float32)
    hsp_all = future_df["Indoor_HeatSetpoint"].to_numpy(dtype=np.float32)
    db_all = np.maximum(csp_all - hsp_all, np.float32(0.5))
    s1_c_all = future_df["s1_cool"].to_numpy(dtype=np.float32)
    s1_h_all = future_df["s1_heat"].to_numpy(dtype=np.float32)
    ep_arr = future_df[ep_cols].to_numpy(dtype=np.float64) if ep_cols else None
    ep_arr_b = future_df[ep_cols_b].to_numpy(dtype=np.float64) if (mdl_b_list is not None and ep_cols_b) else None
    act_all = any_act_arr.astype(bool) if any_act_arr is not None else np.ones(n, dtype=bool)

    x_exog_a_arr = _df_to_booster_float64(x_future_exog)
    d_ex = x_exog_a_arr.shape[1]
    d_ep = ep_arr.shape[1] if ep_arr is not None else 0
    # Feature order in _build_kalman_design_df: [exog..., s1_cool, s1_heat, T_prev, out_minus_Tprev, csp_minus_Tprev, hsp_minus_Tprev, Tprev_pos_db, ep...]
    n_cols_a = d_ex + 7 + d_ep
    boosters_a = [m if isinstance(m, lgb.Booster) else m.booster_ for m in mdl_a_list]
    expected_a = boosters_a[0].num_feature()
    assert n_cols_a == expected_a, f"Kalman A feature count mismatch: {n_cols_a} vs {expected_a}"

    boosters_b = None
    if mdl_b_list is not None and alpha_a < 1.0 - 1e-9:
        assert x_future_exog_b is not None
        x_exog_b_arr = _df_to_booster_float64(x_future_exog_b)
        d_ex_b = x_exog_b_arr.shape[1]
        d_ep_b = ep_arr_b.shape[1] if ep_arr_b is not None else 0
        boosters_b = [m if isinstance(m, lgb.Booster) else m.booster_ for m in mdl_b_list]
        assert d_ex_b + 7 + d_ep_b == boosters_b[0].num_feature()
    else:
        x_exog_b_arr = None
        d_ex_b = 0
        d_ep_b = 0

    max_m = max(len(ts_groups[t]) for t in u_ts)
    buf_a = np.empty((n_lam * max_m, n_cols_a), dtype=np.float64)
    buf_b = np.empty((n_lam * max_m, d_ex_b + 7 + d_ep_b), dtype=np.float64) if boosters_b is not None else None

    pred_kal = np.full((n_lam, n), np.nan, dtype=np.float64)
    state_kal = np.tile(init_states[None, :], (n_lam, 1))
    lam_act_arr = np.array([lp[0] for lp in lam_pairs], dtype=np.float64)
    lam_flt_arr = np.array([lp[1] for lp in lam_pairs], dtype=np.float64)

    for tval in u_ts:
        ridx = ts_groups[tval]
        m = len(ridx)
        pos = hid_pos_all[ridx]
        d_step = direct_preds[ridx]
        out_s = out_t_all[ridx]
        csp_s = csp_all[ridx]
        hsp_s = hsp_all[ridx]
        db_s = db_all[ridx]
        s1c_s = s1_c_all[ridx]
        s1h_s = s1_h_all[ridx]
        act_s = act_all[ridx]

        tp_mat = state_kal[:, pos].copy()  # (n_lam, m)
        miss = ~np.isfinite(tp_mat)
        if miss.any():
            tp_mat[miss] = np.broadcast_to(d_step[None, :], (n_lam, m))[miss]

        # Fill batched matrix buf_a[:n_lam*m] using exact float32 intermediate cast like _assemble_kalman_ar_matrix
        xa = buf_a[: n_lam * m]
        ex_slice = x_exog_a_arr[ridx]
        for li in range(n_lam):
            lo, hi = li * m, (li + 1) * m
            tp_l = tp_mat[li].astype(np.float32)
            xa[lo:hi, :d_ex] = ex_slice
            xa[lo:hi, d_ex] = s1c_s
            xa[lo:hi, d_ex + 1] = s1h_s
            xa[lo:hi, d_ex + 2] = tp_l
            xa[lo:hi, d_ex + 3] = out_s - tp_l
            xa[lo:hi, d_ex + 4] = csp_s - tp_l
            xa[lo:hi, d_ex + 5] = hsp_s - tp_l
            xa[lo:hi, d_ex + 6] = (tp_l - hsp_s) / db_s
            if ep_arr is not None:
                xa[lo:hi, d_ex + 7 :] = ep_arr[ridx]

        if len(boosters_a) == 1:
            dt_a = boosters_a[0].predict(xa, num_threads=1)
        else:
            dt_a = np.mean([b.predict(xa, num_threads=1) for b in boosters_a], axis=0)

        if boosters_b is not None and buf_b is not None and x_exog_b_arr is not None:
            xb = buf_b[: n_lam * m]
            exb_slice = x_exog_b_arr[ridx]
            for li in range(n_lam):
                lo, hi = li * m, (li + 1) * m
                tp_l = tp_mat[li].astype(np.float32)
                xb[lo:hi, :d_ex_b] = exb_slice
                xb[lo:hi, d_ex_b] = s1c_s
                xb[lo:hi, d_ex_b + 1] = s1h_s
                xb[lo:hi, d_ex_b + 2] = tp_l
                xb[lo:hi, d_ex_b + 3] = out_s - tp_l
                xb[lo:hi, d_ex_b + 4] = csp_s - tp_l
                xb[lo:hi, d_ex_b + 5] = hsp_s - tp_l
                xb[lo:hi, d_ex_b + 6] = (tp_l - hsp_s) / db_s
                if ep_arr_b is not None:
                    xb[lo:hi, d_ex_b + 7 :] = ep_arr_b[ridx]
            dt_b = boosters_b[0].predict(xb, num_threads=1) if len(boosters_b) == 1 else np.mean([b.predict(xb, num_threads=1) for b in boosters_b], axis=0)
            dt_hat = alpha_a * dt_a + (1.0 - alpha_a) * dt_b
        else:
            dt_hat = dt_a

        dt_mat = dt_hat.reshape(n_lam, m)
        pred_state = np.clip(tp_mat + dt_mat, 40.0, 100.0)
        lam_eff = np.where(act_s[None, :], lam_act_arr[:, None], lam_flt_arr[:, None])
        p_mat = (1.0 - lam_eff) * pred_state + lam_eff * d_step[None, :]
        pred_kal[:, ridx] = p_mat
        state_kal[:, pos] = p_mat

    out_dict = {lp: pred_kal[li] for li, lp in enumerate(lam_pairs)}
    return out_dict, step_idx_of_row


def _fit_kalman_dt_model(
    df_fit: pd.DataFrame,
    x_exog_fit: pd.DataFrame,
    tp_fit: np.ndarray,
    y_true: np.ndarray,
    ep_cols: list[str] | None,
    n_jobs: int,
    seed: int = 43,
    n_estimators: int = 500,
    noise_std: float = 0.5,
    sample_weight: np.ndarray | None = None,
) -> lgb.LGBMRegressor:
    """Fit one Kalman noisy-lag 1-step dT LGBM regressor."""
    rng = np.random.default_rng(seed)
    tp_n = tp_fit + rng.normal(0.0, noise_std, size=len(tp_fit))
    x_mat = _build_kalman_design_df(df_fit, x_exog_fit, tp_n, ep_cols=ep_cols)
    mdl = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        force_col_wise=True,
        n_jobs=n_jobs,
        random_state=seed,
        verbosity=-1,
    )
    mdl.fit(x_mat, y_true - tp_n, sample_weight=sample_weight)
    return mdl


# ---------------------------------------------------------------------------
# Mode 0: Verification
# ---------------------------------------------------------------------------
def run_verify(work_root: Path) -> None:
    """Verify VA_SM split, symmetric nohh features, and fast Kalman parity (<1e-4 diff)."""
    t0 = time.time()
    print("[Verify P3] Loading train/test and P2.5/S2 arrays...", flush=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)

    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vasm_split = build_summer_masked_view_a_folds(train, region_map)
    for f0, f1 in zip(va_split["folds"], vasm_split["folds"]):
        assert np.array_equal(f0["val_idx"].to_numpy(), f1["val_idx"].to_numpy())
        assert f0["val_hh"] == f1["val_hh"]
    fit_diff = [len(f0["fit_idx"]) - len(f1["fit_idx"]) for f0, f1 in zip(va_split["folds"], vasm_split["folds"])]
    print(f"  [VA_SM] 5 folds verified! Apr-May masked rows per fold={fit_diff}", flush=True)

    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    x_h_sym_tr = make_symmetric_nohh_df(
        x_tr_exog, routed_cols["heating_energy"], train["household_id"], region_map, drop_hh_fingerprints=True, add_climate_region=True
    )
    x_h_sym_te = make_symmetric_nohh_df(
        x_te_exog, routed_cols["heating_energy"], test["household_id"], region_map, drop_hh_fingerprints=True, add_climate_region=True
    )
    assert x_h_sym_tr.shape[1] == 76 and x_h_sym_te.shape[1] == 76
    assert list(x_h_sym_tr.columns) == list(x_h_sym_te.columns)
    assert x_h_sym_tr["Schedule"].dtype == x_h_sym_te["Schedule"].dtype == STD_SCHED_DTYPE
    assert x_h_sym_tr["climate_region"].dtype == x_h_sym_te["climate_region"].dtype == CLIM_REG_DTYPE
    assert "household_id" not in x_h_sym_tr.columns
    assert not any(c in x_h_sym_tr.columns for c in HH_FINGERPRINT_COLS)
    print(f"  [Sym NoHH DF] Verified 76 cols, 6-cat Schedule + 8-cat climate_region, dtype exact match", flush=True)

    # Parity test: _run_kalman_rollout_fast vs dag_p2_stage2._run_kalman_rollout
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    s1_vc = np.load(s2_dir / "s1_calib_v2_vc.npz")["train_oof"]
    p25 = np.load(p25_dir / "p25_champion_oof.npz")

    df_tr = train.copy()
    df_tr["ts"] = pd.to_datetime(df_tr["timestamp"], utc=True)
    df_tr["s1_cool"] = s1_vc[:, 1]
    df_tr["s1_heat"] = s1_vc[:, 2]
    vc_idx = p25["vc_idx"]
    direct_vc_s = pd.Series(np.nan, index=train.index, dtype=np.float64)
    direct_vc_s.iloc[vc_idx] = p25["vc_oof"][:, 0]
    df_tr["direct_s2"] = direct_vc_s
    df_tr = df_tr.sort_values(["household_id", "ts"]).copy()
    in_cols = routed_cols["indoor_temperature"]
    x_tr_sorted = x_tr_exog.loc[df_tr.index, in_cols].copy()

    dt_min = df_tr.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
    consec = dt_min == 30.0
    t_prev = df_tr.groupby("household_id")["indoor_temperature"].shift(1)
    pre_m = df_tr["ts"] < "2017-09-01"
    fit_m = pre_m & consec & df_tr["indoor_temperature"].notna() & t_prev.notna()

    # Subsample 20k fit rows for fast parity smoke test, roll 5 days (240 steps) of Sep across 10 households (~2400 rows)
    fit_sub = df_tr.loc[fit_m].iloc[:20000]
    mdl = _fit_kalman_dt_model(
        fit_sub,
        x_tr_sorted.loc[fit_sub.index],
        t_prev.loc[fit_sub.index].to_numpy(dtype=np.float64),
        fit_sub["indoor_temperature"].to_numpy(dtype=np.float64),
        ep_cols=None,
        n_jobs=8,
        seed=43,
        n_estimators=50,
    )
    mdl.set_params(n_jobs=1)

    sep_orig_df = df_tr.loc[(df_tr["ts"] >= "2017-09-01") & (df_tr["ts"] < "2017-09-06") & (df_tr["household_id"] <= 10)]
    x_sep = x_tr_sorted.loc[sep_orig_df.index].copy().reset_index(drop=True)
    sep_df = sep_orig_df.copy().reset_index(drop=True)

    init_s = np.full(200, 70.0, dtype=np.float64)
    p_orig, _ = _run_kalman_rollout(sep_df, x_sep, init_s, sep_df["direct_s2"].to_numpy(), mdl, [0.15, 0.25])
    p_fast, _ = _run_kalman_rollout_fast(sep_df, x_sep, init_s, sep_df["direct_s2"].to_numpy(), [mdl], [(0.15, 0.15), (0.25, 0.25)])

    d15 = float(np.max(np.abs(p_orig[0.15] - p_fast[(0.15, 0.15)])))
    d25 = float(np.max(np.abs(p_orig[0.25] - p_fast[(0.25, 0.25)])))
    print(f"  [Kalman Fast Parity] n={len(sep_df)} rows: max_abs_diff(0.15)={d15:.2e}, (0.25)={d25:.2e}", flush=True)
    assert d15 < 1e-4 and d25 < 1e-4, f"Parity failed: d15={d15}, d25={d25}"
    print(f"[Verify P3 PASSED] elapsed={time.time() - t0:.2f}s", flush=True)


# ---------------------------------------------------------------------------
# Mode 1A: Kalman v2 Dual-View Backbone Verification & Upgrade
# ---------------------------------------------------------------------------
def _prepare_kalman_upstream_arrays(
    work_root: Path,
    train: pd.DataFrame,
    test: pd.DataFrame,
    use_p25_ch: bool,
):
    """Build leak-free Direct indoor anchor + (c, h) upstream signals across VA, VC, and Test."""
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    va1 = np.load(s2_dir / "s1_calib_v2_va_q1.npz")
    va23 = np.load(s2_dir / "s1_calib_v2_va_q23.npz")
    vc1 = np.load(s2_dir / "s1_calib_v2_vc.npz")
    nh23 = np.load(s2_dir / "s1_heat_prob_nohh_va_q23.npz")
    nhvc = np.load(s2_dir / "s1_heat_prob_nohh_vc.npz")
    p25 = np.load(p25_dir / "p25_champion_oof.npz")

    va_idx = p25["va_idx"]
    q23_idx = va23["q23_idx"]
    vc_idx = p25["vc_idx"]
    n_tr = len(train)

    # Direct indoor anchor
    dir_va = np.full(n_tr, np.nan, dtype=np.float64)
    dir_va[va_idx] = p25["va_oof"][:, 0].astype(np.float64)
    dir_va[q23_idx] = va23["q23_oof"][:, 0].astype(np.float64)

    dir_vc = vc1["train_oof"][:, 0].astype(np.float64).copy()
    dir_vc[vc_idx] = p25["vc_oof"][:, 0].astype(np.float64)

    dir_te = p25["test_preds"][:, 0].astype(np.float64)

    if not use_p25_ch:
        ch_va = np.full((n_tr, 2), np.nan, dtype=np.float32)
        ch_va[va_idx] = va1["q1_oof"][:, 1:3]
        ch_va[q23_idx] = va23["q23_oof"][:, 1:3]
        ch_vc = vc1["train_oof"][:, 1:3].astype(np.float32)
        ch_te = va1["test_mean"][:, 1:3].astype(np.float32)
    else:
        ch_va = np.full((n_tr, 2), np.nan, dtype=np.float32)
        ch_va[va_idx] = p25["va_oof"][:, 1:3].astype(np.float32)
        ch_va[q23_idx, 0] = np.where(va23["q23_prob"][:, 0] >= 0.40, va23["q23_oof"][:, 1], 0.0)
        ch_va[q23_idx, 1] = np.where(nh23["q23_prob_nohh"] >= 0.35, va23["q23_oof"][:, 2], 0.0)

        ch_vc = np.zeros((n_tr, 2), dtype=np.float32)
        ch_vc[:, 0] = np.where(vc1["train_prob"][:, 0] >= 0.40, vc1["train_oof"][:, 1], 0.0)
        ch_vc[:, 1] = np.where(nhvc["train_prob_nohh"] >= 0.35, vc1["train_oof"][:, 2], 0.0)
        ch_vc[vc_idx] = p25["vc_oof"][:, 1:3].astype(np.float32)

        ch_te = p25["test_preds"][:, 1:3].astype(np.float32)

    return va_idx, vc_idx, dir_va, dir_vc, dir_te, ch_va, ch_vc, ch_te


def run_kalman_v2(args: argparse.Namespace) -> None:
    """Evaluate 4 Kalman AR dT variants strictly leak-free on VA, VA_SM, VC, and Test Q4."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    out_dir = work_root / "p3_work"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())

    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vasm_split = build_summer_masked_view_a_folds(train, region_map)
    n_tr = len(train)
    n_te = len(test)

    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    in_cols = routed_cols["indoor_temperature"]
    x_tr_in_hh = x_tr_exog[in_cols].copy()
    x_te_in_hh = x_te_exog[in_cols].copy()
    x_tr_in_nohh = make_symmetric_nohh_df(x_tr_exog, in_cols, train["household_id"], region_map, True, True)
    x_te_in_nohh = make_symmetric_nohh_df(x_te_exog, in_cols, test["household_id"], region_map, True, True)

    views = _build_all_episode_views(train, test, s2_dir)
    va_idx, vc_idx, dir_va, dir_vc, dir_te, s1_ch_va, s1_ch_vc, s1_ch_te = _prepare_kalman_upstream_arrays(
        work_root, train, test, use_p25_ch=False
    )
    _, _, _, _, _, p25_ch_va, p25_ch_vc, p25_ch_te = _prepare_kalman_upstream_arrays(
        work_root, train, test, use_p25_ch=True
    )

    ep_va_tr = views["ep_va_tr"]
    ep_vc_tr = views["ep_vc_tr"]
    ep_te = views["ep_va_te"]
    any_act_va_tr = ((ep_va_tr["cool_ep_active"].to_numpy() > 0.5) | (ep_va_tr["heat_ep_active"].to_numpy() > 0.5))
    any_act_vc_tr = ((ep_vc_tr["cool_ep_active"].to_numpy() > 0.5) | (ep_vc_tr["heat_ep_active"].to_numpy() > 0.5))
    any_act_te = ((ep_te["cool_ep_active"].to_numpy() > 0.5) | (ep_te["heat_ep_active"].to_numpy() > 0.5))

    y_tr_in = train["indoor_temperature"].to_numpy(dtype=np.float64)
    y_va_true = y_tr_in[va_idx]
    y_vc_true = y_tr_in[vc_idx]

    # Build sorted train & test meta frames once
    def _prep_sorted_tr(ch_arr: np.ndarray, dir_arr: np.ndarray, ep_df: pd.DataFrame, any_act_arr: np.ndarray):
        df = pd.DataFrame(
            {
                "orig_pos": np.arange(n_tr, dtype=np.int64),
                "household_id": train["household_id"].to_numpy(dtype=np.int32),
                "ts": dates_tr,
                "Outdoor_Temperature": train["Outdoor_Temperature"].to_numpy(dtype=np.float64),
                "Indoor_CoolSetpoint": train["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64),
                "Indoor_HeatSetpoint": train["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64),
                "indoor_temperature": train["indoor_temperature"].to_numpy(dtype=np.float64),
                "s1_cool": ch_arr[:, 0],
                "s1_heat": ch_arr[:, 1],
                "direct_in": dir_arr,
                "any_act": any_act_arr,
            },
            index=train.index,
        )
        for c in EP_KAL_COLS:
            df[c] = ep_df[c].to_numpy(dtype=np.float32)
        df = df.sort_values(["household_id", "ts"]).copy()
        dt_min = df.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
        df["consec"] = (dt_min == 30.0).to_numpy()
        df["prev_orig_pos"] = df.groupby("household_id")["orig_pos"].shift(1).fillna(-1).astype(np.int64)
        df["t_prev"] = df.groupby("household_id")["indoor_temperature"].shift(1).to_numpy(dtype=np.float64)
        return df

    df_va_s = _prep_sorted_tr(s1_ch_va, dir_va, ep_va_tr, any_act_va_tr)
    df_va_p25_s = _prep_sorted_tr(p25_ch_va, dir_va, ep_va_tr, any_act_va_tr)
    df_vc_s = _prep_sorted_tr(s1_ch_vc, dir_vc, ep_vc_tr, any_act_vc_tr)
    df_vc_p25_s = _prep_sorted_tr(p25_ch_vc, dir_vc, ep_vc_tr, any_act_vc_tr)

    df_te_base = pd.DataFrame(
        {
            "orig_pos": np.arange(n_te, dtype=np.int64),
            "household_id": test["household_id"].to_numpy(dtype=np.int32),
            "ts": pd.to_datetime(test["timestamp"], utc=True),
            "Outdoor_Temperature": test["Outdoor_Temperature"].to_numpy(dtype=np.float64),
            "Indoor_CoolSetpoint": test["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64),
            "Indoor_HeatSetpoint": test["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64),
            "direct_in": dir_te,
        },
        index=test.index,
    )
    for c in EP_KAL_COLS:
        df_te_base[c] = ep_te[c].to_numpy(dtype=np.float32)

    df_te_s1 = df_te_base.copy()
    df_te_s1["s1_cool"] = s1_ch_te[:, 0]
    df_te_s1["s1_heat"] = s1_ch_te[:, 1]
    df_te_s1["any_act"] = any_act_te
    df_te_s1 = df_te_s1.sort_values(["household_id", "ts"]).copy()
    te_ord_pos = df_te_s1["orig_pos"].to_numpy()
    df_te_s1 = df_te_s1.reset_index(drop=True)

    df_te_p25 = df_te_s1.copy()
    df_te_p25["s1_cool"] = p25_ch_te[te_ord_pos, 0]
    df_te_p25["s1_heat"] = p25_ch_te[te_ord_pos, 1]

    # Handoff init states: Aug 31 23:30 for VC Sep, Sep 30 23:30 for Test Q4
    pre_m_vc = df_vc_s["ts"] < "2017-09-01"
    sep_m_vc = df_vc_s["ts"] >= "2017-09-01"
    pre_last = df_vc_s.loc[pre_m_vc].groupby("household_id").last()
    sep_df_s1 = df_vc_s.loc[sep_m_vc].copy().reset_index(drop=True)
    sep_df_p25 = df_vc_p25_s.loc[sep_m_vc].copy().reset_index(drop=True)
    sep_orig_pos = sep_df_s1["orig_pos"].to_numpy()
    sep_first = sep_df_s1.groupby("household_id").first()
    init_sep = np.full(200, np.nan, dtype=np.float64)
    for h in range(1, 201):
        if h in pre_last.index and h in sep_first.index:
            if abs((sep_first.loc[h, "ts"] - pre_last.loc[h, "ts"]).total_seconds() / 60.0 - 30.0) < 1e-6:
                init_sep[h - 1] = float(pre_last.loc[h, "indoor_temperature"])

    tr_last = df_vc_s.groupby("household_id").last()
    init_q4 = np.array([float(tr_last.loc[h, "indoor_temperature"]) for h in range(1, 201)], dtype=np.float64)

    # Lambda grid: uniform lambdas + decoupled (lam_act, lam_float)
    unif_lams = [0.10, 0.15, 0.20, 0.25, 0.30]
    dec_lams = [(la, lf) for la in [0.15, 0.25, 0.35] for lf in [0.10, 0.15, 0.20, 0.25]]
    all_lam_pairs = sorted(set([(l, l) for l in unif_lams] + dec_lams))

    def _fit_and_eval_split(df_tr_s, x_tr_mat, ep_cols, split_spec, label):
        oof_by_pair = {lp: np.full(n_tr, np.nan, dtype=np.float64) for lp in all_lam_pairs}
        fold_models = []
        t_pos = df_tr_s["orig_pos"].to_numpy()
        p_pos = df_tr_s["prev_orig_pos"].to_numpy()
        consec_s = df_tr_s["consec"].to_numpy()
        y_cur = df_tr_s["indoor_temperature"].to_numpy(dtype=np.float64)
        tp_arr = df_tr_s["t_prev"].to_numpy(dtype=np.float64)

        for f_i, f in enumerate(split_spec["folds"]):
            fit_set_m = np.zeros(n_tr, dtype=bool)
            fit_set_m[f["fit_idx"].to_numpy()] = True
            val_set_m = np.zeros(n_tr, dtype=bool)
            val_set_m[f["val_idx"].to_numpy()] = True

            # Require BOTH t and t-1 inside fit_idx (100% zero val_idx leakage!)
            safe_prev = np.where(p_pos >= 0, p_pos, 0)
            fit_rows_s = consec_s & (p_pos >= 0) & fit_set_m[t_pos] & fit_set_m[safe_prev] & np.isfinite(y_cur) & np.isfinite(tp_arr)
            sub_fit = df_tr_s.loc[fit_rows_s]
            mdl = _fit_kalman_dt_model(
                sub_fit,
                x_tr_mat.loc[sub_fit["orig_pos"].to_numpy()],
                sub_fit["t_prev"].to_numpy(dtype=np.float64),
                sub_fit["indoor_temperature"].to_numpy(dtype=np.float64),
                ep_cols=ep_cols,
                n_jobs=args.n_jobs,
                seed=43 + f_i,
                n_estimators=500,
                noise_std=0.5,
            )
            mdl.set_params(n_jobs=1)
            fold_models.append(mdl)

            val_rows_s = val_set_m[t_pos]
            sub_val = df_tr_s.loc[val_rows_s].copy().reset_index(drop=True)
            v_orig = sub_val["orig_pos"].to_numpy()
            # Init from Direct anchor at step 0 for each held-out Q1 household (zero target leakage)
            first_v = sub_val.groupby("household_id").first()
            init_v = np.full(200, np.nan, dtype=np.float64)
            for h, row in first_v.iterrows():
                init_v[int(h) - 1] = float(row["direct_in"])

            p_map, _ = _run_kalman_rollout_fast(
                sub_val,
                x_tr_mat.loc[v_orig].reset_index(drop=True),
                init_v,
                sub_val["direct_in"].to_numpy(),
                [mdl],
                all_lam_pairs,
                ep_cols=ep_cols,
                any_act_arr=sub_val["any_act"].to_numpy(),
            )
            for lp in all_lam_pairs:
                oof_by_pair[lp][v_orig] = p_map[lp]
        maes = {lp: round(_mae(y_va_true, oof_by_pair[lp][va_idx]), 5) for lp in all_lam_pairs}
        best_unif = min(unif_lams, key=lambda l: maes[(l, l)])
        best_dec = min(all_lam_pairs, key=lambda lp: maes[lp])
        print(f"    [{label}] best_unif lam={best_unif}: MAE={maes[(best_unif, best_unif)]:.5f} | best_dec={best_dec}: MAE={maes[best_dec]:.5f}", flush=True)
        return fold_models, oof_by_pair, maes

    variant_specs = [
        ("kal_v1_repro", x_tr_in_hh, x_te_in_hh, df_va_s, df_vc_s, df_te_s1, sep_df_s1, None),
        ("kal_v2_nohh", x_tr_in_nohh, x_te_in_nohh, df_va_s, df_vc_s, df_te_s1, sep_df_s1, None),
        ("kal_v2_p25ep", x_tr_in_hh, x_te_in_hh, df_va_p25_s, df_vc_p25_s, df_te_p25, sep_df_p25, EP_KAL_COLS),
        ("kal_v2_p25ep_nohh", x_tr_in_nohh, x_te_in_nohh, df_va_p25_s, df_vc_p25_s, df_te_p25, sep_df_p25, EP_KAL_COLS),
    ]
    kv_mode = getattr(args, "kalman_variant", "all")
    run_names = [v[0] for v in variant_specs] if kv_mode == "all" else ([] if kv_mode == "merge" else [kv_mode])

    results = {}
    saved_arrays: dict[str, np.ndarray] = {"va_idx": va_idx, "vc_idx": vc_idx}
    fitted_models_store = {}

    for vname, x_tr_mat, x_te_mat, d_va, d_vc, d_te, d_sep, ep_cols in variant_specs:
        if vname not in run_names:
            continue
        vt0 = time.time()
        print(f"\n=== Kalman Variant: {vname} (ep_cols={len(ep_cols) if ep_cols else 0}, exog={x_tr_mat.shape[1]}) ===", flush=True)
        # 1. View A & VA_SM
        va_mdls, va_oofs, va_maes = _fit_and_eval_split(d_va, x_tr_mat, ep_cols, va_split, f"{vname}/VA")
        vasm_mdls, vasm_oofs, vasm_maes = _fit_and_eval_split(d_va, x_tr_mat, ep_cols, vasm_split, f"{vname}/VA_SM")

        # 2. View C pre-Sep fit + Sep rollout
        fit_pre = (d_vc["ts"] < "2017-09-01").to_numpy() & d_vc["consec"].to_numpy() & d_vc["indoor_temperature"].notna().to_numpy() & d_vc["t_prev"].notna().to_numpy()
        sub_pre = d_vc.loc[fit_pre]
        mdl_vc = _fit_kalman_dt_model(
            sub_pre, x_tr_mat.loc[sub_pre["orig_pos"].to_numpy()],
            sub_pre["t_prev"].to_numpy(dtype=np.float64),
            sub_pre["indoor_temperature"].to_numpy(dtype=np.float64),
            ep_cols=ep_cols, n_jobs=args.n_jobs, seed=43, n_estimators=500, noise_std=0.5,
        )
        mdl_vc.set_params(n_jobs=1)
        p_sep_map, _ = _run_kalman_rollout_fast(
            d_sep, x_tr_mat.loc[sep_orig_pos].reset_index(drop=True), init_sep,
            d_sep["direct_in"].to_numpy(), [mdl_vc], all_lam_pairs, ep_cols=ep_cols, any_act_arr=d_sep["any_act"].to_numpy(),
        )
        vc_oofs = {}
        vc_maes = {}
        for lp in all_lam_pairs:
            full_vc = np.full(n_tr, np.nan, dtype=np.float64)
            full_vc[sep_orig_pos] = p_sep_map[lp]
            vc_oofs[lp] = full_vc
            vc_maes[lp] = round(_mae(y_vc_true, full_vc[vc_idx]), 5)
        best_unif_vc = min(unif_lams, key=lambda l: vc_maes[(l, l)])
        print(f"    [{vname}/VC] best_unif lam={best_unif_vc}: MAE={vc_maes[(best_unif_vc, best_unif_vc)]:.5f} | lam=0.25: {vc_maes[(0.25,0.25)]:.5f}", flush=True)

        # 3. Full Q4 fit + Test Q4 rollout (run VA 5-fold on [0.25, best_unif] only to avoid 15x5 slowness)
        fit_all = d_vc["consec"].to_numpy() & d_vc["indoor_temperature"].notna().to_numpy() & d_vc["t_prev"].notna().to_numpy()
        sub_all = d_vc.loc[fit_all]
        mdl_full = _fit_kalman_dt_model(
            sub_all, x_tr_mat.loc[sub_all["orig_pos"].to_numpy()],
            sub_all["t_prev"].to_numpy(dtype=np.float64),
            sub_all["indoor_temperature"].to_numpy(dtype=np.float64),
            ep_cols=ep_cols, n_jobs=args.n_jobs, seed=43, n_estimators=500, noise_std=0.5,
        )
        mdl_full.set_params(n_jobs=1)
        x_te_sorted = x_te_mat.iloc[te_ord_pos].reset_index(drop=True)
        p_q4_full_map, _ = _run_kalman_rollout_fast(
            d_te, x_te_sorted, init_q4, d_te["direct_in"].to_numpy(),
            [mdl_full], all_lam_pairs, ep_cols=ep_cols, any_act_arr=d_te["any_act"].to_numpy(),
        )
        best_l = min(unif_lams, key=lambda l: va_maes[(l, l)] + vc_maes[(l, l)])
        va5_lps = sorted(set([(0.25, 0.25), (best_l, best_l)]))
        p_q4_va5_map, _ = _run_kalman_rollout_fast(
            d_te, x_te_sorted, init_q4, d_te["direct_in"].to_numpy(),
            va_mdls, va5_lps, ep_cols=ep_cols, any_act_arr=d_te["any_act"].to_numpy(),
        )
        q4_aligned = {}
        q4_va5_aligned = {}
        for lp in all_lam_pairs:
            arr_f = np.empty(n_te, dtype=np.float32)
            arr_f[te_ord_pos] = p_q4_full_map[lp].astype(np.float32)
            q4_aligned[lp] = arr_f
        for lp in va5_lps:
            arr_v = np.empty(n_te, dtype=np.float32)
            arr_v[te_ord_pos] = p_q4_va5_map[lp].astype(np.float32)
            q4_va5_aligned[lp] = arr_v

        if vname == "kal_v1_repro":
            old_k = np.load(p25_dir / "p25_kalman_preds.npz")["q4_kalman"]
            diff_old = float(np.max(np.abs(old_k - q4_aligned[(0.25, 0.25)])))
            print(f"    [kal_v1_repro sanity vs LB 1.61464] max_abs_diff={diff_old:.2e}, VC@0.25={vc_maes[(0.25, 0.25)]:.5f}", flush=True)

        var_res = {
            "unif_sweep": {
                str(l): {
                    "va": va_maes[(l, l)],
                    "vasm": vasm_maes[(l, l)],
                    "vc": vc_maes[(l, l)],
                    "sum_va_vc": round(va_maes[(l, l)] + vc_maes[(l, l)], 5),
                }
                for l in unif_lams
            },
            "decoupled_top5": sorted(
                [
                    {"lam_act": lp[0], "lam_flt": lp[1], "va": va_maes[lp], "vasm": vasm_maes[lp], "vc": vc_maes[lp]}
                    for lp in all_lam_pairs
                ],
                key=lambda r: r["va"] + r["vc"],
            )[:5],
            "elapsed_sec": round(time.time() - vt0, 2),
        }
        results[vname] = var_res
        fitted_models_store[vname] = {
            "va_mdls": va_mdls, "vasm_mdls": vasm_mdls, "mdl_vc": mdl_vc, "mdl_full": mdl_full,
            "x_tr_mat": x_tr_mat, "x_te_mat": x_te_mat,
            "va_oofs": va_oofs, "vasm_oofs": vasm_oofs, "vc_oofs": vc_oofs, "q4_aligned": q4_aligned,
            "va_maes": va_maes, "vasm_maes": vasm_maes, "vc_maes": vc_maes,
        }

        # Persist individual sharded outputs & boosters for blend merge
        np.savez(
            out_dir / f"kal_var_{vname}.npz",
            lam_pairs=np.array(all_lam_pairs, dtype=np.float32),
            va_stack=np.stack([va_oofs[lp][va_idx].astype(np.float32) for lp in all_lam_pairs], axis=0),
            vasm_stack=np.stack([vasm_oofs[lp][va_idx].astype(np.float32) for lp in all_lam_pairs], axis=0),
            vc_stack=np.stack([vc_oofs[lp][vc_idx].astype(np.float32) for lp in all_lam_pairs], axis=0),
            q4_stack=np.stack([q4_aligned[lp] for lp in all_lam_pairs], axis=0),
            va_maes_arr=np.array([va_maes[lp] for lp in all_lam_pairs], dtype=np.float64),
            vasm_maes_arr=np.array([vasm_maes[lp] for lp in all_lam_pairs], dtype=np.float64),
            vc_maes_arr=np.array([vc_maes[lp] for lp in all_lam_pairs], dtype=np.float64),
            te_va5_lam25=q4_va5_aligned[(0.25, 0.25)],
            te_va5_bestu=q4_va5_aligned[(best_l, best_l)],
        )
        (out_dir / f"kal_var_{vname}.json").write_text(json.dumps(var_res, indent=2, ensure_ascii=False))
        if vname in ("kal_v1_repro", "kal_v2_nohh"):
            bdir = out_dir / f"kal_boosters_{vname}"
            bdir.mkdir(parents=True, exist_ok=True)
            for f_i, m in enumerate(va_mdls):
                m.booster_.save_model(str(bdir / f"va_fold{f_i}.txt"))
            for f_i, m in enumerate(vasm_mdls):
                m.booster_.save_model(str(bdir / f"vasm_fold{f_i}.txt"))
            mdl_vc.booster_.save_model(str(bdir / "vc.txt"))
            mdl_full.booster_.save_model(str(bdir / "full.txt"))
        print(f"[DONE shard kal_var_{vname}] in {time.time() - vt0:.1f}s", flush=True)

        for tag, lp in [("lam25", (0.25, 0.25)), ("bestu", (best_l, best_l))]:
            saved_arrays[f"{vname}_{tag}_va"] = va_oofs[lp][va_idx].astype(np.float32)
            saved_arrays[f"{vname}_{tag}_vasm"] = vasm_oofs[lp][va_idx].astype(np.float32)
            saved_arrays[f"{vname}_{tag}_vc"] = vc_oofs[lp][vc_idx].astype(np.float32)
            saved_arrays[f"{vname}_{tag}_te"] = q4_aligned[lp]
            saved_arrays[f"{vname}_{tag}_te_va5"] = q4_va5_aligned[lp]

    if kv_mode not in ("all", "merge"):
        return

    # Load from disk if running in merge mode
    if kv_mode == "merge":
        vspec_lookup = {v[0]: (v[1], v[2]) for v in variant_specs}
        for vname, _, _, _, _, _, _, _ in variant_specs:
            kd = np.load(out_dir / f"kal_var_{vname}.npz")
            results[vname] = json.loads((out_dir / f"kal_var_{vname}.json").read_text())
            pairs_loaded = [(round(float(a), 2), round(float(b), 2)) for a, b in kd["lam_pairs"]]
            va_st, sm_st, vc_st, q4_st = kd["va_stack"], kd["vasm_stack"], kd["vc_stack"], kd["q4_stack"]
            va_m, sm_m, vc_m = kd["va_maes_arr"], kd["vasm_maes_arr"], kd["vc_maes_arr"]
            va_oofs_idx = {lp: va_st[idx_p] for idx_p, lp in enumerate(pairs_loaded)}
            sm_oofs_idx = {lp: sm_st[idx_p] for idx_p, lp in enumerate(pairs_loaded)}
            vc_oofs_idx = {lp: vc_st[idx_p] for idx_p, lp in enumerate(pairs_loaded)}
            q4_idx = {lp: q4_st[idx_p] for idx_p, lp in enumerate(pairs_loaded)}
            va_maes = {lp: float(va_m[idx_p]) for idx_p, lp in enumerate(pairs_loaded)}
            vasm_maes = {lp: float(sm_m[idx_p]) for idx_p, lp in enumerate(pairs_loaded)}
            vc_maes = {lp: float(vc_m[idx_p]) for idx_p, lp in enumerate(pairs_loaded)}
            best_l = min(unif_lams, key=lambda l: va_maes[(l, l)] + vc_maes[(l, l)])
            saved_arrays[f"{vname}_lam25_va"] = va_oofs_idx[(0.25, 0.25)]
            saved_arrays[f"{vname}_lam25_vasm"] = sm_oofs_idx[(0.25, 0.25)]
            saved_arrays[f"{vname}_lam25_vc"] = vc_oofs_idx[(0.25, 0.25)]
            saved_arrays[f"{vname}_lam25_te"] = q4_idx[(0.25, 0.25)]
            saved_arrays[f"{vname}_lam25_te_va5"] = kd["te_va5_lam25"]
            saved_arrays[f"{vname}_bestu_va"] = va_oofs_idx[(best_l, best_l)]
            saved_arrays[f"{vname}_bestu_vasm"] = sm_oofs_idx[(best_l, best_l)]
            saved_arrays[f"{vname}_bestu_vc"] = vc_oofs_idx[(best_l, best_l)]
            saved_arrays[f"{vname}_bestu_te"] = q4_idx[(best_l, best_l)]
            saved_arrays[f"{vname}_bestu_te_va5"] = kd["te_va5_bestu"]
            st_entry = {
                "x_tr_mat": vspec_lookup[vname][0], "x_te_mat": vspec_lookup[vname][1],
                "va_oofs_idx": va_oofs_idx, "vasm_oofs_idx": sm_oofs_idx, "vc_oofs_idx": vc_oofs_idx, "q4_aligned": q4_idx,
                "va_maes": va_maes, "vasm_maes": vasm_maes, "vc_maes": vc_maes,
            }
            if vname in ("kal_v1_repro", "kal_v2_nohh"):
                bdir = out_dir / f"kal_boosters_{vname}"
                st_entry["va_mdls"] = [lgb.Booster(model_file=str(bdir / f"va_fold{fi}.txt")) for fi in range(len(va_split["folds"]))]
                st_entry["vasm_mdls"] = [lgb.Booster(model_file=str(bdir / f"vasm_fold{fi}.txt")) for fi in range(len(vasm_split["folds"]))]
                st_entry["mdl_vc"] = lgb.Booster(model_file=str(bdir / "vc.txt"))
                st_entry["mdl_full"] = lgb.Booster(model_file=str(bdir / "full.txt"))
            fitted_models_store[vname] = st_entry

    # Test blended dT: alpha * kal_v1_repro + (1 - alpha) * kal_v2_nohh (at unif lambdas)
    repro_m = fitted_models_store["kal_v1_repro"]
    nohh_m = fitted_models_store["kal_v2_nohh"]
    blend_sweeps = {}
    blend_oofs_store = {}
    blend_lams = [(l, l) for l in [0.15, 0.20, 0.25]]
    for alpha in [0.3, 0.5, 0.7]:
        b_va_oofs = {lp: np.full(n_tr, np.nan, dtype=np.float64) for lp in blend_lams}
        b_vasm_oofs = {lp: np.full(n_tr, np.nan, dtype=np.float64) for lp in blend_lams}
        for sp_cur, m1_list, m2_list, dst_map in [
            (va_split, repro_m["va_mdls"], nohh_m["va_mdls"], b_va_oofs),
            (vasm_split, repro_m["vasm_mdls"], nohh_m["vasm_mdls"], b_vasm_oofs),
        ]:
            for f_i, f in enumerate(sp_cur["folds"]):
                val_set_m = np.zeros(n_tr, dtype=bool)
                val_set_m[f["val_idx"].to_numpy()] = True
                t_pos = df_va_s["orig_pos"].to_numpy()
                sub_val = df_va_s.loc[val_set_m[t_pos]].copy().reset_index(drop=True)
                v_orig = sub_val["orig_pos"].to_numpy()
                first_v = sub_val.groupby("household_id").first()
                init_v = np.full(200, np.nan, dtype=np.float64)
                for h, row in first_v.iterrows():
                    init_v[int(h) - 1] = float(row["direct_in"])
                pm, _ = _run_kalman_rollout_fast(
                    sub_val, repro_m["x_tr_mat"].loc[v_orig].reset_index(drop=True), init_v, sub_val["direct_in"].to_numpy(),
                    [m1_list[f_i]], blend_lams,
                    mdl_b_list=[m2_list[f_i]], x_future_exog_b=nohh_m["x_tr_mat"].loc[v_orig].reset_index(drop=True),
                    alpha_a=alpha,
                )
                for lp in blend_lams:
                    dst_map[lp][v_orig] = pm[lp]
        p_sep_b, _ = _run_kalman_rollout_fast(
            sep_df_s1, repro_m["x_tr_mat"].loc[sep_orig_pos].reset_index(drop=True), init_sep,
            sep_df_s1["direct_in"].to_numpy(), [repro_m["mdl_vc"]], blend_lams,
            mdl_b_list=[nohh_m["mdl_vc"]], x_future_exog_b=nohh_m["x_tr_mat"].loc[sep_orig_pos].reset_index(drop=True),
            alpha_a=alpha,
        )
        p_q4_b, _ = _run_kalman_rollout_fast(
            df_te_s1, repro_m["x_te_mat"].iloc[te_ord_pos].reset_index(drop=True), init_q4,
            df_te_s1["direct_in"].to_numpy(), [repro_m["mdl_full"]], blend_lams,
            mdl_b_list=[nohh_m["mdl_full"]], x_future_exog_b=nohh_m["x_te_mat"].iloc[te_ord_pos].reset_index(drop=True),
            alpha_a=alpha,
        )
        blend_sweeps[f"alpha_{int(alpha*100)}"] = {}
        for lp in blend_lams:
            m_va = round(_mae(y_va_true, b_va_oofs[lp][va_idx]), 5)
            m_vasm = round(_mae(y_va_true, b_vasm_oofs[lp][va_idx]), 5)
            full_vc = np.full(n_tr, np.nan, dtype=np.float64)
            full_vc[sep_orig_pos] = p_sep_b[lp]
            m_vc = round(_mae(y_vc_true, full_vc[vc_idx]), 5)
            arr_te = np.empty(n_te, dtype=np.float32)
            arr_te[te_ord_pos] = p_q4_b[lp].astype(np.float32)
            btag = f"blend_a{int(alpha*100)}_l{int(lp[0]*100)}"
            blend_sweeps[f"alpha_{int(alpha*100)}"][str(lp[0])] = {"va": m_va, "vasm": m_vasm, "vc": m_vc}
            blend_oofs_store[btag] = (b_va_oofs[lp][va_idx].astype(np.float32), b_vasm_oofs[lp][va_idx].astype(np.float32), full_vc[vc_idx].astype(np.float32), arr_te, alpha, lp)

    # Also test blending kal_v2_p25ep (rich hh) + kal_v2_p25ep_nohh (symmetric cold transfer)
    p25_hh_m = fitted_models_store["kal_v2_p25ep"]
    p25_nh_m = fitted_models_store["kal_v2_p25ep_nohh"]
    p25_blend_sweeps = {}
    p25_blend_lps = [(0.15, 0.25), (0.20, 0.20), (0.25, 0.25), (0.30, 0.30)]
    for w_hh in [0.3, 0.5, 0.7]:
        tag_w = f"p25ep_w{int(w_hh*100)}"
        p25_blend_sweeps[tag_w] = {}
        for lp in p25_blend_lps:
            va_hh = p25_hh_m["va_oofs_idx"][lp] if "va_oofs_idx" in p25_hh_m else p25_hh_m["va_oofs"][lp][va_idx]
            sm_hh = p25_hh_m["vasm_oofs_idx"][lp] if "vasm_oofs_idx" in p25_hh_m else p25_hh_m["vasm_oofs"][lp][va_idx]
            vc_hh = p25_hh_m["vc_oofs_idx"][lp] if "vc_oofs_idx" in p25_hh_m else p25_hh_m["vc_oofs"][lp][vc_idx]
            va_nh = p25_nh_m["va_oofs_idx"][lp] if "va_oofs_idx" in p25_nh_m else p25_nh_m["va_oofs"][lp][va_idx]
            sm_nh = p25_nh_m["vasm_oofs_idx"][lp] if "vasm_oofs_idx" in p25_nh_m else p25_nh_m["vasm_oofs"][lp][va_idx]
            vc_nh = p25_nh_m["vc_oofs_idx"][lp] if "vc_oofs_idx" in p25_nh_m else p25_nh_m["vc_oofs"][lp][vc_idx]

            bva = (w_hh * va_hh + (1.0 - w_hh) * va_nh).astype(np.float32)
            bsm = (w_hh * sm_hh + (1.0 - w_hh) * sm_nh).astype(np.float32)
            bvc = (w_hh * vc_hh + (1.0 - w_hh) * vc_nh).astype(np.float32)
            bte = (w_hh * p25_hh_m["q4_aligned"][lp] + (1.0 - w_hh) * p25_nh_m["q4_aligned"][lp]).astype(np.float32)

            btag = f"{tag_w}_{lp[0]:.2f}_{lp[1]:.2f}"
            p25_blend_sweeps[tag_w][f"{lp[0]:.2f}_{lp[1]:.2f}"] = {
                "va": round(_mae(y_va_true, bva), 5),
                "vasm": round(_mae(y_va_true, bsm), 5),
                "vc": round(_mae(y_vc_true, bvc), 5),
            }
            blend_oofs_store[f"p25blend::{btag}"] = (bva, bsm, bvc, bte, w_hh, lp)

    # Gate 1A: baseline is kal_v1_repro @ lam=0.25 (exact LB 1.61464)
    # Rank strictly-dual-winning (VA < base_va AND VC < base_vc) candidates by Q4-realistic (0.33*VA + 0.67*VASM) + VC!
    base_va = results["kal_v1_repro"]["unif_sweep"]["0.25"]["va"]
    base_vasm = results["kal_v1_repro"]["unif_sweep"]["0.25"]["vasm"]
    base_vc = results["kal_v1_repro"]["unif_sweep"]["0.25"]["vc"]
    winner_info = {"variant": "kal_v1_repro", "lam": [0.25, 0.25], "alpha_dt": 1.0, "va": base_va, "vasm": base_vasm, "vc": base_vc}
    win_va_arr = saved_arrays["kal_v1_repro_lam25_va"]
    win_vasm_arr = saved_arrays["kal_v1_repro_lam25_vasm"]
    win_vc_arr = saved_arrays["kal_v1_repro_lam25_vc"]
    win_te_arr = saved_arrays["kal_v1_repro_lam25_te"]
    winner_key = "kal_v1_repro_lam25"
    best_obj = (0.33 * base_va + 0.67 * base_vasm) + base_vc

    for vname in ["kal_v1_repro", "kal_v2_nohh", "kal_v2_p25ep", "kal_v2_p25ep_nohh"]:
        st = fitted_models_store[vname]
        for lp in all_lam_pairs:
            sc_va, sc_sm, sc_vc = st["va_maes"][lp], st["vasm_maes"][lp], st["vc_maes"][lp]
            if sc_va <= base_va - 1e-5 and sc_vc <= base_vc - 1e-5 and sc_sm <= base_vasm + 0.002:
                obj = (0.33 * sc_va + 0.67 * sc_sm) + sc_vc
                if obj < best_obj - 1e-6:
                    best_obj = obj
                    winner_info = {"variant": vname, "lam": [lp[0], lp[1]], "alpha_dt": 1.0, "va": sc_va, "vasm": sc_sm, "vc": sc_vc}
                    win_va_arr = st["va_oofs_idx"][lp] if "va_oofs_idx" in st else st["va_oofs"][lp][va_idx].astype(np.float32)
                    win_vasm_arr = st["vasm_oofs_idx"][lp] if "vasm_oofs_idx" in st else st["vasm_oofs"][lp][va_idx].astype(np.float32)
                    win_vc_arr = st["vc_oofs_idx"][lp] if "vc_oofs_idx" in st else st["vc_oofs"][lp][vc_idx].astype(np.float32)
                    win_te_arr = st["q4_aligned"][lp]
                    winner_key = f"{vname}_{lp[0]:.2f}_{lp[1]:.2f}"

    for btag, (bva, bsm, bvc, bte, al, lp) in blend_oofs_store.items():
        sc_va = round(_mae(y_va_true, bva), 5)
        sc_sm = round(_mae(y_va_true, bsm), 5)
        sc_vc = round(_mae(y_vc_true, bvc), 5)
        if sc_va <= base_va - 1e-5 and sc_vc <= base_vc - 1e-5 and sc_sm <= base_vasm + 0.002:
            obj = (0.33 * sc_va + 0.67 * sc_sm) + sc_vc
            if obj < best_obj - 1e-6:
                best_obj = obj
                vlabel = "kal_blend_p25ep" if btag.startswith("p25blend::") else "kal_blend_v1_nohh"
                winner_info = {"variant": vlabel, "lam": [lp[0], lp[1]], "alpha_dt": al, "va": sc_va, "vasm": sc_sm, "vc": sc_vc}
                win_va_arr, win_vasm_arr, win_vc_arr, win_te_arr = bva, bsm, bvc, bte
                winner_key = btag

    saved_arrays["win_va"] = win_va_arr
    saved_arrays["win_vasm"] = win_vasm_arr
    saved_arrays["win_vc"] = win_vc_arr
    saved_arrays["win_te"] = win_te_arr

    te_win = saved_arrays["win_te"]
    assert np.isfinite(te_win).all() and (te_win >= 50.0).all() and (te_win <= 95.0).all()
    q4_stats = {
        "min": round(float(te_win.min()), 4),
        "max": round(float(te_win.max()), 4),
        "mean": round(float(te_win.mean()), 5),
        "q1_66_mean": round(float(te_win[test["household_id"].isin(has_q1_hhs).to_numpy()].mean()), 5),
        "nonq1_134_mean": round(float(te_win[~test["household_id"].isin(has_q1_hhs).to_numpy()].mean()), 5),
    }

    np.savez(out_dir / "kalman_v2_preds.npz", **saved_arrays)
    summary = {
        "variants": results,
        "dt_blend_sweeps": blend_sweeps,
        "p25ep_blend_sweeps": p25_blend_sweeps,
        "gate1a_baseline_kal_v1_lam25": {"va": base_va, "vasm": base_vasm, "vc": base_vc},
        "gate1a_winner": winner_info,
        "winner_key": winner_key,
        "winner_q4_stats": q4_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "kalman_v2_ablation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n" + "=" * 92)
    print(f"[KALMAN V2 DONE] baseline(v1@0.25): VA={base_va:.5f} / VASM={base_vasm:.5f} / VC={base_vc:.5f}")
    print(f"                 winner={winner_info} | q4={q4_stats}")
    print("=" * 92, flush=True)


# ---------------------------------------------------------------------------
# Mode 1B-1: Strictly Symmetric Stage 1 Heating (nohh_pure)
# ---------------------------------------------------------------------------
def run_s1_heat_nohh(args: argparse.Namespace) -> None:
    """Train household_id-free & fingerprint-free Stage 1 heating regressor (76 cols) across VA, VA_SM, Q23, VC, Test."""
    t0 = time.time()
    out_dir = Path(args.work_root) / "p3_work"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    _, _, routed_cols = build_routed_exog_features(train, test)
    # Build exog carefully cleanly via build_routed_exog_features
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    x_tr_sym = make_symmetric_nohh_df(x_tr_exog, routed_cols["heating_energy"], train["household_id"], region_map, True, True)
    x_te_sym = make_symmetric_nohh_df(x_te_exog, routed_cols["heating_energy"], test["household_id"], region_map, True, True)

    dates = pd.to_datetime(train["timestamp"], utc=True)
    months = dates.dt.month
    q1_mask = (dates < "2017-04-01").to_numpy()
    pre_sep_mask = (dates < "2017-09-01").to_numpy()
    sep_mask = (dates >= "2017-09-01").to_numpy()
    n_est = S1_V2_FIXED_CFG["heating_energy"]

    def _fit_pred(fit_idx, eval_dfs: list[pd.DataFrame]) -> list[np.ndarray]:
        y_s = train.loc[fit_idx, "heating_energy"]
        vi = y_s.index[y_s.notna()]
        mdl = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=n_est,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=S1_V2_REG["colsample_bytree"],
            subsample=S1_V2_REG["subsample"],
            subsample_freq=S1_V2_REG["subsample_freq"],
            force_col_wise=True,
            n_jobs=args.n_jobs,
            random_state=42,
            verbosity=-1,
        )
        mdl.fit(x_tr_sym.loc[vi], y_s.loc[vi])
        return [np.maximum(mdl.predict(df), 0.0).astype(np.float32) for df in eval_dfs]

    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vasm_split = build_summer_masked_view_a_folds(train, region_map)

    q1_idx = train.index[q1_mask].to_numpy()
    q23_idx = train.index[~q1_mask].to_numpy()
    q1_pos_map = {int(o): i for i, o in enumerate(q1_idx)}
    q23_pos_map = {int(o): i for i, o in enumerate(q23_idx)}

    # 1. VA Q1 & Test
    va_q1_oof = np.full(len(q1_idx), np.nan, dtype=np.float32)
    te_folds = []
    for f in va_split["folds"]:
        p_val, p_te = _fit_pred(f["fit_idx"], [x_tr_sym.loc[f["val_idx"]], x_te_sym])
        va_q1_oof[[q1_pos_map[int(i)] for i in f["val_idx"]]] = p_val
        te_folds.append(p_te)
    te_mean = np.maximum(np.mean(np.stack(te_folds, axis=0), axis=0), 0.0).astype(np.float32)

    # 2. VA_SM Q1
    vasm_q1_oof = np.full(len(q1_idx), np.nan, dtype=np.float32)
    for f in vasm_split["folds"]:
        [p_val] = _fit_pred(f["fit_idx"], [x_tr_sym.loc[f["val_idx"]]])
        vasm_q1_oof[[q1_pos_map[int(i)] for i in f["val_idx"]]] = p_val

    # 3. VA Q2-Q3 LOMO
    va_q23_oof = np.full(len(q23_idx), np.nan, dtype=np.float32)
    for m in [4, 5, 6, 7, 8, 9]:
        val_m = (months == m).to_numpy()
        fit_m = (~q1_mask) & (~val_m)
        assert not (q1_mask & fit_m).any()
        [p_val] = _fit_pred(train.index[fit_m], [x_tr_sym.loc[val_m]])
        va_q23_oof[[q23_pos_map[int(i)] for i in train.index[val_m]]] = p_val

    # 4. VC LOBO + Sep Blind
    vc_tr_oof = np.full(len(train), np.nan, dtype=np.float32)
    for m1, m2 in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        val_m = months.isin([m1, m2]).to_numpy()
        fit_m = pre_sep_mask & (~val_m)
        [p_val] = _fit_pred(train.index[fit_m], [x_tr_sym.loc[val_m]])
        vc_tr_oof[val_m] = p_val
    [p_sep] = _fit_pred(train.index[pre_sep_mask], [x_tr_sym.loc[sep_mask]])
    vc_tr_oof[sep_mask] = p_sep

    for arr in [va_q1_oof, vasm_q1_oof, va_q23_oof, vc_tr_oof, te_mean]:
        assert np.isfinite(arr).all() and (arr >= 0.0).all()

    y_h = train["heating_energy"].to_numpy(dtype=np.float64)
    mae_va = round(_mae(y_h[q1_idx], va_q1_oof), 5)
    mae_vasm = round(_mae(y_h[q1_idx], vasm_q1_oof), 5)
    mae_vc = round(_mae(y_h[sep_mask], vc_tr_oof[sep_mask]), 5)

    pred_df = pd.DataFrame({t: np.zeros(len(test), dtype=np.float32) for t in TARGETS}, index=test.index)
    pred_df["heating_energy"] = te_mean
    ab = compute_audit_b_detailed(train, test, pred_df, region_map)
    rel_pct = ab["q1_vs_nonq1_30_50f"]["heating_energy"]["pct_diff"]
    js_pct = ab["q1_vs_junsep89_30_50f"]["heating_energy"]["pct_diff"]

    print(
        f"[s1_heat_nohh_pure DONE] cols={x_tr_sym.shape[1]} | VA={mae_va:.5f} | VASM={mae_vasm:.5f} | VC={mae_vc:.5f} | "
        f"AuditB Q1vsNonQ1={rel_pct:+.2f}% | Q1vsJunSep89={js_pct:+.2f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )
    assert abs(rel_pct) < 15.0, f"s1_heat_nohh_pure still asymmetric: {rel_pct:+.2f}%!"

    np.savez(
        out_dir / "s1_heat_nohh_pure.npz",
        q1_idx=q1_idx,
        q23_idx=q23_idx,
        q1_oof=va_q1_oof,
        vasm_q1_oof=vasm_q1_oof,
        q23_oof=va_q23_oof,
        vc_train_oof=vc_tr_oof,
        test_mean=te_mean,
    )
    (out_dir / "s1_heat_nohh_pure.json").write_text(
        json.dumps(
            {"va_mae": mae_va, "vasm_mae": mae_vasm, "vc_mae": mae_vc, "audit_b": ab, "elapsed_sec": round(time.time() - t0, 2)},
            indent=2, ensure_ascii=False,
        )
    )


# ---------------------------------------------------------------------------
# Mode 1B-2: Symmetric Stage 2 Cold-Season Heating & Empirical Bayes Routing
# ---------------------------------------------------------------------------
def _eval_split_taes_custom(
    split_spec: dict,
    target: str,
    x_train_t: pd.DataFrame,
    train: pd.DataFrame,
    n_jobs: int,
    colsample: float,
    x_test_t: pd.DataFrame | None = None,
    linear_tree: bool = False,
    lt_objective: str = "regression_l1",
    lt_lambda: float = 50.0,
    lt_huber_alpha: float = 5.0,
    extra_fit_fn=None,
    dr_clip: tuple[float, float] | None = None,
    test_out_temps: np.ndarray | None = None,
    extra_params: dict | None = None,
    resid_fn=None,
) -> tuple[dict, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Flexible TAES trainer supporting optional per-fold custom features (like leak-free sym_cool_per_deg).

    Optional P2 knobs (same meaning as in ``_eval_split_taes_flexible``): ``dr_clip`` density-ratio
    sample weights, ``extra_params`` for ``set_params``, ``resid_fn`` residual base.
    """
    t0 = time.time()
    max_iter, es_rounds = TAES_CFG[target]
    eval_idx = split_spec["eval_idx"].to_numpy()
    oof = pd.Series(index=eval_idx, dtype=np.float64)
    fold_maes, fold_iters, fold_te_raw = [], [], []
    tr_out_all = train["Outdoor_Temperature"].to_numpy(dtype=np.float64)

    def _new_model(n_est: int):
        m = _make_lgb_regressor(
            n_estimators=n_est, colsample=colsample, n_jobs=n_jobs,
            linear_tree=linear_tree, lt_objective=lt_objective, lt_lambda=lt_lambda,
            lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=lt_huber_alpha,
        )
        if extra_params:
            m.set_params(**extra_params)
        return m

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"].to_numpy(), f["val_idx"].to_numpy()
        y_fit = train.loc[fit_idx, target]
        fi = y_fit.index[y_fit.notna()].to_numpy()
        y_work = train[target]
        base_tr = base_te = None
        if resid_fn is not None:
            base_tr, base_te = resid_fn(fi)
            y_work = train[target] - pd.Series(base_tr, index=train.index)
        sw = None
        if dr_clip is not None:
            assert test_out_temps is not None
            sw = _compute_temp_density_weights(tr_out_all[fi], test_out_temps, dr_clip[0], dr_clip[1])

        x_f = x_train_t.loc[fi]
        x_v = x_train_t.loc[val_idx]
        x_te = x_test_t
        if extra_fit_fn is not None:
            x_f, x_v, x_te = extra_fit_fn(fi, val_idx, x_f, x_v, x_te)

        mdl = _new_model(max_iter)
        if es_rounds > 0:
            y_val_s = train.loc[val_idx, target]
            m_val = y_val_s.notna()
            vi_valid = y_val_s.index[m_val].to_numpy()
            es_fit, es_val, keep = es_policy.es_rows(split_spec, f, fi, vi_valid)
            if keep is None:  # legacy: ES on the scored fold
                x_es_fit, sw_es = x_f, sw
                x_v_es = x_v.loc[es_val] if extra_fit_fn is not None else x_train_t.loc[es_val]
            else:  # inner: ES on a holdout carved from the fit rows (features built from fit rows)
                x_es_fit, x_v_es = x_f.loc[es_fit], x_f.loc[es_val]
                sw_es = None if sw is None else sw[keep]
            mdl.fit(
                x_es_fit, y_work.loc[es_fit], sample_weight=sw_es,
                eval_set=[(x_v_es, y_work.loc[es_val])],
                eval_metric="l1",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            best_iter = int(mdl.best_iteration_ or max_iter)
            if keep is not None:
                mdl = _new_model(best_iter)
                mdl.fit(x_f, y_work.loc[fi], sample_weight=sw)
        else:
            mdl.fit(x_f, y_work.loc[fi], sample_weight=sw)
            best_iter = int(max_iter)

        raw_v = mdl.predict(x_v)
        if base_tr is not None:
            raw_v = raw_v + base_tr[val_idx]
        p_val = _safe_clip_target(raw_v, target)
        oof.loc[val_idx] = p_val
        fold_maes.append(round(float((train.loc[val_idx, target] - p_val).abs().mean()), 5))
        fold_iters.append(best_iter)
        if x_te is not None:
            raw_te = mdl.predict(x_te).astype(np.float64)
            if base_te is not None:
                raw_te = raw_te + base_te
            fold_te_raw.append(raw_te)

    pooled = round(float((train.loc[eval_idx, target] - oof).abs().mean()), 5)
    te_raw = np.mean(np.stack(fold_te_raw, axis=0), axis=0).astype(np.float32) if x_test_t is not None else None
    te_clip = _safe_clip_target(np.mean(np.stack([_safe_clip_target(a, target) for a in fold_te_raw], axis=0), axis=0), target).astype(np.float32) if x_test_t is not None else None
    return {
        "pooled_mae": pooled,
        "fold_maes": fold_maes,
        "fold_iters": fold_iters,
        "iter_mean": round(float(np.mean(fold_iters)), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }, oof.to_numpy(dtype=np.float32), te_clip, te_raw


def run_sym_heat(args: argparse.Namespace) -> None:
    """Train & validate E3_sym cold-season symmetric heating + Empirical Bayes exposure routing."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    out_dir = work_root / "p3_work"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vasm_split = build_summer_masked_view_a_folds(train, region_map)
    vc_split = build_splits(train)["sep_forward"]

    # Load base S1 arrays and symmetric s1_heat_nohh_pure
    s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr = _load_s1_with_nohh(s2_dir, len(train))
    s1h = np.load(out_dir / "s1_heat_nohh_pure.npz")
    q1_idx, q23_idx = s1h["q1_idx"], s1h["q23_idx"]

    def _replace_s1_heat(s1_tr, heat_q1, heat_q23):
        arr = s1_tr.copy()
        arr[q1_idx, 2] = heat_q1
        arr[q23_idx, 2] = heat_q23
        return arr

    s1_va_tr_sym = _replace_s1_heat(s1_va_tr, s1h["q1_oof"], s1h["q23_oof"])
    s1_vasm_tr_sym = _replace_s1_heat(s1_va_tr, s1h["vasm_q1_oof"], s1h["q23_oof"])
    s1_va_te_sym = s1_va_te.copy()
    s1_va_te_sym[:, 2] = s1h["test_mean"]
    s1_vc_tr_sym = s1_vc_tr.copy()
    s1_vc_tr_sym[:, 2] = s1h["vc_train_oof"]

    # Build standard episode views (for with_hh VA_SM) AND symmetric E3_sym episode views
    views_std = _build_all_episode_views(train, test, s2_dir)
    combined = pd.concat([train, test], ignore_index=True)
    test_comb_idx = combined.index[len(train):]

    def _build_ep_split(s1_tr_arr, s1_te_arr):
        comb_s1 = np.vstack([s1_tr_arr, s1_te_arr]) if s1_te_arr is not None else s1_tr_arr
        fr = combined if s1_te_arr is not None else train
        pc = np.concatenate([s1_va_pr[:, 0], s1_va_te_pr[:, 0]]) if s1_te_arr is not None else s1_vc_pr[:, 0]
        ph = np.concatenate([s1_va_pr[:, 1], s1_va_te_pr[:, 1]]) if s1_te_arr is not None else s1_vc_pr[:, 1]
        pr_mat = np.vstack([s1_va_pr, s1_va_te_pr]) if s1_te_arr is not None else s1_vc_pr
        d_df = _compute_s1_v2_derived(comb_s1, pr_mat, fr, heat_prob_col="s1_p_heat_nohh")
        ep_df, _, _ = build_episode_features(fr, comb_s1, pc, ph)
        if s1_te_arr is not None:
            d_tr = d_df.loc[train.index].reset_index(drop=True); d_tr.index = train.index
            d_te = d_df.loc[test_comb_idx].reset_index(drop=True); d_te.index = test.index
            ep_tr = ep_df.loc[train.index].reset_index(drop=True); ep_tr.index = train.index
            ep_te = ep_df.loc[test_comb_idx].reset_index(drop=True); ep_te.index = test.index
            return d_tr, d_te, ep_tr, ep_te
        return d_df, ep_df

    d_va_sym_tr, d_va_sym_te, ep_va_sym_tr, ep_va_sym_te = _build_ep_split(s1_va_tr_sym, s1_va_te_sym)
    d_vasm_sym_tr, _, ep_vasm_sym_tr, _ = _build_ep_split(s1_vasm_tr_sym, s1_va_te_sym)
    d_vc_sym_tr, ep_vc_sym_tr = _build_ep_split(s1_vc_tr_sym, None)

    # Verify E3_sym Audit B symmetry on Test Q4
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    is_q1_te = test["household_id"].isin(q1_hhs).to_numpy()
    band_te = test["Outdoor_Temperature"].between(30.0, 50.0).to_numpy()
    print("[E3_sym Audit B 30-50F Test Q4]:", end=" ")
    for c in ["heat_ep_cum_s1_heat_prev", "heat_ep_mean_s1_heat_prev", "heat_ep_prev_s1_heat"]:
        q1m = float(ep_va_sym_te.loc[band_te & is_q1_te, c].mean())
        nqm = float(ep_va_sym_te.loc[band_te & ~is_q1_te, c].mean())
        print(f"{c}: Q1={q1m:.3f}/NQ1={nqm:.3f} ({(nqm-q1m)/max(q1m,1e-6)*100:+.1f}%)", end=" | ")
    print("", flush=True)

    # Assemble feature matrices
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    exog_h_cols = list(routed_cols["heating_energy"])
    s2_h_cols = get_s2_cols("heating_energy", "daga_clean", use_s1_prob=False, prob_mode="nohh_heat")
    ep_h_cols = E1_COLS + E3_COLS + ["prev_float_steps", "prev_float_cum_drift"]

    # 1. Existing with_hh features (for VA_SM baseline comparison)
    x_whh_tr = pd.concat([x_tr_exog[exog_h_cols], views_std["d_va_tr"][s2_h_cols], views_std["ep_va_tr"][ep_h_cols]], axis=1)
    exog_whh_lt = _select_lt_cols(exog_h_cols, lt_compact=False)
    s2_whh_lt = _select_lt_cols(s2_h_cols, lt_compact=False)
    x_whh_lt_tr = pd.concat([x_tr_exog[exog_whh_lt], views_std["d_va_tr"][s2_whh_lt], views_std["ep_va_tr"][EP_HEAT_LT_COLS]], axis=1)

    # 2. Pure nohh symmetric features
    x_nohh_exog_tr = make_symmetric_nohh_df(x_tr_exog, exog_h_cols, train["household_id"], region_map, True, True)
    x_nohh_exog_te = make_symmetric_nohh_df(x_te_exog, exog_h_cols, test["household_id"], region_map, True, True)
    x_nohh_va_tr = pd.concat([x_nohh_exog_tr, d_va_sym_tr[s2_h_cols], ep_va_sym_tr[ep_h_cols]], axis=1)
    x_nohh_vasm_tr = pd.concat([x_nohh_exog_tr, d_vasm_sym_tr[s2_h_cols], ep_vasm_sym_tr[ep_h_cols]], axis=1)
    x_nohh_va_te = pd.concat([x_nohh_exog_te, d_va_sym_te[s2_h_cols], ep_va_sym_te[ep_h_cols]], axis=1)
    x_nohh_vc_tr = pd.concat([x_nohh_exog_tr, d_vc_sym_tr[s2_h_cols], ep_vc_sym_tr[ep_h_cols]], axis=1)

    # 3. LT Huber symmetric features
    x_nohh_lt_exog_tr = make_symmetric_nohh_df(x_tr_exog, exog_whh_lt, train["household_id"], region_map, True, True)
    x_nohh_lt_exog_te = make_symmetric_nohh_df(x_te_exog, exog_whh_lt, test["household_id"], region_map, True, True)
    x_nohh_lt_va_tr = pd.concat([x_nohh_lt_exog_tr, d_va_sym_tr[s2_whh_lt], ep_va_sym_tr[EP_HEAT_LT_COLS]], axis=1)
    x_nohh_lt_vasm_tr = pd.concat([x_nohh_lt_exog_tr, d_vasm_sym_tr[s2_whh_lt], ep_vasm_sym_tr[EP_HEAT_LT_COLS]], axis=1)
    x_nohh_lt_va_te = pd.concat([x_nohh_lt_exog_te, d_va_sym_te[s2_whh_lt], ep_va_sym_te[EP_HEAT_LT_COLS]], axis=1)
    x_nohh_lt_vc_tr = pd.concat([x_nohh_lt_exog_tr, d_vc_sym_tr[s2_whh_lt], ep_vc_sym_tr[EP_HEAT_LT_COLS]], axis=1)

    va_idx = va_split["eval_idx"].to_numpy()
    vc_idx = vc_split["eval_idx"].to_numpy()
    te_out_temps = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    y_h = train["heating_energy"].to_numpy(dtype=np.float64)
    p_h_va = views_std["s1_va_pr"][va_idx, 1]
    p_h_vc = views_std["s1_vc_pr"][vc_idx, 1]
    p_h_te = views_std["s1_va_te_pr"][:, 1]

    # P2 cold-season variants for the three nohh heating base models (h07, hlt, symcool).
    heat_variant = getattr(args, "heat_variant", "base")
    vkw_l1 = heat_variant_kwargs(heat_variant, list(x_nohh_va_tr.columns) + ["sym_cool_per_deg"], train, test, region_map, te_out_temps, linear_tree=False)
    vkw_lt = heat_variant_kwargs(heat_variant, list(x_nohh_lt_va_tr.columns), train, test, region_map, te_out_temps, linear_tree=True)
    vkw_l1_plain = dict(vkw_l1)
    if "extra_params" in vkw_l1_plain:  # h07 has no sym_cool_per_deg column
        mc = vkw_l1_plain["extra_params"]["monotone_constraints"][:-1]
        vkw_l1_plain["extra_params"] = {**vkw_l1_plain["extra_params"], "monotone_constraints": mc}
    print(f"[P2 heat variant] {heat_variant}: l1={sorted(vkw_l1)} lt={sorted(vkw_lt)}", flush=True)

    # A. Evaluate P2.5 with_hh on VA_SM for exact apples-to-apples baseline
    print("\n--- [1/4] Evaluating existing P2.5 with_hh under VA_SM ---", flush=True)
    _, whh_h07_vasm, _, _ = _eval_split_taes_flexible(vasm_split, "heating_energy", x_whh_tr, train, args.n_jobs, 0.7)
    _, whh_hlt_vasm, _, _ = _eval_split_taes_flexible(
        vasm_split, "heating_energy", x_whh_lt_tr, train, args.n_jobs, 0.7,
        linear_tree=True, lt_objective="huber", lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0,
    )
    h07_p25 = np.load(p25_dir / "p25_heat_ep_col07_oof.npz")
    hlt_p25 = np.load(p25_dir / "p25_heat_ep_lt_huber_oof.npz")
    p25_ch = np.load(p25_dir / "p25_champion_oof.npz")

    whh_raw_va = 0.5 * h07_p25["va_oof"] + 0.5 * hlt_p25["va_oof"]
    whh_raw_vasm = 0.5 * whh_h07_vasm + 0.5 * whh_hlt_vasm
    whh_raw_vc = 0.5 * h07_p25["vc_oof"] + 0.5 * hlt_p25["vc_oof"]
    whh_raw_te = 0.5 * h07_p25["test_preds"] + 0.5 * hlt_p25["test_preds"]
    p25_whh_vasm_gated = np.where(p_h_va >= 0.35, whh_raw_vasm, 0.0).astype(np.float32)
    print(f"  P2.5 with_hh (h07+hlt gate@0.35): VA={_mae(y_h[va_idx], np.where(p_h_va>=0.35, whh_raw_va, 0.0)):.5f} | VA_SM={_mae(y_h[va_idx], p25_whh_vasm_gated):.5f} | VC={_mae(y_h[vc_idx], np.where(p_h_vc>=0.35, whh_raw_vc, 0.0)):.5f}", flush=True)

    # B. Train p3_heat_nohh_pure_col07
    print("\n--- [2/4] Training p3_heat_nohh_pure_col07 ---", flush=True)
    inf_h07_va, h07_va, h07_te, _ = _eval_split_taes_flexible(va_split, "heating_energy", x_nohh_va_tr, train, args.n_jobs, 0.7, x_test_t=x_nohh_va_te, **vkw_l1_plain)
    inf_h07_vasm, h07_vasm, _, _ = _eval_split_taes_flexible(vasm_split, "heating_energy", x_nohh_vasm_tr, train, args.n_jobs, 0.7, **vkw_l1_plain)
    inf_h07_vc, h07_vc, _, _ = _eval_split_taes_flexible(vc_split, "heating_energy", x_nohh_vc_tr, train, args.n_jobs, 0.7, **vkw_l1_plain)
    assert h07_te is not None

    # C. Train p3_heat_nohh_pure_lt_huber
    print("\n--- [3/4] Training p3_heat_nohh_pure_lt_huber ---", flush=True)
    inf_hlt_va, hlt_va, hlt_te, hlt_te_raw = _eval_split_taes_flexible(
        va_split, "heating_energy", x_nohh_lt_va_tr, train, args.n_jobs, 0.7, x_test_t=x_nohh_lt_va_te,
        linear_tree=True, lt_objective="huber", lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0, **vkw_lt,
    )
    inf_hlt_vasm, hlt_vasm, _, _ = _eval_split_taes_flexible(
        vasm_split, "heating_energy", x_nohh_lt_vasm_tr, train, args.n_jobs, 0.7,
        linear_tree=True, lt_objective="huber", lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0, **vkw_lt,
    )
    inf_hlt_vc, hlt_vc, _, _ = _eval_split_taes_flexible(
        vc_split, "heating_energy", x_nohh_lt_vc_tr, train, args.n_jobs, 0.7,
        linear_tree=True, lt_objective="huber", lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0, **vkw_lt,
    )
    assert hlt_te is not None and hlt_te_raw is not None
    lt_q4_stats = _cold_q4_sanity_stats(hlt_te_raw, hlt_te, te_out_temps, temp_thresh=2.0)
    print(f"  LT Huber Q4<2F check: {lt_q4_stats}", flush=True)
    lt_safe = lt_q4_stats["raw_max"] < 65.0

    # D. Controlled ablation: p3_heat_nohh_symcool_col07 (adds warm-season cooling slope)
    print("\n--- [4/4] Training p3_heat_nohh_symcool_col07 (ablation) ---", flush=True)
    def _add_symcool(fi, vi, xf, xv, xte):
        ev_list = [train.loc[fi, "household_id"], train.loc[vi, "household_id"]]
        if xte is not None:
            ev_list.append(test["household_id"])
        vals = compute_sym_cool_per_deg(train, fi, ev_list, temp_thresh=72.0, shrink_m=50.0)
        xf2 = xf.copy(); xf2["sym_cool_per_deg"] = vals[0]
        xv2 = xv.copy(); xv2["sym_cool_per_deg"] = vals[1]
        xte2 = None
        if xte is not None:
            xte2 = xte.copy(); xte2["sym_cool_per_deg"] = vals[2]
        return xf2, xv2, xte2

    inf_sc_va, sc_va, sc_te, _ = _eval_split_taes_custom(va_split, "heating_energy", x_nohh_va_tr, train, args.n_jobs, 0.7, x_test_t=x_nohh_va_te, extra_fit_fn=_add_symcool, **vkw_l1)
    inf_sc_vasm, sc_vasm, _, _ = _eval_split_taes_custom(vasm_split, "heating_energy", x_nohh_vasm_tr, train, args.n_jobs, 0.7, extra_fit_fn=_add_symcool, **vkw_l1)
    inf_sc_vc, sc_vc, _, _ = _eval_split_taes_custom(vc_split, "heating_energy", x_nohh_vc_tr, train, args.n_jobs, 0.7, extra_fit_fn=_add_symcool, **vkw_l1)

    # Choose L1 symmetric base: keep symcool ONLY if strictly beats pure on ALL of VA, VA_SM, VC
    use_symcool = (
        inf_sc_va["pooled_mae"] < inf_h07_va["pooled_mae"] - 1e-4
        and inf_sc_vasm["pooled_mae"] < inf_h07_vasm["pooled_mae"] - 1e-4
        and inf_sc_vc["pooled_mae"] <= inf_h07_vc["pooled_mae"] + 1e-5
    )
    l1_sym_va, l1_sym_vasm, l1_sym_vc, l1_sym_te = (
        (sc_va, sc_vasm, sc_vc, sc_te) if use_symcool else (h07_va, h07_vasm, h07_vc, h07_te)
    )
    print(f"  SymCool vs Pure L1: pure=({inf_h07_va['pooled_mae']:.5f}/{inf_h07_vasm['pooled_mae']:.5f}/{inf_h07_vc['pooled_mae']:.5f}) vs "
          f"symcool=({inf_sc_va['pooled_mae']:.5f}/{inf_sc_vasm['pooled_mae']:.5f}/{inf_sc_vc['pooled_mae']:.5f}) -> use_symcool={use_symcool}", flush=True)

    # P2 cold-tail extrapolation view (fit Outdoor >= 25F, score held-out households' Outdoor < 25F).
    cold_view = None
    if getattr(args, "cold_view", False):
        cold_split = build_cold_tail_split(va_split, train, 25.0)
        cold_idx = cold_split["eval_idx"].to_numpy()
        if use_symcool:
            _, c_l1, _, _ = _eval_split_taes_custom(cold_split, "heating_energy", x_nohh_va_tr, train, args.n_jobs, 0.7, extra_fit_fn=_add_symcool, **vkw_l1)
        else:
            _, c_l1, _, _ = _eval_split_taes_flexible(cold_split, "heating_energy", x_nohh_va_tr, train, args.n_jobs, 0.7, **vkw_l1_plain)
        _, c_lt, _, _ = _eval_split_taes_flexible(
            cold_split, "heating_energy", x_nohh_lt_va_tr, train, args.n_jobs, 0.7,
            linear_tree=True, lt_objective="huber", lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0, **vkw_lt,
        )
        y_c = y_h[cold_idx]
        t_c = train["Outdoor_Temperature"].to_numpy(dtype=np.float64)[cold_idx]

        def _mb(pred: np.ndarray, sub: np.ndarray) -> dict:
            m = np.isfinite(y_c) & sub
            return {"n": int(m.sum()), "mae": round(float(np.abs(pred[m] - y_c[m]).mean()), 5), "bias": round(float((pred[m] - y_c[m]).mean()), 4)}

        all_m = np.ones(len(cold_idx), dtype=bool)
        lt20 = t_c < 20.0
        blend = 0.5 * c_l1 + 0.5 * c_lt
        cold_view = {
            "thresh_f": 25.0, "n_folds": len(cold_split["folds"]),
            "l1": {"lt25": _mb(c_l1, all_m), "lt20": _mb(c_l1, lt20)},
            "lt": {"lt25": _mb(c_lt, all_m), "lt20": _mb(c_lt, lt20)},
            "blend50": {"lt25": _mb(blend, all_m), "lt20": _mb(blend, lt20)},
        }
        print(f"[P2 cold view <25F] {cold_view}", flush=True)

    # Combine pure symmetric blend (L1 + LT_Huber if lt_safe)
    nohh_raw_va = 0.5 * l1_sym_va + 0.5 * hlt_va if lt_safe else l1_sym_va
    nohh_raw_vasm = 0.5 * l1_sym_vasm + 0.5 * hlt_vasm if lt_safe else l1_sym_vasm
    nohh_raw_vc = 0.5 * l1_sym_vc + 0.5 * hlt_vc if lt_safe else l1_sym_vc
    nohh_raw_te = 0.5 * l1_sym_te + 0.5 * hlt_te if lt_safe else l1_sym_te

    # Compute leak-free N_hpos(h) per split (VA fit, VA_SM fit, VC fit, Test Q4 full train)
    def _n_hpos_vec(split_spec, eval_idx_arr) -> np.ndarray:
        out = np.zeros(len(eval_idx_arr), dtype=np.float64)
        pos_map = {int(o): i for i, o in enumerate(eval_idx_arr)}
        h_all = train["household_id"].to_numpy(dtype=np.int32)
        y_pos = (train["heating_energy"].to_numpy(dtype=np.float64) > 0.0) & np.isfinite(y_h)
        for f in split_spec["folds"]:
            fi = f["fit_idx"].to_numpy()
            vi = f["val_idx"].to_numpy()
            cnt = pd.Series(y_pos[fi].astype(int)).groupby(h_all[fi]).sum().to_dict()
            vals = np.array([float(cnt.get(int(h), 0)) for h in h_all[vi]], dtype=np.float64)
            out[[pos_map[int(o)] for o in vi]] = vals
        return out

    n_pos_va = _n_hpos_vec(va_split, va_idx)
    n_pos_vasm = _n_hpos_vec(vasm_split, va_idx)
    n_pos_vc = _n_hpos_vec(vc_split, vc_idx)
    full_cnt = (train["heating_energy"] > 0.0).groupby(train["household_id"]).sum().to_dict()
    n_pos_te = np.array([float(full_cnt.get(int(h), 0)) for h in test["household_id"].to_numpy()], dtype=np.float64)

    # Sweep Empirical Bayes K, flat blend w, and gate thresholds tau
    p25_base_va = p25_ch["va_oof"][:, 2].astype(np.float64)
    p25_base_vc = p25_ch["vc_oof"][:, 2].astype(np.float64)
    p25_base_te = p25_ch["test_preds"][:, 2].astype(np.float64)
    # Note: for VA_SM with_hh, use whh_raw_vasm gated

    sweeps = []
    pred_df_tmp = pd.DataFrame({t: np.zeros(len(test), dtype=np.float32) for t in TARGETS}, index=test.index)
    lt2_m = np.isfinite(te_out_temps) & (te_out_temps < 2.0)

    k_list = [0.0, 50.0, 150.0, 300.0, 600.0, 1500.0, 1e12]
    for tau in [0.30, 0.35, 0.40]:
        for k_eb in k_list:
            w_va = np.where(n_pos_va + k_eb > 0, n_pos_va / np.maximum(n_pos_va + k_eb, 1e-12), 0.0) if k_eb < 1e11 else np.zeros_like(n_pos_va)
            w_vasm = np.where(n_pos_vasm + k_eb > 0, n_pos_vasm / np.maximum(n_pos_vasm + k_eb, 1e-12), 0.0) if k_eb < 1e11 else np.zeros_like(n_pos_vasm)
            w_vc = np.where(n_pos_vc + k_eb > 0, n_pos_vc / np.maximum(n_pos_vc + k_eb, 1e-12), 0.0) if k_eb < 1e11 else np.zeros_like(n_pos_vc)
            w_te = np.where(n_pos_te + k_eb > 0, n_pos_te / np.maximum(n_pos_te + k_eb, 1e-12), 0.0) if k_eb < 1e11 else np.zeros_like(n_pos_te)

            p_va = np.where(p_h_va >= tau, w_va * whh_raw_va + (1.0 - w_va) * nohh_raw_va, 0.0)
            p_vasm = np.where(p_h_va >= tau, w_vasm * whh_raw_vasm + (1.0 - w_vasm) * nohh_raw_vasm, 0.0)
            p_vc = np.where(p_h_vc >= tau, w_vc * whh_raw_vc + (1.0 - w_vc) * nohh_raw_vc, 0.0)
            p_te = np.where(p_h_te >= tau, w_te * whh_raw_te + (1.0 - w_te) * nohh_raw_te, 0.0)

            pred_df_tmp["heating_energy"] = p_te.astype(np.float32)
            ab_row = compute_audit_b_detailed(train, test, pred_df_tmp, region_map)
            row = {
                "name": f"EB_K{'inf' if k_eb >= 1e11 else int(k_eb)}_tau{int(round(tau*100))}",
                "tau": tau,
                "k_eb": "inf" if k_eb >= 1e11 else int(k_eb),
                "va_mae": round(_mae(y_h[va_idx], p_va), 5),
                "vasm_mae": round(_mae(y_h[va_idx], p_vasm), 5),
                "vc_mae": round(_mae(y_h[vc_idx], p_vc), 5),
                "ab_nonq1_pct": ab_row["q1_vs_nonq1_30_50f"]["heating_energy"]["pct_diff"],
                "ab_junsep_pct": ab_row["q1_vs_junsep89_30_50f"]["heating_energy"]["pct_diff"],
                "te_lt2f_mean": round(float(p_te[lt2_m].mean()), 4),
            }
            sweeps.append((row, p_va, p_vasm, p_vc, p_te))

        for w_flat in [0.25, 0.50, 0.75]:
            p_va = np.where(p_h_va >= tau, w_flat * whh_raw_va + (1.0 - w_flat) * nohh_raw_va, 0.0)
            p_vasm = np.where(p_h_va >= tau, w_flat * whh_raw_vasm + (1.0 - w_flat) * nohh_raw_vasm, 0.0)
            p_vc = np.where(p_h_vc >= tau, w_flat * whh_raw_vc + (1.0 - w_flat) * nohh_raw_vc, 0.0)
            p_te = np.where(p_h_te >= tau, w_flat * whh_raw_te + (1.0 - w_flat) * nohh_raw_te, 0.0)

            pred_df_tmp["heating_energy"] = p_te.astype(np.float32)
            ab_row = compute_audit_b_detailed(train, test, pred_df_tmp, region_map)
            row = {
                "name": f"Flat_w{int(w_flat*100)}_tau{int(round(tau*100))}",
                "tau": tau,
                "k_eb": f"flat_{w_flat}",
                "va_mae": round(_mae(y_h[va_idx], p_va), 5),
                "vasm_mae": round(_mae(y_h[va_idx], p_vasm), 5),
                "vc_mae": round(_mae(y_h[vc_idx], p_vc), 5),
                "ab_nonq1_pct": ab_row["q1_vs_nonq1_30_50f"]["heating_energy"]["pct_diff"],
                "ab_junsep_pct": ab_row["q1_vs_junsep89_30_50f"]["heating_energy"]["pct_diff"],
                "te_lt2f_mean": round(float(p_te[lt2_m].mean()), 4),
            }
            sweeps.append((row, p_va, p_vasm, p_vc, p_te))

    # Print sweep summary table
    print("\n=== Gate 1B Heating EB & Blend Sweeps (P2.5 Cham VA=2.08270 / VC=0.08457 / AB=-42.02%) ===", flush=True)
    for row, _, _, _, _ in sweeps:
        print(
            f"  {row['name']:20s} | VA={row['va_mae']:.5f} VASM={row['vasm_mae']:.5f} VC={row['vc_mae']:.5f} | "
            f"AB_NQ1={row['ab_nonq1_pct']:+6.2f}% AB_JS89={row['ab_junsep_pct']:+6.2f}% | <2F={row['te_lt2f_mean']:.3f}",
            flush=True,
        )

    # Gate 1B Selection: prioritize decisive VASM + Audit B [-18%, +5%] while VA <= 2.08270 + 0.002 and VC <= 0.08457 + 0.001
    p25_h_va = LOCKED_P25_VA["heating_energy"]
    p25_h_vc = LOCKED_P25_VC_DIRECT["heating_energy"]
    eligible = [
        item for item in sweeps
        if item[0]["va_mae"] <= p25_h_va + 0.0020
        and item[0]["vc_mae"] <= p25_h_vc + 0.0010
        and (-18.0 <= item[0]["ab_nonq1_pct"] <= 5.0)
    ]
    if not eligible:
        # Relax AB bound to <= -25% if none met -18%
        eligible = [
            item for item in sweeps
            if item[0]["va_mae"] <= p25_h_va + 0.0050 and item[0]["vc_mae"] <= p25_h_vc + 0.0015 and item[0]["ab_nonq1_pct"] >= -25.0
        ]
    if not eligible:
        best_item = min(sweeps, key=lambda x: x[0]["vasm_mae"] + x[0]["va_mae"])
    else:
        # Rank by lowest (0.7 * vasm_mae + 0.3 * va_mae + 0.002 * abs(ab_nonq1_pct))
        best_item = min(eligible, key=lambda x: 0.7 * x[0]["vasm_mae"] + 0.3 * x[0]["va_mae"] + 0.0005 * abs(x[0]["ab_nonq1_pct"]))

    win_row, win_va, win_vasm, win_vc, win_te = best_item
    # Also check whether blending 50/50 with P2.5 rollout if dual improves VA & VC cleanly
    print(f"\n[Gate 1B WINNER] {win_row}", flush=True)

    np.savez(
        out_dir / "sym_heat_oof.npz",
        va_idx=va_idx,
        vc_idx=vc_idx,
        p25_whh_vasm=p25_whh_vasm_gated,
        nohh_h07_va=h07_va, nohh_h07_vasm=h07_vasm, nohh_h07_vc=h07_vc, nohh_h07_te=h07_te,
        nohh_hlt_va=hlt_va, nohh_hlt_vasm=hlt_vasm, nohh_hlt_vc=hlt_vc, nohh_hlt_te=hlt_te,
        nohh_sc_va=sc_va, nohh_sc_vasm=sc_vasm, nohh_sc_vc=sc_vc, nohh_sc_te=sc_te,
        win_va=win_va.astype(np.float32),
        win_vasm=win_vasm.astype(np.float32),
        win_vc=win_vc.astype(np.float32),
        win_te=win_te.astype(np.float32),
    )
    summary = {
        "base_models": {
            "p25_whh": {"vasm": round(_mae(y_h[va_idx], p25_whh_vasm_gated), 5)},
            "nohh_h07": {"va": inf_h07_va, "vasm": inf_h07_vasm, "vc": inf_h07_vc},
            "nohh_hlt": {"va": inf_hlt_va, "vasm": inf_hlt_vasm, "vc": inf_hlt_vc, "lt_q4_stats": lt_q4_stats, "lt_safe": lt_safe},
            "nohh_symcool": {"va": inf_sc_va, "vasm": inf_sc_vasm, "vc": inf_sc_vc, "selected": use_symcool},
        },
        "sweeps": [item[0] for item in sweeps],
        "gate1b_winner": win_row,
        "heat_variant": heat_variant,
        "cold_view": cold_view,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "sym_heat_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[sym_heat DONE] saved {out_dir / 'sym_heat_oof.npz'} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Mode 2A: Refresh Downstream Fan with Symmetric Heat & Kalman Backbone
# ---------------------------------------------------------------------------
def _build_fan_phys_p3(
    train: pd.DataFrame,
    test: pd.DataFrame,
    va_hat_ch: np.ndarray,
    vasm_hat_ch: np.ndarray,
    vc_hat_ch: np.ndarray,
    te_hat_ch: np.ndarray,
    vasm_split: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly leak-free fan_phys for VA, VA_SM, VC, and Test Q4."""
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    months = dates_tr.dt.month.to_numpy(dtype=np.int32)
    q1_mask = (dates_tr < "2017-04-01").to_numpy()
    pre_sep_mask = (dates_tr < "2017-09-01").to_numpy()
    sep_mask = (dates_tr >= "2017-09-01").to_numpy()

    m_tr = _prepare_meta(train)
    m_te = _prepare_meta(test)

    # 1. View A
    fp_va = np.full(len(train), np.nan, dtype=np.float32)
    params_q23 = _fit_fan_params_ext(train.loc[~q1_mask], m_tr.loc[~q1_mask], use_hr4=False)
    fp_va[q1_mask] = _apply_fan_physics_ext(m_tr.loc[q1_mask], va_hat_ch[q1_mask, 0], va_hat_ch[q1_mask, 1], params_q23, False, 1.0)
    for m in [4, 5, 6, 7, 8, 9]:
        val_m = months == m
        fit_m = (~q1_mask) & (months != m)
        p_m = _fit_fan_params_ext(train.loc[fit_m], m_tr.loc[fit_m], use_hr4=False)
        fp_va[val_m] = _apply_fan_physics_ext(m_tr.loc[val_m], va_hat_ch[val_m, 0], va_hat_ch[val_m, 1], p_m, False, 1.0)

    # 2. VA_SM: params for val_idx exclude val_hh Jan-May cleanly (uses ~q1_mask with fold fit_idx!)
    fp_vasm = fp_va.copy()
    for f in vasm_split["folds"]:
        fi = f["fit_idx"].to_numpy()
        vi = f["val_idx"].to_numpy()
        fit_q23 = fi[~q1_mask[fi]]
        p_f = _fit_fan_params_ext(train.loc[fit_q23], m_tr.loc[fit_q23], use_hr4=False)
        fp_vasm[vi] = _apply_fan_physics_ext(m_tr.loc[vi], vasm_hat_ch[vi, 0], vasm_hat_ch[vi, 1], p_f, False, 1.0)

    # 3. VC
    fp_vc = np.full(len(train), np.nan, dtype=np.float32)
    params_pre = _fit_fan_params_ext(train.loc[pre_sep_mask], m_tr.loc[pre_sep_mask], use_hr4=False)
    fp_vc[sep_mask] = _apply_fan_physics_ext(m_tr.loc[sep_mask], vc_hat_ch[sep_mask, 0], vc_hat_ch[sep_mask, 1], params_pre, False, 1.0)
    for m1, m2 in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        val_m = np.isin(months, [m1, m2])
        fit_m = pre_sep_mask & (~val_m)
        p_b = _fit_fan_params_ext(train.loc[fit_m], m_tr.loc[fit_m], use_hr4=False)
        fp_vc[val_m] = _apply_fan_physics_ext(m_tr.loc[val_m], vc_hat_ch[val_m, 0], vc_hat_ch[val_m, 1], p_b, False, 1.0)

    # 4. Test Q4
    params_full = _fit_fan_params_ext(train, m_tr, use_hr4=False)
    fp_te = _apply_fan_physics_ext(m_te, te_hat_ch[:, 0], te_hat_ch[:, 1], params_full, False, 1.0)

    for arr in [fp_va, fp_vasm, fp_vc, fp_te]:
        assert np.isfinite(arr).all() and (arr >= 0.0).all() and (arr <= 30.0).all()
    return fp_va, fp_vasm, fp_vc, fp_te


def run_refresh_fan(args: argparse.Namespace) -> None:
    """Re-train Stage 3 fan_energy using Wave 1A Kalman indoor + Wave 1B symmetric heating."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    p3_dir = work_root / "p3_work"

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vasm_split = build_summer_masked_view_a_folds(train, region_map)
    vc_split = build_splits(train)["sep_forward"]

    # Load upstream arrays
    p25 = np.load(p25_dir / "p25_champion_oof.npz")
    r_fl = np.load(p25_dir / "rollout_float_cont_ep_reset.npz")
    kal = np.load(p3_dir / "kalman_v2_preds.npz")
    symh = np.load(p3_dir / "sym_heat_oof.npz")
    s1h = np.load(p3_dir / "s1_heat_nohh_pure.npz")

    va1 = np.load(s2_dir / "s1_calib_v2_va_q1.npz")
    va23 = np.load(s2_dir / "s1_calib_v2_va_q23.npz")
    vc1 = np.load(s2_dir / "s1_calib_v2_vc.npz")
    nh1 = np.load(s2_dir / "s1_heat_prob_nohh_va_q1.npz")
    nh23 = np.load(s2_dir / "s1_heat_prob_nohh_va_q23.npz")
    nhvc = np.load(s2_dir / "s1_heat_prob_nohh_vc.npz")

    va_idx = p25["va_idx"]
    q23_idx = va23["q23_idx"]
    vc_idx = p25["vc_idx"]
    n_tr = len(train)

    # Assemble VA, VA_SM, VC, Test upstream (indoor=Kalman v2 winner, cool=P2.5, heat=SymHeat winner)
    up_va = np.full((n_tr, 3), np.nan, dtype=np.float32)
    up_va[va_idx, 0] = kal["win_va"]
    up_va[va_idx, 1] = p25["va_oof"][:, 1]
    up_va[va_idx, 2] = symh["win_va"]
    up_va[q23_idx, 0] = va23["q23_oof"][:, 0]
    up_va[q23_idx, 1] = np.where(va23["q23_prob"][:, 0] >= 0.40, va23["q23_oof"][:, 1], 0.0)
    up_va[q23_idx, 2] = np.where(nh23["q23_prob_nohh"] >= 0.35, s1h["q23_oof"], 0.0)

    up_vasm = up_va.copy()
    up_vasm[va_idx, 0] = kal["win_vasm"]
    up_vasm[va_idx, 2] = symh["win_vasm"]

    up_vc = np.full((n_tr, 3), np.nan, dtype=np.float32)
    up_vc[:, 0] = vc1["train_oof"][:, 0]
    up_vc[:, 1] = np.where(vc1["train_prob"][:, 0] >= 0.40, vc1["train_oof"][:, 1], 0.0)
    up_vc[:, 2] = np.where(nhvc["train_prob_nohh"] >= 0.35, s1h["vc_train_oof"], 0.0)
    up_vc[vc_idx, 0] = kal["win_vc"]
    up_vc[vc_idx, 1] = p25["vc_oof"][:, 1]
    up_vc[vc_idx, 2] = symh["win_vc"]

    up_te = np.column_stack([kal["win_te"], p25["test_preds"][:, 1], symh["win_te"]]).astype(np.float32)

    pr_va = np.full((n_tr, 2), np.nan, dtype=np.float32)
    pr_va[va_idx, 0] = va1["q1_prob"][:, 0]; pr_va[va_idx, 1] = nh1["q1_prob_nohh"]
    pr_va[q23_idx, 0] = va23["q23_prob"][:, 0]; pr_va[q23_idx, 1] = nh23["q23_prob_nohh"]
    pr_vc = np.column_stack([vc1["train_prob"][:, 0], nhvc["train_prob_nohh"]]).astype(np.float32)
    pr_te = np.column_stack([va1["test_prob_mean"][:, 0], nh1["test_prob_nohh_mean"]]).astype(np.float32)

    fp_va, fp_vasm, fp_vc, fp_te = _build_fan_phys_p3(
        train, test, up_va[:, 1:3], up_vasm[:, 1:3], up_vc[:, 1:3], up_te[:, 1:3], vasm_split
    )

    combined = pd.concat([train, test], ignore_index=True)
    x_base_comb, base_cols = build_v2_nodoy_base(combined)
    test_comb_idx = combined.index[n_tr:]

    d_va_c = _build_s3_derived(np.vstack([up_va, up_te]), np.vstack([pr_va, pr_te]), np.concatenate([fp_va, fp_te]), combined)
    d_vasm_tr = _build_s3_derived(up_vasm, pr_va, fp_vasm, train)
    d_vc_tr = _build_s3_derived(up_vc, pr_vc, fp_vc, train)

    s3_wp_cols = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS) + list(PHYS_S3_COLS)
    s3_np_cols = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS)

    def _mats(cols):
        xa = pd.concat([x_base_comb.loc[train.index, base_cols], d_va_c.loc[train.index, cols]], axis=1)
        xsm = pd.concat([x_base_comb.loc[train.index, base_cols], d_vasm_tr[cols]], axis=1)
        xt = pd.concat([x_base_comb.loc[test_comb_idx, base_cols].reset_index(drop=True).set_axis(test.index), d_va_c.loc[test_comb_idx, cols].reset_index(drop=True).set_axis(test.index)], axis=1)
        xc = pd.concat([x_base_comb.loc[train.index, base_cols], d_vc_tr[cols]], axis=1)
        return xa, xsm, xt, xc

    x_va_wp, x_sm_wp, x_te_wp, x_vc_wp = _mats(s3_wp_cols)
    x_va_np, x_sm_np, x_te_np, x_vc_np = _mats(s3_np_cols)

    y_fan = train["fan_energy"].to_numpy(dtype=np.float64)
    print("\n=== [Wave 2: Refresh Stage 3 Fan with SymHeat + Kalman] ===", flush=True)
    print(f"  Zero-train fan_phys MAE: VA={_mae(y_fan[va_idx], fp_va[va_idx]):.5f} | VA_SM={_mae(y_fan[va_idx], fp_vasm[va_idx]):.5f} | VC={_mae(y_fan[vc_idx], fp_vc[vc_idx]):.5f}", flush=True)

    r_va_inf, r_va_oof, r_te = _eval_stage3_split(va_split, x_va_wp, y_fan, fp_va, x_te_wp, fp_te, "residual", 0.7, 0.03, 2000, 100, args.n_jobs)
    r_sm_inf, r_sm_oof, _ = _eval_stage3_split(vasm_split, x_sm_wp, y_fan, fp_vasm, None, None, "residual", 0.7, 0.03, 2000, 100, args.n_jobs)
    r_vc_inf, r_vc_oof, _ = _eval_stage3_split(vc_split, x_vc_wp, y_fan, fp_vc, None, None, "residual", 0.7, 0.03, 2000, 100, args.n_jobs)

    d_va_inf, d_va_oof, d_te = _eval_stage3_split(va_split, x_va_np, y_fan, fp_va, x_te_np, None, "direct", 0.8, 0.03, 2000, 100, args.n_jobs)
    d_sm_inf, d_sm_oof, _ = _eval_stage3_split(vasm_split, x_sm_np, y_fan, fp_vasm, None, None, "direct", 0.8, 0.03, 2000, 100, args.n_jobs)
    d_vc_inf, d_vc_oof, _ = _eval_stage3_split(vc_split, x_vc_np, y_fan, fp_vc, None, None, "direct", 0.8, 0.03, 2000, 100, args.n_jobs)
    assert r_te is not None and d_te is not None

    cls_va_vc = _fit_boundary_classifiers(va_split, vc_split, x_va_wp, x_te_wp, x_vc_wp, y_fan, 0.8, args.n_jobs)
    cls_sm = _fit_boundary_classifiers(vasm_split, vc_split, x_sm_wp, None, x_vc_wp, y_fan, 0.8, args.n_jobs)

    def _gate_tick(raw_arr, ppos, psat):
        g = np.where(ppos < 0.20, 0.0, np.where(psat >= 0.65, 30.0, raw_arr))
        return np.clip(np.round(g * 4.0) / 4.0, 0.0, 30.0)

    f_s3_va = _gate_tick(0.7 * r_va_oof + 0.3 * d_va_oof, cls_va_vc["p_pos_va"], cls_va_vc["p_sat30_va"])
    f_s3_sm = _gate_tick(0.7 * r_sm_oof + 0.3 * d_sm_oof, cls_sm["p_pos_va"], cls_sm["p_sat30_va"])
    f_s3_vc = _gate_tick(0.7 * r_vc_oof + 0.3 * d_vc_oof, cls_va_vc["p_pos_vc"], cls_va_vc["p_sat30_vc"])
    f_s3_te = _gate_tick(0.7 * r_te + 0.3 * d_te, cls_va_vc["p_pos_te"], cls_va_vc["p_sat30_te"])

    # Also test mixing 50/50 with P2.5 rollout_float_cont d25_e70 (note S3 ref uses p25 fan)
    roll_f_va = r_fl["d25_e70_va"][:, 3].astype(np.float64)
    roll_f_vc = r_fl["d25_e70_vc"][:, 3].astype(np.float64)
    roll_f_te = r_fl["d25_e70_te"][:, 3].astype(np.float64)

    def _mix_tick(w_s3: float):
        return (
            np.clip(np.round((w_s3 * f_s3_va + (1.0 - w_s3) * roll_f_va) * 4.0) / 4.0, 0.0, 30.0),
            np.clip(np.round((w_s3 * f_s3_sm + (1.0 - w_s3) * roll_f_va) * 4.0) / 4.0, 0.0, 30.0),
            np.clip(np.round((w_s3 * f_s3_vc + (1.0 - w_s3) * roll_f_vc) * 4.0) / 4.0, 0.0, 30.0),
            np.clip(np.round((w_s3 * f_s3_te + (1.0 - w_s3) * roll_f_te) * 4.0) / 4.0, 0.0, 30.0),
        )

    cands = {
        "p25_fan_champ": (p25["va_oof"][:, 3], p25["va_oof"][:, 3], p25["vc_oof"][:, 3], p25["test_preds"][:, 3]),
        "p3_s3_only": (f_s3_va, f_s3_sm, f_s3_vc, f_s3_te),
        "p3_mix30_roll": _mix_tick(0.30),
        "p3_mix50_roll": _mix_tick(0.50),
        "p3_mix70_roll": _mix_tick(0.70),
    }
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    cand_logs = {}
    pred_df_tmp = pd.DataFrame({t: np.zeros(len(test), dtype=np.float32) for t in TARGETS}, index=test.index)
    for cname, (c_va, c_sm, c_vc, c_te) in cands.items():
        pred_df_tmp["fan_energy"] = c_te.astype(np.float32)
        ab_c = compute_audit_b_detailed(train, test, pred_df_tmp, region_map)
        cand_logs[cname] = {
            "va": round(_mae(y_fan[va_idx], c_va), 5),
            "vasm": round(_mae(y_fan[va_idx], c_sm), 5),
            "vc": round(_mae(y_fan[vc_idx], c_vc), 5),
            "ab_nonq1_pct": ab_c["q1_vs_nonq1_30_50f"]["fan_energy"]["pct_diff"],
            "ab_junsep_pct": ab_c["q1_vs_junsep89_30_50f"]["fan_energy"]["pct_diff"],
        }
        print(f"  [Fan Cand {cname:15s}] {cand_logs[cname]}", flush=True)

    base_va_f, base_vc_f = cand_logs["p25_fan_champ"]["va"], cand_logs["p25_fan_champ"]["vc"]
    win_name = "p25_fan_champ"
    for cname in ["p3_s3_only", "p3_mix30_roll", "p3_mix50_roll", "p3_mix70_roll"]:
        lc = cand_logs[cname]
        if lc["va"] <= base_va_f + 1e-5 and lc["vc"] <= base_vc_f + 1e-5 and (lc["va"] + lc["vc"] < cand_logs[win_name]["va"] + cand_logs[win_name]["vc"]):
            win_name = cname

    w_va, w_sm, w_vc, w_te = cands[win_name]
    np.savez(
        p3_dir / "refresh_fan_oof.npz",
        va_idx=va_idx, vc_idx=vc_idx,
        resid_va=r_va_oof, resid_sm=r_sm_oof, resid_vc=r_vc_oof, resid_te=r_te,
        direct_va=d_va_oof, direct_sm=d_sm_oof, direct_vc=d_vc_oof, direct_te=d_te,
        fp_va=fp_va[va_idx], fp_vasm=fp_vasm[va_idx], fp_vc=fp_vc[vc_idx], fp_te=fp_te,
        fp_va_full=fp_va, fp_vasm_full=fp_vasm, fp_vc_full=fp_vc,
        p3_s3_va=f_s3_va.astype(np.float32), p3_s3_sm=f_s3_sm.astype(np.float32), p3_s3_vc=f_s3_vc.astype(np.float32), p3_s3_te=f_s3_te.astype(np.float32),
        win_va=w_va.astype(np.float32), win_vasm=w_sm.astype(np.float32), win_vc=w_vc.astype(np.float32), win_te=w_te.astype(np.float32),
        **cls_va_vc,
        p_pos_sm=cls_sm["p_pos_va"], p_sat30_sm=cls_sm["p_sat30_va"],
    )
    (p3_dir / "refresh_fan_summary.json").write_text(
        json.dumps(
            {
                "zero_train_phys_mae": {"va": round(_mae(y_fan[va_idx], fp_va[va_idx]), 5), "vasm": round(_mae(y_fan[va_idx], fp_vasm[va_idx]), 5), "vc": round(_mae(y_fan[vc_idx], fp_vc[vc_idx]), 5)},
                "resid": {"va": r_va_inf, "vasm": r_sm_inf, "vc": r_vc_inf},
                "direct": {"va": d_va_inf, "vasm": d_sm_inf, "vc": d_vc_inf},
                "candidates": cand_logs,
                "gate2_winner": win_name,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2, ensure_ascii=False,
        )
    )
    print(f"[DONE refresh_fan] winner={win_name} ({cand_logs[win_name]}) in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Mode 2B: Build Kalman-Backbone Committee & Per-Row Uncertainty
# ---------------------------------------------------------------------------
def run_build_teacher(args: argparse.Namespace) -> None:
    """Assemble Wave 1-2 Kalman-Backbone Teacher labels and multi-structure LightGBM committee std."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    p3_dir = work_root / "p3_work"

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)

    p25 = np.load(p25_dir / "p25_champion_oof.npz")
    va_idx, vc_idx = p25["va_idx"], p25["vc_idx"]
    y_va = train.loc[va_idx, TARGETS].to_numpy(dtype=np.float64)
    y_vc = train.loc[vc_idx, TARGETS].to_numpy(dtype=np.float64)

    kal = np.load(p3_dir / "kalman_v2_preds.npz")
    symh = np.load(p3_dir / "sym_heat_oof.npz")
    rfan = np.load(p3_dir / "refresh_fan_oof.npz")

    # Individual committee members
    in1 = np.load(p25_dir / "p25_in_ep_col08_oof.npz")
    in2 = np.load(p25_dir / "p25_in_ep_dr_med_oof.npz")
    r_hard = np.load(p25_dir / "rollout_hard_ep_reset.npz")
    c1 = np.load(p25_dir / "p25_cool_ep_col08_oof.npz")
    c2 = np.load(p25_dir / "p25_cool_ep_col07_oof.npz")
    s2c = np.load(s2_dir / "s2_cool_col08_prob_hurdle_oof.npz")
    h_p25_07 = np.load(p25_dir / "p25_heat_ep_col07_oof.npz")
    h_p25_lt = np.load(p25_dir / "p25_heat_ep_lt_huber_oof.npz")
    r_flt = np.load(p25_dir / "rollout_float_cont_ep_reset.npz")

    va1 = np.load(s2_dir / "s1_calib_v2_va_q1.npz")
    vc1 = np.load(s2_dir / "s1_calib_v2_vc.npz")
    nh1 = np.load(s2_dir / "s1_heat_prob_nohh_va_q1.npz")
    nhvc = np.load(s2_dir / "s1_heat_prob_nohh_vc.npz")
    p_c_va, p_c_vc, p_c_te = va1["q1_prob"][:, 0], vc1["train_prob"][vc_idx, 0], va1["test_prob_mean"][:, 0]
    p_h_va, p_h_vc, p_h_te = nh1["q1_prob_nohh"], nhvc["train_prob_nohh"][vc_idx], nh1["test_prob_nohh_mean"]

    def _stk_std(arrs: list[np.ndarray]) -> np.ndarray:
        return np.std(np.stack([a.astype(np.float64) for a in arrs], axis=0), axis=0).astype(np.float32)

    # Committee uncertainty per target across (va, vasm, vc, te)
    std_in_va = _stk_std([in1["va_oof"], in2["va_oof"], r_hard["d45_e80_va"][:, 0], kal["kal_v1_repro_lam25_va"], kal["kal_v2_nohh_lam25_va"], kal["kal_v2_p25ep_lam25_va"]])
    std_in_vc = _stk_std([in1["vc_oof"], in2["vc_oof"], r_hard["d45_e80_vc"][:, 0], kal["kal_v1_repro_lam25_vc"], kal["kal_v2_nohh_lam25_vc"], kal["kal_v2_p25ep_lam25_vc"]])
    std_in_te = _stk_std([in1["test_preds"], in2["test_preds"], r_hard["d45_e80_te"][:, 0], kal["kal_v1_repro_lam25_te"], kal["kal_v2_nohh_lam25_te"], kal["kal_v2_p25ep_lam25_te"]])
    std_in_sm = _stk_std([kal["kal_v1_repro_lam25_vasm"], kal["kal_v2_nohh_lam25_vasm"], kal["kal_v2_p25ep_lam25_vasm"], in1["va_oof"]])

    std_c_va = _stk_std([np.where(p_c_va>=0.40, c1["va_oof"], 0.0), np.where(p_c_va>=0.40, c2["va_oof"], 0.0), s2c["va_oof"][:, 1], r_hard["d25_e70_va"][:, 1]])
    std_c_vc = _stk_std([np.where(p_c_vc>=0.40, c1["vc_oof"], 0.0), np.where(p_c_vc>=0.40, c2["vc_oof"], 0.0), s2c["vc_oof"][:, 1], r_hard["d25_e70_vc"][:, 1]])
    std_c_te = _stk_std([np.where(p_c_te>=0.40, c1["test_preds"], 0.0), np.where(p_c_te>=0.40, c2["test_preds"], 0.0), s2c["test_preds"][:, 1], r_hard["d25_e70_te"][:, 1]])
    std_c_sm = std_c_va

    h_g = lambda arr, p: np.where(p >= 0.35, arr, 0.0)
    std_h_va = _stk_std([h_g(symh["nohh_h07_va"], p_h_va), h_g(symh["nohh_hlt_va"], p_h_va), h_g(h_p25_07["va_oof"], p_h_va), h_g(h_p25_lt["va_oof"], p_h_va), r_hard["d70_e88_va"][:, 2]])
    std_h_sm = _stk_std([h_g(symh["nohh_h07_vasm"], p_h_va), h_g(symh["nohh_hlt_vasm"], p_h_va), h_g(symh["nohh_sc_vasm"], p_h_va), symh["p25_whh_vasm"]])
    std_h_vc = _stk_std([h_g(symh["nohh_h07_vc"], p_h_vc), h_g(symh["nohh_hlt_vc"], p_h_vc), h_g(h_p25_07["vc_oof"], p_h_vc), h_g(h_p25_lt["vc_oof"], p_h_vc), r_hard["d70_e88_vc"][:, 2]])
    std_h_te = _stk_std([h_g(symh["nohh_h07_te"], p_h_te), h_g(symh["nohh_hlt_te"], p_h_te), h_g(h_p25_07["test_preds"], p_h_te), h_g(h_p25_lt["test_preds"], p_h_te), r_hard["d70_e88_te"][:, 2]])

    std_f_va = _stk_std([rfan["resid_va"], rfan["direct_va"], rfan["fp_va"], r_flt["d25_e70_va"][:, 3]])
    std_f_sm = _stk_std([rfan["resid_sm"], rfan["direct_sm"], rfan["fp_vasm"], r_flt["d25_e70_va"][:, 3]])
    std_f_vc = _stk_std([rfan["resid_vc"], rfan["direct_vc"], rfan["fp_vc"], r_flt["d25_e70_vc"][:, 3]])
    std_f_te = _stk_std([rfan["resid_te"], rfan["direct_te"], rfan["fp_te"], r_flt["d25_e70_te"][:, 3]])

    va_t = np.column_stack([kal["win_va"], p25["va_oof"][:, 1], symh["win_va"], rfan["win_va"]]).astype(np.float32)
    vasm_t = np.column_stack([kal["win_vasm"], p25["va_oof"][:, 1], symh["win_vasm"], rfan["win_vasm"]]).astype(np.float32)
    vc_t = np.column_stack([kal["win_vc"], p25["vc_oof"][:, 1], symh["win_vc"], rfan["win_vc"]]).astype(np.float32)
    te_t = np.column_stack([kal["win_te"], p25["test_preds"][:, 1], symh["win_te"], rfan["win_te"]]).astype(np.float32)

    va_std = np.column_stack([std_in_va, std_c_va, std_h_va, std_f_va]).astype(np.float32)
    vasm_std = np.column_stack([std_in_sm, std_c_sm, std_h_sm, std_f_sm]).astype(np.float32)
    vc_std = np.column_stack([std_in_vc, std_c_vc, std_h_vc, std_f_vc]).astype(np.float32)
    te_std = np.column_stack([std_in_te, std_c_te, std_h_te, std_f_te]).astype(np.float32)

    va_sc = {t: round(_mae(y_va[:, i], va_t[:, i]), 5) for i, t in enumerate(TARGETS)}
    vasm_sc = {t: round(_mae(y_va[:, i], vasm_t[:, i]), 5) for i, t in enumerate(TARGETS)}
    vc_sc = {t: round(_mae(y_vc[:, i], vc_t[:, i]), 5) for i, t in enumerate(TARGETS)}
    for sc in [va_sc, vasm_sc, vc_sc]:
        sc["weighted_mae"] = round(sum(sc[t] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)

    te_df = pd.DataFrame(te_t, index=test.index, columns=TARGETS)
    ab = compute_audit_b_detailed(train, test, te_df, region_map)

    np.savez(
        p3_dir / "teacher_committee.npz",
        va_idx=va_idx, vc_idx=vc_idx,
        va_teacher=va_t, vasm_teacher=vasm_t, vc_teacher=vc_t, te_teacher=te_t,
        va_std=va_std, vasm_std=vasm_std, vc_std=vc_std, te_std=te_std,
    )
    summary = {
        "view_a_teacher": va_sc,
        "vasm_teacher": vasm_sc,
        "view_c_teacher": vc_sc,
        "std_medians_q4": {t: round(float(np.median(te_std[:, i])), 4) for i, t in enumerate(TARGETS)},
        "audit_b": ab,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (p3_dir / "teacher_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n" + "=" * 92)
    print(f"[P3 WAVE 1-2 TEACHER ASSEMBLED] VA={va_sc['weighted_mae']:.5f} {va_sc}")
    print(f"                               VASM={vasm_sc['weighted_mae']:.5f} | VC={vc_sc['weighted_mae']:.5f}")
    print(f"                               AuditB Q1vsNonQ1 30-50F={ab['q1_vs_nonq1_30_50f']}")
    print("=" * 92, flush=True)


# ---------------------------------------------------------------------------
# Mode 3: Leak-Free Masked Curriculum Pseudo-Labeling Validation Gate
# ---------------------------------------------------------------------------
def _curriculum_weights(std_vec: np.ndarray, mode: str) -> np.ndarray:
    """Compute pseudo-label sample weights according to curriculum schedule C1..C4."""
    med = max(float(np.median(std_vec)), 1e-6)
    if mode == "C1_hi60_w20":
        thr = float(np.quantile(std_vec, 0.60))
        return np.where(std_vec <= thr, 0.20, 0.0).astype(np.float32)
    if mode == "C2_hi60_w35":
        thr = float(np.quantile(std_vec, 0.60))
        return np.where(std_vec <= thr, 0.35, 0.0).astype(np.float32)
    if mode == "C3_inv_w30":
        return (0.30 / (1.0 + std_vec / med)).astype(np.float32)
    if mode == "C4_inv_w50":
        return (0.50 / (1.0 + std_vec / med)).astype(np.float32)
    raise ValueError(f"Unknown curriculum schedule: {mode}")


def _calibrated_iters(work_root: Path, target: str) -> dict[str, int]:
    """Read honest fixed tree budgets calibrated from Wave 1/P2.5 TAES means (zero val ES leakage)."""
    p25_dir = work_root / "p25_work"
    p3_dir = work_root / "p3_work"
    if target == "indoor_temperature":
        d1 = json.loads((p25_dir / "p25_in_ep_col08.json").read_text())
        d2 = json.loads((p25_dir / "p25_in_ep_dr_med.json").read_text())
        return {
            "c07_va": int(round(d1["view_a"]["iter_mean"])),
            "c07_vc": int(round(d1["view_c"]["iter_mean"])),
            "dr_va": int(round(d2["view_a"]["iter_mean"])),
            "dr_vc": min(int(round(d2["view_c"]["iter_mean"])), 1400),
        }
    if target == "cooling_energy":
        return {"va": 400, "vc": 400}
    if target == "heating_energy":
        d1 = json.loads((p25_dir / "p25_heat_ep_col07.json").read_text())
        d2 = json.loads((p25_dir / "p25_heat_ep_lt_huber.json").read_text())
        return {
            "h07_va": max(250, int(round(d1["view_a"]["iter_mean"]))),
            "h07_vc": max(50, int(round(d1["view_c"]["iter_mean"]))),
            "hlt_va": max(300, int(round(d2["view_a"]["iter_mean"]))),
            "hlt_vc": max(60, int(round(d2["view_c"]["iter_mean"]))),
        }
    if target == "fan_energy":
        dfan = json.loads((p3_dir / "refresh_fan_summary.json").read_text())
        return {
            "res_va": max(30, int(round(dfan["resid"]["va"]["iter_mean"]))),
            "res_vc": max(20, int(round(dfan["resid"]["vc"]["iter_mean"]))),
            "dir_va": max(400, int(round(dfan["direct"]["va"]["iter_mean"]))),
            "dir_vc": max(600, int(round(dfan["direct"]["vc"]["iter_mean"]))),
        }
    raise ValueError(target)


def run_pseudo_gate(args: argparse.Namespace) -> None:
    """Test 4 curriculum pseudo-labeling schedules strictly without eval_set leakage on VA, VA_SM, and VC."""
    t0 = time.time()
    target = args.target
    t_idx = TARGETS.index(target)
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    p3_dir = work_root / "p3_work"

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vasm_split = build_summer_masked_view_a_folds(train, region_map)
    vc_split = build_splits(train)["sep_forward"]

    tc = np.load(p3_dir / "teacher_committee.npz")
    va_idx, vc_idx = tc["va_idx"], tc["vc_idx"]
    va_pos_map = {int(o): i for i, o in enumerate(va_idx)}
    vc_pos_map = {int(o): i for i, o in enumerate(vc_idx)}

    t_va_label = tc["va_teacher"][:, t_idx].astype(np.float64)
    t_vasm_label = tc["vasm_teacher"][:, t_idx].astype(np.float64)
    t_vc_label = tc["vc_teacher"][:, t_idx].astype(np.float64)
    s_va = tc["va_std"][:, t_idx].astype(np.float64)
    s_vasm = tc["vasm_std"][:, t_idx].astype(np.float64)
    s_vc = tc["vc_std"][:, t_idx].astype(np.float64)

    y_all = train[target].to_numpy(dtype=np.float64)
    y_va_true = y_all[va_idx]
    y_vc_true = y_all[vc_idx]
    base_va_mae = round(_mae(y_va_true, t_va_label), 5)
    base_vasm_mae = round(_mae(y_va_true, t_vasm_label), 5)
    base_vc_mae = round(_mae(y_vc_true, t_vc_label), 5)

    budgets = _calibrated_iters(work_root, target)
    print("\n" + "=" * 92)
    print(f"[PSEUDO GATE: {target}] Teacher baseline VA={base_va_mae:.5f} | VASM={base_vasm_mae:.5f} | VC={base_vc_mae:.5f} | iters={budgets}")
    print("=" * 92, flush=True)

    # Prepare target-specific feature matrices
    views = _build_all_episode_views(train, test, s2_dir)
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    exog_cols_t = list(routed_cols[target])
    s2_cols_t = get_s2_cols(target, "daga_in_temp" if target == "indoor_temperature" else "daga_clean", False, "nohh_heat")
    schedules = ["C1_hi60_w20", "C2_hi60_w35", "C3_inv_w30", "C4_inv_w50"]
    te_out = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    tr_out = train["Outdoor_Temperature"].to_numpy(dtype=np.float64)

    def _fit_student_fold(x_df, fit_idx, pseudo_idx, y_true_vec, y_pseudo_vec, w_pseudo_vec, n_est, linear_tree=False, dr_clip=None, resid_base=None):
        fi = fit_idx[np.isfinite(y_true_vec[fit_idx])]
        keep_p = w_pseudo_vec > 0.0
        pi = pseudo_idx[keep_p]
        yp = y_pseudo_vec[keep_p]
        wp = w_pseudo_vec[keep_p]

        y_fit = y_true_vec[fi]
        if resid_base is not None:
            y_fit = y_fit - resid_base[fi]
            yp = yp - resid_base[pi]

        comb_idx = np.concatenate([fi, pi])
        comb_y = np.concatenate([y_fit, yp])
        sw = np.concatenate([np.ones(len(fi), dtype=np.float32), wp.astype(np.float32)])
        if dr_clip is not None:
            dr_w = _compute_temp_density_weights(tr_out[comb_idx], te_out, dr_clip[0], dr_clip[1])
            sw = (sw * dr_w).astype(np.float32)

        mdl = _make_lgb_regressor(
            n_estimators=n_est, colsample=0.7, n_jobs=args.n_jobs,
            linear_tree=linear_tree,
            lt_objective="huber" if linear_tree else "regression_l1",
            lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0,
        )
        mdl.fit(x_df.loc[comb_idx], comb_y, sample_weight=sw)
        p_out = mdl.predict(x_df.loc[pseudo_idx]).astype(np.float64)
        if resid_base is not None:
            p_out = p_out + resid_base[pseudo_idx]
        return _safe_clip_target(p_out, target)

    cand_records = []
    best_cand = None  # tuple(score_dict, va_arr, vasm_arr, vc_arr)

    if target == "indoor_temperature":
        ep_in = E1_COLS + E2_COLS + E3_COLS + E4_COLS
        x_va = pd.concat([x_tr_exog[exog_cols_t], views["d_va_tr"][s2_cols_t], views["ep_va_tr"][ep_in]], axis=1)
        x_vc = pd.concat([x_tr_exog[exog_cols_t], views["d_vc_tr"][s2_cols_t], views["ep_vc_tr"][ep_in]], axis=1)
        in_cols = routed_cols["indoor_temperature"]
        x_tr_in_hh = x_tr_exog[in_cols].copy()

        # Also prepare Kalman v2 Direct baseline and sorted DataFrames for Kalman re-anchor
        dates_tr = pd.to_datetime(train["timestamp"], utc=True)
        kal_npz = np.load(p3_dir / "kalman_v2_preds.npz")
        # Check which Kalman winner won in Wave 1A
        kal_meta = json.loads((p3_dir / "kalman_v2_ablation.json").read_text())["gate1a_winner"]
        use_nohh = "nohh" in kal_meta["variant"] and "blend" not in kal_meta["variant"]
        is_blend_k = "blend" in kal_meta["variant"]
        use_p25ep = "p25ep" in kal_meta["variant"]
        lam_pair = (float(kal_meta["lam"][0]), float(kal_meta["lam"][1]))
        alpha_dt = float(kal_meta.get("alpha_dt", 1.0))
        x_kal_nohh = make_symmetric_nohh_df(x_tr_exog, in_cols, train["household_id"], region_map, True, True)
        x_kal_mat = x_kal_nohh if use_nohh else x_tr_in_hh
        x_kal_mat_b = x_kal_nohh if is_blend_k else None
        ep_kal_cols = EP_KAL_COLS if use_p25ep else None
        _, _, _, _, _, ch_va, ch_vc, _ = _prepare_kalman_upstream_arrays(work_root, train, test, use_p25_ch=use_p25ep)
        any_act_va_all = ((views["ep_va_tr"]["cool_ep_active"].to_numpy() > 0.5) | (views["ep_va_tr"]["heat_ep_active"].to_numpy() > 0.5))
        any_act_vc_all = ((views["ep_vc_tr"]["cool_ep_active"].to_numpy() > 0.5) | (views["ep_vc_tr"]["heat_ep_active"].to_numpy() > 0.5))

        def _prep_kal_sorted(ch_arr, ep_df, act_arr):
            df = pd.DataFrame(
                {
                    "orig_pos": np.arange(len(train), dtype=np.int64),
                    "household_id": train["household_id"].to_numpy(dtype=np.int32),
                    "ts": dates_tr,
                    "Outdoor_Temperature": train["Outdoor_Temperature"].to_numpy(dtype=np.float64),
                    "Indoor_CoolSetpoint": train["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64),
                    "Indoor_HeatSetpoint": train["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64),
                    "indoor_temperature": train["indoor_temperature"].to_numpy(dtype=np.float64),
                    "s1_cool": ch_arr[:, 0], "s1_heat": ch_arr[:, 1],
                    "any_act": act_arr,
                },
                index=train.index,
            )
            if ep_kal_cols:
                for c in ep_kal_cols:
                    df[c] = ep_df[c].to_numpy(dtype=np.float32)
            df = df.sort_values(["household_id", "ts"]).copy()
            dt_m = df.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
            df["consec"] = (dt_m == 30.0).to_numpy()
            df["prev_orig_pos"] = df.groupby("household_id")["orig_pos"].shift(1).fillna(-1).astype(np.int64)
            df["t_prev"] = df.groupby("household_id")["indoor_temperature"].shift(1).to_numpy(dtype=np.float64)
            return df

        df_kal_va = _prep_kal_sorted(ch_va, views["ep_va_tr"], any_act_va_all)
        df_kal_vc = _prep_kal_sorted(ch_vc, views["ep_vc_tr"], any_act_vc_all)
        # Pre-fit fold dT models + Sep dT model once (clean true temperature physics!)
        def _fit_kal_folds(sp_v, x_mat):
            out_m = []
            for f_i, f in enumerate(sp_v["folds"]):
                fit_m = np.zeros(len(train), dtype=bool); fit_m[f["fit_idx"].to_numpy()] = True
                t_p, p_p = df_kal_va["orig_pos"].to_numpy(), df_kal_va["prev_orig_pos"].to_numpy()
                safe_p = np.where(p_p >= 0, p_p, 0)
                ok = df_kal_va["consec"].to_numpy() & (p_p >= 0) & fit_m[t_p] & fit_m[safe_p] & df_kal_va["indoor_temperature"].notna().to_numpy() & df_kal_va["t_prev"].notna().to_numpy()
                sf = df_kal_va.loc[ok]
                m = _fit_kalman_dt_model(sf, x_mat.loc[sf["orig_pos"].to_numpy()], sf["t_prev"].to_numpy(dtype=np.float64), sf["indoor_temperature"].to_numpy(dtype=np.float64), ep_kal_cols, args.n_jobs, 43 + f_i)
                m.set_params(n_jobs=1); out_m.append(m)
            return out_m

        kal_va_mdls = _fit_kal_folds(va_split, x_kal_mat)
        kal_vasm_mdls = _fit_kal_folds(vasm_split, x_kal_mat)
        kal_va_mdls_b = _fit_kal_folds(va_split, x_kal_mat_b) if is_blend_k else None
        kal_vasm_mdls_b = _fit_kal_folds(vasm_split, x_kal_mat_b) if is_blend_k else None

        ok_pre = (df_kal_vc["ts"] < "2017-09-01").to_numpy() & df_kal_vc["consec"].to_numpy() & df_kal_vc["indoor_temperature"].notna().to_numpy() & df_kal_vc["t_prev"].notna().to_numpy()
        sf_pre = df_kal_vc.loc[ok_pre]
        mdl_kal_vc = _fit_kalman_dt_model(sf_pre, x_kal_mat.loc[sf_pre["orig_pos"].to_numpy()], sf_pre["t_prev"].to_numpy(dtype=np.float64), sf_pre["indoor_temperature"].to_numpy(dtype=np.float64), ep_kal_cols, args.n_jobs, 43)
        mdl_kal_vc.set_params(n_jobs=1)
        mdl_kal_vc_b = None
        if is_blend_k and x_kal_mat_b is not None:
            mdl_kal_vc_b = _fit_kalman_dt_model(sf_pre, x_kal_mat_b.loc[sf_pre["orig_pos"].to_numpy()], sf_pre["t_prev"].to_numpy(dtype=np.float64), sf_pre["indoor_temperature"].to_numpy(dtype=np.float64), ep_kal_cols, args.n_jobs, 43)
            mdl_kal_vc_b.set_params(n_jobs=1)

        pre_last = df_kal_vc.loc[df_kal_vc["ts"] < "2017-09-01"].groupby("household_id").last()
        sep_sub = df_kal_vc.loc[df_kal_vc["ts"] >= "2017-09-01"].copy().reset_index(drop=True)
        sep_first = sep_sub.groupby("household_id").first()
        init_sep = np.full(200, np.nan, dtype=np.float64)
        for h in range(1, 201):
            if h in pre_last.index and h in sep_first.index:
                if abs((sep_first.loc[h, "ts"] - pre_last.loc[h, "ts"]).total_seconds() / 60.0 - 30.0) < 1e-6:
                    init_sep[h - 1] = float(pre_last.loc[h, "indoor_temperature"])
        sep_orig_pos = sep_sub["orig_pos"].to_numpy()

        # Clean Kalman helper
        def _kal_apply(sp_v, mdls_v, mdls_b, dir_va_arr):
            out_v = np.empty_like(dir_va_arr)
            for f_i, f in enumerate(sp_v["folds"]):
                vi = f["val_idx"].to_numpy()
                vm = np.zeros(len(train), dtype=bool); vm[vi] = True
                sub_v = df_kal_va.loc[vm[df_kal_va["orig_pos"].to_numpy()]].copy().reset_index(drop=True)
                vo = sub_v["orig_pos"].to_numpy()
                d_v = dir_va_arr[[va_pos_map[int(o)] for o in vo]]
                f_v = sub_v.assign(_d=d_v).groupby("household_id")["_d"].first()
                init_v = np.full(200, np.nan, dtype=np.float64)
                for h, val in f_v.items():
                    init_v[int(h) - 1] = float(val)
                xb_df = x_kal_mat_b.loc[vo].reset_index(drop=True) if (mdls_b is not None and x_kal_mat_b is not None) else None
                mb = [mdls_b[f_i]] if mdls_b is not None else None
                if kal_meta["variant"] == "kal_blend_p25ep" and mb is not None and xb_df is not None:
                    pm_a, _ = _run_kalman_rollout_fast(sub_v, x_kal_mat.loc[vo].reset_index(drop=True), init_v, d_v, [mdls_v[f_i]], [lam_pair], ep_cols=ep_kal_cols, any_act_arr=sub_v["any_act"].to_numpy())
                    pm_b, _ = _run_kalman_rollout_fast(sub_v, xb_df, init_v, d_v, mb, [lam_pair], ep_cols=ep_kal_cols, any_act_arr=sub_v["any_act"].to_numpy())
                    out_v[[va_pos_map[int(o)] for o in vo]] = alpha_dt * pm_a[lam_pair] + (1.0 - alpha_dt) * pm_b[lam_pair]
                else:
                    pm, _ = _run_kalman_rollout_fast(
                        sub_v, x_kal_mat.loc[vo].reset_index(drop=True), init_v, d_v, [mdls_v[f_i]], [lam_pair],
                        ep_cols=ep_kal_cols, any_act_arr=sub_v["any_act"].to_numpy(),
                        mdl_b_list=mb, x_future_exog_b=xb_df, ep_cols_b=ep_kal_cols if is_blend_k else None, alpha_a=alpha_dt,
                    )
                    out_v[[va_pos_map[int(o)] for o in vo]] = pm[lam_pair]
            return out_v

        p25_ch = np.load(p25_dir / "p25_champion_oof.npz")
        p25_dir_va = p25_ch["va_oof"][:, 0].astype(np.float64)
        p25_dir_vc = p25_ch["vc_oof"][:, 0].astype(np.float64)

        for sch in schedules:
            st_va, st_sm = np.empty_like(y_va_true), np.empty_like(y_va_true)
            for sp_v, t_lbl, s_vec, out_s in [(va_split, t_va_label, s_va, st_va), (vasm_split, t_vasm_label, s_vasm, st_sm)]:
                for f in sp_v["folds"]:
                    vi = f["val_idx"].to_numpy()
                    vp = np.array([va_pos_map[int(o)] for o in vi])
                    wp = _curriculum_weights(s_vec[vp], sch)
                    p_c = _fit_student_fold(x_va, f["fit_idx"].to_numpy(), vi, y_all, t_lbl[vp], wp, budgets["c07_va"])
                    p_d = _fit_student_fold(x_va, f["fit_idx"].to_numpy(), vi, y_all, t_lbl[vp], wp, budgets["dr_va"], dr_clip=(0.3, 3.0))
                    out_s[vp] = 0.8 * p_c + 0.2 * p_d

            # VC Sep Student
            f_vc = vc_split["folds"][0]
            vi_c = f_vc["val_idx"].to_numpy()
            vp_c = np.array([vc_pos_map[int(o)] for o in vi_c])
            wp_c = _curriculum_weights(s_vc[vp_c], sch)
            p_cc = _fit_student_fold(x_vc, f_vc["fit_idx"].to_numpy(), vi_c, y_all, t_vc_label[vp_c], wp_c, budgets["c07_vc"])
            p_dc = _fit_student_fold(x_vc, f_vc["fit_idx"].to_numpy(), vi_c, y_all, t_vc_label[vp_c], wp_c, budgets["dr_vc"], dr_clip=(0.3, 3.0))
            st_vc = 0.8 * p_cc + 0.2 * p_dc

            # Evaluate Direct Student + Kalman Anchor Student + 50/50 Mix Student+Teacher Direct -> Kalman
            for kind, dva, dsm, dvc in [
                ("stu_direct", st_va, st_sm, st_vc),
                ("mix50_direct", 0.5 * st_va + 0.5 * p25_dir_va, 0.5 * st_sm + 0.5 * p25_dir_va, 0.5 * st_vc + 0.5 * p25_dir_vc),
            ]:
                k_va = _kal_apply(va_split, kal_va_mdls, kal_va_mdls_b, dva)
                k_sm = _kal_apply(vasm_split, kal_vasm_mdls, kal_vasm_mdls_b, dsm)
                pos_c_map = {int(o): i for i, o in enumerate(vc_idx)}
                d_sep_v = dvc[[pos_c_map[int(o)] for o in sep_orig_pos]]
                xb_sep = x_kal_mat_b.loc[sep_orig_pos].reset_index(drop=True) if (mdl_kal_vc_b is not None and x_kal_mat_b is not None) else None
                mb_sep = [mdl_kal_vc_b] if mdl_kal_vc_b is not None else None
                if kal_meta["variant"] == "kal_blend_p25ep" and mb_sep is not None and xb_sep is not None:
                    pm_sa, _ = _run_kalman_rollout_fast(sep_sub, x_kal_mat.loc[sep_orig_pos].reset_index(drop=True), init_sep, d_sep_v, [mdl_kal_vc], [lam_pair], ep_cols=ep_kal_cols, any_act_arr=sep_sub["any_act"].to_numpy())
                    pm_sb, _ = _run_kalman_rollout_fast(sep_sub, xb_sep, init_sep, d_sep_v, mb_sep, [lam_pair], ep_cols=ep_kal_cols, any_act_arr=sep_sub["any_act"].to_numpy())
                    k_sep_vals = alpha_dt * pm_sa[lam_pair] + (1.0 - alpha_dt) * pm_sb[lam_pair]
                else:
                    pm_sep, _ = _run_kalman_rollout_fast(
                        sep_sub, x_kal_mat.loc[sep_orig_pos].reset_index(drop=True), init_sep, d_sep_v, [mdl_kal_vc], [lam_pair],
                        ep_cols=ep_kal_cols, any_act_arr=sep_sub["any_act"].to_numpy(),
                        mdl_b_list=mb_sep, x_future_exog_b=xb_sep, ep_cols_b=ep_kal_cols if is_blend_k else None, alpha_a=alpha_dt,
                    )
                    k_sep_vals = pm_sep[lam_pair]
                full_sep = np.empty(len(train), dtype=np.float64); full_sep[sep_orig_pos] = k_sep_vals
                k_vc = full_sep[vc_idx]

                for tag, ava, asm, avc in [
                    (f"{sch}_{kind}", dva, dsm, dvc),
                    (f"{sch}_{kind}_kal", k_va, k_sm, k_vc),
                    (f"{sch}_{kind}_mix50kalT", 0.5 * k_va + 0.5 * t_va_label, 0.5 * k_sm + 0.5 * t_vasm_label, 0.5 * k_vc + 0.5 * t_vc_label),
                ]:
                    rec = {
                        "name": tag,
                        "schedule": sch,
                        "variant": kind + tag[len(sch)+len(kind)+1:],
                        "va": round(_mae(y_va_true, ava), 5),
                        "vasm": round(_mae(y_va_true, asm), 5),
                        "vc": round(_mae(y_vc_true, avc), 5),
                    }
                    cand_records.append((rec, ava, asm, avc))

    elif target == "cooling_energy":
        ep_c = E1_COLS + E2_COLS + ["prev_float_steps", "prev_float_cum_drift"]
        x_va = pd.concat([x_tr_exog[exog_cols_t], views["d_va_tr"][s2_cols_t], views["ep_va_tr"][ep_c]], axis=1)
        x_vc = pd.concat([x_tr_exog[exog_cols_t], views["d_vc_tr"][s2_cols_t], views["ep_vc_tr"][ep_c]], axis=1)
        p_c_va = views["s1_va_pr"][va_idx, 0]
        p_c_vc = views["s1_vc_pr"][vc_idx, 0]

        for sch in schedules:
            st_va, st_sm = np.empty_like(y_va_true), np.empty_like(y_va_true)
            for sp_v, t_lbl, s_vec, out_s in [(va_split, t_va_label, s_va, st_va), (vasm_split, t_vasm_label, s_vasm, st_sm)]:
                for f in sp_v["folds"]:
                    vi = f["val_idx"].to_numpy()
                    vp = np.array([va_pos_map[int(o)] for o in vi])
                    wp = _curriculum_weights(s_vec[vp], sch)
                    out_s[vp] = _fit_student_fold(x_va, f["fit_idx"].to_numpy(), vi, y_all, t_lbl[vp], wp, budgets["va"])

            f_vc = vc_split["folds"][0]; vi_c = f_vc["val_idx"].to_numpy(); vp_c = np.array([vc_pos_map[int(o)] for o in vi_c])
            st_vc = _fit_student_fold(x_vc, f_vc["fit_idx"].to_numpy(), vi_c, y_all, t_vc_label[vp_c], _curriculum_weights(s_vc[vp_c], sch), budgets["vc"])
            g_va = np.where(p_c_va >= 0.40, st_va, 0.0)
            g_sm = np.where(p_c_va >= 0.40, st_sm, 0.0)
            g_vc = np.where(p_c_vc >= 0.40, st_vc, 0.0)
            for suffix, ava, asm, avc in [
                ("stu", g_va, g_sm, g_vc),
                ("mix50", 0.5 * g_va + 0.5 * t_va_label, 0.5 * g_sm + 0.5 * t_vasm_label, 0.5 * g_vc + 0.5 * t_vc_label),
            ]:
                cand_records.append(({"name": f"{sch}_{suffix}", "schedule": sch, "variant": suffix, "va": round(_mae(y_va_true, ava), 5), "vasm": round(_mae(y_va_true, asm), 5), "vc": round(_mae(y_vc_true, avc), 5)}, ava, asm, avc))

    elif target == "heating_energy":
        # Train with_hh L1 + LT Huber using Wave 1B Symmetric Teacher & E3_sym (zero biased s1_heat leakage!)
        heat_tau = float(json.loads((p3_dir / "sym_heat_summary.json").read_text())["gate1b_winner"]["tau"])
        s1_va_tr_base, s1_va_pr_base, s1_va_te_base, s1_va_te_pr_base, s1_vc_tr_base, s1_vc_pr_base = _load_s1_with_nohh(s2_dir, len(train))
        s1h = np.load(p3_dir / "s1_heat_nohh_pure.npz")
        q1_idx_h, q23_idx_h = s1h["q1_idx"], s1h["q23_idx"]
        combined_h = pd.concat([train, test], ignore_index=True)

        def _sym_s1_comb(heat_q1, heat_q23, heat_te):
            s_tr = s1_va_tr_base.copy()
            s_tr[q1_idx_h, 2] = heat_q1; s_tr[q23_idx_h, 2] = heat_q23
            s_te = s1_va_te_base.copy(); s_te[:, 2] = heat_te
            comb = np.vstack([s_tr, s_te])
            d_c = _compute_s1_v2_derived(comb, np.vstack([s1_va_pr_base, s1_va_te_pr_base]), combined_h, heat_prob_col="s1_p_heat_nohh")
            ep_c, _, _ = build_episode_features(combined_h, comb, np.concatenate([s1_va_pr_base[:, 0], s1_va_te_pr_base[:, 0]]), np.concatenate([s1_va_pr_base[:, 1], s1_va_te_pr_base[:, 1]]))
            return d_c.loc[train.index].reset_index(drop=True).set_axis(train.index), ep_c.loc[train.index].reset_index(drop=True).set_axis(train.index)

        d_sym_va, ep_sym_va = _sym_s1_comb(s1h["q1_oof"], s1h["q23_oof"], s1h["test_mean"])
        d_sym_vasm, ep_sym_vasm = _sym_s1_comb(s1h["vasm_q1_oof"], s1h["q23_oof"], s1h["test_mean"])
        s_vc_sym = s1_vc_tr_base.copy(); s_vc_sym[:, 2] = s1h["vc_train_oof"]
        d_sym_vc = _compute_s1_v2_derived(s_vc_sym, s1_vc_pr_base, train, heat_prob_col="s1_p_heat_nohh")
        ep_sym_vc, _, _ = build_episode_features(train, s_vc_sym, s1_vc_pr_base[:, 0], s1_vc_pr_base[:, 1])

        ep_h = E1_COLS + E3_COLS + ["prev_float_steps", "prev_float_cum_drift"]
        exog_whh_lt = _select_lt_cols(exog_cols_t, lt_compact=False)
        s2_whh_lt = _select_lt_cols(s2_cols_t, lt_compact=False)
        x_va = pd.concat([x_tr_exog[exog_cols_t], d_sym_va[s2_cols_t], ep_sym_va[ep_h]], axis=1)
        x_vasm = pd.concat([x_tr_exog[exog_cols_t], d_sym_vasm[s2_cols_t], ep_sym_vasm[ep_h]], axis=1)
        x_vc = pd.concat([x_tr_exog[exog_cols_t], d_sym_vc[s2_cols_t], ep_sym_vc[ep_h]], axis=1)
        x_va_lt = pd.concat([x_tr_exog[exog_whh_lt], d_sym_va[s2_whh_lt], ep_sym_va[EP_HEAT_LT_COLS]], axis=1)
        x_vasm_lt = pd.concat([x_tr_exog[exog_whh_lt], d_sym_vasm[s2_whh_lt], ep_sym_vasm[EP_HEAT_LT_COLS]], axis=1)
        x_vc_lt = pd.concat([x_tr_exog[exog_whh_lt], d_sym_vc[s2_whh_lt], ep_sym_vc[EP_HEAT_LT_COLS]], axis=1)
        p_h_va = views["s1_va_pr"][va_idx, 1]
        p_h_vc = views["s1_vc_pr"][vc_idx, 1]

        for sch in schedules:
            st_va, st_sm = np.empty_like(y_va_true), np.empty_like(y_va_true)
            for sp_v, t_lbl, s_vec, x_cur, xlt_cur, out_s in [
                (va_split, t_va_label, s_va, x_va, x_va_lt, st_va),
                (vasm_split, t_vasm_label, s_vasm, x_vasm, x_vasm_lt, st_sm),
            ]:
                for f in sp_v["folds"]:
                    vi = f["val_idx"].to_numpy()
                    vp = np.array([va_pos_map[int(o)] for o in vi])
                    wp = _curriculum_weights(s_vec[vp], sch)
                    p1 = _fit_student_fold(x_cur, f["fit_idx"].to_numpy(), vi, y_all, t_lbl[vp], wp, budgets["h07_va"])
                    p2 = _fit_student_fold(xlt_cur, f["fit_idx"].to_numpy(), vi, y_all, t_lbl[vp], wp, budgets["hlt_va"], linear_tree=True)
                    out_s[vp] = 0.5 * p1 + 0.5 * p2

            f_vc = vc_split["folds"][0]; vi_c = f_vc["val_idx"].to_numpy(); vp_c = np.array([vc_pos_map[int(o)] for o in vi_c])
            wp_c = _curriculum_weights(s_vc[vp_c], sch)
            pc1 = _fit_student_fold(x_vc, f_vc["fit_idx"].to_numpy(), vi_c, y_all, t_vc_label[vp_c], wp_c, budgets["h07_vc"])
            pc2 = _fit_student_fold(x_vc_lt, f_vc["fit_idx"].to_numpy(), vi_c, y_all, t_vc_label[vp_c], wp_c, budgets["hlt_vc"], linear_tree=True)
            st_vc = 0.5 * pc1 + 0.5 * pc2
            g_va, g_sm, g_vc = np.where(p_h_va >= heat_tau, st_va, 0.0), np.where(p_h_va >= heat_tau, st_sm, 0.0), np.where(p_h_vc >= heat_tau, st_vc, 0.0)
            for suffix, ava, asm, avc in [
                ("stu_whh", g_va, g_sm, g_vc),
                ("mix50_whh", 0.5 * g_va + 0.5 * t_va_label, 0.5 * g_sm + 0.5 * t_vasm_label, 0.5 * g_vc + 0.5 * t_vc_label),
            ]:
                cand_records.append(({"name": f"{sch}_{suffix}", "schedule": sch, "variant": suffix, "va": round(_mae(y_va_true, ava), 5), "vasm": round(_mae(y_va_true, asm), 5), "vc": round(_mae(y_vc_true, avc), 5)}, ava, asm, avc))

    elif target == "fan_energy":
        rfan = np.load(p3_dir / "refresh_fan_oof.npz")
        symh = np.load(p3_dir / "sym_heat_oof.npz")
        kal = np.load(p3_dir / "kalman_v2_preds.npz")
        s1h = np.load(p3_dir / "s1_heat_nohh_pure.npz")
        p25 = np.load(p25_dir / "p25_champion_oof.npz")
        va1 = np.load(s2_dir / "s1_calib_v2_va_q1.npz"); va23 = np.load(s2_dir / "s1_calib_v2_va_q23.npz"); vc1 = np.load(s2_dir / "s1_calib_v2_vc.npz")
        nh1 = np.load(s2_dir / "s1_heat_prob_nohh_va_q1.npz"); nh23 = np.load(s2_dir / "s1_heat_prob_nohh_va_q23.npz"); nhvc = np.load(s2_dir / "s1_heat_prob_nohh_vc.npz")
        n_tr = len(train); q23_idx = va23["q23_idx"]

        up_va = np.full((n_tr, 3), np.nan, dtype=np.float32)
        up_va[va_idx, 0] = kal["win_va"]; up_va[va_idx, 1] = p25["va_oof"][:, 1]; up_va[va_idx, 2] = symh["win_va"]
        up_va[q23_idx, 0] = va23["q23_oof"][:, 0]; up_va[q23_idx, 1] = np.where(va23["q23_prob"][:, 0] >= 0.40, va23["q23_oof"][:, 1], 0.0); up_va[q23_idx, 2] = np.where(nh23["q23_prob_nohh"] >= 0.35, s1h["q23_oof"], 0.0)
        up_vasm = up_va.copy(); up_vasm[va_idx, 0] = kal["win_vasm"]; up_vasm[va_idx, 2] = symh["win_vasm"]
        up_vc = np.full((n_tr, 3), np.nan, dtype=np.float32)
        up_vc[:, 0] = vc1["train_oof"][:, 0]; up_vc[:, 1] = np.where(vc1["train_prob"][:, 0] >= 0.40, vc1["train_oof"][:, 1], 0.0); up_vc[:, 2] = np.where(nhvc["train_prob_nohh"] >= 0.35, s1h["vc_train_oof"], 0.0)
        up_vc[vc_idx, 0] = kal["win_vc"]; up_vc[vc_idx, 1] = p25["vc_oof"][:, 1]; up_vc[vc_idx, 2] = symh["win_vc"]

        pr_va = np.full((n_tr, 2), np.nan, dtype=np.float32)
        pr_va[va_idx, 0] = va1["q1_prob"][:, 0]; pr_va[va_idx, 1] = nh1["q1_prob_nohh"]; pr_va[q23_idx, 0] = va23["q23_prob"][:, 0]; pr_va[q23_idx, 1] = nh23["q23_prob_nohh"]
        pr_vc = np.column_stack([vc1["train_prob"][:, 0], nhvc["train_prob_nohh"]]).astype(np.float32)

        fp_va, fp_vasm, fp_vc = rfan["fp_va_full"], rfan["fp_vasm_full"], rfan["fp_vc_full"]
        x_base_tr, base_cols = build_v2_nodoy_base(train)
        d_va = _build_s3_derived(up_va, pr_va, fp_va, train)
        d_sm = _build_s3_derived(up_vasm, pr_va, fp_vasm, train)
        d_vc = _build_s3_derived(up_vc, pr_vc, fp_vc, train)
        wp_c = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS) + list(PHYS_S3_COLS)
        np_c = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS)
        x_va_wp, x_sm_wp, x_vc_wp = pd.concat([x_base_tr[base_cols], d_va[wp_c]], axis=1), pd.concat([x_base_tr[base_cols], d_sm[wp_c]], axis=1), pd.concat([x_base_tr[base_cols], d_vc[wp_c]], axis=1)
        x_va_np, x_sm_np, x_vc_np = pd.concat([x_base_tr[base_cols], d_va[np_c]], axis=1), pd.concat([x_base_tr[base_cols], d_sm[np_c]], axis=1), pd.concat([x_base_tr[base_cols], d_vc[np_c]], axis=1)

        def _g_tick(raw_arr, ppos, psat):
            g = np.where(ppos < 0.20, 0.0, np.where(psat >= 0.65, 30.0, raw_arr))
            return np.clip(np.round(g * 4.0) / 4.0, 0.0, 30.0)

        for sch in schedules:
            st_va, st_sm = np.empty_like(y_va_true), np.empty_like(y_va_true)
            for sp_v, t_lbl, s_vec, xw, xn, fpa, ppos_all, psat_all, out_s in [
                (va_split, t_va_label, s_va, x_va_wp, x_va_np, fp_va, rfan["p_pos_va"], rfan["p_sat30_va"], st_va),
                (vasm_split, t_vasm_label, s_vasm, x_sm_wp, x_sm_np, fp_vasm, rfan["p_pos_sm"], rfan["p_sat30_sm"], st_sm),
            ]:
                for f in sp_v["folds"]:
                    vi = f["val_idx"].to_numpy()
                    vp = np.array([va_pos_map[int(o)] for o in vi])
                    wp = _curriculum_weights(s_vec[vp], sch)
                    pr = _fit_student_fold(xw, f["fit_idx"].to_numpy(), vi, y_all, t_lbl[vp], wp, budgets["res_va"], resid_base=fpa)
                    pd_ = _fit_student_fold(xn, f["fit_idx"].to_numpy(), vi, y_all, t_lbl[vp], wp, budgets["dir_va"])
                    out_s[vp] = _g_tick(0.7 * pr + 0.3 * pd_, ppos_all[vp], psat_all[vp])

            f_vc = vc_split["folds"][0]; vi_c = f_vc["val_idx"].to_numpy(); vp_c = np.array([vc_pos_map[int(o)] for o in vi_c])
            wp_c_arr = _curriculum_weights(s_vc[vp_c], sch)
            prc = _fit_student_fold(x_vc_wp, f_vc["fit_idx"].to_numpy(), vi_c, y_all, t_vc_label[vp_c], wp_c_arr, budgets["res_vc"], resid_base=fp_vc)
            pdc = _fit_student_fold(x_vc_np, f_vc["fit_idx"].to_numpy(), vi_c, y_all, t_vc_label[vp_c], wp_c_arr, budgets["dir_vc"])
            st_vc = _g_tick(0.7 * prc + 0.3 * pdc, rfan["p_pos_vc"], rfan["p_sat30_vc"])

            for suffix, ava, asm, avc in [
                ("stu", st_va, st_sm, st_vc),
                ("mix50", np.clip(np.round((0.5 * st_va + 0.5 * t_va_label) * 4.0) / 4.0, 0.0, 30.0),
                          np.clip(np.round((0.5 * st_sm + 0.5 * t_vasm_label) * 4.0) / 4.0, 0.0, 30.0),
                          np.clip(np.round((0.5 * st_vc + 0.5 * t_vc_label) * 4.0) / 4.0, 0.0, 30.0)),
            ]:
                cand_records.append(({"name": f"{sch}_{suffix}", "schedule": sch, "variant": suffix, "va": round(_mae(y_va_true, ava), 5), "vasm": round(_mae(y_va_true, asm), 5), "vc": round(_mae(y_vc_true, avc), 5)}, ava, asm, avc))

    # Print and evaluate acceptance gate
    passed = []
    for rec, ava, asm, avc in cand_records:
        ok_va_or_vasm = (rec["va"] < base_va_mae - 1e-5) or (rec["va"] <= base_va_mae + 0.0005 and rec["vasm"] < base_vasm_mae - 0.002)
        ok_vasm_no_reg = rec["vasm"] <= base_vasm_mae + 0.002
        ok_vc = rec["vc"] <= base_vc_mae + 0.0005
        rec["passed_gate"] = bool(ok_va_or_vasm and ok_vasm_no_reg and ok_vc)
        if rec["passed_gate"]:
            passed.append((rec, ava, asm, avc))
        print(f"  {rec['name']:32s} | VA={rec['va']:.5f} ({rec['va']-base_va_mae:+.5f}) | VASM={rec['vasm']:.5f} ({rec['vasm']-base_vasm_mae:+.5f}) | VC={rec['vc']:.5f} ({rec['vc']-base_vc_mae:+.5f}) | pass={rec['passed_gate']}", flush=True)

    accepted = len(passed) > 0
    if accepted:
        best_item = min(passed, key=lambda x: (x[0]["va"] - base_va_mae) + 0.5 * (x[0]["vasm"] - base_vasm_mae) + (x[0]["vc"] - base_vc_mae))
        win_rec, win_va, win_vasm, win_vc = best_item
        np.savez(p3_dir / f"pseudo_gate_{target}_oof.npz", va_idx=va_idx, vc_idx=vc_idx, win_va=win_va.astype(np.float32), win_vasm=win_vasm.astype(np.float32), win_vc=win_vc.astype(np.float32))
    else:
        win_rec = {"name": "REJECTED_RETAIN_TEACHER", "va": base_va_mae, "vasm": base_vasm_mae, "vc": base_vc_mae, "passed_gate": False}

    payload = {
        "target": target,
        "teacher_baseline": {"va": base_va_mae, "vasm": base_vasm_mae, "vc": base_vc_mae},
        "accepted": accepted,
        "winner": win_rec,
        "all_candidates": [r for r, _, _, _ in cand_records],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (p3_dir / f"pseudo_gate_{target}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[DONE pseudo_gate {target}] accepted={accepted} -> {win_rec} ({time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Mode 4A: Production Q4 Pseudo-Labeling (ONLY for targets passing Step 3 Gate)
# ---------------------------------------------------------------------------
def run_pseudo_prod(args: argparse.Namespace) -> None:
    """Train 5-fold View A Production Students on fit_idx (true) + Test Q4 (Teacher pseudo-labels) for accepted targets."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
    p3_dir = work_root / "p3_work"

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    tc = np.load(p3_dir / "teacher_committee.npz")
    views = _build_all_episode_views(train, test, s2_dir)
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    te_out = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    tr_out = train["Outdoor_Temperature"].to_numpy(dtype=np.float64)

    prod_out = {}
    prod_log = {}

    for t_idx, target in enumerate(TARGETS):
        gp = p3_dir / f"pseudo_gate_{target}.json"
        if not gp.exists():
            print(f"[pseudo_prod] Skipping {target}: gate json missing", flush=True)
            continue
        gate = json.loads(gp.read_text())
        if not gate["accepted"]:
            print(f"[pseudo_prod] Skipping {target}: rejected by leak-free gate", flush=True)
            continue

        win = gate["winner"]
        sch = win["schedule"]
        var = win["variant"]
        budgets = _calibrated_iters(work_root, target)
        y_pseudo_te = tc["te_teacher"][:, t_idx].astype(np.float64)
        w_pseudo_te = _curriculum_weights(tc["te_std"][:, t_idx].astype(np.float64), sch)
        keep_p = w_pseudo_te > 0.0
        y_all = train[target].to_numpy(dtype=np.float64)
        print(f"[pseudo_prod] Training 5-fold Prod Student for {target} (sch={sch}, var={var}, pseudo_rows={int(keep_p.sum())}/{len(test)})", flush=True)

        def _fit_prod_matrix(x_tr_m, x_te_m, n_est, linear_tree=False, dr_clip=None, r_tr=None, r_te=None):
            fold_te = []
            for f in va_split["folds"]:
                fi = f["fit_idx"].to_numpy()
                fi = fi[np.isfinite(y_all[fi])]
                yf = (y_all[fi] - r_tr[fi]) if r_tr is not None else y_all[fi]
                yp = (y_pseudo_te[keep_p] - r_te[keep_p]) if r_te is not None else y_pseudo_te[keep_p]
                x_comb = pd.concat([x_tr_m.loc[fi], x_te_m.iloc[np.where(keep_p)[0]]], axis=0)
                y_comb = np.concatenate([yf, yp])
                sw = np.concatenate([np.ones(len(fi), dtype=np.float32), w_pseudo_te[keep_p].astype(np.float32)])
                if dr_clip is not None:
                    tr_sub = tr_out[fi]
                    te_sub = te_out[keep_p]
                    dr_w = _compute_temp_density_weights(np.concatenate([tr_sub, te_sub]), te_out, dr_clip[0], dr_clip[1])
                    sw = (sw * dr_w).astype(np.float32)
                mdl = _make_lgb_regressor(
                    n_estimators=n_est, colsample=0.7, n_jobs=args.n_jobs,
                    linear_tree=linear_tree, lt_objective="huber" if linear_tree else "regression_l1",
                    lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0,
                )
                mdl.fit(x_comb, y_comb, sample_weight=sw)
                p = mdl.predict(x_te_m).astype(np.float64)
                if r_te is not None:
                    p = p + r_te
                fold_te.append(_safe_clip_target(p, target))
            return np.mean(np.stack(fold_te, axis=0), axis=0)

        exog_cols_t = list(routed_cols[target])
        s2_cols_t = get_s2_cols(target, "daga_in_temp" if target == "indoor_temperature" else "daga_clean", False, "nohh_heat")

        if target == "indoor_temperature":
            ep_in = E1_COLS + E2_COLS + E3_COLS + E4_COLS
            xt_tr = pd.concat([x_tr_exog[exog_cols_t], views["d_va_tr"][s2_cols_t], views["ep_va_tr"][ep_in]], axis=1)
            xt_te = pd.concat([x_te_exog[exog_cols_t], views["d_va_te"][s2_cols_t], views["ep_va_te"][ep_in]], axis=1)
            p_c = _fit_prod_matrix(xt_tr, xt_te, budgets["c07_va"])
            p_d = _fit_prod_matrix(xt_tr, xt_te, budgets["dr_va"], dr_clip=(0.3, 3.0))
            stu_te = 0.8 * p_c + 0.2 * p_d
            p25_te_in = np.load(p25_dir / "p25_champion_oof.npz")["test_preds"][:, 0].astype(np.float64)
            dir_te = (0.5 * stu_te + 0.5 * p25_te_in) if "mix50" in var else stu_te
            prod_out[f"{target}_te_direct"] = dir_te.astype(np.float32)
            # Re-Kalman happens in assemble cleanly! Also store pure KalmanT mix weight info
            prod_log[target] = {"accepted": True, "win": win}

        elif target == "cooling_energy":
            ep_c = E1_COLS + E2_COLS + ["prev_float_steps", "prev_float_cum_drift"]
            xt_tr = pd.concat([x_tr_exog[exog_cols_t], views["d_va_tr"][s2_cols_t], views["ep_va_tr"][ep_c]], axis=1)
            xt_te = pd.concat([x_te_exog[exog_cols_t], views["d_va_te"][s2_cols_t], views["ep_va_te"][ep_c]], axis=1)
            stu_te = np.where(views["s1_va_te_pr"][:, 0] >= 0.40, _fit_prod_matrix(xt_tr, xt_te, budgets["va"]), 0.0)
            fin_te = (0.5 * stu_te + 0.5 * y_pseudo_te) if "mix50" in var else stu_te
            prod_out[f"{target}_te"] = fin_te.astype(np.float32)
            prod_log[target] = {"accepted": True, "win": win}

        elif target == "heating_energy":
            heat_tau = float(json.loads((p3_dir / "sym_heat_summary.json").read_text())["gate1b_winner"]["tau"])
            s1_va_tr_base, s1_va_pr_base, s1_va_te_base, s1_va_te_pr_base, _, _ = _load_s1_with_nohh(s2_dir, len(train))
            s1h = np.load(p3_dir / "s1_heat_nohh_pure.npz")
            s_tr_sym = s1_va_tr_base.copy()
            s_tr_sym[s1h["q1_idx"], 2] = s1h["q1_oof"]; s_tr_sym[s1h["q23_idx"], 2] = s1h["q23_oof"]
            s_te_sym = s1_va_te_base.copy(); s_te_sym[:, 2] = s1h["test_mean"]
            comb_h = pd.concat([train, test], ignore_index=True)
            s_comb = np.vstack([s_tr_sym, s_te_sym])
            d_c = _compute_s1_v2_derived(s_comb, np.vstack([s1_va_pr_base, s1_va_te_pr_base]), comb_h, heat_prob_col="s1_p_heat_nohh")
            ep_c, _, _ = build_episode_features(comb_h, s_comb, np.concatenate([s1_va_pr_base[:, 0], s1_va_te_pr_base[:, 0]]), np.concatenate([s1_va_pr_base[:, 1], s1_va_te_pr_base[:, 1]]))
            tc_idx_h = comb_h.index[len(train):]
            d_tr_h = d_c.loc[train.index].reset_index(drop=True).set_axis(train.index)
            d_te_h = d_c.loc[tc_idx_h].reset_index(drop=True).set_axis(test.index)
            ep_tr_h = ep_c.loc[train.index].reset_index(drop=True).set_axis(train.index)
            ep_te_h = ep_c.loc[tc_idx_h].reset_index(drop=True).set_axis(test.index)

            ep_h = E1_COLS + E3_COLS + ["prev_float_steps", "prev_float_cum_drift"]
            ex_lt = _select_lt_cols(exog_cols_t, lt_compact=False)
            s2_lt = _select_lt_cols(s2_cols_t, lt_compact=False)
            xt_tr = pd.concat([x_tr_exog[exog_cols_t], d_tr_h[s2_cols_t], ep_tr_h[ep_h]], axis=1)
            xt_te = pd.concat([x_te_exog[exog_cols_t], d_te_h[s2_cols_t], ep_te_h[ep_h]], axis=1)
            xl_tr = pd.concat([x_tr_exog[ex_lt], d_tr_h[s2_lt], ep_tr_h[EP_HEAT_LT_COLS]], axis=1)
            xl_te = pd.concat([x_te_exog[ex_lt], d_te_h[s2_lt], ep_te_h[EP_HEAT_LT_COLS]], axis=1)
            p1 = _fit_prod_matrix(xt_tr, xt_te, budgets["h07_va"])
            p2 = _fit_prod_matrix(xl_tr, xl_te, budgets["hlt_va"], linear_tree=True)
            stu_te = np.where(views["s1_va_te_pr"][:, 1] >= heat_tau, 0.5 * p1 + 0.5 * p2, 0.0)
            fin_te = (0.5 * stu_te + 0.5 * y_pseudo_te) if "mix50" in var else stu_te
            prod_out[f"{target}_te"] = fin_te.astype(np.float32)
            prod_log[target] = {"accepted": True, "win": win}

        elif target == "fan_energy":
            rfan = np.load(p3_dir / "refresh_fan_oof.npz")
            symh = np.load(p3_dir / "sym_heat_oof.npz")
            kal = np.load(p3_dir / "kalman_v2_preds.npz")
            s1h = np.load(p3_dir / "s1_heat_nohh_pure.npz")
            p25 = np.load(p25_dir / "p25_champion_oof.npz")
            va1 = np.load(s2_dir / "s1_calib_v2_va_q1.npz"); va23 = np.load(s2_dir / "s1_calib_v2_va_q23.npz")
            nh1 = np.load(s2_dir / "s1_heat_prob_nohh_va_q1.npz"); nh23 = np.load(s2_dir / "s1_heat_prob_nohh_va_q23.npz")
            n_tr = len(train); va_idx = tc["va_idx"]; q23_idx = va23["q23_idx"]
            up_va = np.full((n_tr, 3), np.nan, dtype=np.float32)
            up_va[va_idx, 0] = kal["win_va"]; up_va[va_idx, 1] = p25["va_oof"][:, 1]; up_va[va_idx, 2] = symh["win_va"]
            up_va[q23_idx, 0] = va23["q23_oof"][:, 0]; up_va[q23_idx, 1] = np.where(va23["q23_prob"][:, 0] >= 0.40, va23["q23_oof"][:, 1], 0.0); up_va[q23_idx, 2] = np.where(nh23["q23_prob_nohh"] >= 0.35, s1h["q23_oof"], 0.0)
            up_te = np.column_stack([kal["win_te"], p25["test_preds"][:, 1], symh["win_te"]]).astype(np.float32)
            pr_va = np.full((n_tr, 2), np.nan, dtype=np.float32)
            pr_va[va_idx, 0] = va1["q1_prob"][:, 0]; pr_va[va_idx, 1] = nh1["q1_prob_nohh"]; pr_va[q23_idx, 0] = va23["q23_prob"][:, 0]; pr_va[q23_idx, 1] = nh23["q23_prob_nohh"]
            pr_te = np.column_stack([va1["test_prob_mean"][:, 0], nh1["test_prob_nohh_mean"]]).astype(np.float32)

            combined = pd.concat([train, test], ignore_index=True)
            x_base_c, base_cols = build_v2_nodoy_base(combined)
            d_c = _build_s3_derived(np.vstack([up_va, up_te]), np.vstack([pr_va, pr_te]), np.concatenate([rfan["fp_va_full"], rfan["fp_te"]]), combined)
            t_c_idx = combined.index[n_tr:]
            wp_c = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS) + list(PHYS_S3_COLS)
            np_c = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS)
            xw_tr = pd.concat([x_base_c.loc[train.index, base_cols], d_c.loc[train.index, wp_c]], axis=1)
            xw_te = pd.concat([x_base_c.loc[t_c_idx, base_cols].reset_index(drop=True).set_axis(test.index), d_c.loc[t_c_idx, wp_c].reset_index(drop=True).set_axis(test.index)], axis=1)
            xn_tr = pd.concat([x_base_c.loc[train.index, base_cols], d_c.loc[train.index, np_c]], axis=1)
            xn_te = pd.concat([x_base_c.loc[t_c_idx, base_cols].reset_index(drop=True).set_axis(test.index), d_c.loc[t_c_idx, np_c].reset_index(drop=True).set_axis(test.index)], axis=1)
            pr_f = _fit_prod_matrix(xw_tr, xw_te, budgets["res_va"], r_tr=rfan["fp_va_full"], r_te=rfan["fp_te"])
            pd_f = _fit_prod_matrix(xn_tr, xn_te, budgets["dir_va"])
            raw_f = 0.7 * pr_f + 0.3 * pd_f
            g_f = np.where(rfan["p_pos_te"] < 0.20, 0.0, np.where(rfan["p_sat30_te"] >= 0.65, 30.0, raw_f))
            stu_te = np.clip(np.round(g_f * 4.0) / 4.0, 0.0, 30.0)
            fin_te = np.clip(np.round((0.5 * stu_te + 0.5 * y_pseudo_te) * 4.0) / 4.0, 0.0, 30.0) if "mix50" in var else stu_te
            prod_out[f"{target}_te"] = fin_te.astype(np.float32)
            prod_log[target] = {"accepted": True, "win": win}

    np.savez(p3_dir / "pseudo_prod_preds.npz", **prod_out)
    (p3_dir / "pseudo_prod_summary.json").write_text(json.dumps({"prod_log": prod_log, "elapsed_sec": round(time.time() - t0, 2)}, indent=2, ensure_ascii=False))
    print(f"[DONE pseudo_prod] keys={list(prod_out.keys())} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Mode 4B: Assemble Final P3 Kalman-Backbone Champion & Export Submissions
# ---------------------------------------------------------------------------
def run_assemble(args: argparse.Namespace) -> None:
    """Assemble final P3 Champion, run full Kalman/Audit-B/cold-tail verification, and export validated CSVs."""
    t0 = time.time()
    work_root = Path(args.work_root)
    p25_dir = work_root / "p25_work"
    p3_dir = work_root / "p3_work"

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    tc = np.load(p3_dir / "teacher_committee.npz")
    va_idx, vc_idx = tc["va_idx"], tc["vc_idx"]
    y_va = train.loc[va_idx, TARGETS].to_numpy(dtype=np.float64)
    y_vc = train.loc[vc_idx, TARGETS].to_numpy(dtype=np.float64)

    # Wave 1-2 Symmetry+Kalman only baseline
    sym_va = tc["va_teacher"].astype(np.float32).copy()
    sym_vasm = tc["vasm_teacher"].astype(np.float32).copy()
    sym_vc = tc["vc_teacher"].astype(np.float32).copy()
    sym_te = tc["te_teacher"].astype(np.float32).copy()

    # Final P3 Champion integrating any accepted Step 3 targets
    p3_va = sym_va.copy()
    p3_vasm = sym_vasm.copy()
    p3_vc = sym_vc.copy()
    p3_te = sym_te.copy()

    prod_p = p3_dir / "pseudo_prod_preds.npz"
    prod = np.load(prod_p) if prod_p.exists() else None
    pseudo_accepted = {}

    for t_idx, target in enumerate(TARGETS):
        gp = p3_dir / f"pseudo_gate_{target}.json"
        if not gp.exists():
            pseudo_accepted[target] = False
            continue
        gate = json.loads(gp.read_text())
        win_g = gate.get("winner", {})
        base_g = gate.get("teacher_baseline", {})
        vasm_ok = float(win_g.get("vasm", 1e9)) <= float(base_g.get("vasm", -1e9)) + 0.002
        if args.ignore_pseudo or (not gate["accepted"]) or (not vasm_ok) or (prod is None):
            pseudo_accepted[target] = False
            continue

        goof = np.load(p3_dir / f"pseudo_gate_{target}_oof.npz")
        p3_va[:, t_idx] = goof["win_va"]
        p3_vasm[:, t_idx] = goof["win_vasm"]
        p3_vc[:, t_idx] = goof["win_vc"]
        pseudo_accepted[target] = True

        if target == "indoor_temperature" and prod is not None and "indoor_temperature_te_direct" in prod:
            win = gate["winner"]
            # Re-run winning Kalman v2 Anchor on Test Q4 Direct prediction!
            dates_tr = pd.to_datetime(train["timestamp"], utc=True)
            kal_meta = json.loads((p3_dir / "kalman_v2_ablation.json").read_text())["gate1a_winner"]
            use_nohh = "nohh" in kal_meta["variant"] and "blend" not in kal_meta["variant"]
            is_blend_k = "blend" in kal_meta["variant"]
            use_p25ep = "p25ep" in kal_meta["variant"]
            lam_pair = (float(kal_meta["lam"][0]), float(kal_meta["lam"][1]))
            alpha_dt = float(kal_meta.get("alpha_dt", 1.0))
            x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
            in_cols = routed_cols["indoor_temperature"]
            x_tr_nohh = make_symmetric_nohh_df(x_tr_exog, in_cols, train["household_id"], region_map, True, True)
            x_te_nohh = make_symmetric_nohh_df(x_te_exog, in_cols, test["household_id"], region_map, True, True)
            x_tr_k = x_tr_nohh if use_nohh else x_tr_exog[in_cols]
            x_te_k = x_te_nohh if use_nohh else x_te_exog[in_cols]
            x_tr_kb = x_tr_nohh if is_blend_k else None
            x_te_kb = x_te_nohh if is_blend_k else None
            _, _, _, _, _, _, ch_vc, ch_te = _prepare_kalman_upstream_arrays(work_root, train, test, use_p25_ch=use_p25ep)
            ep_kal_cols = EP_KAL_COLS if use_p25ep else None
            views = _build_all_episode_views(train, test, work_root / "s2_work")
            any_act_te = ((views["ep_va_te"]["cool_ep_active"].to_numpy() > 0.5) | (views["ep_va_te"]["heat_ep_active"].to_numpy() > 0.5))

            df_tr_s = pd.DataFrame({
                "orig_pos": np.arange(len(train), dtype=np.int64),
                "household_id": train["household_id"].to_numpy(dtype=np.int32),
                "ts": dates_tr,
                "Outdoor_Temperature": train["Outdoor_Temperature"].to_numpy(dtype=np.float64),
                "Indoor_CoolSetpoint": train["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64),
                "Indoor_HeatSetpoint": train["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64),
                "indoor_temperature": train["indoor_temperature"].to_numpy(dtype=np.float64),
                "s1_cool": ch_vc[:, 0], "s1_heat": ch_vc[:, 1],
            }, index=train.index)
            if ep_kal_cols:
                for c in ep_kal_cols:
                    df_tr_s[c] = views["ep_vc_tr"][c].to_numpy(dtype=np.float32)
            df_tr_s = df_tr_s.sort_values(["household_id", "ts"]).copy()
            dt_m = df_tr_s.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
            df_tr_s["consec"] = (dt_m == 30.0).to_numpy()
            df_tr_s["t_prev"] = df_tr_s.groupby("household_id")["indoor_temperature"].shift(1).to_numpy(dtype=np.float64)
            fit_all = df_tr_s["consec"].to_numpy() & df_tr_s["indoor_temperature"].notna().to_numpy() & df_tr_s["t_prev"].notna().to_numpy()
            sub_all = df_tr_s.loc[fit_all]
            mdl_full = _fit_kalman_dt_model(sub_all, x_tr_k.loc[sub_all["orig_pos"].to_numpy()], sub_all["t_prev"].to_numpy(dtype=np.float64), sub_all["indoor_temperature"].to_numpy(dtype=np.float64), ep_kal_cols, args.n_jobs, 43)
            mdl_full.set_params(n_jobs=1)
            mdl_full_b = None
            if is_blend_k and x_tr_kb is not None:
                mdl_full_b = _fit_kalman_dt_model(sub_all, x_tr_kb.loc[sub_all["orig_pos"].to_numpy()], sub_all["t_prev"].to_numpy(dtype=np.float64), sub_all["indoor_temperature"].to_numpy(dtype=np.float64), ep_kal_cols, args.n_jobs, 43)
                mdl_full_b.set_params(n_jobs=1)
            tr_last = df_tr_s.groupby("household_id").last()
            init_q4 = np.array([float(tr_last.loc[h, "indoor_temperature"]) for h in range(1, 201)], dtype=np.float64)

            df_te_s = pd.DataFrame({
                "orig_pos": np.arange(len(test), dtype=np.int64),
                "household_id": test["household_id"].to_numpy(dtype=np.int32),
                "ts": pd.to_datetime(test["timestamp"], utc=True),
                "Outdoor_Temperature": test["Outdoor_Temperature"].to_numpy(dtype=np.float64),
                "Indoor_CoolSetpoint": test["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64),
                "Indoor_HeatSetpoint": test["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64),
                "s1_cool": ch_te[:, 0], "s1_heat": ch_te[:, 1],
                "direct_in": prod["indoor_temperature_te_direct"].astype(np.float64),
                "any_act": any_act_te,
            }, index=test.index)
            if ep_kal_cols:
                for c in ep_kal_cols:
                    df_te_s[c] = views["ep_va_te"][c].to_numpy(dtype=np.float32)
            df_te_s = df_te_s.sort_values(["household_id", "ts"]).copy()
            te_ord = df_te_s["orig_pos"].to_numpy()
            df_te_s = df_te_s.reset_index(drop=True)
            xb_te = x_te_kb.iloc[te_ord].reset_index(drop=True) if (mdl_full_b is not None and x_te_kb is not None) else None
            mb_te = [mdl_full_b] if mdl_full_b is not None else None
            if kal_meta["variant"] == "kal_blend_p25ep" and mb_te is not None and xb_te is not None:
                pm_qa, _ = _run_kalman_rollout_fast(df_te_s, x_te_k.iloc[te_ord].reset_index(drop=True), init_q4, df_te_s["direct_in"].to_numpy(), [mdl_full], [lam_pair], ep_cols=ep_kal_cols, any_act_arr=df_te_s["any_act"].to_numpy())
                pm_qb, _ = _run_kalman_rollout_fast(df_te_s, xb_te, init_q4, df_te_s["direct_in"].to_numpy(), mb_te, [lam_pair], ep_cols=ep_kal_cols, any_act_arr=df_te_s["any_act"].to_numpy())
                q4_k = np.empty(len(test), dtype=np.float32)
                q4_k[te_ord] = (alpha_dt * pm_qa[lam_pair] + (1.0 - alpha_dt) * pm_qb[lam_pair]).astype(np.float32)
            else:
                pm_q4, _ = _run_kalman_rollout_fast(
                    df_te_s, x_te_k.iloc[te_ord].reset_index(drop=True), init_q4, df_te_s["direct_in"].to_numpy(),
                    [mdl_full], [lam_pair], ep_cols=ep_kal_cols, any_act_arr=df_te_s["any_act"].to_numpy(),
                    mdl_b_list=mb_te, x_future_exog_b=xb_te, ep_cols_b=ep_kal_cols if is_blend_k else None, alpha_a=alpha_dt,
                )
                q4_k = np.empty(len(test), dtype=np.float32)
                q4_k[te_ord] = pm_q4[lam_pair].astype(np.float32)
            if "mix50kalT" in win["variant"]:
                q4_k = (0.5 * q4_k + 0.5 * sym_te[:, 0]).astype(np.float32)
            p3_te[:, 0] = q4_k if ("kal" in win["variant"]) else prod["indoor_temperature_te_direct"]
        elif prod is not None and f"{target}_te" in prod:
            p3_te[:, t_idx] = prod[f"{target}_te"]

    def _scores_block(va_mat, vasm_mat, vc_mat, te_mat):
        va_s = {t: round(_mae(y_va[:, i], va_mat[:, i]), 5) for i, t in enumerate(TARGETS)}
        sm_s = {t: round(_mae(y_va[:, i], vasm_mat[:, i]), 5) for i, t in enumerate(TARGETS)}
        vc_s = {t: round(_mae(y_vc[:, i], vc_mat[:, i]), 5) for i, t in enumerate(TARGETS)}
        for sc in [va_s, sm_s, vc_s]:
            sc["weighted_mae"] = round(sum(sc[t] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)
        te_df = pd.DataFrame(te_mat, index=test.index, columns=TARGETS)
        ab = compute_audit_b_detailed(train, test, te_df, region_map)
        te_out = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
        lt2 = np.isfinite(te_out) & (te_out < 2.0)
        return {
            "view_a": va_s,
            "vasm": sm_s,
            "view_c": vc_s,
            "audit_b": ab,
            "test_means": {t: round(float(te_df[t].mean()), 5) for t in TARGETS},
            "test_lt2f_means": {t: round(float(te_df.loc[lt2, t].mean()), 4) for t in TARGETS},
        }, te_df

    sym_metrics, sym_te_df = _scores_block(sym_va, sym_vasm, sym_vc, sym_te)
    p3_metrics, p3_te_df = _scores_block(p3_va, p3_vasm, p3_vc, p3_te)

    # Export validated submissions cleanly
    exported = []
    if args.export_submissions:
        sample_sub = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
        sub_dir = ROOT / "submissions"
        p_champ = sub_dir / "lightgbm_p3_kalman_champion.csv"
        out_c = build_and_validate_submission(test, p3_te_df, sample_sub)
        assert out_c["indoor_temperature"].between(50.0, 95.0).all()
        assert (out_c["fan_energy"] <= 30.0).all()
        tick_err = float(np.max(np.abs(out_c["fan_energy"] * 4.0 - np.round(out_c["fan_energy"] * 4.0))))
        assert tick_err < 1e-6, f"Fan tick violation: {tick_err}"
        out_c.to_csv(p_champ, index=False)
        exported.append(str(p_champ))

        if any(pseudo_accepted.values()):
            p_sym = sub_dir / "lightgbm_p3_kalman_sym_only.csv"
            out_s = build_and_validate_submission(test, sym_te_df, sample_sub)
            assert out_s["indoor_temperature"].between(50.0, 95.0).all()
            out_s.to_csv(p_sym, index=False)
            exported.append(str(p_sym))

    np.savez(p3_dir / "p3_champion_oof.npz", va_idx=va_idx, va_oof=p3_va, vasm_oof=p3_vasm, vc_idx=vc_idx, vc_oof=p3_vc, test_preds=p3_te)
    summary = {
        "p25_kalman_benchmark": {"view_a": LOCKED_P25_VA, "view_c_kalman": LOCKED_P25_VC_KALMAN},
        "pseudo_accepted": pseudo_accepted,
        "fallback_needed": not any(pseudo_accepted.values()),
        "sym_only_metrics": sym_metrics,
        "p3_champion_metrics": p3_metrics,
        "exported_submissions": exported,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (p3_dir / "p3_champion_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n" + "=" * 92)
    print(f"[P3 ASSEMBLE COMPLETE] pseudo_accepted={pseudo_accepted}")
    print(f"  P2.5 Benchmark  : VA={LOCKED_P25_VA['weighted_mae']:.5f} | VC_Kal={LOCKED_P25_VC_KALMAN['weighted_mae']:.5f}")
    print(f"  Wave 1-2 SymOnly: VA={sym_metrics['view_a']['weighted_mae']:.5f} | VASM={sym_metrics['vasm']['weighted_mae']:.5f} | VC={sym_metrics['view_c']['weighted_mae']:.5f}")
    print(f"  P3 Champion     : VA={p3_metrics['view_a']['weighted_mae']:.5f} | VASM={p3_metrics['vasm']['weighted_mae']:.5f} | VC={p3_metrics['view_c']['weighted_mae']:.5f}")
    print(f"  Audit B Heat 30-50F: Q1vsNQ1={p3_metrics['audit_b']['q1_vs_nonq1_30_50f']['heating_energy']} | Q1vsJS89={p3_metrics['audit_b']['q1_vs_junsep89_30_50f']['heating_energy']}")
    print(f"  Exported={exported}")
    print("=" * 92, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["verify", "kalman_v2", "s1_heat_nohh", "sym_heat", "refresh_fan", "build_teacher", "pseudo_gate", "pseudo_prod", "assemble"],
        default="verify",
    )
    parser.add_argument(
        "--kalman-variant",
        choices=["all", "kal_v1_repro", "kal_v2_nohh", "kal_v2_p25ep", "kal_v2_p25ep_nohh", "merge"],
        default="all",
    )
    parser.add_argument("--work-root", type=str, default=str(DEFAULT_SCRATCH_ROOT))
    parser.add_argument("--target", type=str, choices=TARGETS, default="heating_energy")
    parser.add_argument("--export-submissions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ignore-pseudo", action="store_true", default=False)
    parser.add_argument("--heat-variant", choices=list(HEAT_VARIANTS), default="base", help="P2 variant for sym_heat nohh base models")
    parser.add_argument("--cold-view", action="store_true", default=False, help="sym_heat: also score the <25F cold-tail extrapolation view")
    parser.add_argument("--n-jobs", type=int, default=36)
    args = parser.parse_args()

    wroot = Path(args.work_root)
    refresh_locked_p25(wroot)
    if args.mode == "verify":
        run_verify(wroot)
    elif args.mode == "kalman_v2":
        run_kalman_v2(args)
    elif args.mode == "s1_heat_nohh":
        run_s1_heat_nohh(args)
    elif args.mode == "sym_heat":
        run_sym_heat(args)
    elif args.mode == "refresh_fan":
        run_refresh_fan(args)
    elif args.mode == "build_teacher":
        run_build_teacher(args)
    elif args.mode == "pseudo_gate":
        run_pseudo_gate(args)
    elif args.mode == "pseudo_prod":
        run_pseudo_prod(args)
    elif args.mode == "assemble":
        run_assemble(args)


if __name__ == "__main__":
    main()
