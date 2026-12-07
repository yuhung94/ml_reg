"""P2.5 Episode / Cycle-Reset Trajectory Modeling (Layer 1 Features + Layer 2 Closed-Loop Rollout)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, WEIGHTS
    from compare_viewa_splits import TAES_CFG, build_and_validate_submission, compare_predictions
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from dag_p2_stage2 import (
        S1_PROB_NOHH_COLS,
        _assemble_kalman_ar_matrix,
        _cold_q4_sanity_stats,
        _compute_s1_v2_derived,
        _eval_split_taes_flexible,
        _load_s1_v2_arrays,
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
        _build_leakfree_fan_phys,
        _build_s3_derived,
        _eval_stage3_split,
        _fit_boundary_classifiers,
        _fit_fan_params_ext,
        _prepare_meta,
    )
    from hvac_stage1_features import build_v2_nodoy_base
    from stage1_ablation import compute_audit_b_test_gap
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS
    from src.compare_viewa_splits import TAES_CFG, build_and_validate_submission, compare_predictions
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.dag_p2_stage2 import (
        S1_PROB_NOHH_COLS,
        _assemble_kalman_ar_matrix,
        _cold_q4_sanity_stats,
        _compute_s1_v2_derived,
        _eval_split_taes_flexible,
        _load_s1_v2_arrays,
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
        _build_leakfree_fan_phys,
        _build_s3_derived,
        _eval_stage3_split,
        _fit_boundary_classifiers,
        _fit_fan_params_ext,
        _prepare_meta,
    )
    from src.hvac_stage1_features import build_v2_nodoy_base
    from src.stage1_ablation import compute_audit_b_test_gap


DEFAULT_SCRATCH_ROOT = Path(
    "/home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch"
)

# Locked Stage 3 Champion benchmarks (View A & View C Direct)
LOCKED_S3_VA = {
    "indoor_temperature": 0.87358,
    "cooling_energy": 0.43489,
    "heating_energy": 2.09546,
    "fan_energy": 2.50290,
    "weighted_mae": 1.35608,
}
LOCKED_S3_VC = {
    "indoor_temperature": 0.97981,
    "cooling_energy": 2.79005,
    "heating_energy": 0.08486,
    "fan_energy": 3.46081,
    "weighted_mae": 1.65907,
}
LOCKED_S3_VC_KALMAN = 1.64682


def refresh_locked_s3(work_root: Path) -> None:
    """Recompute LOCKED_S3_VA/VC from the Stage 3 champion under ``work_root`` (in place).

    The hard-coded values are those of the recorded champion; a re-evaluation root
    (e.g. ES_MODE=inner) has its own Stage 3 champion, and P2.5 gates must compare
    against that. Values are rounded to 5 decimals like the recorded ones.
    """
    p = Path(work_root) / "s3_work" / "stage3_all4_champion_oof.npz"
    if not p.exists():
        return
    z = np.load(p)
    y = pd.read_csv(ROOT / "data/raw/train.csv", usecols=TARGETS)[TARGETS].to_numpy(np.float64)
    for locked, idx, oof in ((LOCKED_S3_VA, z["va_idx"], z["va_oof"]), (LOCKED_S3_VC, z["vc_idx"], z["vc_oof"])):
        yy = y[idx]
        for j, t in enumerate(TARGETS):
            m = np.isfinite(yy[:, j])
            locked[t] = round(float(np.abs(yy[m, j] - oof[m, j]).mean()), 5)
        locked["weighted_mae"] = round(sum(locked[t] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)
    print(f"[locked S3 from {p}] VA={LOCKED_S3_VA} VC={LOCKED_S3_VC}", flush=True)

E1_COLS = [
    "sp_step",
    "sp_steps_to_next",
    "sp_seg_len",
    "sp_frac_pos",
    "sp_csp_jump_start",
    "sp_hsp_jump_start",
    "sp_csp_jump_next",
    "sp_hsp_jump_next",
    "sp_out_delta_since_start",
    "sp_cum_out_minus_csp",
    "sp_cum_hsp_minus_out",
]

E2_COLS = [
    "cool_ep_active",
    "cool_ep_step",
    "cool_ep_steps_to_end",
    "cool_ep_frac_pos",
    "cool_ep_cum_s1_cool_prev",
    "cool_ep_mean_s1_cool_prev",
    "cool_ep_init_debt",
    "cool_ep_prev_s1_cool",
]

E3_COLS = [
    "heat_ep_active",
    "heat_ep_step",
    "heat_ep_steps_to_end",
    "heat_ep_frac_pos",
    "heat_ep_cum_s1_heat_prev",
    "heat_ep_mean_s1_heat_prev",
    "heat_ep_init_debt",
    "heat_ep_prev_s1_heat",
]

E4_COLS = [
    "float_ep_active",
    "float_ep_step",
    "float_ep_steps_to_next_on",
    "float_ep_last_mode",
    "float_ep_start_temp_anchor",
    "float_ep_cum_out_drift",
    "prev_float_steps",
    "prev_float_cum_drift",
]

EP_HEAT_LT_COLS = [
    "sp_step",
    "sp_steps_to_next",
    "sp_hsp_jump_start",
    "sp_hsp_jump_next",
    "sp_cum_hsp_minus_out",
    "heat_ep_step",
    "heat_ep_cum_s1_heat_prev",
    "heat_ep_init_debt",
    "prev_float_steps",
    "prev_float_cum_drift",
]

EP_FAN_COLS = [
    "sp_step",
    "sp_steps_to_next",
    "sp_frac_pos",
    "sp_csp_jump_start",
    "sp_hsp_jump_start",
    "cool_ep_step",
    "cool_ep_frac_pos",
    "heat_ep_step",
    "heat_ep_frac_pos",
    "float_ep_step",
    "prev_float_steps",
    "cum_hat_cool_ep_prev",
    "cum_hat_heat_ep_prev",
    "hat_cool_prev_step",
    "hat_heat_prev_step",
]


def _run_mode_episodes(
    consec: np.ndarray,
    trig_sp: np.ndarray,
    prob: np.ndarray,
    s1_e: np.ndarray,
    sp_arr: np.ndarray,
    s1_in: np.ndarray,
    mode: str,
) -> dict[str, np.ndarray]:
    """Compute leak-free causal + segment-length hysteresis active episode arrays."""
    n = len(consec)
    ep_id = np.zeros(n, dtype=np.int32)
    ep_active = np.zeros(n, dtype=np.float32)
    ep_step_raw = np.full(n, -1, dtype=np.int32)
    ep_cum_prev = np.zeros(n, dtype=np.float32)
    ep_mean_prev = np.zeros(n, dtype=np.float32)
    ep_init_debt = np.zeros(n, dtype=np.float32)
    ep_prev_e = np.zeros(n, dtype=np.float32)

    cur_id = 0
    in_ep = False
    sil_cnt = 99
    step = -1
    cum_e = 0.0
    debt0 = 0.0
    is_cool = mode == "cool"

    for i in range(n):
        c_i = bool(consec[i])
        t_i = bool(trig_sp[i])
        p_i = float(prob[i])

        if not c_i:
            in_ep = False
            sil_cnt = 99
            step = -1
            cum_e = 0.0
        elif t_i and in_ep:
            # Schedule/Setpoint step resets running episode accumulator
            in_ep = False
            sil_cnt = 99
            step = -1
            cum_e = 0.0

        if p_i >= 0.20:
            if not in_ep:
                in_ep = True
                cur_id += 1
                step = 0
                cum_e = 0.0
                t0_in = float(s1_in[i - 1]) if c_i else float(s1_in[i])
                debt0 = (t0_in - float(sp_arr[i])) if is_cool else (float(sp_arr[i]) - t0_in)
            else:
                step += 1
            sil_cnt = 0
        else:
            if in_ep:
                if p_i < 0.10:
                    sil_cnt += 1
                if sil_cnt >= 2:
                    in_ep = False
                    step = -1
                    cum_e = 0.0
                else:
                    step += 1

        if in_ep:
            ep_id[i] = cur_id
            ep_active[i] = 1.0
            ep_step_raw[i] = step
            ep_cum_prev[i] = float(cum_e)
            ep_mean_prev[i] = float(cum_e / step) if step > 0 else 0.0
            ep_init_debt[i] = float(debt0)
            ep_prev_e[i] = float(s1_e[i - 1]) if (step > 0 and c_i) else 0.0
            cum_e += float(s1_e[i])

    # Backward pass for remaining steps and fractional position within active episode
    ep_steps_to_end = np.full(n, -1.0, dtype=np.float32)
    ep_frac_pos = np.full(n, -1.0, dtype=np.float32)
    rem = -1
    tot_len = 1
    for i in range(n - 1, -1, -1):
        eid = ep_id[i]
        if eid == 0:
            rem = -1
            continue
        if i == n - 1 or ep_id[i + 1] != eid or not consec[i + 1]:
            rem = 0
            tot_len = int(ep_step_raw[i]) + 1
        else:
            rem += 1
        ep_steps_to_end[i] = float(min(rem, 48))
        ep_frac_pos[i] = float(ep_step_raw[i] / max(tot_len - 1, 1))

    ep_step = np.where(ep_step_raw >= 0, np.minimum(ep_step_raw, 48), -1).astype(np.float32)
    return {
        "ep_id": ep_id,
        "active": ep_active,
        "step": ep_step,
        "steps_to_end": ep_steps_to_end,
        "frac_pos": ep_frac_pos,
        "cum_prev": ep_cum_prev,
        "mean_prev": ep_mean_prev,
        "init_debt": ep_init_debt,
        "prev_e": ep_prev_e,
    }


def build_episode_features(
    frame: pd.DataFrame,
    s1_arr: np.ndarray,
    p_cool: np.ndarray,
    p_heat_nohh: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Build all 35 leak-free E1..E4 episode features aligned to frame.index, plus sorted meta.

    Returns:
      - ep_df: DataFrame (indexed by frame.index) with E1+E2+E3+E4 float32 columns
      - trig_sp_orig: boolean mask (aligned to frame.index) where setpoint/schedule/gap resets trigger
      - sort_order_df: DataFrame of sorted row order (`household_id`, `ts`, `consec`, `trig_sp`)
    """
    t0 = time.time()
    n = len(frame)
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    order = (
        pd.DataFrame({"household_id": frame["household_id"], "_ts": ts}, index=frame.index)
        .sort_values(["household_id", "_ts"])
    )
    ord_idx = order.index.to_numpy()

    hid = frame.loc[ord_idx, "household_id"].to_numpy(dtype=np.int32)
    ts_sec = (order["_ts"].to_numpy(dtype="datetime64[s]").astype(np.int64))
    sched_codes, _ = pd.factorize(frame.loc[ord_idx, "Schedule"].fillna("__NA__"), sort=False)
    sched = sched_codes.astype(np.int32)
    out_t = np.nan_to_num(frame.loc[ord_idx, "Outdoor_Temperature"].to_numpy(dtype=np.float64), nan=65.0)
    csp = np.nan_to_num(frame.loc[ord_idx, "Indoor_CoolSetpoint"].to_numpy(dtype=np.float64), nan=75.0)
    hsp = np.nan_to_num(frame.loc[ord_idx, "Indoor_HeatSetpoint"].to_numpy(dtype=np.float64), nan=68.0)

    # Strictly use s1 cols 0..2 ONLY (never col 3 s1_fan)
    pos_map = pd.Series(np.arange(n, dtype=np.int64), index=frame.index).loc[ord_idx].to_numpy()
    s1_in = s1_arr[pos_map, 0].astype(np.float64)
    s1_cool = np.maximum(s1_arr[pos_map, 1].astype(np.float64), 0.0)
    s1_heat = np.maximum(s1_arr[pos_map, 2].astype(np.float64), 0.0)
    pc = np.asarray(p_cool, dtype=np.float64)[pos_map]
    ph = np.asarray(p_heat_nohh, dtype=np.float64)[pos_map]

    consec = np.zeros(n, dtype=bool)
    consec[1:] = (hid[1:] == hid[:-1]) & ((ts_sec[1:] - ts_sec[:-1]) == 1800)

    trig_sp = np.ones(n, dtype=bool)
    trig_sp[1:] = (
        (~consec[1:])
        | (sched[1:] != sched[:-1])
        | (np.abs(csp[1:] - csp[:-1]) >= 0.5)
        | (np.abs(hsp[1:] - hsp[:-1]) >= 0.5)
    )

    # E1: Exogenous Schedule/Setpoint cycle clock
    sp_step_raw = np.zeros(n, dtype=np.int32)
    sp_csp_jump_start = np.zeros(n, dtype=np.float32)
    sp_hsp_jump_start = np.zeros(n, dtype=np.float32)
    sp_out_delta = np.zeros(n, dtype=np.float32)
    sp_cum_oc = np.zeros(n, dtype=np.float32)
    sp_cum_ho = np.zeros(n, dtype=np.float32)

    st = 0
    jc = 0.0
    jh = 0.0
    out0 = float(out_t[0])
    c_oc = 0.0
    c_ho = 0.0
    for i in range(n):
        if trig_sp[i]:
            st = 0
            out0 = float(out_t[i])
            c_oc = 0.0
            c_ho = 0.0
            if consec[i]:
                jc = float(csp[i] - csp[i - 1])
                jh = float(hsp[i] - hsp[i - 1])
            else:
                jc = 0.0
                jh = 0.0
        else:
            st += 1
        sp_step_raw[i] = st
        sp_csp_jump_start[i] = jc
        sp_hsp_jump_start[i] = jh
        sp_out_delta[i] = float(out_t[i] - out0)
        sp_cum_oc[i] = float(c_oc)
        sp_cum_ho[i] = float(c_ho)
        c_oc += (float(out_t[i]) - float(csp[i])) * 0.1
        c_ho += (float(hsp[i]) - float(out_t[i])) * 0.1

    sp_steps_to_next = np.zeros(n, dtype=np.float32)
    sp_seg_len = np.zeros(n, dtype=np.float32)
    sp_frac_pos = np.zeros(n, dtype=np.float32)
    sp_csp_jump_next = np.zeros(n, dtype=np.float32)
    sp_hsp_jump_next = np.zeros(n, dtype=np.float32)

    rem = 0
    seg_len = 1
    jn_c = 0.0
    jn_h = 0.0
    for i in range(n - 1, -1, -1):
        if i == n - 1 or trig_sp[i + 1]:
            rem = 0
            seg_len = int(sp_step_raw[i]) + 1
            if i < n - 1 and consec[i + 1]:
                jn_c = float(csp[i + 1] - csp[i])
                jn_h = float(hsp[i + 1] - hsp[i])
            else:
                jn_c = 0.0
                jn_h = 0.0
        else:
            rem += 1
        sp_steps_to_next[i] = float(min(rem, 96))
        sp_seg_len[i] = float(min(seg_len, 192))
        sp_frac_pos[i] = float(sp_step_raw[i] / max(seg_len - 1, 1))
        sp_csp_jump_next[i] = jn_c
        sp_hsp_jump_next[i] = jn_h

    sp_step = np.minimum(sp_step_raw, 96).astype(np.float32)

    # E2 & E3: Cooling & Symmetric Heating Episodes
    e2 = _run_mode_episodes(consec, trig_sp, pc, s1_cool, csp, s1_in, mode="cool")
    e3 = _run_mode_episodes(consec, trig_sp, ph, s1_heat, hsp, s1_in, mode="heat")

    # E4: Floating / Coasting Episode Memory
    any_act = (e2["active"] > 0.5) | (e3["active"] > 0.5)
    fl_active = np.zeros(n, dtype=np.float32)
    fl_step_raw = np.full(n, -1, dtype=np.int32)
    fl_last_mode = np.zeros(n, dtype=np.float32)
    fl_start_anchor = np.zeros(n, dtype=np.float32)
    fl_cum_drift = np.zeros(n, dtype=np.float32)
    prev_fl_steps = np.zeros(n, dtype=np.float32)
    prev_fl_drift = np.zeros(n, dtype=np.float32)

    cur_fl_step = -1
    cur_fl_cum = 0.0
    cur_anchor_T = 0.5 * (float(csp[0]) + float(hsp[0]))
    cur_last_mode = 0.0
    saved_fl_steps = 0.0
    saved_fl_drift = 0.0
    last_act_T = cur_anchor_T
    last_act_mode = 0.0
    was_floating = False

    for i in range(n):
        if not consec[i]:
            cur_fl_step = -1
            cur_fl_cum = 0.0
            cur_last_mode = 0.0
            cur_anchor_T = 0.5 * (float(csp[i]) + float(hsp[i]))
            saved_fl_steps = 0.0
            saved_fl_drift = 0.0
            last_act_T = float(s1_in[i])
            last_act_mode = 0.0
            was_floating = False

        if any_act[i]:
            if was_floating and consec[i]:
                saved_fl_steps = float(min(cur_fl_step + 1, 96))
                saved_fl_drift = float(cur_fl_cum)
            was_floating = False
            cur_fl_step = -1
            cur_fl_cum = 0.0
            fl_start_anchor[i] = float(s1_in[i])
            prev_fl_steps[i] = saved_fl_steps
            prev_fl_drift[i] = saved_fl_drift
            last_act_T = float(s1_in[i])
            if e3["active"][i] > 0.5 and (e2["active"][i] < 0.5 or ph[i] >= pc[i]):
                last_act_mode = 1.0
            else:
                last_act_mode = -1.0
        else:
            if not was_floating:
                cur_fl_step = 0
                cur_fl_cum = 0.0
                if consec[i]:
                    cur_anchor_T = last_act_T
                    cur_last_mode = last_act_mode
                else:
                    cur_anchor_T = float(s1_in[i])
                    cur_last_mode = 0.0
                saved_fl_steps = 0.0
                saved_fl_drift = 0.0
            else:
                cur_fl_step += 1
            was_floating = True
            cur_fl_cum += (float(out_t[i]) - cur_anchor_T) * 0.1
            fl_active[i] = 1.0
            fl_step_raw[i] = cur_fl_step
            fl_last_mode[i] = cur_last_mode
            fl_start_anchor[i] = float(cur_anchor_T)
            fl_cum_drift[i] = float(cur_fl_cum)

    fl_steps_to_next = np.full(n, -1.0, dtype=np.float32)
    rem_fl = -1
    for i in range(n - 1, -1, -1):
        if any_act[i]:
            rem_fl = -1
            continue
        if i == n - 1 or any_act[i + 1] or not consec[i + 1]:
            rem_fl = 0
        else:
            rem_fl += 1
        fl_steps_to_next[i] = float(min(rem_fl, 96))
    fl_step = np.where(fl_step_raw >= 0, np.minimum(fl_step_raw, 96), -1).astype(np.float32)

    sorted_df = pd.DataFrame(
        {
            # E1
            "sp_step": sp_step,
            "sp_steps_to_next": sp_steps_to_next,
            "sp_seg_len": sp_seg_len,
            "sp_frac_pos": sp_frac_pos,
            "sp_csp_jump_start": sp_csp_jump_start,
            "sp_hsp_jump_start": sp_hsp_jump_start,
            "sp_csp_jump_next": sp_csp_jump_next,
            "sp_hsp_jump_next": sp_hsp_jump_next,
            "sp_out_delta_since_start": sp_out_delta,
            "sp_cum_out_minus_csp": sp_cum_oc,
            "sp_cum_hsp_minus_out": sp_cum_ho,
            # E2
            "cool_ep_active": e2["active"],
            "cool_ep_step": e2["step"],
            "cool_ep_steps_to_end": e2["steps_to_end"],
            "cool_ep_frac_pos": e2["frac_pos"],
            "cool_ep_cum_s1_cool_prev": e2["cum_prev"],
            "cool_ep_mean_s1_cool_prev": e2["mean_prev"],
            "cool_ep_init_debt": e2["init_debt"],
            "cool_ep_prev_s1_cool": e2["prev_e"],
            # E3
            "heat_ep_active": e3["active"],
            "heat_ep_step": e3["step"],
            "heat_ep_steps_to_end": e3["steps_to_end"],
            "heat_ep_frac_pos": e3["frac_pos"],
            "heat_ep_cum_s1_heat_prev": e3["cum_prev"],
            "heat_ep_mean_s1_heat_prev": e3["mean_prev"],
            "heat_ep_init_debt": e3["init_debt"],
            "heat_ep_prev_s1_heat": e3["prev_e"],
            # E4
            "float_ep_active": fl_active,
            "float_ep_step": fl_step,
            "float_ep_steps_to_next_on": fl_steps_to_next,
            "float_ep_last_mode": fl_last_mode,
            "float_ep_start_temp_anchor": fl_start_anchor,
            "float_ep_cum_out_drift": fl_cum_drift,
            "prev_float_steps": prev_fl_steps,
            "prev_float_cum_drift": prev_fl_drift,
        },
        index=ord_idx,
    )
    for col in sorted_df.columns:
        sorted_df[col] = sorted_df[col].astype(np.float32)

    ep_df = sorted_df.loc[frame.index]
    trig_sp_orig = pd.Series(trig_sp, index=ord_idx).loc[frame.index].to_numpy(dtype=bool)
    meta_sorted = pd.DataFrame(
        {
            "orig_idx": ord_idx,
            "orig_pos": pos_map,
            "household_id": hid,
            "consec": consec,
            "trig_sp": trig_sp,
            "cool_ep_id": e2["ep_id"],
            "heat_ep_id": e3["ep_id"],
            "any_act": any_act,
        }
    )

    assert ep_df.index.equals(frame.index)
    assert np.isfinite(ep_df.to_numpy()).all(), "Non-finite values in episode features!"
    print(f"[Episode Features] built {ep_df.shape} in {time.time() - t0:.2f}s", flush=True)
    return ep_df, trig_sp_orig, meta_sorted


def _load_s1_with_nohh(s2_dir: Path, train_len: int):
    """Load Stage 1 v2 arrays with household-ID-free heating activation probability."""
    s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr = _load_s1_v2_arrays(
        s2_dir / "s1_calib_v2_va_q1.npz",
        s2_dir / "s1_calib_v2_va_q23.npz",
        s2_dir / "s1_calib_v2_vc.npz",
        train_len=train_len,
    )
    nh1 = np.load(s2_dir / "s1_heat_prob_nohh_va_q1.npz")
    nh23 = np.load(s2_dir / "s1_heat_prob_nohh_va_q23.npz")
    nhvc = np.load(s2_dir / "s1_heat_prob_nohh_vc.npz")

    s1_va_pr = s1_va_pr.copy()
    s1_va_pr[nh1["q1_idx"], 1] = nh1["q1_prob_nohh"]
    s1_va_pr[nh23["q23_idx"], 1] = nh23["q23_prob_nohh"]
    s1_va_te_pr = s1_va_te_pr.copy()
    s1_va_te_pr[:, 1] = nh1["test_prob_nohh_mean"]
    s1_vc_pr = s1_vc_pr.copy()
    s1_vc_pr[:, 1] = nhvc["train_prob_nohh"]
    return s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr


def _build_all_episode_views(
    train: pd.DataFrame,
    test: pd.DataFrame,
    s2_dir: Path,
):
    """Build strict View A+Test combined episode features and View C train-only episode features."""
    s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr = _load_s1_with_nohh(s2_dir, len(train))
    combined = pd.concat([train, test], ignore_index=True)

    d_va_comb = _compute_s1_v2_derived(
        np.vstack([s1_va_tr, s1_va_te]),
        np.vstack([s1_va_pr, s1_va_te_pr]),
        combined,
        heat_prob_col="s1_p_heat_nohh",
    )
    d_vc_tr = _compute_s1_v2_derived(s1_vc_tr, s1_vc_pr, train, heat_prob_col="s1_p_heat_nohh")

    ep_va_comb, _, meta_va_comb = build_episode_features(
        combined,
        np.vstack([s1_va_tr, s1_va_te]),
        np.concatenate([s1_va_pr[:, 0], s1_va_te_pr[:, 0]]),
        np.concatenate([s1_va_pr[:, 1], s1_va_te_pr[:, 1]]),
    )
    ep_vc_tr, _, meta_vc_tr = build_episode_features(
        train,
        s1_vc_tr,
        s1_vc_pr[:, 0],
        s1_vc_pr[:, 1],
    )

    test_comb_idx = combined.index[len(train) :]
    d_va_tr = d_va_comb.loc[train.index].reset_index(drop=True)
    d_va_tr.index = train.index
    d_va_te = d_va_comb.loc[test_comb_idx].reset_index(drop=True)
    d_va_te.index = test.index

    ep_va_tr = ep_va_comb.loc[train.index].reset_index(drop=True)
    ep_va_tr.index = train.index
    ep_va_te = ep_va_comb.loc[test_comb_idx].reset_index(drop=True)
    ep_va_te.index = test.index

    return {
        "s1_va_tr": s1_va_tr,
        "s1_va_pr": s1_va_pr,
        "s1_va_te": s1_va_te,
        "s1_va_te_pr": s1_va_te_pr,
        "s1_vc_tr": s1_vc_tr,
        "s1_vc_pr": s1_vc_pr,
        "d_va_tr": d_va_tr,
        "d_va_te": d_va_te,
        "d_vc_tr": d_vc_tr,
        "ep_va_tr": ep_va_tr,
        "ep_va_te": ep_va_te,
        "ep_vc_tr": ep_vc_tr,
        "meta_va_comb": meta_va_comb,
        "meta_vc_tr": meta_vc_tr,
    }


def _select_stage2_ep_specs(variant: str) -> dict:
    specs = {
        "p25_in_ep_col08": {
            "target": "indoor_temperature",
            "s2_spec": "daga_in_temp",
            "colsample": 0.8,
            "ep_cols": E1_COLS + E2_COLS + E3_COLS + E4_COLS,
            "dr_clip": None,
            "linear_tree": False,
        },
        "p25_in_ep_dr_med": {
            "target": "indoor_temperature",
            "s2_spec": "daga_clean",
            "colsample": 0.8,
            "ep_cols": E1_COLS + E2_COLS + E3_COLS + E4_COLS,
            "dr_clip": (0.3, 3.0),
            "linear_tree": False,
        },
        "p25_cool_ep_col08": {
            "target": "cooling_energy",
            "s2_spec": "daga_clean",
            "colsample": 0.8,
            "ep_cols": E1_COLS + E2_COLS + ["prev_float_steps", "prev_float_cum_drift"],
            "dr_clip": None,
            "linear_tree": False,
        },
        "p25_cool_ep_col07": {
            "target": "cooling_energy",
            "s2_spec": "daga_clean",
            "colsample": 0.7,
            "ep_cols": E1_COLS + E2_COLS + ["prev_float_steps", "prev_float_cum_drift"],
            "dr_clip": None,
            "linear_tree": False,
        },
        "p25_heat_ep_col07": {
            "target": "heating_energy",
            "s2_spec": "daga_clean",
            "colsample": 0.7,
            "ep_cols": E1_COLS + E3_COLS + ["prev_float_steps", "prev_float_cum_drift"],
            "dr_clip": None,
            "linear_tree": False,
        },
        "p25_heat_ep_lt_huber": {
            "target": "heating_energy",
            "s2_spec": "daga_clean",
            "colsample": 0.7,
            "ep_cols": EP_HEAT_LT_COLS,
            "dr_clip": None,
            "linear_tree": True,
        },
    }
    if variant not in specs:
        raise ValueError(f"Unknown stage2_ep variant: {variant}")
    return specs[variant]


def run_stage2_ep(args: argparse.Namespace) -> None:
    """Train one Layer 1 P2.5 Stage 2 episode-feature variant across View A and View C."""
    t0 = time.time()
    cfg = _select_stage2_ep_specs(args.variant)
    target = cfg["target"]
    s2_dir = Path(args.work_root) / "s2_work"
    out_dir = Path(args.work_root) / "p25_work"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
    views = _build_all_episode_views(train, test, s2_dir)

    exog_cols_t = list(routed_cols[target])
    s2_cols_t = get_s2_cols(target, cfg["s2_spec"], use_s1_prob=False, prob_mode="nohh_heat")
    ep_cols_t = list(cfg["ep_cols"])
    if cfg["linear_tree"]:
        exog_cols_t = _select_lt_cols(exog_cols_t, lt_compact=False)
        s2_cols_t = _select_lt_cols(s2_cols_t, lt_compact=False)

    x_va_tr = pd.concat([x_tr_exog[exog_cols_t], views["d_va_tr"][s2_cols_t], views["ep_va_tr"][ep_cols_t]], axis=1)
    x_va_te = pd.concat([x_te_exog[exog_cols_t], views["d_va_te"][s2_cols_t], views["ep_va_te"][ep_cols_t]], axis=1)
    x_vc_tr = pd.concat([x_tr_exog[exog_cols_t], views["d_vc_tr"][s2_cols_t], views["ep_vc_tr"][ep_cols_t]], axis=1)

    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vc_split = build_splits(train)["sep_forward"]
    te_out_temps = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    h_alpha = 5.0 if target == "heating_energy" else 2.0

    print("\n" + "=" * 92)
    print(
        f"P2.5 LAYER 1 '{args.variant}' | target={target} | cols={x_va_tr.shape[1]} "
        f"| col={cfg['colsample']} | dr={cfg['dr_clip']} | lt={cfg['linear_tree']}"
    )
    print("=" * 92, flush=True)

    info_va, oof_va, te_clip, te_raw = _eval_split_taes_flexible(
        split_spec=va_split,
        target=target,
        x_train_t=x_va_tr,
        train=train,
        n_jobs=args.n_jobs,
        colsample=cfg["colsample"],
        x_test_t=x_va_te,
        dr_clip=cfg["dr_clip"],
        test_out_temps=te_out_temps,
        linear_tree=cfg["linear_tree"],
        lt_objective="huber" if cfg["linear_tree"] else "regression_l1",
        lt_lambda=50.0,
        lt_min_child=200,
        lt_max_depth=6,
        lt_num_leaves=31,
        lt_huber_alpha=h_alpha,
    )
    info_vc, oof_vc, _, _ = _eval_split_taes_flexible(
        split_spec=vc_split,
        target=target,
        x_train_t=x_vc_tr,
        train=train,
        n_jobs=args.n_jobs,
        colsample=cfg["colsample"],
        x_test_t=None,
        dr_clip=cfg["dr_clip"],
        test_out_temps=te_out_temps,
        linear_tree=cfg["linear_tree"],
        lt_objective="huber" if cfg["linear_tree"] else "regression_l1",
        lt_lambda=50.0,
        lt_min_child=200,
        lt_max_depth=6,
        lt_num_leaves=31,
        lt_huber_alpha=h_alpha,
    )
    assert te_clip is not None and te_raw is not None

    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    pred_test_df = pd.DataFrame({t: np.zeros(len(test), dtype=np.float32) for t in TARGETS}, index=test.index)
    pred_test_df[target] = te_clip
    audit_b = compute_audit_b_test_gap(test, pred_test_df, has_q1_hhs, region_map)
    q4_lt2f = _cold_q4_sanity_stats(te_raw, te_clip, te_out_temps, temp_thresh=2.0)

    va_idx = va_split["eval_idx"].to_numpy()
    vc_idx = vc_split["eval_idx"].to_numpy()
    np.savez(
        out_dir / f"{args.variant}_oof.npz",
        va_idx=va_idx,
        va_oof=oof_va.astype(np.float32),
        vc_idx=vc_idx,
        vc_oof=oof_vc.astype(np.float32),
        test_preds=te_clip.astype(np.float32),
        test_raw=te_raw.astype(np.float32),
    )

    payload = {
        "variant": args.variant,
        "target": target,
        "n_features": int(x_va_tr.shape[1]),
        "cfg": cfg,
        "view_a": info_va,
        "view_c": info_vc,
        "q4_all_mean": round(float(te_clip.mean()), 5),
        "q4_lt2f": q4_lt2f,
        "audit_b_30_50f": audit_b["band_30_50f"][target],
        "audit_b_overall": audit_b["overall_q4"][target],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    json_path = out_dir / f"{args.variant}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(
        f"[DONE {args.variant}] {target}: VA={info_va['pooled_mae']:.5f} (iters={info_va['fold_iters']}) | "
        f"VC={info_vc['pooled_mae']:.5f} (iters={info_vc['fold_iters']}) | Q4<2F={q4_lt2f} -> {json_path}",
        flush=True,
    )


def _select_layer1_stage2_champion(work_root: Path, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Compare Layer 1 Wave 1 episode variants vs Stage 2 Champion cleanly on VA+VC+Audit B."""
    s2_dir = work_root / "s2_work"
    p25_dir = work_root / "p25_work"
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

    base_va = s2["va_oof"][:, :3].copy()
    base_vc = s2["vc_oof"][:, :3].copy()
    base_te = s2["test_preds"][:, :3].copy()

    # Stage 1 probabilities for Bayes zero-gating
    p_c_va = va1["q1_prob"][:, 0]
    p_c_vc = vc1["train_prob"][vc_idx, 0]
    p_c_te = va1["test_prob_mean"][:, 0]
    p_h_va = nh1["q1_prob_nohh"]
    p_h_vc = nhvc["train_prob_nohh"][vc_idx]
    p_h_te = nh1["test_prob_nohh_mean"]

    def _mae(arr, y):
        m = np.isfinite(y)
        return float(np.abs(y[m] - arr[m]).mean())

    def _pick_target(t_idx: int, cands: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]):
        t_name = TARGETS[t_idx]
        y_va = train.loc[va_idx, t_name].to_numpy(dtype=np.float64)
        y_vc = train.loc[vc_idx, t_name].to_numpy(dtype=np.float64)
        b_va_mae = _mae(base_va[:, t_idx], y_va)
        b_vc_mae = _mae(base_vc[:, t_idx], y_vc)
        best_name = "s2_champion"
        best_score = b_va_mae + b_vc_mae
        best_trio = (base_va[:, t_idx], base_vc[:, t_idx], base_te[:, t_idx])
        log = {
            "s2_champion": {
                "va": round(b_va_mae, 5),
                "vc": round(b_vc_mae, 5),
                "dual_improve": True,
            }
        }
        for cname, (c_va, c_vc, c_te) in cands.items():
            m_va = _mae(c_va, y_va)
            m_vc = _mae(c_vc, y_vc)
            dual_ok = (m_va <= b_va_mae + 1e-5) and (m_vc <= b_vc_mae + 1e-5) and (m_va + m_vc < b_va_mae + b_vc_mae - 1e-5)
            log[cname] = {"va": round(m_va, 5), "vc": round(m_vc, 5), "dual_improve": bool(dual_ok)}
            if dual_ok and (m_va + m_vc < best_score - 1e-6):
                best_score = m_va + m_vc
                best_name = cname
                best_trio = (c_va, c_vc, c_te)
        return best_name, best_trio, log

    def _load_if(name: str):
        p = p25_dir / f"{name}_oof.npz"
        if not p.exists():
            return None
        d = np.load(p)
        return d["va_oof"].astype(np.float64), d["vc_oof"].astype(np.float64), d["test_preds"].astype(np.float64)

    # 1. Indoor candidates (Pure Ep, Ep+S2 blends)
    in_cands = {}
    in_ep = _load_if("p25_in_ep_col08")
    in_dr = _load_if("p25_in_ep_dr_med")
    if in_ep and in_dr:
        e_va, e_vc, e_te = (0.8 * in_ep[0] + 0.2 * in_dr[0], 0.8 * in_ep[1] + 0.2 * in_dr[1], 0.8 * in_ep[2] + 0.2 * in_dr[2])
        in_cands["p25_in_80_20"] = (e_va, e_vc, e_te)
        for w in [0.3, 0.5, 0.7]:
            in_cands[f"blend_{int(w*100)}_in_ep"] = (
                w * e_va + (1 - w) * base_va[:, 0],
                w * e_vc + (1 - w) * base_vc[:, 0],
                w * e_te + (1 - w) * base_te[:, 0],
            )
    elif in_ep:
        in_cands["p25_in_ep_col08"] = in_ep
        in_cands["blend_50_in_ep"] = (0.5 * in_ep[0] + 0.5 * base_va[:, 0], 0.5 * in_ep[1] + 0.5 * base_vc[:, 0], 0.5 * in_ep[2] + 0.5 * base_te[:, 0])

    # 2. Cooling candidates
    c_cands = {}
    c08 = _load_if("p25_cool_ep_col08")
    c07 = _load_if("p25_cool_ep_col07")
    if c08 and c07:
        for w in [0.5, 1.0]:
            ep_c = (0.5 * c08[0] + 0.5 * c07[0], 0.5 * c08[1] + 0.5 * c07[1], 0.5 * c08[2] + 0.5 * c07[2])
            g_va = np.where(p_c_va >= 0.40, w * ep_c[0] + (1 - w) * base_va[:, 1], 0.0)
            g_vc = np.where(p_c_vc >= 0.40, w * ep_c[1] + (1 - w) * base_vc[:, 1], 0.0)
            g_te = np.where(p_c_te >= 0.40, w * ep_c[2] + (1 - w) * base_te[:, 1], 0.0)
            c_cands[f"p25_cool_{int(w*100)}_gate40"] = (g_va, g_vc, g_te)

    # 3. Heating candidates (preserve Audit B check: check te lt2f sanity)
    h_cands = {}
    h07 = _load_if("p25_heat_ep_col07")
    hlt = _load_if("p25_heat_ep_lt_huber")
    te_out = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    lt2_mask = np.isfinite(te_out) & (te_out < 2.0)
    if h07 and hlt:
        # Check no LT blowup
        if float(hlt[2][lt2_mask].max()) < 65.0:
            ep_h_va = np.where(p_h_va >= 0.35, 0.5 * h07[0] + 0.5 * hlt[0], 0.0)
            ep_h_vc = np.where(p_h_vc >= 0.35, 0.5 * h07[1] + 0.5 * hlt[1], 0.0)
            ep_h_te = np.where(p_h_te >= 0.35, 0.5 * h07[2] + 0.5 * hlt[2], 0.0)
            h_cands["p25_heat_5050_gate35"] = (ep_h_va, ep_h_vc, ep_h_te)
            h_cands["blend_50_heat_ep"] = (
                0.5 * ep_h_va + 0.5 * base_va[:, 2],
                0.5 * ep_h_vc + 0.5 * base_vc[:, 2],
                0.5 * ep_h_te + 0.5 * base_te[:, 2],
            )
    if h07:
        ep_h_va = np.where(p_h_va >= 0.35, h07[0], 0.0)
        ep_h_vc = np.where(p_h_vc >= 0.35, h07[1], 0.0)
        ep_h_te = np.where(p_h_te >= 0.35, h07[2], 0.0)
        h_cands["p25_heat_l1_only_gate35"] = (ep_h_va, ep_h_vc, ep_h_te)
        h_cands["blend_50_heat_l1"] = (
            0.5 * ep_h_va + 0.5 * base_va[:, 2],
            0.5 * ep_h_vc + 0.5 * base_vc[:, 2],
            0.5 * ep_h_te + 0.5 * base_te[:, 2],
        )

    b_in_name, b_in_trio, in_log = _pick_target(0, in_cands)
    b_c_name, b_c_trio, c_log = _pick_target(1, c_cands)
    b_h_name, b_h_trio, h_log = _pick_target(2, h_cands)

    # Construct full up_va_tr, up_vc_tr, up_te arrays aligned like dag_p2_stage3_fan._build_upstream_arrays
    n_tr = len(train)
    up_va_tr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    up_va_tr[va_idx, 0] = b_in_trio[0].astype(np.float32)
    up_va_tr[va_idx, 1] = b_c_trio[0].astype(np.float32)
    up_va_tr[va_idx, 2] = b_h_trio[0].astype(np.float32)
    up_va_tr[q23_idx, 0] = va23["q23_oof"][:, 0].astype(np.float32)
    up_va_tr[q23_idx, 1] = np.where(va23["q23_prob"][:, 0] >= 0.40, va23["q23_oof"][:, 1], 0.0).astype(np.float32)
    up_va_tr[q23_idx, 2] = np.where(nh23["q23_prob_nohh"] >= 0.35, va23["q23_oof"][:, 2], 0.0).astype(np.float32)

    up_vc_tr = np.full((n_tr, 3), np.nan, dtype=np.float32)
    up_vc_tr[:, 0] = vc1["train_oof"][:, 0].astype(np.float32)
    up_vc_tr[:, 1] = np.where(vc1["train_prob"][:, 0] >= 0.40, vc1["train_oof"][:, 1], 0.0).astype(np.float32)
    up_vc_tr[:, 2] = np.where(nhvc["train_prob_nohh"] >= 0.35, vc1["train_oof"][:, 2], 0.0).astype(np.float32)
    up_vc_tr[vc_idx, 0] = b_in_trio[1].astype(np.float32)
    up_vc_tr[vc_idx, 1] = b_c_trio[1].astype(np.float32)
    up_vc_tr[vc_idx, 2] = b_h_trio[1].astype(np.float32)

    up_te = np.column_stack([b_in_trio[2], b_c_trio[2], b_h_trio[2]]).astype(np.float32)
    pr_va_tr = np.full((n_tr, 2), np.nan, dtype=np.float32)
    pr_va_tr[va_idx, 0] = va1["q1_prob"][:, 0]
    pr_va_tr[va_idx, 1] = nh1["q1_prob_nohh"]
    pr_va_tr[q23_idx, 0] = va23["q23_prob"][:, 0]
    pr_va_tr[q23_idx, 1] = nh23["q23_prob_nohh"]
    pr_vc_tr = np.column_stack([vc1["train_prob"][:, 0], nhvc["train_prob_nohh"]]).astype(np.float32)
    pr_te = np.column_stack([va1["test_prob_mean"][:, 0], nh1["test_prob_nohh_mean"]]).astype(np.float32)

    for arr in [up_va_tr, up_vc_tr, up_te, pr_va_tr, pr_vc_tr, pr_te]:
        assert np.isfinite(arr).all()

    return {
        "selected": {"indoor_temperature": b_in_name, "cooling_energy": b_c_name, "heating_energy": b_h_name},
        "candidates": {"indoor": in_log, "cooling": c_log, "heating": h_log},
        "va_idx": va_idx,
        "vc_idx": vc_idx,
        "up_va_tr": up_va_tr,
        "pr_va_tr": pr_va_tr,
        "up_vc_tr": up_vc_tr,
        "pr_vc_tr": pr_vc_tr,
        "up_te": up_te,
        "pr_te": pr_te,
    }


def _build_cum_hat_ep_cols(frame: pd.DataFrame, hat_ch: np.ndarray, ep_df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal episode-accumulated Stage 2 (hat_cool, hat_heat) aligned to frame.index."""
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    order = (
        pd.DataFrame({"household_id": frame["household_id"], "_ts": ts}, index=frame.index)
        .sort_values(["household_id", "_ts"])
    )
    ord_idx = order.index.to_numpy()
    pos_map = pd.Series(np.arange(len(frame), dtype=np.int64), index=frame.index).loc[ord_idx].to_numpy()

    hc = np.maximum(hat_ch[pos_map, 0].astype(np.float64), 0.0)
    hh = np.maximum(hat_ch[pos_map, 1].astype(np.float64), 0.0)
    c_act = ep_df.loc[ord_idx, "cool_ep_active"].to_numpy() > 0.5
    c_st = ep_df.loc[ord_idx, "cool_ep_step"].to_numpy()
    h_act = ep_df.loc[ord_idx, "heat_ep_active"].to_numpy() > 0.5
    h_st = ep_df.loc[ord_idx, "heat_ep_step"].to_numpy()

    hid = frame.loc[ord_idx, "household_id"].to_numpy(dtype=np.int32)
    ts_sec = order["_ts"].to_numpy(dtype="datetime64[s]").astype(np.int64)
    consec = np.zeros(len(frame), dtype=bool)
    consec[1:] = (hid[1:] == hid[:-1]) & ((ts_sec[1:] - ts_sec[:-1]) == 1800)

    cum_c_arr = np.zeros(len(frame), dtype=np.float32)
    cum_h_arr = np.zeros(len(frame), dtype=np.float32)
    prev_c_arr = np.zeros(len(frame), dtype=np.float32)
    prev_h_arr = np.zeros(len(frame), dtype=np.float32)

    cc = 0.0
    ch = 0.0
    for i in range(len(frame)):
        if not c_act[i]:
            cc = 0.0
        else:
            if c_st[i] == 0:
                cc = 0.0
            cum_c_arr[i] = float(cc)
            prev_c_arr[i] = float(hc[i - 1]) if (c_st[i] > 0 and consec[i]) else 0.0
            cc += float(hc[i])
        if not h_act[i]:
            ch = 0.0
        else:
            if h_st[i] == 0:
                ch = 0.0
            cum_h_arr[i] = float(ch)
            prev_h_arr[i] = float(hh[i - 1]) if (h_st[i] > 0 and consec[i]) else 0.0
            ch += float(hh[i])

    out = pd.DataFrame(
        {
            "cum_hat_cool_ep_prev": cum_c_arr,
            "cum_hat_heat_ep_prev": cum_h_arr,
            "hat_cool_prev_step": prev_c_arr,
            "hat_heat_prev_step": prev_h_arr,
        },
        index=ord_idx,
    ).loc[frame.index]
    return out


def run_stage3_fan_ep(args: argparse.Namespace) -> None:
    """Layer 1 Stage 3 fan_energy residual + direct nophys + bimodal cls with Episode features."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    out_dir = work_root / "p25_work"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    sel = _select_layer1_stage2_champion(work_root, train, test)
    views = _build_all_episode_views(train, test, s2_dir)

    combined = pd.concat([train, test], ignore_index=True)
    x_base_comb, base_cols = build_v2_nodoy_base(combined)
    fp_va_tr, fp_vc_tr, fp_te_full, _ = _build_leakfree_fan_phys(
        train,
        test,
        sel["up_va_tr"][:, 1:3],
        sel["up_vc_tr"][:, 1:3],
        sel["up_te"][:, 1:3],
        use_hr4=False,
        smooth=False,
        ch_thresh=1.0,
    )

    d_va_comb = _build_s3_derived(
        np.vstack([sel["up_va_tr"], sel["up_te"]]),
        np.vstack([sel["pr_va_tr"], sel["pr_te"]]),
        np.concatenate([fp_va_tr, fp_te_full]),
        combined,
    )
    d_vc_tr = _build_s3_derived(sel["up_vc_tr"], sel["pr_vc_tr"], fp_vc_tr, train)

    cum_va_comb = _build_cum_hat_ep_cols(
        combined,
        np.vstack([sel["up_va_tr"][:, 1:3], sel["up_te"][:, 1:3]]),
        pd.concat([views["ep_va_tr"], views["ep_va_te"]], ignore_index=True),
    )
    cum_vc_tr = _build_cum_hat_ep_cols(train, sel["up_vc_tr"][:, 1:3], views["ep_vc_tr"])

    test_comb_idx = combined.index[len(train) :]
    ep_base_fan_cols = [c for c in EP_FAN_COLS if c in views["ep_va_tr"].columns]
    cum_fan_cols = [c for c in EP_FAN_COLS if c in cum_va_comb.columns]

    x_te_base = x_base_comb.loc[test_comb_idx, base_cols].reset_index(drop=True)
    x_te_base.index = test.index
    d_te_s3 = d_va_comb.loc[test_comb_idx].reset_index(drop=True)
    d_te_s3.index = test.index
    cum_te_s3 = cum_va_comb.loc[test_comb_idx].reset_index(drop=True)
    cum_te_s3.index = test.index

    # Full S3 feature set + compact EP_FAN_COLS
    s3_with_phys_cols = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS) + list(PHYS_S3_COLS)
    s3_no_phys_cols = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS)

    def _assemble_mat(s3_cols: list[str]):
        x_va = pd.concat(
            [x_base_comb.loc[train.index, base_cols], d_va_comb.loc[train.index, s3_cols], views["ep_va_tr"][ep_base_fan_cols], cum_va_comb.loc[train.index, cum_fan_cols]],
            axis=1,
        )
        x_te = pd.concat(
            [x_te_base, d_te_s3[s3_cols], views["ep_va_te"][ep_base_fan_cols], cum_te_s3[cum_fan_cols]],
            axis=1,
        )
        x_vc = pd.concat(
            [x_base_comb.loc[train.index, base_cols], d_vc_tr[s3_cols], views["ep_vc_tr"][ep_base_fan_cols], cum_vc_tr[cum_fan_cols]],
            axis=1,
        )
        return x_va, x_te, x_vc

    x_va_wp, x_te_wp, x_vc_wp = _assemble_mat(s3_with_phys_cols)
    x_va_np, x_te_np, x_vc_np = _assemble_mat(s3_no_phys_cols)

    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vc_split = build_splits(train)["sep_forward"]
    y_fan = train["fan_energy"].to_numpy(dtype=np.float64)

    print("\n" + "=" * 92)
    print(f"P2.5 STAGE 3 FAN EPISODE | selected_s2={sel['selected']} | wp_cols={x_va_wp.shape[1]}, np_cols={x_va_np.shape[1]}")
    print("=" * 92, flush=True)

    # 1. Residual physics model (with phys + temporal + episode features)
    r_va_info, r_va_oof, r_te = _eval_stage3_split(
        va_split, x_va_wp, y_fan, fp_va_tr, x_te_wp, fp_te_full,
        "residual", 0.7, 0.03, 2000, 100, args.n_jobs,
    )
    r_vc_info, r_vc_oof, _ = _eval_stage3_split(
        vc_split, x_vc_wp, y_fan, fp_vc_tr, None, None,
        "residual", 0.7, 0.03, 2000, 100, args.n_jobs,
    )
    assert r_te is not None

    # 2. Direct no-phys model (with temporal + episode features)
    d_va_info, d_va_oof, d_te = _eval_stage3_split(
        va_split, x_va_np, y_fan, fp_va_tr, x_te_np, None,
        "direct", 0.8, 0.03, 2000, 100, args.n_jobs,
    )
    d_vc_info, d_vc_oof, _ = _eval_stage3_split(
        vc_split, x_vc_np, y_fan, fp_vc_tr, None, None,
        "direct", 0.8, 0.03, 2000, 100, args.n_jobs,
    )
    assert d_te is not None

    # 3. Updated bimodal boundary classifiers
    cls_out = _fit_boundary_classifiers(va_split, vc_split, x_va_wp, x_te_wp, x_vc_wp, y_fan, 0.8, args.n_jobs)

    np.savez(
        out_dir / "p25_fan_ep_oof.npz",
        va_idx=sel["va_idx"],
        vc_idx=sel["vc_idx"],
        resid_va=r_va_oof,
        resid_vc=r_vc_oof,
        resid_te=r_te,
        direct_va=d_va_oof,
        direct_vc=d_vc_oof,
        direct_te=d_te,
        fp_va=fp_va_tr[sel["va_idx"]],
        fp_vc=fp_vc_tr[sel["vc_idx"]],
        fp_te=fp_te_full,
        **cls_out,
    )

    payload = {
        "selected_upstream_s2": sel["selected"],
        "layer1_upstream_candidates": sel["candidates"],
        "resid_ep_col07": {"va": r_va_info, "vc": r_vc_info},
        "direct_ep_nophys": {"va": d_va_info, "vc": d_vc_info},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "p25_fan_ep.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(
        f"[DONE stage3_fan_ep] resid=({r_va_info['pooled_mae']:.5f} / {r_vc_info['pooled_mae']:.5f}) | "
        f"direct_np=({d_va_info['pooled_mae']:.5f} / {d_vc_info['pooled_mae']:.5f})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Layer 2: True Closed-Loop Episode-Reset Autoregressive Trajectory Rollout
# ---------------------------------------------------------------------------
def _build_rollout_base_features(
    frame: pd.DataFrame,
    ep_df: pd.DataFrame,
    sched_cats: list[str] | None = None,
) -> pd.DataFrame:
    """Build exogenous + episode context matrix for fast 1-step transition models."""
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    hour = ts.dt.hour + ts.dt.minute / 60.0
    hh_dtype = pd.CategoricalDtype(categories=list(range(1, 201)), ordered=False)
    sched_s = frame["Schedule"].fillna("__MISSING__").astype(str)
    cats = sched_cats if sched_cats is not None else sorted(sched_s.unique().tolist())
    sched_dtype = pd.CategoricalDtype(categories=cats, ordered=False)
    out = pd.DataFrame(
        {
            "household_id": frame["household_id"].astype(int).astype(hh_dtype),
            "Schedule": sched_s.astype(sched_dtype),
            "Outdoor_Temperature": frame["Outdoor_Temperature"].astype(np.float32),
            "Outdoor_Humidity": frame["Outdoor_Humidity"].astype(np.float32),
            "Indoor_CoolSetpoint": frame["Indoor_CoolSetpoint"].astype(np.float32),
            "Indoor_HeatSetpoint": frame["Indoor_HeatSetpoint"].astype(np.float32),
            "deadband": (frame["Indoor_CoolSetpoint"] - frame["Indoor_HeatSetpoint"]).astype(np.float32),
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32),
        },
        index=frame.index,
    )
    ep_ctx_cols = E1_COLS + [
        "cool_ep_active", "cool_ep_step", "cool_ep_steps_to_end", "cool_ep_init_debt",
        "heat_ep_active", "heat_ep_step", "heat_ep_steps_to_end", "heat_ep_init_debt",
        "float_ep_active", "float_ep_step", "prev_float_steps", "prev_float_cum_drift",
    ]
    return pd.concat([out, ep_df[ep_ctx_cols]], axis=1)


def _assemble_step_features(
    base_df: pd.DataFrame,
    p_cool: np.ndarray,
    p_heat_nohh: np.ndarray,
    t_prev: np.ndarray,
    c_prev: np.ndarray,
    h_prev: np.ndarray,
    f_prev: np.ndarray,
    cum_c_prev: np.ndarray,
    cum_h_prev: np.ndarray,
    t_cur: np.ndarray | None = None,
    c_cur: np.ndarray | None = None,
    h_cur: np.ndarray | None = None,
    fp_cur: np.ndarray | None = None,
    roll_step: np.ndarray | None = None,
) -> dict[str, pd.DataFrame]:
    """Build synchronized feature matrices for (f_dT, f_C_step, f_H_step, f_F_step)."""
    csp = base_df["Indoor_CoolSetpoint"].to_numpy(dtype=np.float32)
    hsp = base_df["Indoor_HeatSetpoint"].to_numpy(dtype=np.float32)
    out_t = base_df["Outdoor_Temperature"].to_numpy(dtype=np.float32)
    tp = t_prev.astype(np.float32)
    cp = np.maximum(c_prev.astype(np.float32), 0.0)
    hp = np.maximum(h_prev.astype(np.float32), 0.0)
    fp = np.maximum(f_prev.astype(np.float32), 0.0)
    cc = np.maximum(cum_c_prev.astype(np.float32), 0.0)
    ch = np.maximum(cum_h_prev.astype(np.float32), 0.0)
    rs = roll_step.astype(np.float32) if roll_step is not None else np.zeros(len(base_df), dtype=np.float32)

    # Shared previous-state cols
    dyn = pd.DataFrame(
        {
            "s1_p_cool_on": p_cool.astype(np.float32),
            "s1_p_heat_nohh": p_heat_nohh.astype(np.float32),
            "roll_step": rs,
            "T_prev": tp,
            "T_prev_minus_csp": tp - csp,
            "hsp_minus_T_prev": hsp - tp,
            "T_prev_minus_out": tp - out_t,
            "C_prev": cp,
            "H_prev": hp,
            "F_prev": fp,
            "cum_C_prev": cc,
            "cum_H_prev": ch,
        },
        index=base_df.index,
    )
    x_dt = pd.concat([base_df, dyn], axis=1)

    if t_cur is not None:
        tc = t_cur.astype(np.float32)
        dyn_ch = dyn.copy()
        dyn_ch["T_cur"] = tc
        dyn_ch["T_cur_minus_csp"] = tc - csp
        dyn_ch["hsp_minus_T_cur"] = hsp - tc
        dyn_ch["T_cur_minus_T_prev"] = tc - tp
        x_c = pd.concat([base_df, dyn_ch], axis=1)
        # Exclude household_id from f_H_step to protect Audit B cold symmetry!
        h_base_cols = [c for c in base_df.columns if c != "household_id"]
        x_h = pd.concat([base_df[h_base_cols], dyn_ch], axis=1)
    else:
        x_c, x_h = None, None

    if c_cur is not None and h_cur is not None and fp_cur is not None and t_cur is not None:
        ccur = np.maximum(c_cur.astype(np.float32), 0.0)
        hcur = np.maximum(h_cur.astype(np.float32), 0.0)
        dyn_f = dyn.copy()
        dyn_f["T_cur"] = t_cur.astype(np.float32)
        dyn_f["C_cur"] = ccur
        dyn_f["H_cur"] = hcur
        dyn_f["hvac_max_cur"] = np.maximum(ccur, hcur)
        dyn_f["fan_phys_cur"] = fp_cur.astype(np.float32)
        x_f = pd.concat([base_df, dyn_f], axis=1)
    else:
        x_f = None

    return {"dT": x_dt, "C": x_c, "H": x_h, "F": x_f}


def _compute_rollout_schedule(
    consec: np.ndarray,
    trig_sp: np.ndarray,
    any_act: np.ndarray,
    reset_mode: str,
    max_k: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rollout step index `roll_step` (-1 if not rolled) and `state_reset_flag` per sorted row.

    - `hard_ep_reset`: resets state at active episode start & rolls ONLY while `any_act` (k=0..max_k-1).
    - `float_cont_ep_reset`: resets T_in & trajectory only on `trig_sp` / break / max_k, carrying state continuously across float -> active -> float! Energy cumsum resets at active episode start.
    """
    n = len(consec)
    roll_step = np.full(n, -1, dtype=np.int32)
    energy_reset = np.zeros(n, dtype=bool)
    k = -1
    for i in range(n):
        c_i = bool(consec[i])
        t_i = bool(trig_sp[i])
        a_i = bool(any_act[i])

        if reset_mode == "hard_ep_reset":
            if not a_i:
                k = -1
                energy_reset[i] = True
                continue
            if (not c_i) or t_i or k < 0 or k >= max_k - 1:
                k = 0
                energy_reset[i] = True
            else:
                k += 1
            roll_step[i] = k
        elif reset_mode == "float_cont_ep_reset":
            if (not c_i) or t_i or k < 0 or k >= max_k - 1:
                k = 0
            else:
                k += 1
            roll_step[i] = k
            prev_act = bool(any_act[i - 1]) if (i > 0 and c_i) else False
            if (not a_i) or (not prev_act) or t_i or (not c_i):
                energy_reset[i] = True
        else:
            raise ValueError(f"Unknown reset_mode: {reset_mode}")
    return roll_step, energy_reset


def _fit_transition_models(
    train: pd.DataFrame,
    fit_pos_mask: np.ndarray,
    base_df_sorted: pd.DataFrame,
    meta_sorted: pd.DataFrame,
    anchor_sorted: np.ndarray,
    prob_sorted: np.ndarray,
    meta_frame_sorted: pd.DataFrame,
    fan_params_fit: dict,
    roll_step_sorted: np.ndarray,
    energy_reset_sorted: np.ndarray,
    n_jobs: int,
    seed: int = 42,
) -> dict[str, lgb.LGBMRegressor]:
    """Fit 1-step transition models (f_dT, f_C_step, f_H_step, f_F_step) strictly on fit rows."""
    rng = np.random.default_rng(seed)
    pos = meta_sorted["orig_pos"].to_numpy()
    consec = meta_sorted["consec"].to_numpy()
    n = len(pos)

    y_all = train[TARGETS].to_numpy(dtype=np.float64)[pos]
    y_in, y_c, y_h, y_f = y_all[:, 0], y_all[:, 1], y_all[:, 2], y_all[:, 3]

    # Lag targets inside consec steps using ONLY fit_pos_mask rows for y-mixing
    fit_m = fit_pos_mask[pos]
    y_in_prev = np.full(n, np.nan, dtype=np.float64)
    y_c_prev = np.full(n, np.nan, dtype=np.float64)
    y_h_prev = np.full(n, np.nan, dtype=np.float64)
    y_f_prev = np.full(n, np.nan, dtype=np.float64)
    y_in_prev[1:] = np.where(consec[1:] & fit_m[:-1], y_in[:-1], np.nan)
    y_c_prev[1:] = np.where(consec[1:] & fit_m[:-1], y_c[:-1], np.nan)
    y_h_prev[1:] = np.where(consec[1:] & fit_m[:-1], y_h[:-1], np.nan)
    y_f_prev[1:] = np.where(consec[1:] & fit_m[:-1], y_f[:-1], np.nan)

    a_in_prev = np.full(n, np.nan, dtype=np.float64)
    a_c_prev = np.zeros(n, dtype=np.float64)
    a_h_prev = np.zeros(n, dtype=np.float64)
    a_f_prev = np.zeros(n, dtype=np.float64)
    a_in_prev[1:] = np.where(consec[1:], anchor_sorted[:-1, 0], anchor_sorted[1:, 0])
    a_in_prev[0] = anchor_sorted[0, 0]
    a_c_prev[1:] = np.where(consec[1:], anchor_sorted[:-1, 1], 0.0)
    a_h_prev[1:] = np.where(consec[1:], anchor_sorted[:-1, 2], 0.0)
    a_f_prev[1:] = np.where(consec[1:], anchor_sorted[:-1, 3], 0.0)

    t_prev_mix = np.where(np.isfinite(y_in_prev), 0.5 * y_in_prev + 0.5 * a_in_prev, a_in_prev)
    t_prev_mix = t_prev_mix + rng.normal(0.0, 0.35, size=n)
    c_prev_mix = np.where(np.isfinite(y_c_prev), 0.5 * y_c_prev + 0.5 * a_c_prev, a_c_prev)
    h_prev_mix = np.where(np.isfinite(y_h_prev), 0.5 * y_h_prev + 0.5 * a_h_prev, a_h_prev)
    f_prev_mix = np.where(np.isfinite(y_f_prev), 0.5 * y_f_prev + 0.5 * a_f_prev, a_f_prev)

    # Current state noisy mix for downstream C/H/F training
    t_cur_mix = np.where(fit_m & np.isfinite(y_in), 0.5 * y_in + 0.5 * anchor_sorted[:, 0], anchor_sorted[:, 0]) + rng.normal(0.0, 0.35, size=n)
    c_cur_mix = np.where(fit_m & np.isfinite(y_c), 0.5 * y_c + 0.5 * anchor_sorted[:, 1], anchor_sorted[:, 1])
    h_cur_mix = np.where(fit_m & np.isfinite(y_h), 0.5 * y_h + 0.5 * anchor_sorted[:, 2], anchor_sorted[:, 2])

    # Cumulative energy accumulators reset on energy_reset_sorted
    cum_c_prev = np.zeros(n, dtype=np.float32)
    cum_h_prev = np.zeros(n, dtype=np.float32)
    acc_c = 0.0
    acc_h = 0.0
    for i in range(n):
        if energy_reset_sorted[i] or not consec[i]:
            acc_c = 0.0
            acc_h = 0.0
        else:
            acc_c += float(c_prev_mix[i])
            acc_h += float(h_prev_mix[i])
        cum_c_prev[i] = float(acc_c)
        cum_h_prev[i] = float(acc_h)

    fp_cur = _apply_fan_physics_ext(
        meta_frame_sorted, c_cur_mix, h_cur_mix, fan_params_fit, smooth=False, ch_thresh=1.0
    )
    feats = _assemble_step_features(
        base_df_sorted,
        prob_sorted[:, 0],
        prob_sorted[:, 1],
        t_prev_mix,
        c_prev_mix,
        h_prev_mix,
        f_prev_mix,
        cum_c_prev,
        cum_h_prev,
        t_cur=t_cur_mix,
        c_cur=c_cur_mix,
        h_cur=h_cur_mix,
        fp_cur=fp_cur,
        roll_step=np.maximum(roll_step_sorted, 0),
    )

    def _fit_one(x_df: pd.DataFrame, target_vec: np.ndarray, row_mask: np.ndarray, n_est: int = 500) -> lgb.LGBMRegressor:
        mdl = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=n_est,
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
        mdl.fit(x_df.loc[row_mask], target_vec[row_mask])
        return mdl

    m_valid_dt = fit_m & consec & np.isfinite(y_in) & np.isfinite(t_prev_mix)
    m_valid_c = fit_m & consec & np.isfinite(y_c) & (base_df_sorted["cool_ep_active"].to_numpy() > 0.5)
    m_valid_h = fit_m & consec & np.isfinite(y_h) & (base_df_sorted["heat_ep_active"].to_numpy() > 0.5)
    m_valid_f = fit_m & consec & np.isfinite(y_f) & (roll_step_sorted >= 0)

    mdl_dt = _fit_one(feats["dT"], y_in - t_prev_mix, m_valid_dt, n_est=500)
    mdl_c = _fit_one(feats["C"], y_c, m_valid_c, n_est=450)
    mdl_h = _fit_one(feats["H"], y_h, m_valid_h, n_est=450)
    mdl_f = _fit_one(feats["F"], y_f, m_valid_f, n_est=500)

    return {"dT": mdl_dt, "C": mdl_c, "H": mdl_h, "F": mdl_f}


def _vectorized_episode_rollout(
    models_list: list[dict[str, lgb.LGBMRegressor]],
    eval_row_mask_sorted: np.ndarray,
    base_df_sorted: pd.DataFrame,
    meta_sorted: pd.DataFrame,
    anchor_sorted: np.ndarray,
    prob_sorted: np.ndarray,
    meta_frame_sorted: pd.DataFrame,
    fan_params_eval: dict,
    cls_pos_probs_sorted: np.ndarray | None,
    cls_sat_probs_sorted: np.ndarray | None,
    roll_step_sorted: np.ndarray,
    energy_reset_sorted: np.ndarray,
    lam_t: float,
    lam_e: float,
    max_k: int = 32,
) -> np.ndarray:
    """Vectorized closed-loop rollout over sorted steps k=0..max_k-1 inside eval episodes."""
    n = len(roll_step_sorted)
    consec = meta_sorted["consec"].to_numpy()
    pred_out = anchor_sorted.astype(np.float64).copy()

    t_roll = pred_out[:, 0].copy()
    c_roll = pred_out[:, 1].copy()
    h_roll = pred_out[:, 2].copy()
    f_roll = pred_out[:, 3].copy()
    cum_c = np.zeros(n, dtype=np.float64)
    cum_h = np.zeros(n, dtype=np.float64)

    # Identify rows where rollout executes
    active_c = base_df_sorted["cool_ep_active"].to_numpy() > 0.5
    active_h = base_df_sorted["heat_ep_active"].to_numpy() > 0.5
    pc = prob_sorted[:, 0]
    ph = prob_sorted[:, 1]

    for k in range(max_k):
        idx_k = np.where((roll_step_sorted == k) & eval_row_mask_sorted)[0]
        if idx_k.size == 0:
            continue
        prev_k = idx_k - 1
        valid_prev = (idx_k > 0) & consec[idx_k]
        safe_prev = np.where(valid_prev, prev_k, idx_k)

        if k == 0:
            tp = np.where(valid_prev, pred_out[safe_prev, 0], anchor_sorted[idx_k, 0])
            cp = np.where(valid_prev, pred_out[safe_prev, 1], 0.0)
            hp = np.where(valid_prev, pred_out[safe_prev, 2], 0.0)
            fp = np.where(valid_prev, pred_out[safe_prev, 3], 0.0)
        else:
            tp = np.where(valid_prev, t_roll[safe_prev], anchor_sorted[idx_k, 0])
            cp = np.where(valid_prev, c_roll[safe_prev], 0.0)
            hp = np.where(valid_prev, h_roll[safe_prev], 0.0)
            fp = np.where(valid_prev, f_roll[safe_prev], 0.0)

        er_k = energy_reset_sorted[idx_k] | (~valid_prev)
        cc_k = np.where(er_k, 0.0, cum_c[safe_prev] + cp)
        ch_k = np.where(er_k, 0.0, cum_h[safe_prev] + hp)
        cum_c[idx_k] = cc_k
        cum_h[idx_k] = ch_k

        sub_base = base_df_sorted.iloc[idx_k]
        sub_pc = pc[idx_k]
        sub_ph = ph[idx_k]
        sub_rs = roll_step_sorted[idx_k]

        # 1. Indoor temperature step
        x_dt = _assemble_step_features(sub_base, sub_pc, sub_ph, tp, cp, hp, fp, cc_k, ch_k, roll_step=sub_rs)["dT"]
        dt_hat = np.mean([m["dT"].predict(x_dt) for m in models_list], axis=0)
        t_step = np.clip(tp + dt_hat, 50.0, 95.0)
        t_k = (1.0 - lam_t) * t_step + lam_t * anchor_sorted[idx_k, 0]
        t_roll[idx_k] = t_k
        pred_out[idx_k, 0] = t_k

        # 2. Cooling & Heating step (only mutate rows inside active cool/heat episodes)
        feats_ch = _assemble_step_features(
            sub_base, sub_pc, sub_ph, tp, cp, hp, fp, cc_k, ch_k, t_cur=t_k, roll_step=sub_rs
        )
        c_k = anchor_sorted[idx_k, 1].copy()
        sub_ac = active_c[idx_k]
        if sub_ac.any():
            c_step = np.clip(np.mean([m["C"].predict(feats_ch["C"].iloc[sub_ac]) for m in models_list], axis=0), 0.0, 60.0)
            c_raw = (1.0 - lam_e) * c_step + lam_e * anchor_sorted[idx_k[sub_ac], 1]
            c_k[sub_ac] = np.where(sub_pc[sub_ac] >= 0.40, c_raw, 0.0)

        h_k = anchor_sorted[idx_k, 2].copy()
        sub_ah = active_h[idx_k]
        if sub_ah.any():
            h_step = np.clip(np.mean([m["H"].predict(feats_ch["H"].iloc[sub_ah]) for m in models_list], axis=0), 0.0, 60.0)
            h_raw = (1.0 - lam_e) * h_step + lam_e * anchor_sorted[idx_k[sub_ah], 2]
            h_k[sub_ah] = np.where(sub_ph[sub_ah] >= 0.35, h_raw, 0.0)

        c_roll[idx_k] = c_k
        h_roll[idx_k] = h_k
        pred_out[idx_k, 1] = c_k
        pred_out[idx_k, 2] = h_k

        # 3. Fan step with updated coupled fan_phys(C_k, H_k) and Stage 3 bimodal gating
        fp_k = _apply_fan_physics_ext(meta_frame_sorted.iloc[idx_k], c_k, h_k, fan_params_eval, smooth=False, ch_thresh=1.0)
        x_f = _assemble_step_features(
            sub_base, sub_pc, sub_ph, tp, cp, hp, fp, cc_k, ch_k, t_cur=t_k, c_cur=c_k, h_cur=h_k, fp_cur=fp_k, roll_step=sub_rs
        )["F"]
        f_step = np.clip(np.mean([m["F"].predict(x_f) for m in models_list], axis=0), 0.0, 30.0)
        f_k = (1.0 - lam_e) * f_step + lam_e * anchor_sorted[idx_k, 3]
        if cls_pos_probs_sorted is not None and cls_sat_probs_sorted is not None:
            ppos = cls_pos_probs_sorted[idx_k]
            psat = cls_sat_probs_sorted[idx_k]
            f_k = np.where(ppos < 0.20, 0.0, np.where(psat >= 0.65, 30.0, f_k))
        f_k = np.clip(np.round(f_k * 4.0) / 4.0, 0.0, 30.0)
        f_roll[idx_k] = f_k
        pred_out[idx_k, 3] = f_k

    # Scatter back to original input frame position `orig_pos`
    out_orig = np.empty_like(anchor_sorted, dtype=np.float32)
    out_orig[meta_sorted["orig_pos"].to_numpy()] = pred_out.astype(np.float32)
    return out_orig


def _assemble_direct_anchor_matrix(work_root: Path, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build combined View A/Q23/VC/Test Direct anchor arrays from P2.5 Layer 1 (if saved) + Stage 3 Champion."""
    s2_dir = work_root / "s2_work"
    s3_dir = work_root / "s3_work"
    p25_dir = work_root / "p25_work"

    s3 = np.load(s3_dir / "stage3_all4_champion_oof.npz")
    s1_va1 = np.load(s2_dir / "s1_calib_v2_va_q1.npz")
    s1_va23 = np.load(s2_dir / "s1_calib_v2_va_q23.npz")
    s1_vc = np.load(s2_dir / "s1_calib_v2_vc.npz")
    nh23 = np.load(s2_dir / "s1_heat_prob_nohh_va_q23.npz")
    nhvc = np.load(s2_dir / "s1_heat_prob_nohh_vc.npz")

    va_idx = s3["va_idx"]
    q23_idx = s1_va23["q23_idx"]
    vc_idx = s3["vc_idx"]

    sel = _select_layer1_stage2_champion(work_root, train, test)

    anc_va_tr = np.full((len(train), 4), np.nan, dtype=np.float32)
    anc_va_tr[:, :3] = sel["up_va_tr"]
    anc_va_tr[q23_idx, 3] = s1_va23["q23_oof"][:, 3].astype(np.float32)
    anc_va_tr[va_idx, 3] = s3["va_oof"][:, 3].astype(np.float32)

    anc_vc_tr = np.full((len(train), 4), np.nan, dtype=np.float32)
    anc_vc_tr[:, :3] = sel["up_vc_tr"]
    anc_vc_tr[:, 3] = s1_vc["train_oof"][:, 3].astype(np.float32)
    anc_vc_tr[vc_idx, 3] = s3["vc_oof"][:, 3].astype(np.float32)

    anc_te = np.column_stack([sel["up_te"], s3["test_preds"][:, 3]]).astype(np.float32)

    # Also upgrade Fan Anchor if Stage 3 Fan EP beat Stage 3 Champion on both VA & VC
    fan_ep_p = p25_dir / "p25_fan_ep_oof.npz"
    cls_p = s3_dir / "s3_direct_s2_withphys_col08_cls.npz"
    cls_data = np.load(cls_p)
    pos_va = cls_data["p_pos_va"]
    sat_va = cls_data["p_sat30_va"]
    pos_vc = cls_data["p_pos_vc"]
    sat_vc = cls_data["p_sat30_vc"]
    pos_te = cls_data["p_pos_te"]
    sat_te = cls_data["p_sat30_te"]

    if fan_ep_p.exists():
        fe = np.load(fan_ep_p)
        raw_va = 0.7 * fe["resid_va"] + 0.3 * fe["direct_va"]
        raw_vc = 0.7 * fe["resid_vc"] + 0.3 * fe["direct_vc"]
        raw_te = 0.7 * fe["resid_te"] + 0.3 * fe["direct_te"]
        f_va_cand = np.clip(np.round(np.where(fe["p_pos_va"] < 0.20, 0.0, np.where(fe["p_sat30_va"] >= 0.65, 30.0, raw_va)) * 4.0) / 4.0, 0.0, 30.0)
        f_vc_cand = np.clip(np.round(np.where(fe["p_pos_vc"] < 0.20, 0.0, np.where(fe["p_sat30_vc"] >= 0.65, 30.0, raw_vc)) * 4.0) / 4.0, 0.0, 30.0)
        f_te_cand = np.clip(np.round(np.where(fe["p_pos_te"] < 0.20, 0.0, np.where(fe["p_sat30_te"] >= 0.65, 30.0, raw_te)) * 4.0) / 4.0, 0.0, 30.0)
        y_f = train["fan_energy"].to_numpy(dtype=np.float64)
        mv_a = np.isfinite(y_f[va_idx])
        mv_c = np.isfinite(y_f[vc_idx])
        mae_va = float(np.abs(y_f[va_idx][mv_a] - f_va_cand[mv_a]).mean())
        mae_vc = float(np.abs(y_f[vc_idx][mv_c] - f_vc_cand[mv_c]).mean())
        if mae_va < LOCKED_S3_VA["fan_energy"] and mae_vc < LOCKED_S3_VC["fan_energy"]:
            print(f"[Anchor Upgrade] Stage 3 Fan EP beat S3 Champion: VA {LOCKED_S3_VA['fan_energy']:.5f}->{mae_va:.5f}, VC {LOCKED_S3_VC['fan_energy']:.5f}->{mae_vc:.5f}", flush=True)
            anc_va_tr[va_idx, 3] = f_va_cand.astype(np.float32)
            anc_vc_tr[vc_idx, 3] = f_vc_cand.astype(np.float32)
            anc_te[:, 3] = f_te_cand.astype(np.float32)
            pos_va, sat_va = fe["p_pos_va"], fe["p_sat30_va"]
            pos_vc, sat_vc = fe["p_pos_vc"], fe["p_sat30_vc"]
            pos_te, sat_te = fe["p_pos_te"], fe["p_sat30_te"]

    pos_va_full = np.full(len(train), 0.5, dtype=np.float32)
    sat_va_full = np.full(len(train), 0.0, dtype=np.float32)
    pos_va_full[va_idx] = pos_va
    sat_va_full[va_idx] = sat_va

    pos_vc_full = np.full(len(train), 0.5, dtype=np.float32)
    sat_vc_full = np.full(len(train), 0.0, dtype=np.float32)
    pos_vc_full[vc_idx] = pos_vc
    sat_vc_full[vc_idx] = sat_vc

    assert np.isfinite(anc_va_tr).all() and np.isfinite(anc_vc_tr).all() and np.isfinite(anc_te).all()
    return {
        "va_idx": va_idx,
        "vc_idx": vc_idx,
        "selected": sel["selected"],
        "anc_va_tr": anc_va_tr,
        "anc_vc_tr": anc_vc_tr,
        "anc_te": anc_te,
        "pos_va_full": pos_va_full,
        "sat_va_full": sat_va_full,
        "pos_vc_full": pos_vc_full,
        "sat_vc_full": sat_vc_full,
        "pos_te": pos_te,
        "sat_te": sat_te,
    }


def run_rollout(args: argparse.Namespace) -> None:
    """Train & execute closed-loop Episode-Reset trajectory rollout for VA, VC, and Test Q4."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    out_dir = work_root / "p25_work"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    views = _build_all_episode_views(train, test, s2_dir)
    anc = _assemble_direct_anchor_matrix(work_root, train, test)

    combined = pd.concat([train, test], ignore_index=True)
    va_sched_cats = sorted(combined["Schedule"].fillna("__MISSING__").astype(str).unique().tolist())
    vc_sched_cats = sorted(train["Schedule"].fillna("__MISSING__").astype(str).unique().tolist())
    ep_va_comb = pd.concat([views["ep_va_tr"], views["ep_va_te"]], ignore_index=True)
    meta_va_comb = views["meta_va_comb"]
    pos_va_comb = meta_va_comb["orig_pos"].to_numpy()
    base_va_comb_sorted = _build_rollout_base_features(combined.iloc[pos_va_comb], ep_va_comb.iloc[pos_va_comb], sched_cats=va_sched_cats)
    rs_comb, er_comb = _compute_rollout_schedule(
        meta_va_comb["consec"].to_numpy(),
        meta_va_comb["trig_sp"].to_numpy(),
        meta_va_comb["any_act"].to_numpy(),
        args.reset_mode,
        max_k=32,
    )

    meta_vc_tr = views["meta_vc_tr"]
    pos_vc_tr = meta_vc_tr["orig_pos"].to_numpy()
    base_vc_sorted = _build_rollout_base_features(train.iloc[pos_vc_tr], views["ep_vc_tr"].iloc[pos_vc_tr], sched_cats=vc_sched_cats)
    rs_vc, er_vc = _compute_rollout_schedule(
        meta_vc_tr["consec"].to_numpy(),
        meta_vc_tr["trig_sp"].to_numpy(),
        meta_vc_tr["any_act"].to_numpy(),
        args.reset_mode,
        max_k=32,
    )

    # Pre-fit leak-free fan physics params per split
    m_tr = _prepare_meta(train)
    m_comb = _prepare_meta(combined)
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    q1_mask = (dates_tr < "2017-04-01").to_numpy()
    sep_mask = (dates_tr >= "2017-09-01").to_numpy()
    params_q23 = _fit_fan_params_ext(train.loc[~q1_mask], m_tr.loc[~q1_mask], use_hr4=False)
    params_pre_sep = _fit_fan_params_ext(train.loc[~sep_mask], m_tr.loc[~sep_mask], use_hr4=False)
    params_full = _fit_fan_params_ext(train, m_tr, use_hr4=False)

    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vc_split = build_splits(train)["sep_forward"]
    va_idx = anc["va_idx"]
    vc_idx = anc["vc_idx"]

    n_tr = len(train)
    anc_va_comb = np.vstack([anc["anc_va_tr"], anc["anc_te"]])
    pr_va_comb = np.vstack([views["s1_va_pr"], views["s1_va_te_pr"]])
    meta_frame_comb_sorted = m_comb.iloc[pos_va_comb].reset_index(drop=True)
    meta_frame_vc_sorted = m_tr.iloc[pos_vc_tr].reset_index(drop=True)

    # Extract train-only slice of combined base_va_comb_sorted (actually fit only touches fit_pos_mask < n_tr)
    # Build sorted train view for View A training + OOF evaluation
    _, _, meta_va_tr_only = build_episode_features(
        train, views["s1_va_tr"], views["s1_va_pr"][:, 0], views["s1_va_pr"][:, 1]
    )
    pos_va_tr_only = meta_va_tr_only["orig_pos"].to_numpy()
    base_va_tr_sorted = _build_rollout_base_features(train.iloc[pos_va_tr_only], views["ep_va_tr"].iloc[pos_va_tr_only], sched_cats=va_sched_cats)
    rs_va_tr, er_va_tr = _compute_rollout_schedule(
        meta_va_tr_only["consec"].to_numpy(),
        meta_va_tr_only["trig_sp"].to_numpy(),
        meta_va_tr_only["any_act"].to_numpy(),
        args.reset_mode,
        max_k=32,
    )
    meta_frame_va_tr_sorted = m_tr.iloc[pos_va_tr_only].reset_index(drop=True)

    # Reset indices cleanly to 0..N-1 in sorted frames so .iloc works consistently
    base_va_tr_sorted = base_va_tr_sorted.reset_index(drop=True)
    base_va_comb_sorted = base_va_comb_sorted.reset_index(drop=True)
    base_vc_sorted = base_vc_sorted.reset_index(drop=True)

    is_test_in_comb_sorted = pos_va_comb >= n_tr
    pos_cls_comb = np.concatenate([anc["pos_va_full"], anc["pos_te"]])
    sat_cls_comb = np.concatenate([anc["sat_va_full"], anc["sat_te"]])

    # 1. Train View A 5-fold transition models ONCE and evaluate sweeps
    print(f"\n[Rollout {args.reset_mode}] Fitting 5-fold View A transition models + VC model...", flush=True)
    va_fold_models: list[tuple[np.ndarray, dict[str, lgb.LGBMRegressor]]] = []
    for f_i, f in enumerate(va_split["folds"]):
        fit_mask = np.zeros(n_tr, dtype=bool)
        fit_mask[f["fit_idx"]] = True
        val_mask = np.zeros(n_tr, dtype=bool)
        val_mask[f["val_idx"]] = True
        mdls = _fit_transition_models(
            train,
            fit_mask,
            base_va_tr_sorted,
            meta_va_tr_only,
            anc["anc_va_tr"][pos_va_tr_only],
            views["s1_va_pr"][pos_va_tr_only],
            meta_frame_va_tr_sorted,
            params_q23,
            rs_va_tr,
            er_va_tr,
            n_jobs=args.n_jobs,
            seed=42 + f_i,
        )
        va_fold_models.append((val_mask, mdls))

    # View C transition model (strictly < Sep)
    vc_fit_mask = np.zeros(n_tr, dtype=bool)
    vc_fit_mask[vc_split["folds"][0]["fit_idx"]] = True
    vc_eval_mask = np.zeros(n_tr, dtype=bool)
    vc_eval_mask[vc_split["folds"][0]["val_idx"]] = True
    vc_models = _fit_transition_models(
        train,
        vc_fit_mask,
        base_vc_sorted,
        meta_vc_tr,
        anc["anc_vc_tr"][pos_vc_tr],
        views["s1_vc_pr"][pos_vc_tr],
        meta_frame_vc_sorted,
        params_pre_sep,
        rs_vc,
        er_vc,
        n_jobs=args.n_jobs,
        seed=99,
    )

    # Full Test Q4 rollout uses 5-fold View A models averaged at each step (AND respects Sep 30 -> Oct 1 handoff)
    te_models_list = [m for _, m in va_fold_models]

    damp_grid = [
        (0.25, 0.70, "d25_e70"),
        (0.45, 0.80, "d45_e80"),
        (0.70, 0.88, "d70_e88"),
    ]
    save_dict: dict[str, np.ndarray] = {"va_idx": va_idx, "vc_idx": vc_idx}
    sweep_summary = []

    y_va_true = train.loc[va_idx, TARGETS].to_numpy(dtype=np.float64)
    y_vc_true = train.loc[vc_idx, TARGETS].to_numpy(dtype=np.float64)

    for lam_t, lam_e, tag in damp_grid:
        tr_start = time.time()
        # VA OOF across 5 folds
        va_full_pred = anc["anc_va_tr"].copy()
        for val_mask, mdls in va_fold_models:
            eval_sorted_m = val_mask[pos_va_tr_only]
            p_fold = _vectorized_episode_rollout(
                [mdls],
                eval_sorted_m,
                base_va_tr_sorted,
                meta_va_tr_only,
                anc["anc_va_tr"][pos_va_tr_only],
                views["s1_va_pr"][pos_va_tr_only],
                meta_frame_va_tr_sorted,
                params_q23,
                anc["pos_va_full"][pos_va_tr_only],
                anc["sat_va_full"][pos_va_tr_only],
                rs_va_tr,
                er_va_tr,
                lam_t=lam_t,
                lam_e=lam_e,
                max_k=32,
            )
            va_full_pred[val_mask] = p_fold[val_mask]
        va_oof = va_full_pred[va_idx]

        # VC OOF
        vc_full_pred = _vectorized_episode_rollout(
            [vc_models],
            vc_eval_mask[pos_vc_tr],
            base_vc_sorted,
            meta_vc_tr,
            anc["anc_vc_tr"][pos_vc_tr],
            views["s1_vc_pr"][pos_vc_tr],
            meta_frame_vc_sorted,
            params_pre_sep,
            anc["pos_vc_full"][pos_vc_tr],
            anc["sat_vc_full"][pos_vc_tr],
            rs_vc,
            er_vc,
            lam_t=lam_t,
            lam_e=lam_e,
            max_k=32,
        )
        vc_oof = vc_full_pred[vc_idx]

        # Test Q4 rollout (Sep 30 -> Oct 1 handoff built seamlessly via meta_va_comb + params_full)
        comb_pred = _vectorized_episode_rollout(
            te_models_list,
            is_test_in_comb_sorted,
            base_va_comb_sorted,
            meta_va_comb,
            anc_va_comb[pos_va_comb],
            pr_va_comb[pos_va_comb],
            meta_frame_comb_sorted,
            params_full,
            pos_cls_comb[pos_va_comb],
            sat_cls_comb[pos_va_comb],
            rs_comb,
            er_comb,
            lam_t=lam_t,
            lam_e=lam_e,
            max_k=32,
        )
        te_pred = comb_pred[n_tr:]

        va_sc = {t: round(float(np.abs(y_va_true[np.isfinite(y_va_true[:, i]), i] - va_oof[np.isfinite(y_va_true[:, i]), i]).mean()), 5) for i, t in enumerate(TARGETS)}
        vc_sc = {t: round(float(np.abs(y_vc_true[np.isfinite(y_vc_true[:, i]), i] - vc_oof[np.isfinite(y_vc_true[:, i]), i]).mean()), 5) for i, t in enumerate(TARGETS)}
        va_w = round(sum(va_sc[t] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)
        vc_w = round(sum(vc_sc[t] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)
        va_sc["weighted_mae"] = va_w
        vc_sc["weighted_mae"] = vc_w

        save_dict[f"{tag}_va"] = va_oof
        save_dict[f"{tag}_vc"] = vc_oof
        save_dict[f"{tag}_te"] = te_pred

        row = {"tag": tag, "lam_t": lam_t, "lam_e": lam_e, "va": va_sc, "vc": vc_sc, "sec": round(time.time() - tr_start, 2)}
        sweep_summary.append(row)
        print(
            f"  [Rollout {args.reset_mode} | {tag}] "
            f"VA={va_w:.5f} (in={va_sc['indoor_temperature']:.5f}, c={va_sc['cooling_energy']:.5f}, h={va_sc['heating_energy']:.5f}, f={va_sc['fan_energy']:.5f}) | "
            f"VC={vc_w:.5f} (in={vc_sc['indoor_temperature']:.5f}, c={vc_sc['cooling_energy']:.5f}, h={vc_sc['heating_energy']:.5f}, f={vc_sc['fan_energy']:.5f}) ({row['sec']:.1f}s)",
            flush=True,
        )

    np.savez(out_dir / f"rollout_{args.reset_mode}.npz", **save_dict)
    (out_dir / f"rollout_{args.reset_mode}.json").write_text(
        json.dumps(
            {
                "reset_mode": args.reset_mode,
                "anchor_selected": anc["selected"],
                "sweep": sweep_summary,
                "total_elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"[DONE rollout {args.reset_mode}] in {time.time() - t0:.1f}s", flush=True)


def _ep_bucket_breakdown(train: pd.DataFrame, views: dict, va_idx: np.ndarray, vc_idx: np.ndarray, pred_va: np.ndarray, pred_vc: np.ndarray) -> dict:
    """Compute error by episode step (`inactive`, `step0`, `step1..3`, `step4+`) & setpoint step."""
    out = {}
    for vname, idx, pred, ep_df in [
        ("view_a", va_idx, pred_va, views["ep_va_tr"].loc[va_idx]),
        ("view_c", vc_idx, pred_vc, views["ep_vc_tr"].loc[vc_idx]),
    ]:
        max_st = np.maximum(ep_df["cool_ep_step"].to_numpy(), ep_df["heat_ep_step"].to_numpy())
        sp_st = ep_df["sp_step"].to_numpy()
        y_mat = train.loc[idx, TARGETS].to_numpy(dtype=np.float64)
        ep_masks = {
            "inactive": max_st < 0,
            "step0": max_st == 0,
            "step1_3": (max_st >= 1) & (max_st <= 3),
            "step4plus": max_st >= 4,
            "sp0": sp_st == 0,
        }
        v_res = {}
        for bname, bm in ep_masks.items():
            row = {"n": int(bm.sum())}
            for i, t in enumerate(TARGETS):
                m = bm & np.isfinite(y_mat[:, i])
                row[t] = round(float(np.abs(y_mat[m, i] - pred[m, i]).mean()), 5) if m.any() else None
            v_res[bname] = row
        out[vname] = v_res
    return out


def run_assemble(args: argparse.Namespace) -> None:
    """Assemble final P2.5 Champion, evaluate Dual-View/Kalman/Audit-B/buckets, and export if improved."""
    t0 = time.time()
    work_root = Path(args.work_root)
    s2_dir = work_root / "s2_work"
    s3_dir = work_root / "s3_work"
    p25_dir = work_root / "p25_work"

    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    views = _build_all_episode_views(train, test, s2_dir)
    s3 = np.load(s3_dir / "stage3_all4_champion_oof.npz")
    anc = _assemble_direct_anchor_matrix(work_root, train, test)

    va_idx = s3["va_idx"]
    vc_idx = s3["vc_idx"]
    y_va = train.loc[va_idx, TARGETS].to_numpy(dtype=np.float64)
    y_vc = train.loc[vc_idx, TARGETS].to_numpy(dtype=np.float64)

    # Collect per-target candidates: L1 anchor, fan_ep blends, rollouts, and per-target blends
    cand_pools: dict[int, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {i: {} for i in range(4)}
    for i in range(4):
        cand_pools[i]["s3_champion"] = (s3["va_oof"][:, i].astype(np.float64), s3["vc_oof"][:, i].astype(np.float64), s3["test_preds"][:, i].astype(np.float64))
        cand_pools[i]["layer1_ep"] = (anc["anc_va_tr"][va_idx, i].astype(np.float64), anc["anc_vc_tr"][vc_idx, i].astype(np.float64), anc["anc_te"][:, i].astype(np.float64))

    fan_ep_p = p25_dir / "p25_fan_ep_oof.npz"
    if fan_ep_p.exists():
        fe = np.load(fan_ep_p)
        f_ep_va = np.clip(np.round(np.where(fe["p_pos_va"] < 0.20, 0.0, np.where(fe["p_sat30_va"] >= 0.65, 30.0, 0.7 * fe["resid_va"] + 0.3 * fe["direct_va"])) * 4.0) / 4.0, 0.0, 30.0)
        f_ep_vc = np.clip(np.round(np.where(fe["p_pos_vc"] < 0.20, 0.0, np.where(fe["p_sat30_vc"] >= 0.65, 30.0, 0.7 * fe["resid_vc"] + 0.3 * fe["direct_vc"])) * 4.0) / 4.0, 0.0, 30.0)
        f_ep_te = np.clip(np.round(np.where(fe["p_pos_te"] < 0.20, 0.0, np.where(fe["p_sat30_te"] >= 0.65, 30.0, 0.7 * fe["resid_te"] + 0.3 * fe["direct_te"])) * 4.0) / 4.0, 0.0, 30.0)
        s3f_va, s3f_vc, s3f_te = cand_pools[3]["s3_champion"]
        for wf in [0.3, 0.5, 0.7, 1.0]:
            bva = np.clip(np.round((wf * f_ep_va + (1.0 - wf) * s3f_va) * 4.0) / 4.0, 0.0, 30.0)
            bvc = np.clip(np.round((wf * f_ep_vc + (1.0 - wf) * s3f_vc) * 4.0) / 4.0, 0.0, 30.0)
            bte = np.clip(np.round((wf * f_ep_te + (1.0 - wf) * s3f_te) * 4.0) / 4.0, 0.0, 30.0)
            cand_pools[3][f"fan_ep_{int(wf * 100):03d}"] = (bva, bvc, bte)

    for rmode in ["hard_ep_reset", "float_cont_ep_reset"]:
        rp = p25_dir / f"rollout_{rmode}.npz"
        if rp.exists():
            rz = np.load(rp)
            for tag in ["d25_e70", "d45_e80", "d70_e88"]:
                if f"{tag}_va" in rz:
                    for i in range(4):
                        r_va = rz[f"{tag}_va"][:, i].astype(np.float64)
                        r_vc = rz[f"{tag}_vc"][:, i].astype(np.float64)
                        r_te = rz[f"{tag}_te"][:, i].astype(np.float64)
                        cand_pools[i][f"roll_{rmode}_{tag}"] = (r_va, r_vc, r_te)
                        # Also test clean 50/50 blend with Layer 1 anchor
                        a_va, a_vc, a_te = cand_pools[i]["layer1_ep"]
                        m_va = 0.5 * r_va + 0.5 * a_va
                        m_vc = 0.5 * r_vc + 0.5 * a_vc
                        m_te = 0.5 * r_te + 0.5 * a_te
                        if i == 3:
                            m_va = np.clip(np.round(m_va * 4.0) / 4.0, 0.0, 30.0)
                            m_vc = np.clip(np.round(m_vc * 4.0) / 4.0, 0.0, 30.0)
                            m_te = np.clip(np.round(m_te * 4.0) / 4.0, 0.0, 30.0)
                        cand_pools[i][f"mix50_{rmode}_{tag}"] = (m_va, m_vc, m_te)

    chosen_names = []
    va_final = np.empty((len(va_idx), 4), dtype=np.float32)
    vc_final = np.empty((len(vc_idx), 4), dtype=np.float32)
    te_final = np.empty((len(test), 4), dtype=np.float32)
    all_table = {}

    for i, t in enumerate(TARGETS):
        base_va_m = float(np.abs(y_va[np.isfinite(y_va[:, i]), i] - cand_pools[i]["s3_champion"][0][np.isfinite(y_va[:, i])]).mean())
        base_vc_m = float(np.abs(y_vc[np.isfinite(y_vc[:, i]), i] - cand_pools[i]["s3_champion"][1][np.isfinite(y_vc[:, i])]).mean())

        t_rows = {}
        best_name = "s3_champion"
        best_score = base_va_m + base_vc_m
        for cname, (cva, cvc, cte) in cand_pools[i].items():
            mva = float(np.abs(y_va[np.isfinite(y_va[:, i]), i] - cva[np.isfinite(y_va[:, i])]).mean())
            mvc = float(np.abs(y_vc[np.isfinite(y_vc[:, i]), i] - cvc[np.isfinite(y_vc[:, i])]).mean())
            strict_win = (mva <= base_va_m + 1e-5) and (mvc <= base_vc_m + 1e-5) and (mva + mvc < base_va_m + base_vc_m - 1e-5)
            t_rows[cname] = {
                "va": round(mva, 5),
                "vc": round(mvc, 5),
                "d_va": round(mva - base_va_m, 5),
                "d_vc": round(mvc - base_vc_m, 5),
                "dual_win_vs_s3": bool(strict_win),
            }
            if strict_win and (mva + mvc < best_score - 1e-6):
                best_score = mva + mvc
                best_name = cname
        all_table[t] = t_rows
        chosen_names.append(best_name)
        va_final[:, i] = cand_pools[i][best_name][0].astype(np.float32)
        vc_final[:, i] = cand_pools[i][best_name][1].astype(np.float32)
        te_final[:, i] = cand_pools[i][best_name][2].astype(np.float32)

    va_scores = {t: round(float(np.abs(y_va[np.isfinite(y_va[:, i]), i] - va_final[np.isfinite(y_va[:, i]), i]).mean()), 5) for i, t in enumerate(TARGETS)}
    vc_scores = {t: round(float(np.abs(y_vc[np.isfinite(y_vc[:, i]), i] - vc_final[np.isfinite(y_vc[:, i]), i]).mean()), 5) for i, t in enumerate(TARGETS)}
    va_scores["weighted_mae"] = round(sum(va_scores[t] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)
    vc_scores["weighted_mae"] = round(sum(vc_scores[t] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)

    # Audit B & Cold-Tail checks
    region_map = compute_climate_regions(test)
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    has_q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    te_df = pd.DataFrame(te_final, index=test.index, columns=TARGETS)
    audit_b = compute_audit_b_test_gap(test, te_df, has_q1_hhs, region_map)
    te_out = test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    lt2 = np.isfinite(te_out) & (te_out < 2.0)

    # Episode-step diagnostic: Stage 3 Champion vs P2.5 Final
    ep_diag_s3 = _ep_bucket_breakdown(train, views, va_idx, vc_idx, s3["va_oof"], s3["vc_oof"])
    ep_diag_p25 = _ep_bucket_breakdown(train, views, va_idx, vc_idx, va_final, vc_final)

    np.savez(
        p25_dir / "p25_champion_oof.npz",
        va_idx=va_idx,
        va_oof=va_final,
        vc_idx=vc_idx,
        vc_oof=vc_final,
        test_preds=te_final,
    )

    dual_improved = (va_scores["weighted_mae"] < LOCKED_S3_VA["weighted_mae"]) and (vc_scores["weighted_mae"] < LOCKED_S3_VC["weighted_mae"])
    print("\n" + "=" * 92)
    print(f"P2.5 ASSEMBLE SUMMARY | chosen={dict(zip(TARGETS, chosen_names))} | dual_win={dual_improved}")
    print(f"  View A: {va_scores} (vs S3 {va_scores['weighted_mae'] - LOCKED_S3_VA['weighted_mae']:+.5f})")
    print(f"  View C Direct: {vc_scores} (vs S3 {vc_scores['weighted_mae'] - LOCKED_S3_VC['weighted_mae']:+.5f})")
    print("=" * 92, flush=True)

    # Kalman Anchor check on top of winning P2.5 Direct indoor prediction (if indoor changed)
    kalman_info = None
    if chosen_names[0] != "s3_champion":
        # Run Stage 2B Kalman Anchor check cleanly using _assemble_kalman_ar_matrix + _run_kalman_rollout
        kal_t0 = time.time()
        x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
        in_cols = routed_cols["indoor_temperature"]
        df_tr = train.copy()
        df_tr["ts"] = pd.to_datetime(df_tr["timestamp"], utc=True)
        df_tr["s1_cool"] = views["s1_vc_tr"][:, 1]
        df_tr["s1_heat"] = views["s1_vc_tr"][:, 2]
        direct_vc_s = pd.Series(np.nan, index=train.index, dtype=np.float64)
        direct_vc_s.iloc[vc_idx] = vc_final[:, 0]
        df_tr["direct_s2"] = direct_vc_s
        df_tr = df_tr.sort_values(["household_id", "ts"]).copy()
        x_tr_sorted = x_tr_exog.loc[df_tr.index, in_cols].copy()
        dt_min = df_tr.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
        consec_tr = dt_min == 30.0
        t_prev_tr = df_tr.groupby("household_id")["indoor_temperature"].shift(1)
        dT_tr = df_tr["indoor_temperature"] - t_prev_tr
        pre_m = df_tr["ts"] < "2017-09-01"
        sep_m = df_tr["ts"] >= "2017-09-01"
        fit_pre = pre_m & consec_tr & dT_tr.notna() & t_prev_tr.notna()

        rng = np.random.default_rng(42)
        tp_pre = t_prev_tr.loc[fit_pre].to_numpy(dtype=np.float64)
        tp_pre_n = tp_pre + rng.normal(0.0, 0.5, size=len(tp_pre))
        mdl_pre = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=31,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, force_col_wise=True,
            n_jobs=args.n_jobs, random_state=43, verbosity=-1,
        )
        mdl_pre.fit(_assemble_kalman_ar_matrix(df_tr.loc[fit_pre], x_tr_sorted.loc[fit_pre], tp_pre_n),
                    df_tr.loc[fit_pre, "indoor_temperature"].to_numpy(dtype=np.float64) - tp_pre_n)
        mdl_pre.set_params(n_jobs=1)

        pre_last = df_tr.loc[pre_m].groupby("household_id").last()
        sep_df = df_tr.loc[sep_m].copy().reset_index(drop=True)
        x_sep = x_tr_sorted.loc[df_tr.loc[sep_m].index].copy().reset_index(drop=True)
        sep_first = sep_df.groupby("household_id").first()
        init_sep = np.full(200, np.nan, dtype=np.float64)
        for h in range(1, 201):
            if h in pre_last.index and h in sep_first.index:
                if abs((sep_first.loc[h, "ts"] - pre_last.loc[h, "ts"]).total_seconds() / 60.0 - 30.0) < 1e-6:
                    init_sep[h - 1] = float(pre_last.loc[h, "indoor_temperature"])
        lambdas = [0.15, 0.20, 0.25, 0.30]
        p_sep_map, _ = _run_kalman_rollout(sep_df, x_sep, init_sep, sep_df["direct_s2"].to_numpy(), mdl_pre, lambdas)
        sep_true = sep_df["indoor_temperature"].to_numpy(dtype=np.float64)
        m_ev = np.isfinite(sep_true) & np.isfinite(sep_df["direct_s2"].to_numpy())
        best_lam = min(lambdas, key=lambda l: float(np.abs(sep_true[m_ev] - p_sep_map[l][m_ev]).mean()))
        kal_vc_in = float(np.abs(sep_true[m_ev] - p_sep_map[best_lam][m_ev]).mean())
        kal_vc_w = round(0.4 * kal_vc_in + 0.2 * vc_scores["cooling_energy"] + 0.2 * vc_scores["heating_energy"] + 0.2 * vc_scores["fan_energy"], 5)

        # Full Q4 Kalman fit
        fit_all = consec_tr & dT_tr.notna() & t_prev_tr.notna()
        tp_all = t_prev_tr.loc[fit_all].to_numpy(dtype=np.float64)
        tp_all_n = tp_all + rng.normal(0.0, 0.5, size=len(tp_all))
        mdl_full = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=31,
            colsample_bytree=0.7, subsample=0.8, subsample_freq=1, force_col_wise=True,
            n_jobs=args.n_jobs, random_state=43, verbosity=-1,
        )
        mdl_full.fit(_assemble_kalman_ar_matrix(df_tr.loc[fit_all], x_tr_sorted.loc[fit_all], tp_all_n),
                     df_tr.loc[fit_all, "indoor_temperature"].to_numpy(dtype=np.float64) - tp_all_n)
        mdl_full.set_params(n_jobs=1)

        tr_last = df_tr.groupby("household_id").last()
        init_q4 = np.array([float(tr_last.loc[h, "indoor_temperature"]) for h in range(1, 201)], dtype=np.float64)
        df_te = test[["household_id", "timestamp", "Outdoor_Temperature", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]].copy()
        df_te["orig_pos"] = np.arange(len(test), dtype=np.int64)
        df_te["ts"] = pd.to_datetime(df_te["timestamp"], utc=True)
        df_te["s1_cool"] = views["s1_va_te"][:, 1]
        df_te["s1_heat"] = views["s1_va_te"][:, 2]
        df_te["direct_s2"] = te_final[:, 0].astype(np.float64)
        df_te = df_te.sort_values(["household_id", "ts"]).copy()
        x_te_sorted = x_te_exog.loc[df_te["orig_pos"].to_numpy(), in_cols].reset_index(drop=True)
        df_te = df_te.reset_index(drop=True)
        p_q4_map, _ = _run_kalman_rollout(df_te, x_te_sorted, init_q4, df_te["direct_s2"].to_numpy(), mdl_full, [best_lam])
        q4_kal_aligned = np.empty(len(test), dtype=np.float32)
        q4_kal_aligned[df_te["orig_pos"].to_numpy()] = p_q4_map[best_lam].astype(np.float32)
        np.savez(p25_dir / "p25_kalman_preds.npz", best_lam=np.array([best_lam], dtype=np.float32), q4_kalman=q4_kal_aligned)

        kalman_info = {
            "best_lam": best_lam,
            "vc_indoor_mae": round(kal_vc_in, 5),
            "vc_wmae": kal_vc_w,
            "q4_min": round(float(q4_kal_aligned.min()), 4),
            "q4_max": round(float(q4_kal_aligned.max()), 4),
            "q4_mean": round(float(q4_kal_aligned.mean()), 5),
            "elapsed_sec": round(time.time() - kal_t0, 2),
        }
        print(f"[Kalman on P2.5] lam={best_lam} -> VC in={kal_vc_in:.5f} | VC WMAE={kal_vc_w:.5f} (vs S3 Kal {LOCKED_S3_VC_KALMAN:.5f})", flush=True)
    else:
        s2_kal = np.load(s2_dir / "s2_kalman_preds.npz")
        q4_kal_aligned = s2_kal["q4_kalman"]
        kal_vc_w = round(0.4 * 0.94918 + 0.2 * vc_scores["cooling_energy"] + 0.2 * vc_scores["heating_energy"] + 0.2 * vc_scores["fan_energy"], 5)
        kalman_info = {"reused_s2_kalman_lam": 0.25, "vc_indoor_mae": 0.94918, "vc_wmae": kal_vc_w}

    # Export validated P2.5 submissions ONLY if Dual-View strictly beats Stage 3 Champion
    exported_files = []
    if dual_improved and args.export_submissions:
        sample_sub = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
        sub_dir = ROOT / "submissions"
        p_dir = sub_dir / "lightgbm_dag_p25_episode_champion_direct.csv"
        out_d = build_and_validate_submission(test, te_df, sample_sub)
        assert out_d["indoor_temperature"].between(50.0, 95.0).all()
        assert (out_d["fan_energy"] <= 30.0).all()
        out_d.to_csv(p_dir, index=False)
        exported_files.append(str(p_dir))

        if kal_vc_w < vc_scores["weighted_mae"]:
            te_kal_df = te_df.copy()
            te_kal_df["indoor_temperature"] = q4_kal_aligned.astype(np.float64)
            p_kal = sub_dir / "lightgbm_dag_p25_episode_champion_kalman.csv"
            out_k = build_and_validate_submission(test, te_kal_df, sample_sub)
            assert out_k["indoor_temperature"].between(50.0, 95.0).all()
            out_k.to_csv(p_kal, index=False)
            exported_files.append(str(p_kal))

        s3_sub = pd.read_csv(sub_dir / "lightgbm_dag_p2_stage3_champion_direct.csv")
        print("[Compare P2.5 Direct vs S3 Direct]:", compare_predictions(pd.read_csv(p_dir), s3_sub), flush=True)

    summary_payload = {
        "chosen_per_target": dict(zip(TARGETS, chosen_names)),
        "dual_improved_vs_s3": bool(dual_improved),
        "view_a": va_scores,
        "view_c_direct": vc_scores,
        "deltas_vs_s3": {
            "view_a_wmae": round(va_scores["weighted_mae"] - LOCKED_S3_VA["weighted_mae"], 5),
            "view_c_direct_wmae": round(vc_scores["weighted_mae"] - LOCKED_S3_VC["weighted_mae"], 5),
        },
        "kalman_info": kalman_info,
        "test_pred_means": {t: round(float(te_df[t].mean()), 5) for t in TARGETS},
        "test_lt2f_means": {t: round(float(te_df.loc[lt2, t].mean()), 4) for t in TARGETS},
        "audit_b_test_gap": audit_b,
        "episode_bucket_s3": ep_diag_s3,
        "episode_bucket_p25": ep_diag_p25,
        "all_candidates_by_target": all_table,
        "exported_submissions": exported_files,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (p25_dir / "p25_champion_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    print(f"[ASSEMBLE COMPLETE] exported={exported_files} -> {p25_dir / 'p25_champion_summary.json'}", flush=True)


def run_verify(work_root: Path) -> None:
    """Fast alignment, Audit B heat_ep symmetry, and rollout smoke-test verification."""
    print("[Verify P2.5] Loading train, test, and Stage 1 arrays...", flush=True)
    s2_dir = work_root / "s2_work"
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    views = _build_all_episode_views(train, test, s2_dir)

    # Audit B check: p_heat_nohh & heat_ep_active in Test Q4 30-50F must show ZERO non-Q1 negative collapse!
    dates_tr = pd.to_datetime(train["timestamp"], utc=True)
    q1_hhs = set(int(h) for h in train.loc[dates_tr < "2017-04-01", "household_id"].unique())
    band = test["Outdoor_Temperature"].between(30.0, 50.0).to_numpy()
    is_q1 = test["household_id"].isin(q1_hhs).to_numpy()
    ph_te = views["s1_va_te_pr"][:, 1]
    ph_q1 = float(ph_te[band & is_q1].mean())
    ph_nq = float(ph_te[band & ~is_q1].mean())
    h_act_te = views["ep_va_te"]["heat_ep_active"].to_numpy()
    r_q1 = float(h_act_te[band & is_q1].mean())
    r_nq = float(h_act_te[band & ~is_q1].mean())
    rel_diff = (r_nq - r_q1) / max(r_q1, 1e-6)
    print(
        f"[Verify Audit B 30-50F] p_heat_nohh: Q1={ph_q1:.4f}, nonQ1={ph_nq:.4f} | "
        f"heat_ep_active: Q1={r_q1:.4f}, nonQ1={r_nq:.4f} (rel={rel_diff*100:+.2f}%)",
        flush=True,
    )
    assert abs(ph_nq - ph_q1) <= 0.02, f"Raw p_heat_nohh asymmetry too large: {ph_q1:.4f} vs {ph_nq:.4f}"
    assert rel_diff >= -0.05 and abs(rel_diff) <= 0.12, f"Audit B heat_ep_active abnormal: {rel_diff:.4f}"

    # Verify episode feature shapes & smoke-test rollout schedule
    assert views["ep_va_tr"].shape == (len(train), 35)
    assert views["ep_va_te"].shape == (len(test), 35)
    assert views["ep_vc_tr"].shape == (len(train), 35)
    rs_h, er_h = _compute_rollout_schedule(
        views["meta_va_comb"]["consec"].to_numpy(),
        views["meta_va_comb"]["trig_sp"].to_numpy(),
        views["meta_va_comb"]["any_act"].to_numpy(),
        "hard_ep_reset",
        max_k=32,
    )
    rs_f, er_f = _compute_rollout_schedule(
        views["meta_va_comb"]["consec"].to_numpy(),
        views["meta_va_comb"]["trig_sp"].to_numpy(),
        views["meta_va_comb"]["any_act"].to_numpy(),
        "float_cont_ep_reset",
        max_k=32,
    )
    assert (rs_h <= 31).all() and (rs_f >= 0).all() and (rs_f <= 31).all()

    # Smoke-test categorical parity between train-only VA base and combined VA+Test base
    va_sched_cats = sorted(pd.concat([train["Schedule"], test["Schedule"]]).fillna("__MISSING__").astype(str).unique().tolist())
    b_tr_sm = _build_rollout_base_features(train.iloc[:500], views["ep_va_tr"].iloc[:500], sched_cats=va_sched_cats)
    b_te_sm = _build_rollout_base_features(test.iloc[:500], views["ep_va_te"].iloc[:500], sched_cats=va_sched_cats)
    assert b_tr_sm["Schedule"].dtype == b_te_sm["Schedule"].dtype
    assert b_tr_sm["household_id"].dtype == b_te_sm["household_id"].dtype
    print(f"[Verify PASSED] hard active rows={(rs_h >= 0).sum():,}, float_cont rows={(rs_f >= 0).sum():,}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["verify", "stage2_ep", "stage3_fan_ep", "rollout", "assemble"],
        default="verify",
    )
    parser.add_argument("--work-root", type=str, default=str(DEFAULT_SCRATCH_ROOT))
    parser.add_argument("--variant", type=str, default="p25_in_ep_col08")
    parser.add_argument("--reset-mode", choices=["hard_ep_reset", "float_cont_ep_reset"], default="hard_ep_reset")
    parser.add_argument("--export-submissions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-jobs", type=int, default=40)
    args = parser.parse_args()

    wroot = Path(args.work_root)
    refresh_locked_s3(wroot)
    if args.mode == "verify":
        run_verify(wroot)
    elif args.mode == "stage2_ep":
        run_stage2_ep(args)
    elif args.mode == "stage3_fan_ep":
        run_stage3_fan_ep(args)
    elif args.mode == "rollout":
        run_rollout(args)
    elif args.mode == "assemble":
        run_assemble(args)


if __name__ == "__main__":
    main()
