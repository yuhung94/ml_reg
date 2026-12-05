"""Modular Stage 1 HVAC physical feature groups and strictly leak-free LOMO household priors."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from baseline import TARGETS
    from fe_v2_experiment import build_v2_features
except ImportError:
    from src.baseline import TARGETS
    from src.fe_v2_experiment import build_v2_features


def build_v2_nodoy_base(combined: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return locked 62-feature v2_nodoy exogenous base matrix and ordered column list."""
    x_full, variants = build_v2_features(combined)
    cols = [c for c in variants["all_v2"] if c != "dayofyear"]
    assert len(cols) == 62, f"Expected 62 v2_nodoy cols, got {len(cols)}"
    return x_full[cols], cols


def _signed_max_abs(mat: np.ndarray) -> np.ndarray:
    """Return row-wise element with largest absolute magnitude, preserving sign and all-NaN rows."""
    all_na = np.isnan(mat).all(axis=1)
    safe = np.nan_to_num(mat, nan=0.0)
    best_col = np.argmax(np.abs(safe), axis=1)
    vals = safe[np.arange(len(mat)), best_col]
    return np.where(all_na, np.nan, vals)


def build_hvac_physics_groups(
    combined: pd.DataFrame,
    base_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build 5 target-free HVAC physical feature groups within consecutive 30-min segments."""
    time_utc = pd.to_datetime(combined["timestamp"], utc=True)
    order = pd.DataFrame(
        {"household_id": combined["household_id"], "time": time_utc},
        index=combined.index,
    ).sort_values(["household_id", "time"])
    idx = order.index
    previous = order["time"].groupby(order["household_id"]).diff().eq(pd.Timedelta(minutes=30))
    segments = (~previous).cumsum()

    out_s = combined.loc[idx, "Outdoor_Temperature"].astype(np.float64)
    hum_s = combined.loc[idx, "Outdoor_Humidity"].astype(np.float64)
    csp_s = combined.loc[idx, "Indoor_CoolSetpoint"].astype(np.float64)
    hsp_s = combined.loc[idx, "Indoor_HeatSetpoint"].astype(np.float64)
    cool_delta = out_s - csp_s
    heat_delta = hsp_s - out_s

    seg_out = out_s.groupby(segments)
    seg_hum = hum_s.groupby(segments)
    seg_csp = csp_s.groupby(segments)
    seg_hsp = hsp_s.groupby(segments)

    out_24h_min = base_df.loc[idx, "outdoor_24h_min"].astype(np.float64)
    out_24h_max = base_df.loc[idx, "outdoor_24h_max"].astype(np.float64)
    local_solar_hr = base_df.loc[idx, "local_solar_hour"].astype(np.float64)

    # 1. G_rc_deg: 1-RC building envelope low-pass filters & positive degree-hours
    g_rc = pd.DataFrame(index=idx)
    ewm_6h = seg_out.transform(lambda s: s.ewm(halflife=8.32, min_periods=1).mean())
    ewm_24h = seg_out.transform(lambda s: s.ewm(halflife=33.27, min_periods=1).mean())
    ewm_48h = seg_out.transform(lambda s: s.ewm(halflife=66.54, min_periods=1).mean())
    g_rc["out_ewm_6h"] = ewm_6h
    g_rc["out_ewm_24h"] = ewm_24h
    g_rc["out_ewm_48h"] = ewm_48h
    g_rc["out_minus_ewm24"] = out_s - ewm_24h
    g_rc["out_minus_ewm48"] = out_s - ewm_48h
    hdh_pos = np.maximum(0.0, heat_delta)
    cdh_pos = np.maximum(0.0, cool_delta)
    g_rc["hdh_pos"] = hdh_pos
    g_rc["cdh_pos"] = cdh_pos
    g_rc["hdh_24h_mean"] = pd.Series(hdh_pos, index=idx).groupby(segments).transform(
        lambda s: s.rolling(48, min_periods=1).mean()
    )
    g_rc["cdh_24h_mean"] = pd.Series(cdh_pos, index=idx).groupby(segments).transform(
        lambda s: s.rolling(48, min_periods=1).mean()
    )
    g_rc["hdh_ewm_24h"] = pd.Series(hdh_pos, index=idx).groupby(segments).transform(
        lambda s: s.ewm(halflife=33.27, min_periods=1).mean()
    )

    # 2. G_solar_dtr: Clear-sky diurnal solar radiation proxy & weather-front slope
    g_sol = pd.DataFrame(index=idx)
    dtr = out_24h_max - out_24h_min
    g_sol["outdoor_24h_range"] = dtr
    g_sol["outdoor_pos_in_24h"] = (out_s - out_24h_min) / np.maximum(dtr, 1.0)
    daylight_wt = np.maximum(0.0, np.sin(np.pi * np.clip(local_solar_hr - 6.0, 0.0, 12.0) / 12.0))
    g_sol["solar_daylight_wt"] = daylight_wt
    g_sol["solar_gain_proxy"] = dtr * daylight_wt
    g_sol["outdoor_48h_trend"] = ewm_6h - ewm_48h

    # 3. G_smart_rec: ecobee Smart Recovery horizon, steps-until-change, vacation low-setpoint
    g_sr = pd.DataFrame(index=idx)
    csp_leads = []
    hsp_leads = []
    for k in (1, 2, 3, 4):
        cl = seg_csp.shift(-k) - csp_s
        hl = seg_hsp.shift(-k) - hsp_s
        csp_leads.append(cl.to_numpy(dtype=np.float64))
        hsp_leads.append(hl.to_numpy(dtype=np.float64))
        if k in (3, 4):
            g_sr[f"cool_sp_lead_{k}"] = cl
            g_sr[f"heat_sp_lead_{k}"] = hl

    actual_chg = (base_df.loc[idx, "cool_sp_change"].fillna(0.0) != 0.0) | (
        base_df.loc[idx, "heat_sp_change"].fillna(0.0) != 0.0
    )
    pos = np.arange(len(idx), dtype=np.float64)
    chg_pos = pd.Series(np.where(actual_chg, pos, np.nan), index=idx)
    next_chg_pos = chg_pos.groupby(segments).bfill().to_numpy(dtype=np.float64)
    g_sr["steps_until_sp_change"] = np.minimum(
        np.where(np.isfinite(next_chg_pos), next_chg_pos - pos, 48.0), 48.0
    )
    g_sr["next_heat_sp_jump_2h"] = _signed_max_abs(np.column_stack(hsp_leads))
    g_sr["next_cool_sp_jump_2h"] = _signed_max_abs(np.column_stack(csp_leads))
    g_sr["heat_sp_low_24h_frac"] = (
        (hsp_s <= 62.0)
        .astype(np.float64)
        .groupby(segments)
        .transform(lambda s: s.rolling(48, min_periods=1).mean())
    )
    g_sr["cool_sp_high_24h_frac"] = (
        (csp_s >= 80.0)
        .astype(np.float64)
        .groupby(segments)
        .transform(lambda s: s.rolling(48, min_periods=1).mean())
    )

    # 4. G_psychro: Psychrometrics (dewpoint, humidity ratio, moist air enthalpy)
    g_psy = pd.DataFrame(index=idx)
    t_c = (out_s - 32.0) * (5.0 / 9.0)
    rh = np.clip(hum_s, 1.0, 100.0)
    a_mag, b_mag = 17.625, 243.04
    gamma = np.log(rh / 100.0) + a_mag * t_c / (b_mag + t_c)
    td_c = b_mag * gamma / (a_mag - gamma)
    td_f = td_c * (9.0 / 5.0) + 32.0
    es = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))
    e_vp = (rh / 100.0) * es
    w_kg = 0.622 * e_vp / np.maximum(1013.25 - e_vp, 10.0)
    enthalpy = 1.006 * t_c + w_kg * (2501.0 + 1.86 * t_c)
    g_psy["outdoor_dewpoint_f"] = td_f
    g_psy["outdoor_humidity_ratio"] = 1000.0 * w_kg
    g_psy["outdoor_enthalpy"] = enthalpy
    g_psy["dewpoint_minus_cool_sp"] = td_f - csp_s
    g_psy["outdoor_hum_6h_mean"] = seg_hum.transform(lambda s: s.rolling(12, min_periods=1).mean())
    g_psy["outdoor_hum_24h_mean"] = seg_hum.transform(lambda s: s.rolling(48, min_periods=1).mean())

    # 5. G_balance: Heat-pump balance-point hinges & nonlinear heating slope
    g_bal = pd.DataFrame(index=idx)
    g_bal["cold_hinge_45"] = np.maximum(0.0, 45.0 - out_s)
    g_bal["cold_hinge_35"] = np.maximum(0.0, 35.0 - out_s)
    g_bal["cold_hinge_20"] = np.maximum(0.0, 20.0 - out_s)
    g_bal["hot_hinge_80"] = np.maximum(0.0, out_s - 80.0)
    g_bal["heat_delta_pos_sq"] = (np.maximum(0.0, heat_delta) ** 2) / 100.0

    groups = {
        "G_rc_deg": list(g_rc.columns),
        "G_solar_dtr": list(g_sol.columns),
        "G_smart_rec": list(g_sr.columns),
        "G_psychro": list(g_psy.columns),
        "G_balance": list(g_bal.columns),
    }
    feat_df = pd.concat([g_rc, g_sol, g_sr, g_psy, g_bal], axis=1).loc[combined.index]
    for c in feat_df.columns:
        feat_df[c] = feat_df[c].astype(np.float32)
        assert not np.isinf(feat_df[c].to_numpy()).any(), f"Inf detected in {c}"

    return feat_df, groups


# ---------------------------------------------------------------------------
# Leak-Free Q2-Q3 Cross-Season Household Target Priors (LOMO protected)
# ---------------------------------------------------------------------------
FAN_PRIOR_COLS = [
    "pr_off_fan_mean",
    "pr_off_fan_med",
    "pr_off_fan_zero_rate",
    "pr_off_fan_30_rate",
    "pr_off_fan_sched_med",
    "pr_cool_fan_overrun",
    "pr_has_cool_2stage",
    "pr_heat_fan_zero_rate",
]

THERMAL_PRIOR_COLS = [
    "pr_in_minus_hsp_med",
    "pr_in_minus_csp_med",
    "pr_in_pos_db_med",
    "pr_in_minus_out_off_med",
    "pr_in_resid_std",
    "pr_cool_on_rate_hot",
    "pr_cool_per_deg",
    "pr_rc_a_out",
    "pr_heat_chilly_mean",
    "pr_heat_chilly_on_rate",
]


def _compute_pool_stats(
    pool_df: pd.DataFrame,
    allowed_months: list[int],
    excluded_month: int | None,
) -> tuple[pd.DataFrame, dict[tuple[int, str], float]]:
    """Compute per-household target statistics strictly inside allowed_months \\ {excluded_month}."""
    assert not (pool_df["month"] <= 3).any(), "Leakage check failed: Q1 rows entered warm-season prior pool!"
    assert pool_df["month"].isin(allowed_months).all(), "Pool contains disallowed months!"
    if excluded_month is not None:
        assert not (pool_df["month"] == excluded_month).any(), (
            f"LOMO leakage check failed: excluded month {excluded_month} found in pool!"
        )

    hids = np.arange(1, 201, dtype=int)
    hh_tbl = pd.DataFrame(index=pd.Index(hids, name="household_id"), columns=FAN_PRIOR_COLS + THERMAL_PRIOR_COLS, dtype=np.float64)
    hh_tbl = hh_tbl.drop(columns=["pr_off_fan_sched_med"])

    # Compute row-level pre-masks
    c = pool_df["cooling_energy"].to_numpy(dtype=np.float64)
    h = pool_df["heating_energy"].to_numpy(dtype=np.float64)
    f = pool_df["fan_energy"].to_numpy(dtype=np.float64)
    in_t = pool_df["indoor_temperature"].to_numpy(dtype=np.float64)
    out_t = pool_df["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    csp = pool_df["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64)
    hsp = pool_df["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64)
    t_prev = pool_df["t_prev"].to_numpy(dtype=np.float64)
    dT = pool_df["dT"].to_numpy(dtype=np.float64)
    sched = pool_df["Schedule_clean"].to_numpy()
    hh_arr = pool_df["household_id"].to_numpy(dtype=int)

    off_m = (c == 0) & (h == 0)
    co_m = (c > 0) & (h == 0)
    ho_m = (h > 0) & (c == 0)

    # OFF stats
    off_df = pd.DataFrame(
        {
            "hh": hh_arr[off_m],
            "f": f[off_m],
            "f_zero": (f[off_m] == 0).astype(np.float64),
            "f_30": np.isclose(f[off_m], 30.0).astype(np.float64),
            "in_minus_out": in_t[off_m] - out_t[off_m],
            "sched": sched[off_m],
        }
    )
    g_off = off_df.groupby("hh")
    cnt_off = g_off["f"].count()
    valid_off = cnt_off[cnt_off >= 20].index
    hh_tbl.loc[valid_off, "pr_off_fan_mean"] = g_off["f"].mean().loc[valid_off]
    hh_tbl.loc[valid_off, "pr_off_fan_med"] = g_off["f"].median().loc[valid_off]
    hh_tbl.loc[valid_off, "pr_off_fan_zero_rate"] = g_off["f_zero"].mean().loc[valid_off]
    hh_tbl.loc[valid_off, "pr_off_fan_30_rate"] = g_off["f_30"].mean().loc[valid_off]
    hh_tbl.loc[valid_off, "pr_in_minus_out_off_med"] = g_off["in_minus_out"].median().loc[valid_off]

    # Schedule-specific OFF fan median (count >= 20)
    sc_agg = off_df.groupby(["hh", "sched"])["f"].agg(["count", "median"])
    sched_dict: dict[tuple[int, str], float] = {
        (int(k[0]), str(k[1])): float(v)
        for k, v in sc_agg.loc[sc_agg["count"] >= 20, "median"].items()
    }

    # COOL > 0 stats (n_cool >= 10)
    co_df = pd.DataFrame(
        {
            "hh": hh_arr[co_m],
            "overrun": np.clip(f[co_m] - np.minimum(c[co_m], 30.0), 0.0, 5.0),
            "is_2s": (c[co_m] > 30.01).astype(np.float64),
        }
    )
    g_co = co_df.groupby("hh")
    cnt_co = g_co["overrun"].count()
    valid_co = cnt_co[cnt_co >= 10].index
    hh_tbl.loc[valid_co, "pr_cool_fan_overrun"] = g_co["overrun"].median().loc[valid_co]
    hh_tbl.loc[valid_co, "pr_has_cool_2stage"] = g_co["is_2s"].mean().loc[valid_co]

    # HEAT > 0 stats (n_heat >= 10 -> else stays NaN explicitly!)
    ho_df = pd.DataFrame({"hh": hh_arr[ho_m], "f_zero": (f[ho_m] == 0).astype(np.float64)})
    g_ho = ho_df.groupby("hh")
    cnt_ho = g_ho["f_zero"].count()
    valid_ho = cnt_ho[cnt_ho >= 10].index
    hh_tbl.loc[valid_ho, "pr_heat_fan_zero_rate"] = g_ho["f_zero"].mean().loc[valid_ho]

    # Indoor setpoint offset & deviation stats (min n >= 50)
    db = np.maximum(csp - hsp, 0.5)
    in_df = pd.DataFrame(
        {
            "hh": hh_arr,
            "in_m_hsp": in_t - hsp,
            "in_m_csp": in_t - csp,
            "in_pos_db": (in_t - hsp) / db,
            "in_resid": in_t - 0.5 * (csp + hsp),
        }
    )
    g_in = in_df.groupby("hh")
    cnt_in = g_in["in_m_hsp"].count()
    valid_in = cnt_in[cnt_in >= 50].index
    hh_tbl.loc[valid_in, "pr_in_minus_hsp_med"] = g_in["in_m_hsp"].median().loc[valid_in]
    hh_tbl.loc[valid_in, "pr_in_minus_csp_med"] = g_in["in_m_csp"].median().loc[valid_in]
    hh_tbl.loc[valid_in, "pr_in_pos_db_med"] = g_in["in_pos_db"].median().loc[valid_in]
    hh_tbl.loc[valid_in, "pr_in_resid_std"] = g_in["in_resid"].std().loc[valid_in]

    # Hot cooling responsiveness (cool_delta > 0, min n >= 20)
    cd = out_t - csp
    hot_m = cd > 0.0
    if hot_m.any():
        hot_df = pd.DataFrame(
            {
                "hh": hh_arr[hot_m],
                "on": (c[hot_m] > 0).astype(np.float64),
                "per_deg": c[hot_m] / np.maximum(cd[hot_m], 2.0),
            }
        )
        g_hot = hot_df.groupby("hh")
        cnt_hot = g_hot["on"].count()
        valid_hot = cnt_hot[cnt_hot >= 20].index
        hh_tbl.loc[valid_hot, "pr_cool_on_rate_hot"] = g_hot["on"].mean().loc[valid_hot]
        hh_tbl.loc[valid_hot, "pr_cool_per_deg"] = g_hot["per_deg"].mean().loc[valid_hot]

    # Chilly heating responsiveness (heat_delta > 10 in Apr-Sep, min n >= 15)
    hd = hsp - out_t
    chilly_m = hd > 10.0
    if chilly_m.any():
        ch_df = pd.DataFrame(
            {
                "hh": hh_arr[chilly_m],
                "heat": h[chilly_m],
                "on": (h[chilly_m] > 0).astype(np.float64),
            }
        )
        g_ch = ch_df.groupby("hh")
        cnt_ch = g_ch["heat"].count()
        valid_ch = cnt_ch[cnt_ch >= 15].index
        hh_tbl.loc[valid_ch, "pr_heat_chilly_mean"] = g_ch["heat"].mean().loc[valid_ch]
        hh_tbl.loc[valid_ch, "pr_heat_chilly_on_rate"] = g_ch["on"].mean().loc[valid_ch]

    # Ridge-regularized OFF RC envelope leakiness a_out (min n >= 100, ridge=50.0)
    rc_m = off_m & np.isfinite(dT) & np.isfinite(out_t) & np.isfinite(t_prev)
    if rc_m.any():
        dx = out_t[rc_m] - t_prev[rc_m]
        dy = dT[rc_m]
        rc_df = pd.DataFrame({"hh": hh_arr[rc_m], "dx": dx, "dy": dy})
        for hid, grp in rc_df.groupby("hh"):
            if len(grp) < 100:
                continue
            xg = grp["dx"].to_numpy(dtype=np.float64)
            yg = grp["dy"].to_numpy(dtype=np.float64)
            xmat = np.column_stack([np.ones(len(xg)), xg])
            xtx = xmat.T @ xmat + np.diag([1e-4, 50.0])
            beta = np.linalg.solve(xtx, xmat.T @ yg)
            hh_tbl.loc[int(hid), "pr_rc_a_out"] = float(beta[1])

    return hh_tbl, sched_dict


def build_leakfree_hh_priors(
    train: pd.DataFrame,
    eval_frame: pd.DataFrame,
    mode: str,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Compute strictly leak-free Q2-Q3 household priors with Leave-One-Month-Out protection."""
    if mode not in ("view_a", "view_c", "test_q4"):
        raise ValueError(f"Unsupported prior mode: {mode}")

    allowed_months = [4, 5, 6, 7, 8] if mode == "view_c" else [4, 5, 6, 7, 8, 9]

    # Build chronological t_prev & dT BEFORE dropping any target-NaN rows
    tr = train.copy()
    tr_ts = pd.to_datetime(tr["timestamp"], utc=True)
    tr["ts"] = tr_ts
    tr = tr.sort_values(["household_id", "ts"]).reset_index(drop=True)
    consec = (tr.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0) == 30.0
    t_prev = tr.groupby("household_id")["indoor_temperature"].shift(1)
    tr["t_prev"] = t_prev
    tr["dT"] = np.where(consec, tr["indoor_temperature"] - t_prev, np.nan)
    tr["month"] = tr["ts"].dt.month
    tr["Schedule_clean"] = tr["Schedule"].fillna("__MISSING__").astype(str)

    base_pool = tr[tr["month"].isin(allowed_months)].dropna(subset=TARGETS).copy()
    if mode == "view_c":
        assert not (base_pool["month"] == 9).any(), "September leaked into View C prior pool!"
    assert not (base_pool["month"] <= 3).any(), "Q1 leaked into warm-season prior pool!"

    # Precompute full allowed pool + LOMO pools
    pool_tables: dict[int | None, tuple[pd.DataFrame, dict[tuple[int, str], float]]] = {}
    pool_tables[None] = _compute_pool_stats(base_pool, allowed_months, excluded_month=None)

    eval_ts = pd.to_datetime(eval_frame["timestamp"], utc=True)
    eval_months = eval_ts.dt.month.to_numpy()
    eval_hids = eval_frame["household_id"].to_numpy(dtype=int)
    eval_scheds = eval_frame["Schedule"].fillna("__MISSING__").astype(str).to_numpy()

    if mode in ("view_a", "view_c"):
        for m in allowed_months:
            if (eval_months == m).any():
                sub_pool = base_pool[base_pool["month"] != m]
                pool_tables[m] = _compute_pool_stats(sub_pool, allowed_months, excluded_month=m)
    elif mode == "test_q4":
        assert (eval_months >= 10).all(), "test_q4 priors called on non-Q4 rows!"

    # Assign priors row-by-row according to each eval row's LOMO bucket
    all_cols = FAN_PRIOR_COLS + THERMAL_PRIOR_COLS
    out_arr = np.full((len(eval_frame), len(all_cols)), np.nan, dtype=np.float32)

    # Which bucket key each eval row maps to: `m` if m in allowed_months, else `None`
    bucket_keys = np.array([int(m) if int(m) in allowed_months else -1 for m in eval_months], dtype=int)
    sched_col_idx = all_cols.index("pr_off_fan_sched_med")
    glob_med_col_idx = all_cols.index("pr_off_fan_med")
    other_cols = [c for c in all_cols if c != "pr_off_fan_sched_med"]
    other_col_idxs = [all_cols.index(c) for c in other_cols]

    for b_val in np.unique(bucket_keys):
        key = None if b_val == -1 else int(b_val)
        row_mask = bucket_keys == b_val
        hh_tbl, sched_dict = pool_tables[key]

        # Vectorized map for household-level stats
        tbl_mat = hh_tbl.reindex(np.arange(1, 201))[other_cols].to_numpy(dtype=np.float32)
        h_pos = eval_hids[row_mask] - 1
        out_arr[np.ix_(row_mask, other_col_idxs)] = tbl_mat[h_pos]

        # Schedule-specific fallback to household median OFF fan
        row_hids = eval_hids[row_mask]
        row_scheds = eval_scheds[row_mask]
        glob_vals = out_arr[row_mask, glob_med_col_idx]
        sched_vals = np.array(
            [
                sched_dict.get((int(hh), sc), float(gv))
                for hh, sc, gv in zip(row_hids, row_scheds, glob_vals)
            ],
            dtype=np.float32,
        )
        out_arr[row_mask, sched_col_idx] = sched_vals

    assert not np.isinf(out_arr).any(), f"Inf found in leak-free priors ({mode})"
    priors_df = pd.DataFrame(out_arr, index=eval_frame.index, columns=all_cols)
    prior_groups = {
        "P_fan_equip": list(FAN_PRIOR_COLS),
        "P_thermal_load": list(THERMAL_PRIOR_COLS),
    }
    return priors_df, prior_groups
