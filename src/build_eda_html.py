"""Build an interactive Plotly HTML EDA report aligned with communications/eda/eda_report.md."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from eda_plots import (
        NUM_FEATURES,
        TARGETS,
        get_household_quarter_groups,
        load_data,
        select_representative_households,
    )
    from eda_hvac_regimes import (
        DEADBAND_ORDER,
        REGIME_ORDER,
        classify_deadband,
        fast_corr,
        fast_roc_auc,
    )
except ImportError:
    from src.eda_plots import (
        NUM_FEATURES,
        TARGETS,
        get_household_quarter_groups,
        load_data,
        select_representative_households,
    )
    from src.eda_hvac_regimes import (
        DEADBAND_ORDER,
        REGIME_ORDER,
        classify_deadband,
        fast_corr,
        fast_roc_auc,
    )


OUT_HTML = Path("communications/eda/eda_report.html")


def clean_list(values) -> list:
    """Convert iterable of numbers/timestamps into JSON-safe Python primitives without NaN."""
    out = []
    for v in values:
        if v is None:
            out.append(None)
        elif isinstance(v, (float, np.floating)):
            out.append(None if (np.isnan(v) or np.isinf(v)) else round(float(v), 4))
        elif isinstance(v, (int, np.integer)):
            out.append(int(v))
        else:
            out.append(str(v))
    return out


def build_payload(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Compute all aggregated payloads for the 9 interactive Plotly charts."""
    payload: dict = {}

    # 1. Panel coverage: monthly + staggered start
    tr_m = (
        train.assign(month=train["timestamp"].dt.tz_localize(None).dt.to_period("M"))
        .groupby("month")
        .agg(rows=("timestamp", "size"), hh=("household_id", "nunique"))
    )
    tr_m["split"] = "Train"
    te_m = (
        test.assign(month=test["timestamp"].dt.tz_localize(None).dt.to_period("M"))
        .groupby("month")
        .agg(rows=("timestamp", "size"), hh=("household_id", "nunique"))
    )
    te_m["split"] = "Test"
    monthly = pd.concat([tr_m, te_m])
    days = monthly.index.to_timestamp().days_in_month
    monthly["cov_pct"] = monthly["rows"] / (days * 48 * 200) * 100.0

    q_groups = get_household_quarter_groups(train)
    span = train.groupby("household_id").agg(
        min_ts=("timestamp", "min"),
        max_ts=("timestamp", "max"),
        rows=("timestamp", "size"),
    )
    span["q_group"] = q_groups
    span = span.sort_values("min_ts").reset_index()
    t0 = train["timestamp"].min()
    span["start_day"] = (span["min_ts"] - t0).dt.total_seconds() / 86400.0
    span["dur_day"] = (span["max_ts"] - span["min_ts"]).dt.total_seconds() / 86400.0 + 1 / 48.0

    staggered = {}
    for qg in ["Q1,Q2,Q3", "Q2,Q3", "Q3"]:
        sub = span[span["q_group"] == qg]
        staggered[qg] = {
            "y": clean_list(sub.index + 1),
            "base": clean_list(sub["start_day"]),
            "dur": clean_list(sub["dur_day"]),
            "hh": clean_list(sub["household_id"]),
            "rows": clean_list(sub["rows"]),
            "min_ts": [ts.strftime("%Y-%m-%d") for ts in sub["min_ts"]],
        }

    payload["fig1"] = {
        "months": [f"{m.month}月" for m in monthly.index.to_timestamp()],
        "hh": clean_list(monthly["hh"]),
        "rows": clean_list(monthly["rows"]),
        "cov_pct": clean_list(monthly["cov_pct"]),
        "split": list(monthly["split"]),
        "staggered": staggered,
        "train_end_day": round(float((train["timestamp"].max() - t0).total_seconds() / 86400.0), 2),
        "test_end_day": round(float((test["timestamp"].max() - t0).total_seconds() / 86400.0), 2),
        "month_ticks": [
            round(float((m - t0).total_seconds() / 86400.0), 2)
            for m in pd.date_range("2017-01-01", "2018-01-01", freq="MS", tz="UTC")
        ],
        "month_tick_labels": [f"{m.month}月" for m in pd.date_range("2017-01-01", "2018-01-01", freq="MS", tz="UTC")],
    }

    # 2. Seasonal shift & per-household OOD
    tr_q = (train["timestamp"].dt.month - 1) // 3 + 1
    bins_t = np.linspace(-20, 115, 55)
    centers_t = 0.5 * (bins_t[:-1] + bins_t[1:])
    shift_curves = []
    for label, s in [
        ("Train Q1 (1–3月)", train.loc[tr_q == 1, "Outdoor_Temperature"].dropna()),
        ("Train Q2 (4–6月)", train.loc[tr_q == 2, "Outdoor_Temperature"].dropna()),
        ("Train Q3 (7–9月)", train.loc[tr_q == 3, "Outdoor_Temperature"].dropna()),
        ("Test Q4 (10–12月)", test["Outdoor_Temperature"].dropna()),
    ]:
        hist, _ = np.histogram(s.to_numpy(), bins=bins_t, density=True)
        shift_curves.append(
            {
                "name": f"{label} (均值 {s.mean():.1f}°F)",
                "x": clean_list(centers_t),
                "y": clean_list(hist),
            }
        )

    hh_min = train.groupby("household_id")["Outdoor_Temperature"].min()
    te_joined = test[["household_id", "Outdoor_Temperature"]].join(hh_min.rename("tr_min"), on="household_id")
    te_joined["below_min"] = te_joined["Outdoor_Temperature"] < te_joined["tr_min"]
    hh_ood_pct = te_joined.groupby("household_id")["below_min"].mean() * 100.0
    ood_df = pd.DataFrame({"ood_pct": hh_ood_pct, "q_group": q_groups})
    bins_ood = np.linspace(0, 100, 26)
    ood_centers = 0.5 * (bins_ood[:-1] + bins_ood[1:])
    ood_hist = {}
    for qg in ["Q1,Q2,Q3", "Q2,Q3", "Q3"]:
        vals = ood_df.loc[ood_df["q_group"] == qg, "ood_pct"].to_numpy()
        cnts, _ = np.histogram(vals, bins=bins_ood)
        ood_hist[qg] = {
            "counts": clean_list(cnts),
            "mean": round(float(vals.mean()), 2),
        }

    payload["fig2"] = {
        "shift_curves": shift_curves,
        "global_min": round(float(train["Outdoor_Temperature"].min()), 1),
        "ood_x": clean_list(ood_centers),
        "ood_hist": ood_hist,
        "overall_ood": round(float(te_joined["below_min"].mean() * 100.0), 2),
    }

    # 3. Monthly target means & zero rates
    tr_tmp = train.copy()
    tr_tmp["month"] = tr_tmp["timestamp"].dt.tz_localize(None).dt.to_period("M")
    m_mean = tr_tmp.groupby("month")[TARGETS].mean()
    m_zero = (
        tr_tmp.assign(
            cool_z=tr_tmp["cooling_energy"] == 0,
            heat_z=tr_tmp["heating_energy"] == 0,
            fan_z=tr_tmp["fan_energy"] == 0,
        )
        .groupby("month")[["cool_z", "heat_z", "fan_z"]]
        .mean()
        * 100.0
    )
    payload["fig3"] = {
        "months": [f"{m.month}月" for m in m_mean.index.to_timestamp()],
        "indoor_temperature": clean_list(m_mean["indoor_temperature"]),
        "cooling_energy": clean_list(m_mean["cooling_energy"]),
        "heating_energy": clean_list(m_mean["heating_energy"]),
        "fan_energy": clean_list(m_mean["fan_energy"]),
        "cool_zero": clean_list(m_zero["cool_z"]),
        "heat_zero": clean_list(m_zero["heat_z"]),
        "fan_zero": clean_list(m_zero["fan_z"]),
    }

    # 4. Target distributions (binned for compact fast HTML)
    valid = train[TARGETS].dropna()
    dist_data = {}
    s_in = valid["indoor_temperature"]
    h_in, e_in = np.histogram(s_in.to_numpy(), bins=55)
    dist_data["indoor_temperature"] = {
        "x": clean_list(0.5 * (e_in[:-1] + e_in[1:])),
        "y": clean_list(h_in),
        "mean": round(float(s_in.mean()), 2),
        "median": round(float(s_in.median()), 2),
        "zero_pct": 0.0,
        "max": round(float(s_in.max()), 1),
    }
    for col in ["cooling_energy", "heating_energy", "fan_energy"]:
        s = valid[col]
        nz = s[s > 0]
        h_nz, e_nz = np.histogram(nz.to_numpy(), bins=40)
        dist_data[col] = {
            "x": clean_list(0.5 * (e_nz[:-1] + e_nz[1:])),
            "y": clean_list(h_nz),
            "mean": round(float(nz.mean()), 2),
            "median": round(float(nz.median()), 2),
            "zero_pct": round(float((s == 0).mean() * 100.0), 2),
            "max": round(float(nz.max()), 1),
        }
    payload["fig4"] = dist_data

    # 5. Physical response curves
    phys = train[
        [
            "Outdoor_Temperature",
            "Indoor_CoolSetpoint",
            "Indoor_HeatSetpoint",
            "cooling_energy",
            "heating_energy",
        ]
    ].dropna()
    phys["cool_diff"] = phys["Outdoor_Temperature"] - phys["Indoor_CoolSetpoint"]
    phys["heat_diff"] = phys["Indoor_HeatSetpoint"] - phys["Outdoor_Temperature"]

    fig5 = {}
    for key, xcol, ycol, edges in [
        ("cool", "cool_diff", "cooling_energy", np.arange(-30, 36, 2)),
        ("heat", "heat_diff", "heating_energy", np.arange(-36, 56, 2)),
    ]:
        grp = phys.groupby(pd.cut(phys[xcol], bins=edges), observed=True).agg(
            n=(ycol, "size"),
            mean_e=(ycol, "mean"),
            act_rate=(ycol, lambda s: (s > 0).mean() * 100.0),
        )
        grp = grp[grp["n"] >= 200]
        fig5[key] = {
            "x": clean_list([iv.mid for iv in grp.index]),
            "mean_e": clean_list(grp["mean_e"]),
            "act_rate": clean_list(grp["act_rate"]),
            "n": clean_list(grp["n"]),
        }
    payload["fig5"] = fig5

    # 6. Correlation matrices
    corr_df = train[TARGETS + NUM_FEATURES].copy()
    corr_df["cool_diff"] = corr_df["Outdoor_Temperature"] - corr_df["Indoor_CoolSetpoint"]
    corr_df["heat_diff"] = corr_df["Indoor_HeatSetpoint"] - corr_df["Outdoor_Temperature"]
    p_mat = corr_df.corr(method="pearson")[TARGETS]
    s_mat = corr_df.corr(method="spearman")[TARGETS]
    payload["fig6"] = {
        "rows": list(p_mat.index)[::-1],
        "cols": list(p_mat.columns),
        "pearson": [clean_list(r) for r in p_mat.to_numpy()[::-1]],
        "spearman": [clean_list(r) for r in s_mat.to_numpy()[::-1]],
    }

    # 7. Schedule & diurnal phase
    tr_s = train["Schedule"].fillna("NaN (缺失)")
    te_s = test["Schedule"].fillna("NaN (缺失)")
    top_cats = list(tr_s.value_counts().head(8).index)
    order = top_cats + ["其他 custom_*"]
    tr_pct = tr_s.where(tr_s.isin(top_cats), "其他 custom_*").value_counts(normalize=True).reindex(order, fill_value=0) * 100.0
    te_pct = te_s.where(te_s.isin(top_cats), "其他 custom_*").value_counts(normalize=True).reindex(order, fill_value=0) * 100.0

    te_hr = test[["household_id", "Outdoor_Temperature"]].copy()
    te_hr["utc_hour"] = test["timestamp"].dt.hour
    hr_mean = te_hr.groupby(["household_id", "utc_hour"])["Outdoor_Temperature"].mean().unstack()
    peak_hr = hr_mean.idxmax(axis=1)
    cohort_map = {12: "UTC 12–13 峰值", 13: "UTC 12–13 峰值", 14: "UTC 14 峰值", 15: "UTC 15 峰值", 16: "UTC 16 峰值"}
    cohorts = peak_hr.map(cohort_map)
    diurnal = {}
    for cname in ["UTC 12–13 峰值", "UTC 14 峰值", "UTC 15 峰值", "UTC 16 峰值"]:
        ids = cohorts[cohorts == cname].index
        curve = hr_mean.loc[ids].mean(axis=0)
        rel = curve - curve.mean()
        diurnal[cname] = {
            "count": int(len(ids)),
            "hours": clean_list(rel.index),
            "offset": clean_list(rel.values),
        }
    payload["fig7"] = {
        "schedule_labels": order[::-1],
        "train_pct": clean_list(tr_pct.values[::-1]),
        "test_pct": clean_list(te_pct.values[::-1]),
        "diurnal": diurnal,
    }

    # 8. Missingness & setpoint inversion
    miss = train[train["indoor_temperature"].isna()].copy()
    miss["month"] = miss["timestamp"].dt.tz_localize(None).dt.to_period("M")
    all_months = pd.period_range("2017-01", "2017-09", freq="M")
    m_cnt = miss.groupby("month").size().reindex(all_months, fill_value=0)
    m_hh = miss.groupby("month")["household_id"].nunique().reindex(all_months, fill_value=0)

    tr_gap = (train["Indoor_HeatSetpoint"] - train["Indoor_CoolSetpoint"])[
        train["Indoor_CoolSetpoint"] < train["Indoor_HeatSetpoint"]
    ].clip(upper=20)
    te_gap = (test["Indoor_HeatSetpoint"] - test["Indoor_CoolSetpoint"])[
        test["Indoor_CoolSetpoint"] < test["Indoor_HeatSetpoint"]
    ].clip(upper=20)
    g_bins = np.linspace(0, 20, 41)
    tr_gh, _ = np.histogram(tr_gap.to_numpy(), bins=g_bins, density=True)
    te_gh, _ = np.histogram(te_gap.to_numpy(), bins=g_bins, density=True)

    payload["fig8"] = {
        "months": [f"{m.month}月" for m in all_months.to_timestamp()],
        "miss_cnt": clean_list(m_cnt.values),
        "miss_hh": clean_list(m_hh.values),
        "gap_x": clean_list(0.5 * (g_bins[:-1] + g_bins[1:])),
        "gap_train": clean_list(tr_gh),
        "gap_test": clean_list(te_gh),
    }

    # 9. Representative households
    selections = select_representative_households(train)
    hh_series = []
    for sel in selections:
        w = train[
            (train["household_id"] == sel["hh"])
            & (train["timestamp"] >= sel["start"])
            & (train["timestamp"] <= sel["end"])
        ].sort_values("timestamp")
        hh_series.append(
            {
                "hh": sel["hh"],
                "role": sel["role"],
                "q_group": sel["q_group"],
                "total_rows": sel["total_rows"],
                "ts": [ts.strftime("%Y-%m-%d %H:%M") for ts in w["timestamp"]],
                "outdoor_temp": clean_list(w["Outdoor_Temperature"]),
                "cool_sp": clean_list(w["Indoor_CoolSetpoint"]),
                "heat_sp": clean_list(w["Indoor_HeatSetpoint"]),
                "indoor_temp": clean_list(w["indoor_temperature"]),
                "cooling": clean_list(w["cooling_energy"]),
                "heating": clean_list(w["heating_energy"]),
                "fan": clean_list(w["fan_energy"]),
                "schedule": ["" if pd.isna(v) else str(v) for v in w["Schedule"]],
            }
        )
    payload["fig9"] = hh_series
    payload.update(build_regime_payload(train, test))
    return payload


def build_regime_payload(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Compute payloads for Section 10 (fig10, fig11, fig12): HVAC regimes, deadband & temp gaps."""
    tr = train.sort_values(["household_id", "timestamp"]).reset_index(drop=True)
    te = test.sort_values(["household_id", "timestamp"]).reset_index(drop=True)

    for df_part in (tr, te):
        df_part["deadband"] = (
            df_part["Indoor_CoolSetpoint"] - df_part["Indoor_HeatSetpoint"]
        )
        df_part["deadband_bin"] = classify_deadband(df_part["deadband"])
        df_part["cool_gap"] = (
            df_part["Outdoor_Temperature"] - df_part["Indoor_CoolSetpoint"]
        )
        df_part["heat_gap"] = (
            df_part["Indoor_HeatSetpoint"] - df_part["Outdoor_Temperature"]
        )

    tr["indoor_cool_gap"] = tr["indoor_temperature"] - tr["Indoor_CoolSetpoint"]
    tr["indoor_heat_gap"] = tr["Indoor_HeatSetpoint"] - tr["indoor_temperature"]

    g = tr.groupby("household_id", sort=False)
    tr["delta_cool_sp"] = g["Indoor_CoolSetpoint"].diff()
    tr["delta_heat_sp"] = g["Indoor_HeatSetpoint"].diff()
    prev_sched = g["Schedule"].shift(1)
    tr["schedule_changed"] = (
        tr["Schedule"].notna() & prev_sched.notna() & (tr["Schedule"] != prev_sched)
    )

    for label, win in [("2h", 4), ("4h", 8), ("6h", 12), ("12h", 24)]:
        tr[f"cool_gap_{label}"] = g["cool_gap"].transform(
            lambda s, w=win: s.rolling(w, min_periods=1).mean()
        )
        tr[f"heat_gap_{label}"] = g["heat_gap"].transform(
            lambda s, w=win: s.rolling(w, min_periods=1).mean()
        )

    valid_mask = tr[TARGETS].notna().all(axis=1)
    cool_on = tr["cooling_energy"] > 0
    heat_on = tr["heating_energy"] > 0
    regime_full = np.full(len(tr), "missing", dtype=object)
    regime_full[valid_mask & (~cool_on) & (~heat_on)] = "off"
    regime_full[valid_mask & cool_on & (~heat_on)] = "cool_only"
    regime_full[valid_mask & (~cool_on) & heat_on] = "heat_only"
    regime_full[valid_mask & cool_on & heat_on] = "both_on"
    tr["regime"] = regime_full

    g_reg = tr.groupby("household_id", sort=False)["regime"]
    tr["prev_regime"] = g_reg.shift(1).fillna("start")
    tr["next_regime"] = g_reg.shift(-1).fillna("end")
    tr["month"] = tr["timestamp"].dt.month

    df = tr[valid_mask].copy()
    df["regime"] = pd.Categorical(df["regime"], categories=REGIME_ORDER, ordered=True)

    # --- Fig 10: Deadband + both_on causes + Monthly ---
    ct = pd.crosstab(df["deadband_bin"], df["regime"]).reindex(
        index=DEADBAND_ORDER, columns=REGIME_ORDER, fill_value=0
    )
    row_sum = ct.sum(axis=1)
    te_counts = te["deadband_bin"].value_counts().reindex(DEADBAND_ORDER, fill_value=0)
    db_labels = [
        "缺失 (missing)",
        "< 0 (Cool < Heat)",
        "= 0 (Cool == Heat)",
        "(0, 3]",
        "(3, 6]",
        "(6, 10]",
        "> 10",
    ]

    both = df[df["regime"] == "both_on"]
    n_both = len(both)
    any_sp_chg = (both["delta_cool_sp"].notna() & (both["delta_cool_sp"] != 0)) | (
        both["delta_heat_sp"].notna() & (both["delta_heat_sp"] != 0)
    )
    prev_s = both["prev_regime"].astype(str)
    next_s = both["next_regime"].astype(str)
    flip_mask = ((prev_s == "cool_only") & (next_s == "heat_only")) | (
        (prev_s == "heat_only") & (next_s == "cool_only")
    )
    consec_mask = (prev_s == "both_on") | (next_s == "both_on")

    both_counts = [
        int((both["deadband"] < 0).sum()),
        int((both["deadband"] == 0).sum()),
        int((both["deadband"] > 0).sum()),
        int(any_sp_chg.sum()),
        int(both["schedule_changed"].sum()),
        int(flip_mask.sum()),
        int(consec_mask.sum()),
    ]
    both_labels = [
        "deadband < 0 (設定交叉)",
        "deadband = 0 (無緩衝死區)",
        "deadband > 0 (仍有緩衝)",
        "目標溫度剛改變 (Setpoint 切換)",
        "排程剛切換 (Schedule 切換)",
        "冷暖直接反轉 (cool↔heat)",
        "為連續 both_on 段落",
    ]

    m_ct = pd.crosstab(df["month"], df["regime"])[REGIME_ORDER]
    m_pct = m_ct.div(m_ct.sum(axis=1), axis=0) * 100.0

    fig10 = {
        "deadband": {
            "bins": db_labels,
            "train_rows": clean_list(row_sum),
            "train_pct": clean_list(row_sum / len(df) * 100.0),
            "test_pct": clean_list(te_counts / len(te) * 100.0),
            "off_pct": clean_list(ct["off"] / row_sum * 100.0),
            "cool_only_pct": clean_list(ct["cool_only"] / row_sum * 100.0),
            "heat_only_pct": clean_list(ct["heat_only"] / row_sum * 100.0),
            "both_on_pct": clean_list(ct["both_on"] / row_sum * 100.0),
        },
        "both_on": {
            "total": int(n_both),
            "labels": both_labels,
            "counts": both_counts,
            "pcts": [round(c / n_both * 100.0, 2) for c in both_counts],
        },
        "monthly": {
            "months": [f"{int(m)}月" for m in m_pct.index],
            "off_pct": clean_list(m_pct["off"]),
            "cool_only_pct": clean_list(m_pct["cool_only"]),
            "heat_only_pct": clean_list(m_pct["heat_only"]),
            "both_on_pct": clean_list(m_pct["both_on"]),
            "total_rows": clean_list(m_ct.sum(axis=1)),
        },
    }

    # --- Fig 11: 5°F Binned Response Curves & Recovery Spikes ---
    def build_curve_dict(gap_col: str, target_col: str, lo: int, hi: int) -> dict:
        edges = [-np.inf] + list(range(lo, hi + 1, 5)) + [np.inf]
        labels = [f"<{lo}"] + [
            f"[{a},{b})" for a, b in zip(range(lo, hi, 5), range(lo + 5, hi + 1, 5))
        ] + [f">={hi}"]
        sub = df[[gap_col, target_col]].dropna().copy()
        sub["bin"] = pd.cut(sub[gap_col], bins=edges, labels=labels, right=False)
        sub["is_on"] = (sub[target_col] > 0).astype(float)
        sub["is_sat"] = (sub[target_col] >= 30.0).astype(float)
        grp = sub.groupby("bin", observed=False)
        on_grp = sub[sub[target_col] > 0].groupby("bin", observed=False)[target_col]
        mids = [lo - 2.5] + [a + 2.5 for a in range(lo, hi, 5)] + [hi + 2.5]
        return {
            "labels": labels,
            "mid_x": clean_list(mids),
            "n": clean_list(grp.size().reindex(labels, fill_value=0)),
            "p_on_pct": clean_list((grp["is_on"].mean() * 100.0).reindex(labels)),
            "p_sat30_pct": clean_list((grp["is_sat"].mean() * 100.0).reindex(labels)),
            "e_energy": clean_list(grp[target_col].mean().reindex(labels)),
            "e_given_on": clean_list(on_grp.mean().reindex(labels)),
            "med_given_on": clean_list(on_grp.median().reindex(labels)),
        }

    def build_spike_dict(
        gap_col: str, gap_lo: float, gap_hi: float, delta_col: str, target_col: str
    ) -> dict:
        sub = df[
            (df[gap_col] >= gap_lo)
            & (df[gap_col] <= gap_hi)
            & df[delta_col].notna()
        ].copy()
        d = sub[delta_col].to_numpy()
        order = ["<= -2°F", "(-2, 0)°F", "== 0°F", "(0, +2)°F", ">= +2°F"]
        cats = np.select(
            [d <= -2.0, (d > -2.0) & (d < 0.0), d == 0.0, (d > 0.0) & (d < 2.0), d >= 2.0],
            order,
            default="other",
        )
        sub["step_cat"] = pd.Categorical(cats, categories=order, ordered=True)
        sub["is_on"] = (sub[target_col] > 0).astype(float) * 100.0
        grp = sub.groupby("step_cat", observed=False)
        on_grp = sub[sub[target_col] > 0].groupby("step_cat", observed=False)[target_col]
        return {
            "labels": order,
            "n": clean_list(grp.size().reindex(order, fill_value=0)),
            "p_on_pct": clean_list(grp["is_on"].mean().reindex(order)),
            "e_energy": clean_list(grp[target_col].mean().reindex(order)),
            "e_given_on": clean_list(on_grp.mean().reindex(order)),
        }

    fig11 = {
        "cooling": build_curve_dict("cool_gap", "cooling_energy", -30, 40),
        "heating": build_curve_dict("heat_gap", "heating_energy", -30, 60),
        "spike_cool": build_spike_dict(
            "cool_gap", -5.0, 10.0, "delta_cool_sp", "cooling_energy"
        ),
        "spike_heat": build_spike_dict(
            "heat_gap", 0.0, 20.0, "delta_heat_sp", "heating_energy"
        ),
    }

    # --- Fig 12: 2D Grid + Predictive Power ---
    cg_edges = np.arange(-60, 42, 2)
    hg_edges = np.arange(-30, 62, 2)
    sub_2d = df[["cool_gap", "heat_gap", "regime"]].dropna()
    cg_idx = np.digitize(sub_2d["cool_gap"].to_numpy(), cg_edges) - 1
    hg_idx = np.digitize(sub_2d["heat_gap"].to_numpy(), hg_edges) - 1
    in_b = (
        (cg_idx >= 0)
        & (cg_idx < len(cg_edges) - 1)
        & (hg_idx >= 0)
        & (hg_idx < len(hg_edges) - 1)
    )
    n_y = len(hg_edges) - 1
    n_x = len(cg_edges) - 1
    counts_2d = np.zeros((n_y, n_x, 4), dtype=np.int32)
    np.add.at(
        counts_2d,
        (hg_idx[in_b], cg_idx[in_b], sub_2d["regime"].cat.codes.to_numpy()[in_b]),
        1,
    )
    tot_cell = counts_2d.sum(axis=2)
    dom_2d = np.argmax(counts_2d[:, :, :3], axis=2)
    z_rows = []
    for r in range(n_y):
        z_rows.append(
            [int(dom_2d[r, c]) if tot_cell[r, c] >= 20 else None for c in range(n_x)]
        )

    both_pts = df[df["regime"] == "both_on"][["cool_gap", "heat_gap"]].dropna()

    tr_neg_out = -df["Outdoor_Temperature"].to_numpy()
    cool_specs = [
        ("+Outdoor_Temperature", df["Outdoor_Temperature"].to_numpy(), False),
        ("cool_gap (即時)", df["cool_gap"].to_numpy(), False),
        ("cool_gap_2h (4步)", df["cool_gap_2h"].to_numpy(), False),
        ("cool_gap_4h (8步)", df["cool_gap_4h"].to_numpy(), False),
        ("cool_gap_6h (12步)", df["cool_gap_6h"].to_numpy(), False),
        ("cool_gap_12h (24步)", df["cool_gap_12h"].to_numpy(), False),
        ("indoor_cool_gap (僅Train可見)", df["indoor_cool_gap"].to_numpy(), True),
    ]
    heat_specs = [
        ("-Outdoor_Temperature", tr_neg_out, False),
        ("heat_gap (即時)", df["heat_gap"].to_numpy(), False),
        ("heat_gap_2h (4步)", df["heat_gap_2h"].to_numpy(), False),
        ("heat_gap_4h (8步)", df["heat_gap_4h"].to_numpy(), False),
        ("heat_gap_6h (12步)", df["heat_gap_6h"].to_numpy(), False),
        ("heat_gap_12h (24步)", df["heat_gap_12h"].to_numpy(), False),
        ("indoor_heat_gap (僅Train可見)", df["indoor_heat_gap"].to_numpy(), True),
    ]

    def eval_power(specs, target_col: str) -> dict:
        yv = df[target_col].to_numpy()
        yb = (yv > 0).astype(np.int8)
        on_m = yv > 0
        feats, tr_only, aucs, sp_all, sp_on = [], [], [], [], []
        for label, x_arr, is_tr in specs:
            feats.append(label)
            tr_only.append(bool(is_tr))
            aucs.append(round(fast_roc_auc(yb, x_arr), 4))
            sp_all.append(round(fast_corr(x_arr, yv, "spearman"), 4))
            sp_on.append(round(fast_corr(x_arr[on_m], yv[on_m], "spearman"), 4))
        return {
            "features": feats,
            "train_only": tr_only,
            "roc_auc": aucs,
            "spearman_all": sp_all,
            "spearman_given_on": sp_on,
        }

    fig12 = {
        "grid": {
            "x_centers": clean_list(cg_edges[:-1] + 1.0),
            "y_centers": clean_list(hg_edges[:-1] + 1.0),
            "z": z_rows,
            "both_x": clean_list(both_pts["cool_gap"]),
            "both_y": clean_list(both_pts["heat_gap"]),
        },
        "power_cool": eval_power(cool_specs, "cooling_energy"),
        "power_heat": eval_power(heat_specs, "heating_energy"),
    }

    return {"fig10": fig10, "fig11": fig11, "fig12": fig12}


def render_html(payload: dict) -> str:
    """Render full standalone interactive HTML report."""
    data_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>住宅 HVAC 能源與室溫預測 — 互動式 EDA 報告</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #f5f7fb;
      --card: #ffffff;
      --ink: #1e293b;
      --muted: #64748b;
      --border: #e2e8f0;
      --accent: #2563eb;
      --accent-soft: #eff6ff;
      --warn-bg: #fff7ed;
      --warn-border: #f97316;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "Heiti TC", "Noto Sans TC", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.65;
    }}
    .layout {{
      display: grid;
      grid-template-columns: 260px minmax(0, 1fr);
      max-width: 1520px;
      margin: 0 auto;
      gap: 24px;
      padding: 24px;
    }}
    aside.sidebar {{
      position: sticky;
      top: 20px;
      align-self: start;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 16px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}
    .sidebar h2 {{
      font-size: 14px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin: 0 0 12px;
    }}
    .sidebar nav a {{
      display: block;
      padding: 7px 10px;
      margin: 2px 0;
      border-radius: 8px;
      color: var(--ink);
      text-decoration: none;
      font-size: 13.5px;
      transition: background 0.15s;
    }}
    .sidebar nav a:hover {{ background: var(--accent-soft); color: var(--accent); }}
    .sidebar .meta {{
      margin-top: 16px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
    }}
    main {{ min-width: 0; }}
    .hero {{
      background: linear-gradient(135deg, #1e3a8a, #2563eb);
      color: #fff;
      border-radius: 14px;
      padding: 26px 28px;
      margin-bottom: 20px;
      box-shadow: 0 6px 20px rgba(37, 99, 235, 0.18);
    }}
    .hero h1 {{ margin: 0 0 8px; font-size: 24px; }}
    .hero p {{ margin: 0; opacity: 0.92; font-size: 14.5px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }}
    .kpi .label {{ font-size: 12.5px; color: var(--muted); }}
    .kpi .value {{ font-size: 22px; font-weight: 700; color: var(--ink); margin: 4px 0 2px; }}
    .kpi .sub {{ font-size: 12px; color: var(--muted); }}
    section.card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px 24px;
      margin-bottom: 20px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }}
    section.card h2 {{
      margin: 0 0 12px;
      font-size: 19px;
      border-bottom: 2px solid var(--border);
      padding-bottom: 8px;
    }}
    section.card h3 {{
      margin: 18px 0 10px;
      font-size: 15.5px;
      color: #0f172a;
    }}
    .callout {{
      background: var(--warn-bg);
      border-left: 4px solid var(--warn-border);
      padding: 12px 16px;
      border-radius: 6px;
      margin: 14px 0;
      font-size: 14px;
    }}
    .formula-box {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 16px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 13.5px;
      margin: 10px 0 14px;
      overflow-x: auto;
    }}
    .table-wrap {{ overflow-x: auto; margin: 12px 0; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      white-space: nowrap;
    }}
    th, td {{
      padding: 7px 10px;
      border-bottom: 1px solid var(--border);
      text-align: right;
    }}
    th:first-child, td:first-child {{ text-align: left; font-weight: 600; }}
    th {{ background: #f8fafc; color: #334155; }}
    tbody tr:nth-child(even) {{ background: #fbfdff; }}
    .chart-grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
      margin-top: 12px;
    }}
    .chart-box {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px;
      background: #fff;
      min-height: 390px;
    }}
    .chart-box-tall {{ min-height: 540px; }}
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 10px 0;
    }}
    .tab-btn {{
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--ink);
      padding: 7px 14px;
      border-radius: 8px;
      font-size: 13px;
      cursor: pointer;
      font-weight: 600;
    }}
    .tab-btn.active {{
      background: var(--accent);
      color: #fff;
      border-color: var(--accent);
    }}
    ul.clean {{ padding-left: 20px; margin: 8px 0; }}
    ul.clean li {{ margin-bottom: 6px; font-size: 14.5px; }}
    code {{
      background: #f1f5f9;
      padding: 1px 5px;
      border-radius: 4px;
      font-size: 0.9em;
    }}
    @media (max-width: 1050px) {{
      .layout {{ grid-template-columns: 1fr; }}
      aside.sidebar {{ position: static; }}
      .chart-grid-2 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="layout">
    <aside class="sidebar">
      <h2>目錄導覽</h2>
      <nav>
        <a href="#sec-1">1. 核心結論總覽</a>
        <a href="#sec-2">2. 資料集結構與完整性</a>
        <a href="#sec-3">3. 面板覆蓋與階梯式加入</a>
        <a href="#sec-4">4. 缺值與異常診斷</a>
        <a href="#sec-5">5. Schedule 類別分析</a>
        <a href="#sec-6">6. 目標分佈、物理關聯與時序</a>
        <a href="#sec-7">7. 跨季偏移、OOD 與時區</a>
        <a href="#sec-8">8. Weighted MAE 建模路線圖</a>
        <a href="#sec-9">9. 重現方式與目前限制</a>
        <a href="#sec-10">10. 開關狀態、死區與溫差動態</a>
      </nav>
      <div class="meta">
        <div><strong>分析日期：</strong>2026-12-04</div>
        <div><strong>圖表引擎：</strong>Plotly.js 互動圖表</div>
        <div><strong>提示：</strong>圖表皆支援滑鼠懸停細節、框選縮放、雙擊還原與圖例點擊開關。</div>
      </div>
    </aside>

    <main>
      <div class="hero">
        <h1>住宅 HVAC 能源與室溫預測 — 互動式 EDA 報告</h1>
        <p>200 戶住宅 × 30 分鐘面板時間序列（Train 2017 Q1–Q3 → Test 2017 Q4）｜ 指標：Weighted MAE（室溫 40%、冷氣/暖氣/風扇各 20%）</p>
      </div>

      <div class="kpi-grid">
        <div class="kpi">
          <div class="label">訓練集／測試集規模</div>
          <div class="value">1.32M / 883K</div>
          <div class="sub">皆涵蓋相同 200 戶（ID 1–200）</div>
        </div>
        <div class="kpi">
          <div class="label">未見過 Q1 冬季之住戶</div>
          <div class="value">67.0% (134 戶)</div>
          <div class="sub">僅 66 戶同時有 Q1+Q2+Q3</div>
        </div>
        <div class="kpi">
          <div class="label">Test 單戶冷季 OOD</div>
          <div class="value">24.30%</div>
          <div class="sub">低於該戶自身訓練最低溫比例</div>
        </div>
        <div class="kpi">
          <div class="label">目標全缺列數（Train）</div>
          <div class="value">1,936 筆</div>
          <div class="sub">佔 0.1472%，算 lag 後須過濾</div>
        </div>
        <div class="kpi">
          <div class="label">暖氣／冷氣零值率</div>
          <div class="value">95.1% / 70.0%</div>
          <div class="sub">1 月暖氣啟動率達 42.89%</div>
        </div>
      </div>

      <section id="sec-1" class="card">
        <h2>1. Executive Summary（核心結論總覽）</h2>
        <ul class="clean">
          <li><strong>訓練集採「階梯式加入」，67% 住戶完全沒見過冬季</strong>：<code>train.csv</code> 覆蓋全網格 <strong>50.18%</strong>，但各戶一旦開始即連續無斷點（<code>&gt;30min gaps = 0</code>）。活躍戶數從 1 月 23 戶線性增至 9 月 200 戶，僅 66 戶擁有 Q1–Q3，其餘 134 戶只見過 Q2+Q3 或僅 Q3。</li>
          <li><strong>嚴重的單戶冷季外推（Cold OOD）</strong>：Test Q4 室外溫均值 <strong>52.03°F</strong>（最低 -17.0°F），最接近 Train Q1（51.07°F）。全域僅 0.89% 超出 <code>[2, 112]°F</code>，但以各戶自身訓練範圍計算，高達 <strong>24.45%</strong> 測試樣本為 OOD（<strong>24.30%</strong> 低於該戶訓練最低溫）。</li>
          <li><strong>1,936 筆目標整列缺失</strong>：算時序 lag / rolling 前須保留完整時間軸，送入模型訓練時再排除目標缺失列；特徵端缺值皆低於 0.5%。</li>
          <li><strong>耗能高度零膨脹且具明確上界</strong>：冷、暖、風扇零值率為 70.04%、95.08%、44.79%，皆非負，且呈現 <code>30.0</code>（風扇／單階）與 <code>60.0</code>（雙階冷暖）上界；冷暖氣幾乎互斥（同時 &gt;0 僅 0.0161%）。</li>
          <li><strong>Weighted MAE 指標與 L1 建模高度契合</strong>：強烈建議採用 <strong>L1 / MAE Loss</strong>、涵蓋冷季與未見冷季住戶的 CV 切分，以及跨戶可遷移的物理溫差／熱慣性特徵。</li>
        </ul>
      </section>

      <section id="sec-2" class="card">
        <h2>2. 資料集結構與完整性（Schema &amp; Integrity）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>檔案</th><th>筆數</th><th>欄位數</th><th>時間區間（UTC）</th><th>理論全網格筆數</th><th>覆蓋率</th></tr>
            </thead>
            <tbody>
              <tr><td>train.csv</td><td>1,315,200</td><td>12</td><td>2017-01-01 00:00 – 2017-09-30 23:30</td><td>2,620,800（13,104 步 × 200 戶）</td><td>50.18%</td></tr>
              <tr><td>test.csv</td><td>883,200</td><td>8</td><td>2017-10-01 00:00 – 2017-12-31 23:30</td><td>883,200（4,416 步 × 200 戶）</td><td>100.00%</td></tr>
              <tr><td>sample_submission.csv</td><td>883,200</td><td>5</td><td>—</td><td>883,200</td><td>100.00%</td></tr>
            </tbody>
          </table>
        </div>
        <p style="font-size:14px;color:var(--muted);">主鍵完整性驗證全數通過：<code>id</code> 在 train/test 皆唯一且無交集、<code>test['id']</code> 與 <code>sample_submission['id']</code> 完全對齊、重複 <code>(household_id, timestamp)</code> 為 0、兩者涵蓋完全相同的 200 戶（1–200）。</p>
      </section>

      <section id="sec-3" class="card">
        <h2>3. 面板時間覆蓋與「階梯式加入」結構（圖 1）</h2>
        <p style="font-size:14.5px;">單戶訓練筆數最少僅 <strong>48 筆（1 天）</strong>、中位數 6,576 筆、最多 13,104 筆；擁有 1–9 個活躍月份的住戶每檔約 20–23 戶。所有住戶在加入後皆連續無斷點（<code>&gt;30min gaps = 0</code>）。</p>
        <div class="callout">
          <strong>建模陷阱提醒：</strong>Q1 冬季樣本全來自 66 戶早期住戶，而 Q3 包含全部 200 戶。切勿讓模型透過 <code>household_id</code> 記憶季節，也不要依賴單調月份特徵（Q4 在訓練集未曾出現）。
        </div>
        <div class="chart-grid-2">
          <div id="chart-01-monthly" class="chart-box"></div>
          <div id="chart-01-staggered" class="chart-box"></div>
        </div>
      </section>

      <section id="sec-4" class="card">
        <h2>4. 缺值與資料品質診斷（圖 8）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>欄位</th><th>Train 缺值數（率）</th><th>Test 缺值數（率）</th><th>物理／格式檢查備註</th></tr>
            </thead>
            <tbody>
              <tr><td>id / timestamp / household_id</td><td>0 (0.00%)</td><td>0 (0.00%)</td><td>主鍵無缺失</td></tr>
              <tr><td>Schedule</td><td>5,626 (0.4278%)</td><td>4,387 (0.4967%)</td><td>缺失比例極低，可保留或前向填補</td></tr>
              <tr><td>Indoor_CoolSetpoint</td><td>2,348 (0.1785%)</td><td>1,609 (0.1822%)</td><td>Cool &lt; Heat 佔約 1.01%（train/test 一致）</td></tr>
              <tr><td>Indoor_HeatSetpoint</td><td>4,261 (0.3240%)</td><td>1,215 (0.1376%)</td><td>Cool == Heat：train 6.41% / test 8.65%</td></tr>
              <tr><td>Outdoor_Temperature / Humidity</td><td>1,057 (0.0804%)</td><td>720 (0.0815%)</td><td>溫度 [-17, 112]°F、濕度 [1, 100]% 無極端異常</td></tr>
              <tr><td>四個目標欄位（同時缺失）</td><td>1,936 (0.1472%)</td><td>—</td><td>算完 lag/rolling 後於訓練時移除</td></tr>
            </tbody>
          </table>
        </div>
        <div class="chart-grid-2">
          <div id="chart-08-missing" class="chart-box"></div>
          <div id="chart-08-inversion" class="chart-box"></div>
        </div>
      </section>

      <section id="sec-5" class="card">
        <h2>5. 類別特徵 <code>Schedule</code> 與時區相位訊號（圖 7）</h2>
        <p style="font-size:14.5px;"><code>Home</code>（50.3%）、<code>Sleep</code>（34.1%）與 <code>Away</code>（11.0%）佔約 95.4%；Test 未見過的 7 個 <code>custom_*</code> 類別僅佔 <strong>0.3522%</strong>（3,111 筆）。同時右圖顯示 200 戶 Test 室外溫度日峰值分佈於 <strong>UTC 12–16 點</strong>（多集中在 14–15 點），存在約 3–4 小時跨時區日照相位差。</p>
        <div class="chart-grid-2">
          <div id="chart-07-schedule" class="chart-box"></div>
          <div id="chart-07-diurnal" class="chart-box"></div>
        </div>
      </section>

      <section id="sec-6" class="card">
        <h2>6. 目標變數分佈、物理關聯與代表性時序（圖 3、4、5、6、9）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>目標變數</th><th>均值</th><th>標準差</th><th>最小</th><th>中位</th><th>95%</th><th>99%</th><th>最大</th><th>零值率</th></tr>
            </thead>
            <tbody>
              <tr><td>indoor_temperature</td><td>72.741</td><td>3.832</td><td>54.5</td><td>73.0</td><td>78.5</td><td>82.00</td><td>92.0</td><td>0.00%</td></tr>
              <tr><td>cooling_energy</td><td>4.892</td><td>9.419</td><td>0.0</td><td>0.0</td><td>30.0</td><td>30.00</td><td>60.0</td><td>70.04%</td></tr>
              <tr><td>heating_energy</td><td>0.537</td><td>3.071</td><td>0.0</td><td>0.0</td><td>0.0</td><td>16.25</td><td>60.0</td><td>95.08%</td></tr>
              <tr><td>fan_energy</td><td>8.082</td><td>10.169</td><td>0.0</td><td>5.0</td><td>30.0</td><td>30.00</td><td>30.0</td><td>44.79%</td></tr>
            </tbody>
          </table>
        </div>

        <h3>6.1 月度目標均值與零膨脹演變（圖 3）</h3>
        <div class="chart-grid-2">
          <div id="chart-03-means" class="chart-box"></div>
          <div id="chart-03-zeros" class="chart-box"></div>
        </div>

        <h3>6.2 目標分佈切換檢視（圖 4）</h3>
        <div class="tabs" id="tabs-fig4">
          <button class="tab-btn active" data-target="indoor_temperature">indoor_temperature（權重 40%）</button>
          <button class="tab-btn" data-target="cooling_energy">cooling_energy 非零分佈（20%）</button>
          <button class="tab-btn" data-target="heating_energy">heating_energy 非零分佈（20%）</button>
          <button class="tab-btn" data-target="fan_energy">fan_energy 非零分佈（20%）</button>
        </div>
        <div id="chart-04-targets" class="chart-box"></div>

        <h3>6.3 物理溫差反應曲線（圖 5）</h3>
        <p style="font-size:14px;color:var(--muted);">冷暖氣同時 &gt; 0 僅 0.0161%；有冷/暖氣時風扇幾乎必轉（僅 0.4427% 例外），而單純送風佔 20.93%。</p>
        <div class="chart-grid-2">
          <div id="chart-05-cool" class="chart-box"></div>
          <div id="chart-05-heat" class="chart-box"></div>
        </div>

        <h3>6.4 相關性互動熱圖（圖 6）</h3>
        <div class="tabs" id="tabs-fig6">
          <button class="tab-btn active" data-method="pearson">Pearson 線性相關</button>
          <button class="tab-btn" data-method="spearman">Spearman 等級相關</button>
        </div>
        <div id="chart-06-corr" class="chart-box chart-box-tall"></div>

        <h3>6.5 代表性住戶 7 日細粒度（30 分鐘）互動曲線（圖 9）</h3>
        <p style="font-size:14px;color:var(--muted);">點擊下方頁籤切換三戶代表性住戶，並可使用底部時間滑桿（Range Slider）放大檢視單日 30 分鐘變化：</p>
        <div class="tabs" id="tabs-fig9">
          <button class="tab-btn active" data-idx="0">完整 9 個月戶（ID=27｜冬季 1 月）</button>
          <button class="tab-btn" data-idx="1">僅 Q3 短覆蓋戶（ID=7｜9 月）</button>
          <button class="tab-btn" data-idx="2">冷暖交替多模式戶（ID=39｜春季 3 月）</button>
        </div>
        <div id="chart-09-hh" class="chart-box" style="min-height: 620px;"></div>
      </section>

      <section id="sec-7" class="card">
        <h2>7. 跨季節室外溫度偏移與單戶冷季 OOD（圖 2）</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>時期</th><th>CoolSetpoint (mean/med)</th><th>HeatSetpoint (mean/med)</th><th>Outdoor_Temperature (mean / med / min / max)</th><th>Outdoor_Humidity (mean/med)</th></tr>
            </thead>
            <tbody>
              <tr><td>Train Q1</td><td>76.26 / 76.5</td><td>67.51 / 68.0</td><td>51.07 / 52.0 / 2.0 / 92.0</td><td>68.10 / 71.0</td></tr>
              <tr><td>Train Q2</td><td>76.03 / 76.0</td><td>66.99 / 68.0</td><td>65.45 / 65.0 / 16.0 / 111.0</td><td>66.43 / 69.0</td></tr>
              <tr><td>Train Q3</td><td>75.77 / 76.0</td><td>67.29 / 68.0</td><td>72.35 / 72.0 / 27.0 / 112.0</td><td>67.62 / 70.0</td></tr>
              <tr><td><strong>Test Q4</strong></td><td><strong>75.70 / 76.0</strong></td><td><strong>67.51 / 68.0</strong></td><td><strong>52.03 / 53.0 / -17.0 / 107.0</strong></td><td><strong>64.72 / 68.0</strong></td></tr>
            </tbody>
          </table>
        </div>
        <div class="chart-grid-2">
          <div id="chart-02-shift" class="chart-box"></div>
          <div id="chart-02-ood" class="chart-box"></div>
        </div>
      </section>

      <section id="sec-8" class="card">
        <h2>8. 官方評分指標（Weighted MAE）與建模路線圖</h2>
        <div class="formula-box">
          score = 0.40 * MAE(indoor_temperature) + 0.20 * MAE(cooling_energy) + 0.20 * MAE(heating_energy) + 0.20 * MAE(fan_energy)
        </div>
        <ul class="clean">
          <li><strong>資料清理</strong>：計算任何 <code>lag / lead / rolling</code> 時序特徵前，保留 1,936 筆目標缺失列維持完整時間軸；訓練模型計算 Loss 時再過濾 <code>target.isna()</code>。</li>
          <li><strong>驗證策略（CV）</strong>：禁用隨機 K-Fold；切分須涵蓋含冷季月份（避免只驗證暖氣零值率 99.2% 的 9 月），並特別評估「未見冷季住戶」的跨戶冷季泛化誤差。</li>
          <li><strong>特徵工程</strong>：物理溫差（<code>cool_diff</code>、<code>heat_diff</code>、死區、Setpoint 變化量）、外生特徵過去 <code>1h–24h</code> 熱慣性滑動統計與短窗口 <code>Lead</code>、依室外溫日峰值估計的當地太陽時相位對齊特徵；避免使用會外推失敗的單調月份特徵。</li>
          <li><strong>模型與 Loss</strong>：優先用 <strong>L1 / MAE objective</strong>；利用強相關結構（如以冷暖氣 OOF 預測輔助風扇耗能）建構兩階段／鏈式預測，並結合 GBDT（LightGBM / CatBoost / XGBoost）與時序神經網路（1D-CNN / GRU）。</li>
          <li><strong>後處理</strong>：強制 <code>clip(lower=0)</code>，並在 CV 上驗證耗能上界截斷（<code>fan &lt;= 30</code>、<code>cool/heat &lt;= 60</code>）與極小值歸零門檻對 Weighted MAE 的實際效益。</li>
        </ul>
      </section>

      <section id="sec-9" class="card">
        <h2>9. 重現方式與目前限制</h2>
        <div class="formula-box">
          ~/myenv/bin/python src/eda.py<br/>
          ~/myenv/bin/python src/eda_plots.py<br/>
          ~/myenv/bin/python src/eda_hvac_regimes.py<br/>
          ~/myenv/bin/python src/build_eda_html.py
        </div>
        <p style="font-size:14px;color:var(--muted);">目前尚未針對各住戶的建築熱時間常數（室內溫跟隨設定點斜率）及 <code>custom_*</code> 單戶設定點偏移做細分群組統計；下一步建議直接建立對齊 Weighted MAE 的 CV 框架與 LightGBM L1 Baseline。</p>
      </section>

      <section id="sec-10" class="card">
        <h2>10. HVAC 開關狀態、Setpoint 死區與溫差動態（圖 10、11、12）</h2>
        <div class="callout">
          <strong>物理假設驗證結論：</strong><br/>
          1. <strong>Deadband 決定是否維持關閉（<code>off</code>），而非冷暖同開主因</strong>：<code>deadband &gt; 10°F</code> 時有 <strong>84.72%</strong> 處於 <code>off</code>，<code>&lt; 0</code> 時降為 <strong>44.45%</strong>；但僅 <strong>212 筆（0.0161%）</strong> 的 <code>both_on</code> 竟有 <strong>99.06%</strong> 發生在 <code>deadband &gt; 0</code>，真正主因是 <strong>95.28%</strong> 剛好落在 Setpoint 切換瞬間，在同一個 30 分鐘視窗內產生冷暖反轉疊加（<code>cool↔heat</code> 佔 54.72%）。<br/>
          2. <strong>溫差與滑動熱慣性強烈驅動開關與耗能</strong>：<code>cool_gap_4h</code> 將製冷開啟 ROC-AUC 由室外溫的 0.8599 推升至 <strong>0.9068</strong>；即時 <code>heat_gap</code> 製熱 ROC-AUC 達 <strong>0.9521</strong>。固定溫差下調降製冷目標 <code>&lt;= -2°F</code> 可使平均製冷耗能倍增（15.11 vs 7.57），調高製熱目標更使平均製熱耗能放大 <strong>5–6 倍</strong>。
        </div>

        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>狀態 (<code>regime</code>)</th><th>筆數</th><th>佔比</th><th>涵蓋戶數</th><th><code>cooling</code> 均值/中位</th><th><code>heating</code> 均值/中位</th><th><code>fan</code> 均值/中位</th><th><code>deadband</code> 均值/中位</th><th><code>cool_gap</code> 均值</th><th><code>heat_gap</code> 均值</th></tr>
            </thead>
            <tbody>
              <tr><td><code>off</code>（皆關閉）</td><td>858,539</td><td>65.374%</td><td>200</td><td>0.00 / 0.00</td><td>0.00 / 0.00</td><td>3.62 / 0.00</td><td>9.97 / 9.0</td><td>-12.17</td><td>+2.22</td></tr>
              <tr><td><code>cool_only</code>（僅冷氣）</td><td>391,944</td><td>29.845%</td><td>178</td><td>16.39 / 14.25</td><td>0.00 / 0.00</td><td>17.31 / 15.75</td><td>6.17 / 5.0</td><td>+4.56</td><td>-10.73</td></tr>
              <tr><td><code>heat_only</code>（僅暖氣）</td><td>62,569</td><td>4.764%</td><td>132</td><td>0.00 / 0.00</td><td>11.24 / 8.25</td><td>11.46 / 9.00</td><td>6.95 / 6.0</td><td>-33.09</td><td>+26.15</td></tr>
              <tr><td><code>both_on</code>（冷暖同開）</td><td>212</td><td>0.016%</td><td>23</td><td>9.68 / 7.00</td><td>9.19 / 5.25</td><td>18.37 / 17.50</td><td>4.24 / 5.0</td><td>-7.91</td><td>+3.67</td></tr>
            </tbody>
          </table>
        </div>

        <h3>10.1 設定死區（Deadband）區間與冷暖同開（<code>both_on</code>）成因（圖 10）</h3>
        <div class="chart-grid-2">
          <div id="chart-10-deadband" class="chart-box"></div>
          <div>
            <div class="tabs" id="tabs-fig10">
              <button class="tab-btn active" data-mode="causes">both_on 成因拆解 (n=212)</button>
              <button class="tab-btn" data-mode="monthly">各月四種狀態比例趨勢</button>
            </div>
            <div id="chart-10-right" class="chart-box" style="min-height: 365px;"></div>
          </div>
        </div>

        <h3>10.2 溫差（<code>cool_gap</code> / <code>heat_gap</code>）分段曲線與 Setpoint 階躍突波（圖 11）</h3>
        <div class="tabs" id="tabs-fig11">
          <button class="tab-btn active" data-kind="cooling">製冷 Cooling vs cool_gap（5°F 分箱）</button>
          <button class="tab-btn" data-kind="heating">製熱 Heating vs heat_gap（5°F 分箱）</button>
        </div>
        <div class="chart-grid-2">
          <div id="chart-11-prob" class="chart-box"></div>
          <div id="chart-11-energy" class="chart-box"></div>
        </div>
        <div class="chart-grid-2">
          <div id="chart-11-spike-cool" class="chart-box"></div>
          <div id="chart-11-spike-heat" class="chart-box"></div>
        </div>

        <h3>10.3 二維溫差狀態邊界與熱慣性滑動平均預測力（圖 12）</h3>
        <div class="chart-grid-2">
          <div id="chart-12-2d" class="chart-box chart-box-tall"></div>
          <div>
            <div class="tabs" id="tabs-fig12">
              <button class="tab-btn active" data-kind="cooling">製冷預測力比較</button>
              <button class="tab-btn" data-kind="heating">製熱預測力比較</button>
            </div>
            <div id="chart-12-power" class="chart-box" style="min-height: 455px;"></div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const D = {data_json};
    const PLOTLY_CFG = {{ responsive: true, displaylogo: false }};
    const BASE_LAYOUT = {{
      font: {{ family: '-apple-system, BlinkMacSystemFont, "PingFang TC", "Heiti TC", sans-serif', size: 12 }},
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#ffffff',
      margin: {{ l: 55, r: 45, t: 48, b: 48 }}
    }};

    // Fig 1A: Monthly active hh & coverage
    Plotly.newPlot('chart-01-monthly', [
      {{
        x: D.fig1.months,
        y: D.fig1.hh,
        type: 'bar',
        name: '活躍住戶數',
        marker: {{ color: D.fig1.split.map(s => s === 'Train' ? '#2b7bba' : '#e67e22') }},
        customdata: D.fig1.rows,
        hovertemplate: '%{{x}}<br>活躍住戶：%{{y}} 戶<br>筆數：%{{customdata:,}}<extra></extra>'
      }},
      {{
        x: D.fig1.months,
        y: D.fig1.cov_pct,
        type: 'scatter',
        mode: 'lines+markers',
        name: '網格覆蓋率 (%)',
        yaxis: 'y2',
        line: {{ color: '#1b2631', width: 2.5 }},
        hovertemplate: '%{{x}}<br>覆蓋率：%{{y:.2f}}%<extra></extra>'
      }}
    ], {{
      ...BASE_LAYOUT,
      title: '圖 1A：各月份活躍住戶數與網格覆蓋率',
      yaxis: {{ title: '活躍住戶數（戶）', range: [0, 230] }},
      yaxis2: {{ title: '覆蓋率 (%)', overlaying: 'y', side: 'right', range: [0, 115], showgrid: false }},
      legend: {{ orientation: 'h', y: 1.13 }}
    }}, PLOTLY_CFG);

    // Fig 1B: Staggered start
    const qColors = {{ 'Q1,Q2,Q3': '#1b9e77', 'Q2,Q3': '#386cb0', 'Q3': '#d95f02' }};
    const qNames = {{ 'Q1,Q2,Q3': 'Q1,Q2,Q3 (66 戶)', 'Q2,Q3': 'Q2,Q3 (67 戶)', 'Q3': 'Q3 (67 戶)' }};
    const stagTraces = Object.keys(qColors).map(qg => {{
      const s = D.fig1.staggered[qg];
      return {{
        type: 'bar',
        orientation: 'h',
        y: s.y,
        x: s.dur,
        base: s.base,
        name: qNames[qg],
        marker: {{ color: qColors[qg], line: {{ width: 0 }} }},
        customdata: s.hh.map((h, i) => [h, s.min_ts[i], s.rows[i]]),
        hovertemplate: 'household_id=%{{customdata[0]}}<br>加入日期：%{{customdata[1]}}<br>訓練筆數：%{{customdata[2]:,}}<extra></extra>'
      }};
    }});
    Plotly.newPlot('chart-01-staggered', stagTraces, {{
      ...BASE_LAYOUT,
      title: '圖 1B：200 戶階梯式加入覆蓋圖（懸停看各戶資訊）',
      barmode: 'stack',
      xaxis: {{
        title: '2017 年時間軸',
        tickvals: D.fig1.month_ticks,
        ticktext: D.fig1.month_tick_labels,
        range: [0, D.fig1.test_end_day]
      }},
      yaxis: {{ title: '住戶排序（由早到晚）' }},
      shapes: [
        {{ type: 'rect', xref: 'x', yref: 'paper', x0: D.fig1.train_end_day, x1: D.fig1.test_end_day, y0: 0, y1: 1, fillcolor: 'rgba(243,156,18,0.18)', line: {{ width: 0 }} }},
        {{ type: 'line', xref: 'x', yref: 'paper', x0: D.fig1.train_end_day, x1: D.fig1.train_end_day, y0: 0, y1: 1, line: {{ color: '#c0392b', dash: 'dash', width: 1.5 }} }}
      ],
      legend: {{ orientation: 'h', y: 1.13 }}
    }}, PLOTLY_CFG);

    // Fig 2A: Seasonal shift
    const shiftColors = ['#2b7bba', '#27ae60', '#e74c3c', '#1f2d3d'];
    Plotly.newPlot('chart-02-shift', D.fig2.shift_curves.map((c, i) => ({{
      x: c.x, y: c.y, type: 'scatter', mode: 'lines', name: c.name,
      line: {{ color: shiftColors[i], width: 2.3, dash: i === 3 ? 'dash' : 'solid' }},
      fill: i === 3 ? 'tozeroy' : 'none',
      fillcolor: 'rgba(31,45,61,0.08)'
    }})), {{
      ...BASE_LAYOUT,
      title: '圖 2A：各季度室外溫度分佈對比（Test Q4 最接近 Q1）',
      xaxis: {{ title: '室外溫度 Outdoor_Temperature (°F)' }},
      yaxis: {{ title: '機率密度' }},
      shapes: [{{ type: 'line', xref: 'x', yref: 'paper', x0: D.fig2.global_min, x1: D.fig2.global_min, y0: 0, y1: 1, line: {{ color: '#8e44ad', dash: 'dot', width: 1.8 }} }}],
      annotations: [{{ x: D.fig2.global_min, y: 0.95, yref: 'paper', text: `Train 全域最低 ${{D.fig2.global_min}}°F`, showarrow: true, arrowhead: 2, ax: 45, ay: 0, font: {{ size: 11, color: '#8e44ad' }} }}],
      legend: {{ x: 0.02, y: 0.98, bgcolor: 'rgba(255,255,255,0.85)' }}
    }}, PLOTLY_CFG);

    // Fig 2B: Per-household OOD
    Plotly.newPlot('chart-02-ood', ['Q1,Q2,Q3', 'Q2,Q3', 'Q3'].map(qg => ({{
      x: D.fig2.ood_x,
      y: D.fig2.ood_hist[qg].counts,
      type: 'bar',
      name: `${{qg}} (均值 ${{D.fig2.ood_hist[qg].mean}}%)`,
      marker: {{ color: qColors[qg] }}
    }})), {{
      ...BASE_LAYOUT,
      barmode: 'stack',
      title: '圖 2B：各戶 Test 低於該戶訓練最低溫之比例分佈',
      xaxis: {{ title: 'Test 低於自身訓練最低溫比例 (%)' }},
      yaxis: {{ title: '住戶數（戶）' }},
      shapes: [{{ type: 'line', xref: 'x', yref: 'paper', x0: D.fig2.overall_ood, x1: D.fig2.overall_ood, y0: 0, y1: 1, line: {{ color: '#c0392b', dash: 'dash', width: 1.8 }} }}],
      annotations: [{{ x: D.fig2.overall_ood, y: 0.95, yref: 'paper', text: `全體平均 ${{D.fig2.overall_ood}}%`, showarrow: true, ax: 55, ay: 0, font: {{ size: 11, color: '#c0392b' }} }}],
      legend: {{ x: 0.62, y: 0.98, bgcolor: 'rgba(255,255,255,0.85)' }}
    }}, PLOTLY_CFG);

    // Fig 3A & 3B: Monthly targets & zero rate
    Plotly.newPlot('chart-03-means', [
      {{ x: D.fig3.months, y: D.fig3.cooling_energy, name: 'cooling_energy 均值', mode: 'lines+markers', line: {{ color: '#2b7bba', width: 2.3 }} }},
      {{ x: D.fig3.months, y: D.fig3.heating_energy, name: 'heating_energy 均值', mode: 'lines+markers', line: {{ color: '#e74c3c', width: 2.3 }} }},
      {{ x: D.fig3.months, y: D.fig3.fan_energy, name: 'fan_energy 均值', mode: 'lines+markers', line: {{ color: '#27ae60', width: 2.3 }} }},
      {{ x: D.fig3.months, y: D.fig3.indoor_temperature, name: 'indoor_temperature (右軸)', yaxis: 'y2', mode: 'lines+markers', line: {{ color: '#8e44ad', width: 2.3, dash: 'dash' }} }}
    ], {{
      ...BASE_LAYOUT,
      title: '圖 3A：各月四個目標平均值變化',
      yaxis: {{ title: '平均耗能（原始單位）' }},
      yaxis2: {{ title: '平均室內溫度 (°F)', overlaying: 'y', side: 'right', showgrid: false }},
      legend: {{ orientation: 'h', y: 1.14 }}
    }}, PLOTLY_CFG);

    Plotly.newPlot('chart-03-zeros', [
      {{ x: D.fig3.months, y: D.fig3.cool_zero, name: 'cooling_energy 零值率', mode: 'lines+markers', line: {{ color: '#2b7bba', width: 2.3 }} }},
      {{ x: D.fig3.months, y: D.fig3.heat_zero, name: 'heating_energy 零值率', mode: 'lines+markers', line: {{ color: '#e74c3c', width: 2.3 }} }},
      {{ x: D.fig3.months, y: D.fig3.fan_zero, name: 'fan_energy 零值率', mode: 'lines+markers', line: {{ color: '#27ae60', width: 2.3 }} }}
    ], {{
      ...BASE_LAYOUT,
      title: '圖 3B：各月耗能零值率（1 月暖氣啟動 42.9%）',
      yaxis: {{ title: '零值比例 (%)', range: [25, 105] }},
      legend: {{ orientation: 'h', y: 1.14 }}
    }}, PLOTLY_CFG);

    // Fig 4: Target distributions with tabs
    const fig4Colors = {{ indoor_temperature: '#8e44ad', cooling_energy: '#2b7bba', heating_energy: '#e74c3c', fan_energy: '#27ae60' }};
    function renderFig4(target) {{
      const d = D.fig4[target];
      const note = target === 'indoor_temperature'
        ? `均值 ${{d.mean}}°F｜中位數 ${{d.median}}°F｜最大值 ${{d.max}}°F`
        : `整體零值率 ${{d.zero_pct}}%｜非零均值 ${{d.mean}}｜最大值 ${{d.max}}`;
      Plotly.newPlot('chart-04-targets', [{{
        x: d.x, y: d.y, type: 'bar',
        marker: {{ color: fig4Colors[target] }},
        hovertemplate: `${{target}}: %{{x:.2f}}<br>樣本數: %{{y:,}}<extra></extra>`
      }}], {{
        ...BASE_LAYOUT,
        title: `圖 4：${{target}} 分佈（${{note}}）`,
        xaxis: {{ title: target === 'indoor_temperature' ? '室內溫度 (°F)' : `${{target}}（僅顯示 &gt; 0 非零區間）` }},
        yaxis: {{ title: '樣本筆數' }}
      }}, PLOTLY_CFG);
    }}
    renderFig4('indoor_temperature');
    document.querySelectorAll('#tabs-fig4 .tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('#tabs-fig4 .tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderFig4(btn.dataset.target);
      }});
    }});

    // Fig 5: Physical response curves
    function renderFig5(divId, data, title, xLabel, yName, color) {{
      Plotly.newPlot(divId, [
        {{ x: data.x, y: data.mean_e, name: `平均 ${{yName}} (左軸)`, mode: 'lines+markers', line: {{ color, width: 2.3 }}, customdata: data.n, hovertemplate: '溫差 %{{x}}°F<br>均值: %{{y:.2f}}<br>樣本: %{{customdata:,}}<extra></extra>' }},
        {{ x: data.x, y: data.act_rate, name: '啟動機率 P(&gt;0) % (右軸)', yaxis: 'y2', mode: 'lines+markers', line: {{ color: '#1b2631', dash: 'dash', width: 2 }}, hovertemplate: '溫差 %{{x}}°F<br>啟動率: %{{y:.1f}}%<extra></extra>' }}
      ], {{
        ...BASE_LAYOUT,
        title,
        xaxis: {{ title: xLabel }},
        yaxis: {{ title: `平均 ${{yName}}` }},
        yaxis2: {{ title: '啟動機率 (%)', overlaying: 'y', side: 'right', range: [-3, 105], showgrid: false }},
        shapes: [{{ type: 'line', xref: 'x', yref: 'paper', x0: 0, x1: 0, y0: 0, y1: 1, line: {{ color: '#94a3b8', dash: 'dash', width: 1.2 }} }}],
        legend: {{ orientation: 'h', y: 1.14 }}
      }}, PLOTLY_CFG);
    }}
    renderFig5('chart-05-cool', D.fig5.cool, '圖 5A：cool_diff vs cooling_energy', 'Outdoor_Temperature - Indoor_CoolSetpoint (°F)', 'cooling_energy', '#2b7bba');
    renderFig5('chart-05-heat', D.fig5.heat, '圖 5B：heat_diff vs heating_energy', 'Indoor_HeatSetpoint - Outdoor_Temperature (°F)', 'heating_energy', '#e74c3c');

    // Fig 6: Correlation heatmap toggle
    function renderFig6(method) {{
      const z = D.fig6[method];
      const text = z.map(row => row.map(v => v.toFixed(3)));
      Plotly.newPlot('chart-06-corr', [{{
        z, x: D.fig6.cols, y: D.fig6.rows,
        type: 'heatmap', colorscale: 'RdBu', reversescale: true, zmin: -0.8, zmax: 0.8,
        text, texttemplate: '%{{text}}',
        hovertemplate: '%{{y}} vs %{{x}}<br>相關係數: %{{z:.4f}}<extra></extra>'
      }}], {{
        ...BASE_LAYOUT,
        title: `圖 6：目標與物理特徵相關性熱圖（${{method === 'pearson' ? 'Pearson 線性' : 'Spearman 等級'}}）`,
        margin: {{ l: 155, r: 40, t: 55, b: 85 }}
      }}, PLOTLY_CFG);
    }}
    renderFig6('pearson');
    document.querySelectorAll('#tabs-fig6 .tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('#tabs-fig6 .tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderFig6(btn.dataset.method);
      }});
    }});

    // Fig 7: Schedule & diurnal
    Plotly.newPlot('chart-07-schedule', [
      {{ y: D.fig7.schedule_labels, x: D.fig7.train_pct, name: 'Train', type: 'bar', orientation: 'h', marker: {{ color: '#2b7bba' }} }},
      {{ y: D.fig7.schedule_labels, x: D.fig7.test_pct, name: 'Test', type: 'bar', orientation: 'h', marker: {{ color: '#e67e22' }} }}
    ], {{
      ...BASE_LAYOUT,
      title: '圖 7A：Schedule 主要類別佔比對比',
      barmode: 'group',
      margin: {{ l: 110, r: 30, t: 50, b: 48 }},
      xaxis: {{ title: '佔比 (%)' }},
      legend: {{ orientation: 'h', y: 1.13 }}
    }}, PLOTLY_CFG);

    const dColors = {{ 'UTC 12–13 峰值': '#1b9e77', 'UTC 14 峰值': '#2b7bba', 'UTC 15 峰值': '#d95f02', 'UTC 16 峰值': '#8e44ad' }};
    Plotly.newPlot('chart-07-diurnal', Object.keys(dColors).map(k => {{
      const c = D.fig7.diurnal[k];
      return {{
        x: c.hours, y: c.offset, mode: 'lines+markers',
        name: `${{k}} (${{c.count}} 戶)`,
        line: {{ color: dColors[k], width: 2.3 }}
      }};
    }}), {{
      ...BASE_LAYOUT,
      title: '圖 7B：Test 各住戶群組日週期相位差',
      xaxis: {{ title: 'UTC 小時（0–23）', dtick: 2 }},
      yaxis: {{ title: '相對日均溫偏移 (°F)' }},
      legend: {{ orientation: 'h', y: 1.14 }}
    }}, PLOTLY_CFG);

    // Fig 8: Missingness & setpoint inversion
    Plotly.newPlot('chart-08-missing', [{{
      x: D.fig8.months, y: D.fig8.miss_cnt, type: 'bar',
      marker: {{ color: '#e74c3c' }},
      customdata: D.fig8.miss_hh,
      hovertemplate: '%{{x}}<br>目標全缺筆數：%{{y}} 筆<br>受影響戶數：%{{customdata}} 戶<extra></extra>'
    }}], {{
      ...BASE_LAYOUT,
      title: '圖 8A：Train 四個目標同時缺失之月份分佈（共 1,936 筆）',
      yaxis: {{ title: '缺失筆數' }}
    }}, PLOTLY_CFG);

    Plotly.newPlot('chart-08-inversion', [
      {{ x: D.fig8.gap_x, y: D.fig8.gap_train, name: 'Train (1.02%)', type: 'bar', opacity: 0.65, marker: {{ color: '#2b7bba' }} }},
      {{ x: D.fig8.gap_x, y: D.fig8.gap_test, name: 'Test (1.01%)', type: 'bar', opacity: 0.65, marker: {{ color: '#e67e22' }} }}
    ], {{
      ...BASE_LAYOUT,
      barmode: 'overlay',
      title: '圖 8B：設定點倒掛（Cool &lt; Heat）溫差分佈',
      xaxis: {{ title: 'HeatSetpoint - CoolSetpoint (°F，截斷於 20°F)' }},
      yaxis: {{ title: '機率密度' }},
      legend: {{ orientation: 'h', y: 1.13 }}
    }}, PLOTLY_CFG);

    // Fig 9: 3-household interactive switcher with unified hover & range slider
    function renderFig9(idx) {{
      const h = D.fig9[idx];
      const traces = [
        {{ x: h.ts, y: h.outdoor_temp, name: 'Outdoor_Temperature', yaxis: 'y', line: {{ color: '#7f8c8d', width: 1.4 }} }},
        {{ x: h.ts, y: h.cool_sp, name: 'CoolSetpoint', yaxis: 'y', line: {{ color: '#2b7bba', width: 1.3, dash: 'dash' }} }},
        {{ x: h.ts, y: h.heat_sp, name: 'HeatSetpoint', yaxis: 'y', line: {{ color: '#e74c3c', width: 1.3, dash: 'dash' }} }},
        {{ x: h.ts, y: h.indoor_temp, name: 'indoor_temperature (目標)', yaxis: 'y', line: {{ color: '#1b2631', width: 2.1 }}, customdata: h.schedule, hovertemplate: '%{{y:.2f}}°F (Schedule: %{{customdata}})' }},
        {{ x: h.ts, y: h.fan, name: 'fan_energy', yaxis: 'y2', line: {{ color: '#27ae60', width: 1.5 }} }},
        {{ x: h.ts, y: h.cooling, name: 'cooling_energy', yaxis: 'y2', line: {{ color: '#2b7bba', width: 1.7 }} }},
        {{ x: h.ts, y: h.heating, name: 'heating_energy', yaxis: 'y2', line: {{ color: '#e74c3c', width: 1.7 }} }}
      ];
      Plotly.newPlot('chart-09-hh', traces, {{
        ...BASE_LAYOUT,
        title: `圖 9：${{h.role}}｜總訓練筆數 ${{h.total_rows.toLocaleString()}}（${{h.q_group}}）`,
        hovermode: 'x unified',
        margin: {{ l: 55, r: 30, t: 55, b: 40 }},
        xaxis: {{ rangeslider: {{ visible: true, thickness: 0.06 }}, type: 'date' }},
        yaxis: {{ domain: [0.54, 1.0], title: '溫度 (°F)' }},
        yaxis2: {{ domain: [0.0, 0.44], title: '耗能（原始單位）' }},
        legend: {{ orientation: 'h', y: 1.09 }}
      }}, PLOTLY_CFG);
    }}
    renderFig9(0);
    document.querySelectorAll('#tabs-fig9 .tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('#tabs-fig9 .tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderFig9(Number(btn.dataset.idx));
      }});
    }});

    // Fig 10A: Deadband stacked bars
    const db = D.fig10.deadband;
    Plotly.newPlot('chart-10-deadband', [
      {{ x: db.bins, y: db.off_pct, name: '皆關閉 (off)', type: 'bar', marker: {{ color: '#bdc3c7' }}, customdata: db.train_pct, hovertemplate: '%{{x}}<br>off：%{{y:.2f}}%<br>Train 佔比：%{{customdata:.2f}}%<extra></extra>' }},
      {{ x: db.bins, y: db.cool_only_pct, name: '僅開冷氣 (cool_only)', type: 'bar', marker: {{ color: '#2980b9' }}, hovertemplate: '%{{x}}<br>cool_only：%{{y:.2f}}%<extra></extra>' }},
      {{ x: db.bins, y: db.heat_only_pct, name: '僅開暖氣 (heat_only)', type: 'bar', marker: {{ color: '#e74c3c' }}, hovertemplate: '%{{x}}<br>heat_only：%{{y:.2f}}%<extra></extra>' }},
      {{ x: db.bins, y: db.both_on_pct, name: '冷暖同開 (both_on)', type: 'bar', marker: {{ color: '#8e44ad' }}, hovertemplate: '%{{x}}<br>both_on：%{{y:.4f}}%<extra></extra>' }}
    ], {{
      ...BASE_LAYOUT,
      barmode: 'stack',
      title: '圖 10A：Deadband 區間與四種開關狀態比例',
      xaxis: {{ title: 'deadband = CoolSetpoint - HeatSetpoint (°F)' }},
      yaxis: {{ title: '狀態佔比 (%)', range: [0, 105] }},
      annotations: db.bins.map((b, i) => ({{
        x: b, y: 101.5, text: `同開 ${{db.both_on_pct[i].toFixed(2)}}%`, showarrow: false, font: {{ size: 10, color: db.both_on_pct[i] >= 0.03 ? '#6c3483' : '#475569' }}
      }})),
      legend: {{ orientation: 'h', y: 1.13 }}
    }}, PLOTLY_CFG);

    // Fig 10B: Right switcher (both_on causes vs monthly regimes)
    function renderFig10Right(mode) {{
      if (mode === 'causes') {{
        const bo = D.fig10.both_on;
        const revL = [...bo.labels].reverse();
        const revP = [...bo.pcts].reverse();
        const revC = [...bo.counts].reverse();
        const colors = ['#34495e', '#16a085', '#f39c12', '#e67e22', '#d2b4de', '#a569bd', '#8e44ad'];
        Plotly.newPlot('chart-10-right', [{{
          type: 'bar',
          orientation: 'h',
          y: revL,
          x: revP,
          marker: {{ color: colors }},
          text: revP.map(p => `${{p.toFixed(1)}}%`),
          textposition: 'outside',
          customdata: revC,
          hovertemplate: '%{{y}}<br>佔比：%{{x:.2f}}%<br>筆數：%{{customdata:,}}<extra></extra>'
        }}], {{
          ...BASE_LAYOUT,
          margin: {{ l: 195, r: 45, t: 48, b: 48 }},
          title: `圖 10B：冷暖同開 (both_on, n=${{bo.total}}) 特徵與轉場拆解`,
          xaxis: {{ title: '在 both_on 樣本中的比例 (%)', range: [0, 114] }}
        }}, PLOTLY_CFG);
      }} else {{
        const m = D.fig10.monthly;
        Plotly.newPlot('chart-10-right', [
          {{ x: m.months, y: m.off_pct, name: 'off', type: 'bar', marker: {{ color: '#bdc3c7' }} }},
          {{ x: m.months, y: m.cool_only_pct, name: 'cool_only', type: 'bar', marker: {{ color: '#2980b9' }} }},
          {{ x: m.months, y: m.heat_only_pct, name: 'heat_only', type: 'bar', marker: {{ color: '#e74c3c' }} }},
          {{ x: m.months, y: m.both_on_pct, name: 'both_on', type: 'bar', marker: {{ color: '#8e44ad' }} }}
        ], {{
          ...BASE_LAYOUT,
          barmode: 'stack',
          title: '圖 10B：各月份 HVAC 四種開關狀態比例變化',
          xaxis: {{ title: '訓練期月份（2017 年 1–9 月）' }},
          yaxis: {{ title: '狀態佔比 (%)', range: [0, 105] }},
          legend: {{ orientation: 'h', y: 1.13 }}
        }}, PLOTLY_CFG);
      }}
    }}
    renderFig10Right('causes');
    document.querySelectorAll('#tabs-fig10 .tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('#tabs-fig10 .tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderFig10Right(btn.dataset.mode);
      }});
    }});

    // Fig 11: Temp-gap binned curves (Cooling / Heating tab)
    function renderFig11(kind) {{
      const isCool = kind === 'cooling';
      const c = D.fig11[kind];
      const mainCol = isCool ? '#2980b9' : '#e74c3c';
      const darkCol = isCool ? '#1b4f72' : '#78281f';
      const gapName = isCool ? 'cool_gap = Outdoor - CoolSetpoint (°F)' : 'heat_gap = HeatSetpoint - Outdoor (°F)';
      const titlePrefix = isCool ? '製冷 (Cooling)' : '製熱 (Heating)';

      Plotly.newPlot('chart-11-prob', [
        {{ x: c.mid_x, y: c.n.map(v => v / 1000.0), name: '樣本數 (千筆, 右軸)', type: 'bar', yaxis: 'y2', marker: {{ color: 'rgba(189,195,199,0.42)' }}, customdata: c.labels, hovertemplate: '區間 %{{customdata}}<br>樣本數：%{{y:.1f}} 千筆<extra></extra>' }},
        {{ x: c.mid_x, y: c.p_on_pct, name: '開啟率 P(耗能 > 0)', mode: 'lines+markers', line: {{ color: mainCol, width: 2.5 }}, customdata: c.labels, hovertemplate: '區間 %{{customdata}}<br>開啟率：%{{y:.2f}}%<extra></extra>' }},
        {{ x: c.mid_x, y: c.p_sat30_pct, name: '高負載飽和率 P(≥ 30)', mode: 'lines+markers', line: {{ color: darkCol, width: 2.0, dash: 'dash' }}, customdata: c.labels, hovertemplate: '區間 %{{customdata}}<br>P(≥30)：%{{y:.2f}}%<extra></extra>' }}
      ], {{
        ...BASE_LAYOUT,
        title: `圖 11A：${{titlePrefix}} 溫差 vs 開啟率與飽和率`,
        xaxis: {{ title: gapName }},
        yaxis: {{ title: '機率 (%)', range: [-3, 105] }},
        yaxis2: {{ title: '樣本數（千筆）', overlaying: 'y', side: 'right', showgrid: false }},
        shapes: [{{ type: 'line', x0: 0, x1: 0, y0: 0, y1: 1, yref: 'paper', line: {{ color: '#34495e', dash: 'dot', width: 1.4 }} }}],
        legend: {{ orientation: 'h', y: 1.15 }}
      }}, PLOTLY_CFG);

      Plotly.newPlot('chart-11-energy', [
        {{ x: c.mid_x, y: c.e_energy, name: '整體平均 E[energy]', mode: 'lines+markers', line: {{ color: mainCol, width: 2.5 }}, customdata: c.labels, hovertemplate: '區間 %{{customdata}}<br>整體均值：%{{y:.3f}}<extra></extra>' }},
        {{ x: c.mid_x, y: c.e_given_on, name: '開啟後平均 E[energy | >0]', mode: 'lines+markers', line: {{ color: '#f39c12', width: 2.3 }}, customdata: c.labels, hovertemplate: '區間 %{{customdata}}<br>開啟均值：%{{y:.3f}}<extra></extra>' }},
        {{ x: c.mid_x, y: c.med_given_on, name: '開啟後中位 med[energy | >0]', mode: 'lines+markers', line: {{ color: '#7d3c98', width: 1.8, dash: 'dot' }}, customdata: c.labels, hovertemplate: '區間 %{{customdata}}<br>開啟中位：%{{y:.3f}}<extra></extra>' }}
      ], {{
        ...BASE_LAYOUT,
        title: `圖 11B：${{titlePrefix}} 溫差 vs 期望耗能與開啟強度`,
        xaxis: {{ title: gapName }},
        yaxis: {{ title: '耗能（原始單位）' }},
        shapes: [{{ type: 'line', x0: 0, x1: 0, y0: 0, y1: 1, yref: 'paper', line: {{ color: '#34495e', dash: 'dot', width: 1.4 }} }}],
        legend: {{ orientation: 'h', y: 1.15 }}
      }}, PLOTLY_CFG);
    }}
    renderFig11('cooling');
    document.querySelectorAll('#tabs-fig11 .tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('#tabs-fig11 .tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderFig11(btn.dataset.kind);
      }});
    }});

    // Fig 11C & 11D: Recovery Spikes
    function renderSpike(divId, s, title, xTitle, barColor) {{
      Plotly.newPlot(divId, [
        {{ x: s.labels, y: s.e_energy, name: '整體平均 E[energy]', type: 'bar', marker: {{ color: barColor }}, customdata: s.n, hovertemplate: '變動 %{{x}}<br>整體平均：%{{y:.3f}}<br>樣本數：%{{customdata:,}}<extra></extra>' }},
        {{ x: s.labels, y: s.p_on_pct, name: '開啟率 P(>0, % 右軸)', type: 'scatter', mode: 'lines+markers', yaxis: 'y2', line: {{ color: '#1e293b', width: 2.3 }}, hovertemplate: '變動 %{{x}}<br>開啟率：%{{y:.2f}}%<extra></extra>' }}
      ], {{
        ...BASE_LAYOUT,
        title: title,
        xaxis: {{ title: xTitle }},
        yaxis: {{ title: '整體平均耗能' }},
        yaxis2: {{ title: '開啟率 (%)', overlaying: 'y', side: 'right', showgrid: false, range: [0, 95] }},
        legend: {{ orientation: 'h', y: 1.14 }}
      }}, PLOTLY_CFG);
    }}
    renderSpike('chart-11-spike-cool', D.fig11.spike_cool, '圖 11C：固定 cool_gap∈[-5,10]｜調降製冷目標顯著拉高耗能', 'delta_cool_sp (°F)', '#2980b9');
    renderSpike('chart-11-spike-heat', D.fig11.spike_heat, '圖 11D：固定 heat_gap∈[0,20]｜調升製熱目標放大 5–6 倍耗能', 'delta_heat_sp (°F)', '#e74c3c');

    // Fig 12A: 2D (cool_gap, heat_gap) heatmap + both_on scatter
    const g2d = D.fig12.grid;
    Plotly.newPlot('chart-12-2d', [
      {{
        type: 'heatmap',
        x: g2d.x_centers,
        y: g2d.y_centers,
        z: g2d.z,
        zmin: 0,
        zmax: 2,
        colorscale: [[0.0, '#d5dbdb'], [0.33, '#d5dbdb'], [0.34, '#3498db'], [0.66, '#3498db'], [0.67, '#e74c3c'], [1.0, '#e74c3c']],
        showscale: false,
        hoverongaps: false,
        hovertemplate: 'cool_gap≈%{{x}}°F<br>heat_gap≈%{{y}}°F<br>主導狀態代碼：%{{z}} (0=off, 1=cool, 2=heat)<extra></extra>'
      }},
      {{
        type: 'scattergl',
        mode: 'markers',
        x: g2d.both_x,
        y: g2d.both_y,
        name: 'both_on (n=212)',
        marker: {{ color: '#6c3483', size: 5.5, opacity: 0.72, line: {{ color: '#ffffff', width: 0.5 }} }},
        hovertemplate: 'both_on<br>cool_gap=%{{x:.2f}}°F<br>heat_gap=%{{y:.2f}}°F<extra></extra>'
      }},
      {{
        type: 'scatter',
        mode: 'lines',
        x: [-60, 30],
        y: [60, -30],
        name: 'deadband = 0 (heat_gap = -cool_gap)',
        line: {{ color: '#4a235a', dash: 'dashdot', width: 2 }}
      }}
    ], {{
      ...BASE_LAYOUT,
      title: '圖 12A：(cool_gap, heat_gap) 主導狀態熱圖（灰=off, 藍=cool, 紅=heat）',
      xaxis: {{ title: 'cool_gap = Outdoor - CoolSetpoint (°F)', range: [-60, 38] }},
      yaxis: {{ title: 'heat_gap = HeatSetpoint - Outdoor (°F)', range: [-30, 60] }},
      shapes: [
        {{ type: 'line', x0: 0, x1: 0, y0: -30, y1: 60, line: {{ color: '#1f618d', dash: 'dash', width: 1.2 }} }},
        {{ type: 'line', x0: -60, x1: 38, y0: 0, y1: 0, line: {{ color: '#922b21', dash: 'dash', width: 1.2 }} }}
      ],
      legend: {{ x: 0.02, y: 0.02, bgcolor: 'rgba(255,255,255,0.88)' }}
    }}, PLOTLY_CFG);

    // Fig 12B: Feature predictive power comparison
    function renderFig12Power(kind) {{
      const p = kind === 'cooling' ? D.fig12.power_cool : D.fig12.power_heat;
      const revF = [...p.features].reverse();
      const revAuc = [...p.roc_auc].reverse();
      const revSpAll = [...p.spearman_all].reverse();
      const revSpOn = [...p.spearman_given_on].reverse();
      const c1 = kind === 'cooling' ? '#2980b9' : '#e74c3c';
      const c2 = kind === 'cooling' ? '#7fb3d5' : '#f1948a';
      const title = kind === 'cooling' ? '圖 12B：製冷預測力比較（4h 滑動溫差 ROC-AUC 最高）' : '圖 12B：製熱預測力比較（即時 heat_gap ROC-AUC 最高）';

      Plotly.newPlot('chart-12-power', [
        {{ type: 'bar', orientation: 'h', y: revF, x: revAuc, name: '開啟分類 ROC-AUC', marker: {{ color: c1 }}, text: revAuc.map(v => v.toFixed(3)), textposition: 'outside' }},
        {{ type: 'bar', orientation: 'h', y: revF, x: revSpAll, name: '全樣本 Spearman', marker: {{ color: c2 }}, text: revSpAll.map(v => v.toFixed(3)), textposition: 'outside' }},
        {{ type: 'bar', orientation: 'h', y: revF, x: revSpOn, name: '開啟後條件 Spearman', marker: {{ color: '#8e44ad' }}, text: revSpOn.map(v => v.toFixed(3)), textposition: 'outside' }}
      ], {{
        ...BASE_LAYOUT,
        barmode: 'group',
        margin: {{ l: 175, r: 45, t: 62, b: 48 }},
        title: title,
        xaxis: {{ title: '指標數值（越高越強）', range: [0, 1.12] }},
        legend: {{ orientation: 'h', y: 1.12 }}
      }}, PLOTLY_CFG);
    }}
    renderFig12Power('cooling');
    document.querySelectorAll('#tabs-fig12 .tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        document.querySelectorAll('#tabs-fig12 .tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderFig12Power(btn.dataset.kind);
      }});
    }});
  </script>
</body>
</html>
"""
    return html


def main() -> None:
    """Build interactive HTML EDA report."""
    train, test = load_data()
    payload = build_payload(train, test)
    html = render_html(payload)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote interactive HTML EDA report to {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
