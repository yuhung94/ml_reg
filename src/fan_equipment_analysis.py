"""Household fan equipment, control archetypes, schedule/setpoint hypothesis, and cool/heat coupling analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.stats import chi2_contingency, spearmanr

try:
    from baseline import ROOT, TARGETS, WEIGHTS
    from cv_stratified import compute_climate_regions
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS
    from src.cv_stratified import compute_climate_regions


DPI = 160
DEFAULT_DIAG_DIR = Path(
    "/home/student/13/b13902103/.gemini/antigravity-cli/brain/"
    "c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/diag_work"
)
DEFAULT_FIG_DIR = Path("communications/analysis/figures")
DEFAULT_OUT_JSON = Path(
    "/home/student/13/b13902103/.gemini/antigravity-cli/brain/"
    "c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/fan_equipment_summary.json"
)

MODE_ORDER = [
    "M1: 純自動型 (Auto/Off)",
    "M2: 間歇循環型 (Intermittent)",
    "M3: 定時循環型 (Min-Runtime)",
    "M4: 排程切換型 (Schedule)",
    "M5: 常開型 (Fan=ON 30m)",
]
MODE_SHORT = {
    "M1: 純自動型 (Auto/Off)": "M1 純自動",
    "M2: 間歇循環型 (Intermittent)": "M2 間歇",
    "M3: 定時循環型 (Min-Runtime)": "M3 定時循環",
    "M4: 排程切換型 (Schedule)": "M4 排程切換",
    "M5: 常開型 (Fan=ON 30m)": "M5 常開30m",
}
MODE_COLORS = {
    "M1: 純自動型 (Auto/Off)": "#3498db",
    "M2: 間歇循環型 (Intermittent)": "#1abc9c",
    "M3: 定時循環型 (Min-Runtime)": "#f39c12",
    "M4: 排程切換型 (Schedule)": "#9b59b6",
    "M5: 常開型 (Fan=ON 30m)": "#e74c3c",
}
HEAT_WIRE_ORDER = [
    "強制氣流同步 (fan>=heat-0.5)",
    "鍋爐/獨立溫控 (heat時fan=0)",
    "兩段/預熱延遲 (fan<heat)",
    "無暖氣觀測 (<20筆)",
]
HEAT_WIRE_SHORT = {
    "強制氣流同步 (fan>=heat-0.5)": "強制氣流同步",
    "鍋爐/獨立溫控 (heat時fan=0)": "鍋爐/獨立(fan=0)",
    "兩段/預熱延遲 (fan<heat)": "兩段/預熱延遲",
    "無暖氣觀測 (<20筆)": "無足夠暖氣觀測",
}
COOL_WIRE_ORDER = [
    "等長同步 (|diff|<0.5)",
    "散熱延時 (+0.5~3m)",
    "兩段式高載 (max>30)",
    "高基底/其他",
    "無冷氣觀測 (<20筆)",
]


def setup_style() -> None:
    """Configure Traditional Chinese matplotlib typography matching error_analysis.py."""
    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK JP", "AR PL UMing TW", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.2,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, filename: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / filename
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 10 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 10 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    """Compute one-way ANOVA Eta^2 = SS_between / SS_total."""
    valid = np.isfinite(values) & pd.notna(groups)
    v = values[valid]
    g = groups[valid]
    if len(v) < 20:
        return float("nan")
    ss_tot = float(np.sum((v - v.mean()) ** 2))
    if ss_tot < 1e-9:
        return 0.0
    s = pd.Series(v)
    grp = s.groupby(g, sort=False)
    counts = grp.count().to_numpy(dtype=np.float64)
    means = grp.mean().to_numpy(dtype=np.float64)
    if len(counts) <= 1:
        return 0.0
    grand = float(v.mean())
    ss_bet = float(np.sum(counts * (means - grand) ** 2))
    return float(ss_bet / ss_tot)


def analyze_global_physics(d: pd.DataFrame) -> dict:
    """Analysis A: Quantization bounds, regimes, and fan vs cool/heat global physics."""
    quant_info = {}
    for col in ["cooling_energy", "heating_energy", "fan_energy", "indoor_temperature"]:
        s = d[col].to_numpy(dtype=np.float64)
        err_025 = float(np.max(np.abs(s * 4.0 - np.round(s * 4.0))))
        quant_info[col] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "zero_rate": float((s == 0).mean()),
            "max_cap_rate": float((s >= 29.999 if col == "fan_energy" else s >= 59.999).mean()),
            "max_err_025_min": err_025,
            "nunique": int(len(np.unique(s))),
        }

    c = d["cooling_energy"].to_numpy(dtype=np.float64)
    h = d["heating_energy"].to_numpy(dtype=np.float64)
    f = d["fan_energy"].to_numpy(dtype=np.float64)

    regimes = {
        "off": (c == 0) & (h == 0),
        "cool_only": (c > 0) & (h == 0),
        "heat_only": (h > 0) & (c == 0),
        "both_on": (c > 0) & (h > 0),
    }

    regime_stats = {}
    for name, m in regimes.items():
        n = int(m.sum())
        cm, hm, fm = c[m], h[m], f[m]
        rec: dict = {
            "count": n,
            "share": float(n / len(d)),
            "fan_mean": float(fm.mean()) if n else 0.0,
            "fan_median": float(np.median(fm)) if n else 0.0,
            "p_fan_zero": float((fm == 0).mean()) if n else 0.0,
            "p_fan_30": float(np.isclose(fm, 30.0).mean()) if n else 0.0,
        }
        if name == "cool_only":
            ref = np.minimum(cm, 30.0)
            rec["p_fan_eq_min30"] = float(np.isclose(fm, ref, atol=0.05).mean())
            rec["p_fan_gt_min30"] = float((fm > ref + 0.05).mean())
            rec["p_fan_lt_min30"] = float((fm < ref - 0.05).mean())
            rec["pearson_fan_x"] = _safe_pearson(fm, cm)
            rec["spearman_fan_x"] = _safe_spearman(fm, cm)
            rec["median_diff_fan_min30"] = float(np.median(fm - ref))
            c2 = cm > 30.01
            rec["two_stage_count"] = int(c2.sum())
            rec["two_stage_p_fan_30"] = float(np.isclose(fm[c2], 30.0).mean()) if c2.any() else 0.0
            rec["two_stage_fan_mean"] = float(fm[c2].mean()) if c2.any() else 0.0
        elif name == "heat_only":
            ref = np.minimum(hm, 30.0)
            rec["p_fan_eq_min30"] = float(np.isclose(fm, ref, atol=0.05).mean())
            rec["p_fan_gt_min30"] = float((fm > ref + 0.05).mean())
            rec["p_fan_lt_min30"] = float((fm < ref - 0.05).mean())
            rec["pearson_fan_x"] = _safe_pearson(fm, hm)
            rec["spearman_fan_x"] = _safe_spearman(fm, hm)
            rec["median_diff_fan_min30"] = float(np.median(fm - ref))
            h2 = hm > 30.01
            rec["two_stage_count"] = int(h2.sum())
            rec["two_stage_p_fan_30"] = float(np.isclose(fm[h2], 30.0).mean()) if h2.any() else 0.0
            rec["two_stage_fan_mean"] = float(fm[h2].mean()) if h2.any() else 0.0
        elif name == "off":
            pos = fm[fm > 0]
            vc = pd.Series(pos).value_counts().head(12)
            rec["p_fan_mid_0_30"] = float(((fm > 0) & (fm < 30.0)).mean())
            rec["top_pos_values"] = {str(float(k)): int(v) for k, v in vc.items()}
            rec["top_pos_shares_among_pos"] = {
                str(float(k)): float(v / len(pos)) for k, v in vc.items()
            }
        regime_stats[name] = rec

    return {"quantization": quant_info, "regimes": regime_stats}


def _classify_control_mode(
    off_fan_zero_rate: float,
    off_fan_med: float,
    off_fan_30_rate: float,
    sched_off_mean_spread: float,
    sched_off_med_spread: float,
) -> str:
    if np.isfinite(off_fan_30_rate) and off_fan_30_rate >= 0.50:
        return "M5: 常開型 (Fan=ON 30m)"
    if (np.isfinite(sched_off_med_spread) and sched_off_med_spread >= 5.0) or (
        np.isfinite(sched_off_mean_spread) and sched_off_mean_spread >= 5.0
    ):
        return "M4: 排程切換型 (Schedule)"
    if np.isfinite(off_fan_med) and 0.0 < off_fan_med < 30.0:
        return "M3: 定時循環型 (Min-Runtime)"
    if np.isfinite(off_fan_zero_rate) and off_fan_zero_rate < 0.90:
        return "M2: 間歇循環型 (Intermittent)"
    return "M1: 純自動型 (Auto/Off)"


def _classify_cool_wiring(
    n_cool: int,
    has_cool_2stage: int,
    cool_fan_diff_med: float,
) -> str:
    if n_cool < 20:
        return "無冷氣觀測 (<20筆)"
    if has_cool_2stage:
        return "兩段式高載 (max>30)"
    if np.isfinite(cool_fan_diff_med) and 0.5 <= cool_fan_diff_med <= 3.0:
        return "散熱延時 (+0.5~3m)"
    if np.isfinite(cool_fan_diff_med) and -0.5 < cool_fan_diff_med < 0.5:
        return "等長同步 (|diff|<0.5)"
    return "高基底/其他"


def _classify_heat_wiring(
    n_heat: int,
    heat_fan_zero_rate: float,
    heat_fan_lt_rate: float,
) -> str:
    if n_heat < 20:
        return "無暖氣觀測 (<20筆)"
    if np.isfinite(heat_fan_zero_rate) and heat_fan_zero_rate >= 0.50:
        return "鍋爐/獨立溫控 (heat時fan=0)"
    if np.isfinite(heat_fan_lt_rate) and heat_fan_lt_rate > 0.50:
        return "兩段/預熱延遲 (fan<heat)"
    return "強制氣流同步 (fan>=heat-0.5)"


def build_household_fingerprints(
    df: pd.DataFrame,
    region_map: dict[int, int],
    compute_embedding: bool = True,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Analysis B: Compute fan hardware/control fingerprints for all 200 households."""
    rows: list[dict] = []
    for hid, g in df.groupby("household_id", sort=True):
        c = g["cooling_energy"].to_numpy(dtype=np.float64)
        h = g["heating_energy"].to_numpy(dtype=np.float64)
        f = g["fan_energy"].to_numpy(dtype=np.float64)
        sched = g["Schedule_clean"].to_numpy()
        off = (c == 0) & (h == 0)
        co = (c > 0) & (h == 0)
        ho = (h > 0) & (c == 0)

        n_off = int(off.sum())
        n_cool = int(co.sum())
        n_heat = int(ho.sum())

        f_off = f[off]
        off_fan_mean = float(f_off.mean()) if n_off else float("nan")
        off_fan_med = float(np.median(f_off)) if n_off else float("nan")
        off_fan_zero_rate = float((f_off == 0).mean()) if n_off else float("nan")
        off_fan_30_rate = float(np.isclose(f_off, 30.0).mean()) if n_off else float("nan")
        f_off_pos = f_off[f_off > 0]
        off_fan_pos_mode = float(pd.Series(f_off_pos).mode().iloc[0]) if len(f_off_pos) else 0.0

        # Schedule spread ONLY across valid non-missing Schedule levels with >= 50 OFF rows
        valid_sched_mask = off & (sched != "__MISSING__")
        if valid_sched_mask.sum() >= 50:
            s_df = pd.DataFrame({"s": sched[valid_sched_mask], "f": f[valid_sched_mask]})
            grp = s_df.groupby("s")["f"].agg(["count", "mean", "median"])
            grp = grp[grp["count"] >= 50]
            if len(grp) >= 2:
                sched_off_mean_spread = float(grp["mean"].max() - grp["mean"].min())
                sched_off_med_spread = float(grp["median"].max() - grp["median"].min())
            else:
                sched_off_mean_spread = 0.0
                sched_off_med_spread = 0.0
        else:
            sched_off_mean_spread = 0.0
            sched_off_med_spread = 0.0

        cool_max = float(c[co].max()) if n_cool else 0.0
        has_cool_2stage = int(cool_max > 30.01)
        if n_cool >= 20:
            c_ref = np.minimum(c[co], 30.0)
            cool_fan_diff_med = float(np.median(f[co] - c_ref))
            cool_fan_eq_rate = float(np.isclose(f[co], c_ref, atol=0.5).mean())
            cool_fan_lt_rate = float((f[co] < c_ref - 0.5).mean())
            c2 = c[co] > 30.01
            cool_2stage_ratio = float(np.median(f[co][c2] / c[co][c2])) if c2.sum() >= 5 else float("nan")
        else:
            cool_fan_diff_med = float("nan")
            cool_fan_eq_rate = float("nan")
            cool_fan_lt_rate = float("nan")
            cool_2stage_ratio = float("nan")

        heat_max = float(h[ho].max()) if n_heat else 0.0
        has_heat_2stage = int(heat_max > 30.01)
        if n_heat >= 20:
            h_ref = np.minimum(h[ho], 30.0)
            heat_fan_zero_rate = float((f[ho] == 0).mean())
            heat_fan_diff_med = float(np.median(f[ho] - h_ref))
            heat_fan_lt_rate = float((f[ho] < h_ref - 0.5).mean())
            heat_fan_corr = _safe_pearson(f[ho], h_ref)
        else:
            heat_fan_zero_rate = float("nan")
            heat_fan_diff_med = float("nan")
            heat_fan_lt_rate = float("nan")
            heat_fan_corr = float("nan")

        mode = _classify_control_mode(
            off_fan_zero_rate, off_fan_med, off_fan_30_rate, sched_off_mean_spread, sched_off_med_spread
        )
        cool_wire = _classify_cool_wiring(n_cool, has_cool_2stage, cool_fan_diff_med)
        heat_wire = _classify_heat_wiring(n_heat, heat_fan_zero_rate, heat_fan_lt_rate)

        rows.append(
            {
                "household_id": int(hid),
                "region": int(region_map[int(hid)]),
                "region_label": f"R{int(region_map[int(hid)])}",
                "has_q1": int(g["is_q1"].any()),
                "n_valid": int(len(g)),
                "n_off": n_off,
                "n_cool": n_cool,
                "n_heat": n_heat,
                "off_fan_mean": off_fan_mean,
                "off_fan_med": off_fan_med,
                "off_fan_zero_rate": off_fan_zero_rate,
                "off_fan_30_rate": off_fan_30_rate,
                "off_fan_pos_mode": off_fan_pos_mode,
                "sched_off_mean_spread": sched_off_mean_spread,
                "sched_off_med_spread": sched_off_med_spread,
                "cool_max": cool_max,
                "has_cool_2stage": has_cool_2stage,
                "cool_fan_diff_med": cool_fan_diff_med,
                "cool_fan_eq_rate": cool_fan_eq_rate,
                "cool_fan_lt_rate": cool_fan_lt_rate,
                "cool_2stage_ratio": cool_2stage_ratio,
                "heat_max": heat_max,
                "has_heat_2stage": has_heat_2stage,
                "heat_fan_zero_rate": heat_fan_zero_rate,
                "heat_fan_diff_med": heat_fan_diff_med,
                "heat_fan_lt_rate": heat_fan_lt_rate,
                "heat_fan_corr": heat_fan_corr,
                "control_mode": mode,
                "cool_wiring": cool_wire,
                "heat_wiring": heat_wire,
            }
        )

    hh_df = pd.DataFrame(rows).sort_values("household_id").reset_index(drop=True)

    if not compute_embedding:
        return hh_df, None

    # PCA + Ward clustering on standardized household fan fingerprints
    feat_cols = [
        "off_fan_mean",
        "off_fan_zero_rate",
        "off_fan_30_rate",
        "off_fan_med",
        "sched_off_mean_spread",
        "cool_fan_diff_med",
        "has_cool_2stage",
        "has_heat_2stage",
        "heat_fan_zero_rate",
    ]
    mat = hh_df[feat_cols].copy()
    mat["cool_fan_diff_med"] = mat["cool_fan_diff_med"].fillna(mat["cool_fan_diff_med"].median())
    mat["heat_fan_zero_rate"] = mat["heat_fan_zero_rate"].fillna(0.0)
    arr = mat.to_numpy(dtype=np.float64)
    mu = arr.mean(axis=0)
    sd = np.where(arr.std(axis=0) < 1e-8, 1.0, arr.std(axis=0))
    z = (arr - mu) / sd

    _, _, vt = np.linalg.svd(z, full_matrices=False)
    pca2 = z @ vt[:2].T
    if np.corrcoef(pca2[:, 0], hh_df["off_fan_mean"])[0, 1] < 0:
        pca2[:, 0] = -pca2[:, 0]
    if np.corrcoef(pca2[:, 1], hh_df["sched_off_mean_spread"])[0, 1] < 0:
        pca2[:, 1] = -pca2[:, 1]
    hh_df["fan_pca1"] = pca2[:, 0]
    hh_df["fan_pca2"] = pca2[:, 1]

    lnk = linkage(z, method="ward")
    order = leaves_list(lnk)
    rank_map = {int(pos): r for r, pos in enumerate(order)}
    hh_df["ward_order"] = [rank_map[i] for i in range(len(hh_df))]
    return hh_df, z


def analyze_region_independence(hh_df: pd.DataFrame) -> dict:
    """Chi-squared test & Cramer's V for Climate Region vs Fan Control Mode."""
    ct = pd.crosstab(hh_df["region_label"], hh_df["control_mode"])
    ct = ct.reindex(index=[f"R{i}" for i in range(1, 9)], columns=MODE_ORDER, fill_value=0)
    chi2, pval, dof, _ = chi2_contingency(ct.to_numpy())
    n = int(ct.to_numpy().sum())
    r, k = ct.shape
    cramers_v = float(np.sqrt(chi2 / (n * max(1, min(r, k) - 1))))
    return {
        "contingency": ct.to_dict(),
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(pval),
        "cramers_v": cramers_v,
    }


def analyze_hypothesis_and_stability(d: pd.DataFrame, hh_df: pd.DataFrame) -> dict:
    """Analysis C: Within-HH setpoint/schedule formula test & Q2-Q3 -> Q1 stability."""
    off = d[(d["cooling_energy"] == 0) & (d["heating_energy"] == 0)].copy()
    driver_rows = []
    for hid, g in off.groupby("household_id", sort=True):
        if len(g) < 500 or g["fan_energy"].std() <= 1.0:
            continue
        f = g["fan_energy"].to_numpy(dtype=np.float64)
        csp = g["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64)
        hsp = g["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64)
        sched = g["Schedule_clean"].to_numpy()
        sched_valid = sched != "__MISSING__"
        eta_sched = (
            _eta_squared(f[sched_valid], sched[sched_valid]) if sched_valid.sum() >= 100 else float("nan")
        )
        eta_csp = _eta_squared(f, np.round(csp, 1))
        eta_hsp = _eta_squared(f, np.round(hsp, 1))
        both_sp = np.array([f"{a:.1f}_{b:.1f}" for a, b in zip(np.nan_to_num(csp), np.nan_to_num(hsp))])
        eta_both_sp = _eta_squared(f, both_sp)

        driver_rows.append(
            {
                "household_id": int(hid),
                "std_off_fan": float(g["fan_energy"].std()),
                "abs_c_out": abs(_safe_pearson(f, g["Outdoor_Temperature"].to_numpy(dtype=np.float64))),
                "abs_c_csp": abs(_safe_pearson(f, csp)),
                "abs_c_hsp": abs(_safe_pearson(f, hsp)),
                "abs_c_in": abs(_safe_pearson(f, g["indoor_temperature"].to_numpy(dtype=np.float64))),
                "abs_c_hum": abs(_safe_pearson(f, g["Outdoor_Humidity"].to_numpy(dtype=np.float64))),
                "abs_c_hour": abs(_safe_pearson(f, g["hour"].to_numpy(dtype=np.float64))),
                "abs_c_month": abs(_safe_pearson(f, g["month"].to_numpy(dtype=np.float64))),
                "eta2_schedule": eta_sched,
                "eta2_cool_sp": eta_csp,
                "eta2_heat_sp": eta_hsp,
                "eta2_both_sp": eta_both_sp,
            }
        )
    drv_df = pd.DataFrame(driver_rows)

    # Top schedule-driven table (excluding missing)
    sched_modes = []
    for hid, g in off.groupby("household_id", sort=True):
        gv = g[g["Schedule_clean"] != "__MISSING__"]
        if len(gv) < 100:
            continue
        agg = gv.groupby("Schedule_clean")["fan_energy"].agg(["count", "mean", "median"])
        agg = agg[agg["count"] >= 50]
        if len(agg) >= 2:
            spread = float(agg["mean"].max() - agg["mean"].min())
            med_spread = float(agg["median"].max() - agg["median"].min())
            if spread >= 5.0 or med_spread >= 5.0:
                custom = agg.loc[[s for s in agg.index if s not in ("Home", "Away", "Sleep")], "median"]
                sched_modes.append(
                    {
                        "household_id": int(hid),
                        "mean_spread": spread,
                        "med_spread": med_spread,
                        "Home_med": float(agg.loc["Home", "median"]) if "Home" in agg.index else float("nan"),
                        "Away_med": float(agg.loc["Away", "median"]) if "Away" in agg.index else float("nan"),
                        "Sleep_med": float(agg.loc["Sleep", "median"]) if "Sleep" in agg.index else float("nan"),
                        "Custom_med": float(custom.max()) if len(custom) else float("nan"),
                        "medians": {str(k): float(v) for k, v in agg["median"].items()},
                    }
                )
    sched_modes.sort(key=lambda x: -x["mean_spread"])

    # Cross-season Q2-Q3 vs Q1 on the 66 Q1 households
    q1_hhs = sorted(hh_df.loc[hh_df["has_q1"] == 1, "household_id"].tolist())
    d_q1 = d[d["is_q1"] & d["household_id"].isin(q1_hhs)]
    d_q23 = d[(~d["is_q1"]) & d["household_id"].isin(q1_hhs)]
    reg_sub = {h: hh_df.set_index("household_id").loc[h, "region"] for h in q1_hhs}
    fp_q1, _ = build_household_fingerprints(d_q1, reg_sub, compute_embedding=False)
    fp_q23, _ = build_household_fingerprints(d_q23, reg_sub, compute_embedding=False)
    cross = fp_q1.merge(fp_q23, on="household_id", suffixes=("_q1", "_q23"))

    stab_metrics = {}
    for col in ["off_fan_mean", "off_fan_med", "off_fan_zero_rate", "off_fan_30_rate"]:
        x = cross[f"{col}_q23"].to_numpy(dtype=np.float64)
        y = cross[f"{col}_q1"].to_numpy(dtype=np.float64)
        m = np.isfinite(x) & np.isfinite(y)
        stab_metrics[col] = {
            "n": int(m.sum()),
            "pearson": _safe_pearson(x[m], y[m]),
            "spearman": _safe_spearman(x[m], y[m]),
        }
    m_ch = np.isfinite(cross["cool_fan_diff_med_q23"]) & np.isfinite(cross["heat_fan_diff_med_q1"])
    stab_metrics["q23_cool_diff_vs_q1_heat_diff"] = {
        "n": int(m_ch.sum()),
        "pearson": _safe_pearson(
            cross.loc[m_ch, "cool_fan_diff_med_q23"].to_numpy(dtype=np.float64),
            cross.loc[m_ch, "heat_fan_diff_med_q1"].to_numpy(dtype=np.float64),
        ),
        "spearman": _safe_spearman(
            cross.loc[m_ch, "cool_fan_diff_med_q23"].to_numpy(dtype=np.float64),
            cross.loc[m_ch, "heat_fan_diff_med_q1"].to_numpy(dtype=np.float64),
        ),
    }
    mode_match = float((cross["control_mode_q1"] == cross["control_mode_q23"]).mean())

    cross["abs_shift_off_mean"] = np.abs(cross["off_fan_mean_q1"] - cross["off_fan_mean_q23"])
    top_shift = (
        cross.sort_values("abs_shift_off_mean", ascending=False)
        .head(8)[["household_id", "off_fan_mean_q1", "off_fan_mean_q23", "control_mode_q1", "control_mode_q23"]]
        .to_dict("records")
    )

    return {
        "n_variable_off_hh": int(len(drv_df)),
        "driver_summary": drv_df.drop(columns=["household_id"]).quantile([0.25, 0.5, 0.75, 0.9, 1.0]).to_dict(),
        "schedule_driven_households": sched_modes,
        "cross_season_stability": stab_metrics,
        "cross_season_mode_exact_match_rate": mode_match,
        "cross_season_df": cross,
        "driver_df": drv_df,
        "top_seasonal_shift_hh": top_shift,
    }


def _fit_past_fan_params(hist: pd.DataFrame) -> dict:
    """Strictly extract household fan control + wiring parameters ONLY from historical DataFrame."""
    off = hist[(hist["cooling_energy"] == 0) & (hist["heating_energy"] == 0)]
    sched_cnt = off.groupby(["household_id", "Schedule_clean"])["fan_energy"].agg(["count", "median"])
    sched_valid = sched_cnt[sched_cnt["count"] >= 20]["median"].to_dict()
    glob_off = off.groupby("household_id")["fan_energy"].median().to_dict()

    co = hist[(hist["cooling_energy"] > 0) & (hist["heating_energy"] == 0)]
    c_over: dict[int, float] = {}
    c_2s_ratio: dict[int, float] = {}
    for hid, g in co.groupby("household_id"):
        if len(g) >= 10:
            c = g["cooling_energy"].to_numpy(dtype=np.float64)
            f = g["fan_energy"].to_numpy(dtype=np.float64)
            c_over[int(hid)] = float(np.clip(np.median(f - np.minimum(c, 30.0)), 0.0, 3.0))
            c2 = c > 30.01
            if c2.sum() >= 5:
                c_2s_ratio[int(hid)] = float(np.clip(np.median(f[c2] / np.minimum(c[c2], 60.0)), 0.4, 1.0))

    ho = hist[(hist["heating_energy"] > 0) & (hist["cooling_energy"] == 0)]
    h_zero: dict[int, bool] = {}
    h_over: dict[int, float] = {}
    for hid, g in ho.groupby("household_id"):
        if len(g) >= 10:
            h = g["heating_energy"].to_numpy(dtype=np.float64)
            f = g["fan_energy"].to_numpy(dtype=np.float64)
            h_zero[int(hid)] = bool((f == 0).mean() > 0.70)
            h_over[int(hid)] = float(np.clip(np.median(f - np.minimum(h, 30.0)), -12.0, 3.0))

    return {
        "sched_off": sched_valid,
        "glob_off": glob_off,
        "c_over": c_over,
        "c_2s_ratio": c_2s_ratio,
        "h_zero": h_zero,
        "h_over": h_over,
    }


def _apply_physics_formula(
    eval_sub: pd.DataFrame,
    c_pred: np.ndarray,
    h_pred: np.ndarray,
    params: dict,
    smooth: bool = False,
) -> np.ndarray:
    """Apply zero-training physical blower equation using leak-free HH params and cool/heat values."""
    hids = eval_sub["household_id"].to_numpy()
    scheds = eval_sub["Schedule_clean"].to_numpy()

    base = np.array(
        [params["sched_off"].get((int(hh), sc), params["glob_off"].get(int(hh), 0.0)) for hh, sc in zip(hids, scheds)],
        dtype=np.float64,
    )
    c_ov = np.array([params["c_over"].get(int(hh), 0.75) for hh in hids], dtype=np.float64)
    c_2s = np.array([params["c_2s_ratio"].get(int(hh), 1.0) for hh in hids], dtype=np.float64)
    h_zero = np.array([params["h_zero"].get(int(hh), False) for hh in hids], dtype=bool)
    h_ov = np.array([params["h_over"].get(int(hh), 0.75) for hh in hids], dtype=np.float64)

    c_pos = np.maximum(c_pred, 0.0)
    h_pos = np.maximum(h_pred, 0.0)

    if not smooth:
        c_term = np.where(c_pos > 1.0, np.minimum(c_pos, 30.0) + c_ov, 0.0)
        h_term = np.where((h_pos > 1.0) & (~h_zero), np.maximum(0.0, np.minimum(h_pos, 30.0) + h_ov), 0.0)
    else:
        # Smooth overrun ramp without cliff discontinuity at 1.0 + 2-stage scaling when c > 30
        c_ramp = np.clip(c_pos / 5.0, 0.0, 1.0)
        c_base = np.where(
            c_pos > 30.0,
            np.minimum(30.0, np.maximum(np.minimum(c_pos, 30.0), c_pos * c_2s)),
            c_pos,
        )
        c_term = c_base + c_ov * c_ramp

        h_ramp = np.clip(h_pos / 5.0, 0.0, 1.0)
        h_term = np.where(
            ~h_zero,
            np.maximum(0.0, np.minimum(h_pos, 30.0) + h_ov * h_ramp),
            0.0,
        )

    return np.clip(np.maximum.reduce([base, c_term, h_term]), 0.0, 30.0)


def evaluate_coupling_benchmark(
    train: pd.DataFrame,
    d: pd.DataFrame,
    hh_df: pd.DataFrame,
    diag_dir: Path,
) -> dict:
    """Analysis D: Independent vs Coupled vs Leak-Free Physics Formula benchmark across View A & View C."""
    v2_oof = np.load(diag_dir / "v2_nodoy_reg_oof.npz")
    p1_oof = np.load(diag_dir / "p1_calib_core_col07_oof.npz")

    hh_meta = hh_df.set_index("household_id")[["control_mode", "heat_wiring", "cool_wiring", "region_label"]]

    def _run_view(view_name: str, idx_key: str, oof_key: str, hist_df: pd.DataFrame, full_df: pd.DataFrame) -> dict:
        idx = p1_oof[idx_key]
        assert np.array_equal(idx, v2_oof[idx_key]), f"{idx_key} mismatch"
        sub = train.loc[idx, ["household_id", "Schedule", "cooling_energy", "heating_energy", "fan_energy"]].copy()
        sub["Schedule_clean"] = sub["Schedule"].fillna("__MISSING__").astype(str)

        v2_arr = v2_oof[oof_key]
        p1_arr = p1_oof[oof_key]
        y_f = sub["fan_energy"].to_numpy(dtype=np.float64)
        y_c = sub["cooling_energy"].to_numpy(dtype=np.float64)
        y_h = sub["heating_energy"].to_numpy(dtype=np.float64)
        m = np.isfinite(y_f) & np.isfinite(y_c) & np.isfinite(y_h)

        sub_m = sub.loc[m].copy()
        yf = y_f[m]
        yc = y_c[m]
        yh = y_h[m]
        v2_f = v2_arr[m, 3]
        p1_c = p1_arr[m, 1]
        p1_h = p1_arr[m, 2]
        p1_f = p1_arr[m, 3]

        past_params = _fit_past_fan_params(hist_df)
        full_params = _fit_past_fan_params(full_df)

        phys_hard = _apply_physics_formula(sub_m, p1_c, p1_h, past_params, smooth=False)
        phys_smooth = _apply_physics_formula(sub_m, p1_c, p1_h, past_params, smooth=True)
        oracle_past = _apply_physics_formula(sub_m, yc, yh, past_params, smooth=True)
        oracle_full = _apply_physics_formula(sub_m, yc, yh, full_params, smooth=True)

        blend_curve = {}
        best_w, best_mae = 0.0, float("inf")
        for w in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
            b = w * phys_smooth + (1.0 - w) * p1_f
            mae = float(np.abs(yf - b).mean())
            blend_curve[f"{w:.1f}"] = mae
            if mae < best_mae:
                best_mae = mae
                best_w = w

        blend_05 = 0.5 * phys_smooth + 0.5 * p1_f
        blend_best = best_w * phys_smooth + (1.0 - best_w) * p1_f

        sub_m["y_f"] = yf
        sub_m["v2_f"] = v2_f
        sub_m["p1_f"] = p1_f
        sub_m["phys_hard"] = phys_hard
        sub_m["phys_smooth"] = phys_smooth
        sub_m["blend_05"] = blend_05
        sub_m["oracle_past"] = oracle_past
        sub_m["oracle_full"] = oracle_full
        sub_m = sub_m.join(hh_meta, on="household_id")

        overall = {
            "n_rows": int(len(sub_m)),
            "v2_independent": float(np.abs(yf - v2_f).mean()),
            "p1_coupled_gbdt": float(np.abs(yf - p1_f).mean()),
            "physics_hard_p1ch": float(np.abs(yf - phys_hard).mean()),
            "physics_smooth_p1ch": float(np.abs(yf - phys_smooth).mean()),
            "blend_50_50": float(np.abs(yf - blend_05).mean()),
            "best_blend_w": float(best_w),
            "best_blend_mae": float(best_mae),
            "oracle_past_params_true_ch": float(np.abs(yf - oracle_past).mean()),
            "oracle_full_params_true_ch": float(np.abs(yf - oracle_full).mean()),
            "blend_curve": blend_curve,
        }

        breakdowns = {}
        for col, order in [
            ("control_mode", MODE_ORDER),
            ("heat_wiring", HEAT_WIRE_ORDER),
            ("region_label", [f"R{i}" for i in range(1, 9)]),
        ]:
            grp_dict = {}
            for k, g in sub_m.groupby(col, sort=False):
                grp_dict[k] = {
                    "n": int(len(g)),
                    "n_hh": int(g["household_id"].nunique()),
                    "v2": float(np.abs(g["y_f"] - g["v2_f"]).mean()),
                    "p1": float(np.abs(g["y_f"] - g["p1_f"]).mean()),
                    "phys_smooth": float(np.abs(g["y_f"] - g["phys_smooth"]).mean()),
                    "blend_05": float(np.abs(g["y_f"] - g["blend_05"]).mean()),
                    "oracle_full": float(np.abs(g["y_f"] - g["oracle_full"]).mean()),
                }
            ordered = {k: grp_dict[k] for k in order if k in grp_dict}
            breakdowns[col] = ordered

        # Per-household winners check
        hh_p1 = (sub_m["y_f"] - sub_m["p1_f"]).abs().groupby(sub_m["household_id"]).mean()
        hh_phys = (sub_m["y_f"] - sub_m["phys_smooth"]).abs().groupby(sub_m["household_id"]).mean()
        hh_blend = (sub_m["y_f"] - sub_m["blend_05"]).abs().groupby(sub_m["household_id"]).mean()
        overall["hh_phys_beats_p1_count"] = int((hh_phys < hh_p1).sum())
        overall["hh_blend05_beats_p1_count"] = int((hh_blend < hh_p1).sum())
        overall["n_hh"] = int(len(hh_p1))
        return {"overall": overall, "breakdowns": breakdowns, "eval_df": sub_m}

    va_res = _run_view("View A", "va_idx", "va_oof", d[~d["is_q1"]], d)
    vc_res = _run_view("View C", "vc_idx", "vc_oof", d[d["month"] < 9], d)

    # Fixed common blend weight across both views
    common_best_w, common_sum = 0.0, float("inf")
    for w_str in va_res["overall"]["blend_curve"]:
        avg = 0.5 * (va_res["overall"]["blend_curve"][w_str] + vc_res["overall"]["blend_curve"][w_str])
        if avg < common_sum:
            common_sum = avg
            common_best_w = float(w_str)

    return {
        "view_a": va_res,
        "view_c": vc_res,
        "common_best_w": common_best_w,
    }


def plot_07_fan_physics(d: pd.DataFrame, global_stats: dict, fig_dir: Path) -> None:
    """Figure 07: Physical meaning, discrete min-runtime modes, and cool/heat coupling."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))
    fig.subplots_adjust(hspace=0.34, wspace=0.25)

    # (A) OFF-state positive fan_energy discrete distribution
    ax = axes[0, 0]
    top_pos = global_stats["regimes"]["off"]["top_pos_values"]
    keys = sorted(top_pos.keys(), key=lambda x: top_pos[x], reverse=True)[:9]
    vals_k = [float(k) for k in keys]
    counts_k = [top_pos[k] / 1000.0 for k in keys]
    pos_total = sum(top_pos.values())
    colors = ["#e74c3c" if v == 30.0 else "#f39c12" for v in vals_k]
    bars = ax.bar([f"{v:g}" for v in vals_k], counts_k, color=colors, edgecolor="#2c3e50", linewidth=0.7)
    ax.set_ylim(0, max(counts_k) * 1.25)
    for bar, v, cnt in zip(bars, vals_k, counts_k):
        pct = 100.0 * (cnt * 1000.0) / max(1, (d[(d["cooling_energy"] == 0) & (d["heating_energy"] == 0)]["fan_energy"] > 0).sum())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.5,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_title("(A) 冷暖皆關 (cool=heat=0) 時風扇正值的離散分布", loc="left")
    ax.set_xlabel("風扇運轉分鐘數 fan_energy（每 30 分鐘窗格內）")
    ax.set_ylabel("筆數（千筆，限 fan > 0）")
    ax.text(
        0.97,
        0.93,
        "ecobee 每小時最小運轉設定 ÷ 2\n• 5.0m = 10 min/hr\n• 7.5m = 15 min/hr\n• 15.0m = 30 min/hr\n• 30.0m = Fan=ON 常開",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fef9e7", "edgecolor": "#f39c12", "alpha": 0.92},
    )

    # (B) cooling_energy vs fan_energy 2D log density
    ax = axes[0, 1]
    co = d[(d["cooling_energy"] > 0) & (d["heating_energy"] == 0)]
    h2d = ax.hist2d(co["cooling_energy"], co["fan_energy"], bins=[60, 30], range=[[0, 60], [0, 30]], cmap="YlGnBu", norm=matplotlib.colors.LogNorm())
    fig.colorbar(h2d[3], ax=ax, label="樣本數 (log)", shrink=0.88)
    x_line = np.linspace(0, 30, 100)
    ax.plot(x_line, x_line, color="#2c3e50", linestyle="--", linewidth=1.3, label="y = x (1:1)")
    ax.plot(x_line, np.minimum(x_line + 0.75, 30), color="#e74c3c", linewidth=1.6, label="y = min(x+0.75, 30) 散熱延時")
    ax.plot([30, 60], [30, 30], color="#c0392b", linestyle=":", linewidth=1.8, label="兩段冷氣 (cool>30, fan<=30)")
    ax.set_title("(B) 冷氣啟動時 (cool>0, heat=0) fan vs cool", loc="left")
    ax.set_xlabel("cooling_energy（兩段累加，上限 60 分鐘）")
    ax.set_ylabel("fan_energy（單鼓風機上限 30 分鐘）")
    ax.legend(loc="lower right", framealpha=0.92)
    r_co = global_stats["regimes"]["cool_only"]
    ax.text(
        0.03,
        0.95,
        f"P(fan=0) = {100*r_co['p_fan_zero']:.2f}%\nP(fan>=min(c,30)) = {100*(1-r_co['p_fan_lt_min30']):.1f}%\n中位差 = +{r_co['median_diff_fan_min30']:.2f}m",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9},
    )

    # (C) heating_energy vs fan_energy 2D log density
    ax = axes[1, 0]
    ho = d[(d["heating_energy"] > 0) & (d["cooling_energy"] == 0)]
    h2d_h = ax.hist2d(ho["heating_energy"], ho["fan_energy"], bins=[60, 30], range=[[0, 60], [0, 30]], cmap="OrRd", norm=matplotlib.colors.LogNorm())
    fig.colorbar(h2d_h[3], ax=ax, label="樣本數 (log)", shrink=0.88)
    ax.plot(x_line, x_line, color="#2c3e50", linestyle="--", linewidth=1.3, label="y = x (1:1)")
    ax.plot(x_line, np.minimum(x_line + 0.75, 30), color="#8e44ad", linewidth=1.6, label="y = min(x+0.75, 30) 強制熱風")
    ax.axhline(0.3, color="#16a085", linestyle="-.", linewidth=1.6, label="fan = 0 分支（鍋爐/獨立）")
    ax.set_title("(C) 暖氣啟動時 (heat>0, cool=0) 三大硬體分支", loc="left")
    ax.set_xlabel("heating_energy（兩段累加，上限 60 分鐘）")
    ax.set_ylabel("fan_energy（單鼓風機上限 30 分鐘）")
    ax.legend(loc="upper right", framealpha=0.92)
    r_ho = global_stats["regimes"]["heat_only"]
    ax.text(
        0.97,
        0.10,
        f"三大分支：\n1. fan>=heat: {100*(1-r_ho['p_fan_lt_min30']):.1f}%\n2. 延遲/兩段 fan<heat: {100*(r_ho['p_fan_lt_min30']-r_ho['p_fan_zero']):.1f}%\n3. fan=0 (鍋爐等): {100*r_ho['p_fan_zero']:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92},
    )

    # (D) Stacked physical relationship breakdown across regimes
    ax = axes[1, 1]
    reg_labels = ["冷氣啟動\n(cool>0, 29.8%)", "暖氣啟動\n(heat>0, 4.8%)", "冷暖皆關\n(off, 65.4%)"]
    r_off = global_stats["regimes"]["off"]
    seg_zero = [r_co["p_fan_zero"] * 100, r_ho["p_fan_zero"] * 100, r_off["p_fan_zero"] * 100]
    seg_lt = [
        (r_co["p_fan_lt_min30"] - r_co["p_fan_zero"]) * 100,
        (r_ho["p_fan_lt_min30"] - r_ho["p_fan_zero"]) * 100,
        0.0,
    ]
    seg_eq = [r_co["p_fan_eq_min30"] * 100, r_ho["p_fan_eq_min30"] * 100, 0.0]
    seg_gt = [
        r_co["p_fan_gt_min30"] * 100,
        r_ho["p_fan_gt_min30"] * 100,
        r_off["p_fan_mid_0_30"] * 100,
    ]
    seg_30 = [0.0, 0.0, r_off["p_fan_30"] * 100]

    # For cool_only / heat_only separate out eq vs gt clean (sum to 100%)
    x = np.arange(3)
    w = 0.52
    b1 = np.array(seg_zero)
    b2 = np.array(seg_lt)
    b3 = np.array(seg_eq)
    b4 = np.array(seg_gt)
    b5 = np.array(seg_30)
    ax.bar(x, b1, w, label="fan = 0（純關機 / 鍋爐無風）", color="#95a5a6")
    ax.bar(x, b2, w, bottom=b1, label="0 < fan < min(x,30)（預熱延遲 / 兩段）", color="#e67e22")
    ax.bar(x, b3, w, bottom=b1 + b2, label="fan ≈ min(x,30)（1:1 完全同步）", color="#3498db")
    ax.bar(x, b4, w, bottom=b1 + b2 + b3, label="fan > min(x,30) 或 0<fan<30 循環", color="#1abc9c")
    ax.bar(x, b5, w, bottom=b1 + b2 + b3 + b4, label="OFF 且 fan = 30m 常開", color="#e74c3c")

    for i in range(3):
        parts = [(b1[i], 0), (b2[i], b1[i]), (b3[i], b1[i] + b2[i]), (b4[i], b1[i] + b2[i] + b3[i]), (b5[i], b1[i] + b2[i] + b3[i] + b4[i])]
        for val, bot in parts:
            if val >= 6.0:
                ax.text(i, bot + val / 2, f"{val:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylim(0, 122)
    ax.set_ylabel("該狀態下樣本佔比 (%)")
    ax.set_title("(D) 三種 HVAC 狀態下的風扇耦合機制組成", loc="left")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    fig.suptitle("風扇耗能（fan_energy）物理定義與冷氣／暖氣耦合規律總覽", y=0.98)
    _save_fig(fig, fig_dir, "07_fan_physics_and_cool_heat_coupling.png")


def plot_08_archetypes_and_regions(
    hh_df: pd.DataFrame,
    ward_z: np.ndarray,
    reg_indep: dict,
    fig_dir: Path,
) -> None:
    """Figure 08: 200-household fan archetypes, Ward heatmap, hardware counts, and Region x Mode test."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4))
    fig.subplots_adjust(hspace=0.35, wspace=0.28)

    # (A) 2D PCA in Household Fan-Fingerprint Space
    ax = axes[0, 0]
    for mode in MODE_ORDER:
        sub = hh_df[hh_df["control_mode"] == mode]
        ax.scatter(
            sub["fan_pca1"],
            sub["fan_pca2"],
            s=42,
            alpha=0.82,
            color=MODE_COLORS[mode],
            edgecolors="white",
            linewidth=0.4,
            label=f"{MODE_SHORT[mode]} ({len(sub)})",
            zorder=3,
        )
    furnace = hh_df[hh_df["heat_wiring"] == "鍋爐/獨立溫控 (heat時fan=0)"]
    ax.scatter(
        furnace["fan_pca1"],
        furnace["fan_pca2"],
        marker="*",
        s=155,
        color="#2c3e50",
        label=f"鍋爐/獨立暖風 fan=0 ({len(furnace)})",
        zorder=5,
    )
    twostage = hh_df[(hh_df["has_cool_2stage"] == 1) | (hh_df["has_heat_2stage"] == 1)]
    ax.scatter(
        twostage["fan_pca1"],
        twostage["fan_pca2"],
        marker="^",
        s=75,
        facecolors="none",
        edgecolors="#111111",
        linewidth=1.3,
        label=f"兩段冷暖載 max>30 ({len(twostage)})",
        zorder=4,
    )
    ax.set_title("(A) 200 戶風扇硬體與控制特徵空間 (2D PCA)", loc="left")
    ax.set_xlabel("PC1（低負荷自動 ← → 常開 / 高基底運轉）")
    ax.set_ylabel("PC2（穩定策略 ← → Schedule 排程切換 / 異質耦合）")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92, ncol=1)

    # (B) Ward-sorted Standardized Fingerprint Heatmap
    ax = axes[0, 1]
    z = ward_z
    feat_names = [
        "OFF均值",
        "OFF為0率",
        "OFF為30率",
        "OFF中位數",
        "排程跨度",
        "冷氣延時",
        "兩段冷氣",
        "兩段暖氣",
        "暖氣零風率",
    ]
    sort_idx = hh_df.sort_values(["control_mode", "ward_order"]).index.to_numpy()
    z_sorted = np.clip(z[sort_idx], -2.2, 3.0)
    im = ax.imshow(z_sorted, aspect="auto", cmap="RdBu_r", vmin=-2.0, vmax=2.5, interpolation="nearest")
    fig.colorbar(im, ax=ax, label="標準化指紋 Z 值", shrink=0.88)
    ax.set_xticks(np.arange(len(feat_names)))
    ax.set_xticklabels(feat_names, rotation=30, ha="right", fontsize=8.0)
    ax.set_ylabel("200 戶（依控制模式 + Ward 階層排序）")
    ax.set_title("(B) 200 戶風扇指紋熱圖：清晰離散設備/設定分層", loc="left")

    # Add horizontal dividers & mode labels on right edge of heatmap
    modes_sorted = hh_df.iloc[sort_idx]["control_mode"].to_numpy()
    cum = 0
    for mode in MODE_ORDER:
        cnt = int((modes_sorted == mode).sum())
        if cnt > 0:
            mid = cum + cnt / 2.0
            ax.axhline(cum - 0.5, color="#111111", linewidth=0.9, alpha=0.65)
            ax.text(
                len(feat_names) - 0.35,
                mid,
                f"{MODE_SHORT[mode]} ({cnt})",
                va="center",
                ha="right",
                fontsize=7.6,
                fontweight="bold",
                color="#111111",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
            )
            cum += cnt

    # (C) Stacked Horizontal Bars: Control Modes split by Has-Q1 vs No-Q1 + Heat Wiring
    ax = axes[1, 0]
    labels = [MODE_SHORT[m] for m in MODE_ORDER] + ["—", "暖氣同步", "鍋爐fan=0", "暖氣延遲", "無暖氣觀測"]
    q1_cnts, noq1_cnts = [], []
    for m in MODE_ORDER:
        sub = hh_df[hh_df["control_mode"] == m]
        q1_cnts.append(int((sub["has_q1"] == 1).sum()))
        noq1_cnts.append(int((sub["has_q1"] == 0).sum()))
    q1_cnts.append(0)
    noq1_cnts.append(0)
    for hw in HEAT_WIRE_ORDER:
        sub = hh_df[hh_df["heat_wiring"] == hw]
        q1_cnts.append(int((sub["has_q1"] == 1).sum()))
        noq1_cnts.append(int((sub["has_q1"] == 0).sum()))

    y = np.arange(len(labels))
    ax.barh(y, q1_cnts, color="#2980b9", label="有 Q1 冬季資料 (66 戶)")
    ax.barh(y, noq1_cnts, left=q1_cnts, color="#e67e22", alpha=0.88, label="無 Q1 冬季資料 (134 戶)")
    for yi, a, b in zip(y, q1_cnts, noq1_cnts):
        tot = a + b
        if tot > 0:
            ax.text(tot + 1.5, yi, f"{tot} 戶 ({a}/{b})", va="center", ha="left", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 180)
    ax.axhline(5.0, color="#7f8c8d", linestyle="--", linewidth=0.9)
    ax.set_xlabel("住戶數（有 Q1 / 無 Q1）")
    ax.set_title("(C) 200 戶控制模式與暖氣耦合硬體覆蓋（注意無Q1暖氣觀測缺口）", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.55), framealpha=0.92)

    # (D) Region R1-R8 x Control Mode stacked proportion + Chi-squared test
    ax = axes[1, 1]
    ct = pd.DataFrame(reg_indep["contingency"]).reindex(
        index=[f"R{i}" for i in range(1, 9)], columns=MODE_ORDER, fill_value=0
    )
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    x = np.arange(8)
    bottom = np.zeros(8)
    for m in MODE_ORDER:
        vals = ct_pct[m].to_numpy(dtype=np.float64)
        ax.bar(x, vals, width=0.62, bottom=bottom, color=MODE_COLORS[m], label=MODE_SHORT[m])
        for xi, v, bot in zip(x, vals, bottom):
            if v >= 10.0:
                ax.text(xi, bot + v / 2.0, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
        bottom += vals
    r_tot = ct.sum(axis=1).to_numpy(dtype=int)
    ax.set_xticks(x)
    ax.set_xticklabels([f"R{i}\n({n}戶)" for i, n in zip(range(1, 9), r_tot)])
    ax.set_ylim(0, 126)
    ax.set_ylabel("該氣候區內控制模式佔比 (%)")
    ax.set_title(
        f"(D) 氣候區 (R1–R8) × 風扇控制模式（χ²={reg_indep['chi2']:.1f}, p={reg_indep['p_value']:.3f}, V={reg_indep['cramers_v']:.3f}）",
        loc="left",
    )
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.92)

    fig.suptitle("200 戶風扇控制型態（M1–M5）、暖氣硬體分支與氣候區獨立性檢定", y=0.98)
    _save_fig(fig, fig_dir, "08_household_fan_archetypes_clustering.png")


def plot_09_hypothesis_and_formulas(
    d: pd.DataFrame,
    hh_df: pd.DataFrame,
    hyp: dict,
    fig_dir: Path,
) -> None:
    """Figure 09: Testing the Setpoint/Schedule formula hypothesis & Q2-Q3 -> Q1 transferability."""
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2))
    fig.subplots_adjust(hspace=0.36, wspace=0.25)

    # (A) Within-household OFF explanatory power: |corr| vs Eta^2
    ax = axes[0, 0]
    drv = hyp["driver_df"]
    cols = [
        ("eta2_schedule", "Schedule\n排程(Eta²)"),
        ("eta2_both_sp", "冷暖Setpoint\n組合(Eta²)"),
        ("abs_c_out", "|corr|\n室外溫"),
        ("abs_c_csp", "|corr|\n冷氣設定"),
        ("abs_c_hsp", "|corr|\n暖氣設定"),
        ("abs_c_in", "|corr|\n室內溫"),
        ("abs_c_hum", "|corr|\n室外濕度"),
        ("abs_c_hour", "|corr|\n小時(UTC)"),
    ]
    data_box = [drv[c].dropna().to_numpy(dtype=np.float64) for c, _ in cols]
    bp = ax.boxplot(
        data_box,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#c0392b", "linewidth": 2.0},
    )
    box_colors = ["#9b59b6", "#3498db", "#95a5a6", "#95a5a6", "#95a5a6", "#95a5a6", "#bdc3c7", "#bdc3c7"]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for i, arr in enumerate(data_box, start=1):
        med = float(np.median(arr))
        p90 = float(np.quantile(arr, 0.90))
        q25, q75 = float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))
        whisker_top = min(float(arr.max()), q75 + 1.5 * (q75 - q25))
        ax.text(
            i,
            whisker_top + 0.025,
            f"中位 {med:.2f}\n(P90 {p90:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    ax.set_xticks(np.arange(1, len(cols) + 1))
    ax.set_xticklabels([lbl for _, lbl in cols], fontsize=7.9)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("單戶內關機時風扇解釋力 (|corr| 或 Eta²)")
    ax.set_title(f"(A) 關機期間風扇究竟跟誰跑？（n={len(drv)} 戶變動風扇住戶）", loc="left")

    # (B) Schedule-driven households median OFF fan heatmap
    ax = axes[0, 1]
    sched_hhs = hyp["schedule_driven_households"]
    sched_cols = ["Home", "Away", "Sleep", "Custom"]
    mat_vals = np.full((len(sched_hhs), 4), np.nan)
    y_lbls = []
    for i, rec in enumerate(sched_hhs):
        y_lbls.append(f"HH {rec['household_id']}")
        for j, k in enumerate(["Home_med", "Away_med", "Sleep_med", "Custom_med"]):
            mat_vals[i, j] = rec[k]
    masked = np.ma.masked_invalid(mat_vals)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#ecf0f1")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=30)
    fig.colorbar(im, ax=ax, label="關機時風扇中位數 (分鐘)", shrink=0.88)
    for i in range(mat_vals.shape[0]):
        for j in range(mat_vals.shape[1]):
            v = mat_vals[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:g}", ha="center", va="center", color="white" if v >= 18 else "#111111", fontsize=8.2, fontweight="bold")
            else:
                ax.text(j, i, "—", ha="center", va="center", color="#7f8c8d", fontsize=8.0)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["Home", "Away", "Sleep", "Custom"])
    ax.set_yticks(np.arange(len(y_lbls)))
    ax.set_yticklabels(y_lbls, fontsize=8.2)
    ax.set_title(f"(B) {len(sched_hhs)} 戶「排程切換型 (M4)」關機風扇中位數切換表", loc="left")

    # (C) Cross-season stability: Q2-Q3 off_fan_mean vs Q1 off_fan_mean (66 Q1 hh)
    ax = axes[1, 0]
    cross = hyp["cross_season_df"]
    x = cross["off_fan_mean_q23"].to_numpy(dtype=np.float64)
    y = cross["off_fan_mean_q1"].to_numpy(dtype=np.float64)
    mode_map = hh_df.set_index("household_id")["control_mode"].to_dict()
    c_dots = [MODE_COLORS[mode_map[int(hh)]] for hh in cross["household_id"]]
    ax.scatter(x, y, c=c_dots, s=55, alpha=0.88, edgecolors="#2c3e50", linewidth=0.5)
    ax.plot([0, 31], [0, 31], linestyle="--", color="#34495e", linewidth=1.2, label="y = x 跨季完全不變線")
    # Annotate key examples & seasonal shift outliers with non-overlapping offsets
    ann_offsets = {
        149: (-3.8, -2.5),
        80: (0.8, -2.2),
        105: (-4.6, 2.0),
        26: (1.8, -2.0),
        176: (-3.8, -2.0),
        3: (1.2, 2.2),
        179: (1.5, -1.8),
        82: (1.0, 2.6),
        68: (-0.5, 2.6),
    }
    for hid, (dx, dy) in ann_offsets.items():
        r = cross[cross["household_id"] == hid]
        if len(r):
            rx, ry = float(r["off_fan_mean_q23"].iloc[0]), float(r["off_fan_mean_q1"].iloc[0])
            ax.annotate(
                f"HH {hid}",
                xy=(rx, ry),
                xytext=(np.clip(rx + dx, 0.2, 27.5), np.clip(ry + dy, 0.5, 31.0)),
                fontsize=7.6,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.7},
            )
    st = hyp["cross_season_stability"]["off_fan_mean"]
    ax.set_xlim(-1, 32)
    ax.set_ylim(-1, 33)
    ax.set_xlabel("Q2–Q3 關機風扇均值 (分鐘，模擬已知歷史)")
    ax.set_ylabel("Q1 冬季關機風扇均值 (分鐘)")
    ax.set_title(f"(C) 跨季指紋穩定度 (66 戶): r={st['pearson']:.3f}, ρ={st['spearman']:.3f}", loc="left")
    ax.legend(loc="upper left", framealpha=0.92)
    ax.text(
        0.97,
        0.05,
        f"跨季模式完全一致率: {100*hyp['cross_season_mode_exact_match_rate']:.1f}%\n(HH 105/176 等屬手動調改季節設定)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fef9e7", "edgecolor": "#f39c12"},
    )

    # (D) 4 Representative Household Exact Physics Scatter
    ax = axes[1, 1]
    # Pick a representative M3 Min-Runtime household cleanly from data
    m3_cands = hh_df[(hh_df["control_mode"] == "M3: 定時循環型 (Min-Runtime)") & (hh_df["n_cool"] >= 500)]
    m3_hh = int(m3_cands.sort_values("off_fan_med").iloc[len(m3_cands) // 2]["household_id"])
    reps = [
        (39, "cool", "HH 39: 兩段冷氣 (cool<=60, fan<=30)", "#2980b9", "o"),
        (107, "heat", "HH 107: 鍋爐/獨立 (heat>0 時 fan=0)", "#e67e22", "s"),
        (m3_hh, "cool", f"HH {m3_hh}: 定時循環 max(基底, cool+0.75)", "#16a085", "^"),
        (149, "heat", "HH 149: 常開型 (off=30m, 兩段+延時)", "#c0392b", "D"),
    ]
    rng = np.random.default_rng(42)
    for hid, kind, lbl, col, mk in reps:
        sub = d[d["household_id"] == hid]
        if kind == "cool":
            g = sub[(sub["cooling_energy"] > 0) & (sub["heating_energy"] == 0)]
            xv = g["cooling_energy"].to_numpy(dtype=np.float64)
        else:
            g = sub[(sub["heating_energy"] > 0) & (sub["cooling_energy"] == 0)]
            xv = g["heating_energy"].to_numpy(dtype=np.float64)
        yv = g["fan_energy"].to_numpy(dtype=np.float64)
        if len(xv) > 450:
            take = rng.choice(len(xv), size=450, replace=False)
            xv, yv = xv[take], yv[take]
        ax.scatter(xv, yv + rng.uniform(-0.18, 0.18, size=len(yv)), s=14, alpha=0.45, color=col, marker=mk, label=lbl)
    xl = np.linspace(0, 60, 200)
    ax.plot(xl, np.minimum(xl + 0.75, 30.0), color="#111111", linestyle="--", linewidth=1.2, label="基準線 min(x+0.75, 30)")
    ax.set_xlim(-1, 62)
    ax.set_ylim(-1.5, 36.5)
    ax.set_xlabel("cooling_energy 或 heating_energy (分鐘)")
    ax.set_ylabel("fan_energy (分鐘)")
    ax.set_title("(D) 4 戶代表性住戶公式實證（同一公式因設備而分岔）", loc="left")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92, markerscale=1.4)

    fig.suptitle("「住戶專屬風扇公式」假設檢定：Schedule／設備主導且大多數跨季可遷移", y=0.98)
    _save_fig(fig, fig_dir, "09_fan_schedule_and_setpoint_hypothesis.png")


def plot_10_coupling_benchmark(bench: dict, fig_dir: Path) -> None:
    """Figure 10: Independent vs Coupled GBDT vs Leak-Free Physics Formula benchmark."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.2))
    fig.subplots_adjust(hspace=0.35, wspace=0.25)

    methods = [
        ("v2_independent", "獨立模型\n(v2_nodoy)", "#7f8c8d"),
        ("p1_coupled_gbdt", "二階段耦合\n(P1 GBDT)", "#2980b9"),
        ("physics_hard_p1ch", "純物理(硬)\n+過去參數", "#16a085"),
        ("physics_smooth_p1ch", "純物理(平滑)\n+過去參數", "#27ae60"),
        ("blend_50_50", "50/50 融合\n(P1+物理平滑)", "#8e44ad"),
        ("oracle_full_params_true_ch", "物理上界 Oracle\n(真實冷暖)", "#e67e22"),
    ]

    # (A) View A Overall
    ax = axes[0, 0]
    va = bench["view_a"]["overall"]
    vals_a = [va[k] for k, _, _ in methods]
    bars = ax.bar([lbl for _, lbl, _ in methods], vals_a, color=[c for _, _, c in methods], width=0.58)
    ax.set_ylim(0, max(vals_a) * 1.28)
    for b, v in zip(bars, vals_a):
        delta = v - va["p1_coupled_gbdt"]
        d_txt = "" if abs(delta) < 1e-6 else f"\n({delta:+.3f})"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}{d_txt}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_ylabel("View A (Q1 66 戶) fan_energy MAE")
    d_hard = va["physics_hard_p1ch"] - va["p1_coupled_gbdt"]
    ax.set_title(f"(A) View A 冬季跨戶：零訓練純物理公式勝出 P1 GBDT ({d_hard:+.3f}!)", loc="left")
    ax.tick_params(axis="x", labelsize=7.9)

    # (B) View C Overall + Blend weight curve inset/note
    ax = axes[0, 1]
    vc = bench["view_c"]["overall"]
    vals_c = [vc[k] for k, _, _ in methods]
    bars = ax.bar([lbl for _, lbl, _ in methods], vals_c, color=[c for _, _, c in methods], width=0.58)
    ax.set_ylim(0, max(vals_c) * 1.28)
    for b, v in zip(bars, vals_c):
        delta = v - vc["p1_coupled_gbdt"]
        d_txt = "" if abs(delta) < 1e-6 else f"\n({delta:+.3f})"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.3f}{d_txt}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_ylabel("View C (9 月 200 戶) fan_energy MAE")
    best_c_w = vc["best_blend_w"]
    ax.set_title(f"(B) View C 9月跨時比較：融合(w={best_c_w:.1f})降至 {vc['best_blend_mae']:.3f}，Oracle 僅 {vc['oracle_full_params_true_ch']:.3f}", loc="left")
    ax.tick_params(axis="x", labelsize=7.9)

    # (C) View A Breakdown by Fan Control Mode (M1-M5)
    ax = axes[1, 0]
    bd_m = bench["view_a"]["breakdowns"]["control_mode"]
    m_keys = [m for m in MODE_ORDER if m in bd_m]
    x = np.arange(len(m_keys))
    bw = 0.20
    sub_methods = [
        ("v2", "獨立 v2", "#7f8c8d"),
        ("p1", "耦合 P1", "#2980b9"),
        ("phys_smooth", "物理平滑", "#27ae60"),
        ("oracle_full", "物理Oracle", "#e67e22"),
    ]
    max_y = 0.0
    for idx_m, (mk, mlbl, mcol) in enumerate(sub_methods):
        ys = [bd_m[k][mk] for k in m_keys]
        max_y = max(max_y, max(ys))
        off = (idx_m - 1.5) * bw
        bars = ax.bar(x + off, ys, width=bw, color=mcol, label=mlbl)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{MODE_SHORT[k]}\n({bd_m[k]['n_hh']}戶)" for k in m_keys], fontsize=8.0)
    ax.set_ylim(0, max_y * 1.28)
    ax.set_ylabel("View A fan_energy MAE")
    ax.set_title("(C) 依「風扇控制模式」拆解：物理公式大幅降低 M1/M2/M5 誤差", loc="left")
    ax.legend(loc="upper left", ncol=2, framealpha=0.92)

    # (D) View A Breakdown by Heating Wiring
    ax = axes[1, 1]
    bd_h = bench["view_a"]["breakdowns"]["heat_wiring"]
    h_keys = [k for k in HEAT_WIRE_ORDER if k in bd_h]
    x = np.arange(len(h_keys))
    max_y = 0.0
    for idx_m, (mk, mlbl, mcol) in enumerate(sub_methods):
        ys = [bd_h[k][mk] for k in h_keys]
        max_y = max(max_y, max(ys))
        off = (idx_m - 1.5) * bw
        bars = ax.bar(x + off, ys, width=bw, color=mcol, label=mlbl)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{HEAT_WIRE_SHORT[k]}\n({bd_h[k]['n_hh']}戶)" for k in h_keys], fontsize=8.0)
    ax.set_ylim(0, max_y * 1.28)
    ax.set_ylabel("View A fan_energy MAE")
    ax.set_title("(D) 依「暖氣耦合硬體」拆解：延遲/鍋爐戶無法直接套簡單加性公式", loc="left")
    ax.legend(loc="upper right", ncol=2, framealpha=0.92)

    fig.suptitle("冷暖風是否該「獨立預測」？View A 與 View C 定量比較基準", y=0.98)
    _save_fig(fig, fig_dir, "10_independent_vs_coupled_and_physics_benchmark.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diag-dir", type=Path, default=DEFAULT_DIAG_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    setup_style()

    print("Loading train.csv and test.csv...", flush=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)

    # Observability stats on full train (clean target mask, preserving all 200 households)
    d = train.dropna(subset=["cooling_energy", "heating_energy", "fan_energy", "indoor_temperature"]).copy()
    ts = pd.to_datetime(d["timestamp"], utc=True)
    d["month"] = ts.dt.month
    d["hour"] = ts.dt.hour + ts.dt.minute / 60.0
    d["is_q1"] = d["month"] <= 3
    d["Schedule_clean"] = d["Schedule"].fillna("__MISSING__").astype(str)

    # Also check missing schedule rate in test
    test_sched_na = int(test["Schedule"].isna().sum())
    train_sched_na = int(train["Schedule"].isna().sum())

    print("Running Analysis A (Global Physics)...", flush=True)
    global_stats = analyze_global_physics(d)

    print("Running Analysis B (200-Household Fingerprints & Clustering)...", flush=True)
    hh_df, ward_z = build_household_fingerprints(d, region_map, compute_embedding=True)
    reg_indep = analyze_region_independence(hh_df)

    # Observability breakdown for Has Q1 vs No Q1
    obs_summary = {}
    for has_q1_flag, lbl in [(1, "has_q1_66"), (0, "no_q1_134")]:
        sub = hh_df[hh_df["has_q1"] == has_q1_flag]
        obs_summary[lbl] = {
            "n_hh": int(len(sub)),
            "n_off_ge50": int((sub["n_off"] >= 50).sum()),
            "n_cool_ge20": int((sub["n_cool"] >= 20).sum()),
            "n_heat_ge20": int((sub["n_heat"] >= 20).sum()),
            "mode_counts": sub["control_mode"].value_counts().to_dict(),
            "heat_wiring_counts": sub["heat_wiring"].value_counts().to_dict(),
            "cool_wiring_counts": sub["cool_wiring"].value_counts().to_dict(),
        }

    print("Running Analysis C (Setpoint/Schedule Hypothesis & Stability)...", flush=True)
    hyp = analyze_hypothesis_and_stability(d, hh_df)

    print("Running Analysis D (Independent vs Coupled vs Physics Formula Benchmark)...", flush=True)
    bench = evaluate_coupling_benchmark(train, d, hh_df, args.diag_dir)

    print("Generating 4 figures...", flush=True)
    plot_07_fan_physics(d, global_stats, args.fig_dir)
    plot_08_archetypes_and_regions(hh_df, ward_z, reg_indep, args.fig_dir)
    plot_09_hypothesis_and_formulas(d, hh_df, hyp, args.fig_dir)
    plot_10_coupling_benchmark(bench, args.fig_dir)

    # Save JSON summary (excluding large DataFrames)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "data_counts": {
            "train_rows": int(len(train)),
            "valid_rows": int(len(d)),
            "test_rows": int(len(test)),
            "train_schedule_na": train_sched_na,
            "test_schedule_na": test_sched_na,
        },
        "global_physics": global_stats,
        "mode_counts_all200": hh_df["control_mode"].value_counts().reindex(MODE_ORDER, fill_value=0).to_dict(),
        "cool_wiring_counts_all200": hh_df["cool_wiring"].value_counts().reindex(COOL_WIRE_ORDER, fill_value=0).to_dict(),
        "heat_wiring_counts_all200": hh_df["heat_wiring"].value_counts().reindex(HEAT_WIRE_ORDER, fill_value=0).to_dict(),
        "observability_by_q1": obs_summary,
        "region_independence": reg_indep,
        "hypothesis_and_stability": {
            "n_variable_off_hh": hyp["n_variable_off_hh"],
            "driver_summary": hyp["driver_summary"],
            "schedule_driven_households": hyp["schedule_driven_households"],
            "cross_season_stability": hyp["cross_season_stability"],
            "cross_season_mode_exact_match_rate": hyp["cross_season_mode_exact_match_rate"],
            "top_seasonal_shift_hh": hyp["top_seasonal_shift_hh"],
        },
        "coupling_benchmark": {
            "view_a_overall": bench["view_a"]["overall"],
            "view_c_overall": bench["view_c"]["overall"],
            "view_a_breakdowns": bench["view_a"]["breakdowns"],
            "view_c_breakdowns": bench["view_c"]["breakdowns"],
            "common_best_w": bench["common_best_w"],
        },
    }
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved JSON summary to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
