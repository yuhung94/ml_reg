"""Analyze HVAC operating regimes, setpoint deadbands, and temperature-gap dynamics.

Produces comprehensive tabular diagnostics to stdout and 3 Traditional Chinese
PNG charts under communications/eda/figures/ (10, 11, 12).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DATA_DIR = Path("data/raw")
OUT_DIR = Path("communications/eda/figures")
DPI = 160

TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
REGIME_ORDER = ["off", "cool_only", "heat_only", "both_on"]
REGIME_LABELS_ZH = {
    "off": "皆關閉 (off)",
    "cool_only": "僅開冷氣 (cool_only)",
    "heat_only": "僅開暖氣 (heat_only)",
    "both_on": "冷暖同開 (both_on)",
}
REGIME_COLORS = {
    "off": "#bdc3c7",
    "cool_only": "#2980b9",
    "heat_only": "#e74c3c",
    "both_on": "#8e44ad",
}

DEADBAND_ORDER = [
    "missing",
    "< 0 (Cool < Heat)",
    "= 0 (Cool == Heat)",
    "(0, 3]",
    "(3, 6]",
    "(6, 10]",
    "> 10",
]


def setup_style() -> None:
    """Configure matplotlib styling and Traditional Chinese fonts for macOS."""
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Heiti TC",
                "PingFang HK",
                "Arial Unicode MS",
                "STHeiti",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def fast_roc_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC without sklearn dependency."""
    mask = np.isfinite(scores)
    y = y_bin[mask].astype(np.int8)
    s = scores[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def fast_corr(x: np.ndarray, y: np.ndarray, method: str = "spearman") -> float:
    """Compute Pearson or tie-aware Spearman correlation handling NaNs."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    xv = pd.Series(x[mask])
    yv = pd.Series(y[mask])
    if method == "spearman":
        xv = xv.rank(method="average")
        yv = yv.rank(method="average")
    return float(xv.corr(yv))


def classify_deadband(s: pd.Series) -> pd.Categorical:
    """Bin deadband = Indoor_CoolSetpoint - Indoor_HeatSetpoint into 7 groups."""
    out = np.full(len(s), "missing", dtype=object)
    valid = s.notna().to_numpy()
    vals = s.to_numpy()
    out[valid & (vals < 0)] = "< 0 (Cool < Heat)"
    out[valid & (vals == 0)] = "= 0 (Cool == Heat)"
    out[valid & (vals > 0) & (vals <= 3)] = "(0, 3]"
    out[valid & (vals > 3) & (vals <= 6)] = "(3, 6]"
    out[valid & (vals > 6) & (vals <= 10)] = "(6, 10]"
    out[valid & (vals > 10)] = "> 10"
    return pd.Categorical(out, categories=DEADBAND_ORDER, ordered=True)


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load data, compute continuity-preserving time-series features, and filter valid targets."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    train["timestamp"] = pd.to_datetime(train["timestamp"], utc=True)
    test["timestamp"] = pd.to_datetime(test["timestamp"], utc=True)

    train = train.sort_values(["household_id", "timestamp"]).reset_index(drop=True)
    test = test.sort_values(["household_id", "timestamp"]).reset_index(drop=True)

    for df_part in (train, test):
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

    train["indoor_cool_gap"] = (
        train["indoor_temperature"] - train["Indoor_CoolSetpoint"]
    )
    train["indoor_heat_gap"] = (
        train["Indoor_HeatSetpoint"] - train["indoor_temperature"]
    )

    g = train.groupby("household_id", sort=False)
    train["delta_cool_sp"] = g["Indoor_CoolSetpoint"].diff()
    train["delta_heat_sp"] = g["Indoor_HeatSetpoint"].diff()
    prev_sched = g["Schedule"].shift(1)
    train["schedule_changed"] = (
        train["Schedule"].notna()
        & prev_sched.notna()
        & (train["Schedule"] != prev_sched)
    )

    for label, win in [("2h", 4), ("4h", 8), ("6h", 12), ("12h", 24)]:
        train[f"cool_gap_{label}"] = g["cool_gap"].transform(
            lambda s, w=win: s.rolling(w, min_periods=1).mean()
        )
        train[f"heat_gap_{label}"] = g["heat_gap"].transform(
            lambda s, w=win: s.rolling(w, min_periods=1).mean()
        )

    valid_mask = train[TARGETS].notna().all(axis=1)
    cool_on = train["cooling_energy"] > 0
    heat_on = train["heating_energy"] > 0

    regime_full = np.full(len(train), "missing", dtype=object)
    regime_full[valid_mask & (~cool_on) & (~heat_on)] = "off"
    regime_full[valid_mask & cool_on & (~heat_on)] = "cool_only"
    regime_full[valid_mask & (~cool_on) & heat_on] = "heat_only"
    regime_full[valid_mask & cool_on & heat_on] = "both_on"
    train["regime"] = regime_full

    g_reg = train.groupby("household_id", sort=False)["regime"]
    train["prev_regime"] = g_reg.shift(1).fillna("start")
    train["next_regime"] = g_reg.shift(-1).fillna("end")
    train["month"] = train["timestamp"].dt.month

    df_valid = train[valid_mask].copy()
    df_valid["regime"] = pd.Categorical(
        df_valid["regime"], categories=REGIME_ORDER, ordered=True
    )
    return train, df_valid, test


def run_analysis_1(train_all: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Analysis 1: Regime overview and monthly distribution."""
    print("=" * 80)
    print("ANALYSIS 1: 4 HVAC REGIMES OVERVIEW & MONTHLY DISTRIBUTION")
    print("=" * 80)
    n_total = len(train_all)
    n_valid = len(df)
    n_miss = n_total - n_valid
    print(f"Total train rows: {n_total:,} | Valid target rows: {n_valid:,} | Target-missing rows: {n_miss:,}")

    grp = df.groupby("regime", observed=False)
    summary = pd.DataFrame(
        {
            "rows": grp.size(),
            "pct": grp.size() / n_valid * 100.0,
            "n_households": grp["household_id"].nunique(),
        }
    )
    cols = [
        "cooling_energy",
        "heating_energy",
        "fan_energy",
        "indoor_temperature",
        "Outdoor_Temperature",
        "Indoor_CoolSetpoint",
        "Indoor_HeatSetpoint",
        "deadband",
        "cool_gap",
        "heat_gap",
    ]
    for c in cols:
        summary[f"{c}_mean"] = grp[c].mean()
        summary[f"{c}_median"] = grp[c].median()

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 180)
    print("\n--- Regime Summary (Counts, Households, Mean & Median) ---")
    print(summary.round(4).to_string())

    monthly_ct = pd.crosstab(df["month"], df["regime"])[REGIME_ORDER]
    monthly_pct = monthly_ct.div(monthly_ct.sum(axis=1), axis=0) * 100.0
    monthly_pct["total_rows"] = monthly_ct.sum(axis=1)
    print("\n--- Monthly Regime Distribution (%) ---")
    print(monthly_pct.round(3).to_string())
    return monthly_pct


def run_analysis_2(df: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Analysis 2: Verify Claim 1 — deadband vs regimes and household concentration."""
    print("\n" + "=" * 80)
    print("ANALYSIS 2: CLAIM 1 — DEADBAND (CoolSetpoint - HeatSetpoint) VS REGIMES")
    print("=" * 80)

    ct = pd.crosstab(df["deadband_bin"], df["regime"]).reindex(
        index=DEADBAND_ORDER, columns=REGIME_ORDER, fill_value=0
    )
    row_sum = ct.sum(axis=1)
    test_counts = test["deadband_bin"].value_counts().reindex(DEADBAND_ORDER, fill_value=0)

    grp = df.groupby("deadband_bin", observed=False)
    res = pd.DataFrame(
        {
            "train_rows": row_sum,
            "train_pct": row_sum / len(df) * 100.0,
            "test_rows": test_counts,
            "test_pct": test_counts / len(test) * 100.0,
            "off_pct": ct["off"] / row_sum * 100.0,
            "cool_only_pct": ct["cool_only"] / row_sum * 100.0,
            "heat_only_pct": ct["heat_only"] / row_sum * 100.0,
            "both_on_pct": ct["both_on"] / row_sum * 100.0,
            "both_on_per_10k": ct["both_on"] / row_sum * 10000.0,
            "cool_mean": grp["cooling_energy"].mean(),
            "heat_mean": grp["heating_energy"].mean(),
        }
    )
    print(res.round(4).to_string())

    print("\n--- Household Concentration of deadband < 0 and deadband == 0 ---")
    for name, frame in [("Train(valid)", df), ("Test", test)]:
        for cond_name, mask in [
            ("deadband < 0", frame["deadband"] < 0),
            ("deadband == 0", frame["deadband"] == 0),
        ]:
            sub = frame[mask]
            hh_counts = sub["household_id"].value_counts()
            n_hh = len(hh_counts)
            top10_share = hh_counts.head(10).sum() / max(len(sub), 1) * 100.0
            top3 = dict(hh_counts.head(3))
            print(
                f"{name:12s} | {cond_name:13s}: rows={len(sub):6,}, "
                f"households={n_hh:3d}/200, top10_share={top10_share:6.2f}%, top3_hh={top3}"
            )
    return res


def run_analysis_3(df: pd.DataFrame) -> dict[str, pd.Series | pd.DataFrame]:
    """Analysis 3: Deep dive into both_on causes, transitions, and energy levels."""
    print("\n" + "=" * 80)
    print("ANALYSIS 3: DEEP DIVE INTO both_on (cooling_energy > 0 & heating_energy > 0)")
    print("=" * 80)

    both = df[df["regime"] == "both_on"].copy()
    print(f"Total both_on rows: {len(both):,} ({len(both) / len(df) * 100:.4f}%)")

    # Deadband breakdown inside both_on
    db_cat = np.where(
        both["deadband"].isna(),
        "missing",
        np.where(
            both["deadband"] < 0,
            "deadband < 0",
            np.where(both["deadband"] == 0, "deadband == 0", "deadband > 0"),
        ),
    )
    db_counts = pd.Series(db_cat).value_counts()
    db_df = pd.DataFrame({"rows": db_counts, "pct": db_counts / len(both) * 100.0})
    print("\n--- both_on Deadband Breakdown ---")
    print(db_df.round(3).to_string())

    # Household concentration
    hh_both = both["household_id"].value_counts()
    print(
        f"\nHouseholds with >=1 both_on: {len(hh_both)}/200 | "
        f"Top-10 households share: {hh_both.head(10).sum() / len(both) * 100:.2f}% | "
        f"Top-5 households: {dict(hh_both.head(5))}"
    )

    # Setpoint / Schedule change rates across all 4 regimes
    df_dyn = df.copy()
    df_dyn["cool_sp_changed"] = df_dyn["delta_cool_sp"].notna() & (
        df_dyn["delta_cool_sp"] != 0
    )
    df_dyn["heat_sp_changed"] = df_dyn["delta_heat_sp"].notna() & (
        df_dyn["delta_heat_sp"] != 0
    )
    df_dyn["any_sp_changed"] = df_dyn["cool_sp_changed"] | df_dyn["heat_sp_changed"]
    df_dyn["cool_sp_down"] = df_dyn["delta_cool_sp"] < 0
    df_dyn["heat_sp_up"] = df_dyn["delta_heat_sp"] > 0

    dyn_tbl = (
        df_dyn.groupby("regime", observed=False)[
            [
                "cool_sp_changed",
                "heat_sp_changed",
                "any_sp_changed",
                "cool_sp_down",
                "heat_sp_up",
                "schedule_changed",
            ]
        ].mean()
        * 100.0
    )
    print("\n--- Setpoint & Schedule Change Rates by Regime (%) ---")
    print(dyn_tbl.round(3).to_string())

    # Prev -> Next transitions around both_on
    trans = (
        both.assign(pair=both["prev_regime"].astype(str) + " -> " + both["next_regime"].astype(str))
        ["pair"]
        .value_counts()
    )
    trans_df = pd.DataFrame({"rows": trans, "pct": trans / len(both) * 100.0})
    print("\n--- Top 15 (prev_regime -> next_regime) Around both_on ---")
    print(trans_df.head(15).round(3).to_string())

    # Also categorized transition types
    prev_s = both["prev_regime"].astype(str)
    next_s = both["next_regime"].astype(str)
    trans_cat = np.select(
        [
            (prev_s == "both_on") | (next_s == "both_on"),
            (prev_s == "heat_only") & (next_s == "cool_only"),
            (prev_s == "cool_only") & (next_s == "heat_only"),
            (prev_s == "heat_only") & (next_s == "heat_only"),
            (prev_s == "cool_only") & (next_s == "cool_only"),
            (prev_s == "off") & (next_s == "off"),
        ],
        [
            "連續 both_on 段落",
            "heat -> both -> cool",
            "cool -> both -> heat",
            "heat -> both -> heat",
            "cool -> both -> cool",
            "off -> both -> off",
        ],
        default="其他轉場 (含 off 進出)",
    )
    trans_cat_s = pd.Series(trans_cat).value_counts()
    print("\n--- Categorized both_on Transitions ---")
    print(
        pd.DataFrame(
            {"rows": trans_cat_s, "pct": trans_cat_s / len(both) * 100.0}
        ).round(3).to_string()
    )

    # Energy distribution during both_on
    q_cols = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    e_stats = pd.DataFrame(
        {
            "cooling_both_on": both["cooling_energy"].quantile(q_cols),
            "heating_both_on": both["heating_energy"].quantile(q_cols),
        }
    )
    e_stats.loc["mean"] = [both["cooling_energy"].mean(), both["heating_energy"].mean()]
    print("\n--- Energy Distribution During both_on ---")
    print(e_stats.round(3).to_string())
    print(
        f"both_on with BOTH cool <= 5 and heat <= 5: "
        f"{((both['cooling_energy'] <= 5) & (both['heating_energy'] <= 5)).mean() * 100:.2f}%"
    )
    print(
        f"both_on with deadband > 0 AND any_sp_changed: "
        f"{((both['deadband'] > 0) & ((both['delta_cool_sp'] != 0) | (both['delta_heat_sp'] != 0))).mean() * 100:.2f}%"
    )

    return {
        "db_counts": db_counts,
        "dyn_tbl": dyn_tbl,
        "trans_cat": trans_cat_s,
    }


def run_analysis_4(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Analysis 4: Verify Claim 2 — temperature gaps, thermal inertia, and step changes."""
    print("\n" + "=" * 80)
    print("ANALYSIS 4: CLAIM 2 — TEMP GAPS, THERMAL INERTIA & SETPOINT STEP SPIKES")
    print("=" * 80)

    # 4A. Feature predictive power comparison
    df_feat = df.copy()
    df_feat["neg_outdoor"] = -df_feat["Outdoor_Temperature"]
    cool_specs = [
        ("+Outdoor_Temperature", "Outdoor_Temperature", False),
        ("cool_gap (即時)", "cool_gap", False),
        ("cool_gap_2h (4步)", "cool_gap_2h", False),
        ("cool_gap_4h (8步)", "cool_gap_4h", False),
        ("cool_gap_6h (12步)", "cool_gap_6h", False),
        ("cool_gap_12h (24步)", "cool_gap_12h", False),
        ("indoor_cool_gap (僅Train可見)", "indoor_cool_gap", True),
    ]
    heat_specs = [
        ("-Outdoor_Temperature", "neg_outdoor", False),
        ("heat_gap (即時)", "heat_gap", False),
        ("heat_gap_2h (4步)", "heat_gap_2h", False),
        ("heat_gap_4h (8步)", "heat_gap_4h", False),
        ("heat_gap_6h (12步)", "heat_gap_6h", False),
        ("heat_gap_12h (24步)", "heat_gap_12h", False),
        ("indoor_heat_gap (僅Train可見)", "indoor_heat_gap", True),
    ]

    def eval_specs(specs: list[tuple[str, str, bool]], target_col: str) -> pd.DataFrame:
        y_val = df_feat[target_col].to_numpy()
        y_bin = (y_val > 0).astype(np.int8)
        rows = []
        for label, col, train_only in specs:
            x = df_feat[col].to_numpy()
            auc = fast_roc_auc(y_bin, x)
            sp_all = fast_corr(x, y_val, "spearman")
            pe_all = fast_corr(x, y_val, "pearson")
            on_mask = y_val > 0
            sp_on = fast_corr(x[on_mask], y_val[on_mask], "spearman")
            rows.append(
                {
                    "feature": label,
                    "col": col,
                    "train_only": train_only,
                    "roc_auc": auc,
                    "spearman_all": sp_all,
                    "pearson_all": pe_all,
                    "spearman_given_on": sp_on,
                }
            )
        return pd.DataFrame(rows)

    cool_power = eval_specs(cool_specs, "cooling_energy")
    heat_power = eval_specs(heat_specs, "heating_energy")
    print("\n--- 4A. Predictive Power: Cooling ---")
    print(cool_power.round(4).to_string(index=False))
    print("\n--- 4A. Predictive Power: Heating ---")
    print(heat_power.round(4).to_string(index=False))

    # 4B. 5°F binned response curves
    def bin_curve(gap_col: str, target_col: str, lo: int, hi: int) -> pd.DataFrame:
        edges = [-np.inf] + list(range(lo, hi + 1, 5)) + [np.inf]
        labels = [f"<{lo}"]
        for a, b in zip(range(lo, hi, 5), range(lo + 5, hi + 1, 5)):
            labels.append(f"[{a},{b})")
        labels.append(f">={hi}")

        sub = df[[gap_col, target_col]].dropna().copy()
        sub["bin"] = pd.cut(sub[gap_col], bins=edges, labels=labels, right=False)
        sub["is_on"] = (sub[target_col] > 0).astype(float)
        sub["is_sat"] = (sub[target_col] >= 30.0).astype(float)
        sub["bin_mid"] = np.clip(sub[gap_col], lo - 2.5, hi + 2.5)

        grp = sub.groupby("bin", observed=False)
        out = pd.DataFrame(
            {
                "n": grp.size(),
                "p_on_pct": grp["is_on"].mean() * 100.0,
                "e_energy": grp[target_col].mean(),
                "p_sat30_pct": grp["is_sat"].mean() * 100.0,
            }
        )
        on_grp = sub[sub[target_col] > 0].groupby("bin", observed=False)[target_col]
        out["e_given_on"] = on_grp.mean()
        out["med_given_on"] = on_grp.median()

        mids = [lo - 2.5] + [a + 2.5 for a in range(lo, hi, 5)] + [hi + 2.5]
        out["mid_x"] = mids
        return out

    cool_curve = bin_curve("cool_gap", "cooling_energy", -30, 40)
    heat_curve = bin_curve("heat_gap", "heating_energy", -30, 60)
    print("\n--- 4B. Binned Response Curve: cooling_energy vs cool_gap (5°F bins) ---")
    print(cool_curve.drop(columns=["mid_x"]).round(3).to_string())
    print("\n--- 4B. Binned Response Curve: heating_energy vs heat_gap (5°F bins) ---")
    print(heat_curve.drop(columns=["mid_x"]).round(3).to_string())

    # 4C. Setpoint step change effect (Recovery Spike) in fixed gap window
    def step_spike_table(
        gap_col: str,
        gap_lo: float,
        gap_hi: float,
        delta_col: str,
        target_col: str,
    ) -> pd.DataFrame:
        sub = df[
            (df[gap_col] >= gap_lo)
            & (df[gap_col] <= gap_hi)
            & df[delta_col].notna()
        ].copy()
        d = sub[delta_col].to_numpy()
        cats = np.select(
            [d <= -2.0, (d > -2.0) & (d < 0.0), d == 0.0, (d > 0.0) & (d < 2.0), d >= 2.0],
            ["<= -2°F", "(-2, 0)°F", "== 0°F", "(0, +2)°F", ">= +2°F"],
            default="other",
        )
        order = ["<= -2°F", "(-2, 0)°F", "== 0°F", "(0, +2)°F", ">= +2°F"]
        sub["step_cat"] = pd.Categorical(cats, categories=order, ordered=True)
        sub["is_on"] = (sub[target_col] > 0).astype(float) * 100.0
        grp = sub.groupby("step_cat", observed=False)
        res = pd.DataFrame(
            {
                "n": grp.size(),
                "p_on_pct": grp["is_on"].mean(),
                "e_energy": grp[target_col].mean(),
                "e_given_on": sub[sub[target_col] > 0]
                .groupby("step_cat", observed=False)[target_col]
                .mean(),
            }
        )
        return res

    cool_spike = step_spike_table(
        "cool_gap", -5.0, 10.0, "delta_cool_sp", "cooling_energy"
    )
    heat_spike = step_spike_table(
        "heat_gap", 0.0, 20.0, "delta_heat_sp", "heating_energy"
    )
    print("\n--- 4C. Recovery Spike: Cooling in cool_gap in [-5, 10] vs delta_cool_sp ---")
    print(cool_spike.round(3).to_string())
    print("\n--- 4C. Recovery Spike: Heating in heat_gap in [0, 20] vs delta_heat_sp ---")
    print(heat_spike.round(3).to_string())

    return {
        "cool_power": cool_power,
        "heat_power": heat_power,
        "cool_curve": cool_curve,
        "heat_curve": heat_curve,
    }


def plot_10_regimes_deadband(
    deadband_res: pd.DataFrame,
    both_info: dict[str, pd.Series | pd.DataFrame],
    monthly_pct: pd.DataFrame,
) -> None:
    """Chart 10: Deadband vs regimes (left) + both_on causes & monthly regimes (right)."""
    fig = plt.figure(figsize=(15.5, 7.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.26, hspace=0.38)

    # Left: Deadband stacked bar
    ax_l = fig.add_subplot(gs[:, 0])
    bins = [
        "missing",
        "< 0 (Cool < Heat)",
        "= 0 (Cool == Heat)",
        "(0, 3]",
        "(3, 6]",
        "(6, 10]",
        "> 10",
    ]
    short_labels = [
        "缺失\n(missing)",
        "< 0°F\n(Cool < Heat)",
        "= 0°F\n(Cool == Heat)",
        "(0, 3]°F",
        "(3, 6]°F",
        "(6, 10]°F",
        "> 10°F",
    ]
    x = np.arange(len(bins))
    bottom = np.zeros(len(bins))
    pct_cols = {
        "off": "off_pct",
        "cool_only": "cool_only_pct",
        "heat_only": "heat_only_pct",
        "both_on": "both_on_pct",
    }
    for reg in REGIME_ORDER:
        vals = deadband_res.loc[bins, pct_cols[reg]].to_numpy()
        ax_l.bar(
            x,
            vals,
            bottom=bottom,
            color=REGIME_COLORS[reg],
            width=0.66,
            label=REGIME_LABELS_ZH[reg],
            edgecolor="white",
            linewidth=0.6,
        )
        bottom += vals

    # Annotate both_on rate and sample share
    for i, b in enumerate(bins):
        both_r = deadband_res.loc[b, "both_on_pct"]
        tr_pct = deadband_res.loc[b, "train_pct"]
        ax_l.text(
            i,
            101.5,
            f"同開 {both_r:.2f}%\n(佔比 {tr_pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#4a235a" if both_r >= 0.5 else "#2c3e50",
            fontweight="bold" if both_r >= 0.5 else "normal",
        )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(short_labels)
    ax_l.set_ylim(0, 117)
    ax_l.set_ylabel("開關狀態佔比（%）")
    ax_l.set_xlabel("設定死區 deadband = Indoor_CoolSetpoint - Indoor_HeatSetpoint")
    ax_l.set_title("設定死區 (deadband) 區間與四種開關狀態分佈")
    ax_l.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    # Top Right: both_on causes breakdown
    ax_rt = fig.add_subplot(gs[0, 1])
    db_counts = both_info["db_counts"]
    dyn_tbl = both_info["dyn_tbl"]
    trans_cat = both_info["trans_cat"]
    total_both = int(db_counts.sum())

    # Horizontal bar summarizing key mutually non-exclusive / structural drivers inside both_on
    cats = [
        "deadband < 0 (設定交叉)",
        "deadband = 0 (無緩衝死區)",
        "deadband > 0 (仍有緩衝)",
        "目標溫度剛改變 (Setpoint 切換)",
        "排程剛切換 (Schedule 切換)",
        "為連續 both_on 區段",
    ]
    n_db_lt0 = int(db_counts.get("deadband < 0", 0))
    n_db_eq0 = int(db_counts.get("deadband == 0", 0))
    n_db_gt0 = int(db_counts.get("deadband > 0", 0))
    sp_chg_pct = float(dyn_tbl.loc["both_on", "any_sp_changed"])
    sc_chg_pct = float(dyn_tbl.loc["both_on", "schedule_changed"])
    consec_pct = float(trans_cat.get("連續 both_on 段落", 0) / total_both * 100.0)

    vals_rt = [
        n_db_lt0 / total_both * 100.0,
        n_db_eq0 / total_both * 100.0,
        n_db_gt0 / total_both * 100.0,
        sp_chg_pct,
        sc_chg_pct,
        consec_pct,
    ]
    colors_rt = ["#8e44ad", "#a569bd", "#d2b4de", "#e67e22", "#f39c12", "#34495e"]
    y_rt = np.arange(len(cats))[::-1]
    bars_rt = ax_rt.barh(y_rt, vals_rt, color=colors_rt, height=0.62, alpha=0.9)
    for bar, v in zip(bars_rt, vals_rt):
        ax_rt.text(
            v + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_rt.set_yticks(y_rt)
    ax_rt.set_yticklabels(cats)
    ax_rt.set_xlim(0, 108)
    ax_rt.set_xlabel("在 both_on 樣本中的比例（%）")
    ax_rt.set_title(f"冷暖同開 (both_on, n={total_both:,}) 特徵與轉場拆解")

    # Bottom Right: Monthly regime stacked area/bars
    ax_rb = fig.add_subplot(gs[1, 1])
    months = monthly_pct.index.to_numpy()
    xm = np.arange(len(months))
    btm = np.zeros(len(months))
    for reg in REGIME_ORDER:
        vals_m = monthly_pct[reg].to_numpy()
        ax_rb.bar(
            xm,
            vals_m,
            bottom=btm,
            color=REGIME_COLORS[reg],
            width=0.68,
            edgecolor="white",
            linewidth=0.5,
        )
        btm += vals_m

    ax_rb.set_xticks(xm)
    ax_rb.set_xticklabels([f"{m}月" for m in months])
    ax_rb.set_ylim(0, 105)
    ax_rb.set_ylabel("狀態佔比（%）")
    ax_rb.set_xlabel("訓練期月份（2017 年 1–9 月）")
    ax_rb.set_title("各月份 HVAC 四種開關狀態比例變化")

    fig.suptitle(
        "HVAC 開關狀態與 Setpoint 死區 (deadband) 結構分析",
        y=0.98,
    )
    fig.subplots_adjust(top=0.88, bottom=0.11, left=0.06, right=0.97)
    fig.savefig(OUT_DIR / "10_hvac_regimes_deadband.png", dpi=DPI)
    plt.close(fig)


def plot_11_temp_gap_curves(
    cool_curve: pd.DataFrame, heat_curve: pd.DataFrame
) -> None:
    """Chart 11: 2x2 temperature-gap vs activation rate & expected energy curves."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))

    configs = [
        (
            0,
            cool_curve,
            "cool_gap = Outdoor_Temperature - Indoor_CoolSetpoint (°F)",
            "製冷 (Cooling)",
            "#2980b9",
            "#1b4f72",
        ),
        (
            1,
            heat_curve,
            "heat_gap = Indoor_HeatSetpoint - Outdoor_Temperature (°F)",
            "製熱 (Heating)",
            "#e74c3c",
            "#78281f",
        ),
    ]

    for row, curve, xlabel, title_prefix, c_main, c_dark in configs:
        x = curve["mid_x"].to_numpy()
        n_obs = curve["n"].to_numpy()
        p_on = curve["p_on_pct"].to_numpy()
        p_sat = curve["p_sat30_pct"].to_numpy()
        e_all = curve["e_energy"].to_numpy()
        e_on = curve["e_given_on"].to_numpy()
        med_on = curve["med_given_on"].to_numpy()

        # Left column: P(on) & P(>=30) + sample density bars on twin axis
        ax_l = axes[row, 0]
        ax_bg = ax_l.twinx()
        ax_bg.spines["top"].set_visible(False)
        ax_bg.bar(x, n_obs / 1000.0, width=4.2, color="#d5dbdb", alpha=0.45, zorder=1)
        ax_bg.set_ylabel("箱內樣本數（千筆）", color="#7f8c8d")
        ax_bg.tick_params(axis="y", labelcolor="#7f8c8d")
        ax_bg.grid(False)
        ax_bg.set_ylim(0, max(n_obs / 1000.0) * 1.45)

        ax_l.set_zorder(ax_bg.get_zorder() + 1)
        ax_l.patch.set_visible(False)
        l1 = ax_l.plot(
            x,
            p_on,
            color=c_main,
            marker="o",
            lw=2.4,
            ms=5.5,
            label="開啟率 P(耗能 > 0)",
        )
        l2 = ax_l.plot(
            x,
            p_sat,
            color=c_dark,
            marker="s",
            ls="--",
            lw=2.0,
            ms=4.5,
            label="高負載飽和率 P(耗能 ≥ 30)",
        )
        ax_l.axvline(0.0, color="#34495e", ls=":", lw=1.4)
        ax_l.set_ylim(-3, 105)
        ax_l.set_ylabel("機率（%）")
        ax_l.set_xlabel(xlabel)
        ax_l.set_title(f"{title_prefix}：溫差 vs 開啟率與飽和率")
        bg_patch = Patch(facecolor="#d5dbdb", alpha=0.65, label="樣本數（右軸）")
        ax_l.legend(
            handles=[l1[0], l2[0], bg_patch],
            loc="upper left",
            frameon=True,
            facecolor="white",
            framealpha=0.92,
        )

        # Right column: E[energy] vs E[energy | on]
        ax_r = axes[row, 1]
        ax_r.plot(
            x,
            e_all,
            color=c_main,
            marker="o",
            lw=2.4,
            ms=5.5,
            label="整體平均耗能 E[energy]",
        )
        # Only plot conditional where n_on >= 30 for stability
        valid_on = np.isfinite(e_on)
        ax_r.plot(
            x[valid_on],
            e_on[valid_on],
            color="#f39c12",
            marker="^",
            lw=2.2,
            ms=5.5,
            label="開啟後條件平均 E[energy | 耗能 > 0]",
        )
        ax_r.plot(
            x[valid_on],
            med_on[valid_on],
            color="#7d3c98",
            marker="d",
            ls=":",
            lw=1.8,
            ms=4.5,
            label="開啟後中位數 median[energy | 耗能 > 0]",
        )
        ax_r.axvline(0.0, color="#34495e", ls=":", lw=1.4)
        ax_r.set_ylabel("耗能數值（原始單位）")
        ax_r.set_xlabel(xlabel)
        ax_r.set_title(f"{title_prefix}：溫差 vs 期望耗能與開啟後強度")
        ax_r.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "室外溫與目標溫差（cool_gap / heat_gap）之分段響應曲線（5°F 分箱）",
        y=0.98,
    )
    fig.subplots_adjust(top=0.90, bottom=0.07, left=0.06, right=0.94, wspace=0.25, hspace=0.33)
    fig.savefig(OUT_DIR / "11_hvac_temp_gap_curves.png", dpi=DPI)
    plt.close(fig)


def plot_12_2d_and_dynamics(
    df: pd.DataFrame, cool_power: pd.DataFrame, heat_power: pd.DataFrame
) -> None:
    """Chart 12: 2D (cool_gap, heat_gap) regime map + predictive power comparison."""
    fig = plt.figure(figsize=(15.8, 8.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.33, hspace=0.52)

    # Left: 2D grid dominant regime map
    ax_l = fig.add_subplot(gs[:, 0])
    cg_edges = np.arange(-60, 42, 2)
    hg_edges = np.arange(-30, 62, 2)
    sub = df[["cool_gap", "heat_gap", "regime"]].dropna()
    cg_idx = np.digitize(sub["cool_gap"].to_numpy(), cg_edges) - 1
    hg_idx = np.digitize(sub["heat_gap"].to_numpy(), hg_edges) - 1
    in_bounds = (
        (cg_idx >= 0)
        & (cg_idx < len(cg_edges) - 1)
        & (hg_idx >= 0)
        & (hg_idx < len(hg_edges) - 1)
    )
    cg_idx = cg_idx[in_bounds]
    hg_idx = hg_idx[in_bounds]
    reg_codes = sub["regime"].cat.codes.to_numpy()[in_bounds]

    n_y = len(hg_edges) - 1
    n_x = len(cg_edges) - 1
    counts = np.zeros((n_y, n_x, 4), dtype=np.int32)
    np.add.at(counts, (hg_idx, cg_idx, reg_codes), 1)

    total_cell = counts.sum(axis=2)
    # 0=off, 1=cool_only, 2=heat_only, nan=sparse (<20 rows)
    dom = np.full((n_y, n_x), np.nan)
    valid_cell = total_cell >= 20
    # Among off/cool_only/heat_only (or include both_on)
    dom[valid_cell] = np.argmax(counts[valid_cell, :3], axis=1)

    cmap = ListedColormap(["#d5dbdb", "#3498db", "#e74c3c"])
    ax_l.pcolormesh(
        cg_edges,
        hg_edges,
        dom,
        cmap=cmap,
        vmin=0,
        vmax=2,
        shading="flat",
        alpha=0.82,
    )

    # Overlay both_on scatter (all 2,844 points)
    both = df[df["regime"] == "both_on"][["cool_gap", "heat_gap"]].dropna()
    ax_l.scatter(
        both["cool_gap"],
        both["heat_gap"],
        s=10,
        color="#6c3483",
        alpha=0.55,
        edgecolors="white",
        linewidths=0.25,
        label=f"both_on 樣本點 (n={len(both):,})",
        zorder=4,
    )

    # Reference lines: cool_gap = 0, heat_gap = 0, and deadband = 0 (heat_gap = -cool_gap)
    ax_l.axvline(0, color="#1f618d", ls="--", lw=1.2)
    ax_l.axhline(0, color="#922b21", ls="--", lw=1.2)
    x_line = np.linspace(-60, 30, 100)
    ax_l.plot(
        x_line,
        -x_line,
        color="#4a235a",
        ls="-.",
        lw=1.6,
        label="deadband = 0 (heat_gap = -cool_gap)",
        zorder=5,
    )

    ax_l.set_xlim(-60, 38)
    ax_l.set_ylim(-30, 60)
    ax_l.set_xlabel("cool_gap = Outdoor_Temperature - Indoor_CoolSetpoint (°F)")
    ax_l.set_ylabel("heat_gap = Indoor_HeatSetpoint - Outdoor_Temperature (°F)")
    ax_l.set_title("(cool_gap, heat_gap) 二維空間主導狀態與 both_on 分佈")

    legend_handles = [
        Patch(facecolor="#d5dbdb", label="主導：皆關閉 (off)"),
        Patch(facecolor="#3498db", alpha=0.85, label="主導：僅開冷氣 (cool_only)"),
        Patch(facecolor="#e74c3c", alpha=0.85, label="主導：僅開暖氣 (heat_only)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#6c3483",
            markersize=7,
            label=f"both_on 樣本點 (n={len(both):,})",
        ),
        Line2D([0], [0], color="#4a235a", ls="-.", lw=1.6, label="deadband = 0 邊界線"),
    ]
    ax_l.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        fontsize=8.2,
    )

    # Right top & bottom: predictive power comparison (ROC-AUC and Spearman)
    for idx, (tbl, title, col_auc, col_sp) in enumerate(
        [
            (cool_power, "製冷預測力比較：原始氣溫 vs 溫差 vs 滑動熱慣性", "#2980b9", "#7fb3d5"),
            (heat_power, "製熱預測力比較：原始氣溫 vs 溫差 vs 滑動熱慣性", "#e74c3c", "#f1948a"),
        ]
    ):
        ax = fig.add_subplot(gs[idx, 1])
        y = np.arange(len(tbl))[::-1]
        h = 0.36
        auc_vals = tbl["roc_auc"].to_numpy()
        sp_vals = tbl["spearman_all"].to_numpy()

        b1 = ax.barh(y + h / 2, auc_vals, height=h, color=col_auc, label="開啟分類 ROC-AUC")
        b2 = ax.barh(y - h / 2, sp_vals, height=h, color=col_sp, label="全樣本 Spearman 相關")

        # Highlight train-only row border
        for j, tr_only in enumerate(tbl["train_only"]):
            if tr_only:
                b1[j].set_hatch("//")
                b2[j].set_hatch("//")
                b1[j].set_edgecolor("#2c3e50")
                b2[j].set_edgecolor("#2c3e50")

        for bar in b1:
            w = bar.get_width()
            ax.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)
        for bar in b2:
            w = bar.get_width()
            ax.text(w + 0.008, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)

        ax.set_yticks(y)
        ax.set_yticklabels(tbl["feature"])
        ax.set_xlim(0, 1.09)
        ax.set_xlabel("指標數值（越高越強；斜線為僅 Train 可見之室內溫差）")
        ax.set_title(title, pad=22)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            ncol=2,
            fontsize=8.2,
        )

    fig.suptitle(
        "二維溫差狀態邊界與熱慣性滑動平均對預測力之增益",
        y=0.98,
    )
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.06, right=0.97)
    fig.savefig(OUT_DIR / "12_hvac_2d_regime_and_dynamics.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_all, df_valid, test = prepare_data()

    monthly_pct = run_analysis_1(train_all, df_valid)
    deadband_res = run_analysis_2(df_valid, test)
    both_info = run_analysis_3(df_valid)
    dyn_info = run_analysis_4(df_valid)

    plot_10_regimes_deadband(deadband_res, both_info, monthly_pct)
    plot_11_temp_gap_curves(dyn_info["cool_curve"], dyn_info["heat_curve"])
    plot_12_2d_and_dynamics(df_valid, dyn_info["cool_power"], dyn_info["heat_power"])
    print("\nSaved charts: 10_hvac_regimes_deadband.png, 11_hvac_temp_gap_curves.png, 12_hvac_2d_regime_and_dynamics.png")


if __name__ == "__main__":
    main()
