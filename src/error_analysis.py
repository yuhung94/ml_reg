"""Multi-dimensional error diagnosis, missing-piece audit, and Traditional Chinese visualizations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from baseline import ROOT, TARGETS, WEIGHTS, scores
    from cv_stratified import compute_climate_regions
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS, scores
    from src.cv_stratified import compute_climate_regions


OUT_DIR = Path("communications/analysis/figures")
DPI = 160
MODEL_ORDER = ["hvac_all", "v2_nodoy_reg", "p1_calib_core_col07"]
MODEL_LABELS = {
    "hvac_all": "hvac_all (18特)",
    "v2_nodoy_reg": "v2_nodoy_reg (P0最佳)",
    "p1_calib_core_col07": "p1_calib_core_col07 (P1最佳)",
}
MODEL_COLORS = {
    "hvac_all": "#7f8c8d",
    "v2_nodoy_reg": "#2980b9",
    "p1_calib_core_col07": "#c0392b",
}
TARGET_LABELS = {
    "indoor_temperature": "室溫 (0.4)",
    "cooling_energy": "冷氣 (0.2)",
    "heating_energy": "暖氣 (0.2)",
    "fan_energy": "風扇 (0.2)",
}
TARGET_COLORS = {
    "indoor_temperature": "#3498db",
    "cooling_energy": "#1abc9c",
    "heating_energy": "#e67e22",
    "fan_energy": "#9b59b6",
}


def setup_style() -> None:
    """Configure matplotlib styling with verified Traditional Chinese fonts on Linux."""
    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK JP", "AR PL UMing TW", "DejaVu Sans"],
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
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, filename: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def _weighted_err_matrix(actual: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    abs_err = np.abs(actual - pred)
    w_err = abs_err * WEIGHTS[None, :]
    return abs_err, w_err.sum(axis=1)


def _build_eval_frames(
    train: pd.DataFrame,
    region_map: dict[int, int],
    diag_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    """Build View A and View C DataFrames containing actuals, metadata, and 3 model OOF preds."""
    metas = {m: json.loads((diag_dir / f"{m}_meta.json").read_text()) for m in MODEL_ORDER}
    oofs = {m: np.load(diag_dir / f"{m}_oof.npz") for m in MODEL_ORDER}

    va_idx = oofs["v2_nodoy_reg"]["va_idx"]
    vc_idx = oofs["v2_nodoy_reg"]["vc_idx"]
    for m in MODEL_ORDER:
        assert np.array_equal(va_idx, oofs[m]["va_idx"]), f"va_idx mismatch for {m}"
        assert np.array_equal(vc_idx, oofs[m]["vc_idx"]), f"vc_idx mismatch for {m}"

    keep_cols = [
        "household_id",
        "timestamp",
        "Schedule",
        "Indoor_CoolSetpoint",
        "Indoor_HeatSetpoint",
        "Outdoor_Temperature",
        "Outdoor_Humidity",
    ] + TARGETS

    va_df = train.loc[va_idx, keep_cols].copy()
    vc_df = train.loc[vc_idx, keep_cols].copy()
    for df in (va_df, vc_df):
        df["ts"] = pd.to_datetime(df["timestamp"], utc=True)
        df["region"] = df["household_id"].map(region_map).astype(int)
        df["cool_delta"] = df["Outdoor_Temperature"] - df["Indoor_CoolSetpoint"]
        df["heat_delta"] = df["Indoor_HeatSetpoint"] - df["Outdoor_Temperature"]
        df["deadband"] = df["Indoor_CoolSetpoint"] - df["Indoor_HeatSetpoint"]

    for m in MODEL_ORDER:
        va_p = oofs[m]["va_oof"]
        vc_p = oofs[m]["vc_oof"]
        for i, t in enumerate(TARGETS):
            va_df[f"{m}__{t}"] = va_p[:, i]
            vc_df[f"{m}__{t}"] = vc_p[:, i]
        _, va_w = _weighted_err_matrix(va_df[TARGETS].to_numpy(dtype=np.float64), va_p.astype(np.float64))
        _, vc_w = _weighted_err_matrix(vc_df[TARGETS].to_numpy(dtype=np.float64), vc_p.astype(np.float64))
        va_df[f"{m}__werr"] = va_w
        vc_df[f"{m}__werr"] = vc_w

    return va_df, vc_df, metas


def plot_01_progression(va_df: pd.DataFrame, vc_df: pd.DataFrame, metas: dict[str, dict]) -> dict:
    """Plot Kaggle LB progression and stacked Weighted MAE target decomposition."""
    lb_points = [
        ("baseline\n(11特)", 2.15367),
        ("hvac_all\n(18特)", 2.11229),
        ("hvac\n5Fold", 2.10638),
        ("hvac\nES", 2.10320),
        ("v2\nTAES", 1.93369),
        ("v2\n地區CV", 1.91667),
        ("v3_q4\n含doy", 1.90012),
        ("v2_nodoy\n正則化", 1.84887),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    xs = np.arange(len(lb_points))
    ys = [p[1] for p in lb_points]
    ax1.plot(xs, ys, marker="o", lw=2.4, ms=7, color="#c0392b", label="Kaggle Public LB")
    for x, y in zip(xs, ys):
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([p[0] for p in lb_points], fontsize=8.2)
    ax1.set_ylabel("Kaggle Public LB (Weighted MAE)")
    ax1.set_ylim(1.78, 2.22)
    ax1.set_title("競賽進程：Kaggle LB 推進軌跡（累計 -0.30480）")
    ax1.axhline(1.84887, color="#c0392b", ls=":", alpha=0.5)
    p1_va = metas["p1_calib_core_col07"]["view_a_scores"]["weighted_mae"]
    ax1.text(0.02, 0.06, f"P1 (p1_calib_core_col07) 本地 View A 降至 {p1_va:.5f}（待測 LB）", transform=ax1.transAxes,
             fontsize=9, bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdebd0", edgecolor="#e67e22"))

    # Right panel: stacked weighted contributions on View A & View C
    labels_x = []
    bottoms = np.zeros(6)
    bars_x = np.arange(6)
    view_pairs = [("View A", m) for m in MODEL_ORDER] + [("View C", m) for m in MODEL_ORDER]
    contrib_records = {}
    for idx_b, (vw, m) in enumerate(view_pairs):
        sc = metas[m]["view_a_scores" if vw == "View A" else "view_c_scores"]
        contrib_records[f"{vw}_{m}"] = {t: round(sc[t] * float(w), 5) for t, w in zip(TARGETS, WEIGHTS)}
        labels_x.append(f"{vw}\n{m.replace('p1_calib_core_col07', 'P1_core_c07')}")

    for t, w in zip(TARGETS, WEIGHTS):
        vals = [
            metas[m]["view_a_scores" if vw == "View A" else "view_c_scores"][t] * float(w)
            for vw, m in view_pairs
        ]
        ax2.bar(bars_x, vals, bottom=bottoms, width=0.58, color=TARGET_COLORS[t], label=TARGET_LABELS[t])
        for x, b, v in zip(bars_x, bottoms, vals):
            if v >= 0.08:
                ax2.text(x, b + v / 2.0, f"{v:.3f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottoms += np.asarray(vals)

    for x, tot in zip(bars_x, bottoms):
        ax2.text(x, tot + 0.03, f"{tot:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax2.axvline(2.5, color="#34495e", ls="--", lw=1.2, alpha=0.6)
    ax2.set_xticks(bars_x)
    ax2.set_xticklabels(labels_x, fontsize=8.2)
    ax2.set_ylabel("加權誤差貢獻（Weighted MAE）")
    ax2.set_ylim(0, max(bottoms) * 1.15)
    ax2.set_title("里程碑分目標加權貢獻拆解（View A 冷季 vs View C 9月）")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white")

    fig.suptitle("模型推進軌跡與各目標加權誤差貢獻變化", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "01_progression_and_target_breakdown.png")
    return {"lb_points": lb_points, "weighted_contributions": contrib_records}


def plot_02_regions(va_df: pd.DataFrame, vc_df: pd.DataFrame, test: pd.DataFrame, region_map: dict[int, int]) -> dict:
    """Plot R1-R8 Weighted MAE across milestones and stacked target contributions."""
    q4_reg_temp = (
        test.assign(region=test["household_id"].map(region_map))
        .groupby("region")["Outdoor_Temperature"]
        .mean()
        .to_dict()
    )
    q1_hh_reg = va_df.groupby("region")["household_id"].nunique().to_dict()
    sep_hh_reg = vc_df.groupby("region")["household_id"].nunique().to_dict()

    regions = list(range(1, 9))
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.6), sharex="col")

    region_stats = {"view_a": {}, "view_c": {}}
    for col_idx, (vw_name, df, hh_cnts) in enumerate([("View A (Q1跨戶)", va_df, q1_hh_reg), ("View C (9月全戶)", vc_df, sep_hh_reg)]):
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]
        x = np.arange(len(regions))
        width = 0.26

        leg_loc = "upper right" if col_idx == 0 else "upper left"
        max_top = 0.0
        for m_idx, m in enumerate(MODEL_ORDER):
            vals = [float(df.loc[df["region"] == r, f"{m}__werr"].mean()) for r in regions]
            max_top = max(max_top, max(vals))
            ax_top.bar(x + (m_idx - 1) * width, vals, width=width, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            if m == "p1_calib_core_col07":
                for xi, v in zip(x, vals):
                    ax_top.text(xi + width, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#922b21", fontweight="bold")
        ax_top.set_ylim(0, max_top * 1.25)
        ax_top.set_ylabel("地區 Weighted MAE")
        ax_top.set_title(f"{vw_name}：R1–R8 三代模型誤差對照")
        ax_top.legend(loc=leg_loc, frameon=True, facecolor="white")

        bottom = np.zeros(len(regions))
        for t, w in zip(TARGETS, WEIGHTS):
            t_vals = [
                float((df.loc[df["region"] == r, t] - df.loc[df["region"] == r, f"p1_calib_core_col07__{t}"]).abs().mean() * float(w))
                for r in regions
            ]
            ax_bot.bar(x, t_vals, bottom=bottom, width=0.56, color=TARGET_COLORS[t], label=TARGET_LABELS[t])
            bottom += np.asarray(t_vals)

        ax_bot.set_ylim(0, float(np.max(bottom)) * 1.25)
        ax_bot.set_ylabel("P1 加權貢獻拆解")
        ax_bot.set_title(f"{vw_name}：P1 最優模型各區誤差結構")
        ax_bot.legend(loc=leg_loc, ncol=2, frameon=True, facecolor="white")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([f"R{r}\n({hh_cnts.get(r,0)}戶,{q4_reg_temp[r]:.0f}°F)" for r in regions], fontsize=8.3)

        key = "view_a" if col_idx == 0 else "view_c"
        for r in regions:
            sub = df.loc[df["region"] == r]
            region_stats[key][f"R{r}"] = {
                "n_rows": int(len(sub)),
                "n_hh": int(sub["household_id"].nunique()),
                "q4_out_mean": round(float(q4_reg_temp[r]), 2),
                "hvac_all_wmae": round(float(sub["hvac_all__werr"].mean()), 5),
                "v2_nodoy_reg_wmae": round(float(sub["v2_nodoy_reg__werr"].mean()), 5),
                "p1_wmae": round(float(sub["p1_calib_core_col07__werr"].mean()), 5),
                "p1_targets": {
                    t: round(float((sub[t] - sub[f"p1_calib_core_col07__{t}"]).abs().mean()), 5)
                    for t in TARGETS
                },
            }

    fig.suptitle("依氣候分區 (R1 最冷 → R8 最暖) 誤差分布與演化", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "02_region_error_breakdown.png")
    return region_stats


def plot_03_temp_bins(va_df: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Plot Outdoor_Temperature bin MAE across milestones + P1 signed bias + Test Q4 density."""
    bins = [-100.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 200.0]
    bin_labels = ["<20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", ">=80"]

    va_b = pd.cut(va_df["Outdoor_Temperature"], bins=bins, labels=bin_labels, right=False)
    te_b = pd.cut(test["Outdoor_Temperature"], bins=bins, labels=bin_labels, right=False)
    te_pct = te_b.value_counts(normalize=True).reindex(bin_labels, fill_value=0.0) * 100.0
    va_pct = va_b.value_counts(normalize=True).reindex(bin_labels, fill_value=0.0) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), sharex=True)
    axes_flat = axes.ravel()
    x = np.arange(len(bin_labels))
    bin_records: dict = {"test_q4_share_pct": {k: round(float(te_pct[k]), 2) for k in bin_labels},
                         "view_a_q1_share_pct": {k: round(float(va_pct[k]), 2) for k in bin_labels},
                         "targets": {}}

    for idx, t in enumerate(TARGETS):
        ax = axes_flat[idx]
        ax_bg = ax.twinx()
        ax_bg.bar(x, te_pct.to_numpy(), width=0.65, color="#bdc3c7", alpha=0.28, label="Test Q4 氣溫佔比 (%)")
        ax_bg.set_ylim(0, max(te_pct.max() * 2.4, 30))
        ax_bg.set_yticks([])
        ax_bg.spines["top"].set_visible(False)

        t_recs = {}
        y_vals_plot: list[float] = []
        for m in MODEL_ORDER:
            maes = []
            for bl in bin_labels:
                sub = va_df.loc[va_b == bl]
                maes.append(float((sub[t] - sub[f"{m}__{t}"]).abs().mean()) if len(sub) > 0 else np.nan)
            y_vals_plot.extend([v for v in maes if np.isfinite(v)])
            ax.plot(x, maes, marker="o", lw=2.0, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            if m == "p1_calib_core_col07":
                biases = []
                for bl in bin_labels:
                    sub = va_df.loc[va_b == bl]
                    biases.append(float((sub[f"{m}__{t}"] - sub[t]).mean()) if len(sub) > 0 else np.nan)
                y_vals_plot.extend([v for v in biases if np.isfinite(v)])
                ax.plot(x, biases, marker="s", lw=1.6, ls="--", color="#8e44ad", label="P1 有向偏差 (Pred - True)")
                for bl, mae_v, bias_v in zip(bin_labels, maes, biases):
                    t_recs[bl] = {"p1_mae": round(mae_v, 4), "p1_bias": round(bias_v, 4)}

        y_lo = min(y_vals_plot + [0.0])
        y_hi = max(y_vals_plot + [0.0])
        span = max(y_hi - y_lo, 1e-6)
        top_pad = 0.36 if idx == 0 else 0.24
        ax.set_ylim(y_lo - 0.08 * span, y_hi + top_pad * span)
        ax.axhline(0.0, color="#2c3e50", lw=0.9, ls=":", alpha=0.7)
        ax.set_ylabel("MAE / 偏差")
        ax.set_title(f"{TARGET_LABELS[t]}：按室外溫度區間誤差與偏差（底陰影為 Test Q4 分佈）")
        ax.set_zorder(ax_bg.get_zorder() + 1)
        ax.patch.set_visible(False)
        leg_loc_t = {
            "indoor_temperature": "upper left",
            "cooling_energy": "upper left",
            "heating_energy": "upper right",
            "fan_energy": "upper center",
        }[t]
        if idx == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_bg.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc=leg_loc_t, ncol=2, fontsize=7.5, frameon=True, facecolor="white")
        else:
            ax.legend(loc=leg_loc_t, ncol=2, fontsize=7.5, frameon=True, facecolor="white")
        bin_records["targets"][t] = t_recs

    for ax in axes[1, :]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{bl}°F\n(Q4:{te_pct[bl]:.1f}%)" for bl in bin_labels], fontsize=8.0)

    fig.suptitle("室外溫度區間誤差、系統性偏差與 Test Q4 低溫尾端分布（Test 最低 -17°F vs Train 最低 2°F）", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "03_outdoor_temp_and_cold_tail.png")
    return bin_records


def plot_04_households(train: pd.DataFrame, va_df: pd.DataFrame, vc_df: pd.DataFrame, region_map: dict[int, int]) -> dict:
    """Plot Pareto error concentration and Top-15 worst Q1 households."""
    q23 = train.loc[pd.to_datetime(train["timestamp"], utc=True) >= "2017-04-01"]
    q23_fan_mean = q23.groupby("household_id")["fan_energy"].mean().to_dict()

    def hh_summary(df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("household_id").agg(
            rows=("household_id", "size"),
            p1_wmae=("p1_calib_core_col07__werr", "mean"),
            v2_wmae=("v2_nodoy_reg__werr", "mean"),
            fan_actual=("fan_energy", "mean"),
            heat_actual=("heating_energy", "mean"),
        )
        for t, w in zip(TARGETS, WEIGHTS):
            g[f"w_{t}"] = df.groupby("household_id").apply(
                lambda s, col=t, wt=float(w): float((s[col] - s[f"p1_calib_core_col07__{col}"]).abs().mean() * wt),
                include_groups=False,
            )
        g["total_werr_sum"] = g["p1_wmae"] * g["rows"]
        g["region"] = g.index.map(region_map)
        g["q23_fan_mean"] = g.index.map(q23_fan_mean)
        return g.sort_values("p1_wmae", ascending=False)

    va_hh = hh_summary(va_df)
    vc_hh = hh_summary(vc_df)

    va_sorted_sum = va_hh.sort_values("total_werr_sum", ascending=False)
    va_cum_err = np.cumsum(va_sorted_sum["total_werr_sum"].to_numpy()) / va_sorted_sum["total_werr_sum"].sum() * 100.0
    va_cum_hh = np.arange(1, len(va_sorted_sum) + 1) / len(va_sorted_sum) * 100.0

    vc_sorted_sum = vc_hh.sort_values("total_werr_sum", ascending=False)
    vc_cum_err = np.cumsum(vc_sorted_sum["total_werr_sum"].to_numpy()) / vc_sorted_sum["total_werr_sum"].sum() * 100.0
    vc_cum_hh = np.arange(1, len(vc_sorted_sum) + 1) / len(vc_sorted_sum) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    ax1.plot(va_cum_hh, va_cum_err, lw=2.3, color="#c0392b", label="View A (Q1, 66戶)")
    ax1.plot(vc_cum_hh, vc_cum_err, lw=2.3, color="#2980b9", label="View C (9月, 200戶)")
    ax1.plot([0, 100], [0, 100], ls="--", color="#7f8c8d", alpha=0.6, label="完全均勻線")
    top10_va = float(va_cum_err[9])
    top20_va = float(va_cum_err[19])
    top20_vc = float(vc_cum_err[19])
    ax1.scatter([10 / 66 * 100, 20 / 66 * 100], [top10_va, top20_va], color="#c0392b", zorder=5)
    ax1.scatter([20 / 200 * 100], [top20_vc], color="#2980b9", zorder=5)
    ax1.annotate(
        f"Top-10 戶佔 {top10_va:.1f}%",
        xy=(10 / 66 * 100, top10_va),
        xytext=(4, 58),
        textcoords="data",
        fontsize=8.5,
        color="#c0392b",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9, alpha=0.8),
    )
    ax1.annotate(
        f"Top-20 戶佔 {top20_va:.1f}%",
        xy=(20 / 66 * 100, top20_va),
        xytext=(15, 78),
        textcoords="data",
        fontsize=8.5,
        color="#c0392b",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9, alpha=0.8),
    )
    ax1.annotate(
        f"View C Top-20 戶佔 {top20_vc:.1f}%",
        xy=(20 / 200 * 100, top20_vc),
        xytext=(28, 13),
        textcoords="data",
        fontsize=8.5,
        color="#2980b9",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2980b9", lw=0.9, alpha=0.8),
    )
    ax1.set_xlim(-3, 103)
    ax1.set_xlabel("累積住戶比例（%）")
    ax1.set_ylabel("累積總加權誤差佔比（%）")
    ax1.set_title("住戶級誤差 Pareto 集中度曲線 (P1 模型)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    top15 = va_hh.head(15).iloc[::-1]
    y = np.arange(len(top15))
    left = np.zeros(len(top15))
    for t in TARGETS:
        vals = top15[f"w_{t}"].to_numpy()
        ax2.barh(y, vals, left=left, height=0.66, color=TARGET_COLORS[t], label=TARGET_LABELS[t])
        left += vals
    for yi, (hh_id, row) in enumerate(top15.iterrows()):
        q1_days = int(round(row["rows"] / 48.0))
        ax2.text(
            left[yi] + 0.04,
            yi,
            f"{row['p1_wmae']:.2f} (v2:{row['v2_wmae']:.2f} | R{int(row['region'])},{q1_days}天, 風扇Q1:{row['fan_actual']:.1f}/Q23:{row['q23_fan_mean']:.1f})",
            va="center",
            fontsize=7.5,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"HH {int(h)}" for h in top15.index], fontsize=8.5)
    ax2.set_xlabel("Weighted MAE")
    ax2.set_xlim(0, max(left) * 1.66)
    ax2.set_title("View A 誤差最差前 15 戶拆解（含天數與 Q1 vs Q2–Q3 風扇均值對比）")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.suptitle("住戶級誤差集中度與異常高誤差住戶診斷 (P1 最優模型)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "04_household_concentration_and_outliers.png")

    top15_out = []
    for hh_id, row in va_hh.head(15).iterrows():
        top15_out.append({
            "household_id": int(hh_id),
            "region": f"R{int(row['region'])}",
            "q1_rows": int(row["rows"]),
            "q1_days": round(float(row["rows"] / 48.0), 1),
            "p1_wmae": round(float(row["p1_wmae"]), 4),
            "v2_wmae": round(float(row["v2_wmae"]), 4),
            "w_indoor": round(float(row["w_indoor_temperature"]), 4),
            "w_cool": round(float(row["w_cooling_energy"]), 4),
            "w_heat": round(float(row["w_heating_energy"]), 4),
            "w_fan": round(float(row["w_fan_energy"]), 4),
            "q1_fan_mean": round(float(row["fan_actual"]), 2),
            "q23_fan_mean": round(float(row["q23_fan_mean"]), 2),
            "q1_heat_mean": round(float(row["heat_actual"]), 2),
        })
    return {
        "va_top10_err_share_pct": round(top10_va, 2),
        "va_top20_err_share_pct": round(top20_va, 2),
        "vc_top20_err_share_pct": round(top20_vc, 2),
        "top15_va_households": top15_out,
    }


def _assign_regimes(train: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Assign mutually exclusive physical operating regimes and ±1h setpoint transition mask."""
    c = df["cooling_energy"]
    h = df["heating_energy"]
    f = df["fan_energy"]
    reg = np.full(len(df), "僅開風扇", dtype=object)
    reg[(c == 0) & (h == 0) & (f == 0)] = "全關 (All Off)"
    reg[(c > 0) & (h == 0)] = "製冷啟動 (Cool)"
    reg[(h > 0) & (c == 0)] = "製暖啟動 (Heat)"
    reg[(c > 0) & (h > 0)] = "雙開瞬間"

    tr_ord = train[["household_id", "timestamp", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]].copy()
    tr_ord["_ts"] = pd.to_datetime(tr_ord["timestamp"], utc=True)
    tr_ord = tr_ord.sort_values(["household_id", "_ts"])
    prev = tr_ord["_ts"].groupby(tr_ord["household_id"]).diff().eq(pd.Timedelta(minutes=30))
    chg = (
        (tr_ord["Indoor_CoolSetpoint"].groupby(tr_ord["household_id"]).diff().fillna(0.0) != 0.0)
        | (tr_ord["Indoor_HeatSetpoint"].groupby(tr_ord["household_id"]).diff().fillna(0.0) != 0.0)
    ) & prev
    near_chg = pd.Series(False, index=tr_ord.index)
    seg = (~prev).cumsum()
    for shift_k in (-2, -1, 0, 1, 2):
        near_chg |= chg.groupby(seg).shift(shift_k, fill_value=False)
    return pd.Series(reg, index=df.index), near_chg.loc[df.index]


def plot_05_regimes_and_zero_inflation(train: pd.DataFrame, va_df: pd.DataFrame, vc_df: pd.DataFrame) -> dict:
    """Plot regime error shares, zero-inflation FP/FN/active decomposition, tau sweep, and fan calibration."""
    va_reg, va_sp_near = _assign_regimes(train, va_df)
    regime_names = ["全關 (All Off)", "僅開風扇", "製冷啟動 (Cool)", "製暖啟動 (Heat)"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))

    # Panel A: Regime breakdown on Q1 (row share vs error share + p1 vs v2 WMAE)
    ax_a = axes[0, 0]
    row_shares, err_shares_p1, wmae_v2, wmae_p1 = [], [], [], []
    tot_err_p1 = float(va_df["p1_calib_core_col07__werr"].sum())
    regime_dict = {}
    for rn in regime_names:
        m = va_reg == rn
        rs = float(m.mean() * 100.0)
        es = float(va_df.loc[m, "p1_calib_core_col07__werr"].sum() / tot_err_p1 * 100.0)
        wv2 = float(va_df.loc[m, "v2_nodoy_reg__werr"].mean())
        wp1 = float(va_df.loc[m, "p1_calib_core_col07__werr"].mean())
        row_shares.append(rs)
        err_shares_p1.append(es)
        wmae_v2.append(wv2)
        wmae_p1.append(wp1)
        regime_dict[rn] = {"row_pct": round(rs, 2), "err_pct": round(es, 2), "v2_wmae": round(wv2, 4), "p1_wmae": round(wp1, 4)}

    sp_rs = float(va_sp_near.mean() * 100.0)
    sp_es = float(va_df.loc[va_sp_near, "p1_calib_core_col07__werr"].sum() / tot_err_p1 * 100.0)
    sp_v2 = float(va_df.loc[va_sp_near, "v2_nodoy_reg__werr"].mean())
    sp_p1 = float(va_df.loc[va_sp_near, "p1_calib_core_col07__werr"].mean())
    regime_dict["Setpoint切換(±1h)"] = {"row_pct": round(sp_rs, 2), "err_pct": round(sp_es, 2), "v2_wmae": round(sp_v2, 4), "p1_wmae": round(sp_p1, 4)}

    x_a = np.arange(len(regime_names) + 1)
    lbls_a = [f"{rn}\n(樣本{rs:.0f}%/誤差{es:.0f}%)" for rn, rs, es in zip(regime_names, row_shares, err_shares_p1)] + [f"排程切換±1h\n(樣本{sp_rs:.0f}%/誤差{sp_es:.0f}%)"]
    ax_a.bar(x_a - 0.18, wmae_v2 + [sp_v2], width=0.35, color="#2980b9", label="v2_nodoy_reg")
    ax_a.bar(x_a + 0.18, wmae_p1 + [sp_p1], width=0.35, color="#c0392b", label="p1_calib_core_col07")
    for xi, (yv2, yp1) in enumerate(zip(wmae_v2 + [sp_v2], wmae_p1 + [sp_p1])):
        ax_a.text(xi + 0.18, yp1 + 0.06, f"{yp1:.2f}", ha="center", fontsize=8, color="#922b21", fontweight="bold")
    ax_a.set_ylim(0, max(wmae_v2 + [sp_v2] + wmae_p1 + [sp_p1]) * 1.24)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(lbls_a, fontsize=8.0)
    ax_a.set_ylabel("Weighted MAE")
    ax_a.set_title("A. 物理運行狀態誤差拆解（View A Q1）")
    ax_a.legend(loc="upper left", frameon=True, facecolor="white")

    # Panel B: Zero-inflation error share decomposition for cool, heat, fan on View A & View C
    ax_b = axes[0, 1]
    e_targets = ["cooling_energy", "heating_energy", "fan_energy"]
    pairs = [("VA", va_df, t) for t in e_targets] + [("VC", vc_df, t) for t in e_targets]
    fp_shares, fn_shares, act_shares = [], [], []
    zero_decomp = {}
    for vw, df, t in pairs:
        y_raw = df[t].to_numpy()
        p_raw = df[f"p1_calib_core_col07__{t}"].to_numpy()
        valid = np.isfinite(y_raw) & np.isfinite(p_raw)
        y = y_raw[valid]
        p = p_raw[valid]
        err = np.abs(y - p)
        tot = float(err.sum())
        m_fp = (y == 0) & (p > 0)
        m_fn = (y > 0) & (p < 0.5)
        m_act = (y > 0) & (p >= 0.5)
        fp_s = float(err[m_fp].sum() / tot * 100.0)
        fn_s = float(err[m_fn].sum() / tot * 100.0)
        ac_s = float(err[m_act].sum() / tot * 100.0)
        fp_shares.append(fp_s)
        fn_shares.append(fn_s)
        act_shares.append(ac_s)
        zero_decomp[f"{vw}_{t}"] = {"fp_pct": round(fp_s, 1), "fn_pct": round(fn_s, 1), "active_pct": round(ac_s, 1)}

    xb = np.arange(len(pairs))
    ax_b.bar(xb, fp_shares, width=0.56, color="#e74c3c", label="誤報啟動 (實際=0, 預測>0)")
    ax_b.bar(xb, fn_shares, bottom=fp_shares, width=0.56, color="#f39c12", label="漏報啟動 (實際>0, 預測<0.5)")
    bot2 = np.asarray(fp_shares) + np.asarray(fn_shares)
    ax_b.bar(xb, act_shares, bottom=bot2, width=0.56, color="#3498db", label="皆啟動強度誤差 (實際>0, 預測>=0.5)")
    for xi, (a, b, c) in enumerate(zip(fp_shares, fn_shares, act_shares)):
        if a > 8:
            ax_b.text(xi, a / 2, f"{a:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if b > 8:
            ax_b.text(xi, a + b / 2, f"{b:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if c > 8:
            ax_b.text(xi, a + b + c / 2, f"{c:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax_b.axvline(2.5, color="#34495e", ls="--", lw=1.1, alpha=0.6)
    ax_b.set_ylim(0, 122)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"{vw}\n{t.split('_')[0]}" for vw, _, t in pairs], fontsize=8.3)
    ax_b.set_ylabel("佔該目標總 MAE 比例（%）")
    ax_b.set_title("B. 零膨脹誤報／漏報 vs 強度誤差拆解 (P1)")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.6, frameon=True, facecolor="white")

    # Panel C: Post-processing zero-threshold tau sweep
    ax_c = axes[1, 0]
    taus = np.round(np.arange(0.0, 2.01, 0.05), 2)
    pp_summary = {}
    c_vals_all: list[float] = []
    for t, col_c in zip(e_targets, ["#1abc9c", "#e67e22", "#9b59b6"]):
        y_va_raw = va_df[t].to_numpy()
        p_va_raw = va_df[f"p1_calib_core_col07__{t}"].to_numpy()
        m_va = np.isfinite(y_va_raw) & np.isfinite(p_va_raw)
        y_va, p_va = y_va_raw[m_va], p_va_raw[m_va]

        y_vc_raw = vc_df[t].to_numpy()
        p_vc_raw = vc_df[f"p1_calib_core_col07__{t}"].to_numpy()
        m_vc = np.isfinite(y_vc_raw) & np.isfinite(p_vc_raw)
        y_vc, p_vc = y_vc_raw[m_vc], p_vc_raw[m_vc]

        base_va = float(np.mean(np.abs(y_va - p_va)))
        base_vc = float(np.mean(np.abs(y_vc - p_vc)))
        d_va = [float(np.mean(np.abs(y_va - np.where(p_va < tau, 0.0, p_va))) - base_va) for tau in taus]
        d_vc = [float(np.mean(np.abs(y_vc - np.where(p_vc < tau, 0.0, p_vc))) - base_vc) for tau in taus]
        c_vals_all.extend(d_va + d_vc)
        ax_c.plot(taus, d_va, lw=2.0, color=col_c, label=f"VA {t.split('_')[0]}")
        ax_c.plot(taus, d_vc, lw=1.6, ls="--", color=col_c, alpha=0.75, label=f"VC {t.split('_')[0]}")
        best_va_i = int(np.argmin(d_va))
        best_vc_i = int(np.argmin(d_vc))
        pp_summary[t] = {
            "best_va_tau": float(taus[best_va_i]),
            "best_va_delta": round(d_va[best_va_i], 5),
            "best_vc_tau": float(taus[best_vc_i]),
            "best_vc_delta": round(d_vc[best_vc_i], 5),
        }
    c_lo, c_hi = min(c_vals_all), max(c_vals_all)
    c_span = max(c_hi - c_lo, 1e-4)
    ax_c.set_ylim(c_lo - 0.08 * c_span, c_hi + 0.30 * c_span)
    ax_c.axhline(0.0, color="#2c3e50", lw=1.0, ls=":")
    ax_c.set_xlabel("極小值歸零門檻 tau (Pred < tau → 0)")
    ax_c.set_ylabel("MAE 變化量 (ΔMAE)")
    ax_c.set_title("C. 後處理極小值歸零門檻掃描 (View A 實線 / View C 虛線)")
    ax_c.legend(loc="upper left", ncol=3, fontsize=7.6, frameon=True, facecolor="white")

    # Panel D: Fan energy true vs P1 predicted histogram & calibration
    ax_d = axes[1, 1]
    y_fan_raw = va_df["fan_energy"].to_numpy()
    p_fan_raw = va_df["p1_calib_core_col07__fan_energy"].to_numpy()
    m_fan = np.isfinite(y_fan_raw) & np.isfinite(p_fan_raw)
    y_fan = y_fan_raw[m_fan]
    p_fan = p_fan_raw[m_fan]
    bins_f = np.linspace(0, 30, 31)
    ax_d.hist(np.clip(y_fan, 0, 30), bins=bins_f, density=True, alpha=0.45, color="#34495e", label="Q1 真實風扇分佈")
    ax_d.hist(np.clip(p_fan, 0, 30), bins=bins_f, density=True, alpha=0.45, color="#9b59b6", label="P1 預測風扇分佈")
    ax_d.set_xlabel("fan_energy (0–30)")
    ax_d.set_ylabel("密度")
    ax_d.set_title("D. 風扇雙峰分佈 vs P1 模型平滑縮水現象 (Q1)")
    ax_d.legend(loc="upper right", frameon=True, facecolor="white")

    # Upper-bound clipping audit
    ub_va = {}
    ub_vc = {}
    for t, cap in [("cooling_energy", 60.0), ("heating_energy", 60.0), ("fan_energy", 30.0)]:
        y_a = va_df[t].to_numpy()
        p_a = va_df[f"p1_calib_core_col07__{t}"].to_numpy()
        ma = np.isfinite(y_a) & np.isfinite(p_a)
        y_c = vc_df[t].to_numpy()
        p_c = vc_df[f"p1_calib_core_col07__{t}"].to_numpy()
        mc = np.isfinite(y_c) & np.isfinite(p_c)
        ub_va[t] = round(float(np.mean(np.abs(y_a[ma] - np.minimum(p_a[ma], cap))) - np.mean(np.abs(y_a[ma] - p_a[ma]))), 6)
        ub_vc[t] = round(float(np.mean(np.abs(y_c[mc] - np.minimum(p_c[mc], cap))) - np.mean(np.abs(y_c[mc] - p_c[mc]))), 6)

    fig.suptitle("物理狀態、零膨脹誤差拆解與風扇雙峰分佈診斷", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "05_regime_and_zero_inflation_diagnosis.png")
    return {"regimes": regime_dict, "zero_decomp": zero_decomp, "tau_sweep": pp_summary, "upper_clip_delta": {"va": ub_va, "vc": ub_vc}}


def plot_06_timeseries(va_df: pd.DataFrame) -> dict:
    """Plot 5-day timeseries for worst fan, heating, and indoor_temperature Q1 households."""
    picks = []
    used_hh = set()
    win_steps = 5 * 48
    hh_counts = va_df.groupby("household_id").size()
    eligible_hh = set(int(h) for h, cnt in hh_counts.items() if cnt >= win_steps)
    for t, label_t in [("fan_energy", "風扇誤差最差住戶"), ("heating_energy", "暖氣誤差最差住戶"), ("indoor_temperature", "室溫誤差最差住戶(≥5天)")]:
        hh_mae = va_df.groupby("household_id").apply(
            lambda s, col=t: float((s[col] - s[f"p1_calib_core_col07__{col}"]).abs().mean()),
            include_groups=False,
        ).sort_values(ascending=False)
        chosen = next(int(h) for h in hh_mae.index if int(h) not in used_hh and int(h) in eligible_hh)
        used_hh.add(chosen)
        sub = va_df.loc[va_df["household_id"] == chosen].sort_values("ts").copy()
        sub["_err"] = (sub[t] - sub[f"p1_calib_core_col07__{t}"]).abs()
        if len(sub) > win_steps:
            roll = sub["_err"].rolling(win_steps, min_periods=win_steps).mean()
            end_pos = int(np.nanargmax(roll.to_numpy()))
            sub = sub.iloc[end_pos - win_steps + 1 : end_pos + 1]
        picks.append((chosen, t, label_t, float(hh_mae.loc[chosen]), sub))

    fig, axes = plt.subplots(3, 1, figsize=(15.5, 10.8))
    picked_info = {}
    for ax, (hh, t, label_t, mae_v, sub) in zip(axes, picks):
        ax.plot(sub["ts"], sub[t], lw=1.7, color="#1f2d3d", label="真實值 (Actual)")
        ax.plot(sub["ts"], sub[f"v2_nodoy_reg__{t}"], lw=1.3, ls="--", color="#2980b9", alpha=0.85, label="v2_nodoy_reg")
        ax.plot(sub["ts"], sub[f"p1_calib_core_col07__{t}"], lw=1.4, color="#c0392b", alpha=0.9, label="p1_calib_core_col07")

        ax_r = ax.twinx()
        ax_r.plot(sub["ts"], sub["Outdoor_Temperature"], lw=1.0, ls=":", color="#27ae60", alpha=0.75, label="室外溫度 (°F)")
        if t == "indoor_temperature":
            ax_r.plot(sub["ts"], sub["Indoor_HeatSetpoint"], lw=0.9, ls="-.", color="#e67e22", alpha=0.75, label="暖氣設定 (°F)")
        ax_r.set_ylabel("溫度 (°F)", color="#27ae60")
        ax_r.spines["top"].set_visible(False)

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_ylabel(t)
        reg = int(sub["region"].iloc[0])
        ax.set_title(f"{label_t}：HH {hh} (R{reg}, Q1 {t} MAE = {mae_v:.3f}) — 最差連續 5 日時序")
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + (ymax - ymin) * 0.26)
        ymin_r, ymax_r = ax_r.get_ylim()
        ax_r.set_ylim(ymin_r, ymax_r + (ymax_r - ymin_r) * 0.24)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=5, fontsize=8.0, frameon=True, facecolor="white")
        picked_info[t] = {"household_id": hh, "region": f"R{reg}", "q1_target_mae": round(mae_v, 4)}

    fig.suptitle("代表性高誤差住戶 5 日預測曲線對比（Actual vs P0 vs P1）", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "06_worst_household_timeseries_and_gaps.png")
    return picked_info


def run_missing_piece_audits(
    train: pd.DataFrame,
    test: pd.DataFrame,
    va_df: pd.DataFrame,
    metas: dict[str, dict],
    region_map: dict[int, int],
) -> dict:
    """Run Audits A, B, D (Cross-season priors, Test Q4 Q1-vs-non-Q1 parity, feature gain share)."""
    # Audit A: Q2-Q3 household priors vs Q1 actuals & residuals
    q23 = train.loc[pd.to_datetime(train["timestamp"], utc=True) >= "2017-04-01"].copy()
    q23["hvac_off"] = (q23["cooling_energy"] == 0) & (q23["heating_energy"] == 0)
    q23["fan_only"] = q23["hvac_off"] & (q23["fan_energy"] > 0)
    q23["in_minus_heat_sp"] = q23["indoor_temperature"] - q23["Indoor_HeatSetpoint"]
    q23["cool_delta"] = q23["Outdoor_Temperature"] - q23["Indoor_CoolSetpoint"]

    hh_priors = pd.DataFrame(index=sorted(va_df["household_id"].unique()))
    hh_priors["q23_fan_only_rate"] = q23.groupby("household_id")["fan_only"].mean()
    hh_priors["q23_fan_when_off"] = q23.loc[q23["hvac_off"]].groupby("household_id")["fan_energy"].mean()
    hh_priors["q23_fan_mean"] = q23.groupby("household_id")["fan_energy"].mean()
    hh_priors["q23_in_minus_hsp_med"] = q23.groupby("household_id")["in_minus_heat_sp"].median()
    hh_priors["q23_cool_per_deg"] = (
        q23.loc[q23["cool_delta"] > 2.0]
        .assign(cpd=lambda d: d["cooling_energy"] / d["cool_delta"])
        .groupby("household_id")["cpd"]
        .mean()
    )

    hh_q1 = pd.DataFrame(index=hh_priors.index)
    hh_q1["q1_fan_actual"] = va_df.groupby("household_id")["fan_energy"].mean()
    hh_q1["q1_fan_resid"] = va_df.groupby("household_id").apply(
        lambda s: float((s["fan_energy"] - s["p1_calib_core_col07__fan_energy"]).mean()), include_groups=False
    )
    hh_q1["q1_fan_mae"] = va_df.groupby("household_id").apply(
        lambda s: float((s["fan_energy"] - s["p1_calib_core_col07__fan_energy"]).abs().mean()), include_groups=False
    )
    hh_q1["q1_in_resid"] = va_df.groupby("household_id").apply(
        lambda s: float((s["indoor_temperature"] - s["p1_calib_core_col07__indoor_temperature"]).mean()), include_groups=False
    )
    hh_q1["q1_cool_mae"] = va_df.groupby("household_id").apply(
        lambda s: float((s["cooling_energy"] - s["p1_calib_core_col07__cooling_energy"]).abs().mean()), include_groups=False
    )
    merged_a = pd.concat([hh_priors, hh_q1], axis=1)

    audit_a = {}
    pairs_a = [
        ("q23_fan_when_off", "q1_fan_actual"),
        ("q23_fan_when_off", "q1_fan_resid"),
        ("q23_fan_when_off", "q1_fan_mae"),
        ("q23_fan_only_rate", "q1_fan_actual"),
        ("q23_fan_only_rate", "q1_fan_resid"),
        ("q23_fan_only_rate", "q1_fan_mae"),
        ("q23_in_minus_hsp_med", "q1_in_resid"),
        ("q23_cool_per_deg", "q1_cool_mae"),
    ]
    for x_col, y_col in pairs_a:
        sub = merged_a[[x_col, y_col]].dropna()
        r_p = float(sub[x_col].corr(sub[y_col]))
        r_s = float(spearmanr(sub[x_col], sub[y_col]).statistic)
        audit_a[f"{x_col}__vs__{y_col}"] = {"pearson": round(r_p, 4), "spearman": round(r_s, 4), "n": int(len(sub))}

    # Audit B: Test Q4 parity between Q1 households (66) vs non-Q1 households (134) within region & 30-50°F
    q1_hh_set = set(int(h) for h in va_df["household_id"].unique())
    sub_v2 = pd.read_csv(ROOT / "submissions/lightgbm_v2_nodoy_reg_region_load_5fold_taes.csv")
    sub_p1 = pd.read_csv(ROOT / "submissions/lightgbm_p1_all4_v2_nodoy_reg_5fold_taes.csv")
    te_full = test[["id", "household_id", "Outdoor_Temperature", "Indoor_HeatSetpoint"]].merge(sub_v2, on="id", validate="one_to_one")
    te_full = te_full.merge(sub_p1, on="id", suffixes=("_v2", "_p1"), validate="one_to_one")
    te_full["region"] = te_full["household_id"].map(region_map)
    te_full["has_q1"] = te_full["household_id"].isin(q1_hh_set)

    cold_band = te_full.loc[(te_full["Outdoor_Temperature"] >= 30.0) & (te_full["Outdoor_Temperature"] <= 50.0)]
    audit_b = {"cold_band_30_50F_by_region": {}, "overall_all_q4": {}}
    for grp_lbl, grp_df in [("all_q4", te_full), ("cold_30_50F", cold_band)]:
        y_q1 = grp_df.loc[grp_df["has_q1"]]
        y_nq = grp_df.loc[~grp_df["has_q1"]]
        audit_b["overall_all_q4"][grp_lbl] = {
            "out_temp_q1": round(float(y_q1["Outdoor_Temperature"].mean()), 2),
            "out_temp_nonq1": round(float(y_nq["Outdoor_Temperature"].mean()), 2),
            "p1_heat_q1": round(float(y_q1["heating_energy_p1"].mean()), 3),
            "p1_heat_nonq1": round(float(y_nq["heating_energy_p1"].mean()), 3),
            "p1_fan_q1": round(float(y_q1["fan_energy_p1"].mean()), 3),
            "p1_fan_nonq1": round(float(y_nq["fan_energy_p1"].mean()), 3),
            "p1_in_q1": round(float(y_q1["indoor_temperature_p1"].mean()), 3),
            "p1_in_nonq1": round(float(y_nq["indoor_temperature_p1"].mean()), 3),
        }

    for r in range(2, 9):
        sub_r = cold_band.loc[cold_band["region"] == r]
        if len(sub_r) == 0:
            continue
        yq = sub_r.loc[sub_r["has_q1"]]
        yn = sub_r.loc[~sub_r["has_q1"]]
        if len(yq) == 0 or len(yn) == 0:
            continue
        audit_b["cold_band_30_50F_by_region"][f"R{r}"] = {
            "n_q1_hh": int(yq["household_id"].nunique()),
            "n_nonq1_hh": int(yn["household_id"].nunique()),
            "out_q1": round(float(yq["Outdoor_Temperature"].mean()), 2),
            "out_nonq1": round(float(yn["Outdoor_Temperature"].mean()), 2),
            "p1_heat_q1": round(float(yq["heating_energy_p1"].mean()), 3),
            "p1_heat_nonq1": round(float(yn["heating_energy_p1"].mean()), 3),
            "p1_fan_q1": round(float(yq["fan_energy_p1"].mean()), 3),
            "p1_fan_nonq1": round(float(yn["fan_energy_p1"].mean()), 3),
            "p1_in_q1": round(float(yq["indoor_temperature_p1"].mean()), 3),
            "p1_in_nonq1": round(float(yn["indoor_temperature_p1"].mean()), 3),
        }

    # Audit D: Feature Gain Concentration for P1
    fi_p1 = metas["p1_calib_core_col07"]["feature_importance_gain"]
    audit_d = {}
    for t in TARGETS:
        tot = fi_p1[t]["total_gain"]
        all_g = fi_p1[t]["all_gains"]
        s1_gain = sum(v for k, v in all_g.items() if k.startswith("s1_"))
        hh_gain = all_g.get("household_id", 0.0)
        hh_prof_gain = sum(
            v for k, v in all_g.items()
            if k.startswith("hh_") or k.endswith("_rel_hh")
        )
        audit_d[t] = {
            "household_id_pct": round(hh_gain / tot * 100.0, 2) if tot > 0 else 0.0,
            "hh_profile_pct": round(hh_prof_gain / tot * 100.0, 2) if tot > 0 else 0.0,
            "stage1_pct": round(s1_gain / tot * 100.0, 2) if tot > 0 else 0.0,
            "top10": fi_p1[t]["top25"][:10],
        }

    return {"audit_a_cross_season_priors": audit_a, "audit_b_test_q4_parity": audit_b, "audit_d_feature_gains": audit_d}


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-dimensional error diagnosis & figures.")
    parser.add_argument("--diag-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    setup_style()
    diag_dir = Path(args.diag_dir)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)

    va_df, vc_df, metas = _build_eval_frames(train, region_map, diag_dir)
    print("Loaded 3 milestone OOFs:", {m: metas[m]["view_a_scores"]["weighted_mae"] for m in MODEL_ORDER}, flush=True)

    summary = {
        "model_scores": {
            m: {"view_a": metas[m]["view_a_scores"], "view_c": metas[m]["view_c_scores"]}
            for m in MODEL_ORDER
        },
        "fig01_progression": plot_01_progression(va_df, vc_df, metas),
        "fig02_regions": plot_02_regions(va_df, vc_df, test, region_map),
        "fig03_temp_bins": plot_03_temp_bins(va_df, test),
        "fig04_households": plot_04_households(train, va_df, vc_df, region_map),
        "fig05_regimes": plot_05_regimes_and_zero_inflation(train, va_df, vc_df),
        "fig06_timeseries": plot_06_timeseries(va_df),
        "audits": run_missing_piece_audits(train, test, va_df, metas, region_map),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved full diagnostic JSON to {out_path}")
    print("\n=== AUDIT A: CROSS-SEASON HOUSEHOLD TARGET PRIORS (Q2-Q3 vs Q1) ===")
    print(json.dumps(summary["audits"]["audit_a_cross_season_priors"], indent=2, ensure_ascii=False))
    print("\n=== AUDIT B: TEST Q4 PARITY (Q1 vs NON-Q1 HOUSEHOLDS) ===")
    print(json.dumps(summary["audits"]["audit_b_test_q4_parity"], indent=2, ensure_ascii=False))
    print("\n=== AUDIT C: POST-PROCESSING TAU & UPPER CLIP ===")
    print(json.dumps({"tau_sweep": summary["fig05_regimes"]["tau_sweep"], "upper_clip": summary["fig05_regimes"]["upper_clip_delta"]}, indent=2))
    print("\n=== AUDIT D: FEATURE GAIN CONCENTRATION (P1) ===")
    for t, vals in summary["audits"]["audit_d_feature_gains"].items():
        print(f"  {t:18s}: hh_id={vals['household_id_pct']}%, hh_prof={vals['hh_profile_pct']}%, s1={vals['stage1_pct']}% | top5={[x['feature'] for x in vals['top10'][:5]]}")


if __name__ == "__main__":
    main()
