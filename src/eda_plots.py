"""Generate 9 Traditional Chinese EDA visualizations for the HVAC regression dataset."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


DATA_DIR = Path("data/raw")
OUT_DIR = Path("communications/eda/figures")
DPI = 160

TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
NUM_FEATURES = [
    "Indoor_CoolSetpoint",
    "Indoor_HeatSetpoint",
    "Outdoor_Temperature",
    "Outdoor_Humidity",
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
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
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


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test CSVs with UTC timestamps."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    train["timestamp"] = pd.to_datetime(train["timestamp"], utc=True)
    test["timestamp"] = pd.to_datetime(test["timestamp"], utc=True)
    return train, test


def get_household_quarter_groups(train: pd.DataFrame) -> pd.Series:
    """Classify each household by quarters present in train (Q1,Q2,Q3 / Q2,Q3 / Q3)."""
    q = (train["timestamp"].dt.month - 1) // 3 + 1
    tmp = pd.DataFrame({"household_id": train["household_id"], "q": q})
    return tmp.groupby("household_id")["q"].apply(
        lambda s: ",".join(f"Q{x}" for x in sorted(s.unique()))
    )


def plot_01_panel_coverage(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Chart 01: Monthly active households + staggered-start panel raster."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.05, 1.2]})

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
    monthly["cov_pct"] = monthly["rows"] / (days * 48 * 200) * 100

    x = np.arange(len(monthly))
    colors = ["#2b7bba" if s == "Train" else "#e67e22" for s in monthly["split"]]
    ax1 = axes[0]
    bars = ax1.bar(x, monthly["hh"], color=colors, alpha=0.85, width=0.72)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{m.month}月" for m in monthly.index.to_timestamp()], rotation=30)
    ax1.set_ylabel("活躍住戶數（戶）")
    ax1.set_xlabel("月份（2017 年）")
    ax1.set_ylim(0, 232)
    ax1.set_title("各月份活躍住戶數與網格覆蓋率")
    for bar, h in zip(bars, monthly["hh"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h}", ha="center", va="bottom", fontsize=8)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, monthly["cov_pct"], color="#1b2631", marker="o", lw=2)
    ax1_r.set_ylabel("全網格覆蓋率（%）")
    ax1_r.set_ylim(0, 115)
    ax1_r.grid(False)

    handles = [
        Patch(facecolor="#2b7bba", alpha=0.85, label="Train 活躍戶數"),
        Patch(facecolor="#e67e22", alpha=0.85, label="Test 活躍戶數"),
        Line2D([0], [0], color="#1b2631", marker="o", lw=2, label="時間網格覆蓋率 (%)"),
    ]
    ax1.legend(handles=handles, loc="upper left")

    ax2 = axes[1]
    q_groups = get_household_quarter_groups(train)
    span = train.groupby("household_id")["timestamp"].agg(["min", "max"])
    span["q_group"] = q_groups
    span = span.sort_values("min").reset_index()

    q_colors = {"Q1,Q2,Q3": "#1b9e77", "Q2,Q3": "#386cb0", "Q3": "#d95f02"}
    q_labels = {
        "Q1,Q2,Q3": "Q1,Q2,Q3（66 戶，含冬季）",
        "Q2,Q3": "Q2,Q3（67 戶，無冬季）",
        "Q3": "Q3（67 戶，僅夏末/初秋）",
    }
    t0 = train["timestamp"].min()
    span["start_day"] = (span["min"] - t0).dt.total_seconds() / 86400.0
    span["dur_day"] = (span["max"] - span["min"]).dt.total_seconds() / 86400.0 + 1 / 48.0

    for qg, sub in span.groupby("q_group", sort=False):
        ax2.barh(
            sub.index,
            sub["dur_day"],
            left=sub["start_day"],
            height=0.95,
            color=q_colors[qg],
            alpha=0.85,
            label=q_labels[qg],
        )
    train_end_day = (train["timestamp"].max() - t0).total_seconds() / 86400.0
    test_end_day = (test["timestamp"].max() - t0).total_seconds() / 86400.0
    ax2.axvspan(train_end_day, test_end_day, color="#f39c12", alpha=0.18, label="Test 期間（Q4，全 200 戶）")
    ax2.axvline(train_end_day, color="#c0392b", ls="--", lw=1.3)

    month_starts = pd.date_range("2017-01-01", "2018-01-01", freq="MS", tz="UTC")
    tick_days = [(m - t0).total_seconds() / 86400.0 for m in month_starts]
    ax2.set_xticks(tick_days)
    ax2.set_xticklabels([f"{m.month}月" for m in month_starts], fontsize=8)
    ax2.set_yticks([0, 50, 100, 150, 199])
    ax2.set_yticklabels(["1", "50", "100", "150", "200"])
    ax2.set_xlabel("2017 年月份時間軸")
    ax2.set_ylabel("住戶排序（依首次出現時間由早到晚）")
    ax2.set_title("200 戶階梯式加入覆蓋圖（無內部斷點）")
    ax2.legend(loc="lower left", fontsize=8)

    fig.suptitle("圖 1：資料面板時間覆蓋與住戶階梯式加入結構")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_panel_coverage.png", dpi=DPI)
    plt.close(fig)


def plot_02_outdoor_temp_shift_ood(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Chart 02: Seasonal Outdoor_Temperature shift and per-household cold-OOD rate."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    ax1 = axes[0]
    tr_q = (train["timestamp"].dt.month - 1) // 3 + 1
    bins = np.linspace(-20, 115, 55)
    series = [
        ("Train Q1 (1–3月)", train.loc[tr_q == 1, "Outdoor_Temperature"].dropna(), "#2b7bba", "-"),
        ("Train Q2 (4–6月)", train.loc[tr_q == 2, "Outdoor_Temperature"].dropna(), "#27ae60", "-"),
        ("Train Q3 (7–9月)", train.loc[tr_q == 3, "Outdoor_Temperature"].dropna(), "#e74c3c", "-"),
        ("Test Q4 (10–12月)", test["Outdoor_Temperature"].dropna(), "#1f2d3d", "--"),
    ]
    for label, s, col, ls in series:
        hist, edges = np.histogram(s.to_numpy(), bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax1.plot(centers, hist, label=f"{label} (均值 {s.mean():.1f}°F)", color=col, ls=ls, lw=2.1)
        if label.startswith("Test"):
            ax1.fill_between(centers, hist, color=col, alpha=0.10)

    g_min = train["Outdoor_Temperature"].min()
    ax1.axvline(g_min, color="#8e44ad", ls=":", lw=1.5, label=f"Train 全域最低溫 ({g_min:.0f}°F)")
    ax1.set_xlabel("室外溫度 Outdoor_Temperature (°F)")
    ax1.set_ylabel("機率密度")
    ax1.set_title("各季度室外溫度分佈對比（Test Q4 最接近 Q1 且更冷）")
    ax1.legend(loc="upper left", fontsize=8)

    ax2 = axes[1]
    q_groups = get_household_quarter_groups(train)
    hh_min = train.groupby("household_id")["Outdoor_Temperature"].min()
    te_joined = test[["household_id", "Outdoor_Temperature"]].join(hh_min.rename("tr_min"), on="household_id")
    te_joined["below_min"] = te_joined["Outdoor_Temperature"] < te_joined["tr_min"]
    hh_ood_pct = te_joined.groupby("household_id")["below_min"].mean() * 100.0
    ood_df = pd.DataFrame({"ood_pct": hh_ood_pct, "q_group": q_groups})

    q_order = ["Q1,Q2,Q3", "Q2,Q3", "Q3"]
    q_colors = {"Q1,Q2,Q3": "#1b9e77", "Q2,Q3": "#386cb0", "Q3": "#d95f02"}
    bins_ood = np.linspace(0, 100, 26)
    data_list = [ood_df.loc[ood_df["q_group"] == qg, "ood_pct"].to_numpy() for qg in q_order]
    labels_list = [
        f"{qg} (均值 {ood_df.loc[ood_df['q_group'] == qg, 'ood_pct'].mean():.1f}%)"
        for qg in q_order
    ]
    ax2.hist(
        data_list,
        bins=bins_ood,
        stacked=True,
        color=[q_colors[q] for q in q_order],
        label=labels_list,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )
    overall_pct = te_joined["below_min"].mean() * 100.0
    ax2.axvline(overall_pct, color="#c0392b", ls="--", lw=1.6, label=f"全體 Test 平均 ({overall_pct:.2f}%)")
    ax2.set_xlabel("Test 低於該戶訓練最低溫的樣本比例（%）")
    ax2.set_ylabel("住戶數（戶）")
    ax2.set_title("各戶 Test 冷季 OOD 比例分佈（依訓練覆蓋季度分組）")
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle("圖 2：跨季節室外溫度偏移與單戶冷季外推（OOD）分析")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_outdoor_temp_shift_ood.png", dpi=DPI)
    plt.close(fig)


def plot_03_monthly_targets_zero_rate(train: pd.DataFrame) -> None:
    """Chart 03: Monthly target means and energy zero rates."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    tr = train.copy()
    tr["month"] = tr["timestamp"].dt.tz_localize(None).dt.to_period("M")
    m_mean = tr.groupby("month")[TARGETS].mean()
    m_zero = (
        tr.assign(
            cool_z=tr["cooling_energy"] == 0,
            heat_z=tr["heating_energy"] == 0,
            fan_z=tr["fan_energy"] == 0,
        )
        .groupby("month")[["cool_z", "heat_z", "fan_z"]]
        .mean()
        * 100.0
    )

    x = np.arange(len(m_mean))
    months_lbl = [f"{m.month}月" for m in m_mean.index.to_timestamp()]

    ax1 = axes[0]
    l1, = ax1.plot(x, m_mean["cooling_energy"], marker="o", lw=2, color="#2b7bba", label="cooling_energy 均值")
    l2, = ax1.plot(x, m_mean["heating_energy"], marker="s", lw=2, color="#e74c3c", label="heating_energy 均值")
    l3, = ax1.plot(x, m_mean["fan_energy"], marker="^", lw=2, color="#27ae60", label="fan_energy 均值")
    ax1.set_xticks(x)
    ax1.set_xticklabels(months_lbl)
    ax1.set_ylabel("平均耗能（原始單位）")
    ax1.set_xlabel("月份（2017 年）")
    ax1.set_title("各月四個目標平均值變化")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l4, = ax1_r.plot(
        x,
        m_mean["indoor_temperature"],
        marker="D",
        lw=2,
        ls="--",
        color="#8e44ad",
        label="indoor_temperature 均值 (°F，右軸)",
    )
    ax1_r.set_ylabel("平均室內溫度 (°F)")
    ax1_r.grid(False)
    ax1.legend(handles=[l1, l2, l3, l4], loc="upper left", fontsize=8)

    ax2 = axes[1]
    ax2.plot(x, m_zero["cool_z"], marker="o", lw=2.2, color="#2b7bba", label="cooling_energy 零值率")
    ax2.plot(x, m_zero["heat_z"], marker="s", lw=2.2, color="#e74c3c", label="heating_energy 零值率")
    ax2.plot(x, m_zero["fan_z"], marker="^", lw=2.2, color="#27ae60", label="fan_energy 零值率")
    ax2.set_xticks(x)
    ax2.set_xticklabels(months_lbl)
    ax2.set_ylim(25, 105)
    ax2.set_ylabel("零值比例（%）")
    ax2.set_xlabel("月份（2017 年）")
    ax2.set_title("各月耗能零值率（1 月暖氣啟動率達 42.9%，9 月僅 0.8%）")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("圖 3：Train 月度目標平均值與零膨脹率季節演變")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_monthly_targets_zero_rate.png", dpi=DPI)
    plt.close(fig)


def plot_04_target_distributions(train: pd.DataFrame) -> None:
    """Chart 04: 2x2 target distribution histograms (non-zero view for energy)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    valid = train[TARGETS].dropna()

    ax = axes[0, 0]
    s = valid["indoor_temperature"]
    ax.hist(s, bins=55, color="#8e44ad", alpha=0.80, edgecolor="white", linewidth=0.4)
    ax.axvline(s.mean(), color="#c0392b", ls="--", lw=1.6, label=f"均值 {s.mean():.2f}°F")
    ax.axvline(s.median(), color="#1b2631", ls=":", lw=1.6, label=f"中位數 {s.median():.2f}°F")
    ax.set_title("indoor_temperature 整體分佈（權重 40%）")
    ax.set_xlabel("室內溫度 (°F)")
    ax.set_ylabel("筆數")
    ax.legend()

    energy_specs = [
        ("cooling_energy", axes[0, 1], "#2b7bba", "冷氣耗能（權重 20%）"),
        ("heating_energy", axes[1, 0], "#e74c3c", "暖氣耗能（權重 20%）"),
        ("fan_energy", axes[1, 1], "#27ae60", "風扇耗能（權重 20%）"),
    ]
    for col, ax, color, title in energy_specs:
        s = valid[col]
        zero_pct = (s == 0).mean() * 100.0
        nz = s[s > 0]
        ax.hist(nz, bins=40, color=color, alpha=0.82, edgecolor="white", linewidth=0.4)
        ax.set_title(f"{col} 非零值分佈 — {title}")
        ax.set_xlabel(f"{col}（僅顯示 > 0 區間；總零值率 {zero_pct:.2f}%）")
        ax.set_ylabel("非零樣本筆數")
        ax.text(
            0.97,
            0.92,
            f"零值率：{zero_pct:.2f}%\n非零均值：{nz.mean():.2f}\n最大值：{nz.max():.1f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
        )

    fig.suptitle("圖 4：四個預測目標分佈特性（耗能僅繪製非零部分並標註零值率）")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_target_distributions.png", dpi=DPI)
    plt.close(fig)


def plot_05_physical_response_curves(train: pd.DataFrame) -> None:
    """Chart 05: Binned cool_diff & heat_diff vs mean energy and activation probability."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    df = train[
        [
            "Outdoor_Temperature",
            "Indoor_CoolSetpoint",
            "Indoor_HeatSetpoint",
            "cooling_energy",
            "heating_energy",
        ]
    ].dropna()
    df["cool_diff"] = df["Outdoor_Temperature"] - df["Indoor_CoolSetpoint"]
    df["heat_diff"] = df["Indoor_HeatSetpoint"] - df["Outdoor_Temperature"]

    specs = [
        (
            axes[0],
            "cool_diff",
            "cooling_energy",
            np.arange(-30, 36, 2),
            "#2b7bba",
            "cool_diff = 室外溫 - 冷氣設定點 (°F)",
            "冷氣溫差驅動力 vs cooling_energy",
        ),
        (
            axes[1],
            "heat_diff",
            "heating_energy",
            np.arange(-36, 56, 2),
            "#e74c3c",
            "heat_diff = 暖氣設定點 - 室外溫 (°F)",
            "暖氣溫差驅動力 vs heating_energy",
        ),
    ]

    for ax, xcol, ycol, edges, color, xlabel, title in specs:
        binned = pd.cut(df[xcol], bins=edges)
        grp = df.groupby(binned, observed=True).agg(
            n=(ycol, "size"),
            mean_e=(ycol, "mean"),
            act_rate=(ycol, lambda s: (s > 0).mean() * 100.0),
        )
        grp = grp[grp["n"] >= 200]
        centers = np.array([iv.mid for iv in grp.index])

        l1, = ax.plot(centers, grp["mean_e"], marker="o", ms=4, lw=2.1, color=color, label=f"{ycol} 均值 (左軸)")
        ax.axvline(0, color="#7f8c8d", ls="--", lw=1.2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"平均 {ycol}")
        ax.set_title(title)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        l2, = ax_r.plot(
            centers,
            grp["act_rate"],
            marker="s",
            ms=3.5,
            lw=1.8,
            ls="--",
            color="#1b2631",
            label="設備啟動率 P(energy > 0) % (右軸)",
        )
        ax_r.set_ylabel("啟動機率（%）")
        ax_r.set_ylim(-3, 105)
        ax_r.grid(False)
        ax.legend(handles=[l1, l2], loc="upper left", fontsize=8.5)

    fig.suptitle("圖 5：HVAC 物理溫差驅動力對耗能均值與啟動機率的非線性反應")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_physical_response_curves.png", dpi=DPI)
    plt.close(fig)


def plot_06_correlation_heatmap(train: pd.DataFrame) -> None:
    """Chart 06: Side-by-side Pearson and Spearman correlation heatmaps."""
    cols_df = train[TARGETS + NUM_FEATURES].copy()
    cols_df["cool_diff"] = cols_df["Outdoor_Temperature"] - cols_df["Indoor_CoolSetpoint"]
    cols_df["heat_diff"] = cols_df["Indoor_HeatSetpoint"] - cols_df["Outdoor_Temperature"]

    pearson_mat = cols_df.corr(method="pearson")[TARGETS]
    spearman_mat = cols_df.corr(method="spearman")[TARGETS]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)
    row_labels = list(pearson_mat.index)
    col_labels = list(pearson_mat.columns)

    for ax, mat, title in [
        (axes[0], pearson_mat, "Pearson 線性相關係數"),
        (axes[1], spearman_mat, "Spearman 單調等級相關係數"),
    ]:
        vals = mat.to_numpy()
        im = ax.imshow(vals, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=22, ha="right")
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels)
        ax.set_title(title)
        ax.grid(False)

        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                txt_color = "white" if abs(v) > 0.48 else "#111111"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", color=txt_color, fontsize=8.5)

    cax = fig.add_axes([0.90, 0.17, 0.018, 0.69])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("相關係數")
    fig.suptitle("圖 6：目標變數與物理特徵相關性熱圖（Pearson vs Spearman）")
    fig.subplots_adjust(left=0.16, right=0.87, top=0.86, bottom=0.17, wspace=0.06)
    fig.savefig(OUT_DIR / "06_correlation_heatmap.png", dpi=DPI)
    plt.close(fig)


def plot_07_schedule_and_diurnal(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Chart 07: Schedule distribution (Train vs Test) & Test diurnal UTC peak cohorts."""
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6))

    ax1 = axes[0]
    tr_s = train["Schedule"].fillna("NaN (缺失)")
    te_s = test["Schedule"].fillna("NaN (缺失)")
    top_cats = list(tr_s.value_counts().head(8).index)
    tr_mapped = tr_s.where(tr_s.isin(top_cats), "其他 custom_*")
    te_mapped = te_s.where(te_s.isin(top_cats), "其他 custom_*")

    order = top_cats + ["其他 custom_*"]
    tr_pct = tr_mapped.value_counts(normalize=True).reindex(order, fill_value=0) * 100.0
    te_pct = te_mapped.value_counts(normalize=True).reindex(order, fill_value=0) * 100.0

    y = np.arange(len(order))[::-1]
    h = 0.36
    ax1.barh(y + h / 2, tr_pct.values, height=h, color="#2b7bba", alpha=0.88, label="Train")
    ax1.barh(y - h / 2, te_pct.values, height=h, color="#e67e22", alpha=0.88, label="Test")
    ax1.set_yticks(y)
    ax1.set_yticklabels(order)
    ax1.set_xlabel("佔比（%）")
    ax1.set_title("Schedule 主要類別佔比對比（前三類合計約 95.4%）")
    ax1.legend(loc="lower right")

    for yi, tv, ev in zip(y, tr_pct.values, te_pct.values):
        if max(tv, ev) < 2.0:
            ax1.text(max(tv, ev) + 0.6, yi, f"{tv:.2f}% / {ev:.2f}%", va="center", fontsize=7.5)

    ax2 = axes[1]
    te_hr = test[["household_id", "Outdoor_Temperature"]].copy()
    te_hr["utc_hour"] = test["timestamp"].dt.hour
    hr_mean = te_hr.groupby(["household_id", "utc_hour"])["Outdoor_Temperature"].mean().unstack()
    peak_hr = hr_mean.idxmax(axis=1)

    cohort_map = {12: "UTC 12–13 峰值", 13: "UTC 12–13 峰值", 14: "UTC 14 峰值", 15: "UTC 15 峰值", 16: "UTC 16 峰值"}
    cohorts = peak_hr.map(cohort_map)
    cohort_colors = {
        "UTC 12–13 峰值": "#1b9e77",
        "UTC 14 峰值": "#2b7bba",
        "UTC 15 峰值": "#d95f02",
        "UTC 16 峰值": "#8e44ad",
    }
    for cname, col in cohort_colors.items():
        ids = cohorts[cohorts == cname].index
        curve = hr_mean.loc[ids].mean(axis=0)
        rel_curve = curve - curve.mean()
        ax2.plot(
            rel_curve.index,
            rel_curve.values,
            marker="o",
            ms=3.5,
            lw=2.1,
            color=col,
            label=f"{cname} ({len(ids)} 戶)",
        )
    ax2.axhline(0, color="#7f8c8d", ls=":", lw=1.0)
    ax2.set_xticks(np.arange(0, 24, 2))
    ax2.set_xlabel("UTC 小時（0–23）")
    ax2.set_ylabel("相對於各組日均溫之溫度差（°F）")
    ax2.set_title("Test 各住戶群組日週期相位差（顯示跨時區分佈）")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("圖 7：Schedule 類別分佈與跨住戶時區日週期相位分析")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "07_schedule_and_diurnal.png", dpi=DPI)
    plt.close(fig)


def plot_08_anomalies_and_missingness(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Chart 08: All-target missingness diagnostics & Cool<Heat anomaly distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    ax1 = axes[0]
    miss = train[train["indoor_temperature"].isna()].copy()
    miss["month"] = miss["timestamp"].dt.tz_localize(None).dt.to_period("M")
    all_months = pd.period_range("2017-01", "2017-09", freq="M")
    m_cnt = miss.groupby("month").size().reindex(all_months, fill_value=0)
    m_hh = miss.groupby("month")["household_id"].nunique().reindex(all_months, fill_value=0)

    x = np.arange(len(all_months))
    bars = ax1.bar(x, m_cnt.values, color="#e74c3c", alpha=0.82, width=0.65)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{m.month}月" for m in all_months.to_timestamp()])
    ax1.set_xlabel("月份（2017 年）")
    ax1.set_ylabel("目標全缺筆數（總計 1,936 筆）")
    ax1.set_title("Train 四個目標同時缺失之月份與受影響戶數")
    for bar, cnt, h_cnt in zip(bars, m_cnt.values, m_hh.values):
        if cnt > 0:
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                cnt + 8,
                f"{cnt}\n({h_cnt}戶)",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax1.set_ylim(0, max(m_cnt.values) * 1.22)

    ax2 = axes[1]
    tr_gap = (train["Indoor_HeatSetpoint"] - train["Indoor_CoolSetpoint"])[
        train["Indoor_CoolSetpoint"] < train["Indoor_HeatSetpoint"]
    ]
    te_gap = (test["Indoor_HeatSetpoint"] - test["Indoor_CoolSetpoint"])[
        test["Indoor_CoolSetpoint"] < test["Indoor_HeatSetpoint"]
    ]
    bins = np.linspace(0, 20, 41)
    ax2.hist(
        tr_gap.clip(upper=20),
        bins=bins,
        density=True,
        alpha=0.55,
        color="#2b7bba",
        label=f"Train (n={len(tr_gap):,}, 1.02%)",
    )
    ax2.hist(
        te_gap.clip(upper=20),
        bins=bins,
        density=True,
        alpha=0.55,
        color="#e67e22",
        label=f"Test (n={len(te_gap):,}, 1.01%)",
    )
    ax2.set_xlabel("HeatSetpoint - CoolSetpoint 倒掛溫差 (°F，上限截斷於 20°F)")
    ax2.set_ylabel("機率密度")
    ax2.set_title("設定點倒掛（CoolSetpoint < HeatSetpoint）溫差分佈")
    ax2.legend(loc="upper right")

    fig.suptitle("圖 8：目標缺失分佈與溫控設定點倒掛異常診斷")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "08_anomalies_and_missingness.png", dpi=DPI)
    plt.close(fig)


def select_representative_households(train: pd.DataFrame) -> list[dict]:
    """Deterministically pick 3 representative households and 7-day windows."""
    hh_stats = train.groupby("household_id").agg(
        rows=("timestamp", "size"),
        min_ts=("timestamp", "min"),
        max_ts=("timestamp", "max"),
        heat_mean=("heating_energy", "mean"),
        cool_mean=("cooling_energy", "mean"),
        fan_mean=("fan_energy", "mean"),
        heat_pos=("heating_energy", lambda s: (s > 0).mean()),
        cool_pos=("cooling_energy", lambda s: (s > 0).mean()),
    )
    q_groups = get_household_quarter_groups(train)
    hh_stats["q_group"] = q_groups

    # 1. Full 9-month household with strong winter heating + summer cooling
    full_cands = hh_stats[
        (hh_stats["q_group"] == "Q1,Q2,Q3")
        & (hh_stats["rows"] >= 13000)
        & (hh_stats["heat_pos"] > 0.03)
        & (hh_stats["cool_pos"] > 0.10)
    ].copy()
    full_cands["score"] = full_cands["heat_mean"] + full_cands["cool_mean"]
    hh1 = int(full_cands["score"].idxmax())
    sub1 = train[(train["household_id"] == hh1) & (train["timestamp"].dt.month == 2)].sort_values("timestamp")
    roll1 = sub1.set_index("timestamp")["heating_energy"].rolling("7D").mean()
    end1 = roll1.idxmax()
    start1 = end1 - pd.Timedelta(days=7)

    # 2. Q3-only short-coverage household (10-30 days = 480-1440 rows) with cooling activity
    short_cands = hh_stats[
        (hh_stats["q_group"] == "Q3")
        & (hh_stats["rows"] >= 480)
        & (hh_stats["rows"] <= 1440)
        & (hh_stats["cool_pos"] > 0.10)
    ].copy()
    hh2 = int(short_cands["cool_mean"].idxmax())
    sub2 = train[train["household_id"] == hh2].sort_values("timestamp")
    mid2 = sub2["timestamp"].iloc[len(sub2) // 2]
    start2 = max(sub2["timestamp"].min(), mid2 - pd.Timedelta(days=3.5))
    end2 = min(sub2["timestamp"].max(), start2 + pd.Timedelta(days=7))

    # 3. High-energy / multi-mode household: 7-day spring window with BOTH cooling and heating active
    multi_cands = hh_stats.drop(index=[hh1, hh2], errors="ignore")
    multi_cands = multi_cands[
        (multi_cands["heat_pos"] > 0.01) & (multi_cands["cool_pos"] > 0.05)
    ].copy()
    spring = train[
        train["household_id"].isin(multi_cands.index)
        & train["timestamp"].dt.month.isin([3, 4, 5])
    ].sort_values(["household_id", "timestamp"])

    best_score = -1.0
    hh3, start3, end3 = int(multi_cands.index[0]), spring["timestamp"].min(), spring["timestamp"].min() + pd.Timedelta(days=7)
    for hid, grp in spring.groupby("household_id"):
        if len(grp) < 336:
            continue
        s = grp.set_index("timestamp")
        c_roll = (s["cooling_energy"] > 0).astype(float).rolling(336).mean()
        h_roll = (s["heating_energy"] > 0).astype(float).rolling(336).mean()
        both_score = np.minimum(c_roll, h_roll) + 0.1 * (c_roll + h_roll)
        idx_max = both_score.idxmax()
        val = float(both_score.loc[idx_max]) if pd.notna(idx_max) else -1.0
        if val > best_score:
            best_score = val
            hh3 = int(hid)
            end3 = idx_max
            start3 = end3 - pd.Timedelta(days=7)

    return [
        {
            "hh": hh1,
            "role": f"完整 9 個月戶（ID={hh1}，冬季 7 日）",
            "q_group": str(hh_stats.loc[hh1, "q_group"]),
            "total_rows": int(hh_stats.loc[hh1, "rows"]),
            "start": start1,
            "end": end1,
        },
        {
            "hh": hh2,
            "role": f"僅 Q3 短覆蓋戶（ID={hh2}，9 月 7 日）",
            "q_group": str(hh_stats.loc[hh2, "q_group"]),
            "total_rows": int(hh_stats.loc[hh2, "rows"]),
            "start": start2,
            "end": end2,
        },
        {
            "hh": hh3,
            "role": f"冷暖交替多模式戶（ID={hh3}，春季 7 日）",
            "q_group": str(hh_stats.loc[hh3, "q_group"]),
            "total_rows": int(hh_stats.loc[hh3, "rows"]),
            "start": start3,
            "end": end3,
        },
    ]


def plot_09_sample_households_timeseries(train: pd.DataFrame) -> None:
    """Chart 09: 3 representative households over 7-day 30-min windows."""
    selections = select_representative_households(train)
    print("\nSelected representative households for Chart 09:")
    for sel in selections:
        print(
            f"  - household_id={sel['hh']} ({sel['q_group']}, total_rows={sel['total_rows']}): "
            f"{sel['start']} -> {sel['end']}"
        )

    fig, axes = plt.subplots(3, 2, figsize=(15.5, 11.5))
    for row_idx, sel in enumerate(selections):
        w = train[
            (train["household_id"] == sel["hh"])
            & (train["timestamp"] >= sel["start"])
            & (train["timestamp"] <= sel["end"])
        ].sort_values("timestamp")
        ts = w["timestamp"].dt.tz_localize(None)

        ax_t = axes[row_idx, 0]
        ax_t.plot(ts, w["Outdoor_Temperature"], color="#7f8c8d", lw=1.3, alpha=0.85, label="Outdoor_Temperature")
        ax_t.plot(ts, w["Indoor_CoolSetpoint"], color="#2b7bba", lw=1.2, ls="--", label="CoolSetpoint")
        ax_t.plot(ts, w["Indoor_HeatSetpoint"], color="#e74c3c", lw=1.2, ls="--", label="HeatSetpoint")
        ax_t.plot(ts, w["indoor_temperature"], color="#1b2631", lw=1.7, label="indoor_temperature (目標)")
        ax_t.set_ylabel("溫度 (°F)")
        ax_t.set_title(f"{sel['role']}｜室內外溫度與設定點", fontsize=10.5)
        ax_t.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        if row_idx == 0:
            ax_t.legend(loc="lower right", ncol=2, fontsize=7.5)

        ax_e = axes[row_idx, 1]
        ax_e.plot(ts, w["fan_energy"], color="#27ae60", lw=1.3, alpha=0.85, label="fan_energy")
        ax_e.plot(ts, w["cooling_energy"], color="#2b7bba", lw=1.4, alpha=0.90, label="cooling_energy")
        ax_e.plot(ts, w["heating_energy"], color="#e74c3c", lw=1.4, alpha=0.90, label="heating_energy")
        ax_e.set_ylabel("耗能（原始單位）")
        ax_e.set_title(f"{sel['role']}｜冷氣／暖氣／風扇耗能", fontsize=10.5)
        ax_e.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        if row_idx == 0:
            ax_e.legend(loc="upper right", ncol=3, fontsize=8)

    fig.suptitle("圖 9：三戶代表性住戶 7 日細粒度（30 分鐘）時序曲線")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "09_sample_households_timeseries.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    """Run all EDA chart generators."""
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_data()

    plot_01_panel_coverage(train, test)
    plot_02_outdoor_temp_shift_ood(train, test)
    plot_03_monthly_targets_zero_rate(train)
    plot_04_target_distributions(train)
    plot_05_physical_response_curves(train)
    plot_06_correlation_heatmap(train)
    plot_07_schedule_and_diurnal(train, test)
    plot_08_anomalies_and_missingness(train, test)
    plot_09_sample_households_timeseries(train)
    print(f"\nSaved 9 EDA charts to {OUT_DIR}")


if __name__ == "__main__":
    main()
