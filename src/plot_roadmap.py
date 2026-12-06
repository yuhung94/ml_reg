"""Generate a visual optimization roadmap (P0 -> P5) with Kaggle Public LB progression."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "communications" / "figures" / "future_plan_roadmap.png"

FONT_REG_PATH = Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc")
FONT_BOLD_PATH = Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc")


def _load_fonts() -> tuple[FontProperties, FontProperties]:
    """Load Noto Sans CJK Regular and Bold FontProperties for Traditional Chinese."""
    if FONT_REG_PATH.exists():
        fp_reg = FontProperties(fname=str(FONT_REG_PATH))
    else:
        fp_reg = FontProperties(family="sans-serif")
    if FONT_BOLD_PATH.exists():
        fp_bold = FontProperties(fname=str(FONT_BOLD_PATH))
    else:
        fp_bold = FontProperties(fname=str(FONT_REG_PATH), weight="bold") if FONT_REG_PATH.exists() else FontProperties(weight="bold")
    return fp_reg, fp_bold


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.6,
    linestyle: str = "-",
    pad: float = 0.0,
    rounding: float = 0.9,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#059669",
    lw: float = 2.0,
    linestyle: str = "-",
    connectionstyle: str = "arc3,rad=0.0",
    zorder: int = 3,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_roadmap(out_path: Path = OUT_PATH) -> Path:
    """Render P0->P5 visual roadmap + verified Public LB progression chart."""
    plt.rcParams["axes.unicode_minus"] = False
    fp_reg, fp_bold = _load_fonts()

    fig = plt.figure(figsize=(16.8, 10.8), dpi=200, facecolor="#F8FAFC")

    # ------------------------------------------------------------------
    # Upper Panel: Workflow Roadmap Diagram
    # ------------------------------------------------------------------
    ax = fig.add_axes([0.015, 0.34, 0.97, 0.645])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    # Title & Subtitle
    ax.text(
        1.0,
        96.2,
        "HVAC 競賽優化路線圖（P0 → P5）",
        fontproperties=fp_bold,
        fontsize=20,
        color="#0F172A",
        va="center",
        ha="left",
    )
    ax.text(
        1.0,
        91.2,
        "已完成 P0–P3（Public LB 2.15367 → 1.59451，累計 -0.55916 / -26.0%）｜ 下一步：先做 P4 跨家族 Ensemble，再評估 P5 跨家族 Pseudo-Label",
        fontproperties=fp_reg,
        fontsize=10.8,
        color="#334155",
        va="center",
        ha="left",
    )

    # Status Legend Badges (top right)
    legends = [
        (61.5, 9.0, "#ECFDF5", "#10B981", "-", "#047857", "已完成"),
        (71.3, 10.2, "#FFFBEB", "#D97706", "-", "#B45309", "下一步主軸"),
        (82.3, 9.2, "#F1F5F9", "#475569", "--", "#334155", "後續條件式"),
        (92.3, 6.7, "#FEF2F2", "#EF4444", "--", "#B91C1C", "已淘汰"),
    ]
    for lx, lw_b, fc, ec, ls, tc, label in legends:
        _draw_box(ax, lx, 93.8, lw_b, 4.4, facecolor=fc, edgecolor=ec, lw=1.4, linestyle=ls, rounding=0.7)
        ax.text(
            lx + lw_b / 2.0,
            96.0,
            label,
            fontproperties=fp_bold,
            fontsize=9.3,
            color=tc,
            va="center",
            ha="center",
        )

    # Row 1 Label
    ax.text(1.0, 86.2, "已完成主幹（P0 → P3 Wave 1–2）", fontproperties=fp_bold, fontsize=11.0, color="#047857", va="center")

    # 4 Completed Cards (y: 51.0 -> 83.8, h=32.8)
    cards_done = [
        {
            "x": 1.0,
            "w": 22.3,
            "title": "P0｜CV 穩定與特徵精煉",
            "badge": "已完成",
            "bullets": [
                "• 8 氣候區＋負載分層 5-Fold CV",
                "• 62 欄外生＋物理特徵 (v2_nodoy_reg)",
                "• 移除單調 dayofyear 修正 Q4 暖偏差",
            ],
            "footer": "LB 2.15367 → 1.84887 (-0.30480)",
        },
        {
            "x": 26.2,
            "w": 22.3,
            "title": "P1 & S1–3｜物理 DAG 與外推",
            "badge": "已完成",
            "bullets": [
                "• DAG-A 因果串接（室溫→冷暖→風扇）",
                "• 無 ID 暖氣閘門 ＋ Huber linear_tree",
                "• 風扇物理殘差 ＋ 雙峰 0.25m 刻度",
            ],
            "footer": "LB 1.84887 → 1.68806 (-0.16081)",
        },
        {
            "x": 51.4,
            "w": 22.3,
            "title": "P2.5｜週期重置 & Kalman v1",
            "badge": "已完成",
            "bullets": [
                "• 35 欄 Episode 週期特徵 (E1–E4)",
                "• 32 步閉環滾動 (hard_ep_reset)",
                "• 室溫疊加 Kalman Anchor (λ=0.25)",
            ],
            "footer": "Direct 1.65101 → Kalman 1.61464",
        },
        {
            "x": 76.6,
            "w": 22.4,
            "title": "P3｜Kalman v2 ＋ 冷季對稱",
            "badge": "Wave 1–2",
            "bullets": [
                "• VA_SM 遮罩 CV ＋ 76 欄無 ID 矩陣",
                "• Kalman v2 混合 ＋ EB_K150 暖氣路由",
                "• Q4 暖氣偏差砍半 (-42.0% → -21.3%)",
            ],
            "footer": "LB 1.59451 (-0.02013，跌破 1.60)",
        },
    ]

    for idx, c in enumerate(cards_done):
        cx, cw = c["x"], c["w"]
        cy, ch = 51.2, 32.6
        _draw_box(ax, cx, cy, cw, ch, facecolor="#ECFDF5", edgecolor="#10B981", lw=1.7, rounding=1.0)
        _draw_box(ax, cx, cy + ch - 7.0, cw, 7.0, facecolor="#10B981", edgecolor="#10B981", lw=1.0, rounding=0.9, zorder=3)
        ax.text(cx + 0.9, cy + ch - 3.5, c["title"], fontproperties=fp_bold, fontsize=9.8, color="#FFFFFF", va="center", ha="left", zorder=4)
        _draw_box(ax, cx + cw - 5.4, cy + ch - 5.4, 4.7, 3.8, facecolor="#047857", edgecolor="#047857", lw=0.5, rounding=0.6, zorder=4)
        ax.text(cx + cw - 3.05, cy + ch - 3.5, c["badge"], fontproperties=fp_bold, fontsize=7.6, color="#ECFDF5", va="center", ha="center", zorder=5)

        for bi, line in enumerate(c["bullets"]):
            ax.text(cx + 0.9, cy + 20.8 - bi * 5.6, line, fontproperties=fp_reg, fontsize=8.8, color="#1E293B", va="center", ha="left", zorder=4)

        _draw_box(ax, cx + 0.8, cy + 1.2, cw - 1.6, 5.2, facecolor="#D1FAE5", edgecolor="#34D399", lw=1.0, rounding=0.6, zorder=3)
        ax.text(cx + cw / 2.0, cy + 3.8, c["footer"], fontproperties=fp_bold, fontsize=8.7, color="#065F46", va="center", ha="center", zorder=4)

        if idx < 3:
            _draw_arrow(ax, (cx + cw + 0.3, cy + ch / 2.0), (cards_done[idx + 1]["x"] - 0.3, cy + ch / 2.0), color="#059669", lw=2.2)

    # Red Dashed Callout: Rejected P3 Wave 3
    rx, ry, rw, rh = 55.5, 36.2, 43.5, 9.6
    _draw_box(ax, rx, ry, rw, rh, facecolor="#FEF2F2", edgecolor="#EF4444", lw=1.5, linestyle="--", rounding=0.8)
    ax.text(
        rx + 1.1,
        ry + 6.7,
        "已淘汰｜P3 Wave 3 單家族 LightGBM Pseudo-Label（啟動安全備案）",
        fontproperties=fp_bold,
        fontsize=9.3,
        color="#B91C1C",
        va="center",
        ha="left",
    )
    ax.text(
        rx + 1.1,
        ry + 2.7,
        "cool / fan 全面退化；heating with_hh 在 VA_SM 崩潰 +0.051 → 改先跨家族 Ensemble",
        fontproperties=fp_reg,
        fontsize=8.6,
        color="#7F1D1D",
        va="center",
        ha="left",
    )
    # Dashed red drop arrow from P3 Card 4 right-bottom into Red Callout
    _draw_arrow(ax, (88.0, 51.1), (88.0, ry + rh + 0.2), color="#EF4444", lw=1.8, linestyle="--")

    # Stepped Amber Arrow from P3 Card 4 left-bottom (79.0, 51.1) above Callout at y=48.3 -> left to x=30.0 -> down into P4 Card 5
    ax.plot([79.0, 79.0, 30.0], [51.1, 48.3, 48.3], color="#D97706", linewidth=2.4, zorder=4)
    _draw_arrow(ax, (30.0, 48.4), (30.0, 33.7), color="#D97706", lw=2.4)

    # Row 2 Label
    ax.text(1.0, 36.2, "接下來要做（下一步主軸 → 條件式後續）", fontproperties=fp_bold, fontsize=11.0, color="#B45309", va="center")

    # Card 5: P4 Next Focus (x: 1.0 -> 59.5, y: 1.8 -> 33.5)
    p4x, p4y, p4w, p4h = 1.0, 1.8, 58.5, 31.7
    _draw_box(ax, p4x, p4y, p4w, p4h, facecolor="#FFFBEB", edgecolor="#D97706", lw=2.4, rounding=1.0)
    _draw_box(ax, p4x, p4y + p4h - 7.0, p4w, 7.0, facecolor="#D97706", edgecolor="#D97706", lw=1.0, rounding=0.9, zorder=3)
    ax.text(
        p4x + 1.1,
        p4y + p4h - 3.5,
        "P4｜精簡版跨家族異質模型與 Per-Target Ensemble",
        fontproperties=fp_bold,
        fontsize=10.8,
        color="#FFFFFF",
        va="center",
        ha="left",
        zorder=4,
    )
    _draw_box(ax, p4x + p4w - 8.4, p4y + p4h - 5.4, 7.6, 3.8, facecolor="#92400E", edgecolor="#92400E", lw=0.5, rounding=0.6, zorder=4)
    ax.text(p4x + p4w - 4.6, p4y + p4h - 3.5, "下一步主軸", fontproperties=fp_bold, fontsize=8.3, color="#FEF3C7", va="center", ha="center", zorder=5)

    ax.text(
        p4x + 1.1,
        p4y + 21.8,
        "精簡原則：以 P3 為底座、上游特徵與模型全部快取，每個新家族先以「單一乾淨預設」驗證 VA / VA_SM / VC",
        fontproperties=fp_bold,
        fontsize=8.8,
        color="#92400E",
        va="center",
        ha="left",
    )

    pillars = [
        ("CatBoost (MAE)", "對稱樹結構\n原生處理 Schedule 與冷季邊界"),
        ("XGBoost (L1)", "Depth-wise 生長策略\n與 leaf-wise LightGBM 互補"),
        ("PyTorch 1D-CNN / GRU", "連續時序窗口建模\n專攻滑行室溫與 <2°F 外推"),
    ]
    pw = 17.8
    pgap = 1.4
    for pi, (ptitle, pdesc) in enumerate(pillars):
        px = p4x + 1.1 + pi * (pw + pgap)
        py = p4y + 8.6
        _draw_box(ax, px, py, pw, 10.6, facecolor="#FEF3C7", edgecolor="#F59E0B", lw=1.2, rounding=0.7, zorder=3)
        ax.text(px + pw / 2.0, py + 7.9, ptitle, fontproperties=fp_bold, fontsize=9.3, color="#78350F", va="center", ha="center", zorder=4)
        ax.text(px + pw / 2.0, py + 3.4, pdesc, fontproperties=fp_reg, fontsize=8.3, color="#451A03", va="center", ha="center", linespacing=1.35, zorder=4)

    _draw_box(ax, p4x + 1.1, p4y + 1.3, p4w - 2.2, 5.4, facecolor="#FDE68A", edgecolor="#D97706", lw=1.1, rounding=0.7, zorder=3)
    ax.text(
        p4x + p4w / 2.0,
        p4y + 4.0,
        "4 目標 L1 非負融合（Meta-Ensemble） → 重校準 Kalman Anchor (λ) ＋ 風扇雙峰 0.25m 後處理 → 實測 LB",
        fontproperties=fp_bold,
        fontsize=9.1,
        color="#78350F",
        va="center",
        ha="center",
        zorder=4,
    )

    # Arrow P4 -> P5
    _draw_arrow(ax, (p4x + p4w + 0.3, p4y + p4h / 2.0), (62.8, p4y + p4h / 2.0), color="#64748B", lw=2.0, linestyle="--")

    # Card 6: P5 Conditional (x: 63.1 -> 99.0, y: 1.8 -> 33.5)
    p5x, p5y, p5w, p5h = 63.1, 1.8, 35.9, 31.7
    _draw_box(ax, p5x, p5y, p5w, p5h, facecolor="#F1F5F9", edgecolor="#475569", lw=1.8, linestyle="--", rounding=1.0)
    _draw_box(ax, p5x, p5y + p5h - 7.0, p5w, 7.0, facecolor="#475569", edgecolor="#475569", lw=1.0, rounding=0.9, zorder=3)
    ax.text(
        p5x + 1.0,
        p5y + p5h - 3.5,
        "P5｜跨家族 Ensemble → Pseudo-Label",
        fontproperties=fp_bold,
        fontsize=10.0,
        color="#FFFFFF",
        va="center",
        ha="left",
        zorder=4,
    )
    _draw_box(ax, p5x + p5w - 7.9, p5y + p5h - 5.4, 7.1, 3.8, facecolor="#1E293B", edgecolor="#1E293B", lw=0.5, rounding=0.6, zorder=4)
    ax.text(p5x + p5w - 4.35, p5y + p5h - 3.5, "後續條件式", fontproperties=fp_bold, fontsize=7.9, color="#E2E8F0", va="center", ha="center", zorder=5)

    p5_bullets = [
        "• 視 P4 跨家族分歧度 std_Q4 再決定是否啟動",
        "• 僅跑 1 組精簡權重，通過 VA / VA_SM / VC 才採用",
        "• 暖氣 / 風扇偽標籤僅餵 nohh 或時序模型並保留 EB",
        "• 嚴禁直餵未受保護的 with_hh 樹以免重演崩潰",
    ]
    for bi, line in enumerate(p5_bullets):
        ax.text(p5x + 1.0, p5y + 20.6 - bi * 4.1, line, fontproperties=fp_reg, fontsize=8.6, color="#1E293B", va="center", ha="left")

    _draw_box(ax, p5x + 1.0, p5y + 1.3, p5w - 2.0, 5.0, facecolor="#E2E8F0", edgecolor="#94A3B8", lw=1.0, rounding=0.6, zorder=3)
    ax.text(
        p5x + p5w / 2.0,
        p5y + 3.8,
        "目標：吃滿跨家族教師蒸餾的最後互補紅利",
        fontproperties=fp_bold,
        fontsize=8.6,
        color="#334155",
        va="center",
        ha="center",
        zorder=4,
    )

    # ------------------------------------------------------------------
    # Lower Panel: Verified Kaggle Public LB Progression Chart
    # ------------------------------------------------------------------
    ax_lb = fig.add_axes([0.058, 0.065, 0.918, 0.245], facecolor="#FFFFFF")
    labels = [
        "Baseline\n(11 feat)",
        "HVAC+ES",
        "FE v2\nTAES",
        "分層 CV",
        "P0\nnodoy",
        "Stage 3\nDAG",
        "P2.5\nDirect",
        "P2.5\nKalman",
        "P3\nKal-v2+Sym",
    ]
    scores = [2.15367, 2.10320, 1.93369, 1.91667, 1.84887, 1.68806, 1.65101, 1.61464, 1.59451]
    xs = np.arange(len(scores), dtype=float)

    ax_lb.plot(xs[:-1], scores[:-1], color="#0F766E", linewidth=2.4, marker="o", markersize=6.5, zorder=3)
    ax_lb.plot(xs[-2:], scores[-2:], color="#059669", linewidth=2.6, zorder=3)
    ax_lb.scatter([xs[-1]], [scores[-1]], color="#059669", edgecolor="#064E3B", linewidth=1.2, s=180, marker="*", zorder=5)

    # Target zone shading for P4 / P5
    ax_lb.axvspan(8.35, 9.85, color="#FEF3C7", alpha=0.65, zorder=1)
    ax_lb.axvline(8.35, color="#D97706", linestyle=":", linewidth=1.3, zorder=2)
    arr_proj = FancyArrowPatch(
        (8.08, 1.591),
        (9.35, 1.545),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color="#D97706",
        linewidth=2.2,
        linestyle="--",
        zorder=4,
    )
    ax_lb.add_patch(arr_proj)
    ax_lb.text(
        9.10,
        1.78,
        "P4 跨家族 Ensemble\n(+ P5 條件式蒸餾)\n目標推進區",
        fontproperties=fp_bold,
        fontsize=9.3,
        color="#B45309",
        ha="center",
        va="center",
        zorder=4,
    )

    # 1.60 threshold guide line
    ax_lb.axhline(1.60, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
    ax_lb.text(0.05, 1.615, "1.60 關卡線", fontproperties=fp_bold, fontsize=8.3, color="#B91C1C", ha="left", va="bottom")

    # Point annotations with carefully staggered offsets (zero line/axis overlap)
    offsets = [
        (4, 11, "#334155"),     # 2.15367
        (8, 11, "#334155"),     # 2.10320
        (10, 11, "#334155"),    # 1.93369
        (6, 11, "#334155"),     # 1.91667
        (6, 11, "#0F766E"),     # 1.84887
        (14, 11, "#0F766E"),    # 1.68806
        (6, 11, "#0F766E"),     # 1.65101
        (6, 12, "#047857"),     # 1.61464
        (-4, -17, "#065F46"),   # 1.59451 (-26.0%)
    ]
    for xi, yi, (dx, dy, col) in zip(xs, scores, offsets):
        txt = f"{yi:.5f}" if xi < 8 else f"{yi:.5f} (-26.0%)"
        fp_use = fp_bold if xi >= 4 else fp_reg
        ax_lb.annotate(
            txt,
            xy=(xi, yi),
            xytext=(dx, dy),
            textcoords="offset points",
            fontproperties=fp_use,
            fontsize=8.6 if xi < 8 else 9.3,
            color=col,
            ha="center",
            va="center",
            zorder=6,
        )

    ax_lb.set_title(
        "已驗證 Kaggle Public LB 推進曲線（Weighted MAE，越低越好）",
        fontproperties=fp_bold,
        fontsize=11.0,
        color="#0F172A",
        loc="left",
        pad=8,
    )
    ax_lb.set_xticks(xs)
    ax_lb.set_xticklabels(labels, fontproperties=fp_reg, fontsize=8.6, color="#1E293B")
    ax_lb.set_xlim(-0.45, 9.85)
    ax_lb.set_ylim(1.47, 2.26)
    ax_lb.set_ylabel("Public LB", fontproperties=fp_bold, fontsize=9.5, color="#334155")
    ax_lb.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax_lb.spines["top"].set_visible(False)
    ax_lb.spines["right"].set_visible(False)
    ax_lb.spines["left"].set_color("#94A3B8")
    ax_lb.spines["bottom"].set_color("#94A3B8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    saved = build_roadmap()
    print(f"Saved roadmap visualization -> {saved}")
