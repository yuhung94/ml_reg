"""Analyze pairwise household outdoor weather similarity, climate clusters, and Q1 coverage."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

try:
    from eda_plots import OUT_DIR, DPI, load_data, setup_style
except ImportError:
    from src.eda_plots import OUT_DIR, DPI, load_data, setup_style


N_REGIONS = 8


def fallback_hierarchical(dist_mat: np.ndarray, n_clusters: int) -> tuple[np.ndarray, np.ndarray]:
    """Simple numpy average-linkage fallback if scipy is unavailable."""
    n = dist_mat.shape[0]
    clusters = {i: [i] for i in range(n)}
    d = dist_mat.copy()
    np.fill_diagonal(d, np.inf)
    active = set(range(n))
    order_nodes: dict[int, list[int]] = {i: [i] for i in range(n)}
    next_id = n
    labels_at_k = None

    while len(active) > 1:
        if len(active) == n_clusters:
            labels_at_k = np.zeros(n, dtype=int)
            for c_idx, cid in enumerate(sorted(active), start=1):
                for m in order_nodes[cid]:
                    labels_at_k[m] = c_idx
        act_list = sorted(active)
        sub = d[np.ix_(act_list, act_list)]
        r, c = np.unravel_index(np.argmin(sub), sub.shape)
        a, b = act_list[r], act_list[c]
        new_members = order_nodes[a] + order_nodes[b]
        active.remove(a)
        active.remove(b)
        new_row = np.full(len(d) + 1, np.inf)
        for oid in active:
            na, nb = len(order_nodes[a]), len(order_nodes[b])
            dist_val = (na * d[a, oid] + nb * d[b, oid]) / (na + nb)
            new_row[oid] = dist_val
        d_new = np.full((len(d) + 1, len(d) + 1), np.inf)
        d_new[:-1, :-1] = d
        d_new[-1, :] = new_row
        d_new[:, -1] = new_row
        d = d_new
        order_nodes[next_id] = new_members
        active.add(next_id)
        next_id += 1

    last_id = next(iter(active))
    leaf_order = np.array(order_nodes[last_id], dtype=int)
    if labels_at_k is None:
        labels_at_k = np.ones(n, dtype=int)
    return labels_at_k, leaf_order


def cluster_households(mae_mat: np.ndarray, n_clusters: int = N_REGIONS) -> tuple[np.ndarray, np.ndarray]:
    """Cluster 200 households by pairwise Test Outdoor_Temperature MAE using Ward linkage."""
    try:
        from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
        from scipy.spatial.distance import squareform

        condensed = squareform(mae_mat, checks=False)
        z = linkage(condensed, method="ward")
        raw_labels = fcluster(z, t=n_clusters, criterion="maxclust")
        leaf_order = leaves_list(z)
        return raw_labels, leaf_order
    except ImportError:
        return fallback_hierarchical(mae_mat, n_clusters)


def classical_mds(dist_mat: np.ndarray, n_dim: int = 2) -> np.ndarray:
    """Classical MDS embedding of pairwise temperature MAE matrix into 2D coordinates."""
    d2 = dist_mat ** 2
    n = d2.shape[0]
    row_mean = d2.mean(axis=1, keepdims=True)
    col_mean = d2.mean(axis=0, keepdims=True)
    grand_mean = d2.mean()
    b = -0.5 * (d2 - row_mean - col_mean + grand_mean)
    eigvals, eigvecs = np.linalg.eigh(b)
    idx = np.argsort(eigvals)[::-1][:n_dim]
    vals = np.maximum(eigvals[idx], 0.0)
    return eigvecs[:, idx] * np.sqrt(vals)


def connected_components(adj: np.ndarray) -> list[list[int]]:
    """Find connected components on boolean adjacency matrix."""
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    comps: list[list[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.where(adj[u] & (~visited))[0]
            for v in nbrs:
                visited[v] = True
                stack.append(int(v))
        comps.append(sorted(comp))
    return comps


def compute_diurnal_phase(test: pd.DataFrame) -> pd.Series:
    """Estimate continuous solar peak UTC hour per household via 1st harmonic of Outdoor_Temperature."""
    hr = test["timestamp"].dt.hour + test["timestamp"].dt.minute / 60.0
    prof = (
        test.assign(hr=hr)
        .groupby(["household_id", "hr"])["Outdoor_Temperature"]
        .mean()
        .reset_index()
    )
    angles = 2.0 * np.pi * prof["hr"] / 24.0
    prof["c"] = prof["Outdoor_Temperature"] * np.cos(angles)
    prof["s"] = prof["Outdoor_Temperature"] * np.sin(angles)
    agg = prof.groupby("household_id")[["c", "s"]].sum()
    peak_hr = (np.arctan2(agg["s"], agg["c"]) * 24.0 / (2.0 * np.pi)) % 24.0
    return peak_hr


def run_analysis() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train, test = load_data()
    hh_ids = np.arange(1, 201)

    # Pivot Test outdoor weather on full 4,416 UTC steps
    t_piv = test.pivot(index="timestamp", columns="household_id", values="Outdoor_Temperature")[hh_ids]
    h_piv = test.pivot(index="timestamp", columns="household_id", values="Outdoor_Humidity")[hh_ids]

    t_arr = t_piv.to_numpy(dtype=np.float64)
    h_arr = h_piv.to_numpy(dtype=np.float64)

    corr_t = t_piv.corr().to_numpy()
    corr_h = h_piv.corr().to_numpy()

    n_hh = len(hh_ids)
    mae_t = np.zeros((n_hh, n_hh), dtype=np.float64)
    mae_h = np.zeros((n_hh, n_hh), dtype=np.float64)
    same_1f = np.zeros((n_hh, n_hh), dtype=np.float64)

    for i in range(n_hh):
        dt = np.abs(t_arr[:, i : i + 1] - t_arr)
        dh = np.abs(h_arr[:, i : i + 1] - h_arr)
        mae_t[i, :] = np.nanmean(dt, axis=0)
        mae_h[i, :] = np.nanmean(dh, axis=0)
        same_1f[i, :] = np.nanmean(dt <= 1.0, axis=0)

    # Symmetrize & clear floating noise on diagonal
    mae_t = 0.5 * (mae_t + mae_t.T)
    mae_h = 0.5 * (mae_h + mae_h.T)
    np.fill_diagonal(mae_t, 0.0)
    np.fill_diagonal(mae_h, 0.0)
    np.fill_diagonal(corr_t, 1.0)
    np.fill_diagonal(corr_h, 1.0)

    # Nearest neighbor stats (excluding self)
    corr_off = corr_t.copy()
    mae_off = mae_t.copy()
    np.fill_diagonal(corr_off, -np.inf)
    np.fill_diagonal(mae_off, np.inf)

    nn_corr_idx = np.argmax(corr_off, axis=1)
    nn_mae_idx = np.argmin(mae_off, axis=1)
    nn_corr_val = corr_off[np.arange(n_hh), nn_corr_idx]
    nn_mae_val = mae_off[np.arange(n_hh), nn_mae_idx]
    nn_same_1f = same_1f[np.arange(n_hh), nn_mae_idx] * 100.0
    nn_corr_h_val = corr_h[np.arange(n_hh), nn_mae_idx]

    print("=" * 84)
    print("ANALYSIS 1: 200x200 HOUSEHOLD OUTDOOR WEATHER SIMILARITY (TEST Q4, 4,416 STEPS)")
    print("=" * 84)
    print(f"Nearest-neighbor corr(Outdoor_Temp): min={nn_corr_val.min():.4f}, p10={np.percentile(nn_corr_val, 10):.4f}, median={np.median(nn_corr_val):.4f}, max={nn_corr_val.max():.4f}")
    print(f"Nearest-neighbor MAE(Outdoor_Temp) : min={nn_mae_val.min():.3f}°F, median={np.median(nn_mae_val):.3f}°F, p90={np.percentile(nn_mae_val, 90):.3f}°F, max={nn_mae_val.max():.3f}°F")
    print(f"Nearest-neighbor |dT|<=1°F rate    : median={np.median(nn_same_1f):.2f}%, max={nn_same_1f.max():.2f}%")
    print(f"Nearest-neighbor corr(Humidity)    : median={np.median(nn_corr_h_val):.4f}")

    for thr in [0.999, 0.995, 0.99, 0.98, 0.95, 0.90]:
        cnt = int((nn_corr_val >= thr).sum())
        print(f"  Households with >=1 neighbor corr_T >= {thr:.3f}: {cnt:3d}/200 ({cnt / 2:.1f}%)")
    for thr in [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]:
        cnt = int((nn_mae_val <= thr).sum())
        print(f"  Households with >=1 neighbor MAE_T  <= {thr:4.2f}°F: {cnt:3d}/200 ({cnt / 2:.1f}%)")

    adj_exact = (corr_t >= 0.999) & (mae_t <= 0.25)
    adj_station = (corr_t >= 0.995) & (mae_t <= 1.0)
    comps_exact = connected_components(adj_exact)
    comps_station = connected_components(adj_station)
    multi_exact = [c for c in comps_exact if len(c) > 1]
    multi_station = [c for c in comps_station if len(c) > 1]
    print(
        f"\nExact same-station components (corr>=0.999 & MAE<=0.25°F): {len(comps_exact)} groups "
        f"({len(multi_exact)} multi-hh groups covering {sum(len(c) for c in multi_exact)} hh; top sizes={sorted([len(c) for c in comps_exact], reverse=True)[:10]})"
    )
    print(
        f"Near-station components (corr>=0.995 & MAE<=1.0°F)     : {len(comps_station)} groups "
        f"({len(multi_station)} multi-hh groups covering {sum(len(c) for c in multi_station)} hh; top sizes={sorted([len(c) for c in comps_station], reverse=True)[:10]})"
    )

    # Hierarchical clustering into N_REGIONS climate clusters ordered cold -> warm
    raw_labels, leaf_order = cluster_households(mae_t, N_REGIONS)
    q4_stats = test.groupby("household_id")["Outdoor_Temperature"].agg(["mean", "min", "max"])
    cluster_temp_order = (
        pd.DataFrame({"hh": hh_ids, "raw": raw_labels, "q4_mean": q4_stats.loc[hh_ids, "mean"].to_numpy()})
        .groupby("raw")["q4_mean"]
        .mean()
        .sort_values()
    )
    remap = {old: new_idx + 1 for new_idx, old in enumerate(cluster_temp_order.index)}
    region_id = np.array([remap[r] for r in raw_labels])

    train_m = train["timestamp"].dt.month
    q1_hh = set(train.loc[train_m <= 3, "household_id"].unique())
    has_q1 = np.array([h in q1_hh for h in hh_ids])

    q1_heat = train.loc[train_m <= 3].groupby("household_id")["heating_energy"].mean()
    q3_cool = train.loc[(train_m >= 7) & (train_m <= 9)].groupby("household_id")["cooling_energy"].mean()
    peak_hr = compute_diurnal_phase(test)

    hh_meta = pd.DataFrame(
        {
            "household_id": hh_ids,
            "region": region_id,
            "has_q1": has_q1,
            "q4_out_mean": q4_stats.loc[hh_ids, "mean"].to_numpy(),
            "q4_out_min": q4_stats.loc[hh_ids, "min"].to_numpy(),
            "peak_utc_hr": peak_hr.loc[hh_ids].to_numpy(),
            "q1_heat_mean": q1_heat.reindex(hh_ids).to_numpy(),
            "q3_cool_mean": q3_cool.reindex(hh_ids).to_numpy(),
            "nn_corr_T": nn_corr_val,
            "nn_mae_T": nn_mae_val,
        }
    )

    reg_tbl = (
        hh_meta.groupby("region")
        .agg(
            n_hh=("household_id", "size"),
            n_has_q1=("has_q1", "sum"),
            n_no_q1=("has_q1", lambda s: int((~s).sum())),
            q4_out_mean=("q4_out_mean", "mean"),
            q4_out_min=("q4_out_min", "min"),
            peak_utc_hr=("peak_utc_hr", "median"),
            q1_heat_mean=("q1_heat_mean", "mean"),
            q3_cool_mean=("q3_cool_mean", "mean"),
            nn_mae_med=("nn_mae_T", "median"),
        )
        .reset_index()
    )
    reg_tbl["q1_cov_pct"] = reg_tbl["n_has_q1"] / reg_tbl["n_hh"] * 100.0
    print("\n" + "=" * 84)
    print(f"ANALYSIS 2: {N_REGIONS} HIERARCHICAL CLIMATE REGIONS & Q1 COVERAGE")
    print("=" * 84)
    print(reg_tbl.round(3).to_string(index=False))

    # Analysis 3: Neighbor Q1 availability & weather reconstruction accuracy
    print("\n" + "=" * 84)
    print("ANALYSIS 3: NEIGHBOR-BASED WEATHER RECONSTRUCTION & MISSING-Q1 COVERAGE")
    print("=" * 84)
    q1_mask_hh = has_q1
    no_q1_idx = np.where(~q1_mask_hh)[0]
    q1_idx_arr = np.where(q1_mask_hh)[0]
    q1_nbr_corr = corr_t[np.ix_(no_q1_idx, q1_idx_arr)].max(axis=1)
    q1_nbr_mae = mae_t[np.ix_(no_q1_idx, q1_idx_arr)].min(axis=1)

    print(f"Missing-Q1 households (n={len(no_q1_idx)}) having a Q1-labeled neighbor:")
    for thr in [0.99, 0.98, 0.95, 0.90]:
        c = int((q1_nbr_corr >= thr).sum())
        print(f"  corr_T(to best Q1 neighbor) >= {thr:.2f}: {c:3d}/134 ({c / 134 * 100:.1f}%)")
    for thr in [1.0, 2.0, 3.0, 5.0]:
        c = int((q1_nbr_mae <= thr).sum())
        print(f"  MAE_T(to best Q1 neighbor)  <= {thr:3.1f}°F: {c:3d}/134 ({c / 134 * 100:.1f}%)")

    # Reconstruct September (all 200 hh) & Q1 (66 hh) using Top-1 and Top-3 inverse-MAE neighbors
    def eval_recon(df_sub: pd.DataFrame, subset_hh: np.ndarray, label: str) -> None:
        tp = df_sub.pivot(index="timestamp", columns="household_id", values="Outdoor_Temperature")[subset_hh]
        hp = df_sub.pivot(index="timestamp", columns="household_id", values="Outdoor_Humidity")[subset_hh]
        ta = tp.to_numpy(dtype=np.float64)
        ha = hp.to_numpy(dtype=np.float64)
        sub_pos = np.array([h - 1 for h in subset_hh])
        sub_mae = mae_t[np.ix_(sub_pos, sub_pos)].copy()
        np.fill_diagonal(sub_mae, np.inf)

        err_t1, err_t3, err_h1, err_h3 = [], [], [], []
        for j in range(len(subset_hh)):
            nbrs = np.argsort(sub_mae[j])[:3]
            d3 = np.maximum(sub_mae[j, nbrs], 0.05)
            w3 = 1.0 / d3
            # Top 1
            e1_t = np.abs(ta[:, j] - ta[:, nbrs[0]])
            e1_h = np.abs(ha[:, j] - ha[:, nbrs[0]])
            err_t1.append(e1_t[np.isfinite(e1_t)])
            err_h1.append(e1_h[np.isfinite(e1_h)])
            # Top 3 weighted (ignore NaN per timestamp)
            nbr_vals_t = ta[:, nbrs]
            valid_t = np.isfinite(nbr_vals_t) & np.isfinite(ta[:, j : j + 1])
            num_t = np.where(np.isfinite(nbr_vals_t), nbr_vals_t * w3[None, :], 0.0).sum(axis=1)
            den_t = np.where(np.isfinite(nbr_vals_t), w3[None, :], 0.0).sum(axis=1)
            ok_t = (den_t > 0) & np.isfinite(ta[:, j])
            pred_t = num_t[ok_t] / den_t[ok_t]
            err_t3.append(np.abs(ta[ok_t, j] - pred_t))

            nbr_vals_h = ha[:, nbrs]
            num_h = np.where(np.isfinite(nbr_vals_h), nbr_vals_h * w3[None, :], 0.0).sum(axis=1)
            den_h = np.where(np.isfinite(nbr_vals_h), w3[None, :], 0.0).sum(axis=1)
            ok_h = (den_h > 0) & np.isfinite(ha[:, j])
            pred_h = num_h[ok_h] / den_h[ok_h]
            err_h3.append(np.abs(ha[ok_h, j] - pred_h))

        et1 = np.concatenate(err_t1)
        et3 = np.concatenate(err_t3)
        eh1 = np.concatenate(err_h1)
        eh3 = np.concatenate(err_h3)
        print(
            f"{label:24s} | Temp Top-1 MAE={et1.mean():.3f}°F (med={np.median(et1):.3f}, <=1°F:{(et1<=1).mean()*100:.1f}%) | "
            f"Top-3 IDW MAE={et3.mean():.3f}°F (med={np.median(et3):.3f}, <=1°F:{(et3<=1).mean()*100:.1f}%)"
        )
        print(
            f"{'':24s} | Hum  Top-1 MAE={eh1.mean():.3f}%  (med={np.median(eh1):.3f}%) | "
            f"Top-3 IDW MAE={eh3.mean():.3f}%  (med={np.median(eh3):.3f}%)"
        )

    eval_recon(train[train_m == 9], hh_ids, "Train Sep (200 hh)")
    eval_recon(train[train_m <= 3], np.array(sorted(q1_hh)), "Train Q1 (66 hh)")

    # Active-segment internal missing Outdoor_Temp repair rate vs pre-entry grid gaps
    tr_tp = train.pivot(index="timestamp", columns="household_id", values="Outdoor_Temperature")[hh_ids]
    tr_arr = tr_tp.to_numpy()
    te_tp = test.pivot(index="timestamp", columns="household_id", values="Outdoor_Temperature")[hh_ids]
    te_arr = te_tp.to_numpy()

    # Active mask per household in train (between household's min_ts and max_ts)
    tr_ts = tr_tp.index
    hh_min_ts = train.groupby("household_id")["timestamp"].min()
    active_tr = np.zeros_like(tr_arr, dtype=bool)
    for j, h in enumerate(hh_ids):
        active_tr[:, j] = tr_ts >= hh_min_ts.loc[h]

    # Pre-entry vs active missing in train
    pre_r, pre_c = np.where(~active_tr)
    pre_rep98 = sum(
        1 for r, c in zip(pre_r, pre_c)
        if (avail := np.where(np.isfinite(tr_arr[r, :]))[0]).size > 0 and corr_off[c, avail].max() >= 0.98
    )
    act_r, act_c = np.where(active_tr & np.isnan(tr_arr))
    act_rep98 = sum(
        1 for r, c in zip(act_r, act_c)
        if (avail := np.where(np.isfinite(tr_arr[r, :]))[0]).size > 0 and corr_off[c, avail].max() >= 0.98
    )
    te_r, te_c = np.where(np.isnan(te_arr))
    te_rep98 = sum(
        1 for r, c in zip(te_r, te_c)
        if (avail := np.where(np.isfinite(te_arr[r, :]))[0]).size > 0 and corr_off[c, avail].max() >= 0.98
    )
    print(f"Train pre-entry unrecorded grid cells={len(pre_r):,} | neighbor(corr>=0.98) active={pre_rep98:,}/{len(pre_r):,} ({pre_rep98/len(pre_r)*100:.1f}%)")
    print(f"Train active-period missing Outdoor_Temp={len(act_r):,} | repairable(corr>=0.98)={act_rep98}/{len(act_r)} ({act_rep98/max(len(act_r),1)*100:.1f}%)")
    print(f"Test  active-period missing Outdoor_Temp={len(te_r):,} | repairable(corr>=0.98)={te_rep98}/{len(te_r)} ({te_rep98/max(len(te_r),1)*100:.1f}%)")

    # --- Chart 13: 200x200 Clustered Correlation Heatmap + NN Histograms ---
    fig = plt.figure(figsize=(15.2, 7.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.26, hspace=0.36)

    ax_hm = fig.add_subplot(gs[:, 0])
    corr_sorted = corr_t[np.ix_(leaf_order, leaf_order)]
    im = ax_hm.imshow(corr_sorted, cmap="RdYlBu_r", vmin=0.50, vmax=1.00, aspect="auto")
    cbar = plt.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.03)
    cbar.set_label("Outdoor_Temperature Pearson 相關係數")

    # Mark cluster boundaries along sorted order
    sorted_regs = region_id[leaf_order]
    changes = np.where(sorted_regs[1:] != sorted_regs[:-1])[0] + 0.5
    for pos in changes:
        ax_hm.axhline(pos, color="#1b2631", lw=1.0, ls="--")
        ax_hm.axvline(pos, color="#1b2631", lw=1.0, ls="--")
    # Region tick centers
    bounds = np.concatenate([[-0.5], changes, [n_hh - 0.5]])
    mids = 0.5 * (bounds[:-1] + bounds[1:])
    reg_order_in_leaf = [int(sorted_regs[int(round(m))]) for m in mids]
    ax_hm.set_xticks(mids)
    ax_hm.set_xticklabels([f"R{r}" for r in reg_order_in_leaf], fontsize=8.5)
    ax_hm.set_yticks(mids)
    ax_hm.set_yticklabels([f"R{r}" for r in reg_order_in_leaf], fontsize=8.5)
    ax_hm.set_xlabel("氣候分群排序後住戶（由冷到暖 R1–R8）")
    ax_hm.set_ylabel("氣候分群排序後住戶（由冷到暖 R1–R8）")
    ax_hm.set_title("200 戶 Test Q4 室外溫度相關矩陣（依階層分群重排）")

    ax_rt = fig.add_subplot(gs[0, 1])
    bins_c = np.linspace(0.92, 1.00, 33)
    ax_rt.hist(np.clip(nn_corr_val, 0.92, 1.00), bins=bins_c, color="#2980b9", alpha=0.85, edgecolor="white")
    ax_rt.axvline(np.median(nn_corr_val), color="#c0392b", ls="--", lw=1.8, label=f"中位數 = {np.median(nn_corr_val):.4f}")
    ax_rt.axvline(0.995, color="#1b4f72", ls=":", lw=1.6, label=">= 0.995 佔 " + f"{(nn_corr_val>=0.995).sum()}/200 戶")
    ax_rt.set_xlabel("最近鄰室外溫度相關係數 (Pearson)")
    ax_rt.set_ylabel("住戶數（戶）")
    ax_rt.set_title("每戶最近鄰氣象站相關係數分佈")
    ax_rt.legend(loc="upper left", frameon=True, facecolor="white")

    ax_rb = fig.add_subplot(gs[1, 1])
    bins_m = np.linspace(0, 5.0, 26)
    ax_rb.hist(np.clip(nn_mae_val, 0, 5.0), bins=bins_m, color="#e67e22", alpha=0.85, edgecolor="white")
    ax_rb.axvline(np.median(nn_mae_val), color="#c0392b", ls="--", lw=1.8, label=f"中位數 = {np.median(nn_mae_val):.2f}°F")
    ax_rb.axvline(1.0, color="#7d3c98", ls=":", lw=1.6, label="<= 1.0°F 佔 " + f"{(nn_mae_val<=1.0).sum()}/200 戶")
    ax_rb.set_xlabel("最近鄰室外溫差 MAE（°F，>5°F 併入最右箱）")
    ax_rb.set_ylabel("住戶數（戶）")
    ax_rb.set_title("每戶最近鄰室外溫平均絕對差分佈")
    ax_rb.legend(loc="upper right", frameon=True, facecolor="white")

    fig.suptitle("住戶室外氣象高度共線性與階層氣候分群結構（Test Q4）", y=0.98)
    fig.subplots_adjust(top=0.89, bottom=0.10, left=0.06, right=0.97)
    fig.savefig(OUT_DIR / "13_household_weather_clusters.png", dpi=DPI)
    plt.close(fig)

    # --- Chart 14: 2D Synthetic Climate Map (MDS) + Q1 Coverage per Region ---
    coords = classical_mds(mae_t, 2)
    # Orient MDS axes: dim0 positively correlated with Q4 mean temp (Cold -> Warm)
    if np.corrcoef(coords[:, 0], hh_meta["q4_out_mean"])[0, 1] < 0:
        coords[:, 0] *= -1.0
    if np.corrcoef(coords[:, 1], hh_meta["peak_utc_hr"])[0, 1] < 0:
        coords[:, 1] *= -1.0
    corr_mds1_t = float(np.corrcoef(coords[:, 0], hh_meta["q4_out_mean"])[0, 1])
    corr_mds2_hr = float(np.corrcoef(coords[:, 1], hh_meta["peak_utc_hr"])[0, 1])
    print(f"\nMDS axis physical alignment: corr(MDS1, Q4_Temp)={corr_mds1_t:.3f}, corr(MDS2, peak_UTC)={corr_mds2_hr:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    cmap_reg = plt.colormaps["tab10"].resampled(N_REGIONS)

    ax_map = axes[0]
    for r in range(1, N_REGIONS + 1):
        m_q1 = (region_id == r) & has_q1
        m_no = (region_id == r) & (~has_q1)
        col = cmap_reg(r - 1)
        q4_m = float(reg_tbl.loc[reg_tbl["region"] == r, "q4_out_mean"].iloc[0])
        ax_map.scatter(
            coords[m_q1, 0],
            coords[m_q1, 1],
            s=62,
            color=col,
            marker="o",
            edgecolors="#1b2631",
            linewidths=0.8,
            label=f"R{r} (Q4均溫 {q4_m:.1f}°F)",
            zorder=4,
        )
        ax_map.scatter(
            coords[m_no, 0],
            coords[m_no, 1],
            s=52,
            facecolors="white",
            edgecolors=col,
            marker="^",
            linewidths=1.5,
            zorder=3,
        )
        cx, cy = coords[region_id == r, 0].mean(), coords[region_id == r, 1].mean()
        ax_map.text(
            cx,
            cy,
            f"R{r}",
            fontsize=9.5,
            fontweight="bold",
            color="#1b2631",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.78, edgecolor=col),
            zorder=5,
        )

    ax_map.set_xlabel(f"MDS 氣候軸 1（偏冷區域 ← → 偏暖區域，r={corr_mds1_t:.2f}）")
    ax_map.set_ylabel("MDS 氣候軸 2（區域天候形態差異／日峰相位）")
    ax_map.set_title("200 戶氣候距離 2D 嵌入空間（實心圓＝有 Q1；空心三角＝缺 Q1）")
    style_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555", markeredgecolor="#1b2631", markersize=7.5, label="實心圓：有 Q1 (66 戶)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="white", markeredgecolor="#555", markeredgewidth=1.5, markersize=7.5, label="空心三角：缺 Q1 (134 戶)"),
    ]
    h_reg, l_reg = ax_map.get_legend_handles_labels()
    ax_map.legend(handles=style_handles + h_reg, loc="best", ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    ax_bar = axes[1]
    rx = np.arange(len(reg_tbl))
    b1 = ax_bar.bar(rx, reg_tbl["n_has_q1"], width=0.62, color="#1b9e77", label="有 Q1 訓練戶 (總計 66 戶)")
    b2 = ax_bar.bar(rx, reg_tbl["n_no_q1"], bottom=reg_tbl["n_has_q1"], width=0.62, color="#e67e22", alpha=0.82, label="缺 Q1 訓練戶 (總計 134 戶)")
    for i, row in reg_tbl.iterrows():
        tot = int(row["n_hh"])
        ax_bar.text(
            i,
            tot + 0.8,
            f"Q1:{int(row['n_has_q1'])}/{tot}\n({row['q4_out_mean']:.0f}°F, min {row['q4_out_min']:.0f}°F)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax_bar.set_xticks(rx)
    ax_bar.set_xticklabels([f"R{int(r)}\n(暖氣 {hm:.1f})" for r, hm in zip(reg_tbl["region"], reg_tbl["q1_heat_mean"])])
    ax_bar.set_ylim(0, max(reg_tbl["n_hh"]) * 1.25)
    ax_bar.set_ylabel("住戶數（戶）")
    ax_bar.set_xlabel("氣候分區（括號為該區 Q1 平均暖氣耗能）")
    ax_bar.set_title("各氣候區之 Q1 冬季覆蓋度與 Q4 室外溫範圍")
    ax_bar.legend(loc="upper right", frameon=True, facecolor="white")

    fig.suptitle("合成氣候空間分佈與各區冬季樣本覆蓋診斷", y=0.98)
    fig.subplots_adjust(top=0.88, bottom=0.14, left=0.06, right=0.97, wspace=0.22)
    fig.savefig(OUT_DIR / "14_region_map_and_q1_coverage.png", dpi=DPI)
    plt.close(fig)

    print("\nSaved charts: 13_household_weather_clusters.png, 14_region_map_and_q1_coverage.png")


if __name__ == "__main__":
    run_analysis()
