"""Climate-region clustering and stratified View A Q1 Group OOD CV splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

N_REGIONS = 8


def compute_weather_similarity(
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute household IDs, pairwise Test Outdoor_Temperature correlation, and MAE matrices."""
    ts = pd.to_datetime(test["timestamp"], utc=True)
    hh_ids = np.sort(test["household_id"].unique())
    t_piv = (
        test.assign(_ts=ts)
        .pivot(index="_ts", columns="household_id", values="Outdoor_Temperature")[hh_ids]
    )
    corr_t = t_piv.corr().to_numpy(dtype=np.float64)
    t_arr = t_piv.to_numpy(dtype=np.float64)
    n_hh = len(hh_ids)

    mae_t = np.zeros((n_hh, n_hh), dtype=np.float64)
    for i in range(n_hh):
        mae_t[i, :] = np.nanmean(np.abs(t_arr[:, i : i + 1] - t_arr), axis=0)
    mae_t = 0.5 * (mae_t + mae_t.T)
    np.fill_diagonal(mae_t, 0.0)
    np.fill_diagonal(corr_t, 1.0)
    return hh_ids, corr_t, mae_t


def compute_climate_regions(test: pd.DataFrame, n_regions: int = N_REGIONS) -> dict[int, int]:
    """Cluster households by pairwise Test Outdoor_Temperature MAE and order cold -> warm (1..K)."""
    hh_ids, _, mae_t = compute_weather_similarity(test)

    condensed = squareform(mae_t, checks=False)
    z = linkage(condensed, method="ward")
    raw_labels = fcluster(z, t=n_regions, criterion="maxclust")

    q4_mean = (
        test.groupby("household_id")["Outdoor_Temperature"]
        .mean()
        .reindex(hh_ids)
        .to_numpy(dtype=np.float64)
    )
    cluster_order = (
        pd.DataFrame({"raw": raw_labels, "q4_mean": q4_mean})
        .groupby("raw")["q4_mean"]
        .mean()
        .sort_values()
    )
    remap = {int(old): new_idx for new_idx, old in enumerate(cluster_order.index, start=1)}
    return {int(hh): remap[int(raw)] for hh, raw in zip(hh_ids, raw_labels)}


def compute_climate_space(test: pd.DataFrame, n_regions: int = N_REGIONS) -> pd.DataFrame:
    """Compute per-household climate region_id and sign-canonicalized 2D Classical MDS coords."""
    hh_ids, _, mae_t = compute_weather_similarity(test)
    region_map = compute_climate_regions(test, n_regions=n_regions)

    d2 = mae_t ** 2
    row_mean = d2.mean(axis=1, keepdims=True)
    col_mean = d2.mean(axis=0, keepdims=True)
    grand_mean = d2.mean()
    b = -0.5 * (d2 - row_mean - col_mean + grand_mean)
    eigvals, eigvecs = np.linalg.eigh(b)
    idx = np.argsort(eigvals)[::-1][:2]
    vals = np.maximum(eigvals[idx], 0.0)
    coords = eigvecs[:, idx] * np.sqrt(vals)

    q4_mean = (
        test.groupby("household_id")["Outdoor_Temperature"]
        .mean()
        .reindex(hh_ids)
        .to_numpy(dtype=np.float64)
    )
    ts = pd.to_datetime(test["timestamp"], utc=True)
    hr = ts.dt.hour + ts.dt.minute / 60.0
    prof = (
        test.assign(_hr=hr)
        .groupby(["household_id", "_hr"])["Outdoor_Temperature"]
        .mean()
        .reset_index()
    )
    angles = 2.0 * np.pi * prof["_hr"] / 24.0
    prof["_c"] = prof["Outdoor_Temperature"] * np.cos(angles)
    prof["_s"] = prof["Outdoor_Temperature"] * np.sin(angles)
    agg = prof.groupby("household_id")[["_c", "_s"]].sum().reindex(hh_ids)
    peak_utc_hr = ((np.arctan2(agg["_s"], agg["_c"]) * 24.0 / (2.0 * np.pi)) % 24.0).to_numpy(
        dtype=np.float64
    )

    if np.corrcoef(coords[:, 0], q4_mean)[0, 1] < 0:
        coords[:, 0] = -coords[:, 0]
    if np.corrcoef(coords[:, 1], peak_utc_hr)[0, 1] < 0:
        coords[:, 1] = -coords[:, 1]

    return pd.DataFrame(
        {
            "region_id": [region_map[int(h)] for h in hh_ids],
            "mds_1": coords[:, 0].astype(np.float32),
            "mds_2": coords[:, 1].astype(np.float32),
        },
        index=pd.Index(hh_ids, name="household_id"),
    )


def impute_outdoor_weather(
    combined: pd.DataFrame,
    test: pd.DataFrame,
    train_len: int,
    corr_threshold: float = 0.98,
    top_k: int = 3,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Repair missing Outdoor_Temperature and Outdoor_Humidity using top-K high-corr neighbors."""
    df = combined.copy()
    hh_ids, corr_t, mae_t = compute_weather_similarity(test)
    hh_to_pos = {int(h): i for i, h in enumerate(hh_ids)}

    stats: dict[str, int] = {
        "train_temp_before": int(df.iloc[:train_len]["Outdoor_Temperature"].isna().sum()),
        "train_hum_before": int(df.iloc[:train_len]["Outdoor_Humidity"].isna().sum()),
        "test_temp_before": int(df.iloc[train_len:]["Outdoor_Temperature"].isna().sum()),
        "test_hum_before": int(df.iloc[train_len:]["Outdoor_Humidity"].isna().sum()),
    }

    miss_any = df["Outdoor_Temperature"].isna() | df["Outdoor_Humidity"].isna()
    if not miss_any.any():
        stats.update(
            {
                "train_temp_after": stats["train_temp_before"],
                "train_temp_repaired": 0,
                "train_hum_after": stats["train_hum_before"],
                "train_hum_repaired": 0,
                "test_temp_after": stats["test_temp_before"],
                "test_temp_repaired": 0,
                "test_hum_after": stats["test_hum_before"],
                "test_hum_repaired": 0,
            }
        )
        return df, stats

    ts_all = pd.to_datetime(df["timestamp"], utc=True)
    affected_ts = set(ts_all.loc[miss_any].tolist())
    sub = df.loc[ts_all.isin(affected_ts), ["household_id", "Outdoor_Temperature", "Outdoor_Humidity"]].copy()
    sub["_ts"] = ts_all.loc[sub.index]

    for col in ["Outdoor_Temperature", "Outdoor_Humidity"]:
        piv = sub.pivot(index="_ts", columns="household_id", values=col).reindex(columns=hh_ids)
        piv_arr = piv.to_numpy(dtype=np.float64)
        ts_to_ridx = {t_val: idx for idx, t_val in enumerate(piv.index)}

        miss_idx = df.index[df[col].isna()]
        updates_idx: list = []
        updates_val: list[float] = []
        for row_idx in miss_idx:
            r_pos = ts_to_ridx[ts_all.at[row_idx]]
            c_pos = hh_to_pos[int(df.at[row_idx, "household_id"])]
            row_vals = piv_arr[r_pos]
            valid = np.isfinite(row_vals) & (corr_t[c_pos] >= corr_threshold)
            valid[c_pos] = False
            cand_cols = np.where(valid)[0]
            if cand_cols.size == 0:
                continue
            order = np.argsort(mae_t[c_pos, cand_cols])[:top_k]
            nbrs = cand_cols[order]
            w = 1.0 / np.maximum(mae_t[c_pos, nbrs], 0.05)
            imputed = float(np.sum(w * row_vals[nbrs]) / np.sum(w))
            updates_idx.append(row_idx)
            updates_val.append(imputed)

        if updates_idx:
            df.loc[updates_idx, col] = updates_val

    stats["train_temp_after"] = int(df.iloc[:train_len]["Outdoor_Temperature"].isna().sum())
    stats["train_temp_repaired"] = stats["train_temp_before"] - stats["train_temp_after"]
    stats["train_hum_after"] = int(df.iloc[:train_len]["Outdoor_Humidity"].isna().sum())
    stats["train_hum_repaired"] = stats["train_hum_before"] - stats["train_hum_after"]
    stats["test_temp_after"] = int(df.iloc[train_len:]["Outdoor_Temperature"].isna().sum())
    stats["test_temp_repaired"] = stats["test_temp_before"] - stats["test_temp_after"]
    stats["test_hum_after"] = int(df.iloc[train_len:]["Outdoor_Humidity"].isna().sum())
    stats["test_hum_repaired"] = stats["test_hum_before"] - stats["test_hum_after"]
    return df, stats


def _snake_assign_and_refine(
    hh_df: pd.DataFrame,
    use_targets: bool,
    n_splits: int,
) -> np.ndarray:
    """Assign households to folds with strict per-region balance and within-region swap refinement."""
    n = len(hh_df)
    target_rows = float(hh_df["q1_rows"].sum()) / n_splits
    target_heat = float(hh_df["heat_sum"].sum()) / n_splits
    target_fan = float(hh_df["fan_sum"].sum()) / n_splits

    folds = np.empty(n, dtype=int)
    for i in range(n):
        blk = i // n_splits
        pos = i % n_splits
        folds[i] = pos if (blk % 2 == 0) else (n_splits - 1 - pos)

    rows_arr = hh_df["q1_rows"].to_numpy(dtype=np.float64)
    heat_arr = hh_df["heat_sum"].to_numpy(dtype=np.float64)
    fan_arr = hh_df["fan_sum"].to_numpy(dtype=np.float64)
    reg_arr = hh_df["region"].to_numpy(dtype=int)

    def objective(f_arr: np.ndarray) -> float:
        r_s = np.bincount(f_arr, weights=rows_arr, minlength=n_splits)
        loss = float(np.sum(((r_s - target_rows) / target_rows) ** 2))
        if use_targets:
            h_s = np.bincount(f_arr, weights=heat_arr, minlength=n_splits)
            fn_s = np.bincount(f_arr, weights=fan_arr, minlength=n_splits)
            loss += float(np.sum(((h_s - target_heat) / target_heat) ** 2))
            loss += float(np.sum(((fn_s - target_fan) / target_fan) ** 2))
        return loss

    cur_loss = objective(folds)
    while True:
        best_pair: tuple[int, int] | None = None
        best_loss = cur_loss - 1e-12
        for i in range(n):
            for j in range(i + 1, n):
                if reg_arr[i] != reg_arr[j] or folds[i] == folds[j]:
                    continue
                folds[i], folds[j] = folds[j], folds[i]
                cand_loss = objective(folds)
                if cand_loss < best_loss:
                    best_loss = cand_loss
                    best_pair = (i, j)
                folds[i], folds[j] = folds[j], folds[i]
        if best_pair is None:
            break
        i, j = best_pair
        folds[i], folds[j] = folds[j], folds[i]
        cur_loss = best_loss

    return folds


def _assert_split_invariants(
    train: pd.DataFrame,
    q1_mask: pd.Series,
    folds_list: list[dict],
    hh_fold_map: dict[int, int],
    region_map: dict[int, int],
    n_splits: int,
) -> None:
    """Verify leak-free household isolation, Q1 coverage, and strict region/fold balance."""
    q1_idx_set = set(train.index[q1_mask].tolist())
    seen_val_idx: list = []
    seen_val_hh: list[int] = []

    for spec in folds_list:
        fit_set = set(spec["fit_idx"].tolist())
        val_set = set(spec["val_idx"].tolist())
        assert fit_set.isdisjoint(val_set), f"Fold {spec['fold']} has fit/val overlap"
        assert len(fit_set) + len(val_set) == len(train), f"Fold {spec['fold']} loses rows"
        seen_val_idx.extend(spec["val_idx"].tolist())
        seen_val_hh.extend(spec["val_hh"])

    assert len(seen_val_idx) == len(q1_idx_set), "Duplicate or missing Q1 validation indices"
    assert set(seen_val_idx) == q1_idx_set, "Union of val_idx does not match Q1 rows"

    q1_hh_set = set(int(h) for h in train.loc[q1_mask, "household_id"].unique())
    assert len(seen_val_hh) == len(q1_hh_set), "Households appear more than once across folds"
    assert set(seen_val_hh) == q1_hh_set, "Missing Q1 households across folds"

    fold_hh_counts = pd.Series(hh_fold_map).value_counts().reindex(range(n_splits), fill_value=0)
    assert int(fold_hh_counts.max() - fold_hh_counts.min()) <= 1, (
        f"Unbalanced fold household counts: {fold_hh_counts.to_dict()}"
    )

    df_check = pd.DataFrame(
        {
            "hh": list(hh_fold_map.keys()),
            "fold": list(hh_fold_map.values()),
            "region": [region_map[h] for h in hh_fold_map.keys()],
        }
    )
    reg_ct = pd.crosstab(df_check["fold"], df_check["region"]).reindex(range(n_splits), fill_value=0)
    for reg_col in reg_ct.columns:
        col_vals = reg_ct[reg_col]
        assert int(col_vals.max() - col_vals.min()) <= 1, (
            f"Region R{reg_col} unbalanced across folds: {col_vals.to_dict()}"
        )


def build_stratified_view_a_folds(
    train: pd.DataFrame,
    region_map: dict[int, int],
    use_targets: bool = True,
    n_splits: int = 5,
) -> dict:
    """Build deterministic region-stratified View A Q1 Group OOD 5-fold splits."""
    dates = pd.to_datetime(train["timestamp"], utc=True)
    q1_mask = dates < "2017-04-01"

    hh_q1 = (
        train.loc[q1_mask]
        .groupby("household_id")
        .agg(
            q1_rows=("timestamp", "size"),
            heat_sum=("heating_energy", "sum"),
            fan_sum=("fan_energy", "sum"),
        )
        .reset_index()
    )
    hh_q1["region"] = hh_q1["household_id"].map(region_map)
    if hh_q1["region"].isna().any():
        missing = hh_q1.loc[hh_q1["region"].isna(), "household_id"].tolist()
        raise ValueError(f"Households missing from region_map: {missing}")

    target_rows = float(hh_q1["q1_rows"].sum()) / n_splits
    target_heat = float(hh_q1["heat_sum"].sum()) / n_splits
    target_fan = float(hh_q1["fan_sum"].sum()) / n_splits

    if use_targets:
        hh_q1["_sort_key"] = (
            hh_q1["q1_rows"] / target_rows
            + hh_q1["heat_sum"] / target_heat
            + hh_q1["fan_sum"] / target_fan
        )
        label = "View A (Stratified Region+Load 5-Fold)"
    else:
        hh_q1["_sort_key"] = hh_q1["q1_rows"] / target_rows
        label = "View A (Stratified Region-Only 5-Fold)"

    hh_q1 = hh_q1.sort_values(
        ["region", "_sort_key", "household_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    fold_arr = _snake_assign_and_refine(hh_q1, use_targets=use_targets, n_splits=n_splits)
    hh_q1["fold"] = fold_arr
    hh_fold_map = {int(h): int(f) for h, f in zip(hh_q1["household_id"], hh_q1["fold"])}

    folds_list = []
    for k in range(n_splits):
        val_hh = sorted(int(h) for h, f in hh_fold_map.items() if f == k)
        val_mask = q1_mask & train["household_id"].isin(val_hh)
        fit_mask = ~val_mask
        folds_list.append(
            {
                "fold": k,
                "n_val_hh": len(val_hh),
                "val_hh": val_hh,
                "fit_idx": train.index[fit_mask],
                "val_idx": train.index[val_mask],
            }
        )

    _assert_split_invariants(
        train=train,
        q1_mask=q1_mask,
        folds_list=folds_list,
        hh_fold_map=hh_fold_map,
        region_map=region_map,
        n_splits=n_splits,
    )

    return {
        "label": label,
        "folds": folds_list,
        "eval_idx": train.index[q1_mask],
        "hh_fold_map": hh_fold_map,
    }


def summarize_view_a_folds(
    train: pd.DataFrame,
    split_spec: dict,
    region_map: dict[int, int],
    n_regions: int = N_REGIONS,
) -> pd.DataFrame:
    """Return per-fold row-weighted stats and climate-region household counts."""
    rows = []
    reg_cols = [f"R{r}" for r in range(1, n_regions + 1)]
    for f in split_spec["folds"]:
        val_df = train.loc[f["val_idx"]]
        val_hh = sorted(int(h) for h in val_df["household_id"].unique())
        reg_counts = {col: 0 for col in reg_cols}
        for h in val_hh:
            reg_counts[f"R{region_map[h]}"] += 1
        row = {
            "fold": int(f["fold"]),
            "n_hh": len(val_hh),
            "q1_rows": int(len(val_df)),
            "out_mean": round(float(val_df["Outdoor_Temperature"].mean()), 2),
            "heat_mean": round(float(val_df["heating_energy"].mean()), 2),
            "fan_mean": round(float(val_df["fan_energy"].mean()), 2),
            "cool_mean": round(float(val_df["cooling_energy"].mean()), 2),
        }
        row.update(reg_counts)
        rows.append(row)
    return pd.DataFrame(rows).set_index("fold")
