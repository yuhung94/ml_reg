"""Shared leak-free tabular and sequence feature builders for P4 cross-family models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, WEIGHTS
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from dag_p2_stage2 import _compute_s1_v2_derived, build_routed_exog_features, get_s2_cols
    from dag_p2_stage3_fan import CORE_S3_COLS, PHYS_S3_COLS, TEMPORAL_S3_COLS, _build_s3_derived
    from hvac_stage1_features import build_v2_nodoy_base
    from p25_episode_trajectory import E1_COLS, E2_COLS, E3_COLS, E4_COLS, _build_all_episode_views, _load_s1_with_nohh, build_episode_features
    from p3_kalman_symmetry_pseudo import (
        DEFAULT_SCRATCH_ROOT,
        HH_FINGERPRINT_COLS,
        STD_SCHEDS,
        build_summer_masked_view_a_folds,
        compute_audit_b_detailed,
        make_symmetric_nohh_df,
    )
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.dag_p2_stage2 import _compute_s1_v2_derived, build_routed_exog_features, get_s2_cols
    from src.dag_p2_stage3_fan import CORE_S3_COLS, PHYS_S3_COLS, TEMPORAL_S3_COLS, _build_s3_derived
    from src.hvac_stage1_features import build_v2_nodoy_base
    from src.p25_episode_trajectory import E1_COLS, E2_COLS, E3_COLS, E4_COLS, _build_all_episode_views, _load_s1_with_nohh, build_episode_features
    from src.p3_kalman_symmetry_pseudo import (
        DEFAULT_SCRATCH_ROOT,
        HH_FINGERPRINT_COLS,
        STD_SCHEDS,
        build_summer_masked_view_a_folds,
        compute_audit_b_detailed,
        make_symmetric_nohh_df,
    )


SCHED_MAP = {s: i for i, s in enumerate(STD_SCHEDS)}


@dataclass
class P4Context:
    work_root: Path
    s2_dir: Path
    p25_dir: Path
    p3_dir: Path
    p4_dir: Path
    train: pd.DataFrame
    test: pd.DataFrame
    region_map: dict[int, int]
    va_split: dict[str, Any]
    vasm_split: dict[str, Any]
    vc_split: dict[str, Any]
    va_idx: np.ndarray
    vc_idx: np.ndarray
    p3_va: np.ndarray
    p3_vasm: np.ndarray
    p3_vc: np.ndarray
    p3_te: np.ndarray


def load_p4_context(work_root: Path | str = DEFAULT_SCRATCH_ROOT) -> P4Context:
    """Load train/test, CV splits, and cached P3 Teacher predictions."""
    wr = Path(work_root)
    p4_dir = wr / "p4_work"
    p4_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vasm_split = build_summer_masked_view_a_folds(train, region_map)
    vc_split = build_splits(train)["sep_forward"]
    p3 = np.load(wr / "p3_work" / "p3_champion_oof.npz")
    return P4Context(
        work_root=wr,
        s2_dir=wr / "s2_work",
        p25_dir=wr / "p25_work",
        p3_dir=wr / "p3_work",
        p4_dir=p4_dir,
        train=train,
        test=test,
        region_map=region_map,
        va_split=va_split,
        vasm_split=vasm_split,
        vc_split=vc_split,
        va_idx=p3["va_idx"].astype(np.int64),
        vc_idx=p3["vc_idx"].astype(np.int64),
        p3_va=p3["va_oof"].astype(np.float64),
        p3_vasm=p3["vasm_oof"].astype(np.float64),
        p3_vc=p3["vc_oof"].astype(np.float64),
        p3_te=p3["test_preds"].astype(np.float64),
    )


def detect_cat_cols(df: pd.DataFrame) -> list[str]:
    """Identify categorical and identifier columns cleanly."""
    cats = []
    for c in df.columns:
        dt = df[c].dtype
        if c in ("household_id", "Schedule", "climate_region") or dt.name in ("category", "object", "string"):
            cats.append(c)
    return cats


def _clean_cat_arr(s: pd.Series) -> np.ndarray:
    """Convert any categorical/object/numeric series into object string array with __MISSING__."""
    arr = s.astype(str).to_numpy()
    na = pd.isna(s).to_numpy()
    if na.any():
        arr = arr.copy()
        arr[na] = "__MISSING__"
    return arr.astype(object)


def prep_for_catboost(df: pd.DataFrame, cat_cols: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Convert categorical columns to clean str and numerics to float32 in one fast shot."""
    c_cols = list(cat_cols) if cat_cols is not None else detect_cat_cols(df)
    c_set = set(c_cols)
    cols_dict: dict[str, Any] = {}
    for c in df.columns:
        if c in c_set:
            cols_dict[c] = _clean_cat_arr(df[c])
        else:
            cols_dict[c] = df[c].to_numpy(dtype=np.float32, copy=False)
    return pd.DataFrame(cols_dict, index=df.index), c_cols


def prep_for_xgboost(dfs: list[pd.DataFrame], cat_cols: list[str] | None = None) -> list[pd.DataFrame]:
    """Align identical CategoricalDtype across DataFrames and cast numerics to float32 in one fast shot."""
    c_cols = list(cat_cols) if cat_cols is not None else detect_cat_cols(dfs[0])
    c_set = set(c_cols)
    cat_dtypes: dict[str, pd.CategoricalDtype] = {}
    cleaned_cats: list[dict[str, np.ndarray]] = [{} for _ in dfs]
    for c in c_cols:
        uniq: set[str] = set()
        for idx_d, df in enumerate(dfs):
            arr = _clean_cat_arr(df[c])
            cleaned_cats[idx_d][c] = arr
            uniq.update(pd.unique(arr).tolist())
        cat_dtypes[c] = pd.CategoricalDtype(categories=sorted(uniq), ordered=False)

    out_list = []
    for idx_d, df in enumerate(dfs):
        cols_dict: dict[str, Any] = {}
        for c in df.columns:
            if c in c_set:
                cols_dict[c] = pd.Categorical(cleaned_cats[idx_d][c], dtype=cat_dtypes[c])
            else:
                cols_dict[c] = df[c].to_numpy(dtype=np.float32, copy=False)
        out_list.append(pd.DataFrame(cols_dict, index=df.index))
    return out_list


def _compute_n_hpos_vectors(ctx: P4Context) -> dict[str, np.ndarray]:
    """Compute leak-free positive-heating exposure counts N_hpos(h) for VA, VA_SM, VC, and Test."""
    train = ctx.train
    h_all = train["household_id"].to_numpy(dtype=np.int32)
    y_h = train["heating_energy"].to_numpy(dtype=np.float64)
    y_pos = (y_h > 0.0) & np.isfinite(y_h)

    def _split_vec(split_spec: dict, eval_idx_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(len(eval_idx_arr), dtype=np.float64)
        pos_map = {int(o): i for i, o in enumerate(eval_idx_arr)}
        for f in split_spec["folds"]:
            fi = f["fit_idx"].to_numpy()
            vi = f["val_idx"].to_numpy()
            cnt = pd.Series(y_pos[fi].astype(int)).groupby(h_all[fi]).sum().to_dict()
            vals = np.array([float(cnt.get(int(h), 0)) for h in h_all[vi]], dtype=np.float64)
            out[[pos_map[int(o)] for o in vi]] = vals
        return out

    full_cnt = pd.Series(y_pos.astype(int)).groupby(h_all).sum().to_dict()
    n_pos_te = np.array([float(full_cnt.get(int(h), 0)) for h in ctx.test["household_id"].to_numpy()], dtype=np.float64)
    return {
        "n_pos_va": _split_vec(ctx.va_split, ctx.va_idx),
        "n_pos_vasm": _split_vec(ctx.vasm_split, ctx.va_idx),
        "n_pos_vc": _split_vec(ctx.vc_split, ctx.vc_idx),
        "n_pos_te": n_pos_te,
    }


def build_gbdt_target_data(
    ctx: P4Context,
    target: str,
    shared_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact leak-free feature matrices and upstream gates for one target (with optional cache)."""
    train, test = ctx.train, ctx.test
    cache = shared_cache if shared_cache is not None else {}
    if "views" not in cache and target in ("indoor_temperature", "cooling_energy"):
        cache["views"] = _build_all_episode_views(train, test, ctx.s2_dir)
    if "exog" not in cache and target in ("indoor_temperature", "cooling_energy", "heating_energy"):
        cache["exog"] = build_routed_exog_features(train, test)

    if target in ("indoor_temperature", "cooling_energy", "heating_energy"):
        x_tr_exog, x_te_exog, routed_cols = cache["exog"]
        exog_cols = list(routed_cols[target])
    if target in ("indoor_temperature", "cooling_energy"):
        views = cache["views"]

    if target == "indoor_temperature":
        s2_cols = get_s2_cols(target, "daga_in_temp", False, "nohh_heat")
        ep_cols = E1_COLS + E2_COLS + E3_COLS + E4_COLS
        x_va = pd.concat([x_tr_exog[exog_cols], views["d_va_tr"][s2_cols], views["ep_va_tr"][ep_cols]], axis=1)
        x_te = pd.concat([x_te_exog[exog_cols], views["d_va_te"][s2_cols], views["ep_va_te"][ep_cols]], axis=1)
        x_vc = pd.concat([x_tr_exog[exog_cols], views["d_vc_tr"][s2_cols], views["ep_vc_tr"][ep_cols]], axis=1)
        return {"target": target, "x_va": x_va, "x_vasm": x_va, "x_vc": x_vc, "x_te": x_te}

    if target == "cooling_energy":
        s2_cols = get_s2_cols(target, "daga_clean", False, "nohh_heat")
        ep_cols = E1_COLS + E2_COLS + ["prev_float_steps", "prev_float_cum_drift"]
        x_va = pd.concat([x_tr_exog[exog_cols], views["d_va_tr"][s2_cols], views["ep_va_tr"][ep_cols]], axis=1)
        x_te = pd.concat([x_te_exog[exog_cols], views["d_va_te"][s2_cols], views["ep_va_te"][ep_cols]], axis=1)
        x_vc = pd.concat([x_tr_exog[exog_cols], views["d_vc_tr"][s2_cols], views["ep_vc_tr"][ep_cols]], axis=1)
        return {
            "target": target,
            "x_va": x_va,
            "x_vc": x_vc,
            "x_te": x_te,
            "p_c_va": views["s1_va_pr"][ctx.va_idx, 0].astype(np.float64),
            "p_c_vc": views["s1_vc_pr"][ctx.vc_idx, 0].astype(np.float64),
            "p_c_te": views["s1_va_te_pr"][:, 0].astype(np.float64),
        }

    if target == "heating_energy":
        s2_cols = get_s2_cols(target, "daga_clean", False, "nohh_heat")
        ep_cols = E1_COLS + E3_COLS + ["prev_float_steps", "prev_float_cum_drift"]
        s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr = _load_s1_with_nohh(ctx.s2_dir, len(train))
        s1h = np.load(ctx.p3_dir / "s1_heat_nohh_pure.npz")
        q1_idx, q23_idx = s1h["q1_idx"], s1h["q23_idx"]
        combined = pd.concat([train, test], ignore_index=True)
        test_comb_idx = combined.index[len(train):]

        def _sym_ep(heat_q1: np.ndarray, heat_q23: np.ndarray, heat_te: np.ndarray | None, is_vc: bool = False):
            if is_vc:
                s_arr = s1_vc_tr.copy()
                s_arr[:, 2] = s1h["vc_train_oof"]
                d_df = _compute_s1_v2_derived(s_arr, s1_vc_pr, train, heat_prob_col="s1_p_heat_nohh")
                ep_df, _, _ = build_episode_features(train, s_arr, s1_vc_pr[:, 0], s1_vc_pr[:, 1])
                return d_df, ep_df
            assert heat_te is not None
            s_tr = s1_va_tr.copy()
            s_tr[q1_idx, 2] = heat_q1
            s_tr[q23_idx, 2] = heat_q23
            s_te = s1_va_te.copy()
            s_te[:, 2] = heat_te
            s_comb = np.vstack([s_tr, s_te])
            pr_comb = np.vstack([s1_va_pr, s1_va_te_pr])
            d_c = _compute_s1_v2_derived(s_comb, pr_comb, combined, heat_prob_col="s1_p_heat_nohh")
            ep_c, _, _ = build_episode_features(
                combined,
                s_comb,
                np.concatenate([s1_va_pr[:, 0], s1_va_te_pr[:, 0]]),
                np.concatenate([s1_va_pr[:, 1], s1_va_te_pr[:, 1]]),
            )
            d_tr = d_c.loc[train.index].reset_index(drop=True).set_axis(train.index)
            d_te = d_c.loc[test_comb_idx].reset_index(drop=True).set_axis(test.index)
            ep_tr = ep_c.loc[train.index].reset_index(drop=True).set_axis(train.index)
            ep_te = ep_c.loc[test_comb_idx].reset_index(drop=True).set_axis(test.index)
            return d_tr, d_te, ep_tr, ep_te

        d_va_sym, d_te_sym, ep_va_sym, ep_te_sym = _sym_ep(s1h["q1_oof"], s1h["q23_oof"], s1h["test_mean"])
        d_sm_sym, _, ep_sm_sym, _ = _sym_ep(s1h["vasm_q1_oof"], s1h["q23_oof"], s1h["test_mean"])
        d_vc_sym, ep_vc_sym = _sym_ep(np.empty(0), np.empty(0), None, is_vc=True)

        x_nohh_tr = make_symmetric_nohh_df(x_tr_exog, exog_cols, train["household_id"], ctx.region_map, True, True)
        x_nohh_te = make_symmetric_nohh_df(x_te_exog, exog_cols, test["household_id"], ctx.region_map, True, True)

        out_data = {
            "target": target,
            "x_nohh_va": pd.concat([x_nohh_tr, d_va_sym[s2_cols], ep_va_sym[ep_cols]], axis=1),
            "x_nohh_vasm": pd.concat([x_nohh_tr, d_sm_sym[s2_cols], ep_sm_sym[ep_cols]], axis=1),
            "x_nohh_vc": pd.concat([x_nohh_tr, d_vc_sym[s2_cols], ep_vc_sym[ep_cols]], axis=1),
            "x_nohh_te": pd.concat([x_nohh_te, d_te_sym[s2_cols], ep_te_sym[ep_cols]], axis=1),
            "x_whh_va": pd.concat([x_tr_exog[exog_cols], d_va_sym[s2_cols], ep_va_sym[ep_cols]], axis=1),
            "x_whh_vasm": pd.concat([x_tr_exog[exog_cols], d_sm_sym[s2_cols], ep_sm_sym[ep_cols]], axis=1),
            "x_whh_vc": pd.concat([x_tr_exog[exog_cols], d_vc_sym[s2_cols], ep_vc_sym[ep_cols]], axis=1),
            "x_whh_te": pd.concat([x_te_exog[exog_cols], d_te_sym[s2_cols], ep_te_sym[ep_cols]], axis=1),
            "p_h_va": s1_va_pr[ctx.va_idx, 1].astype(np.float64),
            "p_h_vc": s1_vc_pr[ctx.vc_idx, 1].astype(np.float64),
            "p_h_te": s1_va_te_pr[:, 1].astype(np.float64),
            **_compute_n_hpos_vectors(ctx),
        }
        return out_data

    if target == "fan_energy":
        kal = np.load(ctx.p3_dir / "kalman_v2_preds.npz")
        symh = np.load(ctx.p3_dir / "sym_heat_oof.npz")
        rfan = np.load(ctx.p3_dir / "refresh_fan_oof.npz")
        s1h = np.load(ctx.p3_dir / "s1_heat_nohh_pure.npz")
        p25 = np.load(ctx.p25_dir / "p25_champion_oof.npz")

        va1 = np.load(ctx.s2_dir / "s1_calib_v2_va_q1.npz")
        va23 = np.load(ctx.s2_dir / "s1_calib_v2_va_q23.npz")
        vc1 = np.load(ctx.s2_dir / "s1_calib_v2_vc.npz")
        nh1 = np.load(ctx.s2_dir / "s1_heat_prob_nohh_va_q1.npz")
        nh23 = np.load(ctx.s2_dir / "s1_heat_prob_nohh_va_q23.npz")
        nhvc = np.load(ctx.s2_dir / "s1_heat_prob_nohh_vc.npz")

        n_tr = len(train)
        q23_idx = va23["q23_idx"]
        up_va = np.full((n_tr, 3), np.nan, dtype=np.float32)
        up_va[ctx.va_idx, 0] = kal["win_va"]
        up_va[ctx.va_idx, 1] = p25["va_oof"][:, 1]
        up_va[ctx.va_idx, 2] = symh["win_va"]
        up_va[q23_idx, 0] = va23["q23_oof"][:, 0]
        up_va[q23_idx, 1] = np.where(va23["q23_prob"][:, 0] >= 0.40, va23["q23_oof"][:, 1], 0.0)
        up_va[q23_idx, 2] = np.where(nh23["q23_prob_nohh"] >= 0.35, s1h["q23_oof"], 0.0)

        up_vasm = up_va.copy()
        up_vasm[ctx.va_idx, 0] = kal["win_vasm"]
        up_vasm[ctx.va_idx, 2] = symh["win_vasm"]

        up_te = np.column_stack([kal["win_te"], p25["test_preds"][:, 1], symh["win_te"]]).astype(np.float32)

        pr_va = np.full((n_tr, 2), np.nan, dtype=np.float32)
        pr_va[ctx.va_idx, 0] = va1["q1_prob"][:, 0]
        pr_va[ctx.va_idx, 1] = nh1["q1_prob_nohh"]
        pr_va[q23_idx, 0] = va23["q23_prob"][:, 0]
        pr_va[q23_idx, 1] = nh23["q23_prob_nohh"]
        pr_te = np.column_stack([va1["test_prob_mean"][:, 0], nh1["test_prob_nohh_mean"]]).astype(np.float32)

        up_vc = np.full((n_tr, 3), np.nan, dtype=np.float32)
        up_vc[:, 0] = vc1["train_oof"][:, 0]
        up_vc[:, 1] = np.where(vc1["train_prob"][:, 0] >= 0.40, vc1["train_oof"][:, 1], 0.0)
        up_vc[:, 2] = np.where(nhvc["train_prob_nohh"] >= 0.35, s1h["vc_train_oof"], 0.0)
        up_vc[ctx.vc_idx, 0] = kal["win_vc"]
        up_vc[ctx.vc_idx, 1] = p25["vc_oof"][:, 1]
        up_vc[ctx.vc_idx, 2] = symh["win_vc"]
        pr_vc = np.column_stack([vc1["train_prob"][:, 0], nhvc["train_prob_nohh"]]).astype(np.float32)

        combined = pd.concat([train, test], ignore_index=True)
        x_base_c, base_cols = build_v2_nodoy_base(combined)
        t_c_idx = combined.index[n_tr:]

        fp_va_full = rfan["fp_va_full"].astype(np.float64)
        fp_vasm_full = rfan["fp_vasm_full"].astype(np.float64)
        fp_vc_full = rfan["fp_vc_full"].astype(np.float64)
        fp_te = rfan["fp_te"].astype(np.float64)

        d_va = _build_s3_derived(np.vstack([up_va, up_te]), np.vstack([pr_va, pr_te]), np.concatenate([fp_va_full, fp_te]), combined)
        d_sm = _build_s3_derived(np.vstack([up_vasm, up_te]), np.vstack([pr_va, pr_te]), np.concatenate([fp_vasm_full, fp_te]), combined)
        d_vc = _build_s3_derived(up_vc, pr_vc, fp_vc_full, train)

        wp_c = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS) + list(PHYS_S3_COLS)
        np_c = list(CORE_S3_COLS) + list(TEMPORAL_S3_COLS)

        x_base_tr = x_base_c.loc[train.index, base_cols]
        x_base_te = x_base_c.loc[t_c_idx, base_cols].reset_index(drop=True).set_axis(test.index)

        def _pair(d_mat: pd.DataFrame, idx_slice: pd.Index, xb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            sub_d = d_mat.loc[idx_slice].reset_index(drop=True).set_axis(xb.index)
            return pd.concat([xb, sub_d[wp_c]], axis=1), pd.concat([xb, sub_d[np_c]], axis=1)

        x_va_wp, x_va_np = _pair(d_va, train.index, x_base_tr)
        x_sm_wp, x_sm_np = _pair(d_sm, train.index, x_base_tr)
        x_te_wp, x_te_np = _pair(d_va, t_c_idx, x_base_te)
        x_vc_wp, x_vc_np = _pair(d_vc, train.index, x_base_tr)

        return {
            "target": target,
            "x_va_wp": x_va_wp,
            "x_va_np": x_va_np,
            "x_sm_wp": x_sm_wp,
            "x_sm_np": x_sm_np,
            "x_vc_wp": x_vc_wp,
            "x_vc_np": x_vc_np,
            "x_te_wp": x_te_wp,
            "x_te_np": x_te_np,
            "fp_va_full": fp_va_full,
            "fp_vasm_full": fp_vasm_full,
            "fp_vc_full": fp_vc_full,
            "fp_te": fp_te,
            "p_pos_va": rfan["p_pos_va"].astype(np.float64),
            "p_sat30_va": rfan["p_sat30_va"].astype(np.float64),
            "p_pos_sm": rfan["p_pos_sm"].astype(np.float64),
            "p_sat30_sm": rfan["p_sat30_sm"].astype(np.float64),
            "p_pos_vc": rfan["p_pos_vc"].astype(np.float64),
            "p_sat30_vc": rfan["p_sat30_vc"].astype(np.float64),
            "p_pos_te": rfan["p_pos_te"].astype(np.float64),
            "p_sat30_te": rfan["p_sat30_te"].astype(np.float64),
        }

    raise ValueError(f"Unsupported target: {target}")


def _build_symmetric_seq_table(
    frame: pd.DataFrame,
    region_map: dict[int, int],
    p_cool: np.ndarray,
    p_heat_nohh: np.ndarray,
    s1_heat_nohh: np.ndarray,
    fan_phys: np.ndarray,
    te_len: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Build strictly household-ID-free chronological continuous & categorical arrays plus contiguous segments."""
    n = len(frame)
    tr_n = n - te_len
    ts = pd.to_datetime(frame["timestamp"], utc=True)
    orig_pos = np.arange(n, dtype=np.int64)
    hh = frame["household_id"].to_numpy(dtype=np.int32)
    order_df = pd.DataFrame({"hh": hh, "ts": ts, "pos": orig_pos}).sort_values(["hh", "ts"]).reset_index(drop=True)
    idx = order_df["pos"].to_numpy()
    is_tr = idx < tr_n

    # Contiguous 30-min segments per household
    dt_m = order_df["ts"].groupby(order_df["hh"]).diff().dt.total_seconds() / 60.0
    new_seg = ((dt_m != 30.0) | dt_m.isna()).to_numpy()
    seg_ids = np.cumsum(new_seg)

    # Interpolate any rare exogenous gaps inside each segment cleanly (zero target contact)
    def _clean_col(col_name: str) -> pd.Series:
        s = frame.loc[idx, col_name].astype(np.float64)
        return s.groupby(seg_ids).ffill().bfill().fillna(float(s.median()))

    out_s = _clean_col("Outdoor_Temperature")
    hum_s = _clean_col("Outdoor_Humidity")
    csp_s = _clean_col("Indoor_CoolSetpoint")
    hsp_s = _clean_col("Indoor_HeatSetpoint")

    deadband = csp_s - hsp_s
    mid_sp = 0.5 * (csp_s + hsp_s)
    cool_delta = out_s - csp_s
    heat_delta = hsp_s - out_s
    out_minus_mid = out_s - mid_sp

    g_out = out_s.groupby(seg_ids)
    g_csp = csp_s.groupby(seg_ids)
    g_hsp = hsp_s.groupby(seg_ids)

    ewm_6h = g_out.transform(lambda s: s.ewm(halflife=8.32, min_periods=1).mean())
    ewm_24h = g_out.transform(lambda s: s.ewm(halflife=33.27, min_periods=1).mean())
    ewm_48h = g_out.transform(lambda s: s.ewm(halflife=66.54, min_periods=1).mean())

    d_out_p1 = g_out.diff(1).fillna(0.0)
    d_out_p2 = g_out.diff(2).fillna(0.0)
    d_out_n1 = (g_out.shift(-1) - out_s).fillna(0.0)
    d_csp_p1 = g_csp.diff(1).fillna(0.0)
    d_csp_n1 = (g_csp.shift(-1) - csp_s).fillna(0.0)
    d_hsp_p1 = g_hsp.diff(1).fillna(0.0)
    d_hsp_n1 = (g_hsp.shift(-1) - hsp_s).fillna(0.0)

    ts_ord = order_df["ts"]
    hr = ts_ord.dt.hour + ts_ord.dt.minute / 60.0
    dow = ts_ord.dt.dayofweek
    hr_rad = 2.0 * np.pi * hr.to_numpy() / 24.0
    dow_rad = 2.0 * np.pi * dow.to_numpy() / 7.0

    sp_anchor = mid_sp.to_numpy(dtype=np.float32)
    fp_ord = np.nan_to_num(fan_phys[idx], nan=0.0).astype(np.float32)
    pc_ord = np.nan_to_num(p_cool[idx], nan=0.0).astype(np.float32)
    ph_ord = np.nan_to_num(p_heat_nohh[idx], nan=0.0).astype(np.float32)
    sh_ord = np.nan_to_num(s1_heat_nohh[idx], nan=0.0).astype(np.float32)

    cont = np.column_stack(
        [
            out_s.to_numpy(),
            hum_s.to_numpy(),
            csp_s.to_numpy(),
            hsp_s.to_numpy(),
            deadband.to_numpy(),
            mid_sp.to_numpy(),
            cool_delta.to_numpy(),
            heat_delta.to_numpy(),
            out_minus_mid.to_numpy(),
            (out_s - ewm_6h).to_numpy(),
            (out_s - ewm_24h).to_numpy(),
            (out_s - ewm_48h).to_numpy(),
            (ewm_24h - mid_sp).to_numpy(),
            d_out_p1.to_numpy(),
            d_out_p2.to_numpy(),
            d_out_n1.to_numpy(),
            d_csp_p1.to_numpy(),
            d_csp_n1.to_numpy(),
            d_hsp_p1.to_numpy(),
            d_hsp_n1.to_numpy(),
            np.sin(hr_rad),
            np.cos(hr_rad),
            np.sin(dow_rad),
            np.cos(dow_rad),
            pc_ord,
            ph_ord,
            sh_ord,
            fp_ord,
        ]
    ).astype(np.float32)

    # Collapse custom_* schedules into symmetric 6-class index + 0..7 region index
    s_raw = frame.loc[idx, "Schedule"].astype(object).fillna("__MISSING__").astype(str).to_numpy()
    s_clean = np.where(np.isin(s_raw, ["Home", "Sleep", "Away", "Awake", "__MISSING__"]), s_raw, "__CUSTOM__")
    sched_ids = np.array([SCHED_MAP[s] for s in s_clean], dtype=np.int64)
    reg_ids = np.array([int(region_map[int(h)]) - 1 for h in order_df["hh"].to_numpy()], dtype=np.int64)

    # Anchors array: [mid_sp, 0.0, s1_heat_nohh, fp]
    anchors = np.column_stack([sp_anchor, np.zeros(n, dtype=np.float32), sh_ord, fp_ord]).astype(np.float32)

    # Segment boundaries (indices in sorted order array)
    seg_starts = np.where(new_seg)[0]
    seg_ends = np.append(seg_starts[1:], n)
    segments = [np.arange(s, e, dtype=np.int64) for s, e in zip(seg_starts, seg_ends)]
    return idx, cont, np.column_stack([sched_ids, reg_ids]), anchors, segments


def build_pytorch_sequence_inputs(ctx: P4Context) -> dict[str, Any]:
    """Prepare symmetric continuous sequences & split-specific priors for VA, VA_SM, and VC."""
    train, test = ctx.train, ctx.test
    n_tr, n_te = len(train), len(test)
    s1_va_tr, s1_va_pr, s1_va_te, s1_va_te_pr, s1_vc_tr, s1_vc_pr = _load_s1_with_nohh(ctx.s2_dir, n_tr)
    s1h = np.load(ctx.p3_dir / "s1_heat_nohh_pure.npz")
    rfan = np.load(ctx.p3_dir / "refresh_fan_oof.npz")

    # 1. Combined train+test sequence tables for VA & VA_SM (strictly exogenous + symmetric priors)
    comb = pd.concat([train, test], ignore_index=True)
    pc_comb = np.concatenate([s1_va_pr[:, 0], s1_va_te_pr[:, 0]])
    ph_comb = np.concatenate([s1_va_pr[:, 1], s1_va_te_pr[:, 1]])

    sh_va = np.zeros(n_tr, dtype=np.float32)
    sh_va[s1h["q1_idx"]] = s1h["q1_oof"]
    sh_va[s1h["q23_idx"]] = s1h["q23_oof"]
    sh_va_comb = np.concatenate([sh_va, s1h["test_mean"]])

    sh_sm = np.zeros(n_tr, dtype=np.float32)
    sh_sm[s1h["q1_idx"]] = s1h["vasm_q1_oof"]
    sh_sm[s1h["q23_idx"]] = s1h["q23_oof"]
    sh_sm_comb = np.concatenate([sh_sm, s1h["test_mean"]])

    fp_va_comb = np.concatenate([rfan["fp_va_full"], rfan["fp_te"]])
    fp_sm_comb = np.concatenate([rfan["fp_vasm_full"], rfan["fp_te"]])

    ord_va, cont_va, cats_va, anc_va, segs_va = _build_symmetric_seq_table(
        comb, ctx.region_map, pc_comb, ph_comb, sh_va_comb, fp_va_comb, te_len=n_te
    )
    ord_sm, cont_sm, cats_sm, anc_sm, segs_sm = _build_symmetric_seq_table(
        comb, ctx.region_map, pc_comb, ph_comb, sh_sm_comb, fp_sm_comb, te_len=n_te
    )

    # 2. Strict View C sequence table on train ONLY (zero test contact)
    ord_vc, cont_vc, cats_vc, anc_vc, segs_vc = _build_symmetric_seq_table(
        train,
        ctx.region_map,
        s1_vc_pr[:, 0],
        s1_vc_pr[:, 1],
        s1h["vc_train_oof"],
        rfan["fp_vc_full"],
        te_len=0,
    )

    y_tr_all = train[TARGETS].to_numpy(dtype=np.float32)
    y_comb = np.vstack([y_tr_all, np.full((n_te, len(TARGETS)), np.nan, dtype=np.float32)])

    return {
        "va": {
            "order": ord_va,
            "cont": cont_va,
            "cats": cats_va,
            "anchors": anc_va,
            "segments": segs_va,
            "y": y_comb[ord_va],
            "p_c": pc_comb[ord_va],
            "p_h": ph_comb[ord_va],
        },
        "vasm": {
            "order": ord_sm,
            "cont": cont_sm,
            "cats": cats_sm,
            "anchors": anc_sm,
            "segments": segs_sm,
            "y": y_comb[ord_sm],
            "p_c": pc_comb[ord_sm],
            "p_h": ph_comb[ord_sm],
        },
        "vc": {
            "order": ord_vc,
            "cont": cont_vc,
            "cats": cats_vc,
            "anchors": anc_vc,
            "segments": segs_vc,
            "y": y_tr_all[ord_vc],
            "p_c": s1_vc_pr[ord_vc, 0],
            "p_h": s1_vc_pr[ord_vc, 1],
        },
        "rfan": {
            "p_pos_va": rfan["p_pos_va"].astype(np.float64),
            "p_sat30_va": rfan["p_sat30_va"].astype(np.float64),
            "p_pos_sm": rfan["p_pos_sm"].astype(np.float64),
            "p_sat30_sm": rfan["p_sat30_sm"].astype(np.float64),
            "p_pos_vc": rfan["p_pos_vc"].astype(np.float64),
            "p_sat30_vc": rfan["p_sat30_vc"].astype(np.float64),
            "p_pos_te": rfan["p_pos_te"].astype(np.float64),
            "p_sat30_te": rfan["p_sat30_te"].astype(np.float64),
        },
        "gate_probs": {
            "p_c_va": s1_va_pr[ctx.va_idx, 0].astype(np.float64),
            "p_c_vc": s1_vc_pr[ctx.vc_idx, 0].astype(np.float64),
            "p_c_te": s1_va_te_pr[:, 0].astype(np.float64),
            "p_h_va": s1_va_pr[ctx.va_idx, 1].astype(np.float64),
            "p_h_vc": s1_vc_pr[ctx.vc_idx, 1].astype(np.float64),
            "p_h_te": s1_va_te_pr[:, 1].astype(np.float64),
        },
    }
