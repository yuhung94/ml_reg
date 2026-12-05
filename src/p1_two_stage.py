"""P1: Leak-free Two-Stage OOF physical target coupling on locked v2_nodoy_reg."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, WEIGHTS, scores
    from compare_viewa_splits import (
        TAES_CFG,
        build_and_validate_submission,
        compare_predictions,
    )
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from fe_v2_experiment import build_v2_features
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS, scores
    from src.compare_viewa_splits import (
        TAES_CFG,
        build_and_validate_submission,
        compare_predictions,
    )
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.fe_v2_experiment import build_v2_features


S1_FIXED_CFG = {
    "indoor_temperature": (850, 0),
    "cooling_energy": (400, 0),
    "heating_energy": (350, 0),
    "fan_energy": (300, 0),
}
S1_REG = {"colsample_bytree": 0.8, "subsample": 0.8, "subsample_freq": 1}

LOCKED_BASE_VA = {
    "indoor_temperature": 0.90616,
    "cooling_energy": 0.57124,
    "heating_energy": 2.39086,
    "fan_energy": 3.09851,
    "weighted_mae": 1.57458,
}
LOCKED_BASE_VC = {
    "indoor_temperature": 1.00206,
    "cooling_energy": 3.13243,
    "heating_energy": 0.08750,
    "fan_energy": 3.66756,
    "weighted_mae": 1.77832,
}


def build_v2_nodoy_features(combined: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build the locked 62-feature v2_nodoy exogenous feature matrix."""
    x_full, variants = build_v2_features(combined)
    cols = [c for c in variants["all_v2"] if c != "dayofyear"]
    assert len(cols) == 62, f"Expected 62 v2_nodoy features, got {len(cols)}"
    return x_full[cols], cols


def build_all_hh_group5_folds(
    train: pd.DataFrame, region_map: dict[int, int], n_splits: int = 5
) -> tuple[dict[int, int], dict]:
    """Assign all 200 households to 5 folds, keeping Q1 households identical to region_load_viewA."""
    va_spec = build_stratified_view_a_folds(train, region_map, use_targets=True, n_splits=n_splits)
    q1_hh_fold: dict[int, int] = dict(va_spec["hh_fold_map"])

    hh_counts = train.groupby("household_id").size()
    non_q1_rows = [
        {
            "household_id": int(hh),
            "region": int(region_map[int(hh)]),
            "train_rows": int(hh_counts.loc[hh]),
        }
        for hh in sorted(region_map.keys())
        if int(hh) not in q1_hh_fold
    ]
    non_q1_df = (
        pd.DataFrame(non_q1_rows)
        .sort_values(["region", "train_rows", "household_id"], ascending=[True, False, True])
        .reset_index(drop=True)
    )

    all_hh_fold = dict(q1_hh_fold)
    for i, row in non_q1_df.iterrows():
        blk = i // n_splits
        pos = i % n_splits
        f_idx = pos if (blk % 2 == 0) else (n_splits - 1 - pos)
        all_hh_fold[int(row["household_id"])] = int(f_idx)

    assert len(all_hh_fold) == 200 and set(all_hh_fold.keys()) == set(range(1, 201))
    for h, f_idx in q1_hh_fold.items():
        assert all_hh_fold[h] == f_idx
    return all_hh_fold, va_spec


def _fit_predict_single_target(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_vals: list[pd.DataFrame],
    target: str,
    max_iter: int,
    es_rounds: int,
    n_jobs: int,
    colsample_bytree: float,
    subsample: float,
    subsample_freq: int,
    y_val_es: pd.Series | None = None,
    x_val_es: pd.DataFrame | None = None,
) -> tuple[list[np.ndarray], int]:
    """Fit one L1 LightGBM regressor and predict for one or more evaluation matrices."""
    mask = y_train.notna()
    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=max_iter,
        learning_rate=0.05,
        num_leaves=31,
        force_col_wise=True,
        colsample_bytree=colsample_bytree,
        subsample=subsample,
        subsample_freq=subsample_freq,
        verbosity=-1,
        n_jobs=n_jobs,
        random_state=42,
    )
    if es_rounds > 0 and y_val_es is not None and x_val_es is not None:
        val_mask = y_val_es.notna()
        model.fit(
            x_train.loc[mask],
            y_train.loc[mask],
            eval_set=[(x_val_es.loc[val_mask], y_val_es.loc[val_mask])],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        best_iter = int(model.best_iteration_ or max_iter)
    else:
        model.fit(x_train.loc[mask], y_train.loc[mask])
        best_iter = int(max_iter)

    preds = []
    for xv in x_vals:
        p = model.predict(xv)
        if target != TARGETS[0]:
            p = np.maximum(p, 0.0)
        preds.append(p.astype(np.float32))
    return preds, best_iter


def _fit_predict_all_targets_fixed(
    x_fit: pd.DataFrame,
    y_fit: pd.DataFrame,
    x_eval_list: list[pd.DataFrame],
    n_jobs: int,
) -> list[np.ndarray]:
    """Fit fixed-tree Stage 1 models for all 4 targets and return (N, 4) float32 arrays."""
    out_cols = [[] for _ in x_eval_list]
    for t in TARGETS:
        max_iter, es_rounds = S1_FIXED_CFG[t]
        preds, _ = _fit_predict_single_target(
            x_train=x_fit,
            y_train=y_fit[t],
            x_vals=x_eval_list,
            target=t,
            max_iter=max_iter,
            es_rounds=es_rounds,
            n_jobs=n_jobs,
            colsample_bytree=S1_REG["colsample_bytree"],
            subsample=S1_REG["subsample"],
            subsample_freq=S1_REG["subsample_freq"],
        )
        for i, arr in enumerate(preds):
            out_cols[i].append(arr)
    return [np.column_stack(cols).astype(np.float32) for cols in out_cols]


def _score_matrix(actual_df: pd.DataFrame, pred_arr: np.ndarray) -> dict[str, float]:
    pred_df = pd.DataFrame(pred_arr, index=actual_df.index, columns=TARGETS)
    return {k: round(v, 5) for k, v in scores(actual_df, pred_df).items()}


def run_stage1(job: str, out_npz: Path, n_jobs: int) -> None:
    """Execute one Stage 1 OOF prediction job and save verified .npz predictions."""
    t0 = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    combined = pd.concat([train, test], ignore_index=True)

    x_comb, cols = build_v2_nodoy_features(combined)
    x_train = x_comb.loc[train.index, cols]
    x_test = x_comb.loc[combined.index[len(train) :], cols]

    dates = pd.to_datetime(train["timestamp"], utc=True)
    months = dates.dt.month
    q1_mask = dates < "2017-04-01"
    pre_sep_mask = dates < "2017-09-01"
    sep_mask = dates >= "2017-09-01"

    region_map = compute_climate_regions(test)
    all_hh_fold, va_spec = build_all_hh_group5_folds(train, region_map)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1: {job}] features={len(cols)}, n_jobs={n_jobs}", flush=True)

    if job == "group5_va":
        train_oof = np.full((len(train), 4), np.nan, dtype=np.float32)
        test_oof = np.full((len(test), 4), np.nan, dtype=np.float32)
        test_fold_preds = []
        for k in range(5):
            val_hh = [h for h, f in all_hh_fold.items() if f == k]
            tr_val_mask = train["household_id"].isin(val_hh)
            tr_fit_mask = ~tr_val_mask
            te_val_mask = test["household_id"].isin(val_hh)
            assert not (tr_fit_mask & tr_val_mask).any()

            p_tr_val, p_te_all = _fit_predict_all_targets_fixed(
                x_train.loc[tr_fit_mask],
                train.loc[tr_fit_mask],
                [x_train.loc[tr_val_mask], x_test],
                n_jobs=n_jobs,
            )
            train_oof[tr_val_mask.to_numpy()] = p_tr_val
            test_oof[te_val_mask.to_numpy()] = p_te_all[te_val_mask.to_numpy()]
            test_fold_preds.append(p_te_all)
            print(
                f"  [group5_va] fold {k} (40 hh): Q1/all fit={int(tr_fit_mask.sum()):,}, "
                f"val={int(tr_val_mask.sum()):,}, full_val_wmae={_score_matrix(train.loc[tr_val_mask], p_tr_val)['weighted_mae']:.5f}",
                flush=True,
            )

        test_mean = np.mean(np.stack(test_fold_preds, axis=0), axis=0).astype(np.float32)
        test_mean[:, 1:] = np.maximum(test_mean[:, 1:], 0.0)
        for arr in [train_oof, test_mean, test_oof]:
            assert np.isfinite(arr).all()
            assert (arr[:, 1:] >= 0).all()

        print("  [group5_va] OOF Q1   :", _score_matrix(train.loc[q1_mask], train_oof[q1_mask.to_numpy()]))
        print("  [group5_va] OOF Q2-Q3:", _score_matrix(train.loc[~q1_mask], train_oof[(~q1_mask).to_numpy()]))
        print("  [group5_va] OOF Sep  :", _score_matrix(train.loc[sep_mask], train_oof[sep_mask.to_numpy()]))
        np.savez(out_npz, train_oof=train_oof, test_mean=test_mean, test_oof=test_oof)

    elif job == "group5_vc":
        train_oof = np.full((len(train), 4), np.nan, dtype=np.float32)
        sep_preds = []
        x_sep = x_train.loc[sep_mask]
        for k in range(5):
            val_hh = [h for h, f in all_hh_fold.items() if f == k]
            tr_val_mask = pre_sep_mask & train["household_id"].isin(val_hh)
            tr_fit_mask = pre_sep_mask & (~train["household_id"].isin(val_hh))
            assert not (sep_mask & tr_fit_mask).any(), "Sep leaked into group5_vc fit!"
            assert not (tr_fit_mask & tr_val_mask).any()

            p_tr_val, p_sep = _fit_predict_all_targets_fixed(
                x_train.loc[tr_fit_mask],
                train.loc[tr_fit_mask],
                [x_train.loc[tr_val_mask], x_sep],
                n_jobs=n_jobs,
            )
            train_oof[tr_val_mask.to_numpy()] = p_tr_val
            sep_preds.append(p_sep)
            print(
                f"  [group5_vc] fold {k}: fit={int(tr_fit_mask.sum()):,}, val={int(tr_val_mask.sum()):,}, "
                f"val_wmae={_score_matrix(train.loc[tr_val_mask], p_tr_val)['weighted_mae']:.5f}",
                flush=True,
            )

        sep_mean = np.mean(np.stack(sep_preds, axis=0), axis=0).astype(np.float32)
        sep_mean[:, 1:] = np.maximum(sep_mean[:, 1:], 0.0)
        train_oof[sep_mask.to_numpy()] = sep_mean
        assert np.isfinite(train_oof).all() and (train_oof[:, 1:] >= 0).all()

        print("  [group5_vc] OOF Jan-Aug:", _score_matrix(train.loc[pre_sep_mask], train_oof[pre_sep_mask.to_numpy()]))
        print("  [group5_vc] Pred Sep   :", _score_matrix(train.loc[sep_mask], train_oof[sep_mask.to_numpy()]))
        np.savez(out_npz, train_oof=train_oof)

    elif job == "calib_va_q1":
        q1_idx = train.index[q1_mask].to_numpy()
        q1_oof = np.full((len(q1_idx), 4), np.nan, dtype=np.float32)
        q1_pos_map = {int(orig_idx): i for i, orig_idx in enumerate(q1_idx)}
        test_fold_preds = []
        for f in va_spec["folds"]:
            fit_idx, val_idx = f["fit_idx"], f["val_idx"]
            p_val, p_te = _fit_predict_all_targets_fixed(
                x_train.loc[fit_idx],
                train.loc[fit_idx],
                [x_train.loc[val_idx], x_test],
                n_jobs=n_jobs,
            )
            pos = [q1_pos_map[int(i)] for i in val_idx]
            q1_oof[pos] = p_val
            test_fold_preds.append(p_te)
            print(
                f"  [calib_va_q1] fold {f['fold']}: fit={len(fit_idx):,}, val={len(val_idx):,}, "
                f"q1_val_wmae={_score_matrix(train.loc[val_idx], p_val)['weighted_mae']:.5f}",
                flush=True,
            )

        test_mean = np.mean(np.stack(test_fold_preds, axis=0), axis=0).astype(np.float32)
        test_mean[:, 1:] = np.maximum(test_mean[:, 1:], 0.0)
        assert np.isfinite(q1_oof).all() and (q1_oof[:, 1:] >= 0).all()
        assert np.isfinite(test_mean).all() and (test_mean[:, 1:] >= 0).all()
        print("  [calib_va_q1] OOF Q1:", _score_matrix(train.loc[q1_idx], q1_oof))
        np.savez(out_npz, q1_idx=q1_idx, q1_oof=q1_oof, test_mean=test_mean)

    elif job == "calib_va_q23":
        q23_idx = train.index[~q1_mask].to_numpy()
        q23_oof = np.full((len(q23_idx), 4), np.nan, dtype=np.float32)
        q23_pos_map = {int(orig_idx): i for i, orig_idx in enumerate(q23_idx)}
        for m in [4, 5, 6, 7, 8, 9]:
            val_mask = months == m
            fit_mask = (~q1_mask) & (months != m)
            assert not (q1_mask & fit_mask).any(), "Q1 leaked into calib_va_q23!"
            assert not (fit_mask & val_mask).any()
            [p_val] = _fit_predict_all_targets_fixed(
                x_train.loc[fit_mask],
                train.loc[fit_mask],
                [x_train.loc[val_mask]],
                n_jobs=n_jobs,
            )
            val_idx = train.index[val_mask]
            pos = [q23_pos_map[int(i)] for i in val_idx]
            q23_oof[pos] = p_val
            print(
                f"  [calib_va_q23] month {m}: fit={int(fit_mask.sum()):,}, val={len(val_idx):,}, "
                f"val_wmae={_score_matrix(train.loc[val_idx], p_val)['weighted_mae']:.5f}",
                flush=True,
            )

        assert np.isfinite(q23_oof).all() and (q23_oof[:, 1:] >= 0).all()
        print("  [calib_va_q23] OOF Q2-Q3:", _score_matrix(train.loc[q23_idx], q23_oof))
        np.savez(out_npz, q23_idx=q23_idx, q23_oof=q23_oof)

    elif job == "calib_vc":
        train_oof = np.full((len(train), 4), np.nan, dtype=np.float32)
        blocks = [(1, 2), (3, 4), (5, 6), (7, 8)]
        for m1, m2 in blocks:
            val_mask = months.isin([m1, m2])
            fit_mask = pre_sep_mask & (~val_mask)
            assert not (sep_mask & fit_mask).any(), "Sep leaked into calib_vc!"
            [p_val] = _fit_predict_all_targets_fixed(
                x_train.loc[fit_mask],
                train.loc[fit_mask],
                [x_train.loc[val_mask]],
                n_jobs=n_jobs,
            )
            train_oof[val_mask.to_numpy()] = p_val
            print(
                f"  [calib_vc] block {m1}-{m2}: fit={int(fit_mask.sum()):,}, val={int(val_mask.sum()):,}, "
                f"val_wmae={_score_matrix(train.loc[val_mask], p_val)['weighted_mae']:.5f}",
                flush=True,
            )

        [p_sep] = _fit_predict_all_targets_fixed(
            x_train.loc[pre_sep_mask],
            train.loc[pre_sep_mask],
            [x_train.loc[sep_mask]],
            n_jobs=n_jobs,
        )
        train_oof[sep_mask.to_numpy()] = p_sep
        assert np.isfinite(train_oof).all() and (train_oof[:, 1:] >= 0).all()
        print("  [calib_vc] OOF Jan-Aug:", _score_matrix(train.loc[pre_sep_mask], train_oof[pre_sep_mask.to_numpy()]))
        print("  [calib_vc] Pred Sep   :", _score_matrix(train.loc[sep_mask], train_oof[sep_mask.to_numpy()]))
        np.savez(out_npz, train_oof=train_oof)

    else:
        raise ValueError(f"Unknown Stage 1 job: {job}")

    print(f"[Stage 1: {job}] saved {out_npz} in {time.time() - t0:.1f}s", flush=True)


def _compute_all_s1_derived(
    s1_arr: np.ndarray,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Compute all Stage 1 cross-target & temporal signals aligned to frame.index."""
    time_utc = pd.to_datetime(frame["timestamp"], utc=True)
    order = pd.DataFrame(
        {"household_id": frame["household_id"], "time": time_utc},
        index=frame.index,
    ).sort_values(["household_id", "time"])
    idx = order.index
    previous = order["time"].groupby(order["household_id"]).diff().eq(pd.Timedelta(minutes=30))
    segments = (~previous).cumsum()

    s1_df = pd.DataFrame(s1_arr, index=frame.index, columns=["s1_indoor", "s1_cool", "s1_heat", "s1_fan"]).loc[idx]
    cool_sp = frame.loc[idx, "Indoor_CoolSetpoint"]
    heat_sp = frame.loc[idx, "Indoor_HeatSetpoint"]
    out_t = frame.loc[idx, "Outdoor_Temperature"]
    deadband = cool_sp - heat_sp

    d = pd.DataFrame(index=idx)
    for c in ["s1_indoor", "s1_cool", "s1_heat", "s1_fan"]:
        d[c] = s1_df[c]

    d["s1_hvac_sum"] = s1_df["s1_cool"] + s1_df["s1_heat"]
    d["s1_hvac_max"] = np.maximum(s1_df["s1_cool"], s1_df["s1_heat"])
    d["s1_hvac_diff"] = s1_df["s1_cool"] - s1_df["s1_heat"]
    d["s1_in_minus_cool_sp"] = s1_df["s1_indoor"] - cool_sp
    d["s1_heat_sp_minus_in"] = heat_sp - s1_df["s1_indoor"]
    d["s1_in_minus_out"] = s1_df["s1_indoor"] - out_t
    d["s1_in_pos_in_db"] = (s1_df["s1_indoor"] - heat_sp) / np.maximum(deadband, 0.5)

    seg_hvac = d["s1_hvac_sum"].groupby(segments)
    seg_in = d["s1_indoor"].groupby(segments)
    seg_fan = d["s1_fan"].groupby(segments)

    d["s1_hvac_sum_2h"] = seg_hvac.transform(lambda s: s.rolling(4, min_periods=1).mean())
    d["s1_hvac_sum_4h"] = seg_hvac.transform(lambda s: s.rolling(8, min_periods=1).mean())
    d["s1_indoor_2h_mean"] = seg_in.transform(lambda s: s.rolling(4, min_periods=1).mean())
    d["s1_indoor_diff_1h"] = d["s1_indoor"] - seg_in.shift(2)
    d["s1_hvac_sum_diff_1h"] = d["s1_hvac_sum"] - seg_hvac.shift(2)
    d["s1_hvac_sum_lead_1"] = seg_hvac.shift(-1) - d["s1_hvac_sum"]
    d["s1_fan_2h"] = seg_fan.transform(lambda s: s.rolling(4, min_periods=1).mean())

    for col in d.columns:
        d[col] = d[col].astype(np.float32)
    return d.loc[frame.index]


TARGET_S2_SPECS: dict[str, dict[str, list[str]]] = {
    "fan_energy": {
        "core": [
            "s1_indoor",
            "s1_cool",
            "s1_heat",
            "s1_hvac_sum",
            "s1_hvac_max",
            "s1_hvac_diff",
            "s1_in_minus_cool_sp",
            "s1_heat_sp_minus_in",
            "s1_in_minus_out",
            "s1_in_pos_in_db",
        ],
        "temporal": [
            "s1_hvac_sum_2h",
            "s1_hvac_sum_4h",
            "s1_indoor_2h_mean",
            "s1_indoor_diff_1h",
            "s1_hvac_sum_diff_1h",
            "s1_hvac_sum_lead_1",
        ],
    },
    "indoor_temperature": {
        "core": [
            "s1_cool",
            "s1_heat",
            "s1_fan",
            "s1_hvac_sum",
            "s1_hvac_max",
            "s1_hvac_diff",
        ],
        "temporal": [
            "s1_hvac_sum_2h",
            "s1_hvac_sum_4h",
            "s1_hvac_sum_diff_1h",
            "s1_hvac_sum_lead_1",
            "s1_fan_2h",
        ],
    },
    "cooling_energy": {
        "core": [
            "s1_indoor",
            "s1_heat",
            "s1_fan",
            "s1_in_minus_cool_sp",
            "s1_heat_sp_minus_in",
            "s1_in_minus_out",
            "s1_in_pos_in_db",
        ],
        "temporal": [
            "s1_indoor_2h_mean",
            "s1_indoor_diff_1h",
            "s1_fan_2h",
        ],
    },
    "heating_energy": {
        "core": [
            "s1_indoor",
            "s1_cool",
            "s1_fan",
            "s1_in_minus_cool_sp",
            "s1_heat_sp_minus_in",
            "s1_in_minus_out",
            "s1_in_pos_in_db",
        ],
        "temporal": [
            "s1_indoor_2h_mean",
            "s1_indoor_diff_1h",
            "s1_fan_2h",
        ],
    },
}


def get_s2_cols(target: str, feature_set: str) -> list[str]:
    """Return cross-target Stage 2 column names excluding self-target."""
    spec = TARGET_S2_SPECS[target]
    if feature_set == "core":
        return list(spec["core"])
    if feature_set == "full":
        return list(spec["core"]) + list(spec["temporal"])
    raise ValueError(f"Unknown feature_set: {feature_set}")


def _load_va_stage1_arrays(
    s1_va_npz: Path,
    s1_va_q23_npz: Path | None,
    train_len: int,
    test_s1_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    va_data = np.load(s1_va_npz)
    if s1_va_q23_npz is not None:
        q23_data = np.load(s1_va_q23_npz)
        s1_train = np.full((train_len, 4), np.nan, dtype=np.float32)
        s1_train[va_data["q1_idx"]] = va_data["q1_oof"]
        s1_train[q23_data["q23_idx"]] = q23_data["q23_oof"]
        assert np.isfinite(s1_train).all(), "Incomplete s1_train from calib_va_q1 + calib_va_q23"
    else:
        s1_train = va_data["train_oof"].astype(np.float32)
        assert len(s1_train) == train_len and np.isfinite(s1_train).all()

    s1_test = va_data[test_s1_key].astype(np.float32)
    assert np.isfinite(s1_test).all()
    return s1_train, s1_test


def _eval_view_target_taes(
    split_spec: dict,
    target: str,
    x_train_t: pd.DataFrame,
    train: pd.DataFrame,
    n_jobs: int,
    colsample_bytree: float,
    subsample: float,
    subsample_freq: int,
    x_test_t: pd.DataFrame | None = None,
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Run TAES for one target on a validation split spec and return metrics, oof, test_pred."""
    t0 = time.time()
    max_iter, es_rounds = TAES_CFG[target]
    eval_idx = split_spec["eval_idx"]
    oof = pd.Series(index=eval_idx, dtype=float)
    fold_maes: list[float] = []
    fold_iters: list[int] = []
    fold_test_preds: list[np.ndarray] = []

    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        eval_list = [x_train_t.loc[val_idx]]
        if x_test_t is not None:
            eval_list.append(x_test_t)
        preds, best_iter = _fit_predict_single_target(
            x_train=x_train_t.loc[fit_idx],
            y_train=train.loc[fit_idx, target],
            x_vals=eval_list,
            target=target,
            max_iter=max_iter,
            es_rounds=es_rounds,
            n_jobs=n_jobs,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            subsample_freq=subsample_freq,
            y_val_es=train.loc[val_idx, target] if es_rounds > 0 else None,
            x_val_es=x_train_t.loc[val_idx] if es_rounds > 0 else None,
        )
        oof.loc[val_idx] = preds[0]
        f_mae = float((train.loc[val_idx, target] - preds[0]).abs().mean())
        fold_maes.append(round(f_mae, 5))
        fold_iters.append(best_iter)
        if x_test_t is not None:
            fold_test_preds.append(preds[1])

    pooled_mae = round(float((train.loc[eval_idx, target] - oof).abs().mean()), 5)
    test_mean: np.ndarray | None = None
    if x_test_t is not None:
        test_mean = np.mean(np.stack(fold_test_preds, axis=0), axis=0).astype(np.float32)
        if target != TARGETS[0]:
            test_mean = np.maximum(test_mean, 0.0)

    info = {
        "pooled_mae": pooled_mae,
        "fold_maes": fold_maes,
        "fold_iters": fold_iters,
        "iter_mean": round(float(np.mean(fold_iters)), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return info, oof.to_numpy(dtype=np.float64), test_mean


def run_stage2(args: argparse.Namespace) -> None:
    """Run Stage 2 cross-target TAES across all 4 targets on region_load_viewA + sep_forward."""
    t_start = time.time()
    train = pd.read_csv(ROOT / "data/raw/train.csv")
    test = pd.read_csv(ROOT / "data/raw/test.csv")
    combined = pd.concat([train, test], ignore_index=True)

    x_comb_base, base_cols = build_v2_nodoy_features(combined)
    region_map = compute_climate_regions(test)
    splits = {
        "region_load_viewA": build_stratified_view_a_folds(train, region_map, use_targets=True),
        "sep_forward": build_splits(train)["sep_forward"],
    }

    s1_va_train, s1_va_test = _load_va_stage1_arrays(
        Path(args.s1_va_npz),
        Path(args.s1_va_q23_npz) if args.s1_va_q23_npz else None,
        train_len=len(train),
        test_s1_key=args.test_s1_key,
    )
    s1_vc_train = np.load(args.s1_vc_npz)["train_oof"].astype(np.float32)
    assert len(s1_vc_train) == len(train) and np.isfinite(s1_vc_train).all()

    s1_va_comb = np.vstack([s1_va_train, s1_va_test])
    d_va_comb = _compute_all_s1_derived(s1_va_comb, combined)
    d_va_train = d_va_comb.loc[train.index]
    d_va_test = d_va_comb.loc[combined.index[len(train) :]]

    # Compute View C Stage 1 derived signals strictly on train (zero test Q4 touch)
    d_vc_train = _compute_all_s1_derived(s1_vc_train, train)

    x_base_train = x_comb_base.loc[train.index]
    x_base_test = x_comb_base.loc[combined.index[len(train) :]]

    reg_cfg = {
        "colsample_bytree": args.colsample,
        "subsample": args.subsample,
        "subsample_freq": args.subsample_freq,
    }
    print("\n" + "=" * 88)
    print(f"RUNNING P1 STAGE 2 '{args.name}' (feature_set={args.feature_set}, test_s1={args.test_s1_key}, reg={reg_cfg})")
    print("=" * 88, flush=True)

    va_results: dict[str, dict] = {}
    vc_results: dict[str, dict] = {}
    test_preds_dict: dict[str, np.ndarray] = {}
    dual_pass: dict[str, bool] = {}

    for target in TARGETS:
        s2_cols = get_s2_cols(target, args.feature_set)
        assert f"s1_{'indoor' if target == 'indoor_temperature' else target.split('_')[0]}" not in s2_cols

        x_va_tr = pd.concat([x_base_train, d_va_train[s2_cols]], axis=1)
        x_va_te = pd.concat([x_base_test, d_va_test[s2_cols]], axis=1)
        x_vc_tr = pd.concat([x_base_train, d_vc_train[s2_cols]], axis=1)

        info_va, _, test_pred_t = _eval_view_target_taes(
            split_spec=splits["region_load_viewA"],
            target=target,
            x_train_t=x_va_tr,
            train=train,
            n_jobs=args.n_jobs,
            colsample_bytree=args.colsample,
            subsample=args.subsample,
            subsample_freq=args.subsample_freq,
            x_test_t=x_va_te,
        )
        info_vc, _, _ = _eval_view_target_taes(
            split_spec=splits["sep_forward"],
            target=target,
            x_train_t=x_vc_tr,
            train=train,
            n_jobs=args.n_jobs,
            colsample_bytree=args.colsample,
            subsample=args.subsample,
            subsample_freq=args.subsample_freq,
        )

        d_va = round(info_va["pooled_mae"] - LOCKED_BASE_VA[target], 5)
        d_vc = round(info_vc["pooled_mae"] - LOCKED_BASE_VC[target], 5)
        passed = (d_va < 0.0) and (d_vc < 0.0)
        dual_pass[target] = passed

        info_va["delta_vs_base"] = d_va
        info_vc["delta_vs_base"] = d_vc
        va_results[target] = info_va
        vc_results[target] = info_vc
        assert test_pred_t is not None
        test_preds_dict[target] = test_pred_t

        print(
            f"  [{target:18s}] ({len(x_va_tr.columns)} feat) | "
            f"ViewA={info_va['pooled_mae']:.5f} ({d_va:+.5f}) | "
            f"ViewC={info_vc['pooled_mae']:.5f} ({d_vc:+.5f}) | "
            f"dual_pass={passed} | iters_va={info_va['fold_iters']}",
            flush=True,
        )

    va_all_wmae = round(sum(va_results[t]["pooled_mae"] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)
    vc_all_wmae = round(sum(vc_results[t]["pooled_mae"] * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)
    va_sel_wmae = round(
        sum(
            (va_results[t]["pooled_mae"] if dual_pass[t] else LOCKED_BASE_VA[t]) * float(w)
            for t, w in zip(TARGETS, WEIGHTS)
        ),
        5,
    )
    vc_sel_wmae = round(
        sum(
            (vc_results[t]["pooled_mae"] if dual_pass[t] else LOCKED_BASE_VC[t]) * float(w)
            for t, w in zip(TARGETS, WEIGHTS)
        ),
        5,
    )

    print(
        f"\n  => ALL-4 Stage2 : ViewA={va_all_wmae:.5f} ({va_all_wmae - LOCKED_BASE_VA['weighted_mae']:+.5f}) | "
        f"ViewC={vc_all_wmae:.5f} ({vc_all_wmae - LOCKED_BASE_VC['weighted_mae']:+.5f})",
        flush=True,
    )
    print(
        f"  => SELECTIVE    : ViewA={va_sel_wmae:.5f} ({va_sel_wmae - LOCKED_BASE_VA['weighted_mae']:+.5f}) | "
        f"ViewC={vc_sel_wmae:.5f} ({vc_sel_wmae - LOCKED_BASE_VC['weighted_mae']:+.5f}) | "
        f"kept={[t for t in TARGETS if dual_pass[t]]}",
        flush=True,
    )

    out_json_path = Path(args.out_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    test_npz_path = out_json_path.parent / f"{args.name}_test_preds.npz"
    test_preds_mat = np.column_stack([test_preds_dict[t] for t in TARGETS]).astype(np.float32)
    assert np.isfinite(test_preds_mat).all() and (test_preds_mat[:, 1:] >= 0).all()
    np.savez(test_npz_path, test_preds=test_preds_mat)

    payload = {
        "name": args.name,
        "feature_set": args.feature_set,
        "test_s1_key": args.test_s1_key,
        "reg_params": reg_cfg,
        "n_jobs": args.n_jobs,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "view_a": va_results,
        "view_c": vc_results,
        "dual_pass": dual_pass,
        "summary": {
            "base_va_wmae": LOCKED_BASE_VA["weighted_mae"],
            "base_vc_wmae": LOCKED_BASE_VC["weighted_mae"],
            "all4_va_wmae": va_all_wmae,
            "all4_vc_wmae": vc_all_wmae,
            "selective_va_wmae": va_sel_wmae,
            "selective_vc_wmae": vc_sel_wmae,
            "kept_targets": [t for t in TARGETS if dual_pass[t]],
        },
        "test_pred_means": {t: round(float(test_preds_dict[t].mean()), 5) for t in TARGETS},
        "test_npz": str(test_npz_path),
    }
    out_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved {out_json_path} and {test_npz_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 Two-Stage OOF physical target coupling.")
    parser.add_argument("--mode", choices=["stage1", "stage2"], required=True)
    parser.add_argument(
        "--job",
        choices=["group5_va", "group5_vc", "calib_va_q1", "calib_va_q23", "calib_vc"],
    )
    parser.add_argument("--out-npz", type=str)
    parser.add_argument("--name", type=str)
    parser.add_argument("--s1-va-npz", type=str)
    parser.add_argument("--s1-va-q23-npz", type=str, default=None)
    parser.add_argument("--s1-vc-npz", type=str)
    parser.add_argument("--test-s1-key", choices=["test_mean", "test_oof"], default="test_mean")
    parser.add_argument("--feature-set", choices=["core", "full"], default="full")
    parser.add_argument("--colsample", type=float, default=0.8)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--subsample-freq", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=72)
    parser.add_argument("--out-json", type=str)
    args = parser.parse_args()

    if args.mode == "stage1":
        if not args.job or not args.out_npz:
            parser.error("--mode stage1 requires --job and --out-npz")
        run_stage1(args.job, Path(args.out_npz), n_jobs=args.n_jobs)
    else:
        if not args.name or not args.s1_va_npz or not args.s1_vc_npz or not args.out_json:
            parser.error("--mode stage2 requires --name, --s1-va-npz, --s1-vc-npz, and --out-json")
        run_stage2(args)


if __name__ == "__main__":
    main()
