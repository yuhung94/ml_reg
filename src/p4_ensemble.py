"""P4 Cross-Family Per-Target Meta-Ensemble, Re-Anchored Kalman v2, Post-Processing & CSV Export."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, WEIGHTS
    from compare_viewa_splits import build_and_validate_submission
    from dag_p2_stage2 import build_routed_exog_features
    from p25_episode_trajectory import _build_all_episode_views
    from p3_kalman_symmetry_pseudo import (
        DEFAULT_SCRATCH_ROOT,
        EP_KAL_COLS,
        _fit_kalman_dt_model,
        _mae,
        _prepare_kalman_upstream_arrays,
        _run_kalman_rollout_fast,
        compute_audit_b_detailed,
        make_symmetric_nohh_df,
    )
    from p4_features import P4Context, load_p4_context
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS
    from src.compare_viewa_splits import build_and_validate_submission
    from src.dag_p2_stage2 import build_routed_exog_features
    from src.p25_episode_trajectory import _build_all_episode_views
    from src.p3_kalman_symmetry_pseudo import (
        DEFAULT_SCRATCH_ROOT,
        EP_KAL_COLS,
        _fit_kalman_dt_model,
        _mae,
        _prepare_kalman_upstream_arrays,
        _run_kalman_rollout_fast,
        compute_audit_b_detailed,
        make_symmetric_nohh_df,
    )
    from src.p4_features import P4Context, load_p4_context


FAMILIES = ["lgbm", "catboost", "xgboost", "pytorch"]


def _simplex_grid(n_models: int, step_inv: int = 20) -> np.ndarray:
    """Return all non-negative weight vectors summing to 1 in 1/step_inv increments."""
    out = []
    for cuts in itertools.combinations_with_replacement(range(step_inv + 1), n_models - 1):
        pts = (0,) + cuts + (step_inv,)
        w = [pts[i + 1] - pts[i] for i in range(n_models)]
        out.append(w)
    return np.array(out, dtype=np.float64) / float(step_inv)


def _optimize_simplex_blend(
    cands_va: list[np.ndarray],
    cands_sm: list[np.ndarray],
    cands_vc: list[np.ndarray],
    cands_te: list[np.ndarray],
    y_va: np.ndarray,
    y_vc: np.ndarray,
    base_va: float,
    base_sm: float,
    base_vc: float,
    post_fn=None,
    step_inv: int = 20,
    tol: float = 0.0002,
    tol_sm: float | None = None,
) -> tuple[np.ndarray, dict]:
    """Optimize multi-family simplex weights on multi-view MAE with NaN-safe non-regression guards."""
    weights = _simplex_grid(len(cands_va), step_inv=step_inv)
    mat_va = np.stack([a.astype(np.float64) for a in cands_va], axis=0)
    mat_sm = np.stack([a.astype(np.float64) for a in cands_sm], axis=0)
    mat_vc = np.stack([a.astype(np.float64) for a in cands_vc], axis=0)
    mat_te = np.stack([a.astype(np.float64) for a in cands_te], axis=0)

    ok_va = np.isfinite(y_va)
    ok_vc = np.isfinite(y_vc)
    y_va_ok = y_va[ok_va]
    y_vc_ok = y_vc[ok_vc]
    eff_tol_sm = tol if tol_sm is None else tol_sm

    best_obj = 1e12
    best_rec = None
    best_w = np.zeros(len(cands_va), dtype=np.float64)
    best_w[0] = 1.0

    for w in weights:
        ava = w @ mat_va
        asm = w @ mat_sm
        avc = w @ mat_vc
        if post_fn is not None:
            ava = post_fn(ava, "va")
            asm = post_fn(asm, "sm")
            avc = post_fn(avc, "vc")
        m_va = float(np.abs(y_va_ok - ava[ok_va]).mean())
        m_sm = float(np.abs(y_va_ok - asm[ok_va]).mean())
        m_vc = float(np.abs(y_vc_ok - avc[ok_vc]).mean())

        if m_va <= base_va + tol and m_sm <= base_sm + eff_tol_sm and m_vc <= base_vc + tol:
            obj = (m_va - base_va) + 0.5 * (m_sm - base_sm) + (m_vc - base_vc)
            if obj < best_obj - 1e-7:
                best_obj = obj
                best_w = w
                best_rec = {
                    "weights": [round(float(x), 4) for x in w],
                    "va": round(m_va, 5),
                    "vasm": round(m_sm, 5),
                    "vc": round(m_vc, 5),
                    "obj": round(obj, 6),
                }

    raw_va = best_w @ mat_va
    raw_sm = best_w @ mat_sm
    raw_vc = best_w @ mat_vc
    raw_te = best_w @ mat_te

    if best_rec is None:
        ava, asm, avc = cands_va[0], cands_sm[0], cands_vc[0]
        if post_fn is not None:
            ava = post_fn(ava, "va")
            asm = post_fn(asm, "sm")
            avc = post_fn(avc, "vc")
        best_rec = {
            "weights": best_w.tolist(),
            "va": round(_mae(y_va, ava), 5),
            "vasm": round(_mae(y_va, asm), 5),
            "vc": round(_mae(y_vc, avc), 5),
            "obj": 0.0,
            "retained_baseline": True,
        }

    b_va = post_fn(raw_va, "va") if post_fn is not None else raw_va
    b_sm = post_fn(raw_sm, "sm") if post_fn is not None else raw_sm
    b_vc = post_fn(raw_vc, "vc") if post_fn is not None else raw_vc
    b_te = post_fn(raw_te, "te") if post_fn is not None else raw_te
    return best_w, {
        "info": best_rec,
        "va": b_va, "vasm": b_sm, "vc": b_vc, "te": b_te,
        "raw_va": raw_va, "raw_vasm": raw_sm, "raw_vc": raw_vc, "raw_te": raw_te,
    }


class CachedKalmanV2Runner:
    """Trains or reloads P3 Kalman v2 (kal_blend_p25ep) boosters cleanly to score any Direct anchor."""

    def __init__(self, ctx: P4Context, n_jobs: int = 16) -> None:
        self.ctx = ctx
        self.bdir = ctx.p4_dir / "kal_v2_boosters"
        self.bdir.mkdir(parents=True, exist_ok=True)
        train, test = ctx.train, ctx.test
        dates_tr = pd.to_datetime(train["timestamp"], utc=True)
        dates_te = pd.to_datetime(test["timestamp"], utc=True)

        views = _build_all_episode_views(train, test, ctx.s2_dir)
        x_tr_exog, x_te_exog, routed_cols = build_routed_exog_features(train, test)
        in_cols = routed_cols["indoor_temperature"]
        x_tr_hh = x_tr_exog[in_cols].copy()
        x_te_hh = x_te_exog[in_cols].copy()
        x_tr_nohh = make_symmetric_nohh_df(x_tr_exog, in_cols, train["household_id"], ctx.region_map, True, True)
        x_te_nohh = make_symmetric_nohh_df(x_te_exog, in_cols, test["household_id"], ctx.region_map, True, True)

        _, _, _, _, _, ch_va, ch_vc, ch_te = _prepare_kalman_upstream_arrays(ctx.work_root, train, test, use_p25_ch=True)
        act_va = (views["ep_va_tr"]["cool_ep_active"].to_numpy() > 0.5) | (views["ep_va_tr"]["heat_ep_active"].to_numpy() > 0.5)
        act_vc = (views["ep_vc_tr"]["cool_ep_active"].to_numpy() > 0.5) | (views["ep_vc_tr"]["heat_ep_active"].to_numpy() > 0.5)
        act_te = (views["ep_va_te"]["cool_ep_active"].to_numpy() > 0.5) | (views["ep_va_te"]["heat_ep_active"].to_numpy() > 0.5)

        def _prep_tr_df(ch_arr, ep_df, act_arr):
            df = pd.DataFrame(
                {
                    "orig_pos": np.arange(len(train), dtype=np.int64),
                    "household_id": train["household_id"].to_numpy(dtype=np.int32),
                    "ts": dates_tr,
                    "Outdoor_Temperature": train["Outdoor_Temperature"].to_numpy(dtype=np.float64),
                    "Indoor_CoolSetpoint": train["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64),
                    "Indoor_HeatSetpoint": train["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64),
                    "indoor_temperature": train["indoor_temperature"].to_numpy(dtype=np.float64),
                    "s1_cool": ch_arr[:, 0],
                    "s1_heat": ch_arr[:, 1],
                    "any_act": act_arr,
                },
                index=train.index,
            )
            for c in EP_KAL_COLS:
                df[c] = ep_df[c].to_numpy(dtype=np.float32)
            df = df.sort_values(["household_id", "ts"]).copy()
            dt_m = df.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
            df["consec"] = (dt_m == 30.0).to_numpy()
            df["prev_orig_pos"] = df.groupby("household_id")["orig_pos"].shift(1).fillna(-1).astype(np.int64)
            df["t_prev"] = df.groupby("household_id")["indoor_temperature"].shift(1).to_numpy(dtype=np.float64)
            return df

        self.df_va = _prep_tr_df(ch_va, views["ep_va_tr"], act_va)
        self.df_vc = _prep_tr_df(ch_vc, views["ep_vc_tr"], act_vc)

        self.df_te = pd.DataFrame(
            {
                "orig_pos": np.arange(len(test), dtype=np.int64),
                "household_id": test["household_id"].to_numpy(dtype=np.int32),
                "ts": dates_te,
                "Outdoor_Temperature": test["Outdoor_Temperature"].to_numpy(dtype=np.float64),
                "Indoor_CoolSetpoint": test["Indoor_CoolSetpoint"].to_numpy(dtype=np.float64),
                "Indoor_HeatSetpoint": test["Indoor_HeatSetpoint"].to_numpy(dtype=np.float64),
                "s1_cool": ch_te[:, 0],
                "s1_heat": ch_te[:, 1],
                "any_act": act_te,
            },
            index=test.index,
        )
        for c in EP_KAL_COLS:
            self.df_te[c] = views["ep_va_te"][c].to_numpy(dtype=np.float32)
        self.df_te = self.df_te.sort_values(["household_id", "ts"]).copy()
        self.te_ord = self.df_te["orig_pos"].to_numpy()
        self.df_te = self.df_te.reset_index(drop=True)

        self.x_tr_hh, self.x_tr_nohh = x_tr_hh, x_tr_nohh
        self.x_te_hh_ord = x_te_hh.iloc[self.te_ord].reset_index(drop=True)
        self.x_te_nohh_ord = x_te_nohh.iloc[self.te_ord].reset_index(drop=True)

        # Sep split handoff & Q4 handoff
        pre_last = self.df_vc.loc[self.df_vc["ts"] < "2017-09-01"].groupby("household_id").last()
        self.sep_sub = self.df_vc.loc[self.df_vc["ts"] >= "2017-09-01"].copy().reset_index(drop=True)
        sep_first = self.sep_sub.groupby("household_id").first()
        self.init_sep = np.full(200, np.nan, dtype=np.float64)
        for h in range(1, 201):
            if h in pre_last.index and h in sep_first.index:
                if abs((sep_first.loc[h, "ts"] - pre_last.loc[h, "ts"]).total_seconds() / 60.0 - 30.0) < 1e-6:
                    self.init_sep[h - 1] = float(pre_last.loc[h, "indoor_temperature"])
        self.sep_orig_pos = self.sep_sub["orig_pos"].to_numpy()
        tr_last = self.df_vc.groupby("household_id").last()
        self.init_q4 = np.array([float(tr_last.loc[h, "indoor_temperature"]) for h in range(1, 201)], dtype=np.float64)
        self.va_pos_map = {int(o): i for i, o in enumerate(ctx.va_idx)}
        self.vc_pos_map = {int(o): i for i, o in enumerate(ctx.vc_idx)}

        # Load or fit the 24 cached Kalman v2 dT Boosters (12 whh + 12 nohh)
        self.boosters = self._load_or_fit_boosters(n_jobs)

    def _load_or_fit_boosters(self, n_jobs: int) -> dict[str, list[lgb.Booster]]:
        names_expected = []
        for branch in ["whh", "nohh"]:
            for i in range(5):
                names_expected.append(f"{branch}_va_f{i}.txt")
                names_expected.append(f"{branch}_vasm_f{i}.txt")
            names_expected.extend([f"{branch}_vc.txt", f"{branch}_full.txt"])

        if all((self.bdir / fn).exists() for fn in names_expected):
            print("[Kalman v2 Cache] Loaded 24 cached dT boosters cleanly.", flush=True)
        else:
            print("[Kalman v2 Cache] Fitting & saving 24 Kalman v2 dT boosters...", flush=True)
            train = self.ctx.train
            t_p, p_p = self.df_va["orig_pos"].to_numpy(), self.df_va["prev_orig_pos"].to_numpy()
            safe_p = np.where(p_p >= 0, p_p, 0)
            base_ok = (
                self.df_va["consec"].to_numpy()
                & (p_p >= 0)
                & self.df_va["indoor_temperature"].notna().to_numpy()
                & self.df_va["t_prev"].notna().to_numpy()
            )
            ok_pre = (
                (self.df_vc["ts"] < "2017-09-01").to_numpy()
                & self.df_vc["consec"].to_numpy()
                & self.df_vc["indoor_temperature"].notna().to_numpy()
                & self.df_vc["t_prev"].notna().to_numpy()
            )
            ok_full = (
                self.df_vc["consec"].to_numpy()
                & self.df_vc["indoor_temperature"].notna().to_numpy()
                & self.df_vc["t_prev"].notna().to_numpy()
            )

            for branch, x_mat in [("whh", self.x_tr_hh), ("nohh", self.x_tr_nohh)]:
                for sp_name, sp_obj in [("va", self.ctx.va_split), ("vasm", self.ctx.vasm_split)]:
                    for f_i, f in enumerate(sp_obj["folds"]):
                        fit_m = np.zeros(len(train), dtype=bool)
                        fit_m[f["fit_idx"].to_numpy()] = True
                        sf = self.df_va.loc[base_ok & fit_m[t_p] & fit_m[safe_p]]
                        m = _fit_kalman_dt_model(sf, x_mat.loc[sf["orig_pos"].to_numpy()], sf["t_prev"].to_numpy(), sf["indoor_temperature"].to_numpy(), EP_KAL_COLS, n_jobs, 43 + f_i)
                        m.booster_.save_model(str(self.bdir / f"{branch}_{sp_name}_f{f_i}.txt"))
                sf_pre = self.df_vc.loc[ok_pre]
                m_vc = _fit_kalman_dt_model(sf_pre, x_mat.loc[sf_pre["orig_pos"].to_numpy()], sf_pre["t_prev"].to_numpy(), sf_pre["indoor_temperature"].to_numpy(), EP_KAL_COLS, n_jobs, 43)
                m_vc.booster_.save_model(str(self.bdir / f"{branch}_vc.txt"))
                sf_full = self.df_vc.loc[ok_full]
                m_full = _fit_kalman_dt_model(sf_full, x_mat.loc[sf_full["orig_pos"].to_numpy()], sf_full["t_prev"].to_numpy(), sf_full["indoor_temperature"].to_numpy(), EP_KAL_COLS, n_jobs, 43)
                m_full.booster_.save_model(str(self.bdir / f"{branch}_full.txt"))

        out: dict[str, list[lgb.Booster]] = {}
        for branch in ["whh", "nohh"]:
            out[f"{branch}_va"] = [lgb.Booster(model_file=str(self.bdir / f"{branch}_va_f{i}.txt")) for i in range(5)]
            out[f"{branch}_vasm"] = [lgb.Booster(model_file=str(self.bdir / f"{branch}_vasm_f{i}.txt")) for i in range(5)]
            out[f"{branch}_vc"] = [lgb.Booster(model_file=str(self.bdir / f"{branch}_vc.txt"))]
            out[f"{branch}_full"] = [lgb.Booster(model_file=str(self.bdir / f"{branch}_full.txt"))]
        return out

    def apply_grid(
        self,
        dir_va: np.ndarray,
        dir_vasm: np.ndarray,
        dir_vc: np.ndarray,
        dir_te: np.ndarray,
        lam_pairs: list[tuple[float, float]],
        alpha_dt: float = 0.30,
    ) -> dict[tuple[float, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Run Kalman v2 blend across VA, VA_SM, VC, Test for a list of (lam_act, lam_flt) pairs."""
        train = self.ctx.train
        out_va = {lp: np.empty_like(dir_va, dtype=np.float64) for lp in lam_pairs}
        out_sm = {lp: np.empty_like(dir_vasm, dtype=np.float64) for lp in lam_pairs}

        for sp_obj, d_arr, out_d, tag in [
            (self.ctx.va_split, dir_va, out_va, "va"),
            (self.ctx.vasm_split, dir_vasm, out_sm, "vasm"),
        ]:
            for f_i, f in enumerate(sp_obj["folds"]):
                vi = f["val_idx"].to_numpy()
                vm = np.zeros(len(train), dtype=bool)
                vm[vi] = True
                sub_v = self.df_va.loc[vm[self.df_va["orig_pos"].to_numpy()]].copy().reset_index(drop=True)
                vo = sub_v["orig_pos"].to_numpy()
                vpos = np.array([self.va_pos_map[int(o)] for o in vo])
                dv = d_arr[vpos]
                f_v = sub_v.assign(_d=dv).groupby("household_id")["_d"].first()
                init_v = np.full(200, np.nan, dtype=np.float64)
                for h, val in f_v.items():
                    init_v[int(h) - 1] = float(val)
                p_whh, _ = _run_kalman_rollout_fast(sub_v, self.x_tr_hh.loc[vo].reset_index(drop=True), init_v, dv, [self.boosters[f"whh_{tag}"][f_i]], lam_pairs, ep_cols=EP_KAL_COLS, any_act_arr=sub_v["any_act"].to_numpy())
                p_nohh, _ = _run_kalman_rollout_fast(sub_v, self.x_tr_nohh.loc[vo].reset_index(drop=True), init_v, dv, [self.boosters[f"nohh_{tag}"][f_i]], lam_pairs, ep_cols=EP_KAL_COLS, any_act_arr=sub_v["any_act"].to_numpy())
                for lp in lam_pairs:
                    out_d[lp][vpos] = alpha_dt * p_whh[lp] + (1.0 - alpha_dt) * p_nohh[lp]

        # VC Sep
        d_sep_v = dir_vc[[self.vc_pos_map[int(o)] for o in self.sep_orig_pos]]
        pc_whh, _ = _run_kalman_rollout_fast(self.sep_sub, self.x_tr_hh.loc[self.sep_orig_pos].reset_index(drop=True), self.init_sep, d_sep_v, self.boosters["whh_vc"], lam_pairs, ep_cols=EP_KAL_COLS, any_act_arr=self.sep_sub["any_act"].to_numpy())
        pc_nohh, _ = _run_kalman_rollout_fast(self.sep_sub, self.x_tr_nohh.loc[self.sep_orig_pos].reset_index(drop=True), self.init_sep, d_sep_v, self.boosters["nohh_vc"], lam_pairs, ep_cols=EP_KAL_COLS, any_act_arr=self.sep_sub["any_act"].to_numpy())
        out_vc = {}
        for lp in lam_pairs:
            full_s = np.empty(len(train), dtype=np.float64)
            full_s[self.sep_orig_pos] = alpha_dt * pc_whh[lp] + (1.0 - alpha_dt) * pc_nohh[lp]
            out_vc[lp] = full_s[self.ctx.vc_idx]

        # Test Q4
        d_te_ord = dir_te[self.te_ord]
        pt_whh, _ = _run_kalman_rollout_fast(self.df_te, self.x_te_hh_ord, self.init_q4, d_te_ord, self.boosters["whh_full"], lam_pairs, ep_cols=EP_KAL_COLS, any_act_arr=self.df_te["any_act"].to_numpy())
        pt_nohh, _ = _run_kalman_rollout_fast(self.df_te, self.x_te_nohh_ord, self.init_q4, d_te_ord, self.boosters["nohh_full"], lam_pairs, ep_cols=EP_KAL_COLS, any_act_arr=self.df_te["any_act"].to_numpy())
        out_te = {}
        for lp in lam_pairs:
            q4 = np.empty(len(self.ctx.test), dtype=np.float64)
            q4[self.te_ord] = alpha_dt * pt_whh[lp] + (1.0 - alpha_dt) * pt_nohh[lp]
            out_te[lp] = q4

        return {lp: (out_va[lp], out_sm[lp], out_vc[lp], out_te[lp]) for lp in lam_pairs}


def run_ensemble(args: argparse.Namespace) -> None:
    """Evaluate all 4 families, optimize per-target cross-family ensembles, re-anchor Kalman, and export CSV."""
    t0 = time.time()
    ctx = load_p4_context(args.work_root)
    va_idx, vc_idx = ctx.va_idx, ctx.vc_idx
    y_va = ctx.train.loc[va_idx, TARGETS].to_numpy(dtype=np.float64)
    y_vc = ctx.train.loc[vc_idx, TARGETS].to_numpy(dtype=np.float64)

    # Load CatBoost, XGBoost, PyTorch Seq checkpoints
    cb = {t: np.load(ctx.p4_dir / f"catboost_{t}_oof.npz") for t in TARGETS}
    xgb = {t: np.load(ctx.p4_dir / f"xgboost_{t}_oof.npz") for t in TARGETS}
    pt = np.load(ctx.p4_dir / "pytorch_seq_oof.npz")

    # Upstream P2.5 / P3 building blocks
    p25 = np.load(ctx.p25_dir / "p25_champion_oof.npz")
    symh = np.load(ctx.p3_dir / "sym_heat_oof.npz")
    rfan = np.load(ctx.p3_dir / "refresh_fan_oof.npz")
    p25_h07 = np.load(ctx.p25_dir / "p25_heat_ep_col07_oof.npz")
    p25_hlt = np.load(ctx.p25_dir / "p25_heat_ep_lt_huber_oof.npz")

    kal_runner = CachedKalmanV2Runner(ctx, n_jobs=args.n_jobs)
    lam_grid = [(0.20, 0.20), (0.25, 0.25), (0.30, 0.30), (0.35, 0.35), (0.15, 0.25)]

    # 1. Single-family benchmark comparison table (incl. Kalman v2 on each Direct family)
    print("\n" + "=" * 96)
    print("[P4 SINGLE-FAMILY BENCHMARK]")
    cb_in_kal = kal_runner.apply_grid(cb["indoor_temperature"]["direct_va"], cb["indoor_temperature"]["direct_vasm"], cb["indoor_temperature"]["direct_vc"], cb["indoor_temperature"]["direct_te"], [(0.30, 0.30)])[(0.30, 0.30)]
    xgb_in_kal = kal_runner.apply_grid(xgb["indoor_temperature"]["direct_va"], xgb["indoor_temperature"]["direct_vasm"], xgb["indoor_temperature"]["direct_vc"], xgb["indoor_temperature"]["direct_te"], [(0.30, 0.30)])[(0.30, 0.30)]
    pt_in_kal = kal_runner.apply_grid(pt["gated_va"][:, 0], pt["gated_vasm"][:, 0], pt["gated_vc"][:, 0], pt["gated_te"][:, 0], [(0.30, 0.30)])[(0.30, 0.30)]

    family_matrices = {
        "lgbm_p3": (ctx.p3_va, ctx.p3_vasm, ctx.p3_vc, ctx.p3_te),
        "catboost": (
            np.column_stack([cb["indoor_temperature"]["direct_va"], cb["cooling_energy"]["gated_va"], cb["heating_energy"]["eb150_va"], cb["fan_energy"]["win_va"]]),
            np.column_stack([cb["indoor_temperature"]["direct_vasm"], cb["cooling_energy"]["gated_va"], cb["heating_energy"]["eb150_vasm"], cb["fan_energy"]["win_vasm"]]),
            np.column_stack([cb["indoor_temperature"]["direct_vc"], cb["cooling_energy"]["gated_vc"], cb["heating_energy"]["eb150_vc"], cb["fan_energy"]["win_vc"]]),
            np.column_stack([cb["indoor_temperature"]["direct_te"], cb["cooling_energy"]["gated_te"], cb["heating_energy"]["eb150_te"], cb["fan_energy"]["win_te"]]),
        ),
        "catboost_kal30": (
            np.column_stack([cb_in_kal[0], cb["cooling_energy"]["gated_va"], cb["heating_energy"]["eb150_va"], cb["fan_energy"]["win_va"]]),
            np.column_stack([cb_in_kal[1], cb["cooling_energy"]["gated_va"], cb["heating_energy"]["eb150_vasm"], cb["fan_energy"]["win_vasm"]]),
            np.column_stack([cb_in_kal[2], cb["cooling_energy"]["gated_vc"], cb["heating_energy"]["eb150_vc"], cb["fan_energy"]["win_vc"]]),
            np.column_stack([cb_in_kal[3], cb["cooling_energy"]["gated_te"], cb["heating_energy"]["eb150_te"], cb["fan_energy"]["win_te"]]),
        ),
        "xgboost": (
            np.column_stack([xgb["indoor_temperature"]["direct_va"], xgb["cooling_energy"]["gated_va"], xgb["heating_energy"]["eb150_va"], xgb["fan_energy"]["win_va"]]),
            np.column_stack([xgb["indoor_temperature"]["direct_vasm"], xgb["cooling_energy"]["gated_va"], xgb["heating_energy"]["eb150_vasm"], xgb["fan_energy"]["win_vasm"]]),
            np.column_stack([xgb["indoor_temperature"]["direct_vc"], xgb["cooling_energy"]["gated_vc"], xgb["heating_energy"]["eb150_vc"], xgb["fan_energy"]["win_vc"]]),
            np.column_stack([xgb["indoor_temperature"]["direct_te"], xgb["cooling_energy"]["gated_te"], xgb["heating_energy"]["eb150_te"], xgb["fan_energy"]["win_te"]]),
        ),
        "xgboost_kal30": (
            np.column_stack([xgb_in_kal[0], xgb["cooling_energy"]["gated_va"], xgb["heating_energy"]["eb150_va"], xgb["fan_energy"]["win_va"]]),
            np.column_stack([xgb_in_kal[1], xgb["cooling_energy"]["gated_va"], xgb["heating_energy"]["eb150_vasm"], xgb["fan_energy"]["win_vasm"]]),
            np.column_stack([xgb_in_kal[2], xgb["cooling_energy"]["gated_vc"], xgb["heating_energy"]["eb150_vc"], xgb["fan_energy"]["win_vc"]]),
            np.column_stack([xgb_in_kal[3], xgb["cooling_energy"]["gated_te"], xgb["heating_energy"]["eb150_te"], xgb["fan_energy"]["win_te"]]),
        ),
        "pytorch_seq": (pt["gated_va"].astype(np.float64), pt["gated_vasm"].astype(np.float64), pt["gated_vc"].astype(np.float64), pt["gated_te"].astype(np.float64)),
        "pytorch_kal30": (
            np.column_stack([pt_in_kal[0], pt["gated_va"][:, 1], pt["gated_va"][:, 2], pt["gated_va"][:, 3]]),
            np.column_stack([pt_in_kal[1], pt["gated_vasm"][:, 1], pt["gated_vasm"][:, 2], pt["gated_vasm"][:, 3]]),
            np.column_stack([pt_in_kal[2], pt["gated_vc"][:, 1], pt["gated_vc"][:, 2], pt["gated_vc"][:, 3]]),
            np.column_stack([pt_in_kal[3], pt["gated_te"][:, 1], pt["gated_te"][:, 2], pt["gated_te"][:, 3]]),
        ),
    }

    def _eval_mat(m_va: np.ndarray, m_sm: np.ndarray, m_vc: np.ndarray, m_te: np.ndarray) -> dict:
        s_va = {t: round(_mae(y_va[:, ti], m_va[:, ti]), 5) for ti, t in enumerate(TARGETS)}
        s_sm = {t: round(_mae(y_va[:, ti], m_sm[:, ti]), 5) for ti, t in enumerate(TARGETS)}
        s_vc = {t: round(_mae(y_vc[:, ti], m_vc[:, ti]), 5) for ti, t in enumerate(TARGETS)}
        for sc in (s_va, s_sm, s_vc):
            sc["weighted_mae"] = round(sum(sc[t] * float(WEIGHTS[ti]) for ti, t in enumerate(TARGETS)), 5)
        t_df = pd.DataFrame(m_te, index=ctx.test.index, columns=TARGETS)
        ab = compute_audit_b_detailed(ctx.train, ctx.test, t_df, ctx.region_map)
        te_out = ctx.test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
        lt2 = np.isfinite(te_out) & (te_out < 2.0)
        return {
            "va": s_va,
            "vasm": s_sm,
            "vc": s_vc,
            "ab_30_50f": {
                "heat": ab["q1_vs_nonq1_30_50f"]["heating_energy"],
                "fan": ab["q1_vs_nonq1_30_50f"]["fan_energy"],
            },
            "te_lt2f": {t: round(float(t_df.loc[lt2, t].mean()), 4) for t in TARGETS},
        }

    single_family_scores = {}
    for fname, mats in family_matrices.items():
        sc = _eval_mat(*mats)
        single_family_scores[fname] = sc
        print(
            f"  {fname:16s} | VA={sc['va']['weighted_mae']:.5f} VASM={sc['vasm']['weighted_mae']:.5f} VC={sc['vc']['weighted_mae']:.5f} | "
            f"in=({sc['va']['indoor_temperature']:.4f}/{sc['vc']['indoor_temperature']:.4f}) "
            f"cool=({sc['va']['cooling_energy']:.4f}/{sc['vc']['cooling_energy']:.4f}) "
            f"heat=({sc['va']['heating_energy']:.4f}/{sc['vasm']['heating_energy']:.4f}/{sc['vc']['heating_energy']:.4f}) "
            f"fan=({sc['va']['fan_energy']:.4f}/{sc['vc']['fan_energy']:.4f})",
            flush=True,
        )

    # 2. Per-Target Cross-Family Ensemble Optimization
    ens_va = ctx.p3_va.copy()
    ens_sm = ctx.p3_vasm.copy()
    ens_vc = ctx.p3_vc.copy()
    ens_te = ctx.p3_te.copy()
    target_logs = {}

    # ---- Target 0: indoor_temperature ----
    print("\n--- [Ensembling indoor_temperature: Direct->Kalman v2 vs Post-Kalman] ---", flush=True)
    b_in_va, b_in_sm, b_in_vc = single_family_scores["lgbm_p3"]["va"]["indoor_temperature"], single_family_scores["lgbm_p3"]["vasm"]["indoor_temperature"], single_family_scores["lgbm_p3"]["vc"]["indoor_temperature"]
    # Candidate A: Direct Blend -> Re-anchored Kalman v2
    dir_va_c = [p25["va_oof"][:, 0], cb["indoor_temperature"]["direct_va"], xgb["indoor_temperature"]["direct_va"], pt["raw_va"][:, 0]]
    dir_sm_c = [p25["va_oof"][:, 0], cb["indoor_temperature"]["direct_vasm"], xgb["indoor_temperature"]["direct_vasm"], pt["raw_vasm"][:, 0]]
    dir_vc_c = [p25["vc_oof"][:, 0], cb["indoor_temperature"]["direct_vc"], xgb["indoor_temperature"]["direct_vc"], pt["raw_vc"][:, 0]]
    dir_te_c = [p25["test_preds"][:, 0], cb["indoor_temperature"]["direct_te"], xgb["indoor_temperature"]["direct_te"], pt["raw_te"][:, 0]]
    d0_va = _mae(y_va[:, 0], dir_va_c[0])
    d0_sm = _mae(y_va[:, 0], dir_sm_c[0])
    d0_vc = _mae(y_vc[:, 0], dir_vc_c[0])
    _, dir_blend = _optimize_simplex_blend(
        dir_va_c, dir_sm_c, dir_vc_c, dir_te_c, y_va[:, 0], y_vc[:, 0],
        d0_va, d0_sm, d0_vc, step_inv=10, tol=0.005, tol_sm=0.05,
    )
    kal_from_dir = kal_runner.apply_grid(dir_blend["va"], dir_blend["vasm"], dir_blend["vc"], dir_blend["te"], lam_grid)

    best_in_choice = {"obj": 0.0, "va": b_in_va, "vasm": b_in_sm, "vc": b_in_vc, "desc": "lgbm_p3", "arrs": (ctx.p3_va[:, 0], ctx.p3_vasm[:, 0], ctx.p3_vc[:, 0], ctx.p3_te[:, 0])}
    for lp, (kva, ksm, kvc, kte) in kal_from_dir.items():
        # Also search blending Kalman-anchored Direct Ensemble with PyTorch sequence model & individual Kalman branches
        for tag, ca, csm, cvc, cte in [
            (f"dir_ens_kal_{lp}", [kva], [ksm], [kvc], [kte]),
            (f"post_kal_{lp}", [ctx.p3_va[:, 0], kva, cb_in_kal[0], xgb_in_kal[0], pt_in_kal[0], pt["raw_va"][:, 0]],
                               [ctx.p3_vasm[:, 0], ksm, cb_in_kal[1], xgb_in_kal[1], pt_in_kal[1], pt["raw_vasm"][:, 0]],
                               [ctx.p3_vc[:, 0], kvc, cb_in_kal[2], xgb_in_kal[2], pt_in_kal[2], pt["raw_vc"][:, 0]],
                               [ctx.p3_te[:, 0], kte, cb_in_kal[3], xgb_in_kal[3], pt_in_kal[3], pt["raw_te"][:, 0]]),
        ]:
            if len(ca) == 1:
                mva, msm, mvc = _mae(y_va[:, 0], ca[0]), _mae(y_va[:, 0], csm[0]), _mae(y_vc[:, 0], cvc[0])
                if mva <= b_in_va + 0.0002 and msm <= b_in_sm + 0.002 and mvc <= b_in_vc + 0.0002:
                    obj = (mva - b_in_va) + 0.5 * (msm - b_in_sm) + (mvc - b_in_vc)
                    if obj < best_in_choice["obj"] - 1e-7:
                        best_in_choice = {"obj": obj, "va": round(mva, 5), "vasm": round(msm, 5), "vc": round(mvc, 5), "desc": tag, "dir_weights": dir_blend["info"]["weights"], "arrs": (ca[0], csm[0], cvc[0], cte[0])}
            else:
                _, res_k = _optimize_simplex_blend(ca, csm, cvc, cte, y_va[:, 0], y_vc[:, 0], b_in_va, b_in_sm, b_in_vc, step_inv=10, tol=0.0002, tol_sm=0.002)
                if res_k["info"]["obj"] < best_in_choice["obj"] - 1e-7:
                    best_in_choice = {
                        "obj": res_k["info"]["obj"],
                        "va": res_k["info"]["va"],
                        "vasm": res_k["info"]["vasm"],
                        "vc": res_k["info"]["vc"],
                        "desc": tag,
                        "dir_weights": dir_blend["info"]["weights"],
                        "post_weights": res_k["info"]["weights"],
                        "arrs": (res_k["va"], res_k["vasm"], res_k["vc"], res_k["te"]),
                    }
    ens_va[:, 0], ens_sm[:, 0], ens_vc[:, 0], ens_te[:, 0] = best_in_choice["arrs"]
    target_logs["indoor_temperature"] = {k: v for k, v in best_in_choice.items() if k != "arrs"}
    print(f"  [indoor_temperature] -> {target_logs['indoor_temperature']}", flush=True)

    # ---- Target 1: cooling_energy ----
    print("\n--- [Ensembling cooling_energy + tau_cool verify] ---", flush=True)
    b_c_va, b_c_sm, b_c_vc = single_family_scores["lgbm_p3"]["va"]["cooling_energy"], single_family_scores["lgbm_p3"]["vasm"]["cooling_energy"], single_family_scores["lgbm_p3"]["vc"]["cooling_energy"]
    from p25_episode_trajectory import _load_s1_with_nohh as _load_s1_probs

    _, s1_va_pr_c, _, s1_va_te_pr_c, _, s1_vc_pr_c = _load_s1_probs(ctx.s2_dir, len(ctx.train))
    pc_va = s1_va_pr_c[va_idx, 0].astype(np.float64)
    pc_vc = s1_vc_pr_c[vc_idx, 0].astype(np.float64)
    pc_te = s1_va_te_pr_c[:, 0].astype(np.float64)

    _, cool_gated = _optimize_simplex_blend(
        [ctx.p3_va[:, 1], cb["cooling_energy"]["gated_va"], xgb["cooling_energy"]["gated_va"], pt["gated_va"][:, 1]],
        [ctx.p3_vasm[:, 1], cb["cooling_energy"]["gated_va"], xgb["cooling_energy"]["gated_va"], pt["gated_vasm"][:, 1]],
        [ctx.p3_vc[:, 1], cb["cooling_energy"]["gated_vc"], xgb["cooling_energy"]["gated_vc"], pt["gated_vc"][:, 1]],
        [ctx.p3_te[:, 1], cb["cooling_energy"]["gated_te"], xgb["cooling_energy"]["gated_te"], pt["gated_te"][:, 1]],
        y_va[:, 1], y_vc[:, 1], b_c_va, b_c_sm, b_c_vc, step_inv=20,
    )
    best_c = {"mode": "gated_40", **cool_gated["info"], "arrs": (cool_gated["va"], cool_gated["vasm"], cool_gated["vc"], cool_gated["te"])}

    p25_c07 = np.load(ctx.p25_dir / "p25_cool_ep_col07_oof.npz")
    p25_c08 = np.load(ctx.p25_dir / "p25_cool_ep_col08_oof.npz")
    lgb_c_raw_va = 0.5 * p25_c07["va_oof"] + 0.5 * p25_c08["va_oof"]
    lgb_c_raw_vc = 0.5 * p25_c07["vc_oof"] + 0.5 * p25_c08["vc_oof"]
    lgb_c_raw_te = 0.5 * p25_c07["test_preds"] + 0.5 * p25_c08["test_preds"]
    for tau_c in [0.35, 0.40, 0.45]:
        gva_list = [np.where(pc_va >= tau_c, a, 0.0) for a in (lgb_c_raw_va, cb["cooling_energy"]["raw_va"], xgb["cooling_energy"]["raw_va"], pt["raw_va"][:, 1])]
        gsm_list = [np.where(pc_va >= tau_c, a, 0.0) for a in (lgb_c_raw_va, cb["cooling_energy"]["raw_va"], xgb["cooling_energy"]["raw_va"], pt["raw_vasm"][:, 1])]
        gvc_list = [np.where(pc_vc >= tau_c, a, 0.0) for a in (lgb_c_raw_vc, cb["cooling_energy"]["raw_vc"], xgb["cooling_energy"]["raw_vc"], pt["raw_vc"][:, 1])]
        gte_list = [np.where(pc_te >= tau_c, a, 0.0) for a in (lgb_c_raw_te, cb["cooling_energy"]["raw_te"], xgb["cooling_energy"]["raw_te"], pt["raw_te"][:, 1])]
        _, c_tau = _optimize_simplex_blend(gva_list, gsm_list, gvc_list, gte_list, y_va[:, 1], y_vc[:, 1], b_c_va, b_c_sm, b_c_vc, step_inv=20)
        if c_tau["info"]["obj"] < best_c["obj"] - 1e-7:
            best_c = {"mode": f"raw_tau{int(round(tau_c*100))}", **c_tau["info"], "arrs": (c_tau["va"], c_tau["vasm"], c_tau["vc"], c_tau["te"])}

    ens_va[:, 1], ens_sm[:, 1], ens_vc[:, 1], ens_te[:, 1] = best_c["arrs"]
    target_logs["cooling_energy"] = {k: v for k, v in best_c.items() if k != "arrs"}
    print(f"  [cooling_energy] -> {target_logs['cooling_energy']}", flush=True)

    # ---- Target 2: heating_energy ----
    print("\n--- [Ensembling heating_energy: EB-level & Decoupled nohh/whh] ---", flush=True)
    b_h_va, b_h_sm, b_h_vc = single_family_scores["lgbm_p3"]["va"]["heating_energy"], single_family_scores["lgbm_p3"]["vasm"]["heating_energy"], single_family_scores["lgbm_p3"]["vc"]["heating_energy"]
    # Strategy A: Direct EB-gated blend across 4 families
    _, h_eb_blend = _optimize_simplex_blend(
        [ctx.p3_va[:, 2], cb["heating_energy"]["eb150_va"], xgb["heating_energy"]["eb150_va"], pt["gated_va"][:, 2]],
        [ctx.p3_vasm[:, 2], cb["heating_energy"]["eb150_vasm"], xgb["heating_energy"]["eb150_vasm"], pt["gated_vasm"][:, 2]],
        [ctx.p3_vc[:, 2], cb["heating_energy"]["eb150_vc"], xgb["heating_energy"]["eb150_vc"], pt["gated_vc"][:, 2]],
        [ctx.p3_te[:, 2], cb["heating_energy"]["eb150_te"], xgb["heating_energy"]["eb150_te"], pt["gated_te"][:, 2]],
        y_va[:, 2], y_vc[:, 2], b_h_va, b_h_sm, b_h_vc, step_inv=20,
    )
    best_h = {"mode": "eb_blend", **h_eb_blend["info"], "arrs": (h_eb_blend["va"], h_eb_blend["vasm"], h_eb_blend["vc"], h_eb_blend["te"])}

    # Strategy B: Decoupled nohh + whh blend + EB routing sweep (K_eb in [150, 200, 300], tau in [0.35, 0.40])
    try:
        from p4_features import _compute_n_hpos_vectors
        from p25_episode_trajectory import _load_s1_with_nohh
    except ImportError:
        from src.p4_features import _compute_n_hpos_vectors
        from src.p25_episode_trajectory import _load_s1_with_nohh

    nh_vecs = _compute_n_hpos_vectors(ctx)
    _, s1_va_pr, _, s1_va_te_pr, _, s1_vc_pr = _load_s1_with_nohh(ctx.s2_dir, len(ctx.train))
    ph_va = s1_va_pr[va_idx, 1].astype(np.float64)
    ph_vc = s1_vc_pr[vc_idx, 1].astype(np.float64)
    ph_te = s1_va_te_pr[:, 1].astype(np.float64)
    ph_map = {"va": ph_va, "sm": ph_va, "vc": ph_vc, "te": ph_te}

    def _heat_gate40(arr: np.ndarray, split_key: str) -> np.ndarray:
        return np.where(ph_map[split_key] >= 0.40, arr, 0.0)

    lgb_nohh_va = 0.5 * symh["nohh_h07_va"] + 0.5 * symh["nohh_hlt_va"]
    lgb_nohh_sm = 0.5 * symh["nohh_h07_vasm"] + 0.5 * symh["nohh_hlt_vasm"]
    lgb_nohh_vc = 0.5 * symh["nohh_h07_vc"] + 0.5 * symh["nohh_hlt_vc"]
    lgb_nohh_te = 0.5 * symh["nohh_h07_te"] + 0.5 * symh["nohh_hlt_te"]

    lgb_whh_va = 0.5 * p25_h07["va_oof"] + 0.5 * p25_hlt["va_oof"]
    lgb_whh_sm = symh["p25_whh_vasm"]
    lgb_whh_vc = 0.5 * p25_h07["vc_oof"] + 0.5 * p25_hlt["vc_oof"]
    lgb_whh_te = 0.5 * p25_h07["test_preds"] + 0.5 * p25_hlt["test_preds"]

    base_n_va = _mae(y_va[:, 2], _heat_gate40(lgb_nohh_va, "va"))
    base_n_sm = _mae(y_va[:, 2], _heat_gate40(lgb_nohh_sm, "sm"))
    base_n_vc = _mae(y_vc[:, 2], _heat_gate40(lgb_nohh_vc, "vc"))
    _, n_opt = _optimize_simplex_blend(
        [lgb_nohh_va, cb["heating_energy"]["nohh_raw_va"], xgb["heating_energy"]["nohh_raw_va"], pt["raw_va"][:, 2]],
        [lgb_nohh_sm, cb["heating_energy"]["nohh_raw_vasm"], xgb["heating_energy"]["nohh_raw_vasm"], pt["raw_vasm"][:, 2]],
        [lgb_nohh_vc, cb["heating_energy"]["nohh_raw_vc"], xgb["heating_energy"]["nohh_raw_vc"], pt["raw_vc"][:, 2]],
        [lgb_nohh_te, cb["heating_energy"]["nohh_raw_te"], xgb["heating_energy"]["nohh_raw_te"], pt["raw_te"][:, 2]],
        y_va[:, 2], y_vc[:, 2], base_n_va, base_n_sm, base_n_vc, post_fn=_heat_gate40, step_inv=10, tol=0.02,
    )

    base_w_va = _mae(y_va[:, 2], _heat_gate40(lgb_whh_va, "va"))
    base_w_sm = _mae(y_va[:, 2], _heat_gate40(lgb_whh_sm, "sm"))
    base_w_vc = _mae(y_vc[:, 2], _heat_gate40(lgb_whh_vc, "vc"))
    _, w_opt = _optimize_simplex_blend(
        [lgb_whh_va, cb["heating_energy"]["whh_raw_va"], xgb["heating_energy"]["whh_raw_va"]],
        [lgb_whh_sm, cb["heating_energy"]["whh_raw_vasm"], xgb["heating_energy"]["whh_raw_vasm"]],
        [lgb_whh_vc, cb["heating_energy"]["whh_raw_vc"], xgb["heating_energy"]["whh_raw_vc"]],
        [lgb_whh_te, cb["heating_energy"]["whh_raw_te"], xgb["heating_energy"]["whh_raw_te"]],
        y_va[:, 2], y_vc[:, 2], base_w_va, base_w_sm, base_w_vc, post_fn=_heat_gate40, step_inv=10, tol=0.02,
    )

    for k_eb in [150.0, 200.0, 300.0]:
        wva = nh_vecs["n_pos_va"] / np.maximum(nh_vecs["n_pos_va"] + k_eb, 1e-12)
        wsm = nh_vecs["n_pos_vasm"] / np.maximum(nh_vecs["n_pos_vasm"] + k_eb, 1e-12)
        wvc = nh_vecs["n_pos_vc"] / np.maximum(nh_vecs["n_pos_vc"] + k_eb, 1e-12)
        wte = nh_vecs["n_pos_te"] / np.maximum(nh_vecs["n_pos_te"] + k_eb, 1e-12)
        for tau_h in [0.35, 0.40]:
            pva = np.where(ph_va >= tau_h, wva * w_opt["raw_va"] + (1.0 - wva) * n_opt["raw_va"], 0.0)
            psm = np.where(ph_va >= tau_h, wsm * w_opt["raw_vasm"] + (1.0 - wsm) * n_opt["raw_vasm"], 0.0)
            pvc = np.where(ph_vc >= tau_h, wvc * w_opt["raw_vc"] + (1.0 - wvc) * n_opt["raw_vc"], 0.0)
            pte = np.where(ph_te >= tau_h, wte * w_opt["raw_te"] + (1.0 - wte) * n_opt["raw_te"], 0.0)
            mva, msm, mvc = _mae(y_va[:, 2], pva), _mae(y_va[:, 2], psm), _mae(y_vc[:, 2], pvc)
            if mva <= b_h_va + 0.0002 and msm <= b_h_sm + 0.0002 and mvc <= b_h_vc + 0.0002:
                obj = (mva - b_h_va) + 0.5 * (msm - b_h_sm) + (mvc - b_h_vc)
                if obj < best_h["obj"] - 1e-7:
                    best_h = {
                        "mode": f"decoupled_EB_K{int(k_eb)}_tau{int(round(tau_h*100))}",
                        "nohh_weights": n_opt["info"]["weights"],
                        "whh_weights": w_opt["info"]["weights"],
                        "va": round(mva, 5), "vasm": round(msm, 5), "vc": round(mvc, 5), "obj": round(obj, 6),
                        "arrs": (pva, psm, pvc, pte),
                    }
    ens_va[:, 2], ens_sm[:, 2], ens_vc[:, 2], ens_te[:, 2] = best_h["arrs"]
    target_logs["heating_energy"] = {k: v for k, v in best_h.items() if k != "arrs"}
    print(f"  [heating_energy] -> {target_logs['heating_energy']}", flush=True)

    # ---- Target 3: fan_energy ----
    print("\n--- [Ensembling fan_energy (S3 + 50% Rollout) & 0.25m tick] ---", flush=True)
    b_f_va, b_f_sm, b_f_vc = single_family_scores["lgbm_p3"]["va"]["fan_energy"], single_family_scores["lgbm_p3"]["vasm"]["fan_energy"], single_family_scores["lgbm_p3"]["vc"]["fan_energy"]
    rfl = np.load(ctx.p25_dir / "rollout_float_cont_ep_reset.npz")
    roll_map = {
        "va": rfl["d25_e70_va"][:, 3].astype(np.float64),
        "sm": rfl["d25_e70_va"][:, 3].astype(np.float64),
        "vc": rfl["d25_e70_vc"][:, 3].astype(np.float64),
        "te": rfl["d25_e70_te"][:, 3].astype(np.float64),
    }

    def _fan_mix_roll50(arr: np.ndarray, split_key: str) -> np.ndarray:
        return np.clip(np.round((0.5 * arr + 0.5 * roll_map[split_key]) * 4.0) / 4.0, 0.0, 30.0)

    _, f_opt = _optimize_simplex_blend(
        [rfan["p3_s3_va"], cb["fan_energy"]["win_va"], xgb["fan_energy"]["win_va"], pt["gated_va"][:, 3]],
        [rfan["p3_s3_sm"], cb["fan_energy"]["win_vasm"], xgb["fan_energy"]["win_vasm"], pt["gated_vasm"][:, 3]],
        [rfan["p3_s3_vc"], cb["fan_energy"]["win_vc"], xgb["fan_energy"]["win_vc"], pt["gated_vc"][:, 3]],
        [rfan["p3_s3_te"], cb["fan_energy"]["win_te"], xgb["fan_energy"]["win_te"], pt["gated_te"][:, 3]],
        y_va[:, 3], y_vc[:, 3], b_f_va, b_f_sm, b_f_vc, post_fn=_fan_mix_roll50, step_inv=20, tol=0.0002,
    )
    ens_va[:, 3], ens_sm[:, 3], ens_vc[:, 3], ens_te[:, 3] = f_opt["va"], f_opt["vasm"], f_opt["vc"], f_opt["te"]
    target_logs["fan_energy"] = {"mode": "s3_mix50_roll", **f_opt["info"]}
    print(f"  [fan_energy] -> {target_logs['fan_energy']}", flush=True)

    # 3. Compute Cross-Family Disagreement & Save Final OOF / Submission
    best_stack_te = np.stack([
        family_matrices["lgbm_p3"][3],
        family_matrices["catboost_kal30"][3],
        family_matrices["xgboost_kal30"][3],
        family_matrices["pytorch_seq"][3],
    ], axis=0)
    q4_cross_std = np.std(best_stack_te, axis=0)
    mean_te = np.mean(best_stack_te, axis=0)
    q4_std_medians = {t: round(float(np.median(q4_cross_std[:, ti])), 4) for ti, t in enumerate(TARGETS)}
    q4_std_active = {}
    for ti, t in enumerate(TARGETS):
        act = mean_te[:, ti] > 0.05
        act_vals = q4_cross_std[act, ti]
        q4_std_active[t] = {
            "all_mean": round(float(np.mean(q4_cross_std[:, ti])), 4),
            "active_frac": round(float(act.mean()), 4),
            "active_med": round(float(np.median(act_vals)) if act_vals.size else 0.0, 4),
            "active_mean": round(float(np.mean(act_vals)) if act_vals.size else 0.0, 4),
        }

    ens_scores = _eval_mat(ens_va, ens_sm, ens_vc, ens_te)
    p3_scores = single_family_scores["lgbm_p3"]

    sub_df = pd.DataFrame(ens_te, index=ctx.test.index, columns=TARGETS)
    sample_sub = pd.read_csv(ROOT / "data/raw/sample_submission.csv", usecols=["id"])
    validated_sub = build_and_validate_submission(ctx.test, sub_df, sample_sub)
    assert validated_sub["indoor_temperature"].between(50.0, 95.0).all()
    assert (validated_sub["fan_energy"] <= 30.0).all()
    tick_err = float(np.max(np.abs(validated_sub["fan_energy"] * 4.0 - np.round(validated_sub["fan_energy"] * 4.0))))
    assert tick_err < 1e-6, f"Fan tick violation: {tick_err}"
    out_csv = Path(args.out_csv) if args.out_csv else ROOT / "submissions" / "p4_cross_family_ensemble_champion.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    validated_sub.to_csv(out_csv, index=False)

    np.savez(
        ctx.p4_dir / "p4_ensemble_oof.npz",
        va_idx=va_idx,
        vc_idx=vc_idx,
        va_oof=ens_va.astype(np.float32),
        vasm_oof=ens_sm.astype(np.float32),
        vc_oof=ens_vc.astype(np.float32),
        test_preds=ens_te.astype(np.float32),
        q4_cross_std=q4_cross_std.astype(np.float32),
    )

    summary = {
        "single_family_scores": single_family_scores,
        "target_ensemble_logs": target_logs,
        "p3_baseline": p3_scores,
        "p4_ensemble": ens_scores,
        "q4_cross_family_std_medians": q4_std_medians,
        "q4_cross_family_std_active": q4_std_active,
        "test_means": {t: round(float(validated_sub[t].mean()), 5) for t in TARGETS},
        "exported_csv": str(out_csv),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (ctx.p4_dir / "p4_ensemble_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n" + "=" * 96)
    print(f"[P4 CROSS-FAMILY ENSEMBLE COMPLETE] -> {out_csv}")
    print(f"  P3 LGBM Base : VA={p3_scores['va']['weighted_mae']:.5f} | VASM={p3_scores['vasm']['weighted_mae']:.5f} | VC={p3_scores['vc']['weighted_mae']:.5f}")
    print(f"  P4 Ensemble  : VA={ens_scores['va']['weighted_mae']:.5f} ({ens_scores['va']['weighted_mae']-p3_scores['va']['weighted_mae']:+.5f}) | "
          f"VASM={ens_scores['vasm']['weighted_mae']:.5f} ({ens_scores['vasm']['weighted_mae']-p3_scores['vasm']['weighted_mae']:+.5f}) | "
          f"VC={ens_scores['vc']['weighted_mae']:.5f} ({ens_scores['vc']['weighted_mae']-p3_scores['vc']['weighted_mae']:+.5f})")
    print(f"  Q4 Cross-Family std medians: {q4_std_medians}")
    print(f"  Q4 Cross-Family std active : {q4_std_active}")
    print(f"  Audit B 30-50F: {ens_scores['ab_30_50f']} | Q4<2F: {ens_scores['te_lt2f']}")
    print("=" * 96, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=str, default=str(DEFAULT_SCRATCH_ROOT))
    parser.add_argument("--n-jobs", type=int, default=16)
    parser.add_argument("--out-csv", type=str, default="", help="submission CSV path (default submissions/p4_cross_family_ensemble_champion.csv)")
    args = parser.parse_args()
    run_ensemble(args)


if __name__ == "__main__":
    main()
