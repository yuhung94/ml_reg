"""Train single-config CatBoost and XGBoost P4 models across VA, VA_SM, VC, and Test Q4."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from baseline import TARGETS
    from dag_p2_stage2 import _safe_clip_target
    from p3_kalman_symmetry_pseudo import DEFAULT_SCRATCH_ROOT, _mae, compute_audit_b_detailed
    from p4_features import P4Context, build_gbdt_target_data, detect_cat_cols, load_p4_context, prep_for_catboost, prep_for_xgboost
    import es_policy
except ImportError:
    from src.baseline import TARGETS
    from src.dag_p2_stage2 import _safe_clip_target
    from src.p3_kalman_symmetry_pseudo import DEFAULT_SCRATCH_ROOT, _mae, compute_audit_b_detailed
    from src.p4_features import P4Context, build_gbdt_target_data, detect_cat_cols, load_p4_context, prep_for_catboost, prep_for_xgboost
    from src import es_policy


def _audit_cold_tail(ctx: P4Context, target: str, te_pred: np.ndarray) -> dict:
    """Compute Audit B 30-50F gap and <2F extreme-cold mean for one target prediction."""
    tmp = pd.DataFrame(
        {
            "indoor_temperature": ctx.p3_te[:, 0].astype(np.float32),
            "cooling_energy": ctx.p3_te[:, 1].astype(np.float32),
            "heating_energy": ctx.p3_te[:, 2].astype(np.float32),
            "fan_energy": ctx.p3_te[:, 3].astype(np.float32),
        },
        index=ctx.test.index,
    )
    tmp[target] = te_pred.astype(np.float32)
    ab = compute_audit_b_detailed(ctx.train, ctx.test, tmp, ctx.region_map)
    te_out = ctx.test["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    lt2 = np.isfinite(te_out) & (te_out < 2.0)
    return {
        "ab_nonq1_pct": ab["q1_vs_nonq1_30_50f"][target]["pct_diff"],
        "ab_junsep_pct": ab["q1_vs_junsep89_30_50f"][target]["pct_diff"],
        "te_mean": round(float(np.mean(te_pred)), 5),
        "te_lt2f_mean": round(float(np.mean(te_pred[lt2])), 4),
    }


def _fit_one_fold(
    family: str,
    x_tr: pd.DataFrame,
    x_te: pd.DataFrame | None,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    y_full: np.ndarray,
    target: str,
    n_jobs: int,
    sym_nohh: bool = False,
    max_iters: int = 1500,
    smoke: bool = False,
    seed: int = 42,
    resid_base: np.ndarray | None = None,
    split_spec: dict | None = None,
    fold: dict | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int, np.ndarray | None]:
    """Fit one CV fold of CatBoost or XGBoost cleanly with identical OOF/Test preprocessing.

    Early stopping follows ``es_policy``: in ``inner`` mode it runs on an inner holdout
    carved from the fit rows, then the model is refit on all fit rows with that tree count.
    """
    y_work = y_full - resid_base if resid_base is not None else y_full
    fi = fit_idx[np.isfinite(y_work[fit_idx])]
    vi_eval = val_idx[np.isfinite(y_work[val_idx])]
    if smoke:
        rng = np.random.default_rng(seed)
        if len(fi) > 25000:
            fi = np.sort(rng.choice(fi, size=25000, replace=False))
        max_iters = 40

    fi_all = fi
    inner = False
    if split_spec is not None and es_policy.mode() == "inner":
        fi, vi_eval, keep = es_policy.es_rows(split_spec, fold, fi_all, vi_eval)
        inner = keep is not None

    xf = x_tr.loc[fi]
    xv = x_tr.loc[val_idx]
    xv_es = x_tr.loc[vi_eval]
    cat_cols = detect_cat_cols(x_tr)

    if family == "catboost":
        from catboost import CatBoostRegressor

        xf_p, cb_cats = prep_for_catboost(xf, cat_cols)
        xv_p, _ = prep_for_catboost(xv, cat_cols)
        xv_es_p, _ = prep_for_catboost(xv_es, cat_cols)
        xte_p = prep_for_catboost(x_te, cat_cols)[0] if x_te is not None else None
        depth = 6 if sym_nohh else 7
        mdl = CatBoostRegressor(
            loss_function="MAE",
            eval_metric="MAE",
            iterations=max_iters,
            learning_rate=0.05,
            depth=depth,
            l2_leaf_reg=5.0,
            random_strength=1.0,
            rsm=0.7,
            border_count=128,
            early_stopping_rounds=100 if not smoke else 15,
            thread_count=n_jobs,
            random_seed=seed,
            allow_writing_files=False,
            verbose=250 if not smoke else 0,
        )
        mdl.fit(
            xf_p,
            y_work[fi],
            cat_features=cb_cats if cb_cats else None,
            eval_set=(xv_es_p, y_work[vi_eval]),
            use_best_model=True,
        )
        best_iter = int(mdl.get_best_iteration() or max_iters)
        if inner:
            n_refit = int(mdl.get_best_iteration() or 0) + 1
            xf_all_p, _ = prep_for_catboost(x_tr.loc[fi_all], cat_cols)
            mdl = CatBoostRegressor(
                loss_function="MAE", iterations=n_refit, learning_rate=0.05, depth=depth,
                l2_leaf_reg=5.0, random_strength=1.0, rsm=0.7, border_count=128,
                thread_count=n_jobs, random_seed=seed, allow_writing_files=False,
                verbose=250 if not smoke else 0,
            )
            mdl.fit(xf_all_p, y_work[fi_all], cat_features=cb_cats if cb_cats else None)
            best_iter = n_refit
        p_val = mdl.predict(xv_p).astype(np.float64)
        p_te_raw = mdl.predict(xte_p).astype(np.float64) if xte_p is not None else None

    elif family == "xgboost":
        import xgboost as xgb

        dfs_in = [xf, xv, xv_es] + ([x_te] if x_te is not None else [])
        dfs_out = prep_for_xgboost(dfs_in, cat_cols)
        xf_p, xv_p, xv_es_p = dfs_out[0], dfs_out[1], dfs_out[2]
        xte_p = dfs_out[3] if x_te is not None else None
        depth = 6 if sym_nohh else 7
        mdl = xgb.XGBRegressor(
            objective="reg:absoluteerror",
            eval_metric="mae",
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=8,
            max_cat_threshold=32,
            max_bin=256,
            n_estimators=max_iters,
            learning_rate=0.04,
            max_depth=depth,
            min_child_weight=50,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            reg_alpha=1.0,
            early_stopping_rounds=100 if not smoke else 15,
            n_jobs=n_jobs,
            random_state=seed,
            verbosity=0,
        )
        mdl.fit(xf_p, y_work[fi], eval_set=[(xv_es_p, y_work[vi_eval])], verbose=False)
        best_iter = int(getattr(mdl, "best_iteration", max_iters - 1)) + 1
        if inner:
            xf_all_p = prep_for_xgboost([x_tr.loc[fi_all], xv, xv_es] + ([x_te] if x_te is not None else []), cat_cols)
            xv_p = xf_all_p[1]
            xte_p = xf_all_p[3] if x_te is not None else None
            mdl = xgb.XGBRegressor(**{**mdl.get_params(), "n_estimators": best_iter, "early_stopping_rounds": None})
            mdl.fit(xf_all_p[0], y_work[fi_all], verbose=False)
        p_val = mdl.predict(xv_p).astype(np.float64)
        p_te_raw = mdl.predict(xte_p).astype(np.float64) if xte_p is not None else None
    else:
        raise ValueError(f"Unknown family: {family}")

    if resid_base is not None:
        p_val = p_val + resid_base[val_idx]
    p_val = _safe_clip_target(p_val, target)
    return p_val, p_te_raw, best_iter, None


def _run_split(
    family: str,
    split_spec: dict,
    x_tr: pd.DataFrame,
    y_full: np.ndarray,
    eval_idx: np.ndarray,
    target: str,
    n_jobs: int,
    x_te: pd.DataFrame | None = None,
    sym_nohh: bool = False,
    max_iters: int = 1500,
    smoke: bool = False,
    resid_base_tr: np.ndarray | None = None,
    resid_base_te: np.ndarray | None = None,
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Train all folds of one split (VA / VA_SM / VC) and return info, OOF aligned to eval_idx, and Test preds."""
    t0 = time.time()
    oof = np.full(len(eval_idx), np.nan, dtype=np.float64)
    pos_map = {int(o): i for i, o in enumerate(eval_idx)}
    fold_maes, fold_iters, te_list = [], [], []

    folds = split_spec["folds"][:1] if smoke else split_spec["folds"]
    for fi_num, f in enumerate(folds):
        fit_idx = f["fit_idx"].to_numpy()
        val_idx = f["val_idx"].to_numpy()
        pv, pte_raw, bit, _ = _fit_one_fold(
            family=family,
            x_tr=x_tr,
            x_te=x_te,
            fit_idx=fit_idx,
            val_idx=val_idx,
            y_full=y_full,
            target=target,
            n_jobs=n_jobs,
            sym_nohh=sym_nohh,
            max_iters=max_iters,
            smoke=smoke,
            seed=42 + fi_num,
            resid_base=resid_base_tr,
            split_spec=split_spec,
            fold=f,
        )
        oof[[pos_map[int(o)] for o in val_idx]] = pv
        f_mae = _mae(y_full[val_idx], pv)
        fold_maes.append(round(f_mae, 5))
        fold_iters.append(bit)
        if pte_raw is not None:
            pte = pte_raw + resid_base_te if resid_base_te is not None else pte_raw
            te_list.append(_safe_clip_target(pte, target))

    if smoke and len(split_spec["folds"]) > 1:
        m = np.isfinite(oof)
        pooled = round(_mae(y_full[eval_idx[m]], oof[m]), 5)
    else:
        pooled = round(_mae(y_full[eval_idx], oof), 5)

    te_mean = np.mean(np.stack(te_list, axis=0), axis=0) if te_list else None
    info = {
        "pooled_mae": pooled,
        "fold_maes": fold_maes,
        "fold_iters": fold_iters,
        "iter_mean": round(float(np.mean(fold_iters)), 1),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return info, oof, te_mean


def run_target(
    ctx: P4Context,
    family: str,
    target: str,
    n_jobs: int,
    smoke: bool,
    shared_cache: dict | None = None,
) -> dict:
    """Train one family on one target cleanly and write checkpoint npz/json immediately."""
    t0 = time.time()
    print(f"\n=== [P4 {family.upper()} :: {target}] smoke={smoke} n_jobs={n_jobs} ===", flush=True)
    data = build_gbdt_target_data(ctx, target, shared_cache=shared_cache)
    y_all = ctx.train[target].to_numpy(dtype=np.float64)
    va_idx, vc_idx = ctx.va_idx, ctx.vc_idx
    sfx = "_smoke" if smoke else ""

    if target == "indoor_temperature":
        iv, va_oof, va_te = _run_split(family, ctx.va_split, data["x_va"], y_all, va_idx, target, n_jobs, x_te=data["x_te"], max_iters=2200, smoke=smoke)
        ism, sm_oof, _ = _run_split(family, ctx.vasm_split, data["x_vasm"], y_all, va_idx, target, n_jobs, max_iters=2200, smoke=smoke)
        ivc, vc_oof, _ = _run_split(family, ctx.vc_split, data["x_vc"], y_all, vc_idx, target, n_jobs, max_iters=2200, smoke=smoke)
        assert va_te is not None
        np.savez(
            ctx.p4_dir / f"{family}_{target}{sfx}_oof.npz",
            va_idx=va_idx, vc_idx=vc_idx,
            direct_va=va_oof.astype(np.float32), direct_vasm=sm_oof.astype(np.float32),
            direct_vc=vc_oof.astype(np.float32), direct_te=va_te.astype(np.float32),
        )
        summary = {
            "family": family, "target": target, "smoke": smoke,
            "va": iv, "vasm": ism, "vc": ivc,
            "te_audit": _audit_cold_tail(ctx, target, va_te),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    elif target == "cooling_energy":
        iv, raw_va, raw_te = _run_split(family, ctx.va_split, data["x_va"], y_all, va_idx, target, n_jobs, x_te=data["x_te"], max_iters=1500, smoke=smoke)
        ivc, raw_vc, _ = _run_split(family, ctx.vc_split, data["x_vc"], y_all, vc_idx, target, n_jobs, max_iters=1500, smoke=smoke)
        assert raw_te is not None
        g_va = np.where(data["p_c_va"] >= 0.40, raw_va, 0.0)
        g_vc = np.where(data["p_c_vc"] >= 0.40, raw_vc, 0.0)
        g_te = np.where(data["p_c_te"] >= 0.40, raw_te, 0.0)
        np.savez(
            ctx.p4_dir / f"{family}_{target}{sfx}_oof.npz",
            va_idx=va_idx, vc_idx=vc_idx,
            raw_va=raw_va.astype(np.float32), raw_vc=raw_vc.astype(np.float32), raw_te=raw_te.astype(np.float32),
            gated_va=g_va.astype(np.float32), gated_vc=g_vc.astype(np.float32), gated_te=g_te.astype(np.float32),
        )
        va_sc = round(_mae(y_all[va_idx], g_va), 5) if not smoke else iv["pooled_mae"]
        vc_sc = round(_mae(y_all[vc_idx], g_vc), 5)
        summary = {
            "family": family, "target": target, "smoke": smoke,
            "raw_va": iv, "raw_vc": ivc,
            "gated_va_mae": va_sc, "gated_vasm_mae": va_sc, "gated_vc_mae": vc_sc,
            "te_audit": _audit_cold_tail(ctx, target, g_te),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    elif target == "heating_energy":
        iv_n, nohh_va, nohh_te = _run_split(family, ctx.va_split, data["x_nohh_va"], y_all, va_idx, target, n_jobs, x_te=data["x_nohh_te"], sym_nohh=True, max_iters=1500, smoke=smoke)
        ism_n, nohh_sm, _ = _run_split(family, ctx.vasm_split, data["x_nohh_vasm"], y_all, va_idx, target, n_jobs, sym_nohh=True, max_iters=1500, smoke=smoke)
        ivc_n, nohh_vc, _ = _run_split(family, ctx.vc_split, data["x_nohh_vc"], y_all, vc_idx, target, n_jobs, sym_nohh=True, max_iters=1500, smoke=smoke)

        iv_w, whh_va, whh_te = _run_split(family, ctx.va_split, data["x_whh_va"], y_all, va_idx, target, n_jobs, x_te=data["x_whh_te"], sym_nohh=False, max_iters=1500, smoke=smoke)
        ism_w, whh_sm, _ = _run_split(family, ctx.vasm_split, data["x_whh_vasm"], y_all, va_idx, target, n_jobs, sym_nohh=False, max_iters=1500, smoke=smoke)
        ivc_w, whh_vc, _ = _run_split(family, ctx.vc_split, data["x_whh_vc"], y_all, vc_idx, target, n_jobs, sym_nohh=False, max_iters=1500, smoke=smoke)
        assert nohh_te is not None and whh_te is not None

        def _eb(n_pos: np.ndarray, whh_a: np.ndarray, nohh_a: np.ndarray, prob: np.ndarray, k_eb: float = 150.0, tau: float = 0.40) -> np.ndarray:
            w = np.where(n_pos + k_eb > 0.0, n_pos / np.maximum(n_pos + k_eb, 1e-12), 0.0)
            return np.where(prob >= tau, w * whh_a + (1.0 - w) * nohh_a, 0.0)

        eb_va = _eb(data["n_pos_va"], whh_va, nohh_va, data["p_h_va"])
        eb_sm = _eb(data["n_pos_vasm"], whh_sm, nohh_sm, data["p_h_va"])
        eb_vc = _eb(data["n_pos_vc"], whh_vc, nohh_vc, data["p_h_vc"])
        eb_te = _eb(data["n_pos_te"], whh_te, nohh_te, data["p_h_te"])
        np.savez(
            ctx.p4_dir / f"{family}_{target}{sfx}_oof.npz",
            va_idx=va_idx, vc_idx=vc_idx,
            nohh_raw_va=nohh_va.astype(np.float32), nohh_raw_vasm=nohh_sm.astype(np.float32),
            nohh_raw_vc=nohh_vc.astype(np.float32), nohh_raw_te=nohh_te.astype(np.float32),
            whh_raw_va=whh_va.astype(np.float32), whh_raw_vasm=whh_sm.astype(np.float32),
            whh_raw_vc=whh_vc.astype(np.float32), whh_raw_te=whh_te.astype(np.float32),
            eb150_va=eb_va.astype(np.float32), eb150_vasm=eb_sm.astype(np.float32),
            eb150_vc=eb_vc.astype(np.float32), eb150_te=eb_te.astype(np.float32),
        )
        m_va = np.isfinite(eb_va)
        summary = {
            "family": family, "target": target, "smoke": smoke,
            "nohh_va": iv_n, "nohh_vasm": ism_n, "nohh_vc": ivc_n,
            "whh_va": iv_w, "whh_vasm": ism_w, "whh_vc": ivc_w,
            "eb150_va_mae": round(_mae(y_all[va_idx[m_va]], eb_va[m_va]), 5),
            "eb150_vasm_mae": round(_mae(y_all[va_idx[m_va]], eb_sm[m_va]), 5),
            "eb150_vc_mae": round(_mae(y_all[vc_idx], eb_vc), 5),
            "te_audit": _audit_cold_tail(ctx, target, eb_te),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    elif target == "fan_energy":
        iv_r, r_va, r_te = _run_split(family, ctx.va_split, data["x_va_wp"], y_all, va_idx, target, n_jobs, x_te=data["x_te_wp"], max_iters=1000, smoke=smoke, resid_base_tr=data["fp_va_full"], resid_base_te=data["fp_te"])
        ism_r, r_sm, _ = _run_split(family, ctx.vasm_split, data["x_sm_wp"], y_all, va_idx, target, n_jobs, max_iters=1000, smoke=smoke, resid_base_tr=data["fp_vasm_full"])
        ivc_r, r_vc, _ = _run_split(family, ctx.vc_split, data["x_vc_wp"], y_all, vc_idx, target, n_jobs, max_iters=1000, smoke=smoke, resid_base_tr=data["fp_vc_full"])

        iv_d, d_va, d_te = _run_split(family, ctx.va_split, data["x_va_np"], y_all, va_idx, target, n_jobs, x_te=data["x_te_np"], max_iters=1500, smoke=smoke)
        ism_d, d_sm, _ = _run_split(family, ctx.vasm_split, data["x_sm_np"], y_all, va_idx, target, n_jobs, max_iters=1500, smoke=smoke)
        ivc_d, d_vc, _ = _run_split(family, ctx.vc_split, data["x_vc_np"], y_all, vc_idx, target, n_jobs, max_iters=1500, smoke=smoke)
        assert r_te is not None and d_te is not None

        def _gate_tick(raw_a: np.ndarray, ppos: np.ndarray, psat: np.ndarray) -> np.ndarray:
            g = np.where(ppos < 0.20, 0.0, np.where(psat >= 0.65, 30.0, raw_a))
            return np.clip(np.round(g * 4.0) / 4.0, 0.0, 30.0)

        w_va = _gate_tick(0.7 * r_va + 0.3 * d_va, data["p_pos_va"], data["p_sat30_va"])
        w_sm = _gate_tick(0.7 * r_sm + 0.3 * d_sm, data["p_pos_sm"], data["p_sat30_sm"])
        w_vc = _gate_tick(0.7 * r_vc + 0.3 * d_vc, data["p_pos_vc"], data["p_sat30_vc"])
        w_te = _gate_tick(0.7 * r_te + 0.3 * d_te, data["p_pos_te"], data["p_sat30_te"])

        np.savez(
            ctx.p4_dir / f"{family}_{target}{sfx}_oof.npz",
            va_idx=va_idx, vc_idx=vc_idx,
            resid_va=r_va.astype(np.float32), resid_sm=r_sm.astype(np.float32),
            resid_vc=r_vc.astype(np.float32), resid_te=r_te.astype(np.float32),
            direct_va=d_va.astype(np.float32), direct_sm=d_sm.astype(np.float32),
            direct_vc=d_vc.astype(np.float32), direct_te=d_te.astype(np.float32),
            win_va=w_va.astype(np.float32), win_vasm=w_sm.astype(np.float32),
            win_vc=w_vc.astype(np.float32), win_te=w_te.astype(np.float32),
        )
        m_va = np.isfinite(w_va)
        summary = {
            "family": family, "target": target, "smoke": smoke,
            "resid_va": iv_r, "resid_vasm": ism_r, "resid_vc": ivc_r,
            "direct_va": iv_d, "direct_vasm": ism_d, "direct_vc": ivc_d,
            "win_va_mae": round(_mae(y_all[va_idx[m_va]], w_va[m_va]), 5),
            "win_vasm_mae": round(_mae(y_all[va_idx[m_va]], w_sm[m_va]), 5),
            "win_vc_mae": round(_mae(y_all[vc_idx], w_vc), 5),
            "te_audit": _audit_cold_tail(ctx, target, w_te),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    else:
        raise ValueError(target)

    (ctx.p4_dir / f"{family}_{target}{sfx}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[DONE {family.upper()} :: {target}] summary={summary}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["catboost", "xgboost"], required=True)
    parser.add_argument("--targets", choices=["all", *TARGETS], default="all")
    parser.add_argument("--work-root", type=str, default=str(DEFAULT_SCRATCH_ROOT))
    parser.add_argument("--n-jobs", type=int, default=64)
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    ctx = load_p4_context(args.work_root)
    shared_cache: dict = {}
    t_list = list(TARGETS) if args.targets == "all" else [args.targets]
    for tgt in t_list:
        run_target(ctx, args.family, tgt, args.n_jobs, args.smoke_test, shared_cache=shared_cache)


if __name__ == "__main__":
    main()
