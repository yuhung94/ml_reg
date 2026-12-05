"""4-target causal dependency DAG, sequential order, RC thermal ODE, and temporal AR rollout vs Kalman fusion analysis."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

try:
    from baseline import ROOT, TARGETS, WEIGHTS
    from cv_eval import build_splits
    from cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from p1_two_stage import _load_va_stage1_arrays, build_v2_nodoy_features
except ImportError:
    from src.baseline import ROOT, TARGETS, WEIGHTS
    from src.cv_eval import build_splits
    from src.cv_stratified import build_stratified_view_a_folds, compute_climate_regions
    from src.p1_two_stage import _load_va_stage1_arrays, build_v2_nodoy_features


DPI = 160
DEFAULT_P1_DIR = Path(
    "/home/student/13/b13902103/.gemini/antigravity-cli/brain/"
    "c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/p1_work"
)
DEFAULT_DIAG_DIR = Path(
    "/home/student/13/b13902103/.gemini/antigravity-cli/brain/"
    "c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/diag_work"
)
DEFAULT_OUT_DIR = Path(
    "/home/student/13/b13902103/.gemini/antigravity-cli/brain/"
    "c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/dep_work"
)
DEFAULT_FIG_DIR = Path("communications/analysis/figures")

FIXED_ITERS = {
    "indoor_temperature": 600,
    "cooling_energy": 350,
    "heating_energy": 350,
    "fan_energy": 400,
}

TARGET_SHORT = {
    "indoor_temperature": "室溫",
    "cooling_energy": "冷氣",
    "heating_energy": "暖氣",
    "fan_energy": "風扇",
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

PRIMARY_EDGES = [
    ("indoor_temperature", "cooling_energy"),
    ("indoor_temperature", "heating_energy"),
    ("cooling_energy", "indoor_temperature"),
    ("heating_energy", "indoor_temperature"),
    ("cooling_energy", "fan_energy"),
    ("heating_energy", "fan_energy"),
]


def setup_style() -> None:
    """Configure Traditional Chinese typography matching error_analysis.py."""
    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK JP", "AR PL UMing TW", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.0,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_fig(fig: plt.Figure, fig_dir: Path, filename: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / filename
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    tmp.replace(path)


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan")
    xm, ym = x[m], y[m]
    if np.std(xm) < 1e-9 or np.std(ym) < 1e-9:
        return float("nan")
    return float(np.corrcoef(xm, ym)[0, 1])


# ---------------------------------------------------------------------------
# Pillar 1: Temporal ACF, Lead-Lag Causality, RC Thermal ODE, Residual ACF
# ---------------------------------------------------------------------------
def compute_pillar1_temporal_dynamics(train: pd.DataFrame, diag_dir: Path) -> dict:
    """Compute ACF curves, asymmetric lead-lag cross-correlations, RC thermal ODE, and P1 residual ACF."""
    t0 = time.time()
    d = train.copy()
    d["ts"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d.sort_values(["household_id", "ts"]).reset_index(drop=True)
    dt_min = d.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
    consec = dt_min == 30.0

    # 1. Target ACF & step-to-step persistence MAE
    lags_acf = [1, 2, 4, 8, 12, 24, 48, 96]
    acf_curves: dict[str, list[dict]] = {}
    for tgt in TARGETS:
        y = d[tgt].to_numpy(dtype=np.float64)
        rows = []
        for k in lags_acf:
            yk = d.groupby("household_id")[tgt].shift(k).to_numpy(dtype=np.float64)
            dtk = (
                (d["ts"] - d.groupby("household_id")["ts"].shift(k)).dt.total_seconds() / 60.0
            ).to_numpy()
            m = (dtk == 30.0 * k) & np.isfinite(y) & np.isfinite(yk)
            rows.append(
                {
                    "lag_steps": int(k),
                    "hours": float(k * 0.5),
                    "acf": _safe_pearson(y[m], yk[m]),
                    "persistence_mae": float(np.abs(y[m] - yk[m]).mean()),
                    "n": int(m.sum()),
                }
            )
        acf_curves[tgt] = rows

    # 2. Asymmetric Lead-Lag Cross-Correlation Curves k in [-6..+6] (-3h..+3h)
    lead_lags = [-6, -4, -2, -1, 0, 1, 2, 4, 6]
    lead_lag_curves: dict[str, list[dict]] = {
        "in_coolgap_to_cool": [],
        "in_heatgap_to_heat": [],
        "cool_to_fan": [],
        "heat_to_fan": [],
        "cool_to_heat": [],
    }
    in_cgap = d["indoor_temperature"] - d["Indoor_CoolSetpoint"]
    in_hgap = d["Indoor_HeatSetpoint"] - d["indoor_temperature"]
    series_map = {
        "in_cgap": in_cgap,
        "in_hgap": in_hgap,
        "cool": d["cooling_energy"],
        "heat": d["heating_energy"],
        "fan": d["fan_energy"],
    }
    for k in lead_lags:
        ts_shift = d.groupby("household_id")["ts"].shift(-k)
        dtk = ((ts_shift - d["ts"]).dt.total_seconds() / 60.0).to_numpy()
        valid_dt = np.ones(len(d), dtype=bool) if k == 0 else (dtk == 30.0 * k)
        pairs = [
            ("in_coolgap_to_cool", "in_cgap", "cool"),
            ("in_heatgap_to_heat", "in_hgap", "heat"),
            ("cool_to_fan", "cool", "fan"),
            ("heat_to_fan", "heat", "fan"),
            ("cool_to_heat", "cool", "heat"),
        ]
        for key, x_name, y_name in pairs:
            xk = series_map[x_name].groupby(d["household_id"]).shift(-k).to_numpy(dtype=np.float64)
            yv = series_map[y_name].to_numpy(dtype=np.float64)
            m = valid_dt & np.isfinite(xk) & np.isfinite(yv)
            lead_lag_curves[key].append(
                {"k": int(k), "hours": float(k * 0.5), "corr": _safe_pearson(xk[m], yv[m])}
            )

    # 3. Physical RC Thermal ODE: dT(t) = T_in(t) - T_in(t-1)
    t_prev = d.groupby("household_id")["indoor_temperature"].shift(1)
    c_prev = d.groupby("household_id")["cooling_energy"].shift(1)
    h_prev = d.groupby("household_id")["heating_energy"].shift(1)
    m_rc = (
        consec
        & d[TARGETS + ["Outdoor_Temperature"]].notna().all(axis=1)
        & t_prev.notna()
    )
    df_rc = pd.DataFrame(
        {
            "household_id": d.loc[m_rc, "household_id"].to_numpy(),
            "dT": (d.loc[m_rc, "indoor_temperature"] - t_prev.loc[m_rc]).to_numpy(dtype=np.float64),
            "gap_out": (d.loc[m_rc, "Outdoor_Temperature"] - t_prev.loc[m_rc]).to_numpy(dtype=np.float64),
            "cool": d.loc[m_rc, "cooling_energy"].to_numpy(dtype=np.float64),
            "heat": d.loc[m_rc, "heating_energy"].to_numpy(dtype=np.float64),
            "fan": d.loc[m_rc, "fan_energy"].to_numpy(dtype=np.float64),
            "cool_prev": c_prev.loc[m_rc].fillna(0.0).to_numpy(dtype=np.float64),
            "heat_prev": h_prev.loc[m_rc].fillna(0.0).to_numpy(dtype=np.float64),
        }
    )

    def _fit_rc_ols(frame: pd.DataFrame, use_prev_hvac: bool = False) -> dict:
        c_col = "cool_prev" if use_prev_hvac else "cool"
        h_col = "heat_prev" if use_prev_hvac else "heat"
        x_mat = np.column_stack(
            [
                np.ones(len(frame)),
                frame["gap_out"].to_numpy(),
                frame[c_col].to_numpy(),
                frame[h_col].to_numpy(),
                frame["fan"].to_numpy(),
            ]
        )
        y_vec = frame["dT"].to_numpy()
        beta, *_ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
        pred = x_mat @ beta
        var_y = float(np.var(y_vec))
        r2 = float(1.0 - np.var(y_vec - pred) / var_y) if var_y > 1e-12 else 0.0
        return {
            "n": int(len(frame)),
            "std_dT": float(np.std(y_vec)),
            "mae_zero": float(np.abs(y_vec).mean()),
            "mae_ols": float(np.abs(y_vec - pred).mean()),
            "r2": r2,
            "beta_const": float(beta[0]),
            "a_out": float(beta[1]),
            "a_cool": float(beta[2]),
            "a_heat": float(beta[3]),
            "a_fan": float(beta[4]),
        }

    rc_global_t = _fit_rc_ols(df_rc, use_prev_hvac=False)
    rc_global_tprev = _fit_rc_ols(df_rc, use_prev_hvac=True)

    # Per-household RC parameters
    hh_rc_rows = []
    for hid, g in df_rc.groupby("household_id"):
        if len(g) < 500:
            continue
        x_mat = np.column_stack(
            [
                np.ones(len(g)),
                g["gap_out"].to_numpy(),
                g["cool"].to_numpy(),
                g["heat"].to_numpy(),
                g["fan"].to_numpy(),
            ]
        )
        # Small ridge so rare-heating households never blow up OLS
        xtx = x_mat.T @ x_mat + np.diag([1e-6, 10.0, 100.0, 100.0, 100.0])
        beta = np.linalg.solve(xtx, x_mat.T @ g["dT"].to_numpy())
        pred = x_mat @ beta
        a_out = float(beta[1])
        tau_h = float(0.5 / a_out) if a_out > 1e-3 else float("nan")
        hh_rc_rows.append(
            {
                "household_id": int(hid),
                "a_out": a_out,
                "a_cool": float(beta[2]),
                "a_heat": float(beta[3]),
                "a_fan": float(beta[4]),
                "tau_hours": tau_h,
                "r2": float(1.0 - np.var(g["dT"].to_numpy() - pred) / max(1e-12, float(np.var(g["dT"])))),
            }
        )
    hh_rc_df = pd.DataFrame(hh_rc_rows)
    rc_hh_quantiles = {}
    for col in ["a_out", "a_cool", "a_heat", "a_fan", "tau_hours", "r2"]:
        s = hh_rc_df[col].dropna()
        rc_hh_quantiles[col] = {
            "count": int(len(s)),
            "p10": float(s.quantile(0.10)),
            "p25": float(s.quantile(0.25)),
            "p50": float(s.quantile(0.50)),
            "p75": float(s.quantile(0.75)),
            "p90": float(s.quantile(0.90)),
            "frac_positive": float((s > 0).mean()),
        }

    # 4. P1 Residual Temporal Diagnostics (View A & View C)
    p1_npz = np.load(diag_dir / "p1_calib_core_col07_oof.npz")
    p1_res_diag: dict = {}
    for view_key, idx_k, oof_k in [("view_a", "va_idx", "va_oof"), ("view_c", "vc_idx", "vc_oof")]:
        sub = train.loc[p1_npz[idx_k], ["household_id", "timestamp"] + TARGETS].copy()
        sub["ts"] = pd.to_datetime(sub["timestamp"], utc=True)
        for j, tgt in enumerate(TARGETS):
            sub[f"p_{tgt}"] = p1_npz[oof_k][:, j]
        sub = sub.sort_values(["household_id", "ts"]).reset_index(drop=True)
        c1 = (sub.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0) == 30.0

        res_view = {}
        for tgt in TARGETS:
            y = sub[tgt]
            p = sub[f"p_{tgt}"]
            err = y - p
            dy = (y - sub.groupby("household_id")[tgt].shift(1))[c1].dropna()
            dp = (p - sub.groupby("household_id")[f"p_{tgt}"].shift(1))[c1].dropna()
            acfs = {}
            for k in [1, 2, 4, 8, 24, 48]:
                ek = sub.groupby("household_id")[tgt].shift(k) - sub.groupby("household_id")[f"p_{tgt}"].shift(k)
                dtk = (sub["ts"] - sub.groupby("household_id")["ts"].shift(k)).dt.total_seconds() / 60.0
                mm = ((dtk == 30.0 * k) & err.notna() & ek.notna()).to_numpy()
                acfs[str(k)] = _safe_pearson(err.to_numpy()[mm], ek.to_numpy()[mm])
            p_sm3 = sub.groupby("household_id")[f"p_{tgt}"].transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
            mv = y.notna().to_numpy()
            mae_raw = float(np.abs(y.to_numpy()[mv] - p.to_numpy()[mv]).mean())
            mae_sm3 = float(np.abs(y.to_numpy()[mv] - p_sm3.to_numpy()[mv]).mean())
            res_view[tgt] = {
                "step_abs_dy": float(dy.abs().mean()),
                "step_abs_dp": float(dp.abs().mean()),
                "res_acf": acfs,
                "mae_raw": mae_raw,
                "mae_sm3": mae_sm3,
            }
        p1_res_diag[view_key] = res_view

    print(f"[Pillar 1] Completed in {time.time() - t0:.1f}s", flush=True)
    return {
        "consec_steps": int(consec.sum()),
        "total_rows": int(len(d)),
        "acf_curves": acf_curves,
        "lead_lag_curves": lead_lag_curves,
        "rc_global_t": rc_global_t,
        "rc_global_tprev": rc_global_tprev,
        "rc_hh_quantiles": rc_hh_quantiles,
        "p1_residual_diagnostics": p1_res_diag,
    }


# ---------------------------------------------------------------------------
# Pillar 2: 4x4 Directed Dependency Matrix & DAG Architecture Comparison
# ---------------------------------------------------------------------------
def _build_single_source_features(
    arr_1d: np.ndarray,
    src_target: str,
    frame: pd.DataFrame,
    include_temporal: bool = True,
) -> pd.DataFrame:
    """Compute strictly consecutive single-source cross-target features aligned to frame.index."""
    time_utc = pd.to_datetime(frame["timestamp"], utc=True)
    order = pd.DataFrame(
        {"household_id": frame["household_id"], "time": time_utc},
        index=frame.index,
    ).sort_values(["household_id", "time"])
    idx = order.index
    previous = order["time"].groupby(order["household_id"]).diff().eq(pd.Timedelta(minutes=30))
    segments = (~previous).cumsum()

    s_vals = pd.Series(arr_1d, index=frame.index, dtype=np.float32).loc[idx]
    tag = {
        "indoor_temperature": "in",
        "cooling_energy": "cool",
        "heating_energy": "heat",
        "fan_energy": "fan",
    }[src_target]

    out = pd.DataFrame(index=idx)
    out[f"src_{tag}"] = s_vals

    if src_target == "indoor_temperature":
        csp = frame.loc[idx, "Indoor_CoolSetpoint"].astype(np.float32)
        hsp = frame.loc[idx, "Indoor_HeatSetpoint"].astype(np.float32)
        out_t = frame.loc[idx, "Outdoor_Temperature"].astype(np.float32)
        db = np.maximum(csp - hsp, np.float32(0.5))
        out[f"src_{tag}_minus_csp"] = s_vals - csp
        out[f"src_{tag}_hsp_minus"] = hsp - s_vals
        out[f"src_{tag}_minus_out"] = s_vals - out_t
        out[f"src_{tag}_pos_db"] = (s_vals - hsp) / db
    elif src_target in ("cooling_energy", "heating_energy"):
        out[f"src_{tag}_cap30"] = np.minimum(np.maximum(s_vals, np.float32(0.0)), np.float32(30.0))

    if include_temporal:
        grp = s_vals.groupby(segments)
        s_lag1 = grp.shift(1)
        s_lag2 = grp.shift(2)
        s_lead1 = grp.shift(-1)
        out[f"src_{tag}_lag1"] = s_lag1
        out[f"src_{tag}_lead1"] = s_lead1
        out[f"src_{tag}_diff1"] = s_vals - s_lag1
        out[f"src_{tag}_diff2"] = s_vals - s_lag2
        out[f"src_{tag}_roll4"] = grp.transform(lambda s: s.rolling(4, min_periods=1).mean())
        out[f"src_{tag}_roll8"] = grp.transform(lambda s: s.rolling(8, min_periods=1).mean())

    for col in out.columns:
        out[col] = out[col].astype(np.float32)
    return out.loc[frame.index]


def _fit_eval_split_fixed(
    x_full: pd.DataFrame,
    train: pd.DataFrame,
    split_spec: dict,
    target: str,
    n_jobs: int,
    x_eval_override: pd.DataFrame | None = None,
    return_models: bool = False,
) -> tuple[float, np.ndarray, list[float], list | None]:
    """Fit fixed-tree L1 LightGBM across split folds and return pooled MAE and OOF."""
    eval_idx = split_spec["eval_idx"]
    oof = pd.Series(index=eval_idx, dtype=float)
    fold_maes: list[float] = []
    models: list | None = [] if return_models else None

    max_iter = FIXED_ITERS[target]
    for f in split_spec["folds"]:
        fit_idx, val_idx = f["fit_idx"], f["val_idx"]
        y_fit = train.loc[fit_idx, target]
        mask = y_fit.notna()
        model = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=max_iter,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            force_col_wise=True,
            n_jobs=n_jobs,
            random_state=42,
            verbosity=-1,
        )
        model.fit(x_full.loc[fit_idx].loc[mask], y_fit.loc[mask])
        x_val = x_full.loc[val_idx] if x_eval_override is None else x_eval_override.loc[val_idx]
        pred = model.predict(x_val)
        if target != TARGETS[0]:
            pred = np.maximum(pred, 0.0)
        oof.loc[val_idx] = pred
        fold_maes.append(round(float((train.loc[val_idx, target] - pred).abs().mean()), 5))
        if models is not None:
            models.append(model)

    pooled = float((train.loc[eval_idx, target] - oof).abs().mean())
    return round(pooled, 5), oof.to_numpy(dtype=np.float64), fold_maes, models


def _weighted_from_dict(target_maes: dict[str, float]) -> float:
    return round(sum(float(target_maes[t]) * float(w) for t, w in zip(TARGETS, WEIGHTS)), 5)


def compute_pillar2_matrix_and_dags(
    train: pd.DataFrame,
    test: pd.DataFrame,
    x_base: pd.DataFrame,
    p1_work_dir: Path,
    summary: dict,
    summary_path: Path,
    n_jobs: int,
) -> dict:
    """Evaluate 4x4 Oracle & Real-OOF dependency matrices and 4 multi-target DAG architectures."""
    region_map = compute_climate_regions(test)
    va_split = build_stratified_view_a_folds(train, region_map, use_targets=True)
    vc_split = build_splits(train)["sep_forward"]

    s1_va_train, _ = _load_va_stage1_arrays(
        p1_work_dir / "s1_calib_va_q1.npz",
        p1_work_dir / "s1_calib_va_q23.npz",
        train_len=len(train),
        test_s1_key="test_mean",
    )
    s1_vc_train = np.load(p1_work_dir / "s1_calib_vc.npz")["train_oof"].astype(np.float32)
    assert np.isfinite(s1_va_train).all() and np.isfinite(s1_vc_train).all()

    true_arrs = {t: train[t].to_numpy(dtype=np.float32) for t in TARGETS}
    s1_va_arrs = {t: s1_va_train[:, j] for j, t in enumerate(TARGETS)}
    s1_vc_arrs = {t: s1_vc_train[:, j] for j, t in enumerate(TARGETS)}

    # Pre-cache derived single-source feature blocks once
    print("[Pillar 2] Building single-source derived feature blocks...", flush=True)
    true_feats_full = {t: _build_single_source_features(true_arrs[t], t, train, include_temporal=True) for t in TARGETS}
    va_feats_full = {t: _build_single_source_features(s1_va_arrs[t], t, train, include_temporal=True) for t in TARGETS}
    va_feats_inst = {t: _build_single_source_features(s1_va_arrs[t], t, train, include_temporal=False) for t in TARGETS}
    vc_feats_full = {t: _build_single_source_features(s1_vc_arrs[t], t, train, include_temporal=True) for t in TARGETS}
    vc_feats_inst = {t: _build_single_source_features(s1_vc_arrs[t], t, train, include_temporal=False) for t in TARGETS}

    if "pillar2" not in summary:
        summary["pillar2"] = {}

    def _run_view(
        view_name: str,
        split_spec: dict,
        oof_feats_full: dict[str, pd.DataFrame],
        oof_feats_inst: dict[str, pd.DataFrame],
        inst_pairs: list[tuple[str, str]],
        s1_arrs: dict[str, np.ndarray],
    ) -> dict:
        v_res = summary["pillar2"].setdefault(
            view_name,
            {
                "base": {},
                "oracle_matrix": {},
                "oof_matrix": {},
                "oof_inst_matrix": {},
                "dag_extras": {},
            },
        )
        t_view = time.time()

        # 1. Independent Base (4 targets)
        for tgt in TARGETS:
            if tgt not in v_res["base"]:
                ts = time.time()
                mae, oof, _f, _m = _fit_eval_split_fixed(x_base, train, split_spec, tgt, n_jobs)
                v_res["base"][tgt] = {"mae": mae}
                _atomic_write_json(summary_path, summary)
                print(f"  [{view_name}] Base {tgt}: {mae:.5f} ({time.time() - ts:.1f}s)", flush=True)

        # Store OOF of DAG-A upstream cool/heat for downstream chaining verification
        dag_a_upstream_oofs: dict[str, np.ndarray] = {}
        dag_b_upstream_oofs: dict[str, np.ndarray] = {}

        # 2. Oracle 4x4 (True A -> B)
        for src in TARGETS:
            for tgt in TARGETS:
                if src == tgt:
                    continue
                key = f"{src}->{tgt}"
                if key not in v_res["oracle_matrix"]:
                    ts = time.time()
                    x_aug = pd.concat([x_base, true_feats_full[src]], axis=1)
                    mae, _o, _f, _m = _fit_eval_split_fixed(x_aug, train, split_spec, tgt, n_jobs)
                    v_res["oracle_matrix"][key] = {"mae": mae, "delta": round(mae - v_res["base"][tgt]["mae"], 5)}
                    _atomic_write_json(summary_path, summary)
                    print(
                        f"  [{view_name}] Oracle {TARGET_SHORT[src]}->{TARGET_SHORT[tgt]}: "
                        f"{mae:.5f} ({v_res['oracle_matrix'][key]['delta']:+.5f}, {time.time() - ts:.1f}s)",
                        flush=True,
                    )

        # 3. Real OOF 4x4 (s1_A [inst+temp] -> B)
        for src in TARGETS:
            for tgt in TARGETS:
                if src == tgt:
                    continue
                key = f"{src}->{tgt}"
                if key not in v_res["oof_matrix"] or (
                    src == "indoor_temperature" and tgt in ("cooling_energy", "heating_energy")
                ):
                    ts = time.time()
                    x_aug = pd.concat([x_base, oof_feats_full[src]], axis=1)
                    mae, oof_pred, _f, _m = _fit_eval_split_fixed(x_aug, train, split_spec, tgt, n_jobs)
                    if src == "indoor_temperature" and tgt in ("cooling_energy", "heating_energy"):
                        dag_a_upstream_oofs[tgt] = oof_pred
                    if key not in v_res["oof_matrix"]:
                        v_res["oof_matrix"][key] = {"mae": mae, "delta": round(mae - v_res["base"][tgt]["mae"], 5)}
                        _atomic_write_json(summary_path, summary)
                        print(
                            f"  [{view_name}] OOF {TARGET_SHORT[src]}->{TARGET_SHORT[tgt]}: "
                            f"{mae:.5f} ({v_res['oof_matrix'][key]['delta']:+.5f}, {time.time() - ts:.1f}s)",
                            flush=True,
                        )

        # 4. Real OOF Instantaneous-Only comparison
        for src, tgt in inst_pairs:
            key = f"{src}->{tgt}"
            if key not in v_res["oof_inst_matrix"]:
                ts = time.time()
                x_aug = pd.concat([x_base, oof_feats_inst[src]], axis=1)
                mae, _o, _f, _m = _fit_eval_split_fixed(x_aug, train, split_spec, tgt, n_jobs)
                v_res["oof_inst_matrix"][key] = {"mae": mae, "delta": round(mae - v_res["base"][tgt]["mae"], 5)}
                _atomic_write_json(summary_path, summary)
                print(
                    f"  [{view_name}] OOF-Inst {TARGET_SHORT[src]}->{TARGET_SHORT[tgt]}: "
                    f"{mae:.5f} ({v_res['oof_inst_matrix'][key]['delta']:+.5f}, {time.time() - ts:.1f}s)",
                    flush=True,
                )

        # 5. Multi-source DAG extras
        # 5a. (cool, heat) -> indoor (for DAG-B)
        if "dag_b_indoor" not in v_res["dag_extras"] or "indoor_temperature" not in dag_b_upstream_oofs:
            ts = time.time()
            x_aug = pd.concat([x_base, oof_feats_full["cooling_energy"], oof_feats_full["heating_energy"]], axis=1)
            mae, oof_in, _f, _m = _fit_eval_split_fixed(x_aug, train, split_spec, "indoor_temperature", n_jobs)
            dag_b_upstream_oofs["indoor_temperature"] = oof_in
            v_res["dag_extras"]["dag_b_indoor"] = mae
            _atomic_write_json(summary_path, summary)
            print(f"  [{view_name}] DAG-B indoor <- (cool,heat): {mae:.5f} ({time.time() - ts:.1f}s)", flush=True)

        # 5b. (indoor, cool, heat) -> fan (for DAG-A and DAG-B) + test chained Stage-2 val swap!
        if "dag_ab_fan_s1" not in v_res["dag_extras"]:
            ts = time.time()
            x_aug = pd.concat(
                [
                    x_base,
                    oof_feats_full["indoor_temperature"],
                    oof_feats_full["cooling_energy"],
                    oof_feats_full["heating_energy"],
                ],
                axis=1,
            )
            mae, _o, _f, models_fan = _fit_eval_split_fixed(
                x_aug, train, split_spec, "fan_energy", n_jobs, return_models=True
            )
            v_res["dag_extras"]["dag_ab_fan_s1"] = mae

            # Also evaluate feeding Stage-2 DAG-A OOF (cool, heat) into the SAME trained fan model
            eval_idx = split_spec["eval_idx"]
            swapped_c = s1_arrs["cooling_energy"].copy()
            swapped_h = s1_arrs["heating_energy"].copy()
            swapped_c[eval_idx] = dag_a_upstream_oofs["cooling_energy"]
            swapped_h[eval_idx] = dag_a_upstream_oofs["heating_energy"]
            c_swap_feats = _build_single_source_features(swapped_c, "cooling_energy", train, include_temporal=True)
            h_swap_feats = _build_single_source_features(swapped_h, "heating_energy", train, include_temporal=True)
            x_swap_dagA = pd.concat([x_base, oof_feats_full["indoor_temperature"], c_swap_feats, h_swap_feats], axis=1)

            oof_swapA = pd.Series(index=eval_idx, dtype=float)
            assert models_fan is not None
            for f, mdl in zip(split_spec["folds"], models_fan):
                p = np.maximum(mdl.predict(x_swap_dagA.loc[f["val_idx"]]), 0.0)
                oof_swapA.loc[f["val_idx"]] = p
            mae_swapA = round(float((train.loc[eval_idx, "fan_energy"] - oof_swapA).abs().mean()), 5)
            v_res["dag_extras"]["dag_a_fan_chained_ch"] = mae_swapA

            # And feeding Stage-2 DAG-B indoor into fan model
            swapped_in = s1_arrs["indoor_temperature"].copy()
            swapped_in[eval_idx] = dag_b_upstream_oofs["indoor_temperature"]
            in_swap_feats = _build_single_source_features(swapped_in, "indoor_temperature", train, include_temporal=True)
            x_swap_dagB = pd.concat(
                [x_base, in_swap_feats, oof_feats_full["cooling_energy"], oof_feats_full["heating_energy"]],
                axis=1,
            )
            oof_swapB = pd.Series(index=eval_idx, dtype=float)
            for f, mdl in zip(split_spec["folds"], models_fan):
                p = np.maximum(mdl.predict(x_swap_dagB.loc[f["val_idx"]]), 0.0)
                oof_swapB.loc[f["val_idx"]] = p
            mae_swapB = round(float((train.loc[eval_idx, "fan_energy"] - oof_swapB).abs().mean()), 5)
            v_res["dag_extras"]["dag_b_fan_chained_in"] = mae_swapB

            _atomic_write_json(summary_path, summary)
            print(
                f"  [{view_name}] DAG-A/B fan: s1={mae:.5f}, chained_ch={mae_swapA:.5f}, chained_in={mae_swapB:.5f} ({time.time() - ts:.1f}s)",
                flush=True,
            )

        # 5c. DAG-C (All-3-Others -> each target, parallel P1)
        for tgt in TARGETS:
            k_name = f"dag_c_{tgt}"
            if k_name not in v_res["dag_extras"]:
                ts = time.time()
                others = [oof_feats_full[s] for s in TARGETS if s != tgt]
                x_aug = pd.concat([x_base] + others, axis=1)
                mae, _o, _f, _m = _fit_eval_split_fixed(x_aug, train, split_spec, tgt, n_jobs)
                v_res["dag_extras"][k_name] = mae
                _atomic_write_json(summary_path, summary)
                print(f"  [{view_name}] DAG-C (all-3) -> {tgt}: {mae:.5f} ({time.time() - ts:.1f}s)", flush=True)

        # Assemble clean comparison of the 4 DAG architectures
        base_d = {t: v_res["base"][t]["mae"] for t in TARGETS}
        dag_a_d = {
            "indoor_temperature": base_d["indoor_temperature"],
            "cooling_energy": v_res["oof_matrix"]["indoor_temperature->cooling_energy"]["mae"],
            "heating_energy": v_res["oof_matrix"]["indoor_temperature->heating_energy"]["mae"],
            "fan_energy": v_res["dag_extras"]["dag_ab_fan_s1"],
        }
        dag_a_chained_d = dict(dag_a_d)
        dag_a_chained_d["fan_energy"] = v_res["dag_extras"]["dag_a_fan_chained_ch"]
        dag_b_d = {
            "indoor_temperature": v_res["dag_extras"]["dag_b_indoor"],
            "cooling_energy": base_d["cooling_energy"],
            "heating_energy": base_d["heating_energy"],
            "fan_energy": v_res["dag_extras"]["dag_ab_fan_s1"],
        }
        dag_c_d = {t: v_res["dag_extras"][f"dag_c_{t}"] for t in TARGETS}

        v_res["dag_summary"] = {
            "independent": {**base_d, "weighted_mae": _weighted_from_dict(base_d)},
            "dag_a_temp_first": {**dag_a_d, "weighted_mae": _weighted_from_dict(dag_a_d)},
            "dag_a_temp_first_chained": {**dag_a_chained_d, "weighted_mae": _weighted_from_dict(dag_a_chained_d)},
            "dag_b_energy_first": {**dag_b_d, "weighted_mae": _weighted_from_dict(dag_b_d)},
            "dag_c_parallel_all3": {**dag_c_d, "weighted_mae": _weighted_from_dict(dag_c_d)},
        }
        _atomic_write_json(summary_path, summary)
        print(f"[{view_name}] Finished in {time.time() - t_view:.1f}s -> {v_res['dag_summary']}", flush=True)
        return v_res

    all_12_pairs = [(s, t) for s in TARGETS for t in TARGETS if s != t]
    print("[Pillar 2] Running View C (sep_forward)...", flush=True)
    _run_view("view_c", vc_split, vc_feats_full, vc_feats_inst, all_12_pairs, s1_vc_arrs)

    print("[Pillar 2] Running View A (region_load_viewA, 5-fold)...", flush=True)
    _run_view("view_a", va_split, va_feats_full, va_feats_inst, PRIMARY_EDGES, s1_va_arrs)

    return summary["pillar2"]


# ---------------------------------------------------------------------------
# Pillar 3: Autoregressive Residual Rollout vs Direct & Kalman Fusion (View C)
# ---------------------------------------------------------------------------
def compute_pillar3_ar_rollout(
    train: pd.DataFrame,
    x_base: pd.DataFrame,
    p1_work_dir: Path,
    diag_dir: Path,
    out_dir: Path,
    n_jobs: int,
) -> dict:
    """Test step-by-step T_in(t) = T_in(t-1) + residual rollout vs Direct P1 & Kalman fusion on Sep."""
    t0 = time.time()
    print("[Pillar 3] Running AR Residual Rollout vs Kalman State-Space Fusion on Sep...", flush=True)
    s1_vc = np.load(p1_work_dir / "s1_calib_vc.npz")["train_oof"].astype(np.float32)
    p1_oof = np.load(diag_dir / "p1_calib_core_col07_oof.npz")

    df = train.copy()
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True)
    df["s1_cool"] = s1_vc[:, 1]
    df["s1_heat"] = s1_vc[:, 2]
    df["s1_fan"] = s1_vc[:, 3]

    # Map View C direct P1 indoor predictions onto train.index
    p1_direct_series = pd.Series(np.nan, index=train.index, dtype=np.float64)
    p1_direct_series.iloc[p1_oof["vc_idx"]] = p1_oof["vc_oof"][:, 0]
    df["p1_direct_in"] = p1_direct_series

    # Sort chronologically within household
    df = df.sort_values(["household_id", "ts"]).copy()
    x_sorted = x_base.loc[df.index].copy()

    dt_min = df.groupby("household_id")["ts"].diff().dt.total_seconds() / 60.0
    consec = dt_min == 30.0
    t_prev_series = df.groupby("household_id")["indoor_temperature"].shift(1)
    dT_series = df["indoor_temperature"] - t_prev_series

    pre_mask = df["ts"] < "2017-09-01"
    sep_mask = df["ts"] >= "2017-09-01"

    fit_mask = pre_mask & consec & dT_series.notna() & t_prev_series.notna()

    # Exogenous + s1 energy + dynamic state features
    dyn_cols = [
        "s1_cool",
        "s1_heat",
        "s1_fan",
        "T_prev",
        "out_minus_Tprev",
        "csp_minus_Tprev",
        "hsp_minus_Tprev",
        "Tprev_pos_db",
    ]

    def _assemble_ar_matrix(sub_df: pd.DataFrame, sub_x: pd.DataFrame, t_prev_vec: np.ndarray) -> pd.DataFrame:
        m = sub_x.copy()
        m["s1_cool"] = sub_df["s1_cool"].to_numpy(dtype=np.float32)
        m["s1_heat"] = sub_df["s1_heat"].to_numpy(dtype=np.float32)
        m["s1_fan"] = sub_df["s1_fan"].to_numpy(dtype=np.float32)
        tp = t_prev_vec.astype(np.float32)
        out_t = sub_df["Outdoor_Temperature"].to_numpy(dtype=np.float32)
        csp = sub_df["Indoor_CoolSetpoint"].to_numpy(dtype=np.float32)
        hsp = sub_df["Indoor_HeatSetpoint"].to_numpy(dtype=np.float32)
        db = np.maximum(csp - hsp, np.float32(0.5))
        m["T_prev"] = tp
        m["out_minus_Tprev"] = out_t - tp
        m["csp_minus_Tprev"] = csp - tp
        m["hsp_minus_Tprev"] = hsp - tp
        m["Tprev_pos_db"] = (tp - hsp) / db
        return m

    rng = np.random.default_rng(42)
    t_prev_fit = t_prev_series.loc[fit_mask].to_numpy(dtype=np.float64)
    y_dT_fit = dT_series.loc[fit_mask].to_numpy(dtype=np.float64)

    x_fit_clean = _assemble_ar_matrix(df.loc[fit_mask], x_sorted.loc[fit_mask], t_prev_fit)
    # Noise-injected training: perturb T_prev ~ N(0, 0.5) so step residual still corrects drift!
    noise = rng.normal(0.0, 0.5, size=len(t_prev_fit))
    t_prev_noisy = t_prev_fit + noise
    y_dT_noisy = df.loc[fit_mask, "indoor_temperature"].to_numpy(dtype=np.float64) - t_prev_noisy
    x_fit_noisy = _assemble_ar_matrix(df.loc[fit_mask], x_sorted.loc[fit_mask], t_prev_noisy)

    mdl_clean = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        force_col_wise=True,
        n_jobs=n_jobs,
        random_state=42,
        verbosity=-1,
    )
    mdl_clean.fit(x_fit_clean, y_dT_fit)

    mdl_noisy = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        force_col_wise=True,
        n_jobs=n_jobs,
        random_state=43,
        verbosity=-1,
    )
    mdl_noisy.fit(x_fit_noisy, y_dT_noisy)

    # Set n_jobs=1 for fast single-batch per-timestep inference (1,440 calls of <=200 rows)
    mdl_clean.set_params(n_jobs=1)
    mdl_noisy.set_params(n_jobs=1)

    # Fit Per-Household Ridge-regularized RC Linear ODE on pre-Sep
    rc_fit = df.loc[fit_mask, ["household_id", "Outdoor_Temperature", "s1_cool", "s1_heat"]].copy()
    rc_fit["gap_out"] = rc_fit["Outdoor_Temperature"].to_numpy() - t_prev_fit
    rc_fit["dT"] = y_dT_fit
    x_glob = np.column_stack([np.ones(len(rc_fit)), rc_fit["gap_out"], rc_fit["s1_cool"], rc_fit["s1_heat"]])
    m_glob = np.isfinite(x_glob).all(axis=1)
    beta_glob, *_ = np.linalg.lstsq(x_glob[m_glob], rc_fit["dT"].to_numpy()[m_glob], rcond=None)
    hh_betas: dict[int, np.ndarray] = {}
    prior_prec = np.diag([50.0, 200.0, 200.0, 200.0])
    for hid, g in rc_fit.groupby("household_id"):
        xg = np.column_stack([np.ones(len(g)), g["gap_out"], g["s1_cool"], g["s1_heat"]])
        mg = np.isfinite(xg).all(axis=1)
        if mg.sum() >= 50:
            xmg, yg = xg[mg], g["dT"].to_numpy()[mg]
            a_mat = xmg.T @ xmg + prior_prec
            b_vec = xmg.T @ yg + prior_prec @ beta_glob
            hh_betas[int(hid)] = np.linalg.solve(a_mat, b_vec)
        else:
            hh_betas[int(hid)] = beta_glob.copy()

    # Initialize state vectors on Aug 31 23:30 across continuous cohort households
    pre_last = df.loc[pre_mask].groupby("household_id").last()
    sep_df = df.loc[sep_mask].copy().reset_index(drop=True)
    x_sep_base = x_sorted.loc[df.loc[sep_mask].index].copy().reset_index(drop=True)

    # Identify exact continuous cohort (178 hh present at Aug 31 23:30 with Sep 1 00:00 30m handoff)
    sep_first = sep_df.groupby("household_id").first()
    continuous_hhs = sorted(
        [
            int(hid)
            for hid in sep_first.index
            if hid in pre_last.index
            and np.isfinite(pre_last.loc[hid, "indoor_temperature"])
            and abs((sep_first.loc[hid, "ts"] - pre_last.loc[hid, "ts"]).total_seconds() / 60.0 - 30.0) < 1e-6
        ]
    )
    continuous_set = set(continuous_hhs)

    n_sep = len(sep_df)
    all_hids = np.arange(1, 201)
    hh_to_pos = {int(h): i for i, h in enumerate(all_hids)}

    # Build initial temperature array (NaN for late-joining mid-Sep households -> initialized by p1_direct on arrival)
    init_T = np.full(200, np.nan, dtype=np.float64)
    for h in continuous_hhs:
        init_T[hh_to_pos[h]] = float(pre_last.loc[h, "indoor_temperature"])

    # Pre-group sep_df by exact timestamp for fast sequential vectorized step rollout
    u_ts = np.sort(sep_df["ts"].unique())
    ts_groups = sep_df.groupby("ts", sort=True).indices
    step_idx_of_row = np.empty(n_sep, dtype=np.int32)
    for st_i, tval in enumerate(u_ts):
        step_idx_of_row[ts_groups[tval]] = st_i

    # Allocate prediction arrays across all Sep rows
    pred_teacher = np.full(n_sep, np.nan, dtype=np.float64)
    pred_ar_clean = np.full(n_sep, np.nan, dtype=np.float64)
    pred_ar_noisy = np.full(n_sep, np.nan, dtype=np.float64)
    pred_rc_ode = np.full(n_sep, np.nan, dtype=np.float64)

    lambdas = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.00]
    pred_kalman = {lam: np.full(n_sep, np.nan, dtype=np.float64) for lam in lambdas}

    state_teacher = init_T.copy()
    state_clean = init_T.copy()
    state_noisy = init_T.copy()
    state_rc = init_T.copy()
    state_kal = {lam: init_T.copy() for lam in lambdas}

    # Pre-extract numpy vectors for fast loop
    sep_hid_arr = sep_df["household_id"].to_numpy(dtype=int)
    sep_true_in = sep_df["indoor_temperature"].to_numpy(dtype=np.float64)
    sep_direct_in = sep_df["p1_direct_in"].to_numpy(dtype=np.float64)
    sep_out_t = sep_df["Outdoor_Temperature"].to_numpy(dtype=np.float64)
    sep_s1_c = sep_df["s1_cool"].to_numpy(dtype=np.float64)
    sep_s1_h = sep_df["s1_heat"].to_numpy(dtype=np.float64)

    def _fill_missing_init(state_vec: np.ndarray, pos: np.ndarray, fallback_vec: np.ndarray) -> np.ndarray:
        vals = state_vec[pos].copy()
        miss = ~np.isfinite(vals)
        if miss.any():
            vals[miss] = fallback_vec[miss]
        return vals

    sep_beta_mat = np.vstack([hh_betas.get(int(h), beta_glob) for h in sep_hid_arr])

    # Fast batch-by-timestamp rollout (~1,440 steps)
    for st_i, tval in enumerate(u_ts):
        ridx = ts_groups[tval]
        sub_df = sep_df.iloc[ridx]
        sub_x = x_sep_base.iloc[ridx]
        hids_step = sep_hid_arr[ridx]
        pos = np.array([hh_to_pos[int(h)] for h in hids_step], dtype=int)
        d_step = sep_direct_in[ridx]

        # 1. Teacher-Forced 1-Step Oracle
        tp_t = _fill_missing_init(state_teacher, pos, d_step)
        x_t = _assemble_ar_matrix(sub_df, sub_x, tp_t)
        p_t = np.clip(tp_t + mdl_clean.predict(x_t), 30.0, 115.0)
        pred_teacher[ridx] = p_t
        y_curr = sep_true_in[ridx]
        valid_y = np.isfinite(y_curr)
        state_teacher[pos[valid_y]] = y_curr[valid_y]
        state_teacher[pos[~valid_y]] = p_t[~valid_y]

        # 2. Open-loop AR GBDT (clean train)
        tp_c = _fill_missing_init(state_clean, pos, d_step)
        x_c = _assemble_ar_matrix(sub_df, sub_x, tp_c)
        p_c = np.clip(tp_c + mdl_clean.predict(x_c), 30.0, 115.0)
        pred_ar_clean[ridx] = p_c
        state_clean[pos] = p_c

        # 3. Open-loop AR GBDT (noise-injected train)
        tp_n = _fill_missing_init(state_noisy, pos, d_step)
        x_n = _assemble_ar_matrix(sub_df, sub_x, tp_n)
        p_n = np.clip(tp_n + mdl_noisy.predict(x_n), 30.0, 115.0)
        pred_ar_noisy[ridx] = p_n
        state_noisy[pos] = p_n

        # 4. Open-loop Linear RC ODE
        tp_r = _fill_missing_init(state_rc, pos, d_step)
        betas = sep_beta_mat[ridx]
        out_step = np.nan_to_num(sep_out_t[ridx], nan=tp_r)
        dt_rc = (
            betas[:, 0]
            + betas[:, 1] * (out_step - tp_r)
            + betas[:, 2] * sep_s1_c[ridx]
            + betas[:, 3] * sep_s1_h[ridx]
        )
        p_r = np.clip(tp_r + dt_rc, 30.0, 115.0)
        pred_rc_ode[ridx] = p_r
        state_rc[pos] = p_r

        # 5. Kalman-Anchored Fusion across lambda sweep (using mdl_noisy 1-step state transition!)
        for lam in lambdas:
            if lam >= 1.0 - 1e-9:
                p_k = d_step
            else:
                tp_k = _fill_missing_init(state_kal[lam], pos, d_step)
                x_k = x_n if lam == lambdas[0] and np.allclose(tp_k, tp_n) else _assemble_ar_matrix(sub_df, sub_x, tp_k)
                pred_state = np.clip(tp_k + mdl_noisy.predict(x_k), 30.0, 115.0)
                p_k = (1.0 - lam) * pred_state + lam * d_step
            pred_kalman[lam][ridx] = p_k
            state_kal[lam][pos] = p_k

    valid_eval = np.isfinite(sep_true_in) & np.isfinite(sep_direct_in)
    cont_mask = np.isin(sep_hid_arr, list(continuous_set)) & valid_eval

    method_arrays = {
        "teacher_forced_oracle": pred_teacher,
        "ar_gbdt_clean": pred_ar_clean,
        "ar_gbdt_noisy": pred_ar_noisy,
        "rc_linear_ode": pred_rc_ode,
        "direct_p1": sep_direct_in,
        **{f"kalman_{lam:.2f}": pred_kalman[lam] for lam in lambdas},
    }

    overall_all200 = {
        k: round(float(np.abs(sep_true_in[valid_eval] - arr[valid_eval]).mean()), 5)
        for k, arr in method_arrays.items()
    }
    overall_cont178 = {
        k: round(float(np.abs(sep_true_in[cont_mask] - arr[cont_mask]).mean()), 5)
        for k, arr in method_arrays.items()
    }

    best_lam = min(lambdas, key=lambda l: overall_all200[f"kalman_{l:.2f}"])

    # Forecast Horizon buckets on continuous 178 cohort (steps from Aug 31 23:30)
    horizon_buckets = [
        ("0.5h (第1步)", 0, 0),
        ("1–2h (2–4步)", 1, 3),
        ("2.5–6h (5–12步)", 4, 11),
        ("6.5–12h (13–24步)", 12, 23),
        ("12.5–24h (25–48步)", 24, 47),
        ("Day 2–3", 48, 143),
        ("Day 4–7", 144, 335),
        ("Day 8–15", 336, 719),
        ("Day 16–30", 720, 1439),
    ]
    horizon_table = []
    for lbl, s0, s1 in horizon_buckets:
        hm = cont_mask & (step_idx_of_row >= s0) & (step_idx_of_row <= s1)
        row = {"bucket": lbl, "n": int(hm.sum()), "step_min": s0 + 1, "step_max": s1 + 1}
        for mk in ["teacher_forced_oracle", "ar_gbdt_clean", "ar_gbdt_noisy", "rc_linear_ode", "direct_p1", f"kalman_{best_lam:.2f}"]:
            row[mk] = round(float(np.abs(sep_true_in[hm] - method_arrays[mk][hm]).mean()), 5)
        horizon_table.append(row)

    # Lambda curve across Day 1 (0..47) vs All 30 days
    day1_mask = cont_mask & (step_idx_of_row <= 47)
    lambda_sweep = []
    for lam in lambdas:
        k_key = f"kalman_{lam:.2f}"
        lambda_sweep.append(
            {
                "lambda": lam,
                "mae_all200_30d": overall_all200[k_key],
                "mae_cont178_30d": overall_cont178[k_key],
                "mae_day1": round(float(np.abs(sep_true_in[day1_mask] - pred_kalman[lam][day1_mask]).mean()), 5),
                "mae_first_4h": round(
                    float(
                        np.abs(
                            sep_true_in[cont_mask & (step_idx_of_row <= 7)]
                            - pred_kalman[lam][cont_mask & (step_idx_of_row <= 7)]
                        ).mean()
                    ),
                    5,
                ),
            }
        )

    # Save 2 illustrative 5-day household rollout traces for plotting
    best_kal_arr = pred_kalman[best_lam]
    hh_clean_err = {}
    for h in continuous_hhs:
        mh = cont_mask & (sep_hid_arr == h) & (step_idx_of_row < 240)
        if mh.sum() >= 200:
            hh_clean_err[h] = {
                "ar_mae": float(np.abs(sep_true_in[mh] - pred_ar_clean[mh]).mean()),
                "kal_mae": float(np.abs(sep_true_in[mh] - best_kal_arr[mh]).mean()),
                "dir_mae": float(np.abs(sep_true_in[mh] - sep_direct_in[mh]).mean()),
                "gap_day1": float(np.abs(sep_true_in[cont_mask & (sep_hid_arr == h) & (step_idx_of_row < 24)] - sep_direct_in[cont_mask & (sep_hid_arr == h) & (step_idx_of_row < 24)]).mean()),
            }
    # Pick one HH with large Day-1 gap fixed by Kalman, and one HH where naive open-loop AR drifts badly
    hh_drift = max(hh_clean_err.keys(), key=lambda h: hh_clean_err[h]["ar_mae"] - hh_clean_err[h]["kal_mae"])
    hh_gain = max(hh_clean_err.keys(), key=lambda h: hh_clean_err[h]["dir_mae"] - hh_clean_err[h]["kal_mae"])

    traces = {}
    for role, hid in [("drift_hh", hh_drift), ("kalman_gain_hh", hh_gain)]:
        mh = (sep_hid_arr == hid) & (step_idx_of_row < 240)
        traces[role] = np.array([hid], dtype=np.int32)
        traces[f"{role}_hours"] = (step_idx_of_row[mh] + 1) * 0.5
        traces[f"{role}_true"] = sep_true_in[mh]
        traces[f"{role}_direct"] = sep_direct_in[mh]
        traces[f"{role}_ar_clean"] = pred_ar_clean[mh]
        traces[f"{role}_kalman"] = best_kal_arr[mh]
    np.savez(out_dir / "ar_rollout_traces.npz", **traces)

    print(
        f"[Pillar 3] Done in {time.time() - t0:.1f}s | all200={overall_all200} | best_lam={best_lam}",
        flush=True,
    )
    return {
        "n_sep_valid": int(valid_eval.sum()),
        "n_continuous_hh": int(len(continuous_hhs)),
        "n_continuous_rows": int(cont_mask.sum()),
        "best_lambda": float(best_lam),
        "overall_all200": overall_all200,
        "overall_cont178": overall_cont178,
        "horizon_table": horizon_table,
        "lambda_sweep": lambda_sweep,
        "trace_hhs": {"drift_hh": int(hh_drift), "kalman_gain_hh": int(hh_gain)},
    }


# ---------------------------------------------------------------------------
# Visualizations (Figures 11 - 14)
# ---------------------------------------------------------------------------
def plot_11_temporal_and_rc(p1_stats: dict, fig_dir: Path) -> None:
    """Figure 11: ACF, Lead-Lag Causality, Building RC ODE, and P1 Residual ACF."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4))
    fig.subplots_adjust(hspace=0.36, wspace=0.25)

    # (A) Target Autocorrelation Curves (0.5h to 48h)
    ax = axes[0, 0]
    for tgt in TARGETS:
        rows = p1_stats["acf_curves"][tgt]
        hrs = [r["hours"] for r in rows]
        acfs = [r["acf"] for r in rows]
        ax.plot(hrs, acfs, marker="o", linewidth=2.0, label=f"{TARGET_LABELS[tgt]} (0.5h={acfs[0]:.3f})", color=TARGET_COLORS[tgt])
    ax.axvline(24, color="#7f8c8d", linestyle=":", linewidth=1.1)
    ax.text(24.8, 0.96, "24h 日週期峰", fontsize=8.0, color="#555555")
    ax.set_xticks([0.5, 4, 12, 24, 36, 48])
    ax.set_ylim(0.05, 1.08)
    ax.set_xlabel("時間落後間隔（小時）")
    ax.set_ylabel("自相關係數 ACF")
    ax.set_title("(A) 四大目標自相關衰減：室溫高度平滑 (lag1=0.988) vs 耗能脈衝突變", loc="left")
    ax.legend(loc="lower left", framealpha=0.92)

    # (B) Asymmetric Lead-Lag Cross-Correlation Curves (-3h to +3h)
    ax = axes[0, 1]
    curve_specs = [
        ("cool_to_fan", "cool(t+k) ↔ fan(t)（即時 k=0 同步）", "#9b59b6", "o", "-"),
        ("in_coolgap_to_cool", "(Tin - CoolSP)(t+k) ↔ cool(t)（先偏離再製冷）", "#1abc9c", "s", "-"),
        ("in_heatgap_to_heat", "(HeatSP - Tin)(t+k) ↔ heat(t)（先偏離再製熱）", "#e67e22", "^", "-"),
        ("heat_to_fan", "heat(t+k) ↔ fan(t)（暖氣即時耦合）", "#c0392b", "d", "--"),
    ]
    for key, lbl, col, mk, ls in curve_specs:
        rows = p1_stats["lead_lag_curves"][key]
        hrs = [r["hours"] for r in rows]
        cs = [r["corr"] for r in rows]
        ax.plot(hrs, cs, marker=mk, linestyle=ls, linewidth=1.9, color=col, label=lbl)
    ax.axvline(0.0, color="#2c3e50", linestyle="--", linewidth=1.1)
    ax.text(-2.9, 0.77, "← X 領先 Y (k<0)", fontsize=8.2, fontweight="bold", color="#2c3e50")
    ax.text(0.25, 0.77, "X 落後於 Y (k>0) →", fontsize=8.2, fontweight="bold", color="#2c3e50")
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-0.05, 0.86)
    ax.set_xlabel("領先／落後位移 k（小時，X(t+k) vs Y(t)）")
    ax.set_ylabel("Pearson 相關係數")
    ax.set_title("(B) 領先–落後因果檢驗：室溫先偏離設定才觸發冷暖；風扇即時跟隨冷暖", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=7.6, framealpha=0.92)

    # (C) Building Thermal RC ODE Sign Verification & Tau Distribution
    ax = axes[1, 0]
    q_rc = p1_stats["rc_hh_quantiles"]
    g_rc = p1_stats["rc_global_t"]
    names = ["室外導熱\na_out (正向)", "冷氣降溫\na_cool (負向)", "暖氣升溫\na_heat (正向)", "風扇項\na_fan (近零)"]
    keys = ["a_out", "a_cool", "a_heat", "a_fan"]
    meds = [q_rc[k]["p50"] * 100.0 for k in keys]
    p25s = [q_rc[k]["p25"] * 100.0 for k in keys]
    p75s = [q_rc[k]["p75"] * 100.0 for k in keys]
    yerr_lo = [m - lo for m, lo in zip(meds, p25s)]
    yerr_hi = [hi - m for m, hi in zip(meds, p75s)]
    colors_rc = ["#3498db", "#1abc9c", "#e67e22", "#95a5a6"]
    bars = ax.bar(names, meds, yerr=[yerr_lo, yerr_hi], capsize=5, color=colors_rc, width=0.52, edgecolor="#2c3e50")
    ax.axhline(0.0, color="#111111", linewidth=1.0)
    for b, m, lo, hi, k in zip(bars, meds, p25s, p75s, keys):
        pos_y = hi + 0.18 if m >= 0 else lo - 0.35
        ax.text(
            b.get_x() + b.get_width() / 2,
            pos_y,
            f"中位 {m/100:+.4f}\n(+比例 {100*q_rc[k]['frac_positive']:.0f}%)",
            ha="center",
            va="bottom" if m >= 0 else "top",
            fontsize=7.8,
            fontweight="bold",
        )
    ax.set_ylim(min(p25s) - 1.5, max(p75s) + 3.2)
    ax.set_ylabel("RC 物理係數 (10^-2 °F / 單位分鐘)")
    ax.set_title(
        f"(C) 200 戶物理熱力 RC 方程式符號全對（全局 dT OLS MAE={g_rc['mae_ols']:.3f}°F）",
        loc="left",
    )
    ax.text(
        0.03,
        0.96,
        f"建物熱慣性時間常數 τ = 0.5h / a_out\nP25={q_rc['tau_hours']['p25']:.1f}h | 中位={q_rc['tau_hours']['p50']:.1f}h | P75={q_rc['tau_hours']['p75']:.1f}h",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eaf2f8", "edgecolor": "#3498db"},
    )

    # (D) P1 Residual ACF on View A vs Step Volatility |dy| vs |dp|
    ax = axes[1, 1]
    res_va = p1_stats["p1_residual_diagnostics"]["view_a"]
    res_vc = p1_stats["p1_residual_diagnostics"]["view_c"]
    lags_res = ["1", "2", "4", "8", "24", "48"]
    hrs_res = [0.5, 1, 2, 4, 12, 24]
    for tgt in TARGETS:
        vals = [res_va[tgt]["res_acf"][k] for k in lags_res]
        ax.plot(
            hrs_res,
            vals,
            marker="o",
            linewidth=1.9,
            color=TARGET_COLORS[tgt],
            label=f"VA {TARGET_SHORT[tgt]} (lag1={vals[0]:.2f}, sm3 {res_va[tgt]['mae_raw']:.3f}→{res_va[tgt]['mae_sm3']:.3f})",
        )
    ax.plot(
        hrs_res,
        [res_vc["indoor_temperature"]["res_acf"][k] for k in lags_res],
        marker="^",
        linestyle="--",
        linewidth=1.7,
        color="#1f618d",
        label=f"VC 室溫 (lag1={res_vc['indoor_temperature']['res_acf']['1']:.2f}, sm3 {res_vc['indoor_temperature']['mae_raw']:.3f}→{res_vc['indoor_temperature']['mae_sm3']:.3f})",
    )
    ax.set_xticks([0.5, 2, 4, 12, 24])
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("殘差落後時間（小時）")
    ax.set_ylabel("P1 模型殘差自相關 Res-ACF")
    ax.set_title("(D) P1 殘差時間自相關：室溫高達 0.88–0.94（缺初始/慢偏壓），耗能僅 0.29–0.49", loc="left")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.suptitle("時間序列本質與熱力學動力學：四大目標的自相關、領先落後與 RC 方程式實證", y=0.98)
    _save_fig(fig, fig_dir, "11_temporal_acf_and_thermal_rc_dynamics.png")


def plot_12_dependency_matrix(p2_stats: dict, fig_dir: Path) -> None:
    """Figure 12: 4x4 Directed Dependency Matrix (Oracle vs Real OOF on View A & View C)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4))
    fig.subplots_adjust(hspace=0.34, wspace=0.25)

    panels = [
        (axes[0, 0], "view_a", "oracle_matrix", "(A) View A (Q1) 上界 Oracle：加入「真實 A」對 B 的改善"),
        (axes[0, 1], "view_a", "oof_matrix", "(B) View A (Q1) 實戰無洩漏：加入「OOF s1_A」對 B 的改善"),
        (axes[1, 0], "view_c", "oracle_matrix", "(C) View C (9月) 上界 Oracle：加入「真實 A」對 B 的改善"),
        (axes[1, 1], "view_c", "oof_matrix", "(D) View C (9月) 實戰無洩漏：加入「OOF s1_A」對 B 的改善"),
    ]
    labels = [TARGET_SHORT[t] for t in TARGETS]

    for ax, v_key, m_key, title in panels:
        base = p2_stats[v_key]["base"]
        mat_pct = np.full((4, 4), np.nan)
        mat_delta = np.full((4, 4), np.nan)
        mat_mae = np.full((4, 4), np.nan)
        for i, src in enumerate(TARGETS):
            for j, tgt in enumerate(TARGETS):
                if i == j:
                    mat_mae[i, j] = base[tgt]["mae"]
                else:
                    rec = p2_stats[v_key][m_key][f"{src}->{tgt}"]
                    mat_delta[i, j] = rec["delta"]
                    mat_mae[i, j] = rec["mae"]
                    mat_pct[i, j] = 100.0 * rec["delta"] / max(1e-6, base[tgt]["mae"])

        masked = np.ma.masked_invalid(mat_pct)
        cmap = plt.cm.RdBu_r.copy()  # Negative (improvement) = blue/teal, Positive (harm) = red
        cmap.set_bad(color="#ecf0f1")
        vlim = 45.0 if "oracle" in m_key else 12.0
        im = ax.imshow(masked, cmap=cmap, vmin=-vlim, vmax=vlim, aspect="auto")
        fig.colorbar(im, ax=ax, label="MAE 相對變化 (%)", shrink=0.88)

        for i in range(4):
            for j in range(4):
                if i == j:
                    ax.text(j, i, f"基準\n{mat_mae[i, j]:.3f}", ha="center", va="center", color="#2c3e50", fontsize=8.3, fontweight="bold")
                else:
                    pct = mat_pct[i, j]
                    dlt = mat_delta[i, j]
                    txt_col = "white" if abs(pct) > vlim * 0.55 else "#111111"
                    ax.text(
                        j,
                        i,
                        f"{pct:+.1f}%\n({dlt:+.3f})",
                        ha="center",
                        va="center",
                        color=txt_col,
                        fontsize=8.2,
                        fontweight="bold",
                    )

        ax.set_xticks(np.arange(4))
        ax.set_yticks(np.arange(4))
        ax.set_xticklabels([f"目標 B:\n{l}" for l in labels])
        ax.set_yticklabels([f"來源 A:\n{l}" for l in labels])
        ax.set_title(title, loc="left")

    fig.suptitle("四大目標「4×4 有向依賴矩陣 (A → B)」：理論耦合上界 (Oracle) vs 實戰無洩漏 (OOF s1)", y=0.98)
    _save_fig(fig, fig_dir, "12_pairwise_directed_dependency_matrix.png")


def plot_13_ar_and_kalman(p2_stats: dict, p3_stats: dict, out_dir: Path, fig_dir: Path) -> None:
    """Figure 13: AR Rollout Horizon, Kalman Lambda Sweep, 5-Day Traces, and Inst vs Temp Coupling."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4))
    fig.subplots_adjust(hspace=0.36, wspace=0.25)

    # (A) Horizon MAE curve (0.5h -> Day 16-30) on Continuous 178 Sep households
    ax = axes[0, 0]
    ht = p3_stats["horizon_table"]
    best_lam = p3_stats["best_lambda"]
    b_lbls = [r["bucket"].split(" (")[0] for r in ht]
    x = np.arange(len(b_lbls))
    series = [
        ("teacher_forced_oracle", "Teacher-Forced 單步上界 (真實 T[t-1])", "#16a085", "-.", "o"),
        ("ar_gbdt_clean", "純遞迴 AR-GBDT (潔淨訓練，開環滾動)", "#e74c3c", "-", "s"),
        ("ar_gbdt_noisy", "純遞迴 AR-GBDT (加噪訓練，抗漂移)", "#e67e22", "--", "^"),
        ("rc_linear_ode", "純物理 RC ODE (線性開環滾動)", "#9b59b6", ":", "d"),
        ("direct_p1", "直接預測 Direct P1（完全不看前步）", "#34495e", "-", "P"),
        (f"kalman_{best_lam:.2f}", f"Kalman 狀態空間融合 (λ={best_lam:.2f})", "#2980b9", "-", "*"),
    ]
    max_y = 0.0
    for key, lbl, col, ls, mk in series:
        ys = [r[key] for r in ht]
        max_y = max(max_y, max(ys))
        lw = 2.4 if ("kalman" in key or "direct" in key) else 1.7
        ax.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5.5)
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbls, rotation=22, ha="right", fontsize=8.0)
    ax.set_ylim(0, min(max_y * 1.18, 4.5))
    ax.set_ylabel("9 月連續 178 戶 室溫 MAE (°F)")
    o_c = p3_stats["overall_cont178"]
    ax.set_title(
        f"(A) 預測步長誤差演化：AR 第1步 {ht[0]['ar_gbdt_noisy']:.3f}°F，但長期漂移 ({o_c['ar_gbdt_clean']:.2f} vs Direct {o_c['direct_p1']:.3f})",
        loc="left",
    )
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # (B) Kalman Anchor lambda sweep (All 200 30d MAE vs Day 1 MAE)
    ax = axes[0, 1]
    sw = p3_stats["lambda_sweep"]
    lams = [r["lambda"] for r in sw]
    mae_30 = [r["mae_all200_30d"] for r in sw]
    mae_d1 = [r["mae_day1"] for r in sw]
    mae_4h = [r["mae_first_4h"] for r in sw]
    ax.plot(lams, mae_30, marker="o", linewidth=2.2, color="#2980b9", label="30 天全期 MAE (200 戶)")
    ax.plot(lams, mae_d1, marker="s", linewidth=2.0, color="#1abc9c", label="第 1 天 MAE (48 步，178 戶)")
    ax.plot(lams, mae_4h, marker="^", linewidth=1.8, linestyle="--", color="#e67e22", label="前 4 小時 MAE (8 步)")
    ax.axhline(p3_stats["overall_all200"]["direct_p1"], color="#34495e", linestyle=":", linewidth=1.4, label=f"Direct P1 基準 ({p3_stats['overall_all200']['direct_p1']:.4f})")
    best_idx = int(np.argmin(mae_30))
    ax.scatter([lams[best_idx]], [mae_30[best_idx]], s=110, color="#c0392b", zorder=5)
    ax.annotate(
        f"最佳 30d λ={lams[best_idx]:.2f}\n({mae_30[best_idx]:.4f})",
        xy=(lams[best_idx], mae_30[best_idx]),
        xytext=(min(0.85, lams[best_idx] + 0.14), mae_30[best_idx] - 0.08),
        fontsize=8.2,
        fontweight="bold",
        color="#c0392b",
        arrowprops={"arrowstyle": "->", "color": "#c0392b"},
    )
    ax.set_xlabel("Anchor 回拉權重 λ（0=純開環 AR 滾動，1=純 Direct P1）")
    ax.set_ylabel("9 月 室溫 MAE (°F)")
    ax.set_title(f"(B) Kalman Anchor 權重掃描：前 4h 可壓至 {min(mae_4h):.3f}°F，30 天需 λ={best_lam:.2f} 鎖定長期均值", loc="left")
    ax.legend(loc="lower right", framealpha=0.92)

    # (C) 5-Day Representative Rollout Traces
    ax = axes[1, 0]
    tr = np.load(out_dir / "ar_rollout_traces.npz")
    hh_d = int(tr["drift_hh"][0])
    hh_g = int(tr["kalman_gain_hh"][0])
    hrs_d = tr["drift_hh_hours"]
    ax.plot(hrs_d, tr["drift_hh_true"], color="#111111", linewidth=2.0, label=f"HH {hh_d} 真實室溫")
    ax.plot(hrs_d, tr["drift_hh_direct"], color="#34495e", linestyle="--", linewidth=1.5, label=f"HH {hh_d} Direct P1")
    ax.plot(hrs_d, tr["drift_hh_ar_clean"], color="#e74c3c", linewidth=1.6, alpha=0.88, label=f"HH {hh_d} 純 AR 滾動（累積漂移）")
    ax.plot(hrs_d, tr["drift_hh_kalman"], color="#2980b9", linewidth=1.8, label=f"HH {hh_d} Kalman 融合 (穩定貼合)")
    if hh_g != hh_d:
        ax.set_title(f"(C) 前 5 日實際滾動軌跡對比（示範戶 HH {hh_d}；Day-1 優勢戶 HH {hh_g} 見報告）", loc="left")
    else:
        ax.set_title(f"(C) 前 5 日實際滾動軌跡對比（HH {hh_d}：純 AR 累積偏離 vs Kalman Anchor 修正）", loc="left")
    y_min = min(tr["drift_hh_true"].min(), tr["drift_hh_ar_clean"].min(), tr["drift_hh_direct"].min())
    y_max = max(tr["drift_hh_true"].max(), tr["drift_hh_ar_clean"].max(), tr["drift_hh_direct"].max())
    ax.set_ylim(y_min - 1.0, y_max + max(2.2, 0.28 * (y_max - y_min)))
    ax.set_xlabel("從 2017-08-31 23:30 起始之預測小時數（0–120 小時＝5 天）")
    ax.set_ylabel("室內溫度 (°F)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.92)

    # (D) Instantaneous-Only vs Temporal Trajectory across 6 Primary Physical Edges
    ax = axes[1, 1]
    edge_lbls = [f"{TARGET_SHORT[s]}→{TARGET_SHORT[t]}" for s, t in PRIMARY_EDGES]
    x = np.arange(len(edge_lbls))
    bw = 0.20
    # Relative % ΔMAE over Base
    def _rel(v_key: str, m_key: str) -> list[float]:
        b = p2_stats[v_key]["base"]
        m = p2_stats[v_key][m_key]
        return [100.0 * m[f"{s}->{t}"]["delta"] / max(1e-6, b[t]["mae"]) for s, t in PRIMARY_EDGES]

    va_inst = _rel("view_a", "oof_inst_matrix")
    va_full = _rel("view_a", "oof_matrix")
    vc_inst = _rel("view_c", "oof_inst_matrix")
    vc_full = _rel("view_c", "oof_matrix")
    series_d = [
        ("VA 僅當步 (Inst)", va_inst, "#85c1e9"),
        ("VA 含時序 (Inst+Temp)", va_full, "#2471a3"),
        ("VC 僅當步 (Inst)", vc_inst, "#f5cba7"),
        ("VC 含時序 (Inst+Temp)", vc_full, "#d35400"),
    ]
    all_v = va_inst + va_full + vc_inst + vc_full
    for i_s, (slbl, svals, scol) in enumerate(series_d):
        bars = ax.bar(x + (i_s - 1.5) * bw, svals, width=bw, color=scol, label=slbl)
        for bar, v in zip(bars, svals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v - 0.3 if v < 0 else v + 0.3,
                f"{v:+.1f}%",
                ha="center",
                va="top" if v < 0 else "bottom",
                fontsize=6.8,
                rotation=90,
            )
    ax.axhline(0.0, color="#111111", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(edge_lbls, fontsize=8.4)
    ax.set_ylim(min(all_v) - 4.0, max(all_v) + 4.8)
    ax.set_ylabel("MAE 相對獨立基準變化 (%)（負值＝更好）")
    ax.set_title("(D) 跨目標「純當步 vs 前後時序軌跡 (lag1/lead1/roll)」增益比較", loc="left")
    ax.legend(loc="upper right", ncol=2, fontsize=7.5, framealpha=0.92)

    fig.suptitle("時序「前一步殘差滾動」實測檢驗 & 跨目標軌跡對六條核心物理邊的邊際貢獻", y=0.98)
    _save_fig(fig, fig_dir, "13_ar_residual_rollout_and_kalman_horizon.png")


def plot_14_dag_and_roadmap(p2_stats: dict, fig_dir: Path) -> None:
    """Figure 14: 4 Multi-Target DAG Architecture Comparison + Ordered Optimization Blueprint."""
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.20)

    # (A) Multi-target DAG Comparison (View A & View C Normalized Weighted MAE Change)
    ax = axes[0]
    dags = [
        ("independent", "獨立預測\n(Base v2)"),
        ("dag_a_temp_first", "DAG-A 室溫優先\n(Tin→冷暖→風)"),
        ("dag_a_temp_first_chained", "DAG-A 串接冷暖版\n(真實二段進風)"),
        ("dag_b_energy_first", "DAG-B 冷暖優先\n(冷暖→Tin→風)"),
        ("dag_c_parallel_all3", "DAG-C 全互補\n(P1 三對一並聯)"),
    ]
    va_sum = p2_stats["view_a"]["dag_summary"]
    vc_sum = p2_stats["view_c"]["dag_summary"]
    va_vals = [va_sum[k]["weighted_mae"] for k, _ in dags]
    vc_vals = [vc_sum[k]["weighted_mae"] for k, _ in dags]

    x = np.arange(len(dags))
    bw = 0.34
    b1 = ax.bar(x - bw / 2, va_vals, width=bw, color="#2980b9", label="View A (Q1 跨戶 66戶)")
    b2 = ax.bar(x + bw / 2, vc_vals, width=bw, color="#e67e22", label="View C (9月 跨時 200戶)")
    base_va, base_vc = va_vals[0], vc_vals[0]
    for b, v, ref in zip(b1, va_vals, [base_va] * len(dags)):
        dlt = v - ref
        s_dlt = "" if abs(dlt) < 1e-6 else f"\n({dlt:+.4f})"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}{s_dlt}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b4f72")
    for b, v, ref in zip(b2, vc_vals, [base_vc] * len(dags)):
        dlt = v - ref
        s_dlt = "" if abs(dlt) < 1e-6 else f"\n({dlt:+.4f})"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}{s_dlt}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#935116")

    best_va_k = min((k for k, _ in dags), key=lambda k: va_sum[k]["weighted_mae"])
    best_vc_k = min((k for k, _ in dags), key=lambda k: vc_sum[k]["weighted_mae"])
    dag_short = {
        "independent": "獨立基準",
        "dag_a_temp_first": "DAG-A",
        "dag_a_temp_first_chained": "DAG-A 串接版",
        "dag_b_energy_first": "DAG-B",
        "dag_c_parallel_all3": "DAG-C 並聯",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in dags], fontsize=8.0)
    ax.set_ylim(min(va_vals) * 0.85, max(vc_vals) * 1.15)
    ax.set_ylabel("固定樹數 Weighted MAE")
    ax.set_title(
        f"(A) 四大架構評比：{dag_short[best_va_k]} 雙視角全勝 (VA {va_sum[best_va_k]['weighted_mae']:.3f} / VC {vc_sum[best_vc_k]['weighted_mae']:.3f})",
        loc="left",
    )
    ax.legend(loc="upper right", framealpha=0.92)

    # (B) Ordered Sequential Optimization Architecture Blueprint
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(B) 定論：分層依賴與時序混合最佳化順序 (Stage 1 → Stage 4)", loc="left")

    def _box(xy, w, h, title_t, body_t, fc, ec):
        rect = mpatches.FancyBboxPatch(
            xy, w, h, boxstyle="round,pad=0.18,rounding_size=0.22", facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(xy[0] + w / 2, xy[1] + h - 0.34, title_t, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#111111")
        ax.text(xy[0] + w / 2, xy[1] + h / 2 - 0.18, body_t, ha="center", va="center", fontsize=7.9, color="#222222", linespacing=1.35)

    _box(
        (0.4, 7.6),
        9.2,
        1.75,
        "第 1 層 (Stage 1)：零洩漏外生基準＋低溫外推模型 (P2 優先主攻)",
        "只吃外生氣象/排程/住戶畫像 → 獨立產出 OOF: s1_indoor, s1_cool, s1_heat, s1_fan\n針對室內溫補強：在 Test 前 48h 用「Kalman Anchor (λ≈0.5) + T_last」銜接連續初始條件",
        "#eaf2f8",
        "#2980b9",
    )
    _box(
        (0.4, 5.05),
        4.3,
        1.85,
        "第 2 層-A：cooling / heating_energy",
        "核心輸入：外生 + s1_indoor (溫差軌跡)\nP2 重點：冷尾密度比權重 + linear_tree / CNN\n+ 零膨脹 Hurdle 門檻 P(y>0) 壓低誤報",
        "#e8f8f5",
        "#16a085",
    )
    _box(
        (5.3, 5.05),
        4.3,
        1.85,
        "第 2 層-B：indoor_temperature (0.4)",
        "核心輸入：外生 + s1_cool / s1_heat（不含高噪 fan）\n（實測 0.9247 優於全塞三目標之 0.9305）\n+ 無洩漏 Q2-Q3 住戶設定偏移先驗",
        "#fef9e7",
        "#d4ac0d",
    )
    _box(
        (0.4, 2.55),
        9.2,
        1.8,
        "第 3 層 (Stage 3)：fan_energy 最終物理耦合＋殘差模型",
        "上游先確定並優化後，再拿 (hat_indoor, hat_cool, hat_heat) + 過去住戶指紋 (base_sched, c_ov, h_zero)\n計算確定物理預測 fan_phys_hat 餵入模型，只學「鍋爐 fan=0 / HH105 / 小冷氣濾波」殘差",
        "#f5eef8",
        "#8e44ad",
    )
    _box(
        (0.4, 0.35),
        9.2,
        1.55,
        "第 4 層 (Stage 4)：跨家族整合 (P3) ＋ P4 134 無 Q1 戶冬季校準 ＋ OOF 後處理",
        "LightGBM + CatBoost + XGBoost + 時序 NN → 確認 OOF 門檻歸零 (tau) + fan<=30 截斷",
        "#fdedec",
        "#c0392b",
    )

    arrow_kw = {"arrowstyle": "->", "color": "#2c3e50", "lw": 1.7, "mutation_scale": 13}
    ax.annotate("", xy=(2.55, 6.95), xytext=(2.55, 7.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.45, 6.95), xytext=(7.45, 7.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(2.55, 4.42), xytext=(2.55, 5.00), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.45, 4.42), xytext=(7.45, 5.00), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.00, 1.98), xytext=(5.00, 2.50), arrowprops=arrow_kw)

    fig.suptitle("多目標循序最佳化架構評測與建議執行順序 (DAG-A/B/C vs 分層流水線)", y=0.98)
    _save_fig(fig, fig_dir, "14_sequential_chain_comparison_and_dag.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["compute", "plot", "all"], default="all")
    parser.add_argument("--p1-work-dir", type=Path, default=DEFAULT_P1_DIR)
    parser.add_argument("--diag-dir", type=Path, default=DEFAULT_DIAG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--n-jobs", type=int, default=72)
    args = parser.parse_args()

    setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "dep_summary.json"
    summary: dict = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    if args.mode in ("compute", "all"):
        print("Loading train.csv, test.csv, and v2_nodoy exogenous features...", flush=True)
        train = pd.read_csv(ROOT / "data/raw/train.csv")
        test = pd.read_csv(ROOT / "data/raw/test.csv")
        combined = pd.concat([train, test], ignore_index=True)
        x_comb, base_cols = build_v2_nodoy_features(combined)
        x_base = x_comb.loc[train.index, base_cols]

        if "pillar1" not in summary:
            summary["pillar1"] = compute_pillar1_temporal_dynamics(train, args.diag_dir)
            _atomic_write_json(summary_path, summary)

        if "pillar3" not in summary:
            summary["pillar3"] = compute_pillar3_ar_rollout(
                train, x_base, args.p1_work_dir, args.diag_dir, args.out_dir, n_jobs=args.n_jobs
            )
            _atomic_write_json(summary_path, summary)

        compute_pillar2_matrix_and_dags(
            train,
            test,
            x_base,
            args.p1_work_dir,
            summary,
            summary_path,
            n_jobs=args.n_jobs,
        )
        print(f"All compute pillars saved to {summary_path}", flush=True)

    if args.mode in ("plot", "all"):
        summary = json.loads(summary_path.read_text())
        plot_11_temporal_and_rc(summary["pillar1"], args.fig_dir)
        plot_12_dependency_matrix(summary["pillar2"], args.fig_dir)
        plot_13_ar_and_kalman(summary["pillar2"], summary["pillar3"], args.out_dir, args.fig_dir)
        plot_14_dag_and_roadmap(summary["pillar2"], args.fig_dir)


if __name__ == "__main__":
    main()
