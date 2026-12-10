"""Adversarial validation: how does Test Q4 differ from train, and does a test-like weighting
of the existing OOF rank submissions closer to the public LB? (2026-12-10)

Classifier: LightGBM binary, label 1 = test row, 0 = train row. Features use only columns present
in both files. Excluded on purpose: timestamp / day-of-year / month (they separate train and
test trivially) and household_id (train rows per household differ, so the id would encode row
counts instead of conditions). CV: 5-fold GroupKFold by household_id, so the classifier has to
generalise to unseen households.

Feature sets
  all      : weather + setpoint/schedule behaviour + hour of day
  noweather: setpoint/schedule behaviour + hour of day (what differs beyond climate)
  weather  : weather only

Weights for train rows: w = p/(1-p) * n_train/n_test, clipped to [0.01, 20] (density-ratio
estimate of p_test(x)/p_train(x)).

Run:
  OMP_NUM_THREADS=32 taskset -c 0-31 .venv/bin/python src/adversarial_validation.py --n-jobs 32
Outputs: results/adversarial_validation/{summary.json, train_weights.npz, importance_*.csv}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/adversarial_validation"
T = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
W = np.array([0.4, 0.2, 0.2, 0.2])

WEATHER = ["out", "hum", "out_d1", "out_d4", "out_r24_mean", "out_r24_min", "out_r24_max", "out_r168_mean",
           "hum_r24_mean", "out_minus_hsp", "out_minus_csp"]
BEHAV = ["hsp", "csp", "deadband", "hsp_d1", "csp_d1", "hsp_r24_mean", "csp_r24_mean", "hsp_r24_std",
         "csp_r24_std", "hsp_frac", "sched", "sched_change", "hour_utc"]


def build_features() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    tr = pd.read_csv(ROOT / "data/raw/train.csv")
    te = pd.read_csv(ROOT / "data/raw/test.csv")
    tr["is_test"] = 0
    te["is_test"] = 1
    df = pd.concat([tr, te], ignore_index=True)
    df["ts"] = pd.to_datetime(df["timestamp"])
    df["row"] = np.arange(len(df))
    df = df.sort_values(["household_id", "ts"]).reset_index(drop=True)
    g = df.groupby("household_id", sort=False)
    f = pd.DataFrame(index=df.index)
    f["out"] = df["Outdoor_Temperature"]
    f["hum"] = df["Outdoor_Humidity"]
    f["hsp"] = df["Indoor_HeatSetpoint"]
    f["csp"] = df["Indoor_CoolSetpoint"]
    f["deadband"] = f["csp"] - f["hsp"]
    f["out_d1"] = g["Outdoor_Temperature"].diff(1)
    f["out_d4"] = g["Outdoor_Temperature"].diff(4)
    f["hsp_d1"] = g["Indoor_HeatSetpoint"].diff(1)
    f["csp_d1"] = g["Indoor_CoolSetpoint"].diff(1)
    for col, src in [("out", "Outdoor_Temperature"), ("hum", "Outdoor_Humidity"), ("hsp", "Indoor_HeatSetpoint"),
                     ("csp", "Indoor_CoolSetpoint")]:
        r = g[src].rolling(48, min_periods=1)
        f[f"{col}_r24_mean"] = r.mean().reset_index(level=0, drop=True)
        if col == "out":
            f["out_r24_min"] = r.min().reset_index(level=0, drop=True)
            f["out_r24_max"] = r.max().reset_index(level=0, drop=True)
            f["out_r168_mean"] = g[src].rolling(336, min_periods=1).mean().reset_index(level=0, drop=True)
        if col in ("hsp", "csp"):
            f[f"{col}_r24_std"] = r.std().reset_index(level=0, drop=True)
    f["out_minus_hsp"] = f["out"] - f["hsp"]
    f["out_minus_csp"] = f["out"] - f["csp"]
    f["hsp_frac"] = (f["hsp"] % 1 != 0).astype(np.float32)
    f["sched"] = df["Schedule"].fillna("NA").where(df["Schedule"].fillna("NA").isin(["Home", "Sleep", "Away", "NA"]), "custom").astype("category")
    f["sched_change"] = (df["Schedule"] != g["Schedule"].shift(1)).astype(np.float32)
    f["hour_utc"] = df["ts"].dt.hour + df["ts"].dt.minute / 60.0
    # undo the sort so rows align with [train; test] order
    order = df["row"].to_numpy()
    f = f.iloc[np.argsort(order)].reset_index(drop=True)
    meta = df.iloc[np.argsort(order)][["household_id", "is_test", "ts"]].reset_index(drop=True)
    for c in f.columns:
        if c != "sched":
            f[c] = f[c].astype(np.float32)
    return f, meta["is_test"].to_numpy(), meta["household_id"].to_numpy(), meta


def run_av(f: pd.DataFrame, y: np.ndarray, groups: np.ndarray, cols: list[str], n_jobs: int, name: str):
    oof = np.zeros(len(y))
    imps = []
    for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(f, y, groups)):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200,
                               subsample=0.5, subsample_freq=1, colsample_bytree=0.8, n_jobs=n_jobs,
                               verbose=-1, random_state=k)
        m.fit(f.loc[a, cols], y[a])
        oof[b] = m.predict_proba(f.loc[b, cols])[:, 1]
        imps.append(pd.Series(m.booster_.feature_importance("gain"), index=cols))
    auc = roc_auc_score(y, oof)
    imp = pd.concat(imps, axis=1).mean(1).sort_values(ascending=False)
    imp = (imp / imp.sum()).round(4)
    imp.to_csv(OUT / f"importance_{name}.csv", header=["gain_share"])
    print(f"[{name}] AUC={auc:.4f} top: {imp.head(8).to_dict()}", flush=True)
    return auc, oof, imp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f, y, groups, meta = build_features()
    n_tr = int((y == 0).sum())
    summary = {}
    oofs = {}
    for name, cols in [("all", WEATHER + BEHAV), ("noweather", BEHAV), ("weather", WEATHER + ["hour_utc"])]:
        auc, oof, imp = run_av(f, y, groups, cols, a.n_jobs, name)
        summary[name] = {"auc": round(float(auc), 4), "top_features": imp.head(10).to_dict()}
        oofs[name] = oof
    p = np.clip(oofs["all"][:n_tr], 1e-4, 1 - 1e-4)
    w = np.clip(p / (1 - p) * n_tr / (len(y) - n_tr), 0.01, 20.0)
    month = meta["ts"].dt.month.to_numpy()[:n_tr]
    summary["train_p_by_month"] = {int(m): round(float(p[month == m].mean()), 4) for m in range(1, 10)}
    summary["train_w_share_by_month"] = {int(m): round(float(w[month == m].sum() / w.sum()), 4) for m in range(1, 10)}
    summary["ess_fraction"] = round(float(w.sum() ** 2 / (w ** 2).sum() / n_tr), 4)
    np.savez(OUT / "train_weights.npz", p_all=p.astype(np.float32), w_all=w.astype(np.float32),
             p_noweather=oofs["noweather"][:n_tr].astype(np.float32), p_weather=oofs["weather"][:n_tr].astype(np.float32),
             p_test_all=oofs["all"][n_tr:].astype(np.float32))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
