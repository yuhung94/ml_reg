"""Early-stopping policy shared by the Stage 2 / Stage 3 / P2.5 / P3 fit helpers.

The original helpers early-stop on the very validation fold they are scored on
(audit F1), which makes every reported OOF score optimistic. Set ``ES_MODE``:

- ``val``   (default): legacy behaviour, ES on the scored validation fold.
- ``inner``: ES on an inner holdout carved from the fit rows only, then refit on
  all fit rows with the chosen tree count. The scored fold never influences
  training. Inner holdout = the next fold's validation rows (multi-fold views,
  e.g. View A Q1 of the next household group), or the last calendar month of
  the fit rows (single-fold forward views, e.g. View C -> August). A fold may
  instead carry ``inner_hold_idx`` to fix its holdout explicitly.

Selected via the environment variable so it reaches helpers shared across
scripts without changing their signatures; ``set_mode`` overrides it in-process.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_VALID = ("val", "inner")
_mode = os.environ.get("ES_MODE", "val")
assert _mode in _VALID, f"ES_MODE must be one of {_VALID}, got {_mode!r}"


def mode() -> str:
    return _mode


def set_mode(m: str) -> None:
    global _mode
    assert m in _VALID, m
    _mode = m


@lru_cache(maxsize=1)
def _train_month() -> np.ndarray:
    ts = pd.read_csv(ROOT / "data/raw/train.csv", usecols=["timestamp"])["timestamp"]
    return pd.to_datetime(ts, utc=True).dt.month.to_numpy()


def inner_holdout(split_spec: dict, fold: dict) -> np.ndarray:
    """Row positions (subset of fold['fit_idx']) used as the inner ES holdout."""
    fit_idx = np.asarray(fold["fit_idx"])
    folds = split_spec["folds"]
    if "inner_hold_idx" in fold:  # split builders may fix the holdout (e.g. cold-tail view)
        hold = np.intersect1d(np.asarray(fold["inner_hold_idx"]), fit_idx)
    elif len(folds) > 1:
        k = next(i for i, f in enumerate(folds) if f is fold)
        nxt = np.asarray(folds[(k + 1) % len(folds)]["val_idx"])
        hold = np.intersect1d(nxt, fit_idx)
    else:
        month = _train_month()[fit_idx]
        hold = fit_idx[month == month.max()]
    assert hold.size > 0 and np.isin(hold, fit_idx).all()
    return hold


def es_rows(split_spec: dict, fold: dict, fit_rows, val_rows):
    """Return (es_fit_rows, es_eval_rows, keep_mask).

    ``fit_rows`` / ``val_rows`` are the target-valid rows the caller would have
    used (same index type as the caller's frames). ``keep_mask`` is None in
    ``val`` mode; in ``inner`` mode it is the boolean mask over ``fit_rows``
    selecting the ES fit rows (use it to subset sample weights), and the caller
    must refit on all ``fit_rows`` with the chosen tree count.
    """
    if _mode == "val":
        return fit_rows, val_rows, None
    hold = inner_holdout(split_spec, fold)
    fit_arr = np.asarray(fit_rows)
    in_hold = np.isin(fit_arr, hold)
    es_fit, es_val = fit_rows[~in_hold], fit_rows[in_hold]
    assert len(es_val) > 0, "inner holdout has no target-valid rows"
    return es_fit, es_val, ~in_hold
