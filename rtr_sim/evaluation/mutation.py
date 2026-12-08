"""Executable mutation tests behind gates S8 (causality) and S9 (fit on train only).

S8: a feature at row i may depend only on rows at or before row i's time. Deleting every later row and recomputing must
    leave the kept rows' feature values unchanged.
S9: a fitted transform/model may depend only on training rows. Replacing the test rows with scrambled values and
    re-fitting must leave every fitted parameter unchanged.
These detect the tested violation; they do not prove the absence of every possible leak.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def check_causality(frame: pd.DataFrame, feature_fn: Callable[[pd.DataFrame], pd.DataFrame], *, time_col: str = "t",
                    n_cuts: int = 3, seed: int = 0, atol: float = 1e-9) -> dict[str, bool]:
    """{feature_name: causal?} for every column feature_fn returns."""
    full = feature_fn(frame)
    ok = {c: True for c in full.columns}
    t = pd.to_numeric(frame[time_col]) if not pd.api.types.is_datetime64_any_dtype(frame[time_col]) else \
        (frame[time_col] - frame[time_col].min()).dt.total_seconds()          # tz-aware timestamps too
    rng = np.random.default_rng(seed)
    for q in rng.uniform(0.25, 0.85, n_cuts):
        cut = np.quantile(t, q)
        keep = (t <= cut).to_numpy()
        part = feature_fn(frame[keep])
        for c in full.columns:
            a = full.loc[part.index, c].to_numpy(dtype=float)
            b = part[c].to_numpy(dtype=float)
            same = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= atol)
            ok[c] = ok[c] and bool(same.all())
    return ok


def _equal(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray)):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (a == b)))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def check_fit_isolation(fit_fn: Callable[[pd.DataFrame, pd.DataFrame], dict], train: pd.DataFrame, test: pd.DataFrame,
                        *, seed: int = 0) -> dict[str, bool]:
    """{"fit_on_train_only": bool}. fit_fn(train, test) -> dict of fitted parameters (may also look at test: that is the bug)."""
    base = fit_fn(train, test)
    rng = np.random.default_rng(seed)
    scrambled = test.copy()
    for c in scrambled.select_dtypes("number").columns:
        scrambled[c] = scrambled[c].to_numpy()[rng.permutation(len(scrambled))] * 3.0 + 7.0
    return {"fit_on_train_only": _equal(base, fit_fn(train, scrambled))}
