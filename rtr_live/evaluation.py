"""Real-data evaluation helpers (RTR-EVAL side). Labels never come from the ingest database.

Real rogue stations are rare and unlabelled; plan labels from (a) operator-confirmed incidents, (b) authorised
red-team exercises, (c) positive-unlabelled evaluation. Operators judge detectors by false-positive budget, so the
headline metric here is detection rate at a fixed FPR, reported with calibration (Brier, ECE) and class prevalence.

Leakage-safe split helpers for live data: temporal (with embargo), device hold-out, and region hold-out (a new leakage
axis that real data introduces). Each returns boolean masks and a JSON-serialisable description for provenance.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd


def brier(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def calibration_curve(y, p, n_bins: int = 10) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf, acc = float(p[m].mean()), float(y[m].mean())
            ece += m.mean() * abs(conf - acc)
            bins.append({"bin": b, "n": int(m.sum()), "mean_predicted": round(conf, 4), "observed_rate": round(acc, 4)})
    return {"ece": round(float(ece), 4), "bins": bins}


def threshold_at_fpr(y_val, s_val, target_fpr: float) -> float:
    """Threshold chosen on VALIDATION negatives so that at most target_fpr of them score above it."""
    neg = np.sort(np.asarray(s_val, float)[np.asarray(y_val) == 0])
    if len(neg) == 0:
        raise ValueError("validation set has no negatives")
    k = int(np.floor(target_fpr * len(neg)))
    return float(np.inf) if k == 0 else float(neg[len(neg) - k])


def detection_at_fpr(y_test, s_test, threshold: float) -> dict:
    y, s = np.asarray(y_test), np.asarray(s_test, float)
    pred = s >= threshold
    pos, neg = y == 1, y == 0
    return {"threshold": threshold, "tpr": float(pred[pos].mean()) if pos.any() else None,
            "fpr": float(pred[neg].mean()) if neg.any() else None, "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            "prevalence": float(pos.mean()) if len(y) else None}


def pr_auc(y, s) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def report(y_val, s_val, y_test, s_test, *, target_fpr: float = 0.01, p_test=None) -> dict:
    th = threshold_at_fpr(y_val, s_val, target_fpr)
    out = {"target_fpr": target_fpr, "at_fixed_fpr": detection_at_fpr(y_test, s_test, th),
           "pr_auc": pr_auc(y_test, s_test) if len(set(np.asarray(y_test))) > 1 else None,
           "test_prevalence": float(np.mean(y_test))}
    if p_test is not None:
        out["brier"] = brier(y_test, p_test)
        out["calibration"] = calibration_curve(y_test, p_test)
    return out


# ------------------------------------------------------------------ live splits
def _desc(kind: str, **kw) -> dict:
    d = {"protocol": kind, **kw}
    d["fingerprint"] = hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return d


def temporal_split(eval_df: pd.DataFrame, cut_fracs=(0.6, 0.8), embargo_s: float = 3600.0) -> tuple[dict, dict]:
    """Chronological train/val/test on device time with an embargo gap around each cut (rows inside are dropped)."""
    ts = pd.to_datetime(eval_df.timestamp_utc, utc=True, format="ISO8601")
    t = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()    # unit-safe (pandas 3 may parse to us, not ns)
    lo, hi = float(t.min()), float(t.max())
    c1, c2 = lo + cut_fracs[0] * (hi - lo), lo + cut_fracs[1] * (hi - lo)
    e = embargo_s / 2
    masks = {"train": (t < c1 - e).to_numpy(), "val": ((t >= c1 + e) & (t < c2 - e)).to_numpy(), "test": (t >= c2 + e).to_numpy()}
    return masks, _desc("live_temporal", cuts_utc_s=[c1, c2], embargo_s=embargo_s)


def device_holdout(eval_df: pd.DataFrame, fracs=(0.6, 0.2, 0.2), seed: int = 0) -> tuple[dict, dict]:
    devs = np.array(sorted(eval_df.device_id.unique()))
    perm = np.random.default_rng(seed).permutation(len(devs))
    n1, n2 = int(round(fracs[0] * len(devs))), int(round((fracs[0] + fracs[1]) * len(devs)))
    groups = {"train": set(devs[perm[:n1]]), "val": set(devs[perm[n1:n2]]), "test": set(devs[perm[n2:]])}
    masks = {k: eval_df.device_id.isin(v).to_numpy() for k, v in groups.items()}
    return masks, _desc("live_device_holdout", fracs=list(fracs), seed=seed, n_devices=len(devs))


def region_holdout(eval_df: pd.DataFrame, cell_deg: float = 0.05, fracs=(0.6, 0.2, 0.2), seed: int = 0) -> tuple[dict, dict]:
    """Hold out whole geographic tiles (~5.5 km at 0.05 deg). Rows without a location are excluded from every split."""
    has = eval_df.latitude.notna() & eval_df.longitude.notna()
    tile = (np.floor(eval_df.latitude / cell_deg).astype("Int64").astype(str) + ":" +
            np.floor(eval_df.longitude / cell_deg).astype("Int64").astype(str)).where(has)
    tiles = np.array(sorted(tile.dropna().unique()))
    perm = np.random.default_rng(seed).permutation(len(tiles))
    n1, n2 = int(round(fracs[0] * len(tiles))), int(round((fracs[0] + fracs[1]) * len(tiles)))
    groups = {"train": set(tiles[perm[:n1]]), "val": set(tiles[perm[n1:n2]]), "test": set(tiles[perm[n2:]])}
    masks = {k: (tile.isin(v) & has).to_numpy() for k, v in groups.items()}
    return masks, _desc("live_region_holdout", cell_deg=cell_deg, fracs=list(fracs), seed=seed, n_tiles=len(tiles))
