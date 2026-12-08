"""Fuse detector evidence into two scores per report.

  risk       is the serving cell / its neighbourhood suspicious (rogue, cloned, mobile, downgrade)?
  integrity  is the report itself suspicious (fabricated / replayed / coordinated reporting)?

Default fusion is a transparent noisy-OR with fixed weights: no training, and every point of risk is traceable to a
detector reason. An optional logistic fusion can be fitted on simulator training seeds (EP-S train split only); it is
labelled "simulator-calibrated" everywhere it is used, because no real labelled rogue-station data exists.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

INFRA = ("reference", "new_cell", "identity", "spatial", "mobility", "downgrade", "neighbours", "signal", "anomaly",
         "duplicate_identity", "overshadow")
REPORTER = ("reporter",)
WEIGHTS = {"reference": 0.55, "new_cell": 0.45, "identity": 0.9, "spatial": 0.6, "mobility": 0.85, "downgrade": 0.9,
           "neighbours": 0.4, "signal": 0.35, "anomaly": 0.5, "reporter": 1.0,
           "duplicate_identity": 0.9, "overshadow": 0.4}
FUSION_VERSION = "rtr-ai-fusion-2"          # 2: + duplicate_identity, overshadow (older fusion files are refused)


def noisy_or(ev: dict, names, weights=WEIGHTS) -> float:
    p = 1.0
    for k in names:
        e = ev.get(k)
        if e is not None and e.available:
            p *= 1.0 - weights.get(k, 0.5) * e.score
    return 1.0 - p


def vector(ev: dict, names=INFRA) -> np.ndarray:
    v = []
    for k in names:
        e = ev.get(k)
        v += [e.score if e is not None and e.available else 0.0, float(e is not None and e.available)]
    return np.array(v)


class LearnedFusion:
    """Logistic regression over (score, available) pairs. Fit ONLY on simulator training seeds."""

    def __init__(self, coef=None, intercept=0.0, meta=None):
        self.coef = None if coef is None else np.asarray(coef, float)
        self.intercept = float(intercept)
        self.meta = meta or {}

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, *, provenance: dict) -> "LearnedFusion":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(X, y)
        return cls(m.coef_[0], m.intercept_[0], {"fusion_version": FUSION_VERSION, "calibrated_on": "simulator",
                                                 "warning": "simulator-calibrated: not validated on real data",
                                                 **provenance})

    def predict(self, x: np.ndarray) -> float:
        return float(1.0 / (1.0 + np.exp(-(x @ self.coef + self.intercept))))

    def save(self, path):
        Path(path).write_text(json.dumps({"coef": self.coef.tolist(), "intercept": self.intercept, "names": list(INFRA),
                                          **self.meta}, indent=1))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("fusion_version") != FUSION_VERSION or d.get("names") != list(INFRA):
            raise ValueError("incompatible fusion model")
        return cls(d["coef"], d["intercept"], {k: v for k, v in d.items() if k not in ("coef", "intercept")})
