"""Unsupervised model of THIS deployment's normal radio behaviour (Isolation Forest, learned online).

It trains only on reports the rule detectors consider low-risk, so a rogue cell that is present while the model warms
up is not learned as "normal" as easily. Features are relative to the cell's / device's own history; there is no
device identity, cell identity, absolute time or position in the feature vector (those would let the model memorise
who/when instead of what). Scores are calibrated as the percentile of the training-set anomaly scores.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

FEATURES = ["level_z", "level", "rsrq", "snr", "n_nb", "nb_best_minus_serving", "dist_ratio", "acc_log",
            "dt_log", "cell_age_log", "cell_devices_log", "pci_share", "tac_share", "is_gsm", "is_nr"]
MODEL_VERSION = "rtr-ai-iforest-1"


def features(r, prof, dev) -> np.ndarray:
    def nz(v, d=0.0):
        return d if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
    lvl = nz(r.rsrp, -100.0)
    lz = prof.level.z(lvl) if prof is not None and prof.level.n >= 10 and r.rsrp is not None else 0.0
    nb = [n.rsrp for n in r.neighbours if n.rsrp is not None]
    nb_delta = (max(nb) - lvl) if nb and r.rsrp is not None else 0.0
    dist_ratio = 0.0
    if prof is not None and prof.cx.n >= 10 and r.located:
        x, y = prof.xy(r.lat, r.lon)
        dist_ratio = math.hypot(x - prof.cx.mean, y - prof.cy.mean) / (max(prof.spread_m(), 250.0) + nz(r.acc))
    pci_share = tac_share = 1.0
    if prof is not None and prof.n >= 5:
        if r.pci is not None and prof.pci:
            pci_share = prof.pci.get(r.pci, 0) / sum(prof.pci.values())
        if r.tac is not None and prof.tac:
            tac_share = prof.tac.get(r.tac, 0) / sum(prof.tac.values())
    dt = (r.t - dev.last_t) if dev is not None and dev.last_t is not None else 30.0
    return np.array([
        np.clip(lz, -8, 8), lvl, nz(r.rsrq, -10.0), nz(r.snr, 10.0), len(r.neighbours), np.clip(nb_delta, -60, 60),
        min(dist_ratio, 20.0), math.log1p(nz(r.acc, 50.0)), math.log1p(max(dt, 0.0)),
        math.log1p(prof.n if prof else 0), math.log1p(len(prof.devices) if prof else 0), pci_share, tac_share,
        float(r.technology == "GSM"), float(r.technology == "NR")], dtype=float)


def _c(n):
    n = np.asarray(n, float)
    out = np.zeros_like(n)
    m = n > 2
    out[m] = 2.0 * (np.log(n[m] - 1.0) + np.euler_gamma) - 2.0 * (n[m] - 1.0) / n[m]
    out[n == 2] = 1.0
    return out


class FastForest:
    """Packed copy of a fitted sklearn IsolationForest that scores ONE sample in ~50 us (sklearn: ~5 ms per call),
    traversing all trees at once with numpy. Same path-length definition as sklearn (depth + c(leaf size))."""

    def __init__(self, model):
        trees = [e.tree_ for e in model.estimators_]
        feats = model.estimators_features_
        n = max(t.node_count for t in trees)
        T = len(trees)
        self.left = np.full((T, n), -1, np.int64)
        self.right = np.full((T, n), -1, np.int64)
        self.feat = np.zeros((T, n), np.int64)
        self.thr = np.zeros((T, n))
        self.leaf_val = np.zeros((T, n))
        for i, t in enumerate(trees):
            k = t.node_count
            self.left[i, :k], self.right[i, :k] = t.children_left, t.children_right
            f = t.feature.copy()
            f[f < 0] = 0
            self.feat[i, :k] = np.asarray(feats[i])[f]
            self.thr[i, :k] = t.threshold
            depth = np.zeros(k)
            for j in range(k):                      # parents precede children in sklearn trees
                for ch in (t.children_left[j], t.children_right[j]):
                    if ch >= 0:
                        depth[ch] = depth[j] + 1
            self.leaf_val[i, :k] = depth + _c(t.n_node_samples)
        self.rows = np.arange(T)
        self.norm = float(_c([model.max_samples_])[0])
        self.max_depth = int(max(t.max_depth for t in trees)) + 1

    def anomaly(self, x: np.ndarray) -> float:
        node = np.zeros(len(self.rows), np.int64)
        for _ in range(self.max_depth):
            l = self.left[self.rows, node]
            internal = l >= 0
            if not internal.any():
                break
            go_left = x[self.feat[self.rows, node]] <= self.thr[self.rows, node]
            node = np.where(internal, np.where(go_left, l, self.right[self.rows, node]), node)
        return float(2.0 ** (-self.leaf_val[self.rows, node].mean() / self.norm))

    def anomaly_many(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.anomaly(x) for x in X])


class OnlineIForest:
    def __init__(self, warmup: int = 2000, refit_every: int = 5000, buffer: int = 20000, seed: int = 0):
        self.warmup, self.refit_every, self.buffer = warmup, refit_every, buffer
        self.rng = random.Random(seed)
        self.seed = seed
        self.X: list[np.ndarray] = []
        self.seen = 0                     # low-risk samples offered
        self.since_fit = 0
        self.model = None
        self.fast = None
        self.ref_scores: np.ndarray | None = None
        self.fits = 0

    @property
    def ready(self) -> bool:
        return self.model is not None

    def offer(self, x: np.ndarray):
        """Reservoir sample of low-risk reports; refit on a schedule."""
        self.seen += 1
        self.since_fit += 1
        if len(self.X) < self.buffer:
            self.X.append(x)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.buffer:
                self.X[j] = x
        if (self.model is None and len(self.X) >= self.warmup) or (self.model is not None and self.since_fit >= self.refit_every):
            self.fit()

    def fit(self):
        from sklearn.ensemble import IsolationForest
        X = np.vstack(self.X)
        m = IsolationForest(n_estimators=150, max_samples=min(512, len(X)), random_state=self.seed + self.fits).fit(X)
        self.fast = FastForest(m)
        self.ref_scores = np.sort(self.fast.anomaly_many(X))
        self.model, self.since_fit = m, 0
        self.fits += 1

    def score(self, x: np.ndarray) -> float | None:
        """Percentile of this report's anomaly score among the training reports (0..1), or None before warm-up."""
        if self.model is None:
            return None
        s = self.fast.anomaly(x)
        return float(np.searchsorted(self.ref_scores, s, side="right") / len(self.ref_scores))

    # persistence -------------------------------------------------------------------------------------------------
    def save(self, directory: str | Path, extra: dict | None = None):
        import joblib
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if self.model is None:
            return None
        joblib.dump({"model": self.model, "ref_scores": self.ref_scores}, d / "iforest.joblib")
        meta = {"model_version": MODEL_VERSION, "features": FEATURES, "n_train": len(self.X), "fits": self.fits,
                "trained_on": "this deployment's own low-risk reports (unsupervised; no labels)", **(extra or {})}
        (d / "iforest.json").write_text(json.dumps(meta, indent=1))
        return meta

    def load(self, directory: str | Path) -> bool:
        import joblib
        d = Path(directory)
        p, mp = d / "iforest.joblib", d / "iforest.json"
        if not p.is_file() or not mp.is_file():
            return False
        meta = json.loads(mp.read_text())
        if meta.get("model_version") != MODEL_VERSION or meta.get("features") != FEATURES:
            return False                  # incompatible model: relearn rather than mis-score
        obj = joblib.load(p)
        self.model, self.ref_scores, self.fits = obj["model"], obj["ref_scores"], meta.get("fits", 1)
        self.fast = FastForest(self.model)
        return True
