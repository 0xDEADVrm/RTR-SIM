"""Leakage-safe split helpers: split by seed / scenario configuration / device, never by row."""
from __future__ import annotations

import numpy as np


def make_seed_splits(train: list[int], val: list[int], test: list[int]) -> dict[str, list[int]]:
    sets = [set(train), set(val), set(test)]
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
        raise ValueError("train/val/test seeds must be disjoint")
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def device_holdout(device_ids, frac: float, seed: int) -> dict[str, list[str]]:
    """Deterministic device-level holdout (for cross-device generalisation tests)."""
    ids = sorted(set(device_ids))
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_hold = int(round(len(ids) * frac))
    hold = {ids[i] for i in perm[:n_hold]}
    return {"seen": [d for d in ids if d not in hold], "heldout": [d for d in ids if d in hold]}
