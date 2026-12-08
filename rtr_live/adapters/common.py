"""Shared adapter helpers: sentinel/out-of-range cleaning that keeps a reason instead of a silent zero."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from rtr_contracts.measurement import UNAVAILABLE_INT, UNAVAILABLE_LONG, MeasurementRecord

OBS_NS = uuid.UUID("5f0c7c1e-9a51-4f3a-8f6c-72d1a0e0c0de")


@dataclass
class AdapterResult:
    records: list[MeasurementRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)          # whole-item rejections (dead-letter reasons)
    unknown_keys: set[str] = field(default_factory=set)     # input keys the adapter did not map (format drift)
    notes: list[str] = field(default_factory=list)


def deterministic_id(*parts) -> str:
    """Same physical report -> same observation_id, so a re-sent report can never be stored twice."""
    return str(uuid.uuid5(OBS_NS, "|".join(str(p) for p in parts)))


def first(d: dict, keys, used: set):
    for k in keys:
        if k in d:
            used.add(k)
            return d[k]
    return None


def clean(value, lo, hi, name: str, reasons: dict, *, integer=False, scale_tenths=False):
    """None for missing/sentinel/out-of-range values, recording why in `reasons` (never substitutes 0)."""
    if value is None or value == "":
        reasons.setdefault(name, "not_reported")
        return None
    if isinstance(value, bool):
        reasons[name] = "not_numeric"
        return None
    # Sentinels are compared as exact integers first: float(Long.MAX_VALUE) is not equal to Long.MAX_VALUE.
    if isinstance(value, int) and value in (UNAVAILABLE_INT, UNAVAILABLE_LONG, -UNAVAILABLE_INT, -UNAVAILABLE_LONG - 1):
        reasons[name] = "unavailable"
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        reasons[name] = "not_numeric"
        return None
    if v != v or v in (float(UNAVAILABLE_INT), float(UNAVAILABLE_LONG), -float(UNAVAILABLE_INT)) \
            or (hi < 2_000_000_000 and abs(v) >= 2_000_000_000):          # 36-bit NR NCI legitimately exceeds 2e9
        reasons[name] = "unavailable"
        return None
    if scale_tenths and not (lo <= v <= hi) and lo <= v / 10.0 <= hi:
        v /= 10.0
        reasons[name] = "scaled_from_0.1dB"
    if not (lo <= v <= hi):
        reasons[name] = f"out_of_range:{value}"
        return None
    return int(round(v)) if integer else v
