"""Timestamp normalisation and per-stream intervals.

Three clocks are kept separately (contract TimeBlock):
* device wall clock (record.timestamp)         evaluation-only
* device elapsed clock (CLOCK_BOOTTIME ns)     per-boot origin -> only *differences* are used (dt_prev_ms)
* server ingest clock (ingest_epoch_ms)        evaluation-only
Clock skew is measured per batch from the device clock *at send time* (not from record times, which can be old when a
collector uploads a spooled backlog).
"""
from __future__ import annotations

from dataclasses import dataclass

from rtr_contracts.measurement import MeasurementRecord

from .config import Settings


def clock_quality(skew_ms: int | None, s: Settings) -> str:
    if skew_ms is None:
        return "unknown"
    a = abs(skew_ms)
    return "ok" if a <= s.clock_ok_ms else ("suspect" if a <= s.clock_suspect_ms else "bad")


def stream_key(rec: MeasurementRecord) -> str:
    """One stream per device and subscription (dual-SIM phones report two serving cells per poll)."""
    return f"{rec.device_id}|{rec.radio.mcc}|{rec.radio.mnc}"


@dataclass
class StreamState:
    boot_id: str | None
    last_mono_ns: int | None
    last_utc_ms: int | None


def interval(prev: StreamState | None, boot_id: str | None, mono_ns: int | None, utc_ms: int) -> tuple[int | None, str, StreamState]:
    """(dt_prev_ms, basis, new_state). Monotonic when the boot is unchanged and the clock advanced; a reboot or a
    backwards step resets the stream (no interval). Falls back to wall clock only when no monotonic clock exists."""
    new = StreamState(boot_id, mono_ns, utc_ms)
    if prev is None:
        return None, "none", new
    if mono_ns is not None and prev.last_mono_ns is not None and boot_id == prev.boot_id:
        d = mono_ns - prev.last_mono_ns
        return (d // 1_000_000, "monotonic", new) if d >= 0 else (None, "none", new)
    if mono_ns is None and prev.last_utc_ms is not None and utc_ms >= prev.last_utc_ms and boot_id == prev.boot_id:
        return utc_ms - prev.last_utc_ms, "utc", new
    return None, "none", new
