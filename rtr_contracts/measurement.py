"""measurement_v1: one serving-cell measurement (GSM / LTE / NR) reported by a UE, an operator file, or the simulator.

Rules
* Every field RTR-SIM emits exists here with the same name (strict superset; tests/live/test_contracts.py).
* Real-only fields (NR, timing advance, bandwidth, device state, provenance, the clock block) are additions.
* Missing values are None, never 0. Android's CellInfo.UNAVAILABLE sentinel becomes None in the adapters, with a
  reason in collection.missing_reasons.
* Real devices often cannot report TAC / PCI / EARFCN for the serving cell, so those are optional here (RTR-SIM always
  fills them, so SIM records still validate). The serving cell identity (cell_id) is required.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import SCHEMA_VERSION

UNAVAILABLE_INT = 2147483647            # android.telephony.CellInfo.UNAVAILABLE
UNAVAILABLE_LONG = 9223372036854775807  # Long.MAX_VALUE (e.g. NR NCI)

Technology = Literal["GSM", "LTE", "NR"]
SourceType = Literal["android_ue", "operator_file", "simulator"]
ClockQuality = Literal["ok", "suspect", "bad", "unknown"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Radio(_M):
    technology: Technology
    mcc: str = Field(pattern=r"^\d{3}$")
    mnc: str = Field(pattern=r"^\d{2,3}$")
    tac: int | None = Field(None, ge=0, le=16777215)
    lac: int | None = Field(None, ge=0, le=65535)
    cell_id: int = Field(ge=0, le=2 ** 36 - 1)          # GSM CID / LTE ECI / NR NCI
    pci: int | None = Field(None, ge=0, le=1007)
    earfcn: int | None = Field(None, ge=0, le=262143)
    arfcn: int | None = Field(None, ge=0, le=1023)
    nrarfcn: int | None = Field(None, ge=0, le=3279165)
    bandwidth_mhz: float | None = Field(None, gt=0, le=400)
    timing_advance: int | None = Field(None, ge=0, le=3846)
    scs_khz: Literal[15, 30, 60, 120, 240] | None = None
    band: int | None = Field(None, ge=1, le=262)

    @model_validator(mode="after")
    def _rat_rules(self):
        t = self.technology
        if t == "LTE":
            if self.pci is not None and self.pci > 503:
                raise ValueError("LTE pci must be <= 503")
            if self.cell_id > 2 ** 28 - 1:
                raise ValueError("LTE ECI must be <= 2^28-1")
            bad = [n for n in ("lac", "arfcn", "nrarfcn", "scs_khz") if getattr(self, n) is not None]
        elif t == "NR":
            bad = [n for n in ("lac", "arfcn", "earfcn") if getattr(self, n) is not None]
        else:
            if self.cell_id > 65535:
                raise ValueError("GSM CID must be <= 65535")
            bad = [n for n in ("tac", "pci", "earfcn", "nrarfcn", "scs_khz", "bandwidth_mhz") if getattr(self, n) is not None]
        if bad:
            raise ValueError(f"{t} record carries fields of another RAT: {bad}")
        return self


class Measurements(_M):
    rsrp_dbm: float | None = Field(None, ge=-144, le=-44)
    rsrq_db: float | None = Field(None, ge=-34, le=3)
    rssnr_db: float | None = Field(None, ge=-20, le=30)
    rssi_dbm: float | None = Field(None, ge=-120, le=-25)
    ss_rsrp_dbm: float | None = Field(None, ge=-156, le=-31)
    ss_rsrq_db: float | None = Field(None, ge=-43, le=20)
    ss_sinr_db: float | None = Field(None, ge=-23, le=40)


class Location(_M):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(gt=0)


class Neighbour(_M):
    technology: Technology
    pci: int | None = Field(None, ge=0, le=1007)
    earfcn: int | None = Field(None, ge=0)
    nrarfcn: int | None = Field(None, ge=0, le=3279165)
    arfcn: int | None = Field(None, ge=0, le=1023)
    rsrp_dbm: float | None = Field(None, ge=-144, le=-44)
    rsrq_db: float | None = Field(None, ge=-34, le=3)
    rssi_dbm: float | None = Field(None, ge=-120, le=-25)
    ss_rsrp_dbm: float | None = Field(None, ge=-156, le=-31)
    ss_rsrq_db: float | None = Field(None, ge=-43, le=20)


class Collection(_M):
    source: Literal["ANDROID", "SIMULATOR", "OPERATOR_FILE"]
    schema_version: str
    android_version: int | None = Field(None, ge=8, le=20)
    api_level: int | None = Field(None, ge=26, le=40)
    device_class: str | None = None
    permission_status: Literal["fine", "coarse", "denied"] | None = None
    freshness_s: float | None = Field(None, ge=0)
    missing_reasons: dict[str, str] = Field(default_factory=dict)


class DeviceState(_M):
    rrc_state: Literal["IDLE", "CONNECTED", "UNKNOWN"] = "UNKNOWN"
    battery_pct: int | None = Field(None, ge=0, le=100)
    thermal_status: int | None = Field(None, ge=0, le=6)


class Provenance(_M):
    source_type: SourceType
    source_id: str = Field(min_length=1, max_length=64)
    collector_id: str | None = Field(None, max_length=64)
    device_model: str | None = Field(None, max_length=64)
    os_version: str | None = Field(None, max_length=32)
    app_version: str | None = Field(None, max_length=32)
    sensor_confidence: float | None = Field(None, ge=0, le=1)
    trust_note: str | None = Field(None, max_length=200)


class TimeBlock(_M):
    """Three separate clocks. Only dt_prev_ms (an interval) may reach a model; everything else is evaluation-only."""
    device_monotonic_ns: int | None = Field(None, ge=0)      # per-boot origin (uptime): never a model feature
    device_boot_id: str | None = Field(None, max_length=64)  # identifies the boot the monotonic clock belongs to
    ingest_epoch_ms: int | None = None                       # set by the service
    clock_skew_ms: int | None = None                         # device UTC - ingest time (service-computed)
    clock_quality: ClockQuality = "unknown"
    dt_prev_ms: int | None = Field(None, ge=0)               # interval since this device stream's previous report
    dt_basis: Literal["monotonic", "utc", "none"] = "none"


class MeasurementRecord(_M):
    schema_version: Literal["measurement_v1"] = SCHEMA_VERSION
    observation_id: str = Field(min_length=8, max_length=64)
    device_id: str = Field(min_length=1, max_length=128)
    timestamp: datetime                                      # device wall clock, UTC (evaluation-only)
    time: TimeBlock = Field(default_factory=TimeBlock)
    radio: Radio
    measurements: Measurements
    location: Location | None = None
    neighbours: list[Neighbour] = Field(default_factory=list, max_length=64)
    collection: Collection
    device_state: DeviceState | None = None
    provenance: Provenance

    @model_validator(mode="after")
    def _utc(self):
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError("timestamp must be timezone-aware UTC")
        return self
