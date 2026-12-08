"""Authorized operator measurement files (drive-test / OSS exports).

Vendor formats (Ericsson, Nokia, Huawei, Samsung ...) differ widely, so parsing goes through MeasurementFileParser.
GenericCSVParser covers any delimited export through a JSON column mapping; add a subclass per vendor format.

TRUST BOUNDARY (logged on every record): operator files are treated as correct serving-cell parameters for the cells
they describe. They are NEVER ground truth for rogue-cell detection: an operator export lists the operator's own cells
and will not contain a rogue station.
"""
from __future__ import annotations

import abc
import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from rtr_contracts.measurement import (Collection, Location, MeasurementRecord, Measurements, Provenance, Radio,
                                       TimeBlock)

from .common import clean, deterministic_id

TRUST_NOTE = "operator file: serving-cell parameters trusted; never ground truth for rogue detection"


class ColumnMapping(BaseModel):
    """Maps contract fields to file columns. Constants fill fields the file does not carry."""
    name: str
    delimiter: str = ","
    timestamp_column: str
    timestamp_format: str = "iso"            # iso | epoch_ms | epoch_s | strptime pattern, e.g. "%Y-%m-%d %H:%M:%S"
    timestamp_timezone_utc: bool = True      # naive timestamps are UTC (set False -> rejected, no silent guess)
    device_id_column: str | None = None
    columns: dict[str, str] = Field(default_factory=dict)       # contract field -> file column
    constants: dict[str, str | int | float] = Field(default_factory=dict)
    trust_note: str = TRUST_NOTE
    observer_type: Literal["operator", "external_scanner"] = "operator"   # who observed the air for this file
    location_source: Literal["gps", "network", "fused", "unknown"] | None = None   # how the file's positions were obtained
    hex_columns: list[str] = Field(default_factory=list)     # contract fields whose file values are hexadecimal
    scale: dict[str, dict[str, float]] = Field(default_factory=dict)   # field -> {"mul": a, "add": b}: value*a + b

    @classmethod
    def load(cls, path: str | Path) -> "ColumnMapping":
        return cls.model_validate(json.loads(Path(path).read_text()))


class MeasurementFileParser(abc.ABC):
    """Parse one uploaded file into (row_index, record | error_reason) pairs."""

    @abc.abstractmethod
    def parse(self, data: bytes, *, source_id: str, batch_id: str):
        ...


RANGES = {  # field -> (lo, hi, integer)
    "tac": (0, 16777215, True), "lac": (0, 65535, True), "cell_id": (0, 2 ** 36 - 1, True), "pci": (0, 1007, True),
    "earfcn": (0, 262143, True), "arfcn": (0, 1023, True), "nrarfcn": (0, 3279165, True), "band": (1, 262, True),
    "bandwidth_mhz": (0.1, 400, False), "timing_advance": (0, 3846, True),
    "rsrp_dbm": (-144, -44, False), "rsrq_db": (-34, 3, False), "rssnr_db": (-20, 30, False), "rssi_dbm": (-120, -25, False),
    "ss_rsrp_dbm": (-156, -31, False), "ss_rsrq_db": (-43, 20, False), "ss_sinr_db": (-23, 40, False),
    "latitude": (-90, 90, False), "longitude": (-180, 180, False), "accuracy_m": (0.01, 1e6, False),
    "psc": (0, 511, True), "uarfcn": (0, 16383, True), "rscp_dbm": (-120, -24, False), "ecno_db": (-24, 1, False),
}
RADIO_FIELDS = {"tac", "lac", "cell_id", "pci", "earfcn", "arfcn", "nrarfcn", "band", "bandwidth_mhz", "timing_advance",
                "psc", "uarfcn"}
MEAS_FIELDS = {"rsrp_dbm", "rsrq_db", "rssnr_db", "rssi_dbm", "ss_rsrp_dbm", "ss_rsrq_db", "ss_sinr_db", "rscp_dbm", "ecno_db"}
TECH_ALIASES = {"GSM": "GSM", "2G": "GSM", "UMTS": "UMTS", "WCDMA": "UMTS", "3G": "UMTS", "LTE": "LTE", "4G": "LTE",
                "NR": "NR", "5G": "NR", "NR5G": "NR", "NR5G-SA": "NR"}


def _ts(value: str, m: ColumnMapping) -> datetime:
    v = value.strip()
    if m.timestamp_format == "epoch_ms":
        return datetime.fromtimestamp(float(v) / 1000, tz=timezone.utc)
    if m.timestamp_format == "epoch_s":
        return datetime.fromtimestamp(float(v), tz=timezone.utc)
    dt = datetime.fromisoformat(v.replace("Z", "+00:00")) if m.timestamp_format == "iso" else datetime.strptime(v, m.timestamp_format)
    if dt.tzinfo is None:
        if not m.timestamp_timezone_utc:
            raise ValueError("naive timestamp and mapping does not declare UTC")
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class GenericCSVParser(MeasurementFileParser):
    def __init__(self, mapping: ColumnMapping):
        self.m = mapping

    def _get(self, row: dict, f: str):
        if f in self.m.columns:
            return row.get(self.m.columns[f])
        return self.m.constants.get(f)

    def parse(self, data: bytes, *, source_id: str, batch_id: str):
        text = data.decode("utf-8-sig")
        rd = csv.DictReader(io.StringIO(text), delimiter=self.m.delimiter)
        missing_cols = [c for c in [self.m.timestamp_column, *self.m.columns.values()] if c not in (rd.fieldnames or [])]
        if missing_cols:
            yield -1, f"file is missing mapped columns: {missing_cols}"
            return
        for i, row in enumerate(rd):
            try:
                yield i, self._record(row, i, source_id, batch_id)
            except (ValueError, KeyError, TypeError) as e:
                yield i, f"row rejected: {e}"[:300]
            except ValidationError as e:
                yield i, f"contract validation failed: {e.errors()[0]['loc']}: {e.errors()[0]['msg']}"[:300]

    def _raw(self, row: dict, f: str, reasons: dict):
        """File value with the mapping's base and linear scale applied. A value that is not valid hex (for a hex
        column) is rejected with reason not_hex; a non-numeric value for a scaled column is passed on so `clean`
        rejects it with a reason."""
        v = self._get(row, f)
        if v is None or str(v).strip() == "":
            return v
        if f in self.m.hex_columns:
            try:
                v = int(str(v).strip().removeprefix("0x").removeprefix("0X"), 16)
            except ValueError:
                reasons[f] = "not_hex"
                return None
        if f in self.m.scale:
            try:
                k = self.m.scale[f]
                v = float(v) * k.get("mul", 1.0) + k.get("add", 0.0)
            except (TypeError, ValueError):
                return v
        return v

    def _record(self, row: dict, i: int, source_id: str, batch_id: str) -> MeasurementRecord:
        reasons: dict[str, str] = {}
        raw = str(self._get(row, "technology") or "").strip().upper()
        tech = TECH_ALIASES.get(raw)
        if tech is None:
            raise ValueError(f"technology '{raw}' not GSM/UMTS/LTE/NR")
        vals = {}
        for f, (lo, hi, integer) in RANGES.items():
            if f in self.m.columns or f in self.m.constants:
                vals[f] = clean(self._raw(row, f, reasons), lo, hi, f, reasons, integer=integer)
        mcc, mnc = str(self._get(row, "mcc") or "").strip(), str(self._get(row, "mnc") or "").strip()
        if vals.get("cell_id") is None:
            raise ValueError("cell_id missing")
        ts = _ts(row[self.m.timestamp_column], self.m)
        dev = (row.get(self.m.device_id_column) if self.m.device_id_column else None) or f"opfile:{source_id}"
        loc = None
        if vals.get("latitude") is not None and vals.get("longitude") is not None:
            loc = Location(latitude=vals["latitude"], longitude=vals["longitude"], accuracy_m=vals.get("accuracy_m") or 50.0,
                           location_source=self.m.location_source)
            if vals.get("accuracy_m") is None:
                reasons["accuracy_m"] = "not_in_file_assumed_50m"
        return MeasurementRecord(
            observation_id=deterministic_id("opfile", source_id, batch_id, i), device_id=str(dev)[:128], timestamp=ts,
            time=TimeBlock(),
            radio=Radio(technology=tech, mcc=mcc.zfill(3), mnc=mnc.zfill(2),
                        **{k: v for k, v in vals.items() if k in RADIO_FIELDS and v is not None}),
            measurements=Measurements(**{k: v for k, v in vals.items() if k in MEAS_FIELDS and v is not None}),
            location=loc,
            collection=Collection(source="OPERATOR_FILE", schema_version="1.0", missing_reasons=reasons),
            provenance=Provenance(source_type="operator_file", source_id=source_id, collector_id=self.m.name[:64],
                                  trust_note=self.m.trust_note[:240], observer_type=self.m.observer_type))
