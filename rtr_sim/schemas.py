"""Data contracts. Observation mirrors the API payload; labels live in separate models."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator

LabelClass = Literal["normal", "anomalous_benign", "simulated_malicious", "reporter_integrity"]


class Radio(BaseModel):
    technology: Literal["LTE", "GSM"]
    mcc: str = Field(pattern=r"^\d{3}$")
    mnc: str = Field(pattern=r"^\d{2,3}$")
    tac: int | None = Field(None, ge=0, le=65535)
    lac: int | None = Field(None, ge=0, le=65535)
    cell_id: int = Field(ge=0, le=268435455)
    pci: int | None = Field(None, ge=0, le=503)
    earfcn: int | None = Field(None, ge=0, le=262143)
    arfcn: int | None = Field(None, ge=0, le=1023)

    @model_validator(mode="after")
    def _rat_fields(self):
        if self.technology == "LTE":
            if None in (self.tac, self.pci, self.earfcn):
                raise ValueError("LTE requires tac, pci, earfcn")
            if self.lac is not None or self.arfcn is not None:
                raise ValueError("LTE must not carry GSM fields")
        else:
            if None in (self.lac, self.arfcn):
                raise ValueError("GSM requires lac, arfcn")
            if self.tac is not None or self.pci is not None or self.earfcn is not None:
                raise ValueError("GSM must not carry LTE fields")
        return self


class Measurements(BaseModel):
    """Missing values stay None (never 0)."""
    rsrp_dbm: float | None = Field(None, ge=-144, le=-44)
    rsrq_db: float | None = Field(None, ge=-34, le=3)
    rssnr_db: float | None = Field(None, ge=-20, le=30)
    rssi_dbm: float | None = Field(None, ge=-120, le=-25)


class Location(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accuracy_m: float = Field(gt=0)


class Neighbour(BaseModel):
    technology: Literal["LTE", "GSM"]
    pci: int | None = Field(None, ge=0, le=503)
    earfcn: int | None = Field(None, ge=0)
    arfcn: int | None = Field(None, ge=0, le=1023)
    rsrp_dbm: float | None = Field(None, ge=-144, le=-44)
    rssi_dbm: float | None = Field(None, ge=-120, le=-25)


class Collection(BaseModel):
    source: Literal["ANDROID", "SIMULATOR"]
    schema_version: str
    android_version: int = Field(ge=8, le=20)
    api_level: int = Field(ge=26, le=40)
    device_class: str
    permission_status: Literal["fine", "coarse", "denied"]
    freshness_s: float = Field(ge=0)
    missing_reasons: dict[str, str] = Field(default_factory=dict)


class Observation(BaseModel):
    observation_id: str
    device_id: str
    timestamp: datetime
    radio: Radio
    measurements: Measurements
    location: Location | None = None
    neighbours: list[Neighbour] = Field(default_factory=list)
    collection: Collection

    @model_validator(mode="after")
    def _utc(self):
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError("timestamp must be timezone-aware UTC")
        return self


class GroundTruthEvent(BaseModel):
    event_id: str
    scenario: str
    label_class: LabelClass
    start_ts: datetime
    end_ts: datetime
    seed: int
    params: dict


class ObservationLabel(BaseModel):
    observation_id: str
    event_id: str | None
    label_class: LabelClass
