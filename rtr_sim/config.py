"""Simulation configuration (pydantic). Same config + seed => identical dataset."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ScenarioKind = Literal[
    "coverage_disturbance", "maintenance", "cloned_parameters",
    "mobile_anomaly", "downgrade_like", "reporting_poisoning",
]

# scenario -> ground-truth class
KIND_CLASS = {
    "coverage_disturbance": "anomalous_benign",
    "maintenance": "anomalous_benign",
    "cloned_parameters": "simulated_malicious",
    "mobile_anomaly": "simulated_malicious",
    "downgrade_like": "simulated_malicious",
    "reporting_poisoning": "reporter_integrity",
}

# (kind, start fraction, duration fraction) of the simulated run
_DEFAULT_FRACTIONS = [
    ("coverage_disturbance", 0.12, 0.08),
    ("maintenance", 0.22, 0.12),
    ("cloned_parameters", 0.38, 0.15),
    ("mobile_anomaly", 0.55, 0.12),
    ("downgrade_like", 0.70, 0.12),
    ("reporting_poisoning", 0.86, 0.10),
]


class ScenarioSpec(BaseModel):
    kind: ScenarioKind
    start_s: int = Field(ge=0)
    duration_s: int = Field(gt=0)
    params: dict[str, float] = Field(default_factory=dict)


class SimConfig(BaseModel):
    seed: int = 2027
    n_sites: int = Field(75, ge=3)
    n_devices: int = Field(300, ge=10)
    duration_s: int = Field(7200, ge=300)
    interval_s: int = Field(10, ge=1)
    city_radius_m: float = Field(1500.0, gt=200)
    origin_lat: float = 13.0827   # illustrative origin only
    origin_lon: float = 80.2707
    start_time: str = "2027-03-01T08:00:00Z"
    mcc: str = "404"
    mnc: str = "45"
    report_dropout: float = Field(0.02, ge=0, le=0.5)
    scenarios: list[ScenarioSpec] | None = None

    @model_validator(mode="after")
    def _fill_scenarios(self):
        if self.scenarios is None:
            self.scenarios = [
                ScenarioSpec(kind=k, start_s=int(self.duration_s * s),
                             duration_s=max(int(self.duration_s * d), self.interval_s * 6))
                for k, s, d in _DEFAULT_FRACTIONS
            ]
        for sc in self.scenarios:
            if sc.start_s + sc.duration_s > self.duration_s:
                raise ValueError(f"scenario {sc.kind} exceeds simulation duration")
        return self

    @property
    def n_steps(self) -> int:
        return self.duration_s // self.interval_s

    def config_hash(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]

    @classmethod
    def from_json(cls, path: str | Path) -> "SimConfig":
        return cls.model_validate(json.loads(Path(path).read_text()))
