"""Simulation configuration (pydantic). Same config + seed => identical dataset."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ScenarioKind = Literal[
    "coverage_disturbance", "congestion_surge", "maintenance", "cell_outage", "new_site",
    "cloned_parameters", "evasive_clone", "mobile_anomaly", "downgrade_like", "reporting_poisoning",
]

# scenario -> ground-truth class
KIND_CLASS = {
    "coverage_disturbance": "anomalous_benign",
    "congestion_surge": "anomalous_benign",
    "maintenance": "anomalous_benign",
    "cell_outage": "anomalous_benign",
    "new_site": "anomalous_benign",
    "cloned_parameters": "simulated_malicious",
    "evasive_clone": "simulated_malicious",
    "mobile_anomaly": "simulated_malicious",
    "downgrade_like": "simulated_malicious",
    "reporting_poisoning": "reporter_integrity",
}

# (kind, start fraction, duration fraction) of the simulated run
PRESETS = {
    "standard": [  # non-overlapping, one instance of each scenario
        ("coverage_disturbance", 0.08, 0.05), ("congestion_surge", 0.14, 0.05), ("maintenance", 0.20, 0.05),
        ("cell_outage", 0.28, 0.04), ("new_site", 0.34, 0.07), ("cloned_parameters", 0.44, 0.09),
        ("evasive_clone", 0.56, 0.08), ("mobile_anomaly", 0.66, 0.08), ("downgrade_like", 0.76, 0.08),
        ("reporting_poisoning", 0.88, 0.08)],
    "stress": [    # repeated and overlapping benign/malicious events (hard cases)
        ("coverage_disturbance", 0.10, 0.12), ("mobile_anomaly", 0.12, 0.12), ("maintenance", 0.25, 0.08),
        ("cloned_parameters", 0.27, 0.12), ("congestion_surge", 0.40, 0.12), ("downgrade_like", 0.42, 0.12),
        ("new_site", 0.55, 0.08), ("evasive_clone", 0.56, 0.12), ("reporting_poisoning", 0.70, 0.12),
        ("cell_outage", 0.72, 0.08), ("coverage_disturbance", 0.84, 0.06), ("downgrade_like", 0.86, 0.08)],
}


class ScenarioSpec(BaseModel):
    kind: ScenarioKind
    start_s: int = Field(ge=0)
    duration_s: int = Field(gt=0)
    params: dict[str, float] = Field(default_factory=dict)


class PropagationConfig(BaseModel):
    model: Literal["free_space", "okumura_hata", "uma_3gpp"] = "uma_3gpp"
    bs_height_m: float = 25.0
    ut_height_m: float = 1.5
    shadow_sigma_db: float = Field(6.0, ge=0)
    shadow_decorr_m: float = Field(100.0, gt=10)
    shadow_site_corr: float = Field(0.5, ge=0, le=1)      # variance share common to all cells of a site
    fading: Literal["none", "rayleigh", "rician"] = "rician"
    rician_k_db: float = 6.0
    fading_scale: float = Field(0.35, ge=0, le=1)         # RSRP is averaged over many REs: damps raw fading depth
    fading_decorr_m: float = Field(8.0, gt=0)
    fading_rho_static: float = Field(0.85, ge=0, lt=1)
    sector_beamwidth_deg: float = 65.0
    sector_max_atten_db: float = 25.0


class NetworkConfig(BaseModel):
    layer_probs: dict[str, float] = {"B28": 0.85, "B3": 1.0, "B1": 0.6, "B7": 0.4}
    micro_fraction: float = Field(0.25, ge=0, le=1)
    gsm_site_fraction: float = Field(0.6, ge=0, le=1)
    relations_per_cell: int = Field(24, ge=4)
    anr_delay_s: float = Field(300.0, ge=0)               # time before new cells enter neighbour lists
    unlisted_detect_p: float = Field(0.5, ge=0, le=1)     # chance a strong unlisted cell is reported


class MobilityConfig(BaseModel):
    road_spacing_m: float = 300.0
    vehicle_turn_prob: float = 0.4
    intersection_dwell_prob: float = 0.25
    ped_pause_prob: float = 0.08
    idle_hyst_db: float = 4.0
    conn_hyst_db: float = 3.0
    ttt_idle_steps: int = 2
    ttt_conn_steps: int = 1
    p_idle_to_conn: float = 0.07
    p_conn_to_idle: float = 0.20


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
    preset: Literal["standard", "stress"] = "standard"
    propagation: PropagationConfig = Field(default_factory=PropagationConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    mobility: MobilityConfig = Field(default_factory=MobilityConfig)
    scenarios: list[ScenarioSpec] | None = None

    @model_validator(mode="after")
    def _fill_scenarios(self):
        if self.scenarios is None:
            self.scenarios = [
                ScenarioSpec(kind=k, start_s=int(self.duration_s * s),
                             duration_s=max(int(self.duration_s * d), self.interval_s * 6))
                for k, s, d in PRESETS[self.preset]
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
