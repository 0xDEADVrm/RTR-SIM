"""Simulation configuration (pydantic). Same config + seed => identical dataset."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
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


# Fields introduced after v0.2 and their defaults (excluded from config_hash while at the default).
_POST_V02_DEFAULTS = {"": {"config_schema_version": 2, "schedule": "fixed", "events_per_kind": 1, "schedule_min_gap_s": 0.0,
                          "sybil_stealth_level": 0, "rogue_tac_mode": "legacy_max_plus_7", "label_policy": "legacy_geometric"},
                      "propagation": {"uma_los_equation": "legacy_single_slope"}}


SCHEDULE_STREAM_INDEX = 10     # position of the appended "schedule" stream in generator.STREAMS (append-only)


def randomized_schedule(seed: int, duration_s: int, interval_s: int, events_per_kind: int = 1,
                        min_gap_s: float = 0.0) -> list["ScenarioSpec"]:
    """Seeded, shuffled, non-overlapping event schedule (opt-in). Removes the fixed time-of-run label proxy.

    Kinds come from the `standard` preset, repeated `events_per_kind` times and shuffled; durations are the preset
    fractions x U(0.7, 1.3), scaled down so events fill at most 80% of the usable run; gaps are a seeded Dirichlet split
    of the slack, each at least `min_gap_s` (set it above an EP-T embargo). A clean margin of max(120 s, 5%) is kept at
    both ends. RNG: SeedSequence(seed, spawn_key=(SCHEDULE_STREAM_INDEX,)), independent of all simulation streams.
    """
    rng = np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(SCHEDULE_STREAM_INDEX,)))
    base = {k: d for k, _, d in PRESETS["standard"]}
    kinds = [k for k, _, _ in PRESETS["standard"]] * events_per_kind
    kinds = [kinds[i] for i in rng.permutation(len(kinds))]
    durs = np.array([base[k] * duration_s * rng.uniform(0.7, 1.3) for k in kinds])
    margin = max(120.0, 0.05 * duration_s)
    usable = duration_s - 2 * margin
    n_gaps = len(kinds) + 1
    budget = min(0.8 * usable, usable - n_gaps * min_gap_s)
    if budget <= 0:
        raise ValueError(f"duration_s={duration_s} cannot fit {len(kinds)} events with min_gap_s={min_gap_s}")
    if durs.sum() > budget:
        durs *= budget / durs.sum()
    if durs.min() < interval_s * 6:
        raise ValueError(f"duration_s={duration_s} is too short for {len(kinds)} events (shortest would be "
                         f"{durs.min():.0f}s < {interval_s * 6}s); increase duration or reduce events_per_kind")
    durs = np.floor(durs).astype(int)
    slack = usable - durs.sum()
    floor_gap = max(min_gap_s, 0.25 * slack / n_gaps)
    gaps = floor_gap + rng.dirichlet(np.ones(n_gaps)) * max(slack - n_gaps * floor_gap, 0.0)
    t, out = margin + gaps[0], []
    for k, d, g in zip(kinds, durs, gaps[1:]):
        out.append(ScenarioSpec(kind=k, start_s=int(t), duration_s=int(d)))
        t += d + g
    return out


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
    # UMa LOS equation: "legacy_single_slope" = v0.2 behaviour (default, unchanged output);
    # "tr38901_two_slope" = TR 38.901 Table 7.4.1-1 with breakpoint (hUT <= 13 m only).
    uma_los_equation: Literal["legacy_single_slope", "tr38901_two_slope"] = "legacy_single_slope"

    @model_validator(mode="after")
    def _uma_supported(self):
        if self.uma_los_equation == "tr38901_two_slope" and self.model == "uma_3gpp":
            if not (1.0 < self.ut_height_m <= 13.0):
                raise ValueError("tr38901_two_slope supports 1 m < ut_height_m <= 13 m "
                                 "(stochastic effective environment height for taller UTs is not implemented)")
            if not self.bs_height_m > 1.0:
                raise ValueError("bs_height_m must exceed the effective environment height (1 m)")
        return self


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
    # ---- v0.4 opt-in realism options (defaults reproduce earlier output bit for bit) ----
    schedule: Literal["fixed", "randomized"] = "fixed"          # randomized: seeded shuffled event schedule
    events_per_kind: int = Field(1, ge=1, le=8)                 # > 1 requires schedule="randomized"
    schedule_min_gap_s: float = Field(0.0, ge=0)                # minimum spacing of randomized events
    sybil_stealth_level: Literal[0, 1, 2] = 0                   # 0 legacy (artifact-prone); 1 realistic; 2 weaker coordination
    rogue_tac_mode: Literal["legacy_max_plus_7", "random_unused"] = "legacy_max_plus_7"
    label_policy: Literal["legacy_geometric", "evidence_strict"] = "legacy_geometric"
    propagation: PropagationConfig = Field(default_factory=PropagationConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    mobility: MobilityConfig = Field(default_factory=MobilityConfig)
    scenarios: list[ScenarioSpec] | None = None
    config_schema_version: int = 2

    @model_validator(mode="after")
    def _fill_scenarios(self):
        if self.events_per_kind > 1 and self.schedule != "randomized":
            raise ValueError("events_per_kind > 1 requires schedule='randomized'")
        if self.scenarios is None and self.schedule == "randomized":
            self.scenarios = randomized_schedule(self.seed, self.duration_s, self.interval_s, self.events_per_kind,
                                                 self.schedule_min_gap_s)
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
        """Stable config fingerprint. Fields added after v0.2 are omitted while at their default value, so
        hashes of v0.2-era configs are unchanged (test-pinned); setting such a field changes the hash."""
        d = json.loads(self.model_dump_json())
        for section, fields in _POST_V02_DEFAULTS.items():
            target = d if section == "" else d.get(section, {})
            for key, default in fields.items():
                if target.get(key) == default:
                    target.pop(key, None)
        return hashlib.sha256(json.dumps(d, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()[:16]

    @classmethod
    def from_json(cls, path: str | Path) -> "SimConfig":
        return cls.model_validate(json.loads(Path(path).read_text()))
