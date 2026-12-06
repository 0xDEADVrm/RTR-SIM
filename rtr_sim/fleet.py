"""Virtual device fleet: mobility, device profiles, reporting behaviour."""
from __future__ import annotations

import uuid

import numpy as np

from .config import SimConfig

NS = uuid.UUID("a1b2c3d4-0000-4000-8000-00000000727c")

# name, android, api, rsrp bias dB, rsrq supported, rssnr supported, neighbours supported, weight
PROFILES = [
    ("class_a_flagship", 14, 34, 0.0, True, True, True, 0.25),
    ("class_b_midrange", 13, 33, -1.5, True, True, True, 0.25),
    ("class_c_budget", 12, 31, 2.0, True, False, True, 0.20),
    ("class_d_legacy", 11, 30, -3.0, False, False, True, 0.10),
    ("class_e_restricted", 13, 33, 0.5, True, True, False, 0.10),
    ("class_f_new", 15, 35, 0.5, True, True, True, 0.10),
]
MOBILITY = ["stationary", "pedestrian", "vehicle"]


class Fleet:
    def __init__(self, cfg: SimConfig, rng):
        D, R = cfg.n_devices, cfg.city_radius_m
        self.n, self.R = D, R
        r, a = R * np.sqrt(rng.random(D)), rng.random(D) * 2 * np.pi
        self.pos = np.c_[r * np.cos(a), r * np.sin(a)]
        self.mclass = rng.choice(3, D, p=[0.3, 0.4, 0.3])
        ped, veh = rng.uniform(1.0, 1.6, D), rng.uniform(5.0, 14.0, D)
        self.speed = np.select([self.mclass == 0, self.mclass == 1], [0.0, ped], veh)
        self.heading = rng.random(D) * 2 * np.pi
        self.turn_sigma = np.where(self.mclass == 1, 0.25, 0.12)
        self.indoor_loss = np.select([self.mclass == 0, self.mclass == 1],
                                     [rng.uniform(8, 18, D), rng.uniform(0, 3, D)], rng.uniform(4, 8, D))
        p = np.array([q[7] for q in PROFILES])
        self.prof = rng.choice(len(PROFILES), D, p=p / p.sum())
        self.bias = np.array([PROFILES[i][3] for i in self.prof]) + rng.normal(0, 0.7, D)
        self.rsrq_ok = np.array([PROFILES[i][4] for i in self.prof])
        self.rssnr_ok = np.array([PROFILES[i][5] for i in self.prof])
        self.nb_ok = np.array([PROFILES[i][6] for i in self.prof])
        self.android = np.array([PROFILES[i][1] for i in self.prof])
        self.api = np.array([PROFILES[i][2] for i in self.prof])
        self.dclass = np.array([PROFILES[i][0] for i in self.prof])
        self.perm = rng.choice(["fine", "coarse", "denied"], D, p=[0.55, 0.40, 0.05])
        self.loc_sigma = np.where(self.perm == "fine", 15.0, 300.0)
        self.phase = rng.uniform(0, cfg.interval_s, D)
        self.is_sybil = np.zeros(D, dtype=bool)
        self.ids = np.array(["dev-" + uuid.uuid5(NS, f"{cfg.seed}:dev:{i}").hex[:12] for i in range(D)])

    def step(self, dt: float, rng) -> None:
        self.heading = self.heading + rng.normal(0, 1, self.n) * self.turn_sigma
        self.pos = self.pos + (self.speed * dt)[:, None] * np.c_[np.cos(self.heading), np.sin(self.heading)]
        out = np.hypot(self.pos[:, 0], self.pos[:, 1]) > 0.97 * self.R
        back = np.arctan2(-self.pos[:, 1], -self.pos[:, 0]) + rng.normal(0, 0.4, self.n)
        self.heading = np.where(out, back, self.heading)
