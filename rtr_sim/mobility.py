"""Mobility engine: road-grid vehicles with intersection dwell, stop-and-go pedestrians."""
from __future__ import annotations

import numpy as np


def road_route(rng, S: float, R: float, speed: float, duration_s: int, turn_p=0.4, dwell_p=0.25):
    """Per-second trajectory of a vehicle on a Manhattan road grid (used for the mobile rogue cell)."""
    p = np.array([S * round(rng.uniform(-0.5 * R, 0.5 * R) / S), S * round(rng.uniform(-0.5 * R, 0.5 * R) / S)])
    axis, dirn, dwell = int(rng.integers(2)), int(rng.choice([-1, 1])), 0
    xs, ys = [p[0]], [p[1]]
    for _ in range(int(duration_s)):
        if dwell > 0:
            dwell -= 1
        else:
            left = speed
            while left > 1e-9:
                pos = p[axis]
                nxt = (np.floor(pos / S + 1e-9) + 1) * S if dirn > 0 else (np.ceil(pos / S - 1e-9) - 1) * S
                dist = abs(nxt - pos)
                if left < dist:
                    p[axis] += dirn * left
                    left = 0.0
                else:
                    p[axis], left = nxt, left - dist
                    if rng.random() < turn_p:
                        axis, dirn = 1 - axis, int(rng.choice([-1, 1]))
                    if rng.random() < dwell_p:
                        dwell, left = int(rng.integers(3, 20)), 0.0
            if np.hypot(*p) > 0.9 * R and p[axis] * dirn > 0:      # U-turn only when heading outward
                dirn = -dirn
        xs.append(p[0]); ys.append(p[1])
    return np.arange(len(xs), dtype=float), np.array(xs), np.array(ys)


class MobilityEngine:
    """Vectorised device movement. mclass: 0 stationary, 1 pedestrian, 2 vehicle."""

    def __init__(self, cfg, fleet, rng):
        self.c, self.R, self.f = cfg.mobility, cfg.city_radius_m, fleet
        D, S = fleet.n, self.c.road_spacing_m
        self.veh, self.ped = fleet.mclass == 2, fleet.mclass == 1
        self.axis, self.dirn = rng.integers(0, 2, D), rng.choice([-1, 1], D)
        self.vmax = rng.uniform(8, 14, D)
        self.v = np.where(self.veh, rng.uniform(4, 8, D), 0.0)
        self.dwell = np.zeros(D, int)
        self.paused, self.pause_left = np.zeros(D, bool), np.zeros(D, int)
        self.heading = rng.random(D) * 2 * np.pi
        self.ped_speed = rng.uniform(0.8, 1.6, D)
        self.building_loss = rng.uniform(8, 15, D)
        self.speed_cur = np.zeros(D)
        lmax = np.floor(0.9 * self.R / S) * S                       # outermost road line
        x, y = fleet.pos[:, 0].copy(), fleet.pos[:, 1].copy()       # snap vehicles onto the road grid
        fleet.pos[:, 1] = np.where(self.veh & (self.axis == 0), np.clip(np.round(y / S) * S, -lmax, lmax), y)
        fleet.pos[:, 0] = np.where(self.veh & (self.axis == 1), np.clip(np.round(x / S) * S, -lmax, lmax), x)

    def extra_loss(self) -> np.ndarray:
        """Pedestrians who pause are assumed to have entered a building."""
        return np.where(self.paused, self.building_loss, 0.0)

    def step(self, dt: float, rng) -> None:
        D, S, R, c = self.f.n, self.c.road_spacing_m, self.R, self.c
        r, r2, jit = rng.random((D, 6)), rng.random(D), rng.normal(0, 0.5, D)
        pos = self.f.pos.copy()
        # ---- vehicles on the road grid
        self.v = np.where(self.veh, np.clip(self.v + (r[:, 0] - 0.5) * 3.0, 3.0, self.vmax), 0.0)
        moving = self.veh & (self.dwell <= 0)
        self.dwell = np.maximum(self.dwell - 1, 0)
        along = np.where(self.axis == 0, pos[:, 0], pos[:, 1])
        other = np.where(self.axis == 0, pos[:, 1], pos[:, 0])
        new = along + self.dirn * self.v * dt * moving
        k0, k1 = np.floor(along / S), np.floor(new / S)
        cross = moving & (k0 != k1)
        line = np.maximum(k0, k1) * S
        rem = np.abs(new - line)
        turn = cross & (r[:, 1] < c.vehicle_turn_prob)
        stop = cross & ~turn & (r[:, 2] < c.intersection_dwell_prob)
        ndir = np.where(r[:, 3] < 0.5, -1, 1)
        along_n = np.where(turn, other + ndir * rem, np.where(stop, line, new))
        other_n = np.where(turn, line, other)
        axis_n = np.where(turn, 1 - self.axis, self.axis)
        dirn_n = np.where(turn, ndir, self.dirn)
        self.dwell = np.where(stop, 1 + (r[:, 4] * 3).astype(int), self.dwell)
        vx = np.where(axis_n == 0, along_n, other_n)
        vy = np.where(axis_n == 0, other_n, along_n)
        along_o = np.where(axis_n == 0, vx, vy)
        out_v = self.veh & (np.hypot(vx, vy) > 0.9 * R) & (along_o * dirn_n > 0)
        dirn_n = np.where(out_v, -dirn_n, dirn_n)
        veh_pos = np.c_[vx, vy]
        # ---- pedestrians: stop-and-go correlated random walk
        was = self.paused
        start = self.ped & ~was & (r[:, 5] < c.ped_pause_prob)
        self.pause_left = np.where(start, 2 + (r2 * 10).astype(int), np.where(was, self.pause_left - 1, 0))
        self.paused = start | (was & (self.pause_left > 0))
        walking = self.ped & ~start & ~was
        self.heading = self.heading + jit * walking
        ped_pos = pos + (self.ped_speed * dt * walking)[:, None] * np.c_[np.cos(self.heading), np.sin(self.heading)]
        out_p = self.ped & (np.hypot(ped_pos[:, 0], ped_pos[:, 1]) > 0.97 * R)
        self.heading = np.where(out_p, np.arctan2(-ped_pos[:, 1], -ped_pos[:, 0]) + jit, self.heading)
        self.f.pos = np.where(self.veh[:, None], veh_pos, np.where(self.ped[:, None], ped_pos, pos))
        self.axis, self.dirn = np.where(self.veh, axis_n, self.axis), np.where(self.veh, dirn_n, self.dirn)
        self.speed_cur = np.where(self.veh, self.v * moving, np.where(walking, self.ped_speed, 0.0))
