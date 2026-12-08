"""Scenario engine: realistic benign anomalies and simulated rogue-cell behaviours with traceable ground truth."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import KIND_CLASS, SimConfig
from .fleet import Fleet
from .mobility import road_route
from .network import GSM, INF, LTE, Network

PRECEDENCE = {"anomalous_benign": 0, "reporter_integrity": 1, "simulated_malicious": 2}
EVIDENCE_KINDS = {"cloned_parameters", "evasive_clone", "mobile_anomaly", "new_site"}  # labelled only if cell is seen
MAINT_AFTERMATH_S = 300.0


@dataclass
class Event:
    idx: int
    event_id: str
    kind: str
    label_class: str
    start_s: float
    end_s: float
    label_end_s: float
    radius: float
    params: dict
    center_at: Callable[[float], tuple[float, float]]
    targeted: np.ndarray | None = None
    sybil: np.ndarray | None = None
    frame_row: int | None = None
    frozen: np.ndarray | None = None
    rogue_cells: list[int] = field(default_factory=list)

    def active(self, t: float) -> bool:
        return self.start_s <= t < self.end_s

    def label_active(self, t: float) -> bool:
        return self.start_s <= t < self.label_end_s

    def _ramp(self, t):
        return max(0.0, min(1.0, (t - self.start_s) / 60, (self.end_s - t) / 60))

    def _w(self, t, xy):
        cx, cy = self.center_at(t)
        d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
        return d, np.clip((self.radius - d) / (0.3 * self.radius), 0, 1)

    def modifiers(self, t, dev_xy, rng):
        """Per-device attenuation (dB) applied to all cells / to LTE cells only."""
        z = np.zeros(len(dev_xy))
        if self.kind == "coverage_disturbance":
            return self._w(t, dev_xy)[1] * self.params["depth"] * self._ramp(t), z
        if self.kind == "downgrade_like":
            flap = rng.random(len(dev_xy)) < 0.12             # device briefly retries LTE
            return z, self.params["jam_db"] * self._w(t, dev_xy)[1] * self.targeted * (~flap)
        return z, z

    def load_add(self, t, cell_xy) -> np.ndarray:
        """Additional traffic load per cell (congestion surge)."""
        if self.kind != "congestion_surge" or not self.active(t):
            return 0.0
        return self._w(t, cell_xy)[1] * self.params["load_add"] * self._ramp(t)

    def affected(self, t, dev_xy) -> np.ndarray:
        """Candidate mask of devices whose observations belong to this event at time t."""
        D = len(dev_xy)
        if not self.label_active(t):
            return np.zeros(D, dtype=bool)
        if self.kind == "reporting_poisoning":
            return self.sybil.copy()
        m = self._w(t, dev_xy)[0] <= self.radius
        return m & self.targeted if self.kind == "downgrade_like" else m


def build_events(cfg: SimConfig, net: Network, fleet: Fleet, rng) -> list[Event]:
    events: list[Event] = []
    R, D, nc = cfg.city_radius_m, fleet.n, cfg.network
    lte_rows = [i for i, r in enumerate(net.rows) if r["rat"] == LTE and r["role"] == "legit"]
    legit_tacs = sorted({net.rows[i]["area"] for i in lte_rows})
    legit_lacs = sorted({r["area"] for r in net.rows if r["rat"] == GSM}) or [4000]
    legit_ch = sorted({net.rows[i]["channel"] for i in lte_rows})
    used_sites: set[int] = set()

    def rand_pt(frac):
        r, a = R * frac * np.sqrt(rng.random()), rng.random() * 2 * np.pi
        return float(r * np.cos(a)), float(r * np.sin(a))

    def pick_site():
        pool = net.sites[:cfg.n_sites]
        free = [s for s in pool if s["site_id"] not in used_sites] or pool
        s = free[int(rng.integers(len(free)))]
        used_sites.add(s["site_id"])
        return s

    for i, spec in enumerate(cfg.scenarios):
        P = lambda k, d: float(spec.params.get(k, d))
        s, e = float(spec.start_s), float(spec.start_s + spec.duration_s)
        kind, eid = spec.kind, f"evt-{i:03d}"
        ev = Event(i, eid, kind, KIND_CLASS[kind], s, e, e, P("radius", 450), {}, lambda t: (0.0, 0.0))

        if kind == "coverage_disturbance":
            c = rand_pt(0.7)
            ev.radius = P("radius", float(rng.uniform(350, 600)))
            ev.params = {"depth": P("depth", float(rng.uniform(14, 22))), "center": c}
            ev.center_at = lambda t, c=c: c

        elif kind == "congestion_surge":
            c = rand_pt(0.6)
            ev.radius = P("radius", float(rng.uniform(400, 700)))
            ev.params = {"load_add": P("load_add", float(rng.uniform(0.25, 0.4))), "center": c}
            ev.center_at = lambda t, c=c: c

        elif kind in ("maintenance", "cell_outage"):
            site = pick_site()
            c = (site["x"], site["y"])
            retune = kind == "maintenance" and P("retune", 1.0) > 0
            anr = P("anr_delay", nc.anr_delay_s)
            ev.radius = P("radius", 500)
            ev.label_end_s = e + (max(MAINT_AFTERMATH_S, anr) if retune else 60.0)
            ev.center_at = lambda t, c=c: c
            old = [j for j, r in enumerate(net.rows) if r["site_id"] == site["site_id"] and r["ev_code"] == -1]
            new_enb = net.new_enb(rng)
            for j in old:
                r = net.rows[j]
                r["t_off"] = s
                new = dict(r, t_on=e, t_off=INF, role="legit_replacement" if retune else "legit_restored",
                           ev_code=i, replaces=j, listed_from=(e + anr) if retune else 0.0)
                if retune and r["rat"] == LTE:
                    new["phys_id"] = (r["phys_id"] + int(rng.integers(1, 503))) % 504
                    if r["sector"] == 0 and r["cell_id"] % 256 < 10:      # first layer, sector 0 gets a new eNB id
                        new["cell_id"] = (new_enb << 8) | (r["cell_id"] % 256)
                net.rows.append(new)
            ev.params = {"site_id": site["site_id"], "cells_affected": len(old), "retune": retune, "center": c}

        elif kind == "new_site":
            for _ in range(200):
                c = rand_pt(0.8)
                if all(np.hypot(c[0] - q["x"], c[1] - q["y"]) >= 150 for q in net.sites):
                    break
            ev.radius, ev.label_end_s = P("radius", 500), e
            idx = net.add_site(rng, c[0], c[1], role="new_site", t_on=s, listed_from=e, ev_code=i,
                               layers=["B3", "B28"], has_gsm=False)
            ev.center_at = lambda t, c=c: c
            ev.params = {"site_id": len(net.sites) - 1, "n_cells": len(idx), "center": c}

        elif kind in ("cloned_parameters", "evasive_clone"):
            c0 = rand_pt(0.6)
            tj = min(lte_rows, key=lambda j: np.hypot(net.rows[j]["x"] - c0[0], net.rows[j]["y"] - c0[1]))
            t_ = net.rows[tj]
            a, dist = rng.random() * 2 * np.pi, float(rng.uniform(120, 220))
            ox, oy = t_["x"] + dist * np.cos(a), t_["y"] + dist * np.sin(a)
            evasive = kind == "evasive_clone"
            boost = P("boost_db", float(rng.uniform(0.5, 3.5) if evasive else rng.uniform(4, 9)))
            cell_id = t_["cell_id"] if evasive else (net.new_enb(rng) << 8) | int(rng.integers(0, 3))
            cid = net.add(rat=LTE, x=ox, y=oy, omni=True, eirp=t_["eirp"] - 8 + boost, area=t_["area"],
                          cell_id=cell_id, phys_id=t_["phys_id"], channel=t_["channel"], freq=t_["freq"],
                          bw=t_["bw"], prio=t_["prio"], t_on=s, t_off=e, load=0.5, is_rogue=True, ev_code=i,
                          role="rogue_evasive" if evasive else "rogue_clone", listed_from=INF)
            ev.rogue_cells = [cid]
            ev.center_at = lambda t, c=(ox, oy): c
            ev.params = {"cloned_from_cell_id": int(t_["cell_id"]), "boost_db": boost, "cell_id_collision": evasive,
                         "offset_m": dist, "center": (ox, oy)}

        elif kind == "mobile_anomaly":
            speed = P("speed_mps", float(rng.uniform(6, 12)))
            ta, xa, ya = road_route(rng, cfg.mobility.road_spacing_m, R, speed, int(spec.duration_s),
                                    cfg.mobility.vehicle_turn_prob, cfg.mobility.intersection_dwell_prob)
            ta = ta + s
            if rng.random() < 0.7:
                tac = int(rng.choice(legit_tacs))
            elif cfg.rogue_tac_mode == "random_unused":         # unknown to the baseline, but not a fixed constant
                tac = int(rng.integers(1000, 65000))
                while tac in legit_tacs:
                    tac = int(rng.integers(1000, 65000))
            else:
                tac = int(max(legit_tacs) + 7)                  # legacy default (identical constant in every seed)
            cid = net.add(rat=LTE, x=float(xa[0]), y=float(ya[0]), omni=True, eirp=P("eirp", float(26 + rng.uniform(0, 4))),
                          area=tac, cell_id=(net.new_enb(rng) << 8) | int(rng.integers(0, 3)),
                          phys_id=int(rng.integers(0, 504)), channel=int(rng.choice(legit_ch)),
                          t_on=s, t_off=e, mob=True, load=0.5, is_rogue=True, ev_code=i, role="rogue_mobile",
                          listed_from=INF)
            ch = net.rows[cid]["channel"]
            from .bands import BAND_OF_EARFCN, LTE_BANDS
            _, f, bw, prio = LTE_BANDS[BAND_OF_EARFCN[ch]]
            net.rows[cid].update(freq=f, bw=bw, prio=prio)
            net.tracks[cid] = (ta, xa, ya)
            ev.rogue_cells = [cid]
            ev.center_at = lambda t, ta=ta, xa=xa, ya=ya: (float(np.interp(t, ta, xa)), float(np.interp(t, ta, ya)))
            ev.params = {"speed_mps": speed, "route_start": (float(xa[0]), float(ya[0])), "road_following": True}

        elif kind == "downgrade_like":
            c = rand_pt(0.6)
            arfcn = int(rng.integers(1, 125))
            from .bands import gsm_freq_mhz
            cid = net.add(rat=GSM, x=c[0], y=c[1], omni=True, eirp=P("eirp", 60.0), area=int(rng.choice(legit_lacs)),
                          cell_id=net.new_gsm_cid(rng), phys_id=int(rng.integers(0, 64)), channel=arfcn,
                          freq=gsm_freq_mhz(arfcn), bw=0.2, t_on=s, t_off=e, is_rogue=True, ev_code=i,
                          role="rogue_2g", listed_from=INF)
            ev.rogue_cells = [cid]
            ev.targeted = rng.random(D) < P("target_fraction", 0.7)
            ev.radius = P("radius", 500)
            ev.center_at = lambda t, c=c: c
            ev.params = {"jam_db": P("jam_db", 60.0), "target_fraction": P("target_fraction", 0.7), "center": c}

        elif kind == "reporting_poisoning":
            n = int(P("n_sybil", min(20, max(2, D // 10))))
            idx = rng.choice(D, n, replace=False)
            fleet.is_sybil[idx] = True
            ev.sybil = np.zeros(D, dtype=bool)
            ev.sybil[idx] = True
            ev.frame_row = int(rng.choice(lte_rows))
            ev.frozen = np.full((D, 3), np.nan)
            fr = net.rows[ev.frame_row]
            ev.center_at = lambda t, c=(fr["x"], fr["y"]): c
            ev.params = {"n_sybil": n, "framed_cell_id": int(fr["cell_id"]),
                         "sybil_device_ids": [str(fleet.ids[j]) for j in sorted(idx)]}
        events.append(ev)
    return events
