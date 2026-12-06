"""Scenario events: controlled benign and malicious behaviours with traceable ground truth."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import KIND_CLASS, SimConfig
from .fleet import Fleet
from .network import GSM, INF, LTE, Network

PRECEDENCE = {"anomalous_benign": 0, "reporter_integrity": 1, "simulated_malicious": 2}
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

    def _w(self, t, dev_xy):
        cx, cy = self.center_at(t)
        d = np.hypot(dev_xy[:, 0] - cx, dev_xy[:, 1] - cy)
        return d, np.clip((self.radius - d) / (0.3 * self.radius), 0, 1)

    def modifiers(self, t, dev_xy, rng):
        """Per-device attenuation (dB) applied to all cells / to LTE cells only."""
        z = np.zeros(len(dev_xy))
        if self.kind == "coverage_disturbance":
            _, w = self._w(t, dev_xy)
            ramp = max(0.0, min(1.0, (t - self.start_s) / 60, (self.end_s - t) / 60))
            return w * self.params["depth"] * ramp, z
        if self.kind == "downgrade_like":
            _, w = self._w(t, dev_xy)
            flap = rng.random(len(dev_xy)) < 0.12        # device briefly retries LTE
            return z, self.params["jam_db"] * w * self.targeted * (~flap)
        return z, z

    def affected(self, t, dev_xy) -> np.ndarray:
        """Candidate mask of devices whose observations belong to this event at time t."""
        D = len(dev_xy)
        if not self.label_active(t):
            return np.zeros(D, dtype=bool)
        if self.kind == "reporting_poisoning":
            return self.sybil.copy()
        d, _ = self._w(t, dev_xy)
        m = d <= self.radius
        return m & self.targeted if self.kind == "downgrade_like" else m


def build_events(cfg: SimConfig, net: Network, fleet: Fleet, rng) -> list[Event]:
    events: list[Event] = []
    R, D = cfg.city_radius_m, fleet.n
    lte_rows = [i for i, r in enumerate(net.rows) if r["rat"] == LTE]
    legit_tacs = sorted({r["area"] for r in net.rows if r["rat"] == LTE})
    legit_lacs = sorted({r["area"] for r in net.rows if r["rat"] == GSM}) or [4000]
    legit_ch = sorted({r["channel"] for r in net.rows if r["rat"] == LTE})

    def rand_pt(frac):
        r, a = R * frac * np.sqrt(rng.random()), rng.random() * 2 * np.pi
        return float(r * np.cos(a)), float(r * np.sin(a))

    for i, spec in enumerate(cfg.scenarios):
        P = lambda k, d: float(spec.params.get(k, d))
        s, e = float(spec.start_s), float(spec.start_s + spec.duration_s)
        cls, eid = KIND_CLASS[spec.kind], f"evt-{i:03d}"
        ev = Event(i, eid, spec.kind, cls, s, e, e, P("radius", 450), {}, lambda t: (0.0, 0.0))

        if spec.kind == "coverage_disturbance":
            cx, cy = rand_pt(0.7)
            ev.radius = P("radius", float(rng.uniform(350, 600)))
            ev.params = {"depth": P("depth", float(rng.uniform(14, 22))), "center": (cx, cy)}
            ev.center_at = lambda t, c=(cx, cy): c

        elif spec.kind == "maintenance":
            site = net.sites[int(rng.integers(len(net.sites)))]
            cx, cy = site["x"], site["y"]
            ev.radius, ev.label_end_s = P("radius", 500), e + MAINT_AFTERMATH_S
            ev.center_at = lambda t, c=(cx, cy): c
            old = [j for j, r in enumerate(net.rows) if r["site_id"] == site["site_id"] and r["ev_code"] == -1]
            new_enb = net.new_enb(rng)
            for j in old:
                r = net.rows[j]
                r["t_off"] = s
                new = dict(r, t_on=e, t_off=INF, role="legit_replacement", ev_code=i)
                if r["rat"] == LTE:
                    new["phys_id"] = (r["phys_id"] + int(rng.integers(1, 503))) % 504
                    if r["sector"] == 0:
                        new["cell_id"] = (new_enb << 8) | 0
                net.rows.append(new)
            ev.params = {"site_id": site["site_id"], "cells_replaced": len(old), "center": (cx, cy)}

        elif spec.kind == "cloned_parameters":
            cx, cy = rand_pt(0.6)
            tj = min(lte_rows, key=lambda j: np.hypot(net.rows[j]["x"] - cx, net.rows[j]["y"] - cy))
            t_ = net.rows[tj]
            a = rng.random() * 2 * np.pi
            ox, oy = t_["x"] + 140 * np.cos(a), t_["y"] + 140 * np.sin(a)
            boost = P("boost_db", float(rng.uniform(4, 9)))
            cid = net.add(rat=LTE, x=ox, y=oy, omni=True, eirp=t_["eirp"] - 6 + boost, area=t_["area"],
                          cell_id=(net.new_enb(rng) << 8) | int(rng.integers(0, 3)), phys_id=t_["phys_id"],
                          channel=t_["channel"], t_on=s, t_off=e, load=0.5, is_rogue=True, ev_code=i,
                          role="rogue_clone")
            ev.rogue_cells = [cid]
            ev.center_at = lambda t, c=(ox, oy): c
            ev.params = {"cloned_from_cell_id": int(t_["cell_id"]), "boost_db": boost, "center": (ox, oy)}

        elif spec.kind == "mobile_anomaly":
            c0 = rand_pt(0.3)
            Rr, v = P("route_radius", float(rng.uniform(400, 800))), P("speed_mps", float(rng.uniform(6, 12)))
            phi = float(rng.random() * 2 * np.pi)
            tac = int(rng.choice(legit_tacs)) if rng.random() < 0.7 else int(max(legit_tacs) + 7)
            cid = net.add(rat=LTE, x=c0[0] + Rr * np.cos(phi), y=c0[1] + Rr * np.sin(phi), omni=True,
                          eirp=P("eirp", float(27 + rng.uniform(0, 4))), area=tac,
                          cell_id=(net.new_enb(rng) << 8) | int(rng.integers(0, 3)),
                          phys_id=int(rng.integers(0, 504)), channel=int(rng.choice(legit_ch)),
                          t_on=s, t_off=e, mob=True, mcx=c0[0], mcy=c0[1], mR=Rr, mom=v / Rr, mphi=phi,
                          load=0.5, is_rogue=True, ev_code=i, role="rogue_mobile")
            ev.rogue_cells = [cid]
            ev.center_at = lambda t, c=c0, Rr=Rr, w=v / Rr, ph=phi, s0=s: (
                c[0] + Rr * np.cos(ph + w * (t - s0)), c[1] + Rr * np.sin(ph + w * (t - s0)))
            ev.params = {"route_radius": Rr, "speed_mps": v, "route_center": c0}

        elif spec.kind == "downgrade_like":
            cx, cy = rand_pt(0.6)
            cid = net.add(rat=GSM, x=cx, y=cy, omni=True, eirp=P("eirp", 60.0), area=int(rng.choice(legit_lacs)),
                          cell_id=net.new_gsm_cid(rng), phys_id=int(rng.integers(0, 64)),
                          channel=int(rng.integers(1, 125)), t_on=s, t_off=e, is_rogue=True, ev_code=i,
                          role="rogue_2g")
            ev.rogue_cells = [cid]
            ev.targeted = rng.random(D) < P("target_fraction", 0.7)
            ev.radius = P("radius", 500)
            ev.center_at = lambda t, c=(cx, cy): c
            ev.params = {"jam_db": P("jam_db", 60.0), "target_fraction": P("target_fraction", 0.7), "center": (cx, cy)}

        elif spec.kind == "reporting_poisoning":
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
