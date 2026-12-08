"""The real-time engine: one report in, one scored assessment out (plus incident changes).

Strictly causal and single-threaded: every detector reads state built from EARLIER reports only, then the report is
folded into the state. Feeding the same reports in the same order always gives the same scores (deterministic), which
is what lets the live service rebuild its state from the database after a restart.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import detectors as D
from .fusion import INFRA, LearnedFusion, noisy_or, vector
from .geo import tile
from .incidents import IncidentManager
from .ml import OnlineIForest, features
from .state import AreaWindow, CellProfile, DeviceState, Neighbour, Report


@dataclass
class EngineConfig:
    warmup_reports: int = 500             # new-cell novelty is judged only after this many reports overall
    ml_enabled: bool = True
    ml_warmup: int = 2000                 # low-risk reports before the Isolation Forest starts scoring
    ml_refit_every: int = 5000
    ml_train_max_risk: float = 0.2        # only reports below this rule risk are used as "normal" training data
    ml_seed: int = 0
    elevated: float = 0.5
    high: float = 0.7
    min_devices_high: int = 2
    incident_timeout_s: float = 1800.0
    max_cells: int = 200_000              # memory bound (least recently seen cells are evicted)
    max_devices: int = 100_000
    fit_max_risk: float = 0.4             # only reports below this rule risk (and trusted) feed emitter fits / baselines
    identity_window_s: float = 30.0       # multi-observer duplicate-identity window
    duplicate_rule_c: bool = False        # residual-split rule: off, confounded by sector antenna lobes (see detectors)


@dataclass
class Assessment:
    key: object
    t: float
    device: str
    cell: tuple
    risk: float
    integrity: float
    anomaly: float | None
    evidence: dict
    incident: dict | None = None
    change: str | None = None
    fusion: str = "noisy-or"

    def top_reasons(self, n=3) -> list[str]:
        ev = sorted(((e.score, k, e.reason) for k, e in self.evidence.items() if e.available and e.reason), reverse=True)
        return [f"{k}: {r}" for s, k, r in ev[:n] if s > 0.05]

    def to_row(self) -> dict:
        return {"key": self.key, "t": self.t, "risk": round(self.risk, 4), "integrity": round(self.integrity, 4),
                "anomaly": None if self.anomaly is None else round(self.anomaly, 4),
                "evidence": {k: round(e.score, 3) for k, e in self.evidence.items() if e.available},
                "reasons": self.top_reasons(), "fusion": self.fusion,
                "incident_id": self.incident["incident_id"] if self.incident else None}


class Engine:
    def __init__(self, config: EngineConfig | None = None, reference=None, fusion: LearnedFusion | None = None):
        self.cfg = config or EngineConfig()
        self.ref = reference
        self.fusion = fusion
        self.cells: dict[tuple, CellProfile] = {}
        self.devs: dict[str, DeviceState] = {}
        self.areas: dict[tuple, AreaWindow] = {}
        self.seen = 0
        self.iforest = OnlineIForest(self.cfg.ml_warmup, self.cfg.ml_refit_every, seed=self.cfg.ml_seed)
        self.incidents = IncidentManager(self.cfg.elevated, self.cfg.high, self.cfg.min_devices_high,
                                         self.cfg.incident_timeout_s)
        self.last_t = -math.inf
        self.t0 = None                    # time of the first report this engine ever processed
        self.idwin: dict[tuple, deque] = {}   # cell identity -> recent observations from all observers (30 s)

    # ------------------------------------------------------------------------------------------------------------
    def evidence(self, r: Report) -> tuple[dict, np.ndarray, float | None]:
        if self.t0 is None:
            self.t0 = r.t
        prof, dev = self.cells.get(r.cell), self.devs.get(r.device)
        rd = prof.rsrp_residual(r) if prof is not None else None
        resid = rd[0] if rd is not None else None
        win = self.idwin.get(r.cell)
        if win is not None:
            while win and r.t - win[0]["t"] > self.cfg.identity_window_s:
                win.popleft()
        area = self.areas.get(tile(r.lat, r.lon)) if r.located else None
        others = area.others(r.device) if area is not None else {}
        nov = D.novelty(r, prof, area, self.seen, self.cfg.warmup_reports, self.t0)
        ev = {
            "reference": D.reference(r, self.ref, nov),
            "new_cell": nov,
            "identity": D.identity(r, prof, self._phys_owner(r)),
            "spatial": D.spatial(r, prof),
            "mobility": D.mobility(r, prof, young=prof is None or prof.first_t - self.t0 >= 600),
            "downgrade": D.downgrade(r, dev, others),
            "neighbours": D.neighbours(r, prof),
            "signal": D.signal(r, prof),
            "duplicate_identity": D.duplicate_identity(r, win, resid, rule_c=self.cfg.duplicate_rule_c),
            "overshadow": D.overshadow(r, prof, resid),
            "reporter": D.reporter(r, dev, prof, self.devs),
        }
        x = features(r, prof, dev)
        if self.cfg.ml_enabled:
            p = self.iforest.score(x)
            if p is None:
                ev["anomaly"] = D.NA("model warming up on this deployment's normal traffic")
            else:
                s = D._clip((p - 0.97) / 0.03)
                ev["anomaly"] = D.Evidence(s, True, f"radio pattern is rarer than {p:.1%} of this deployment's normal "
                                                    f"reports" if s > 0 else "")
        return ev, x, resid

    def _phys_owner(self, r: Report):
        """The established cell that owns this report's (technology, PCI, channel) around the report position, if
        it is a DIFFERENT cell identity: the signature of a clone announcing a known cell's physical identity."""
        if not r.located or r.pci is None:
            return None
        ti, tj = tile(r.lat, r.lon)
        best = None
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a = self.areas.get((ti + di, tj + dj))
                c = a.phys.get((r.technology, r.pci, r.earfcn)) if a is not None else None
                if not c:
                    continue
                for cell, k in c.items():
                    if cell != r.cell and k >= 20 and (best is None or k > best[1]):
                        best = (cell, k)
        if best is None:
            return None
        own = self.cells.get(r.cell)
        if own is not None and (own.n >= best[1] or own.first_t - self.t0 < 600):
            return None                   # this cell is established / known from the start: it is not the newcomer
        return best

    def process(self, r: Report, *, emit: bool = True) -> Assessment:
        ev, x, resid = self.evidence(r)
        rule_risk = noisy_or(ev, [k for k in INFRA if k != "anomaly"])
        if self.fusion is not None:
            risk, how = self.fusion.predict(vector(ev)), "learned (simulator-calibrated)"
        else:
            risk, how = noisy_or(ev, INFRA), "noisy-or"
        integrity = ev["reporter"].score
        risk *= 1.0 - 0.7 * integrity      # untrusted reports must not be able to raise infrastructure alarms (framing)
        a = Assessment(r.key, r.t, r.device, r.cell, risk, integrity, ev["anomaly"].score if "anomaly" in ev and
                       ev["anomaly"].available else None, ev, fusion=how)
        if emit:
            for kind, score, sub in (("infrastructure", risk, {k: v for k, v in ev.items() if k != "reporter"}),
                                     ("reporter_integrity", integrity, {"reporter": ev["reporter"]})):
                inc, change = self.incidents.observe(r, score, kind, sub)
                if change is not None and (a.change is None or change in ("opened", "escalated")):
                    a.incident, a.change = inc.to_dict(), change
        prof = self.cells.get(r.cell)
        if prof is not None and ev["mobility"].available and ev["mobility"].score > 0:
            prof.mob_fires.append(r.t)                # recorded after scoring: later reports see it (causal)
        if self.cfg.ml_enabled and rule_risk < self.cfg.ml_train_max_risk and integrity < 0.3:
            self.iforest.offer(x)
        self._update(r)
        trusted = integrity < 0.3
        win = self.idwin.get(r.cell)
        if win is None:
            win = self.idwin[r.cell] = deque(maxlen=400)
        win.append({"t": r.t, "device": r.device, "observer": r.observer_type, "trusted": trusted,
                    "lat": r.lat if r.located else None, "lon": r.lon if r.located else None,
                    "pci": r.pci, "ch": r.earfcn, "tac": r.tac, "resid": resid})
        prof = self.cells[r.cell]
        if ev["overshadow"].flag:
            prof.collapses.append((r.t, r.device))
        elif trusted and rule_risk < self.cfg.fit_max_risk:
            prof.add_fit_point(r)        # learned only from trusted, unremarkable reports: a rogue on the same identity
            prof.add_quality(r)          # must not be absorbed into the legitimate cell's model
        return a

    # ------------------------------------------------------------------------------------------------------------
    def _update(self, r: Report):
        self.seen += 1
        self.last_t = max(self.last_t, r.t)
        prof = self.cells.get(r.cell)
        if prof is None:
            if len(self.cells) >= self.cfg.max_cells:
                old = min(self.cells, key=lambda k: self.cells[k].last_t)
                del self.cells[old]
            prof = self.cells[r.cell] = CellProfile(r.t, (r.lat, r.lon) if r.located else None)
        prof.update(r)
        dev = self.devs.get(r.device)
        if dev is None:
            if len(self.devs) >= self.cfg.max_devices:
                old = min(self.devs, key=lambda k: self.devs[k].last_t or 0)
                del self.devs[old]
            dev = self.devs[r.device] = DeviceState()
        if dev.last_t is not None and r.t > dev.last_t:
            dev.intervals.append(r.t - dev.last_t)
        if dev.last_tech != r.technology:
            dev.rat_hist.append((r.t, r.technology))
        dev.gsm_run = dev.gsm_run + 1 if r.technology == "GSM" else 0
        dev.last_tech, dev.last_cell, dev.last_t = r.technology, r.cell, r.t
        if r.rsrp is not None:
            dev.last_levels.append((r.rsrp, r.rsrq, r.snr))
        if r.pci is not None:
            if dev.last_pci is not None and dev.last_pci[0] == r.cell and dev.last_pci[1] != r.pci:
                dev.pci_flips.append((r.t, r.cell))
            dev.last_pci = (r.cell, r.pci)
        if r.located:
            dev.last_pos.append((r.lat, r.lon))
            k = tile(r.lat, r.lon)
            area = self.areas.get(k)
            if area is None:
                area = self.areas[k] = AreaWindow(r.t)
            area.add(r.t, r.device, r.technology, r.cell, r.pci, r.earfcn)

    def emitter(self, cell) -> dict | None:
        """Estimated transmitter of one cell (a passive estimate, never a surveyed tower position), or None."""
        p = self.cells.get(cell)
        ll = p.emitter_latlon() if p is not None else None
        if ll is None:
            return None
        f = p.good_fit
        return {"technology": cell[0], "mcc": cell[1], "mnc": cell[2], "cell_id": cell[3],
                "est_tx_lat": round(ll[0], 6), "est_tx_lon": round(ll[1], 6), "fit_rmse_m": round(f.fit_rmse_m, 1),
                "pos_sigma_m": round(f.pos_sigma_m, 1), "sigma_db": round(f.sigma_db, 2),
                "path_loss_exponent": round(f.n, 2), "n_points": f.n_points, "n_ta": f.n_ta, "fit_seq": p.fit_seq}

    def emitters(self) -> list[dict]:
        return [e for e in (self.emitter(c) for c in list(self.cells)) if e is not None]

    def status(self) -> dict:
        return {"reports_seen": self.seen, "cells_tracked": len(self.cells), "devices_tracked": len(self.devs),
                "open_incidents": len(self.incidents.open), "warming_up": self.seen < self.cfg.warmup_reports,
                "anomaly_model": {"ready": self.iforest.ready, "training_samples": len(self.iforest.X),
                                  "fits": self.iforest.fits, "warmup": self.cfg.ml_warmup},
                "reference_cells": len(self.ref) if self.ref is not None else 0,
                "emitters_located": sum(1 for c in self.cells.values() if c.good_fit is not None),
                "fusion": "learned (simulator-calibrated)" if self.fusion is not None else "noisy-or"}


# ---------------------------------------------------------------------------------------------------------- adapters
def _f(v):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _i(v):
    v = _f(v)
    return None if v is None else int(v)


def level_of(tech, row) -> float | None:
    if tech == "GSM":
        return _f(row.get("rssi_dbm"))
    if tech == "UMTS":
        return _f(row.get("rscp_dbm"))
    if tech == "NR":
        return _f(row.get("ss_rsrp_dbm")) if _f(row.get("ss_rsrp_dbm")) is not None else _f(row.get("rsrp_dbm"))
    return _f(row.get("rsrp_dbm"))


def _channel(row):
    return next((v for v in (_i(row.get("earfcn")), _i(row.get("nrarfcn")), _i(row.get("uarfcn")), _i(row.get("arfcn")))
                 if v is not None), None)


def report_from_live(row: dict, nbs: list[dict] = ()) -> Report:
    """A row of RTR-LIVE `observations` (+ its `neighbours` rows) -> Report. Device time is used (the clock the
    report describes); quarantined / clock_quality come from the ingest integrity checks. For UMTS the physical id is
    the primary scrambling code (pci slot), the channel is the UARFCN and quality is Ec/No (rsrq slot)."""
    from datetime import datetime
    tech = row["technology"]
    ts = row["timestamp_utc"]
    t = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() if isinstance(ts, str) else float(ts)
    tac = _i(row.get("tac")) if _i(row.get("tac")) is not None else _i(row.get("lac"))
    neighbours = []
    for n in nbs:
        nt = n.get("technology") or tech
        npci = _i(n.get("psc")) if nt == "UMTS" else _i(n.get("pci"))
        neighbours.append(Neighbour(nt, npci, _channel(n), level_of(nt, n)))
    umts = tech == "UMTS"
    return Report(key=row.get("record_key"), t=t, device=str(row["device_id"]), source=row.get("source_type", ""),
                  technology=tech, mcc=str(row["mcc"]), mnc=str(row["mnc"]), cell_id=int(row["cell_id"]),
                  pci=_i(row.get("psc")) if umts else _i(row.get("pci")), earfcn=_channel(row), tac=tac,
                  rsrp=level_of(tech, row), rsrq=_f(row.get("ecno_db")) if umts else _f(row.get("rsrq_db")),
                  snr=_f(row.get("rssnr_db")) if _f(row.get("rssnr_db")) is not None else _f(row.get("ss_sinr_db")),
                  lat=_f(row.get("latitude")), lon=_f(row.get("longitude")), acc=_f(row.get("accuracy_m")),
                  dt_prev_ms=_f(row.get("dt_prev_ms")), quarantined=bool(row.get("quarantined") or 0),
                  clock_quality=row.get("clock_quality") or "unknown", neighbours=neighbours,
                  observer_type=row.get("observer_type") or ("simulator" if row.get("source_type") == "simulator" else None),
                  loc_source=row.get("location_source"), timing_advance=_i(row.get("timing_advance")),
                  scs_khz=_i(row.get("scs_khz")))


def reports_from_sim(obs, nbs) -> list[Report]:
    """RTR-SIM observations (+ neighbour observations), time-ordered. Reads no labels or ground truth."""
    groups = {}
    for n in nbs.itertuples(index=False):
        groups.setdefault(n.observation_id, []).append(n._asdict())
    o = obs.sort_values(["timestamp", "observation_id"], kind="stable")
    out = []
    for r in o.itertuples(index=False):
        d = r._asdict()
        d["record_key"] = r.observation_id
        d["timestamp_utc"] = r.timestamp.timestamp()
        d["source_type"] = "simulator"
        out.append(report_from_live(d, groups.get(r.observation_id, [])))
    return out
