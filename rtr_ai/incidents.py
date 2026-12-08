"""Group scored reports into incidents an analyst can act on.

An incident is per (kind, cell). It opens when a report reaches the "elevated" threshold, becomes "high" only when
reports from at least two independent devices are elevated and the peak reaches the high threshold (one phone alone
is never enough for "high"), and closes after a quiet period. Every incident carries its reasons, the alternative
benign explanations an analyst should rule out, and the record keys of its evidence.
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field

ALTERNATIVES = {
    "reference": "reference data (OpenCellID) is incomplete or outdated; a newly deployed legitimate cell",
    "new_cell": "a newly deployed or temporarily activated legitimate cell (events, small cells, maintenance)",
    "identity": "operator re-planning (PCI/TAC changes happen during network optimisation)",
    "spatial": "GPS error, indoor/tunnel positioning, or a long-range cell seen at the edge of coverage",
    "mobility": "devices moving together along one road (the observed area follows them, not the cell)",
    "downgrade": "4G/5G coverage hole, network outage, or a phone set to 2G-only",
    "neighbours": "different floor / indoor environment, or a neighbour-list change after re-planning",
    "signal": "device very close to a legitimate site or a repeater",
    "anomaly": "unusual but legitimate radio conditions not yet seen by this deployment",
    "reporter": "a phone with a broken clock or a buggy collector app",
    "duplicate_identity": "a device or scanner misreporting PCI/TAC, an operator re-planning a cell mid-window, or two "
                          "legitimate cells reusing an identity across a border",
    "overshadow": "heavy load or external interference on the channel (events, faulty equipment) that also degrades SINR",
}


@dataclass
class Incident:
    id: str
    kind: str                       # "infrastructure" | "reporter_integrity"
    cell: tuple
    opened_t: float
    last_t: float
    level: str = "elevated"
    peak: float = 0.0
    n_reports: int = 0
    devices: set = field(default_factory=set)
    hot_devices: set = field(default_factory=set)
    reasons: Counter = field(default_factory=Counter)
    detectors: Counter = field(default_factory=Counter)
    evidence_keys: list = field(default_factory=list)
    lat_sum: float = 0.0
    lon_sum: float = 0.0
    n_loc: int = 0
    status: str = "open"            # open | closed (engine) ; analyst status is stored separately

    def to_dict(self) -> dict:
        tech, mcc, mnc, cid = self.cell
        dets = [d for d, _ in self.detectors.most_common()]
        return {
            "incident_id": self.id, "kind": self.kind, "level": self.level, "status": self.status,
            "technology": tech, "mcc": mcc, "mnc": mnc, "cell_id": cid,
            "opened_t": self.opened_t, "last_t": self.last_t, "peak_score": round(self.peak, 4),
            "n_reports": self.n_reports, "n_devices": len(self.devices), "n_devices_elevated": len(self.hot_devices),
            "lat": self.lat_sum / self.n_loc if self.n_loc else None, "lon": self.lon_sum / self.n_loc if self.n_loc else None,
            "detectors": dict(self.detectors), "reasons": [r for r, _ in self.reasons.most_common(6)],
            "alternative_explanations": [ALTERNATIVES[d] for d in dets if d in ALTERNATIVES][:4],
            "evidence_record_keys": self.evidence_keys[-50:],
            "summary": self.summary(),
        }

    def summary(self) -> str:
        tech, mcc, mnc, cid = self.cell
        what = ("Reports about this cell look fabricated or coordinated" if self.kind == "reporter_integrity"
                else "Suspicious cell")
        return (f"{what}: {tech} {mcc}-{mnc} cell {cid}. Peak score {self.peak:.2f} from {self.n_reports} reports by "
                f"{len(self.devices)} device(s) ({len(self.hot_devices)} elevated). This is risk evidence for an analyst "
                f"to verify, not proof of a malicious base station.")


class IncidentManager:
    def __init__(self, elevated=0.5, high=0.7, min_devices_high=2, timeout_s=1800.0, prefix="inc"):
        self.elevated, self.high, self.min_dev, self.timeout = elevated, high, min_devices_high, timeout_s
        self.open: dict[tuple, Incident] = {}
        self.history: list[Incident] = []            # every incident ever opened (bounded)
        self._ids = itertools.count(1)
        self.prefix = prefix
        self._new_id = None                          # optional callable(kind, cell, t) -> stable id

    def observe(self, r, score: float, kind: str, ev: dict) -> tuple[Incident | None, str | None]:
        """Returns (incident, change) where change is 'opened' | 'escalated' | 'updated' | None."""
        key = (kind, r.cell)
        inc = self.open.get(key)
        if inc is not None and r.t - inc.last_t > self.timeout:
            inc.status = "closed"
            del self.open[key]
            inc = None
        hot = score >= self.elevated
        if inc is None and not hot:
            return None, None
        change = "updated"
        if inc is None:
            iid = self._new_id(kind, r.cell, r.t) if self._new_id else f"{self.prefix}-{next(self._ids):06d}"
            inc = Incident(iid, kind, r.cell, r.t, r.t)
            self.open[key] = inc
            self.history.append(inc)
            if len(self.history) > 10000:
                del self.history[:-10000]
            change = "opened"
        inc.n_reports += 1
        inc.devices.add(r.device)
        if hot:
            inc.last_t = r.t
            inc.hot_devices.add(r.device)
            inc.evidence_keys.append(r.key)
            if len(inc.evidence_keys) > 500:
                del inc.evidence_keys[:-500]
            for name, e in ev.items():
                if e.available and e.score > 0.05:
                    inc.detectors[name] += 1
                    if e.reason:
                        inc.reasons[e.reason if len(e.reason) < 160 else e.reason[:157] + "..."] += 1
            if r.located:
                inc.lat_sum += r.lat
                inc.lon_sum += r.lon
                inc.n_loc += 1
        inc.peak = max(inc.peak, score)
        if inc.level != "high" and inc.peak >= self.high and len(inc.hot_devices) >= self.min_dev:
            inc.level = "high"
            if change != "opened":
                change = "escalated"
        return inc, change

    def expire(self, now_t: float) -> list[Incident]:
        out = []
        for k, inc in list(self.open.items()):
            if now_t - inc.last_t > self.timeout:
                inc.status = "closed"
                out.append(inc)
                del self.open[k]
        return out
