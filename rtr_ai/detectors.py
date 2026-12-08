"""Evidence detectors. Each returns Evidence(score in [0, 1], available, reason). They read the engine state as it was
BEFORE the current report (causal), and none uses absolute time, device identity or labels.

Infrastructure evidence (is something wrong with this cell?):
  reference    cell missing from / inconsistent with OpenCellID or operator reference data
  new_cell     cell this deployment has (almost) never seen
  identity     established cell suddenly reports another PCI/channel/TAC; or PCI confusion in the neighbour list
  spatial      report far from where this cell is normally observed
  mobility     the area where a cell is observed is moving (a cell on wheels)
  downgrade    4G/5G -> 2G while other devices nearby stay on 4G/5G, with a strong 2G signal
  neighbours   neighbour set unlike the cell's established neighbourhood
  signal       unusually strong signal for this cell
Reporter evidence (is this *report* trustworthy?):
  reporter     quarantined rate, bad clock, frozen measurements, clock-synchronised reports from several devices
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geo import dist_m
from .state import CellProfile, DeviceState, Report

ESTABLISHED = 20


@dataclass
class Evidence:
    score: float
    available: bool
    reason: str = ""


NA = lambda why: Evidence(0.0, False, why)     # noqa: E731


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def reference(r: Report, ref, nov: Evidence | None = None) -> Evidence:
    if ref is None or not len(ref) or not ref.covers(r.mcc, r.mnc):
        return NA("no reference data for this operator")
    hit = ref.get(*r.cell)
    if hit is None:
        # Crowd reference data is incomplete: absence alone is weak. It is strong only for a cell that ALSO appeared
        # recently in an area whose coverage this deployment already knows.
        fresh = nov is not None and nov.available and nov.score > 0
        return Evidence(0.6 if fresh else 0.15, True, "cell is not in the reference data for this operator"
                        + (" and appeared only recently in this area" if fresh else ""))
    s, why = 0.0, []
    if hit.recent_only:
        s, why = 0.4, ["reference entry was added only recently (crowd entries are easy to plant)"]
    if r.located:
        d = dist_m(r.lat, r.lon, hit.lat, hit.lon)
        allowed = max(3 * hit.range_m, 2000.0) + r.acc
        if d > allowed:
            s = max(s, _clip(0.5 + 0.5 * (d - allowed) / allowed))
            why.append(f"observed {d / 1000:.1f} km from its reference position (allowed {allowed / 1000:.1f} km)")
    return Evidence(s, True, "; ".join(why))


def novelty(r: Report, prof: CellProfile | None, area, seen_total: int, warmup: int, t0: float) -> Evidence:
    """A cell that appears in an area whose coverage is already well known. In a fresh deployment every cell is new,
    so novelty is judged only where the tile is established (enough reports over enough time)."""
    if seen_total < warmup:
        return NA(f"warming up ({seen_total}/{warmup} reports)")
    if area is None or not area.established(r.t):
        return NA("area coverage not yet established")
    if prof is not None and prof.first_t - t0 < 600:
        return Evidence(0.0, True)        # known since the deployment started
    n = prof.n if prof is not None else 0
    age = (r.t - prof.first_t) if prof is not None else 0.0
    if n >= 200 or age > 6 * 3600:
        return Evidence(0.0, True)
    s = 0.6 * (1 - min(n, 200) / 200) ** 0.5
    return Evidence(s, True, f"cell appeared in a known area {age / 60:.0f} min ago ({n} reports so far)")


new_cell = novelty


def identity(r: Report, prof: CellProfile | None, owner=None) -> Evidence:
    s, why = 0.0, []
    if owner is not None:
        (_, _, _, ocid), k = owner
        s = 0.85
        why.append(f"PCI {r.pci} on channel {r.earfcn} belongs here to established cell {ocid} ({k} reports), "
                   f"now announced with a different cell identity")
    if prof is not None and prof.n >= ESTABLISHED:
        for name, c, v in (("PCI", prof.pci, r.pci), ("channel", prof.earfcn, r.earfcn), ("TAC/LAC", prof.tac, r.tac)):
            dom, share = prof.dominant(c)
            if v is not None and dom is not None and share >= 0.9 and v != dom:
                s = max(s, 0.8)
                why.append(f"{name} {v} differs from the established {dom} ({share:.0%} of {prof.n} reports)")
    if r.pci is not None and r.neighbours:
        for nb in r.neighbours:
            if nb.technology == r.technology and nb.pci == r.pci and (nb.earfcn is None or r.earfcn is None or nb.earfcn == r.earfcn):
                s = max(s, 0.3)
                why.append(f"a neighbour on the same channel also uses PCI {r.pci} (PCI confusion: a clone signature, "
                           f"but also a network-planning flaw)")
                break
    if r.pci is None and (prof is None or prof.n < ESTABLISHED) and owner is None:
        return NA("no PCI and no established profile")
    return Evidence(s, True, "; ".join(why))


def spatial(r: Report, prof: CellProfile | None) -> Evidence:
    if prof is None or prof.cx.n < 15 or not r.located:
        return NA("cell location profile not established or report not located")
    x, y = prof.xy(r.lat, r.lon)
    d = math.hypot(x - prof.cx.mean, y - prof.cy.mean)
    scale = max(prof.spread_m(), 250.0) + r.acc
    z = d / scale
    return Evidence(_clip((z - 2.5) / 2.5), True, f"report {d:.0f} m from where this cell is usually seen ({z:.1f}x its spread)" if z > 2.5 else "")


def mobility(r: Report, prof: CellProfile | None) -> Evidence:
    """A fixed cell is observed around one place; a cell on wheels is observed around a place that moves. Compares
    where the cell was observed in the oldest and newest 3 minutes of the last 15, using several devices."""
    if prof is None or len(prof.recent) < 10:
        return NA("not enough located history")
    rec = prof.recent
    if rec[-1][0] - rec[0][0] < 360:
        return NA("located history shorter than 6 min")
    t0, t1 = rec[0][0], rec[-1][0]
    old = [p for p in rec if p[0] <= t0 + 180]
    new = [p for p in rec if p[0] >= t1 - 180]
    if len(old) < 3 or len(new) < 3 or len({p[3] for p in old}) < 2 or len({p[3] for p in new}) < 2:
        return NA("too few devices at the ends of the window")
    ox, oy = np.mean([p[1] for p in old]), np.mean([p[2] for p in old])
    nx, ny = np.mean([p[1] for p in new]), np.mean([p[2] for p in new])
    shift = math.hypot(nx - ox, ny - oy)
    spread = max(prof.spread_m(), 300.0)
    s = _clip((shift / (2.5 * spread)) - 1.0)
    return Evidence(s, True, f"the area where this cell is observed moved {shift:.0f} m in {(t1 - t0) / 60:.0f} min "
                             f"(usual spread {spread:.0f} m)" if s > 0 else "")


def downgrade(r: Report, dev: DeviceState | None, others: dict[str, str]) -> Evidence:
    if r.technology != "GSM":
        return Evidence(0.0, True)
    s, why = 0.0, []
    transition = dev is not None and dev.last_tech in ("LTE", "NR") and dev.last_t is not None and r.t - dev.last_t <= 180
    n_o = len(others)
    share = sum(1 for v in others.values() if v in ("LTE", "NR")) / n_o if n_o else 0.0
    context = n_o >= 3 and share >= 0.7
    if transition:
        s, why = 0.5, [f"device dropped from {dev.last_tech} to 2G"]
    if context:
        s = s + 0.3 if transition else 0.4
        why.append(f"{share:.0%} of {n_o} other devices nearby stay on 4G/5G")
    if r.rsrp is not None and r.rsrp >= -70 and (transition or context):
        s += 0.2
        why.append(f"unusually strong 2G signal ({r.rsrp:.0f} dBm)")
    return Evidence(_clip(s), True, "; ".join(why))


def neighbours(r: Report, prof: CellProfile | None) -> Evidence:
    if prof is None or prof.n < ESTABLISHED or prof.nb_reports < 10 or len(r.neighbours) < 2:
        return NA("neighbourhood not established")
    learned = {k for k, c in prof.nb_pci.items() if c >= 0.05 * prof.nb_reports}
    cur = {(nb.pci, nb.earfcn) for nb in r.neighbours if nb.pci is not None}
    if not learned or not cur:
        return NA("no neighbour PCIs")
    j = len(learned & cur) / len(learned | cur)
    s = 0.6 * _clip((0.15 - j) / 0.15)
    return Evidence(s, True, f"neighbour list overlaps the cell's usual neighbourhood by only {j:.0%}" if s > 0 else "")


def signal(r: Report, prof: CellProfile | None) -> Evidence:
    if prof is None or prof.level.n < 30 or r.rsrp is None:
        return NA("signal profile not established")
    z = prof.level.z(r.rsrp)
    s = _clip((z - 2.5) / 2.5, 0, 0.6)
    return Evidence(s, True, f"signal {r.rsrp:.0f} dBm is {z:.1f} sd above this cell's usual level" if s > 0 else "")


def reporter(r: Report, dev: DeviceState | None, prof: CellProfile | None, dev_states: dict) -> Evidence:
    s, why = 0.0, []
    if r.quarantined:
        s, why = 0.5, ["report rate faster than physically plausible for one stream"]
    if r.clock_quality == "bad":
        s = max(s, 0.3)
        why.append("device clock far from server time")
    if dev is not None and r.pci is not None:
        flips = [t for t, c in dev.pci_flips if r.t - t <= 600 and c == r.cell]
        if dev.last_pci is not None and dev.last_pci[0] == r.cell and dev.last_pci[1] != r.pci:
            flips.append(r.t)
        if len(flips) >= 2:
            s = max(s, _clip(0.35 + 0.15 * len(flips), 0, 0.9))
            why.append(f"the same cell was reported with {len(flips) + 1} different PCIs by this device within 10 min "
                       f"(a real cell keeps its PCI)")
    if dev is not None and len(dev.last_levels) >= 5 and None not in (r.rsrp, r.rsrq, r.snr):
        cur = (r.rsrp, r.rsrq, r.snr)
        if all(v == cur for v in list(dev.last_levels)[-5:]):
            s = max(s, 0.6)
            why.append("identical RSRP, RSRQ and SNR in 6 consecutive reports (replayed or frozen measurements)")
    if prof is not None and len(prof.recent) >= 6:
        latest = {}
        for t, _, _, d in prof.recent:
            if r.t - t <= 120:
                latest[d] = t
        latest[r.device] = r.t
        if len(latest) >= 6:
            per = {}
            for d in latest:
                st = dev_states.get(d)
                if st is not None and len(st.intervals) >= 3:
                    per[d] = float(np.median(st.intervals))
            P = float(np.median(list(per.values()))) if per else 0.0
            ang = []
            if P > 0:
                for d, p in per.items():       # offsets relative to THIS report: no large-epoch phase drift
                    if abs(p - P) <= 0.1 * P:
                        ang.append(2 * math.pi * (((latest[d] - r.t) % P) / P))
            n = len(ang)
            if n >= 6:
                R = abs(np.mean(np.exp(1j * np.array(ang))))
                pval = math.exp(-n * R * R)          # Rayleigh test: independent phones have independent phases
                if pval < 1e-3:
                    s = max(s, _clip(0.5 + 0.1 * (-math.log10(pval) - 3), 0, 0.9))
                    why.append(f"reports from {n} devices on this cell share one clock phase (Rayleigh p={pval:.1e}): "
                               f"coordinated reporting")
    return Evidence(s, True, "; ".join(why))
