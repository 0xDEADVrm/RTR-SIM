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
  signal       signal stronger than this cell's fitted path-loss curve predicts at the report's distance from the
               estimated transmitter (falls back to the cell's level distribution before a fit exists)
  duplicate_identity  two observers see one global cell identity behave like two transmitters (conflicting
               PCI / channel / TAC, or path-loss residuals that disagree by > 18 dB), within 30 s
  overshadow   SINR / RSRQ collapse while RSRP stays normal, on several devices: co-channel interference from an
               overlapping transmitter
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
    flag: bool = False          # detector-specific marker the engine records (overshadow: quality collapsed here)


NA = lambda why: Evidence(0.0, False, why)     # noqa: E731


def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def reference(r: Report, ref, nov: Evidence | None = None) -> Evidence:
    if ref is None or not len(ref) or not ref.covers(r.mcc, r.mnc):
        return NA("no reference data for this operator")
    hit = ref.get(*r.cell)
    if hit is None:
        # Absence from crowd reference data is weak on its own: OpenCellID is incomplete, and a legitimate new site is
        # absent too. The "new cell in an established area" signal lives in the novelty detector; keeping it there and
        # NOT restacking it here avoids double-counting the same fact (uncatalogued) into a false alarm on every
        # legitimate new or uncatalogued cell. A real attack trips an independent detector (clone, downgrade, mobility).
        return Evidence(0.15, True, "cell is not in the reference data for this operator (crowd data is incomplete)")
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


def _centroid_spread(pts):
    x, y = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
    cx, cy = float(x.mean()), float(y.mean())
    return cx, cy, float(np.sqrt(np.mean((x - cx) ** 2 + (y - cy) ** 2)))


def mobility(r: Report, prof: CellProfile | None, young: bool = True) -> Evidence:
    """A fixed cell is observed around one place; a cell on wheels is observed around a place that keeps moving.

    Splits the recent located reports (up to 15 min, at least 2.5 min) into three equal windows (old / middle / new).
    The cell counts as moving when the observation centroid travels far compared with how spread out the observing
    devices are WITHIN each window, and keeps going the same way (old -> middle -> new). The cell's all-time spread is
    not the scale: for a moving cell that spread already contains the motion, which hid it. A vehicle at 6-12 m/s
    covers 1-2 km in 3 minutes, so short windows are enough."""
    if prof is None or len(prof.recent) < 8:
        return NA("not enough located history")
    rec = prof.recent
    t0, t1 = rec[0][0], rec[-1][0]
    if t1 - t0 < 150:
        return NA("located history shorter than 2.5 min")
    third = (t1 - t0) / 3
    wins = [[p for p in rec if t0 + i * third <= p[0] <= t0 + (i + 1) * third] for i in range(3)]
    if any(len(w) < 2 for w in wins) or len({p[3] for p in rec}) < 3:
        return NA("too few reports per window or too few devices")
    (ax, ay, sa), (bx, by, sb), (cx, cy, sc) = (_centroid_spread(w) for w in wins)
    total = math.hypot(cx - ax, cy - ay)
    local = max((sa + sb + sc) / 3, 250.0)
    v1, v2 = (bx - ax, by - ay), (cx - bx, cy - by)
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    steady = n1 > 0 and n2 > 0 and (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2) > 0.3   # same general direction
    if not steady:
        return Evidence(0.0, True)
    # Calibrated on TRAINING seeds only (normal cells: 0.3% of judged reports reach ratio 1.75, 0.17% reach 2.0;
    # mobile rogues: 42% and 9%). A cell that appeared during the deployment and then moves is the threat: its score
    # starts at ratio 1.25 and is full at 2.0. A cell known since the deployment started almost never relocates, so
    # it needs far stronger evidence (starts at 2.0, full at 3.0) to keep short-window noise from becoming alerts.
    ratio = total / local
    s = _clip((ratio - 1.25) / 0.75) if young else _clip((ratio - 2.0) / 1.0)
    # Persistence: a moving cell keeps moving; a noisy window does not. Until mobility has fired for this cell at
    # least twice in the last 3 minutes, its score counts half.
    if s > 0 and sum(1 for t in prof.mob_fires if r.t - t <= 180) < 2:
        s *= 0.5
    return Evidence(s, True, f"the area where this cell is observed moved {total:.0f} m in {(t1 - t0) / 60:.0f} min, "
                             f"steadily in one direction (devices within each window spread {local:.0f} m)" if s > 0 else "")


def downgrade(r: Report, dev: DeviceState | None, others: dict[str, str]) -> Evidence:
    """Forced step-down to an older radio technology. Step-downs within 5 minutes are followed as ONE chain, so
    NR -> LTE -> UMTS -> GSM accumulates risk instead of each hop looking like an ordinary reselection."""
    rank = RAT_RANK.get(r.technology, 3)
    if rank >= 3:
        return Evidence(0.0, True)
    s, why = 0.0, []
    # the step-down happens at THIS report (previous report on a higher RAT within 3 min), as in v0.2
    step = dev is not None and dev.last_tech is not None and RAT_RANK.get(dev.last_tech, 0) > rank \
        and dev.last_t is not None and r.t - dev.last_t <= 180
    chain = [r.technology]
    if step:
        chain = [dev.last_tech, r.technology]
        for t, tech in reversed(list(dev.rat_hist)[:-1]):            # earlier RAT changes, newest first
            if r.t - t > 300 or RAT_RANK.get(tech, 0) <= RAT_RANK.get(chain[0], 0):
                break
            chain.insert(0, tech)
    top = max(RAT_RANK.get(t, 0) for t in chain)
    hops = len(chain) - 1
    n_o = len(others)
    higher = sum(1 for v in others.values() if RAT_RANK.get(v, 0) >= 3) / n_o if n_o else 0.0
    context = n_o >= 3 and higher >= 0.7
    base = 0.5 if r.technology == "GSM" else 0.35
    if step and top >= 3:
        s = base
        why.append(f"device stepped down {' -> '.join(chain)}" if hops > 1 else f"device dropped from {chain[0]} to "
                   f"{'2G' if r.technology == 'GSM' else '3G'}")
        if hops > 1:
            s += 0.1 * min(hops - 1, 2)
    if context:
        s = s + 0.3 if s > 0 else (0.4 if r.technology == "GSM" else 0.3)
        why.append(f"{higher:.0%} of {n_o} other devices nearby stay on 4G/5G")
    strong = (r.technology == "GSM" and r.rsrp is not None and r.rsrp >= -70) or \
             (r.technology == "UMTS" and r.rsrp is not None and r.rsrp >= -65)
    if strong and (step or context):
        s += 0.2
        why.append(f"unusually strong {'2G' if r.technology == 'GSM' else '3G'} signal ({r.rsrp:.0f} dBm)")
    if r.technology == "GSM" and dev is not None and dev.gsm_run >= 2 and context:
        # A real capture holds the device on 2G; a momentary reselection does not. Sustained 2G while nearby devices
        # keep 4G/5G raises confidence beyond the one-off drop.
        s += 0.15
        why.append(f"held on 2G for {dev.gsm_run + 1} consecutive reports while the area stays on 4G/5G")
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
    """Too strong for where the device is. With an emitter fit, the residual against the cell's own log-distance
    path-loss curve is used, so a phone standing under a legitimate tower (very strong, but expected there) is not
    flagged. Before a fit exists, falls back to the cell's level distribution."""
    if prof is not None and prof.good_fit is not None and prof.good_fit.n_points >= 30:
        rd = prof.rsrp_residual(r)
        if rd is not None:
            res, d = rd
            z = res / max(prof.good_fit.sigma_db, 4.0)
            s = _clip((z - 2.5) / 2.5, 0, 0.6)
            return Evidence(s, True, f"signal {r.rsrp:.0f} dBm is {res:.0f} dB stronger than this cell should be "
                                     f"{d:.0f} m from its estimated transmitter" if s > 0 else "")
    if prof is None or prof.level.n < 30 or r.rsrp is None:
        return NA("signal profile not established")
    z = prof.level.z(r.rsrp)
    s = _clip((z - 2.5) / 2.5, 0, 0.6)
    return Evidence(s, True, f"signal {r.rsrp:.0f} dBm is {z:.1f} sd above this cell's usual level" if s > 0 else "")


def duplicate_identity(r: Report, window, resid: float | None, rule_c: bool = False) -> Evidence:
    """Multi-observer check over the last 30 s of reports for the same global cell identity (technology, MCC, MNC,
    cell id) from OTHER, trusted observers (phones with low reporter-integrity risk, or licensed scanners).

      A  same identity with a different PCI or channel within 1 km             -> 0.90  (two transmitters, one id)
      B  same identity, PCI and channel but a different TAC/LAC within 1 km     -> 0.85
      C  devices within 400 m whose RSRP residuals against the cell's fitted path-loss curve split into two groups
         (>= 3 devices each) more than 18 dB apart, with a statistically clear gap      -> 0.85

    Rule C uses residuals, not raw RSRP: on normal simulated traffic 24.8% of same-cell phone pairs within 400 m and
    30 s differ by more than 18 dB in raw RSRP just from distance and fading. Comparing single pairs of residuals is
    still noise (it fired on 15% of normal reports), hence the group test. Even the group test fires on legitimate
    SECTOR cells, whose main and side lobes form exactly two residual groups, so rule C is OFF by default
    (EngineConfig.duplicate_rule_c)."""
    if window is None:
        return NA("no other observer of this identity in the last 30 s")
    others = [o for o in window if r.t - o["t"] <= 30 and o["device"] != r.device and o["trusted"]]
    if not others:
        return NA("no other trusted observer of this identity in the last 30 s")
    s, why = 0.0, []
    ch = r.earfcn
    # Coherence (v0.3.1). A real duplicate is ONE extra transmitter: the identity shows exactly two physical
    # signatures. Reports giving one identity three or more PCI/channel (or TAC) values within 30 s are incoherent:
    # faulty or fabricated reports (a Sybil burst "framing" the cell), which the reporter detector judges. Every
    # observer in the window counts here, trusted or not, because a fabricating group is trusted until caught.
    near = [o for o in window if r.t - o["t"] <= 30 and o["lat"] is not None and r.located
            and dist_m(r.lat, r.lon, o["lat"], o["lon"]) <= 1000]
    phys = {(o["pci"], o["ch"]) for o in near} | {(r.pci, ch)}
    tacs = {o["tac"] for o in near if o["tac"] is not None} | ({r.tac} if r.tac is not None else set())
    if len(phys) > 2:
        return NA(f"this identity was reported with {len(phys)} different PCI/channel values within 30 s: incoherent "
                  f"(faulty or fabricated reports), not a second transmitter; judged by the reporter checks")
    tac_ok = len(tacs) <= 2
    # Corroboration (v0.3.1). Each of the two signatures must be seen by at least two different devices, or by a
    # licensed scanner. One device reporting a wrong PCI/TAC is a faulty or fabricated report, not a transmitter: on
    # the training seeds, Sybil bursts framing a legitimate cell otherwise produced "two transmitters" evidence from
    # their very first reports, before the reporter checks had evidence against them.
    seen_by: dict = {}
    for o in near + [{"device": r.device, "observer": r.observer_type, "pci": r.pci, "ch": ch, "tac": r.tac}]:
        for key in (("p", o["pci"], o["ch"]), ("t", o["tac"])):
            e = seen_by.setdefault(key, [set(), False])
            e[0].add(o["device"]); e[1] = e[1] or o["observer"] == "external_scanner"

    def corroborated(key) -> bool:
        devs, scanner = seen_by.get(key, (set(), False))
        return scanner or len(devs) >= 2

    def conflict_ok(k1, k2) -> bool:   # a licensed scanner on either side is an independent instrument: enough
        return seen_by.get(k1, (0, False))[1] or seen_by.get(k2, (0, False))[1] or (corroborated(k1) and corroborated(k2))
    for o in others:
        if not (r.located and o["lat"] is not None):
            continue
        d = dist_m(r.lat, r.lon, o["lat"], o["lon"])
        who = "a licensed scanner" if o["observer"] == "external_scanner" else "another device"
        if d <= 1000:
            if (r.pci is not None and o["pci"] is not None and r.pci != o["pci"]) or \
                    (ch is not None and o["ch"] is not None and ch != o["ch"]):
                if not conflict_ok(("p", r.pci, ch), ("p", o["pci"], o["ch"])):
                    continue
                if s < 0.9:
                    s = 0.9
                    why.append(f"{who} {d:.0f} m away saw the same cell id with PCI {o['pci']} / channel {o['ch']} "
                               f"(this report: PCI {r.pci} / channel {ch}): two transmitters claim one identity")
                continue
            if tac_ok and r.tac is not None and o["tac"] is not None and r.tac != o["tac"] \
                    and conflict_ok(("t", r.tac), ("t", o["tac"])):
                if s < 0.85:
                    s = 0.85
                    why.append(f"{who} {d:.0f} m away saw the same cell with TAC {o['tac']} (this report: {r.tac})")
                continue
    if rule_c and s < 0.85 and resid is not None and r.located:
        split = _two_source_split(r, resid, others)
        if split is not None:
            hi, lo, n_hi, n_lo = split
            s = 0.85
            why.append(f"devices within 400 m split into two groups whose signals differ by {hi - lo:.0f} dB after "
                       f"allowing for distance to the transmitter ({n_hi} vs {n_lo} devices): two sources, one identity")
    return Evidence(s, True, "; ".join(why[:2]))


def _two_source_split(r: Report, resid: float, others, gap_db: float = 18.0, min_dev: int = 3, min_t: float = 4.0):
    """Robust group test behind rule C. Latest residual per device within 400 m (this report included); find the split
    of the sorted residuals into a high and a low group (>= min_dev devices each) with the largest median gap. Fire
    only if that gap exceeds gap_db AND is statistically clear (difference / pooled standard error >= min_t). A single
    pair exceeding 18 dB is chance: with ~7 dB residual spread it happens on most normal reports."""
    latest = {r.device: resid}
    for o in others:
        if o["resid"] is not None and o["lat"] is not None and dist_m(r.lat, r.lon, o["lat"], o["lon"]) <= 400:
            latest[o["device"]] = o["resid"]
    v = np.sort(np.array(list(latest.values()), float))
    if len(v) < 2 * min_dev:
        return None
    best = None
    for k in range(min_dev, len(v) - min_dev + 1):
        lo, hi = v[:k], v[k:]
        gap = float(np.median(hi) - np.median(lo))
        if best is None or gap > best[0]:
            best = (gap, hi, lo)
    gap, hi, lo = best
    se = math.sqrt(np.var(hi, ddof=1) / len(hi) + np.var(lo, ddof=1) / len(lo)) + 1e-9
    if gap <= gap_db or gap / se < min_t:
        return None
    return float(np.median(hi)), float(np.median(lo)), len(hi), len(lo)


def overshadow(r: Report, prof: CellProfile | None, resid: float | None, min_bin: int = 20) -> Evidence:
    """Co-channel interference from an overlapping transmitter on this cell's channel (an evasive clone): RSRP is
    normal or high, but SINR (>= 7 dB) or RSRQ (>= 4 dB) is far below what this cell normally shows at that RSRP,
    on 3+ devices within 2 min. A clone on the same channel and PCI produces this where its signal and the real
    cell's are of similar strength (simulator, training seeds: 24% of clone-camped reports with a baseline vs 5% of
    normal ones reach the 7 dB SINR deficit; congestion 1.4%). One phone alone never fires it.

    A second signature was tried and removed: comparing each 150 m pocket's residuals with its own history. It did
    not separate clones from normal traffic (z >= 4 on 3.5% of normal reports; almost no clone pocket had history)."""
    if prof is None or r.rsrp is None or (r.snr is None and r.rsrq is None):
        return NA("no quality measurements")
    b = prof.qbin(r.rsrp)
    ws, wq = prof.q_snr.get(b), prof.q_rsrq.get(b)
    ds = (ws.mean - r.snr) if ws is not None and ws.n >= min_bin and r.snr is not None else None
    dq = (wq.mean - r.rsrq) if wq is not None and wq.n >= min_bin and r.rsrq is not None else None
    if ds is None and dq is None:
        return NA("quality baseline for this signal level not established")
    if resid is not None and resid < -3:
        return Evidence(0.0, True)              # RSRP itself is weak for the distance: not an overshadowing pattern
    if not ((ds is not None and ds >= 7) or (dq is not None and dq >= 4)):
        return Evidence(0.0, True)
    n = len({d for t, d in prof.collapses if r.t - t <= 120} | {r.device})
    s = 0.0 if n < 3 else (0.5 if n == 3 else 0.7)
    what = (f"SINR {ds:.0f} dB" if ds is not None and ds >= 7 else f"RSRQ {dq:.0f} dB") + " below this cell's usual value"
    return Evidence(s, True, f"{what} at {r.rsrp:.0f} dBm on {n} device(s) in 2 min while the signal stays strong: "
                             f"co-channel interference from an overlapping transmitter" if s > 0 else
                    f"{what} on {n} device(s) so far (needs 3)", flag=True)


RAT_RANK = {"NR": 4, "LTE": 3, "UMTS": 2, "GSM": 1}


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
