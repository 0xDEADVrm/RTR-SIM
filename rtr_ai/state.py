"""Online state the engine learns from the reports it sees (causal: only past reports ever update it)."""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field

from .geo import EmitterFit, fit_emitter, from_xy, ta_range, to_xy


@dataclass
class Neighbour:
    technology: str
    pci: int | None
    earfcn: int | None
    rsrp: float | None


@dataclass
class Report:
    """One serving-cell report, as stored by RTR-LIVE (or replayed from RTR-SIM). No labels, ever."""
    key: object                        # record_key (live) / observation_id (offline)
    t: float                           # device time, epoch seconds
    device: str
    source: str
    technology: str
    mcc: str
    mnc: str
    cell_id: int
    pci: int | None = None
    earfcn: int | None = None          # earfcn / arfcn / nrarfcn, whichever applies
    tac: int | None = None             # tac (LTE/NR) or lac (GSM)
    rsrp: float | None = None          # rsrp / ss_rsrp / gsm rssi: the technology's main level
    rsrq: float | None = None
    snr: float | None = None
    lat: float | None = None
    lon: float | None = None
    acc: float | None = None
    dt_prev_ms: float | None = None
    quarantined: bool = False
    clock_quality: str = "unknown"
    neighbours: list[Neighbour] = field(default_factory=list)
    observer_type: str | None = None   # "ue" | "external_scanner" | "operator" | "simulator"
    loc_source: str | None = None      # "cell_database" = coarse catalogue position, never used by the engine
    timing_advance: int | None = None
    scs_khz: int | None = None

    @property
    def cell(self) -> tuple:
        return (self.technology, self.mcc, self.mnc, int(self.cell_id))

    @property
    def located(self) -> bool:
        """A measured device position. A cell-database fallback is the cell's own catalogued position, so it is never
        treated as located (it would make location-based detectors circular, e.g. mobility or emitter fitting)."""
        return (self.lat is not None and self.lon is not None and self.acc is not None and self.acc <= 500
                and self.loc_source != "cell_database")


class Welford:
    __slots__ = ("n", "mean", "m2")

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def add(self, x: float):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0

    def z(self, x: float) -> float:
        s = self.std
        return (x - self.mean) / s if s > 1e-9 else 0.0


class CellProfile:
    RECENT_S = 900.0

    def __init__(self, t: float, origin: tuple[float, float] | None):
        self.n = 0
        self.first_t = self.last_t = t
        self.devices: set[str] = set()
        self.pci, self.earfcn, self.tac = Counter(), Counter(), Counter()
        self.level = Welford()
        self.origin = origin                         # (lat0, lon0) for the local metric frame
        self.cx = Welford()
        self.cy = Welford()
        self.r2 = Welford()                          # squared distance to the running centroid (spread)
        self.recent: deque = deque()                 # (t, x, y, device) within RECENT_S
        self.nb_pci = Counter()
        self.nb_reports = 0
        self.mob_fires: deque = deque(maxlen=32)     # times the mobility detector fired for this cell (persistence)
        # emitter localisation: trusted located reports, refitted periodically (causal: fit from past reports only)
        self.fit_pts: deque = deque(maxlen=300)     # (x, y, rsrp, ta_range_m, ta_sd_m, acc_m)
        self.fit: EmitterFit | None = None
        self.fit_added = 0
        self.fit_seq = 0                             # increments on every successful refit (persistence change marker)
        # overshadow baseline: expected SINR / RSRQ conditioned on RSRP (5 dB bins), learned from trusted reports
        self.q_snr: dict[int, Welford] = {}
        self.q_rsrq: dict[int, Welford] = {}
        self.collapses: deque = deque(maxlen=64)    # (t, device) reports whose quality collapsed

    def dominant(self, c: Counter):
        if not c:
            return None, 0.0
        v, k = c.most_common(1)[0]
        return v, k / sum(c.values())

    def xy(self, lat, lon):
        return to_xy(lat, lon, *self.origin)

    def spread_m(self) -> float:
        return math.sqrt(max(self.r2.mean, 0.0))

    FIT_MIN, FIT_EVERY = 30, 25

    def add_fit_point(self, r: "Report"):
        if not r.located or r.rsrp is None or self.origin is None:
            return
        x, y = self.xy(r.lat, r.lon)
        tr = ta_range(r.technology, r.timing_advance, r.scs_khz)
        self.fit_pts.append((x, y, r.rsrp, tr[0] if tr else math.nan, tr[1] if tr else math.nan, r.acc))
        self.fit_added += 1
        if len(self.fit_pts) >= self.FIT_MIN and (self.fit is None or self.fit_added >= self.FIT_EVERY):
            a = list(zip(*self.fit_pts))
            f = fit_emitter(a[0], a[1], a[2], rng=a[3], rng_sd=a[4], pos_sd=a[5])
            if f is not None:
                self.fit = f
                self.fit_seq += 1
            self.fit_added = 0

    @property
    def good_fit(self) -> EmitterFit | None:
        """The current fit if it is well supported (EmitterFit.publishable), else None: a bad position estimate must not
        be shown as a transmitter, nor distort residual-based detectors."""
        return self.fit if self.fit is not None and self.fit.publishable else None

    def emitter_latlon(self):
        if self.good_fit is None or self.origin is None:
            return None
        return from_xy(self.fit.x, self.fit.y, *self.origin)

    def rsrp_residual(self, r: "Report") -> tuple[float, float] | None:
        """(residual_db, distance_m): measured RSRP minus the fitted path-loss curve at the report's distance from the
        estimated transmitter. Positive = stronger than this cell should be there."""
        f = self.good_fit
        if f is None or not r.located or r.rsrp is None:
            return None
        x, y = self.xy(r.lat, r.lon)
        return r.rsrp - f.expected_rsrp(x, y), math.hypot(x - f.x, y - f.y)

    @staticmethod
    def qbin(rsrp: float) -> int:
        return int(math.floor(rsrp / 5.0))

    def add_quality(self, r: "Report"):
        if r.rsrp is None:
            return
        b = self.qbin(r.rsrp)
        if r.snr is not None:
            self.q_snr.setdefault(b, Welford()).add(r.snr)
        if r.rsrq is not None:
            self.q_rsrq.setdefault(b, Welford()).add(r.rsrq)

    def update(self, r: Report):
        self.n += 1
        self.last_t = r.t
        if len(self.devices) < 5000:
            self.devices.add(r.device)
        for c, v in ((self.pci, r.pci), (self.earfcn, r.earfcn), (self.tac, r.tac)):
            if v is not None:
                c[v] += 1
        if r.rsrp is not None:
            self.level.add(r.rsrp)
        if r.located:
            if self.origin is None:
                self.origin = (r.lat, r.lon)
            x, y = self.xy(r.lat, r.lon)
            if self.cx.n:
                self.r2.add((x - self.cx.mean) ** 2 + (y - self.cy.mean) ** 2)
            self.cx.add(x)
            self.cy.add(y)
            self.recent.append((r.t, x, y, r.device))
        while self.recent and r.t - self.recent[0][0] > self.RECENT_S:
            self.recent.popleft()
        if r.neighbours:
            self.nb_reports += 1
            for nb in r.neighbours:
                if nb.pci is not None:
                    self.nb_pci[(nb.pci, nb.earfcn)] += 1


@dataclass
class DeviceState:
    last_tech: str | None = None
    last_cell: tuple | None = None
    last_t: float | None = None
    last_levels: deque = field(default_factory=lambda: deque(maxlen=6))
    last_pos: deque = field(default_factory=lambda: deque(maxlen=6))
    intervals: deque = field(default_factory=lambda: deque(maxlen=10))
    last_pci: tuple | None = None                     # (cell, pci) of the previous report
    pci_flips: deque = field(default_factory=lambda: deque(maxlen=8))   # times the PCI of the SAME cell changed
    gsm_run: int = 0                                  # consecutive reports served by 2G (sustained-capture signal)
    rat_hist: deque = field(default_factory=lambda: deque(maxlen=12))   # (t, technology) at every RAT change


class AreaWindow:
    """Per-tile state: what other devices nearby were served by recently (downgrade context), how established the
    tile is (novelty is only meaningful where coverage is already known) and which cell identity each
    (technology, PCI, channel) has had here (clone detection)."""
    WINDOW_S = 300.0

    def __init__(self, t: float):
        self.items: deque = deque()                  # (t, device, technology)
        self.first_t = t
        self.n = 0
        self.cells: dict[tuple, float] = {}          # cell -> first time seen in this tile
        self.phys: dict[tuple, Counter] = {}         # (tech, pci, channel) -> Counter(cell)

    def established(self, t: float, min_reports=150, min_span_s=600.0) -> bool:
        return self.n >= min_reports and t - self.first_t >= min_span_s

    def add(self, t, device, tech, cell=None, pci=None, channel=None):
        self.n += 1
        if cell is not None and cell not in self.cells and len(self.cells) < 2000:
            self.cells[cell] = t
        if cell is not None and pci is not None and len(self.phys) < 4000:
            self.phys.setdefault((tech, pci, channel), Counter())[cell] += 1
        self.items.append((t, device, tech))
        while self.items and t - self.items[0][0] > self.WINDOW_S:
            self.items.popleft()

    def others(self, device: str) -> dict[str, str]:
        last = {}
        for _, d, tech in self.items:
            if d != device:
                last[d] = tech
        return last
