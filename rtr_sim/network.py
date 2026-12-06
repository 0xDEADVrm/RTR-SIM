"""Cellular network model: multi-band sites and sectors, PCI planning, neighbour relations."""
from __future__ import annotations

import numpy as np

from .bands import LTE_BANDS, gsm_freq_mhz, lte_re_power_dbm
from .config import SimConfig

LTE, GSM = 0, 1
INF = float("inf")


class Network:
    """Row-oriented while building, columnar after finalize()."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rows: list[dict] = []
        self.sites: list[dict] = []
        self.tracks: dict[int, tuple] = {}          # row -> (t, x, y) for cells that follow a route
        self.used_enb: set[int] = set()
        self.used_gsm_cid: set[int] = set()
        self.placed: list[tuple] = []               # (x, y, earfcn, pci) for PCI planning

    # ---- id helpers ---------------------------------------------------
    def new_enb(self, rng) -> int:
        while True:
            e = int(rng.integers(100_000, 900_000))
            if e not in self.used_enb:
                self.used_enb.add(e)
                return e

    def new_gsm_cid(self, rng) -> int:
        while True:
            c = int(rng.integers(1, 65535))
            if c not in self.used_gsm_cid:
                self.used_gsm_cid.add(c)
                return c

    def plan_pci(self, x, y, earfcns, rng) -> int:
        """PCI planning: never reuse a PCI on the same carrier within 700 m (hard); avoid mod-3 clashes (soft)."""
        near = [p for px, py, c, p in self.placed if c in earfcns and np.hypot(x - px, y - py) < 700]
        used = set(near)
        soft = {p % 3 for p in near}
        pci = int(rng.integers(0, 504))
        for i in range(300):
            if pci not in used and (i >= 60 or pci % 3 not in soft or len(soft) == 3):
                return pci
            pci = int(rng.integers(0, 504))
        return pci

    def add(self, **kw) -> int:
        row = dict(site_id=-1, sector=0, rat=LTE, x=0.0, y=0.0, az=0.0, omni=False, eirp=29.0, area=0,
                   cell_id=0, phys_id=0, channel=0, freq=1850.0, bw=20.0, prio=0.0, t_on=0.0, t_off=INF,
                   mob=False, load=0.6, is_rogue=False, ev_code=-1, role="legit", replaces=-1,
                   listed_from=0.0, site_type="macro")
        row.update(kw)
        self.rows.append(row)
        return len(self.rows) - 1

    # ---- site builder (legit sites, new sites) -----------------------
    def add_site(self, rng, x, y, role="legit", t_on=0.0, listed_from=0.0, ev_code=-1, layers=None, has_gsm=None):
        nc = self.cfg.network
        sid, enb = len(self.sites), self.new_enb(rng)
        quad = int(x > 0) + 2 * int(y > 0)
        tac, lac = 12340 + quad, 4000 + quad
        micro = bool(rng.random() < nc.micro_fraction)
        if layers is None:
            layers = [b for b, p in nc.layer_probs.items() if rng.random() < p]
            if micro:
                layers = [b for b in layers if b != "B28"]
            layers = layers or ["B3"]
        if has_gsm is None:
            has_gsm = bool(rng.random() < nc.gsm_site_fraction)
        earfcns = [LTE_BANDS[b][0] for b in layers]
        az0, gain = rng.random() * 2 * np.pi / 3, 12.5 + rng.normal(0, 1.0)
        off = -9.0 if micro else 0.0
        pcis = []
        for _ in range(3):
            pci = self.plan_pci(x, y, earfcns, rng)
            pcis.append(pci)
            self.placed += [(x, y, e, pci) for e in earfcns]
        self.sites.append(dict(site_id=sid, x=float(x), y=float(y), enb=enb, tac=tac, micro=micro, layers=layers))
        common = dict(site_id=sid, x=x, y=y, t_on=t_on, role=role, ev_code=ev_code, listed_from=listed_from,
                      site_type="micro" if micro else "macro")
        out = []
        for li, b in enumerate(layers):
            earfcn, f, bw, prio = LTE_BANDS[b]
            eirp = lte_re_power_dbm(bw) + gain + off + rng.normal(0, 0.7)
            for k in range(3):
                out.append(self.add(sector=k, rat=LTE, az=az0 + k * 2 * np.pi / 3 + rng.normal(0, 0.09), eirp=eirp,
                                    area=tac, cell_id=(enb << 8) | (li * 10 + k), phys_id=pcis[k], channel=earfcn,
                                    freq=f, bw=bw, prio=prio, load=float(rng.uniform(0.3, 0.9)), **common))
        if has_gsm:
            eirp_g = 59.0 + off + rng.normal(0, 1.0)
            for k in range(3):
                arfcn = int(rng.integers(1, 125))
                out.append(self.add(sector=k, rat=GSM, az=az0 + k * 2 * np.pi / 3, eirp=eirp_g, area=lac,
                                    cell_id=self.new_gsm_cid(rng), phys_id=int(rng.integers(0, 64)), channel=arfcn,
                                    freq=gsm_freq_mhz(arfcn), bw=0.2, **common))
        return out

    # ---- columnar view -------------------------------------------------
    def finalize(self) -> None:
        for k in self.rows[0]:
            setattr(self, k, np.array([r[k] for r in self.rows]))
        self.n = len(self.rows)
        self.lte_cols = np.nonzero(self.rat == LTE)[0]
        self.gsm_cols = np.nonzero(self.rat == GSM)[0]
        self.rel = self._relations()

    def _relations(self) -> np.ndarray:
        """Planned neighbour relations (what the operator's neighbour lists would contain)."""
        n, nr = self.n, self.cfg.network.relations_per_cell
        rel = np.zeros((n, n), bool)
        xy = np.c_[self.x.astype(float), self.y.astype(float)]
        base = np.array([i for i in range(n) if not self.is_rogue[i] and self.role[i] in ("legit", "new_site")])
        legacy = np.array([i for i in base if self.role[i] == "legit"])
        for rows_i, cand in ((base[self.role[base] == "legit"], legacy), (base[self.role[base] == "new_site"], base)):
            if len(rows_i) == 0:
                continue
            d = np.hypot(xy[rows_i, None, 0] - xy[None, cand, 0], xy[rows_i, None, 1] - xy[None, cand, 1])
            d = np.where(self.rat[rows_i][:, None] == self.rat[cand][None, :], d, np.inf)
            d[rows_i[:, None] == cand[None, :]] = np.inf
            for a, i in enumerate(rows_i):
                nb = np.argsort(d[a], kind="stable")[:nr]
                nb = nb[np.isfinite(d[a][nb])]
                rel[i, cand[nb]] = True
                if self.role[i] == "new_site":                 # reciprocal listing of the new site
                    rel[cand[nb], i] = True
        for i in range(n):                                     # replacements inherit the replaced cell's relations
            j = int(self.replaces[i])
            if j >= 0:
                rel[i, :], rel[:, i] = rel[j, :], rel[:, j]
        return rel

    def positions(self, t: float) -> np.ndarray:
        x, y = self.x.astype(float).copy(), self.y.astype(float).copy()
        for i, (ta, xa, ya) in self.tracks.items():
            x[i], y[i] = np.interp(t, ta, xa), np.interp(t, ta, ya)
        return np.c_[x, y]

    def active(self, t: float) -> np.ndarray:
        return (self.t_on <= t) & (t < self.t_off)


def build_legit_network(cfg: SimConfig, rng) -> Network:
    net = Network(cfg)
    R, pts, min_d, tries = cfg.city_radius_m, [], 110.0, 0
    while len(pts) < cfg.n_sites:      # rejection sampling with minimum inter-site distance
        r, a = R * np.sqrt(rng.random()), rng.random() * 2 * np.pi
        p = np.array([r * np.cos(a), r * np.sin(a)])
        tries += 1
        if tries % 500 == 0:
            min_d *= 0.9
        if all(np.hypot(*(p - q)) >= min_d for q in pts):
            pts.append(p)
    for x, y in pts:
        net.add_site(rng, float(x), float(y))
    return net
