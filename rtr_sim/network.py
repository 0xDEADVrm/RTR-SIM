"""City, cell sites and radio cells (legitimate infrastructure + injected cells)."""
from __future__ import annotations

import numpy as np

from .config import SimConfig

LTE, GSM = 0, 1
LTE_CHANNELS = [1650, 3050, 300]
LTE_CH_P = [0.5, 0.3, 0.2]
INF = float("inf")


class Network:
    """Row-oriented while building, columnar after finalize()."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rows: list[dict] = []
        self.sites: list[dict] = []
        self.used_enb: set[int] = set()
        self.used_gsm_cid: set[int] = set()

    # ---- helpers -------------------------------------------------------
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

    def add(self, **kw) -> int:
        row = dict(site_id=-1, sector=0, rat=LTE, x=0.0, y=0.0, az=0.0, omni=False,
                   eirp=30.0, area=0, cell_id=0, phys_id=0, channel=0,
                   t_on=0.0, t_off=INF, mob=False, mcx=0.0, mcy=0.0, mR=0.0, mom=0.0,
                   mphi=0.0, load=0.6, is_rogue=False, ev_code=-1, role="legit")
        row.update(kw)
        self.rows.append(row)
        return len(self.rows) - 1

    # ---- columnar view -------------------------------------------------
    def finalize(self) -> None:
        for k in self.rows[0]:
            setattr(self, k, np.array([r[k] for r in self.rows]))
        self.n = len(self.rows)
        self.lte_cols = np.nonzero(self.rat == LTE)[0]
        self.gsm_cols = np.nonzero(self.rat == GSM)[0]

    def positions(self, t: float) -> np.ndarray:
        x, y = self.x.astype(float).copy(), self.y.astype(float).copy()
        m = self.mob
        if m.any():
            ang = self.mphi[m] + self.mom[m] * (t - self.t_on[m])
            x[m] = self.mcx[m] + self.mR[m] * np.cos(ang)
            y[m] = self.mcy[m] + self.mR[m] * np.sin(ang)
        return np.c_[x, y]

    def active(self, t: float) -> np.ndarray:
        return (self.t_on <= t) & (t < self.t_off)


def build_legit_network(cfg: SimConfig, rng) -> Network:
    net = Network(cfg)
    R = cfg.city_radius_m
    pts: list[np.ndarray] = []
    min_d, tries = 110.0, 0
    while len(pts) < cfg.n_sites:      # rejection sampling (min inter-site distance)
        r, a = R * np.sqrt(rng.random()), rng.random() * 2 * np.pi
        p = np.array([r * np.cos(a), r * np.sin(a)])
        tries += 1
        if tries % 500 == 0:
            min_d *= 0.9
        if all(np.hypot(*(p - q)) >= min_d for q in pts):
            pts.append(p)

    placed: list[tuple[float, float, int, int]] = []   # x, y, channel, pci (for PCI planning)
    for sid, (x, y) in enumerate(pts):
        enb = net.new_enb(rng)
        channel = int(rng.choice(LTE_CHANNELS, p=LTE_CH_P))
        quad = int(x > 0) + 2 * int(y > 0)
        has_gsm = rng.random() < 0.6
        az0 = rng.random() * 2 * np.pi / 3
        eirp_l, eirp_g = 30 + rng.normal(0, 1.0), 58 + rng.normal(0, 1.0)
        net.sites.append(dict(site_id=sid, x=float(x), y=float(y), enb=enb, tac=12340 + quad))
        for k in range(3):
            az = az0 + k * 2 * np.pi / 3
            pci = int(rng.integers(0, 504))
            for _ in range(60):  # avoid PCI / mod-3 conflicts with nearby same-channel cells
                bad = any(c == channel and np.hypot(x - px, y - py) < 700 and (p == pci or p % 3 == pci % 3)
                          for px, py, c, p in placed)
                if not bad:
                    break
                pci = int(rng.integers(0, 504))
            placed.append((x, y, channel, pci))
            net.add(site_id=sid, sector=k, rat=LTE, x=x, y=y, az=az, eirp=eirp_l, area=12340 + quad,
                    cell_id=(enb << 8) | k, phys_id=pci, channel=channel, load=float(rng.uniform(0.3, 0.9)))
            if has_gsm:
                net.add(site_id=sid, sector=k, rat=GSM, x=x, y=y, az=az, eirp=eirp_g, area=4000 + quad,
                        cell_id=net.new_gsm_cid(rng), phys_id=int(rng.integers(0, 64)),
                        channel=int(rng.integers(1, 125)))
    return net
