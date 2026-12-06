"""Radio propagation: 3GPP-style urban path loss, sector antennas, correlated shadowing."""
from __future__ import annotations

import numpy as np

from .network import GSM, Network

SENTINEL = -250.0          # "not receivable" (inactive cell)
GSM_OFFSET_DB = 10.0       # simplified clutter/loss offset for the 2G layer
NOISE_RE_DBM = -125.2      # thermal noise per LTE resource element incl. 7 dB NF


class ShadowField:
    """Spatially correlated shadowing: sum of random plane waves per cell (decorrelation ~100 m)."""

    def __init__(self, rng, n_cells: int, n_waves: int = 4, sigma: float = 6.0):
        lam = rng.uniform(120, 350, (n_cells, n_waves))
        th = rng.uniform(0, 2 * np.pi, (n_cells, n_waves))
        k = 2 * np.pi / lam
        self.kx, self.ky = k * np.cos(th), k * np.sin(th)
        self.phi = rng.uniform(0, 2 * np.pi, (n_cells, n_waves))
        self.amp = sigma * np.sqrt(2.0 / n_waves)

    def __call__(self, dev_xy: np.ndarray) -> np.ndarray:
        x, y = dev_xy[:, 0][:, None, None], dev_xy[:, 1][:, None, None]
        return self.amp * np.cos(self.kx[None] * x + self.ky[None] * y + self.phi[None]).sum(axis=2)


def received_power(dev_xy, cell_xy, net: Network, shadow: ShadowField,
                   dev_loss, dev_bias, rng, fading_sigma: float = 1.0) -> np.ndarray:
    """(D x C) received power in dBm (RSRP for LTE cells, RSSI for GSM cells)."""
    dx = dev_xy[:, None, 0] - cell_xy[None, :, 0]
    dy = dev_xy[:, None, 1] - cell_xy[None, :, 1]
    d = np.hypot(dx, dy)
    pl = 128.1 + 37.6 * np.log10(np.maximum(d, 10.0) / 1000.0)
    pl = pl + np.where(net.rat == GSM, GSM_OFFSET_DB, 0.0)[None, :]
    bearing = np.arctan2(dy, dx)                      # cell -> device
    delta = np.abs((bearing - net.az[None, :] + np.pi) % (2 * np.pi) - np.pi)
    pat = np.where(net.omni[None, :], 0.0, np.minimum(12 * (np.degrees(delta) / 65.0) ** 2, 20.0))
    rx = (net.eirp[None, :] - pl - pat + shadow(dev_xy)
          - dev_loss[:, None] + dev_bias[:, None] + rng.normal(0, fading_sigma, d.shape))
    return rx


def lte_quality(rx_lte_dbm, load, channel, serv_local):
    """RSRQ and RSSNR of the serving LTE cell given co-channel loaded interference."""
    p = np.where(rx_lte_dbm > -200, 10 ** (rx_lte_dbm / 10.0), 0.0)
    same = (channel[:, None] == channel[None, :]).astype(float)
    tot = (p * load[None, :]) @ same
    rows = np.arange(len(p))
    ps = np.maximum(p[rows, serv_local], 1e-30)
    tot_s = tot[rows, serv_local]
    n = 10 ** (NOISE_RE_DBM / 10.0)
    rsrq = 10 * np.log10(ps / (12 * (tot_s + n)))
    interf = np.maximum(tot_s - load[serv_local] * ps, 0.0)
    sinr = 10 * np.log10(ps / (interf + n))
    return np.clip(rsrq, -19.5, -3.0), np.clip(sinr, -20.0, 30.0)
