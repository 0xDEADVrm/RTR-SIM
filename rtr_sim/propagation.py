"""Radio propagation engine: configurable path loss, correlated shadowing, Rician/Rayleigh multipath."""
from __future__ import annotations

import numpy as np

from .config import PropagationConfig, SimConfig
from . import uma
from .network import Network

SENTINEL = -250.0          # "not receivable" (inactive cell)
NOISE_RE_DBM = -125.2      # thermal noise per LTE resource element incl. 7 dB noise figure


# ---------------------------------------------------------------- path loss
def pathloss_db(d_m: np.ndarray, f_mhz: np.ndarray, p: PropagationConfig) -> np.ndarray:
    """(D x C) path loss in dB. d_m: 2-D distance (D x C); f_mhz: carrier frequency per cell (1 x C)."""
    d = np.maximum(d_m, 10.0)
    if p.model == "free_space":
        return 32.45 + 20 * np.log10(d / 1000.0) + 20 * np.log10(f_mhz)
    if p.model == "okumura_hata":     # Okumura-Hata (<1500 MHz) / COST231-Hata (>=1500 MHz), urban
        lf, hb, hm = np.log10(f_mhz), p.bs_height_m, p.ut_height_m
        a_hm = (1.1 * lf - 0.7) * hm - (1.56 * lf - 0.8)
        slope = 44.9 - 6.55 * np.log10(hb)
        low = 69.55 + 26.16 * lf - 13.82 * np.log10(hb) - a_hm + slope * np.log10(d / 1000.0)
        high = 46.3 + 33.9 * lf - 13.82 * np.log10(hb) - a_hm + slope * np.log10(d / 1000.0) + 3.0
        return np.where(f_mhz < 1500, low, high)
    if p.uma_los_equation == "tr38901_two_slope":      # TR 38.901 Table 7.4.1-1 (see rtr_sim/uma.py)
        return uma.expected_pathloss_db(d, f_mhz, p.bs_height_m, p.ut_height_m)
    # LEGACY (v0.2 default, kept bit-identical): simplified UMa, single-slope LOS (PL1 at all distances)
    # expected PL over the LOS/NLOS mixture. Deviates from TR 38.901 beyond the breakpoint d'BP.
    d3 = np.sqrt(d ** 2 + (p.bs_height_m - p.ut_height_m) ** 2)
    fc = f_mhz / 1000.0
    los = 28.0 + 22 * np.log10(d3) + 20 * np.log10(fc)
    nlos = np.maximum(los, 13.54 + 39.08 * np.log10(d3) + 20 * np.log10(fc) - 0.6 * (p.ut_height_m - 1.5))
    p_los = np.where(d <= 18, 1.0, 18.0 / d + np.exp(-d / 63.0) * (1 - 18.0 / d))
    return p_los * los + (1 - p_los) * nlos


# ---------------------------------------------------------------- shadowing
class ShadowField:
    """Unit-variance spatially correlated field: sum of random plane waves (decorrelation ~ shadow_decorr_m)."""

    def __init__(self, rng, n: int, lam_lo: float, lam_hi: float, n_waves: int = 5):
        lam = rng.uniform(lam_lo, lam_hi, (n, n_waves))
        th = rng.uniform(0, 2 * np.pi, (n, n_waves))
        k = 2 * np.pi / lam
        self.kx, self.ky = k * np.cos(th), k * np.sin(th)
        self.phi = rng.uniform(0, 2 * np.pi, (n, n_waves))
        self.amp = np.sqrt(2.0 / n_waves)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        x, y = xy[:, 0][:, None, None], xy[:, 1][:, None, None]
        return self.amp * np.cos(self.kx[None] * x + self.ky[None] * y + self.phi[None]).sum(axis=2)


class Propagation:
    """Received power model. Holds shadowing fields and the temporally correlated fading state."""

    def __init__(self, cfg: SimConfig, net: Network, n_dev: int, rng_shadow, rng_fade):
        self.p, self.net, self.rng_fade, self.dt = cfg.propagation, net, rng_fade, cfg.interval_s
        p = self.p
        lo, hi = 1.2 * p.shadow_decorr_m, 3.5 * p.shadow_decorr_m
        self.cell_f = ShadowField(rng_shadow, net.n, lo, hi)
        self.site_f = ShadowField(rng_shadow, int(net.site_id.max()) + 1, lo, hi)
        self.sid = np.maximum(net.site_id.astype(int), 0)
        w_site = np.where(net.site_id >= 0, np.sqrt(p.shadow_site_corr), 0.0)
        self.w_site, self.w_cell = w_site, np.sqrt(1 - w_site ** 2)
        self.freq = net.freq.astype(float)[None, :]
        self.az, self.omni, self.eirp = net.az[None, :], net.omni[None, :], net.eirp[None, :]
        k = 10 ** (p.rician_k_db / 10.0) if p.fading == "rician" else 0.0
        self.los_amp, self.nlos_amp = np.sqrt(k / (k + 1)), np.sqrt(1 / (k + 1))
        shape = (n_dev, net.n)
        self.h = (rng_fade.normal(size=shape) + 1j * rng_fade.normal(size=shape)) / np.sqrt(2)

    def shadow_db(self, dev_xy) -> np.ndarray:
        s = self.site_f(dev_xy)[:, self.sid]
        return self.p.shadow_sigma_db * (self.w_site * s + self.w_cell * self.cell_f(dev_xy))

    def fading_db(self, speed: np.ndarray) -> np.ndarray:
        """AR(1) complex scatter: slow for stationary devices, decorrelates with distance travelled."""
        shape = self.h.shape
        w = (self.rng_fade.normal(size=shape) + 1j * self.rng_fade.normal(size=shape)) / np.sqrt(2)
        if self.p.fading == "none":
            return np.zeros(shape)
        rho = np.where(speed > 0, np.exp(-speed * self.dt / self.p.fading_decorr_m), self.p.fading_rho_static)[:, None]
        self.h = rho * self.h + np.sqrt(1 - rho ** 2) * w
        power = np.abs(self.los_amp + self.nlos_amp * self.h) ** 2
        return np.clip(10 * np.log10(np.maximum(power, 1e-3)) * self.p.fading_scale, -8.0, 6.0)

    def received(self, dev_xy, cell_xy, dev_loss, dev_bias, speed) -> np.ndarray:
        """(D x C) received power in dBm (RSRP for LTE cells, RSSI for GSM cells)."""
        dx, dy = dev_xy[:, None, 0] - cell_xy[None, :, 0], dev_xy[:, None, 1] - cell_xy[None, :, 1]
        d = np.hypot(dx, dy)
        delta = np.abs((np.arctan2(dy, dx) - self.az + np.pi) % (2 * np.pi) - np.pi)
        pat = np.where(self.omni, 0.0, np.minimum(12 * (np.degrees(delta) / self.p.sector_beamwidth_deg) ** 2,
                                                 self.p.sector_max_atten_db))
        return (self.eirp - pathloss_db(d, self.freq, self.p) - pat + self.shadow_db(dev_xy)
                + self.fading_db(speed) - dev_loss[:, None] + dev_bias[:, None])


def lte_quality(rx_lte_dbm, load, ch_idx, serv_local):
    """RSRQ and RSSNR of the serving LTE cell from co-channel loaded interference (per-channel sums)."""
    p = np.where(rx_lte_dbm > -200, 10 ** (rx_lte_dbm / 10.0), 0.0)
    onehot = np.eye(int(ch_idx.max()) + 1)[ch_idx]                 # (Cl x n_channels)
    tot_ch = (p * load[None, :]) @ onehot                           # (D x n_channels)
    rows = np.arange(len(p))
    ps = np.maximum(p[rows, serv_local], 1e-30)
    tot_s = tot_ch[rows, ch_idx[serv_local]]
    n = 10 ** (NOISE_RE_DBM / 10.0)
    rsrq = 10 * np.log10(ps / (12 * (tot_s + n)))
    interf = np.maximum(tot_s - load[serv_local] * ps, 0.0)
    return np.clip(rsrq, -19.5, -3.0), np.clip(10 * np.log10(ps / (interf + n)), -20.0, 30.0)
