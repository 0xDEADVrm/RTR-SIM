"""VERBATIM copy of rtr_sim.propagation.pathloss_db as of v0.2.0 (baseline commit bf23aae / 6d7917d).

Used only to prove that default behaviour is bit-identical after v0.3 changes. Do not edit; do not "fix".
"""
import numpy as np

from rtr_sim.config import PropagationConfig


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
    # 3GPP TR 38.901 UMa (simplified): expected PL over the LOS/NLOS mixture
    d3 = np.sqrt(d ** 2 + (p.bs_height_m - p.ut_height_m) ** 2)
    fc = f_mhz / 1000.0
    los = 28.0 + 22 * np.log10(d3) + 20 * np.log10(fc)
    nlos = np.maximum(los, 13.54 + 39.08 * np.log10(d3) + 20 * np.log10(fc) - 0.6 * (p.ut_height_m - 1.5))
    p_los = np.where(d <= 18, 1.0, 18.0 / d + np.exp(-d / 63.0) * (1 - 18.0 / d))
    return p_los * los + (1 - p_los) * nlos
