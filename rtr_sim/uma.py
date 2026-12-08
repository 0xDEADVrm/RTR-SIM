"""3GPP TR 38.901 Urban Macro (UMa) path loss and LOS probability.

Source: 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz",
Table 7.4.1-1 (path loss) and Table 7.4.2-1 (LOS probability). This module implements the *outdoor-UT* UMa
formulas only (no O2I penetration, no spatial consistency, no fast fading).

Units: distances in metres, frequencies in MHz at the API (converted to GHz / Hz inside), path loss in dB.

Equations (d2D = 2-D distance, d3D = sqrt(d2D^2 + (hBS - hUT)^2), fc in GHz):
    d'BP   = 4 h'BS h'UT fc[Hz] / c,   h'BS = hBS - hE,  h'UT = hUT - hE,  c = 3.0e8 m/s
    PL1    = 28.0 + 22 log10(d3D) + 20 log10(fc)                                   10 m <= d2D <= d'BP
    PL2    = 28.0 + 40 log10(d3D) + 20 log10(fc) - 9 log10(d'BP^2 + (hBS - hUT)^2)  d'BP <= d2D <= 5 km
    PL'NLOS = 13.54 + 39.08 log10(d3D) + 20 log10(fc) - 0.6 (hUT - 1.5)
    PL_NLOS = max(PL_LOS, PL'NLOS)                                                 10 m <= d2D <= 5 km
    P_LOS   = 1                                                          d2D <= 18 m
            = [18/d2D + exp(-d2D/63)(1 - 18/d2D)] (1 + C'(hUT) (5/4)(d2D/100)^3 exp(-d2D/150))   d2D > 18 m
    C'(hUT) = 0 (hUT <= 13 m);  ((hUT - 13)/10)^1.5 (13 m < hUT <= 23 m)

Applicability (TR 38.901): 0.5 <= fc <= 100 GHz, hBS = 25 m, 1.5 <= hUT <= 22.5 m, 10 m <= d2D <= 5 km.
Shadow-fading sigma in the TR: 4 dB (LOS), 6 dB (NLOS). Sigma is *not* applied here.

Implementation scope / assumptions:
* Effective environment height hE = 1 m (deterministic). For UMa the TR makes hE random when hUT > 13 m
  (hE = 1 m with probability 1/(1 + C(d2D, hUT)), otherwise uniform{12, 15, ..., hUT - 1.5}); that stochastic
  branch is NOT implemented, so path-loss functions raise NotImplementedError for hUT > 13 m.
* Distances below 10 m are clamped to 10 m (documented behaviour, not in the TR). Distances above 5 km are
  computed but are outside the TR validity range (flagged by validity checks, not here).
* "Expected" path loss mixes PL_LOS and PL_NLOS linearly in the dB domain with weight P_LOS. This is a
  simplification, not a TR procedure (the TR draws a LOS/NLOS state per link).
"""
from __future__ import annotations

import numpy as np

C_LIGHT_M_S = 3.0e8
H_E_M = 1.0                      # effective environment height (deterministic branch, hUT <= 13 m)
D2D_MIN_M, D2D_MAX_M = 10.0, 5000.0
HUT_DETERMINISTIC_MAX_M = 13.0
HUT_LOSPROB_MAX_M = 23.0


def _distance(d2d_m) -> np.ndarray:
    d = np.asarray(d2d_m, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("d2d_m must be finite and non-negative")
    return np.maximum(d, D2D_MIN_M)


def _check_heights(h_bs: float, h_ut: float) -> None:
    if h_ut > HUT_DETERMINISTIC_MAX_M:
        raise NotImplementedError(
            f"hUT={h_ut} m > {HUT_DETERMINISTIC_MAX_M} m needs the stochastic hE of TR 38.901 (not implemented)")
    if not (h_ut - H_E_M > 0 and h_bs - H_E_M > 0):
        raise ValueError(f"antenna heights must exceed hE={H_E_M} m (hBS={h_bs}, hUT={h_ut})")


def effective_heights_m(h_bs: float, h_ut: float, h_e: float = H_E_M) -> tuple[float, float]:
    """(h'BS, h'UT) = (hBS - hE, hUT - hE) in metres."""
    return h_bs - h_e, h_ut - h_e


def breakpoint_m(f_mhz, h_bs: float, h_ut: float, h_e: float = H_E_M) -> np.ndarray:
    """d'BP = 4 h'BS h'UT fc / c  [m]."""
    hb, hu = effective_heights_m(h_bs, h_ut, h_e)
    return 4.0 * hb * hu * (np.asarray(f_mhz, dtype=np.float64) * 1e6) / C_LIGHT_M_S


def _d3d(d2d, h_bs, h_ut):
    return np.sqrt(d2d ** 2 + (h_bs - h_ut) ** 2)


def los_pathloss_db(d2d_m, f_mhz, h_bs: float, h_ut: float, two_slope: bool = True) -> np.ndarray:
    """PL_UMa-LOS [dB]. two_slope=False returns PL1 for every distance (the v0.2 legacy behaviour)."""
    _check_heights(h_bs, h_ut)
    d = _distance(d2d_m)
    f = np.asarray(f_mhz, dtype=np.float64)
    fc = f / 1000.0
    d3 = _d3d(d, h_bs, h_ut)
    pl1 = 28.0 + 22.0 * np.log10(d3) + 20.0 * np.log10(fc)
    if not two_slope:
        return pl1 + 0.0 * d
    bp = breakpoint_m(f, h_bs, h_ut)
    pl2 = 28.0 + 40.0 * np.log10(d3) + 20.0 * np.log10(fc) - 9.0 * np.log10(bp ** 2 + (h_bs - h_ut) ** 2)
    return np.where(d <= bp, pl1, pl2)


def nlos_pathloss_db(d2d_m, f_mhz, h_bs: float, h_ut: float) -> np.ndarray:
    """PL_UMa-NLOS = max(PL_LOS (two-slope), PL'_NLOS) [dB]."""
    _check_heights(h_bs, h_ut)
    d = _distance(d2d_m)
    fc = np.asarray(f_mhz, dtype=np.float64) / 1000.0
    d3 = _d3d(d, h_bs, h_ut)
    prime = 13.54 + 39.08 * np.log10(d3) + 20.0 * np.log10(fc) - 0.6 * (h_ut - 1.5)
    return np.maximum(los_pathloss_db(d, f_mhz, h_bs, h_ut, two_slope=True), prime + 0.0 * d)


def los_probability(d2d_m, h_ut: float) -> np.ndarray:
    """TR 38.901 Table 7.4.2-1 UMa LOS probability (valid hUT <= 23 m)."""
    if not (0.0 < h_ut <= HUT_LOSPROB_MAX_M):
        raise ValueError(f"hUT must be in (0, {HUT_LOSPROB_MAX_M}] m for the LOS probability")
    d = np.asarray(d2d_m, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("d2d_m must be finite and non-negative")
    c_prime = 0.0 if h_ut <= HUT_DETERMINISTIC_MAX_M else ((h_ut - 13.0) / 10.0) ** 1.5
    safe = np.maximum(d, 18.0)
    base = 18.0 / safe + np.exp(-safe / 63.0) * (1.0 - 18.0 / safe)
    tail = 1.0 + c_prime * 1.25 * (safe / 100.0) ** 3 * np.exp(-safe / 150.0)
    return np.where(d <= 18.0, 1.0, base * tail)


def expected_pathloss_db(d2d_m, f_mhz, h_bs: float, h_ut: float) -> np.ndarray:
    """P_LOS * PL_LOS + (1 - P_LOS) * PL_NLOS [dB] (dB-domain mixture; see module docstring)."""
    d = _distance(d2d_m)
    p = los_probability(d, h_ut)
    return p * los_pathloss_db(d, f_mhz, h_bs, h_ut) + (1.0 - p) * nlos_pathloss_db(d, f_mhz, h_bs, h_ut)
