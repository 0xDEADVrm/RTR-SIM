"""Geodesy helpers and passive emitter localization.

Distances use a local equirectangular frame (adequate below ~50 km). The emitter solver estimates where a cell's
transmitter is from reports that devices already make: RSRP (log-distance decay) and, when the device is connected,
timing advance (a slant-range ring). It locates base-station transmitters, never people.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

R_EARTH = 6371008.8

# One timing-advance step expressed as one-way distance.
#   LTE: 16 Ts = 16 / 30.72 MHz = 0.5208 us of round-trip time -> c * 0.5208 us / 2 = 78.12 m.
#   NR:  the same step scaled by numerology mu (SCS = 15 * 2^mu kHz) -> 78.12 / 2^mu m.
#   GSM: one bit period 3.69 us of round-trip time -> ~553.5 m.
TA_UNIT_M = {"LTE": 78.12, "GSM": 553.5}


def to_xy(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    x = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * R_EARTH
    return x, y


def from_xy(x: float, y: float, lat0: float, lon0: float) -> tuple[float, float]:
    lat = lat0 + math.degrees(y / R_EARTH)
    lon = lon0 + math.degrees(x / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


def dist_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * math.asin(min(1.0, math.sqrt(a)))


def tile(lat: float, lon: float, size_deg: float = 0.005) -> tuple[int, int]:
    """~550 m tiles at the equator: the neighbourhood used for 'what do other devices here see'."""
    return int(math.floor(lat / size_deg)), int(math.floor(lon / size_deg))


def ta_unit_m(technology: str, scs_khz: int | None = None) -> float | None:
    if technology == "NR":
        mu = int(round(math.log2((scs_khz or 15) / 15)))
        return 78.12 / (2 ** max(mu, 0))
    return TA_UNIT_M.get(technology)


def ta_range(technology: str, ta: int | None, scs_khz: int | None = None) -> tuple[float, float] | None:
    """(range_m, sigma_m) of the slant-range ring for a timing-advance value: the centre of the TA bin, with the bin's
    uniform-quantisation spread plus an allowance for multipath and reporting delay."""
    u = ta_unit_m(technology, scs_khz)
    if u is None or ta is None:
        return None
    return (ta + 0.5) * u, math.hypot(u / math.sqrt(12.0), 40.0)


@dataclass
class EmitterFit:
    x: float                 # metres in the profile's local frame
    y: float
    p0: float                # RSRP at 1 m (dBm), the log-distance intercept
    n: float                 # path-loss exponent
    sigma_db: float          # RMS RSRP residual of the fit (dB)
    fit_rmse_m: float        # RMS range residual (m): timing-advance rings when present, else RSRP-implied distance
    pos_sigma_m: float       # 1-sigma position uncertainty from the fit covariance (m)
    n_points: int
    n_ta: int
    converged: bool
    offset_ratio: float = math.inf   # distance of the estimate from the reports' centroid / the reports' RMS spread

    @property
    def publishable(self) -> bool:
        """Well-supported fit. Calibrated on simulator TRAINING seeds (sector cells, RSRP only): fits outside the data
        (offset_ratio > 1) or with a wide position uncertainty were the bad ones. With this rule 63% of cells get an
        estimate, median error 79 m / 90th pct 253 m, vs 175 m / 290 m for the mean device position of the same cells."""
        return self.offset_ratio <= 1.0 and self.pos_sigma_m <= 100.0

    def expected_rsrp(self, x: float, y: float) -> float:
        return self.p0 - 10.0 * self.n * math.log10(max(math.hypot(x - self.x, y - self.y), D_MIN))


D_MIN = 30.0
SIGMA_DB = 8.0               # shadowing + fading spread assumed for RSRP residuals
N_PRIOR, N_PRIOR_SD = 3.5, 0.6
N_BOUNDS, P0_BOUNDS = (1.6, 5.5), (-40.0, 70.0)


def fit_emitter(x, y, rsrp, *, rng=None, rng_sd=None, pos_sd=None, max_iter: int = 30,
                max_offset_m: float = 3000.0) -> EmitterFit | None:
    """Bounded, weighted Gauss-Newton (Levenberg-Marquardt damping) for a transmitter position and its path-loss curve.

    Unknowns: emitter (ex, ey), intercept P0, exponent n. Residuals:
      RSRP     (rsrp - (P0 - 10 n log10 d)) / SIGMA_DB, Huber-weighted (robust to a few bad reports)
      TA ring  (d - range) / sqrt(range_sd^2 + pos_sd^2)              (only where timing advance exists)
      prior    (n - 3.5) / 0.6                                      (RSRP-only fits are otherwise ill-conditioned)
    Bounds: n in [1.6, 5.5], P0 in [-40, 70] dBm, emitter within max_offset_m of the data centroid.
    Returns None when the geometry cannot support a fit (too few points or too little spatial spread).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    rsrp = np.asarray(rsrp, float) if rsrp is not None else np.full(len(x), np.nan)
    rng = np.asarray(rng, float) if rng is not None else np.full(len(x), np.nan)
    rng_sd = np.asarray(rng_sd, float) if rng_sd is not None else np.full(len(x), np.nan)
    pos_sd = np.asarray(pos_sd, float) if pos_sd is not None else np.full(len(x), 10.0)
    has_r, has_t = ~np.isnan(rsrp), ~np.isnan(rng)
    if has_r.sum() + has_t.sum() < 12:
        return None
    cx, cy = float(np.mean(x)), float(np.mean(y))
    spread = float(np.sqrt(np.mean((x - cx) ** 2 + (y - cy) ** 2)))
    if spread < 60.0:
        return None                                            # all reports from one spot: position unidentifiable
    # init: signal-weighted centroid (stronger = closer), P0 from the data at the prior exponent
    w = 10 ** (np.where(has_r, rsrp, -140.0) / 20.0)
    ex, ey = float(np.sum(w * x) / np.sum(w)), float(np.sum(w * y) / np.sum(w))
    d0 = np.maximum(np.hypot(x - ex, y - ey), D_MIN)
    p0 = float(np.median((rsrp + 10 * N_PRIOR * np.log10(d0))[has_r])) if has_r.any() else 0.0
    th = np.array([ex, ey, p0, N_PRIOR])
    ta_sd = np.sqrt(np.where(has_t, rng_sd, 1.0) ** 2 + pos_sd ** 2)

    def residuals(t):
        dx, dy = x - t[0], y - t[1]
        d = np.maximum(np.hypot(dx, dy), D_MIN)
        res, rows = [], []
        if has_r.any():
            pred = t[2] - 10 * t[3] * np.log10(d)
            e = (rsrp - pred) / SIGMA_DB
            hub = np.where(np.abs(e) <= 1.5, 1.0, np.sqrt(1.5 / np.maximum(np.abs(e), 1e-9)))   # Huber via IRLS weight
            # d pred / d ex = 10 n / ln10 * dx / d^2 ; residual = rsrp - pred -> d e/d ex = -(d pred/d ex)/SIGMA
            k = 10 * t[3] / math.log(10) / d ** 2
            J = np.c_[-(k * dx), -(k * dy), -np.ones_like(d), 10 * np.log10(d)] / SIGMA_DB
            res.append((e * hub)[has_r])
            rows.append((J * hub[:, None])[has_r])
        if has_t.any():
            e = (d - rng) / ta_sd
            J = np.c_[-dx / d, -dy / d, np.zeros_like(d), np.zeros_like(d)] / ta_sd[:, None]
            res.append(e[has_t])
            rows.append(J[has_t])
        res.append(np.array([(t[3] - N_PRIOR) / N_PRIOR_SD, (t[2] - p0) / 40.0]))
        rows.append(np.array([[0, 0, 0, 1 / N_PRIOR_SD], [0, 0, 1 / 40.0, 0]]))
        return np.concatenate(res), np.vstack(rows)

    def clamp(t):
        off = math.hypot(t[0] - cx, t[1] - cy)
        if off > max_offset_m:
            t[0], t[1] = cx + (t[0] - cx) * max_offset_m / off, cy + (t[1] - cy) * max_offset_m / off
        t[2] = min(max(t[2], P0_BOUNDS[0]), P0_BOUNDS[1])
        t[3] = min(max(t[3], N_BOUNDS[0]), N_BOUNDS[1])
        return t

    lam, converged = 1e-2, False
    r, J = residuals(th)
    cost = float(r @ r)
    for _ in range(max_iter):
        A, g = J.T @ J, J.T @ r
        try:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
        except np.linalg.LinAlgError:
            break
        cand = clamp(th + step)
        r2, J2 = residuals(cand)
        c2 = float(r2 @ r2)
        if c2 < cost:
            th, r, J, lam = cand, r2, J2, max(lam / 3, 1e-6)
            if cost - c2 < 1e-6 * max(cost, 1.0):
                converged = True
                cost = c2
                break
            cost = c2
        else:
            lam *= 4
            if lam > 1e6:
                break
    ex, ey, p0, n = (float(v) for v in th)
    d = np.maximum(np.hypot(x - ex, y - ey), D_MIN)
    res_db = (rsrp - (p0 - 10 * n * np.log10(d)))[has_r]
    sigma_db = float(np.sqrt(np.mean(res_db ** 2))) if has_r.any() else float("nan")
    if has_t.sum() >= 3:
        rmse_m = float(np.sqrt(np.mean((d - rng)[has_t] ** 2)))
    else:
        implied = 10 ** ((p0 - rsrp[has_r]) / (10 * n))
        rmse_m = float(np.sqrt(np.mean(np.minimum(np.abs(d[has_r] - implied), 3000.0) ** 2)))
    try:
        # scaled by the reduced chi-square; still a LOWER bound: it does not model sector-antenna bias (on simulated
        # sector cells the true median error was ~5x this value). Use fit_rmse_m and the evaluation numbers instead.
        dof = max(len(r) - 4, 1)
        cov = np.linalg.inv(J.T @ J) * max(cost / dof, 1.0)
        pos_sd_m = float(math.sqrt(max(cov[0, 0] + cov[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        pos_sd_m = float("inf")
    return EmitterFit(ex, ey, p0, n, sigma_db, rmse_m, pos_sd_m, int(has_r.sum() + has_t.sum()), int(has_t.sum()),
                      converged, math.hypot(ex - cx, ey - cy) / spread)
