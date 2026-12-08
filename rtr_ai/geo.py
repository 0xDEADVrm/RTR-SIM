"""Small geodesy helpers (equirectangular local metres; adequate below ~50 km)."""
from __future__ import annotations

import math

R_EARTH = 6371008.8


def to_xy(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    x = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * R_EARTH
    return x, y


def dist_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * math.asin(min(1.0, math.sqrt(a)))


def tile(lat: float, lon: float, size_deg: float = 0.005) -> tuple[int, int]:
    """~550 m tiles at the equator: the neighbourhood used for 'what do other devices here see'."""
    return int(math.floor(lat / size_deg)), int(math.floor(lon / size_deg))
