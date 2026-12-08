"""Reference cell index (OpenCellID / operator) used by the engine. Weak prior: crowd data can be wrong or poisoned."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass
class RefCell:
    lat: float
    lon: float
    range_m: float
    confidence: float
    recent_only: bool
    source: str


def _conf(samples, changeable, created_s, updated_s, source, now_s, recent_days=30):
    if source == "operator":
        return 1.0, False
    c = 1.0 - math.exp(-max(samples or 0, 0) / 10.0)
    c *= 0.85 if changeable in (None, 1) else 1.0
    if updated_s:
        c *= math.exp(-max((now_s - updated_s) / (365.25 * 86400) - 2.0, 0.0) / 2.0)
    recent = bool(created_s and now_s - created_s < recent_days * 86400)
    return (min(c, 0.3) if recent else c), recent


class ReferenceIndex:
    def __init__(self):
        self.cells: dict[tuple, RefCell] = {}
        self.operators: set[tuple] = set()        # (mcc, mnc) with reference coverage

    def __len__(self):
        return len(self.cells)

    def add(self, tech, mcc, mnc, cell, lat, lon, range_m=1000, samples=None, changeable=None, created_s=None,
            updated_s=None, source="opencellid", now_s=None):
        key = (str(tech), str(mcc).zfill(3), str(mnc).zfill(2), int(cell))
        conf, recent = _conf(samples, changeable, created_s, updated_s, source, now_s or time.time())
        old = self.cells.get(key)
        if old is None or (source == "operator" and old.source != "operator") or conf > old.confidence:
            self.cells[key] = RefCell(float(lat), float(lon), float(range_m or 1000), conf, recent, source)
        self.operators.add(key[1:3])

    def get(self, tech, mcc, mnc, cell):
        return self.cells.get((str(tech), str(mcc).zfill(3), str(mnc).zfill(2), int(cell)))

    def covers(self, mcc, mnc) -> bool:
        return (str(mcc).zfill(3), str(mnc).zfill(2)) in self.operators

    @classmethod
    def from_sqlite(cls, conn):
        idx = cls()
        for r in conn.execute("SELECT radio, mcc, mnc, cell, lat, lon, range_m, samples, changeable, created_s, updated_s, "
                              "source FROM ref_cells"):
            idx.add(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11])
        return idx

    @classmethod
    def from_sim(cls, ref_df, now_s=None):
        """RTR-SIM reference/reference_cells.parquet (OpenCellID-like, incomplete, noisy)."""
        idx = cls()
        for r in ref_df.itertuples(index=False):
            idx.add(r.technology, r.mcc, r.mnc, r.cell_id, r.latitude, r.longitude, 1000, r.samples, 1, None, None,
                    "opencellid", now_s)
        return idx
