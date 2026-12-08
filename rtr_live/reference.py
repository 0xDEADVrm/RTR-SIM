"""Cell reference data: OpenCellID dump import and lookup.

OpenCellID CSV columns (per the Mozilla Ichnaea export documentation, which OpenCellID shares):
  radio, mcc, net, area, cell, unit, lon, lat, range, samples, changeable, created, updated, averageSignal
  radio GSM|UMTS|LTE(|NR in newer dumps); area = LAC (GSM/UMTS) or TAC (LTE); cell = CID / UTRAN CID / ECI;
  unit = PSC (UMTS) or PCI (LTE); range m; changeable 1 = observation estimate, 0 = exact; created/updated Unix s.

OpenCellID is crowd-sourced and can be poisoned. It is a weak prior, never truth: reference_confidence is a heuristic
(samples, exactness, age) and cells first seen recently are flagged ref_recent_only. Operator-supplied reference data
(same table, source='operator') outranks crowd data. Respect OpenCellID's licence (CC BY-SA 4.0) and token terms.
"""
from __future__ import annotations

import csv
import gzip
import io
import math
import time
from dataclasses import dataclass
from pathlib import Path

from .db import Store, now_ms

OCID_COLUMNS = ["radio", "mcc", "net", "area", "cell", "unit", "lon", "lat", "range", "samples", "changeable",
                "created", "updated", "averageSignal"]
RADIO_TECH = {"GSM": "GSM", "LTE": "LTE", "NR": "NR", "UMTS": "UMTS"}


def _int(v):
    v = (v or "").strip()
    return int(float(v)) if v else None


def _open(path: Path):
    return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", newline="") if str(path).endswith(".gz") \
        else open(path, encoding="utf-8", newline="")


def import_opencellid(store: Store, path: str | Path, *, mcc: set[str] | None = None, source: str = "opencellid",
                      batch_size: int = 20000) -> dict:
    """Stream a cell_towers.csv(.gz) (or per-MCC) dump into ref_cells. Idempotent (upsert). Returns counts."""
    path = Path(path)
    n_read = n_ok = n_skip = 0
    rows = []
    t_imp = now_ms()

    def flush():
        with store.write() as c:
            c.executemany("INSERT INTO ref_cells VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(source, radio, mcc, mnc, area, cell) "
                          "DO UPDATE SET unit=excluded.unit, lon=excluded.lon, lat=excluded.lat, range_m=excluded.range_m, "
                          "samples=excluded.samples, changeable=excluded.changeable, created_s=excluded.created_s, "
                          "updated_s=excluded.updated_s, avg_signal=excluded.avg_signal, imported_ms=excluded.imported_ms", rows)
        rows.clear()

    with _open(path) as fh:
        rd = csv.reader(fh)
        first = next(rd, None)
        if first is None:
            return {"read": 0, "imported": 0, "skipped": 0}
        header = [h.strip() for h in first]
        has_header = header[:3] == ["radio", "mcc", "net"]
        idx = {c: header.index(c) for c in OCID_COLUMNS} if has_header else {c: i for i, c in enumerate(OCID_COLUMNS)}
        it = rd if has_header else ([first] + list(rd)).__iter__()
        for r in it:
            n_read += 1
            try:
                radio = RADIO_TECH.get(r[idx["radio"]].strip().upper())
                m = r[idx["mcc"]].strip()
                if radio is None or (mcc and m not in mcc):
                    n_skip += 1
                    continue
                mcc_s, mnc_s = f"{int(m):03d}", str(int(r[idx["net"]]))
                mnc_s = mnc_s.zfill(2)
                lon, lat = float(r[idx["lon"]]), float(r[idx["lat"]])
                if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                    raise ValueError("bad coordinates")
                rows.append((radio, mcc_s, mnc_s, _int(r[idx["area"]]), _int(r[idx["cell"]]), _int(r[idx["unit"]]), lon, lat,
                             _int(r[idx["range"]]), _int(r[idx["samples"]]), _int(r[idx["changeable"]]),
                             _int(r[idx["created"]]), _int(r[idx["updated"]]), _int(r[idx["averageSignal"]]), source, t_imp))
                n_ok += 1
            except (ValueError, IndexError, TypeError):
                n_skip += 1
            if len(rows) >= batch_size:
                flush()
    if rows:
        flush()
    return {"read": n_read, "imported": n_ok, "skipped": n_skip}


def reference_confidence(samples: int | None, changeable: int | None, created_s: int | None, updated_s: int | None,
                         source: str, now_s: float | None = None, recent_days: int = 30) -> tuple[float, bool]:
    """Heuristic weak prior in [0, 1] and the recent-only flag. Not a probability that the cell is legitimate."""
    if source == "operator":
        return 1.0, False
    now_s = time.time() if now_s is None else now_s
    n = max(samples or 0, 0)
    conf = 1.0 - math.exp(-n / 10.0)                              # more independent samples -> more support
    conf *= 0.85 if (changeable is None or changeable == 1) else 1.0
    if updated_s:
        age_y = max(now_s - updated_s, 0) / (365.25 * 86400)
        conf *= math.exp(-max(age_y - 2.0, 0.0) / 2.0)          # stale (> 2 y since update) decays
    recent = bool(created_s and now_s - created_s < recent_days * 86400)
    if recent:
        conf = min(conf, 0.3)                                     # newly appearing crowd entries are easy to plant
    return round(conf, 4), recent


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(a))


@dataclass
class RefHit:
    known: int
    confidence: float | None
    recent_only: int | None
    lat: float | None
    lon: float | None
    source: str | None
    range_m: int | None = None


def lookup(conn, technology: str, mcc: str, mnc: str, cell_id: int, area: int | None, recent_days: int = 30) -> RefHit:
    rows = conn.execute("SELECT * FROM ref_cells WHERE mcc=? AND mnc=? AND cell=? AND radio=?",
                        (mcc, mnc.zfill(2), cell_id, technology)).fetchall()
    if area is not None:
        same_area = [r for r in rows if r["area"] == area]
        rows = same_area or rows
    if not rows:
        return RefHit(0, None, None, None, None, None)
    best = sorted(rows, key=lambda r: (r["source"] != "operator", -(r["samples"] or 0)))[0]
    conf, recent = reference_confidence(best["samples"], best["changeable"], best["created_s"], best["updated_s"],
                                        best["source"], recent_days=recent_days)
    return RefHit(1, conf, int(recent), best["lat"], best["lon"], best["source"], best["range_m"])
