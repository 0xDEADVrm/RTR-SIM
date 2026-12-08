"""RTR-SIM run -> measurement_v1 records (simulator replay into RTR-LIVE for SIM->LIVE regression tests).

Reads ONLY observations.parquet and neighbour_observations.parquet. It refuses any path inside ground_truth/, so
replayed traffic carries no labels. Replayed records are source_type='simulator' and are exported separately from real
data; they must never be mixed with real observations in training or evaluation.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from rtr_contracts.measurement import (Collection, Location, MeasurementRecord, Measurements, Neighbour, Provenance,
                                       Radio, TimeBlock)

from .common import deterministic_id

ALLOWED_FILES = ("observations.parquet", "neighbour_observations.parquet")


class GroundTruthAccessError(PermissionError):
    pass


def _safe_read(run_dir: Path, name: str) -> pd.DataFrame:
    if name not in ALLOWED_FILES:
        raise GroundTruthAccessError(f"simulator adapter may only read {ALLOWED_FILES}")
    p = (run_dir / name).resolve()
    if "ground_truth" in p.parts:
        raise GroundTruthAccessError("simulator adapter must never read ground_truth/")
    return pd.read_parquet(p)


def _n(v):
    return None if v is None or (not isinstance(v, (list, dict, str)) and pd.isna(v)) else v


def iter_records(run_dir: str | Path, *, source_id: str = "rtr-sim", retime_to: datetime | None = None, limit: int | None = None):
    run_dir = Path(run_dir)
    obs = _safe_read(run_dir, "observations.parquet")
    nb = _safe_read(run_dir, "neighbour_observations.parquet")
    groups = {k: g for k, g in nb.groupby("observation_id", sort=False)}
    seed = json.loads((run_dir / "manifest.json").read_text()).get("seed") if (run_dir / "manifest.json").exists() else None
    t0 = obs.timestamp.min()
    shift = (pd.Timestamp(retime_to) - t0) if retime_to is not None else pd.Timedelta(0)
    for i, r in enumerate(obs.itertuples(index=False)):
        if limit is not None and i >= limit:
            return
        ts = (r.timestamp + shift).to_pydatetime().astimezone(timezone.utc)
        mono = int((r.timestamp - t0).total_seconds() * 1e9)
        nbs = []
        for g in groups.get(r.observation_id, pd.DataFrame()).itertuples(index=False):
            nbs.append(Neighbour(technology=g.technology, pci=_n(g.pci), earfcn=_n(g.earfcn), arfcn=_n(g.arfcn),
                                 rsrp_dbm=_n(g.rsrp_dbm), rssi_dbm=_n(g.rssi_dbm)))
        loc = Location(latitude=r.latitude, longitude=r.longitude, accuracy_m=r.accuracy_m) if _n(r.latitude) is not None else None
        radio = {k: _n(getattr(r, k)) for k in ("tac", "lac", "pci", "earfcn", "arfcn")}
        yield MeasurementRecord(
            observation_id=deterministic_id("sim", seed, r.observation_id), device_id=f"sim-{r.device_id}", timestamp=ts,
            time=TimeBlock(device_monotonic_ns=mono, device_boot_id=f"sim-boot-{seed}"),
            radio=Radio(technology=r.technology, mcc=r.mcc, mnc=r.mnc, cell_id=int(r.cell_id),
                        **{k: int(v) for k, v in radio.items() if v is not None}),
            measurements=Measurements(**{k: float(_n(getattr(r, k))) for k in ("rsrp_dbm", "rsrq_db", "rssnr_db", "rssi_dbm")
                                         if _n(getattr(r, k)) is not None}),
            location=loc, neighbours=nbs,
            collection=Collection(source="SIMULATOR", schema_version=r.schema_version, api_level=int(r.api_level),
                                  android_version=int(r.android_version), device_class=r.device_class,
                                  permission_status=r.permission_status, freshness_s=float(r.freshness_s),
                                  missing_reasons=json.loads(r.missing_reasons)),
            provenance=Provenance(source_type="simulator", source_id=source_id,
                                  collector_id=f"rtr-sim-seed{seed}" if seed is not None else "rtr-sim",
                                  trust_note="synthetic RTR-SIM observation (no ground truth attached)"))
