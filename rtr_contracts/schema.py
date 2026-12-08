"""JSON Schema export, flat column roles, and the SIM-is-a-subset check."""
from __future__ import annotations

import json
from pathlib import Path

from . import CONTRACTS_VERSION, SCHEMA_VERSION
from .measurement import MeasurementRecord

# Flat (table) column roles.
#   model_facing: may be given to a model.   eval_only: evaluation / provenance / identity, never a feature.
#   key: joins the physically separate feature and evaluation tables.
MODEL_FACING_COLUMNS = [
    "technology", "tac", "pci", "earfcn", "arfcn", "nrarfcn", "rsrp_dbm", "rsrq_db", "rssnr_db", "rssi_dbm",
    "ss_rsrp_dbm", "ss_rsrq_db", "ss_sinr_db", "bandwidth_mhz", "timing_advance", "scs_khz", "band", "n_neighbours",
    "accuracy_m", "loc_missing", "freshness_s", "permission_status", "dt_prev_ms", "rrc_state",
    "ref_known", "ref_confidence", "dist_to_ref_m", "ref_recent_only",
    "psc", "uarfcn", "rscp_dbm", "ecno_db",                       # contracts 1.1.0: UMTS
]
EVAL_ONLY_COLUMNS = [
    "observation_id", "device_id", "source_id", "source_type", "collector_id", "device_model", "os_version",
    "app_version", "sensor_confidence", "trust_note", "timestamp_utc", "ingest_epoch_ms", "clock_skew_ms",
    "clock_quality", "device_monotonic_ns", "device_boot_id", "dt_basis", "latitude", "longitude", "cell_id", "mcc", "mnc", "lac",
    "battery_pct", "thermal_status", "schema_version", "batch_id", "missing_reasons", "device_class",
    "android_version", "api_level", "quarantined",
    "observer_type", "location_source",                          # contracts 1.1.0: provenance of the observation
]
KEY_COLUMNS = ["record_key"]
FIELD_ROLES = {**{c: "model_facing" for c in MODEL_FACING_COLUMNS}, **{c: "eval_only" for c in EVAL_ONLY_COLUMNS},
               **{c: "key" for c in KEY_COLUMNS}}


def json_schema() -> dict:
    s = MeasurementRecord.model_json_schema()
    s["$id"] = f"https://rtr.invalid/schemas/{SCHEMA_VERSION}.json"
    s["x-contracts-version"] = CONTRACTS_VERSION
    s["x-column-roles"] = {k: FIELD_ROLES[k] for k in sorted(FIELD_ROLES)}
    return s


def canonical_schema_text() -> str:
    return json.dumps(json_schema(), indent=2, sort_keys=True) + "\n"


def schema_path() -> Path:
    return Path(__file__).with_name(f"{SCHEMA_VERSION}.json")


def write_schema(path: Path | None = None) -> Path:
    path = path or schema_path()
    path.write_text(canonical_schema_text())
    return path


def sim_subset_report() -> dict[str, list[str]]:
    """Fields RTR-SIM's schema has that this contract lacks. Must be empty (SIM is a strict subset)."""
    from rtr_sim import schemas as sim
    from . import measurement as live
    pairs = {"Radio": (sim.Radio, live.Radio), "Measurements": (sim.Measurements, live.Measurements),
             "Location": (sim.Location, live.Location), "Neighbour": (sim.Neighbour, live.Neighbour),
             "Collection": (sim.Collection, live.Collection), "Observation": (sim.Observation, live.MeasurementRecord)}
    out = {}
    for name, (s, l) in pairs.items():
        missing = sorted(set(s.model_fields) - set(l.model_fields))
        if missing:
            out[name] = missing
    return out


def flatten(rec: MeasurementRecord) -> dict:
    """One flat row per record (the stored/exported shape). Ref columns are filled by the reference lookup."""
    r, m, c, t, p = rec.radio, rec.measurements, rec.collection, rec.time, rec.provenance
    loc, ds = rec.location, rec.device_state
    return {
        "observation_id": rec.observation_id, "device_id": rec.device_id, "schema_version": rec.schema_version,
        "timestamp_utc": rec.timestamp.isoformat(), "ingest_epoch_ms": t.ingest_epoch_ms, "clock_skew_ms": t.clock_skew_ms,
        "clock_quality": t.clock_quality, "device_monotonic_ns": t.device_monotonic_ns, "device_boot_id": t.device_boot_id, "dt_prev_ms": t.dt_prev_ms,
        "dt_basis": t.dt_basis, "technology": r.technology, "mcc": r.mcc, "mnc": r.mnc, "tac": r.tac, "lac": r.lac,
        "cell_id": r.cell_id, "pci": r.pci, "earfcn": r.earfcn, "arfcn": r.arfcn, "nrarfcn": r.nrarfcn,
        "bandwidth_mhz": r.bandwidth_mhz, "timing_advance": r.timing_advance, "scs_khz": r.scs_khz, "band": r.band,
        "psc": r.psc, "uarfcn": r.uarfcn, "rscp_dbm": m.rscp_dbm, "ecno_db": m.ecno_db,
        "rsrp_dbm": m.rsrp_dbm, "rsrq_db": m.rsrq_db, "rssnr_db": m.rssnr_db, "rssi_dbm": m.rssi_dbm,
        "ss_rsrp_dbm": m.ss_rsrp_dbm, "ss_rsrq_db": m.ss_rsrq_db, "ss_sinr_db": m.ss_sinr_db,
        "latitude": loc.latitude if loc else None, "longitude": loc.longitude if loc else None,
        "accuracy_m": loc.accuracy_m if loc else None, "loc_missing": 0 if loc else 1,
        "location_source": loc.location_source if loc else None, "observer_type": p.observer_type,
        "n_neighbours": len(rec.neighbours), "source_type": p.source_type, "source_id": p.source_id,
        "collector_id": p.collector_id, "device_model": p.device_model, "os_version": p.os_version,
        "app_version": p.app_version, "sensor_confidence": p.sensor_confidence, "trust_note": p.trust_note,
        "device_class": c.device_class, "android_version": c.android_version, "api_level": c.api_level,
        "permission_status": c.permission_status, "freshness_s": c.freshness_s,
        "missing_reasons": json.dumps(c.missing_reasons, sort_keys=True),
        "rrc_state": ds.rrc_state if ds else None, "battery_pct": ds.battery_pct if ds else None,
        "thermal_status": ds.thermal_status if ds else None,
    }
