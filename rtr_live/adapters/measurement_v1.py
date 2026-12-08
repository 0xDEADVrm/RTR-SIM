"""Adapter for collectors that already emit measurement_v1 (e.g. a native Android app). Server-owned fields
(source_id, source_type, ingest clock) are always overwritten; a device may only submit records for itself."""
from __future__ import annotations

from pydantic import ValidationError

from rtr_contracts.measurement import MeasurementRecord

from .common import AdapterResult

FORMAT = "measurement_v1"


def parse_item(item: dict, *, device_id: str, source_id: str, collector: dict | None = None,
               source_type: str = "android_ue") -> AdapterResult:
    res = AdapterResult()
    try:
        rec = MeasurementRecord.model_validate(item)
    except ValidationError as e:
        res.errors.append(f"contract validation failed: {e.errors()[0]['loc']}: {e.errors()[0]['msg']}"[:300])
        return res
    if rec.device_id != device_id:
        res.errors.append("record device_id does not match the authenticated device")
        return res
    if rec.provenance.source_type != source_type or source_type not in ("android_ue", "simulator"):
        res.errors.append(f"record source_type '{rec.provenance.source_type}' does not match the authenticated source "
                          f"type '{source_type}' (a source can only submit its own kind of data)")
        return res
    rec.provenance.source_id = source_id
    rec.time.ingest_epoch_ms = rec.time.clock_skew_ms = rec.time.dt_prev_ms = None
    res.records.append(rec)
    return res
