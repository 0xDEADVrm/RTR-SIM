"""Validate every generated observation against the pydantic API contract."""
from __future__ import annotations

import pandas as pd

from .schemas import Observation


def _n(v):
    return None if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)) else v


def _i(v):
    v = _n(v)
    return None if v is None else int(v)


def _f(v):
    v = _n(v)
    return None if v is None else float(v)


def validate_dataset(obs: pd.DataFrame, nb: pd.DataFrame, limit: int | None = None) -> tuple[int, list[str]]:
    """Returns (n_valid, first_errors). Neighbour rows are attached by observation_id."""
    import json

    groups = {k: g.to_dict("records") for k, g in nb.groupby("observation_id", sort=False)}
    ok, errors = 0, []
    for i, r in enumerate(obs.to_dict("records")):
        if limit and i >= limit:
            break
        try:
            loc = None if _n(r["latitude"]) is None else dict(
                latitude=_f(r["latitude"]), longitude=_f(r["longitude"]), accuracy_m=_f(r["accuracy_m"]))
            Observation.model_validate(dict(
                observation_id=r["observation_id"], device_id=r["device_id"], timestamp=r["timestamp"],
                radio=dict(technology=r["technology"], mcc=r["mcc"], mnc=r["mnc"], tac=_i(r["tac"]), lac=_i(r["lac"]),
                           cell_id=int(r["cell_id"]), pci=_i(r["pci"]), earfcn=_i(r["earfcn"]), arfcn=_i(r["arfcn"])),
                measurements=dict(rsrp_dbm=_f(r["rsrp_dbm"]), rsrq_db=_f(r["rsrq_db"]),
                                  rssnr_db=_f(r["rssnr_db"]), rssi_dbm=_f(r["rssi_dbm"])),
                location=loc,
                neighbours=[dict(technology=g["technology"], pci=_i(g["pci"]), earfcn=_i(g["earfcn"]),
                                 arfcn=_i(g["arfcn"]), rsrp_dbm=_f(g["rsrp_dbm"]), rssi_dbm=_f(g["rssi_dbm"]))
                            for g in groups.get(r["observation_id"], [])],
                collection=dict(source=r["source"], schema_version=r["schema_version"],
                                android_version=int(r["android_version"]), api_level=int(r["api_level"]),
                                device_class=r["device_class"], permission_status=r["permission_status"],
                                freshness_s=float(r["freshness_s"]), missing_reasons=json.loads(r["missing_reasons"]))))
            ok += 1
        except Exception as e:  # noqa: BLE001
            if len(errors) < 5:
                errors.append(f"{r['observation_id']}: {str(e)[:200]}")
    return ok, errors
