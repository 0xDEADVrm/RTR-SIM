"""Validate every generated observation against the pydantic API contract."""
from __future__ import annotations

import json

import pandas as pd

from .schemas import Observation


def _n(v):
    return None if v is None or (
        not isinstance(v, (list, dict)) and pd.isna(v)
    ) else v


def _i(v):
    v = _n(v)
    return None if v is None else int(v)


def _f(v):
    v = _n(v)
    return None if v is None else float(v)


def validate_dataset(
    obs: pd.DataFrame,
    nb: pd.DataFrame,
    limit: int | None = None,
) -> tuple[int, list[str]]:
    """Returns (n_valid, first_errors). Neighbour rows are attached by observation_id."""

    # Keep column data in arrays instead of materializing entire DataFrames
    # as lists of Python dictionaries.
    obs_cols = {
        col: obs[col].to_numpy(copy=False)
        for col in obs.columns
    }

    nb_cols = {
        col: nb[col].to_numpy(copy=False)
        for col in nb.columns
    }

    # Store only neighbour row positions for each observation.
    # This avoids constructing more than a million neighbour dictionaries.
    neighbour_groups = nb.groupby(
        "observation_id",
        sort=False,
    ).indices

    ok = 0
    errors = []

    observation_ids = obs_cols["observation_id"]

    for i in range(len(obs)):
        if limit and i >= limit:
            break

        observation_id = observation_ids[i]

        try:
            latitude = _n(obs_cols["latitude"][i])

            loc = None
            if latitude is not None:
                loc = {
                    "latitude": _f(latitude),
                    "longitude": _f(obs_cols["longitude"][i]),
                    "accuracy_m": _f(obs_cols["accuracy_m"][i]),
                }

            radio = {
                "technology": obs_cols["technology"][i],
                "mcc": obs_cols["mcc"][i],
                "mnc": obs_cols["mnc"][i],
                "tac": _i(obs_cols["tac"][i]),
                "lac": _i(obs_cols["lac"][i]),
                "cell_id": int(obs_cols["cell_id"][i]),
                "pci": _i(obs_cols["pci"][i]),
                "earfcn": _i(obs_cols["earfcn"][i]),
                "arfcn": _i(obs_cols["arfcn"][i]),
            }

            measurements = {
                "rsrp_dbm": _f(obs_cols["rsrp_dbm"][i]),
                "rsrq_db": _f(obs_cols["rsrq_db"][i]),
                "rssnr_db": _f(obs_cols["rssnr_db"][i]),
                "rssi_dbm": _f(obs_cols["rssi_dbm"][i]),
            }

            neighbours = []

            for j in neighbour_groups.get(observation_id, ()):
                neighbours.append({
                    "technology": nb_cols["technology"][j],
                    "pci": _i(nb_cols["pci"][j]),
                    "earfcn": _i(nb_cols["earfcn"][j]),
                    "arfcn": _i(nb_cols["arfcn"][j]),
                    "rsrp_dbm": _f(nb_cols["rsrp_dbm"][j]),
                    "rssi_dbm": _f(nb_cols["rssi_dbm"][j]),
                })

            collection = {
                "source": obs_cols["source"][i],
                "schema_version": obs_cols["schema_version"][i],
                "android_version": int(obs_cols["android_version"][i]),
                "api_level": int(obs_cols["api_level"][i]),
                "device_class": obs_cols["device_class"][i],
                "permission_status": obs_cols["permission_status"][i],
                "freshness_s": float(obs_cols["freshness_s"][i]),
                "missing_reasons": json.loads(
                    obs_cols["missing_reasons"][i]
                ),
            }

            Observation.model_validate({
                "observation_id": observation_id,
                "device_id": obs_cols["device_id"][i],
                "timestamp": obs_cols["timestamp"][i],
                "radio": radio,
                "measurements": measurements,
                "location": loc,
                "neighbours": neighbours,
                "collection": collection,
            })

            ok += 1

        except Exception as exc:  # noqa: BLE001
            if len(errors) < 5:
                errors.append(
                    f"{observation_id}: {str(exc)[:200]}"
                )

    return ok, errors
