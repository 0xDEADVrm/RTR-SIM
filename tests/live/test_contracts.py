import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from rtr_contracts.measurement import MeasurementRecord, Radio
from rtr_contracts.schema import (EVAL_ONLY_COLUMNS, FIELD_ROLES, MODEL_FACING_COLUMNS, canonical_schema_text, flatten,
                                  schema_path, sim_subset_report)
from rtr_live.db import OBS_COLUMNS


def test_sim_schema_is_strict_subset_of_live_contract():
    assert sim_subset_report() == {}


def test_committed_json_schema_matches_models():
    """CI contract gate: regenerate with `python -c "from rtr_contracts.schema import write_schema; write_schema()"`."""
    assert schema_path().read_text() == canonical_schema_text()


def test_every_stored_column_has_a_role():
    unclassified = [c for c in OBS_COLUMNS if c not in FIELD_ROLES and c not in ("ref_source",)]
    assert unclassified == [], unclassified
    assert not set(MODEL_FACING_COLUMNS) & set(EVAL_ONLY_COLUMNS)


def _rec(**radio):
    base = dict(technology="LTE", mcc="404", mnc="45", cell_id=1234, tac=1, pci=5, earfcn=1650)
    base.update(radio)
    return MeasurementRecord(observation_id="abcdefgh-1", device_id="d", timestamp=datetime.now(timezone.utc),
                             radio=Radio(**base), measurements={}, collection={"source": "ANDROID", "schema_version": "1.0"},
                             provenance={"source_type": "android_ue", "source_id": "s"})


def test_rat_rules():
    _rec()
    _rec(technology="NR", pci=900, nrarfcn=630000, earfcn=None, cell_id=2 ** 35, scs_khz=30)
    _rec(technology="GSM", lac=1, arfcn=10, tac=None, pci=None, earfcn=None)
    _rec(tac=None, pci=None, earfcn=None)                          # real devices may lack these: allowed (with reasons)
    for bad in (dict(nrarfcn=5), dict(pci=600), dict(cell_id=2 ** 29),
                dict(technology="GSM", lac=1, arfcn=10, cell_id=70000, tac=None, pci=None, earfcn=None),
                dict(technology="NR", nrarfcn=1, earfcn=1650)):
        with pytest.raises(ValidationError):
            _rec(**bad)


def test_naive_timestamp_and_extra_fields_rejected():
    with pytest.raises(ValidationError):
        MeasurementRecord(observation_id="abcdefgh-1", device_id="d", timestamp=datetime(2026, 1, 1),
                          radio=Radio(technology="LTE", mcc="404", mnc="45", cell_id=1), measurements={},
                          collection={"source": "ANDROID", "schema_version": "1.0"},
                          provenance={"source_type": "android_ue", "source_id": "s"})
    with pytest.raises(ValidationError):
        Radio(technology="LTE", mcc="404", mnc="45", cell_id=1, imsi="404450000000000")   # extra="forbid"


def test_flatten_covers_db_columns():
    row = flatten(_rec())
    missing = set(OBS_COLUMNS) - set(row) - {"batch_id", "quarantined", "ref_known", "ref_confidence", "dist_to_ref_m",
                                             "ref_recent_only", "ref_source"}
    assert missing == set()
    assert json.loads(row["missing_reasons"]) == {}
