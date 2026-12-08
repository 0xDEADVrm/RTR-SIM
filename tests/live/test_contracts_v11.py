"""Contracts 1.1.0: additive UMTS support + observer_type / location_source, backward compatible with 1.0.0."""
import sqlite3

import pytest
from pydantic import ValidationError

from rtr_contracts import CONTRACTS_VERSION
from rtr_contracts.measurement import Location, MeasurementRecord, Neighbour, Radio
from rtr_contracts.schema import EVAL_ONLY_COLUMNS, MODEL_FACING_COLUMNS, canonical_schema_text, schema_path, sim_subset_report

V100_RECORD = {   # a record exactly as contracts 1.0.0 produced it: must still validate unchanged
    "observation_id": "obs-000000001", "device_id": "ue-1", "timestamp": "2026-12-01T10:00:00Z",
    "radio": {"technology": "LTE", "mcc": "404", "mnc": "45", "tac": 12345, "cell_id": 123456, "pci": 210, "earfcn": 1650},
    "measurements": {"rsrp_dbm": -95, "rsrq_db": -11},
    "location": {"latitude": 13.08, "longitude": 80.27, "accuracy_m": 10},
    "collection": {"source": "ANDROID", "schema_version": "1.0"},
    "provenance": {"source_type": "android_ue", "source_id": "phones"},
}


def test_v100_records_still_validate_and_version_is_minor_bump():
    r = MeasurementRecord.model_validate(V100_RECORD)
    assert r.provenance.observer_type is None and r.location.location_source is None
    assert CONTRACTS_VERSION.split(".")[0] == "1" and CONTRACTS_VERSION != "1.0.0"
    assert sim_subset_report() == {}                                   # RTR-SIM stays a strict subset
    assert schema_path().read_text() == canonical_schema_text()        # shipped JSON Schema regenerated


def test_umts_rules():
    ok = Radio(technology="UMTS", mcc="404", mnc="45", cell_id=2 ** 28 - 1, lac=1, psc=511, uarfcn=16383)
    assert ok.psc == 511
    for bad in ({"tac": 5}, {"pci": 3}, {"earfcn": 1650}, {"timing_advance": 2}, {"psc": 512}, {"uarfcn": 16384}):
        with pytest.raises(ValidationError):
            Radio(technology="UMTS", mcc="404", mnc="45", cell_id=1, lac=1, **bad)
    with pytest.raises(ValidationError, match="2\\^28"):
        Radio(technology="UMTS", mcc="404", mnc="45", cell_id=2 ** 28, lac=1)
    for tech, extra in (("GSM", {"lac": 1}), ("LTE", {"tac": 1}), ("NR", {"tac": 1})):
        with pytest.raises(ValidationError, match="another RAT"):
            Radio(technology=tech, mcc="404", mnc="45", cell_id=1, psc=10, **extra)   # PSC only on UMTS
    assert Neighbour(technology="UMTS", psc=10, uarfcn=10700, rscp_dbm=-90).psc == 10
    assert Location(latitude=0, longitude=0, accuracy_m=1000, location_source="cell_database").location_source == "cell_database"
    with pytest.raises(ValidationError):
        Location(latitude=0, longitude=0, accuracy_m=1, location_source="guess")


def test_column_roles():
    assert {"psc", "uarfcn", "rscp_dbm", "ecno_db"} <= set(MODEL_FACING_COLUMNS)
    assert {"observer_type", "location_source"} <= set(EVAL_ONLY_COLUMNS)    # provenance, never a model feature


def test_old_database_is_migrated_in_place(tmp_path):
    """A database created by contracts 1.0.0 (no UMTS / provenance columns) keeps its rows and gains the new columns."""
    from rtr_live.db import NB_COLUMNS, OBS_COLUMNS, Store
    new_obs = {"psc", "uarfcn", "rscp_dbm", "ecno_db", "observer_type", "location_source"}
    db = tmp_path / "old.db"
    c = sqlite3.connect(db)                                            # the 1.0.0 layout of the two migrated tables
    c.execute(f"CREATE TABLE observations(record_key INTEGER PRIMARY KEY AUTOINCREMENT, "
              f"{', '.join(x for x in OBS_COLUMNS if x not in new_obs)})")
    c.execute(f"CREATE TABLE neighbours(record_key INTEGER, {', '.join(x for x in NB_COLUMNS if x not in {'psc', 'uarfcn', 'rscp_dbm'})})")
    c.execute("INSERT INTO observations(observation_id, technology, cell_id) VALUES('old-1', 'LTE', 7)")
    c.commit()
    c.close()
    st = Store(db)
    cols = {r[1] for r in st.reader().execute("PRAGMA table_info(observations)")}
    nbc = {r[1] for r in st.reader().execute("PRAGMA table_info(neighbours)")}
    assert set(OBS_COLUMNS) <= cols and set(NB_COLUMNS) <= nbc
    row = st.reader().execute("SELECT observation_id, psc, observer_type FROM observations").fetchone()
    assert tuple(row) == ("old-1", None, None)
    Store(db)                                                          # idempotent: second open changes nothing


def test_operator_file_umts_row_and_observer_tag():
    from rtr_live.adapters.operator_file import ColumnMapping, GenericCSVParser
    m = ColumnMapping.model_validate({
        "name": "t", "timestamp_column": "t", "device_id_column": "rx", "observer_type": "external_scanner",
        "location_source": "gps",
        "columns": {"technology": "rat", "mcc": "mcc", "mnc": "mnc", "cell_id": "cid", "lac": "lac", "psc": "psc",
                    "uarfcn": "uarfcn", "rscp_dbm": "rscp", "ecno_db": "ecno", "latitude": "lat", "longitude": "lon"}})
    csv = ("t,rx,rat,mcc,mnc,cid,lac,psc,uarfcn,rscp,ecno,lat,lon\n"
           "2026-12-01T10:00:00Z,S1,WCDMA,404,45,26843545,1234,301,10700,-85,-9,13.08,80.27\n")
    rec = [r for _, r in GenericCSVParser(m).parse(csv.encode(), source_id="s", batch_id="b")][0]
    assert not isinstance(rec, str), rec
    assert rec.radio.technology == "UMTS" and rec.radio.psc == 301 and rec.measurements.ecno_db == -9
    assert rec.provenance.observer_type == "external_scanner" and rec.location.location_source == "gps"
