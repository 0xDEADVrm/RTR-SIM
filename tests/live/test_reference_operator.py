import gzip
import time

from rtr_live.adapters.operator_file import ColumnMapping, GenericCSVParser
from rtr_live.reference import haversine_m, import_opencellid, lookup, reference_confidence
from tests.live.conftest import termux_item

NOW = int(time.time())
OCID = ("radio,mcc,net,area,cell,unit,lon,lat,range,samples,changeable,created,updated,averageSignal\n"
        f"LTE,404,45,12345,123456,210,80.2710,13.0830,1200,85,1,1500000000,{NOW - 86400},0\n"
        f"LTE,404,45,12345,999999,11,80.30,13.10,800,2,1,{NOW - 3 * 86400},{NOW - 86400},0\n"
        "GSM,404,45,100,200,,80.27,13.08,3000,40,1,1400000000,1600000000,-80\n"
        "UMTS,404,45,1,1,1,80.27,13.08,1000,1,1,1,1,0\n"
        "LTE,310,410,1,1,1,-80,40,1000,10,1,1,1,0\n"
        "LTE,404,45,1,2,1,999,13.0,1,1,1,1,1,0\n")


def test_import_filters_and_upsert(env, tmp_path):
    p = tmp_path / "cells.csv.gz"
    p.write_bytes(gzip.compress(OCID.encode()))
    r = import_opencellid(env.store, p, mcc={"404"})
    assert r == {"read": 6, "imported": 4, "skipped": 2}                  # foreign MCC and bad longitude skipped
    assert import_opencellid(env.store, p, mcc={"404"})["imported"] == 4  # idempotent
    assert env.store.counts()["ref_cells"] == 4
    noheader = tmp_path / "noheader.csv"
    noheader.write_text("\n".join(OCID.splitlines()[1:3]) + "\n")
    assert import_opencellid(env.store, noheader)["imported"] == 2


def test_confidence_heuristic():
    c_many, r1 = reference_confidence(85, 1, 1500000000, NOW, "opencellid")
    c_few, _ = reference_confidence(2, 1, 1500000000, NOW, "opencellid")
    c_new, recent = reference_confidence(500, 1, NOW - 86400, NOW, "opencellid")
    c_old, _ = reference_confidence(85, 1, 1500000000, NOW - 8 * 365 * 86400, "opencellid")
    assert c_many > c_few and not r1
    assert recent and c_new <= 0.3                                       # freshly planted crowd entries are weak
    assert c_old < c_many                                                # stale entries decay
    assert reference_confidence(1, 1, NOW, NOW, "operator") == (1.0, False)


def test_lookup_and_ingest_enrichment(env, tmp_path):
    p = tmp_path / "c.csv"
    p.write_text(OCID)
    import_opencellid(env.store, p, mcc={"404"})
    conn = env.store.reader()
    hit = lookup(conn, "LTE", "404", "45", 123456, 12345)
    assert hit.known == 1 and 0.8 < hit.confidence <= 0.85 and hit.recent_only == 0      # changeable crowd entry: capped at 0.85
    assert lookup(conn, "LTE", "404", "45", 999999, None).recent_only == 1
    assert lookup(conn, "LTE", "404", "45", 5, None).known == 0
    env.post([termux_item(0), termux_item(1, ci=777)])
    a, b = env.rows()
    assert a["ref_known"] == 1 and a["ref_source"] == "opencellid" and 0 < a["dist_to_ref_m"] < 100
    assert b["ref_known"] == 0 and b["ref_confidence"] is None
    assert abs(haversine_m(13.0827, 80.2707, 13.0830, 80.2710) - 46.2) < 2


def test_operator_reference_outranks_crowd(env, tmp_path):
    p = tmp_path / "c.csv"
    p.write_text(OCID)
    import_opencellid(env.store, p)
    p2 = tmp_path / "op.csv"
    p2.write_text("LTE,404,45,12345,123456,210,80.28,13.09,500,1,0,1,1,0\n")
    import_opencellid(env.store, p2, source="operator")
    hit = lookup(env.store.reader(), "LTE", "404", "45", 123456, 12345)
    assert hit.source == "operator" and hit.confidence == 1.0


MAPPING = {"name": "drive_test_v1", "timestamp_column": "time", "timestamp_format": "%Y-%m-%d %H:%M:%S",
           "device_id_column": "probe", "columns": {"technology": "rat", "mcc": "mcc", "mnc": "mnc", "cell_id": "eci",
           "pci": "pci", "tac": "tac", "earfcn": "earfcn", "rsrp_dbm": "rsrp", "rsrq_db": "rsrq", "latitude": "lat",
           "longitude": "lon"}}
CSV = ("time,probe,rat,mcc,mnc,eci,pci,tac,earfcn,rsrp,rsrq,lat,lon\n"
       "2026-12-01 10:00:00,P1,LTE,404,45,123456,210,12345,1650,-91,-10,13.08,80.27\n"
       "2026-12-01 10:00:05,P1,LTE,404,45,123456,210,12345,1650,-300,-10,13.08,80.27\n"
       "2026-12-01 10:00:10,P1,UMTS,404,45,1,1,1,1,-91,-10,13.08,80.27\n"
       "2026-12-01 10:00:15,P1,LTE,404,45,,210,12345,1650,-91,-10,13.08,80.27\n")


def test_generic_csv_parser():
    out = list(GenericCSVParser(ColumnMapping.model_validate(MAPPING)).parse(CSV.encode(), source_id="op", batch_id="b"))
    recs = [r for _, r in out if not isinstance(r, str)]
    errs = [r for _, r in out if isinstance(r, str)]
    assert len(recs) == 2 and len(errs) == 2
    assert recs[0].provenance.source_type == "operator_file" and "never ground truth" in recs[0].provenance.trust_note
    assert recs[1].measurements.rsrp_dbm is None and recs[1].collection.missing_reasons["rsrp_dbm"].startswith("out_of_range")
    assert recs[0].location.accuracy_m == 50.0 and recs[0].collection.missing_reasons["accuracy_m"].startswith("not_in_file")
    bad = list(GenericCSVParser(ColumnMapping.model_validate({**MAPPING, "columns": {"cell_id": "nope"}})).parse(CSV.encode(), source_id="o", batch_id="b"))
    assert bad[0][0] == -1 and "missing mapped columns" in bad[0][1]


def test_shipped_scanner_capture_mapping_parses_and_marks_observer():
    """The external-capture path: a licensed receive-only scanner CSV ingested through the operator-file adapter,
    carrying an honest 'independent observer, not ground truth' trust note (configs/live/scanner_capture_example.json)."""
    import pathlib
    m = ColumnMapping.load(pathlib.Path(__file__).resolve().parents[2] / "configs/live/scanner_capture_example.json")
    # LTE/NR rows carry the area code in `tac`, GSM rows in `lac` (the contract rejects a GSM row with a TAC)
    csv = ("utc_time,receiver_id,rat,mcc,mnc,cell_id,pci,tac,lac,earfcn,arfcn,nrarfcn,rsrp,rsrq,sinr,rssi,lat,lon,pos_acc_m\n"
           "2026-12-01T10:00:00Z,SCANNER-1,LTE,404,45,123456,210,12345,,1650,,,-95,-11,8,,13.0830,80.2710,5\n"
           "2026-12-01T10:00:10Z,SCANNER-1,GSM,404,45,200,,,100,,60,,,,,-62,13.0831,80.2711,5\n")
    recs = [r for _, r in GenericCSVParser(m).parse(csv.encode(), source_id="scan", batch_id="b") if not isinstance(r, str)]
    assert len(recs) == 2
    assert "independent observer" in recs[0].provenance.trust_note and "not operator ground truth" in recs[0].provenance.trust_note.lower()
    assert recs[0].radio.technology == "LTE" and recs[0].radio.tac == 12345 and recs[0].measurements.rsrp_dbm == -95
    assert recs[1].radio.technology == "GSM" and recs[1].radio.lac == 100 and recs[1].measurements.rssi_dbm == -62


def test_measurement_file_endpoint(env):
    import json
    mp = env.settings.db_path.parent / "mappings"
    mp.mkdir(exist_ok=True)
    (mp / "drive_test_v1.json").write_text(json.dumps(MAPPING))
    h = {"X-RTR-Key": env.file_key, "X-RTR-Batch-Id": "dt-2026-12-01"}
    r = env.client.post("/ingest/measurement-file", params={"mapping": "drive_test_v1"}, content=CSV.encode(), headers=h)
    assert r.status_code == 200 and r.json()["accepted"] == 2 and r.json()["rejected"] == 2
    assert env.client.post("/ingest/measurement-file", params={"mapping": "drive_test_v1"}, content=CSV.encode(), headers=h).json()["status"] == "duplicate"
    assert env.client.post("/ingest/measurement-file", params={"mapping": "drive_test_v1"}, content=CSV.encode(),
                           headers={"X-RTR-Key": env.ue_key, "X-RTR-Batch-Id": "x"}).status_code == 403
    assert env.client.post("/ingest/measurement-file", params={"mapping": "missing"}, content=b"", headers=h).status_code == 404
    rows = env.rows()
    assert {r["source_type"] for r in rows} == {"operator_file"} and rows[0]["device_id"] == "P1"
    assert rows[1]["dt_prev_ms"] == 5000 and rows[1]["dt_basis"] == "utc"
