"""RTR-LIVE 0.3: cell-database fallback positions, estimated emitters in /cells.geojson, scanner presets end to end,
KML export."""
import json
import math
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from rtr_ai.geo import from_xy
from rtr_live.kml import NS, build_kml
from rtr_live.reference import import_opencellid
from tests.live.conftest import Env, termux_item

ROOT = Path(__file__).resolve().parents[2]
NOW = int(time.time())
LAT0, LON0 = 13.0827, 80.2707


def _ocid(tmp_path):
    p = tmp_path / "ocid.csv"
    p.write_text("radio,mcc,net,area,cell,unit,lon,lat,range,samples,changeable,created,updated,averageSignal\n"
                 f"LTE,404,45,12345,123456,210,80.2710,13.0830,1200,85,1,1500000000,{NOW - 86400},0\n")
    return p


def test_cell_database_fallback_is_opt_in_tagged_and_ignored_by_ai(tmp_path):
    for enabled in (False, True):
        env = Env(tmp_path / str(enabled), cell_db_fallback=enabled, ai_ml_warmup=50)
        try:
            import_opencellid(env.store, _ocid(tmp_path))
            r, *_ = env.post([termux_item(0, location=False)])
            assert r.status_code == 200
            row = env.rows()[0]
            if not enabled:                                    # default: behaviour unchanged, no position invented
                assert row["latitude"] is None and row["location_source"] is None
                continue
            assert (row["latitude"], row["longitude"]) == (13.083, 80.271)
            assert row["accuracy_m"] == 1200 and row["location_source"] == "cell_database" and row["loc_missing"] == 1
            assert json.loads(row["missing_reasons"])["location"] == "cell_database_fallback" and row["dist_to_ref_m"] is None
            assert env.app.state.ai.drain(10)
            st = env.app.state.ai.engine
            assert all(len(p.recent) == 0 and p.cx.n == 0 for p in st.cells.values())     # never used as a position
            g = env.client.get("/cells.geojson", headers={"X-RTR-Key": env.read_key}).json()
            assert not [f for f in g["features"] if f["properties"]["kind"] == "observed_centroid"]
        finally:
            env.close()


def _spread_phones(env, n_dev=6, n_rep=12, ci=777001, pci=301, seed=4):
    """Phones scattered around a transmitter at (LAT0, LON0); RSRP follows log-distance decay + 4 dB noise."""
    rng = np.random.default_rng(seed)
    base = int(time.time() * 1000) - 900_000
    phones = [env.enroll("phones", f"ue-em-{k}") for k in range(n_dev)]
    for k, (priv, dev) in enumerate(phones):
        items = []
        for i in range(n_rep):
            x, y = rng.uniform(-700, 700, 2)
            lat, lon = from_xy(x, y, LAT0, LON0)
            rsrp = float(np.clip(round(20 - 35 * math.log10(max(math.hypot(x, y), 30)) + rng.normal(0, 4)), -140, -44))
            it = termux_item(i, t_ms=base + i * 10_000 + k * 900, boot=f"b-{dev}", ci=ci, pci=pci, rsrp=rsrp)
            it["location"].update(latitude=lat, longitude=lon, accuracy=8.0)
            items.append(it)
        r, *_ = env.post(items, priv=priv, dev=dev)
        assert r.status_code == 200, r.text


def test_estimated_emitters_in_geojson_and_kml(tmp_path):
    env = Env(tmp_path, ai_ml_warmup=50)
    try:
        _spread_phones(env)
        assert env.app.state.ai.drain(20)
        g = env.client.get("/cells.geojson", headers={"X-RTR-Key": env.read_key}).json()
        em = [f for f in g["features"] if f["properties"]["kind"] == "estimated_emitter"]
        cen = [f for f in g["features"] if f["properties"]["kind"] == "observed_centroid" and f["properties"]["cell_id"] == 777001]
        assert len(em) == 1 and len(cen) == 1
        lon, lat = em[0]["geometry"]["coordinates"]
        from rtr_ai.geo import dist_m
        assert dist_m(lat, lon, LAT0, LON0) < 150                                      # near the true transmitter
        p = cen[0]["properties"]
        assert {"est_tx_lat", "est_tx_lon", "fit_rmse_m", "pos_sigma_m"} <= set(p) and p["n_points"] >= 30
        assert "not a surveyed tower position" in em[0]["properties"]["note"]
        assert [f for f in g["features"] if f["properties"]["kind"] == "emitter_link"]
        # an alert whose mobility detector fired gets a track in the KML
        ks = [r["record_key"] for r in env.rows("SELECT record_key FROM observations ORDER BY record_key LIMIT 5")]
        inc = {"incident_id": "inc-test", "kind": "infrastructure", "level": "high", "status": "open", "technology": "LTE",
               "mcc": "404", "mnc": "45", "cell_id": 777001, "opened_t": NOW - 600, "last_t": NOW - 300, "peak_score": 0.8,
               "n_reports": 5, "n_devices": 2, "lat": LAT0, "lon": LON0, "detectors": {"mobility": 4},
               "reasons": ["moved 900 m"], "alternative_explanations": ["devices travelling together"],
               "evidence_record_keys": ks, "summary": "Suspicious cell <test> & not proof"}
        with env.store.write() as c:
            c.execute("INSERT INTO ai_incidents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      ("inc-test", "infrastructure", "high", "open", "LTE", "404", "45", 777001, NOW - 600, NOW - 300, 0.8,
                       5, 2, LAT0, LON0, json.dumps(inc), 0))
        out = tmp_path / "rtr.kml"
        p = subprocess.run([sys.executable, "-m", "rtr_live", "--db", str(env.settings.db_path), "export-kml", "--out", str(out)],
                           capture_output=True, text=True, timeout=60, cwd=ROOT)
        assert p.returncode == 0, p.stderr
        counts = json.loads(p.stdout)
        assert counts["Estimated transmitters"] == 1 and counts["Alerts"] == 1 and counts["Mobile-rogue tracks"] == 1
        root = ET.parse(out).getroot()                                                 # valid XML
        assert root.tag == f"{{{NS}}}kml"
        names = [e.text for e in root.iter(f"{{{NS}}}name")]
        assert "Estimated transmitters" in names and any("estimated transmitter" in (n or "") for n in names)
        descs = " ".join(e.text or "" for e in root.iter(f"{{{NS}}}description"))
        assert "NOT a surveyed tower position" in descs and "NOT an antenna sector" in descs and "<test> &" in descs
        track = [pm for pm in root.iter(f"{{{NS}}}Placemark") if "Track" in pm.find(f"{{{NS}}}name").text][0]
        coords = track.find(f".//{{{NS}}}coordinates").text.split()
        assert len(coords) == 5
    finally:
        env.close()


def test_kml_on_empty_database_is_valid(tmp_path):
    from rtr_live.db import Store
    st = Store(tmp_path / "e.db")
    doc, counts = build_kml(st.reader())
    assert ET.fromstring(doc.encode()).tag == f"{{{NS}}}kml" and set(counts.values()) == {0}


@pytest.mark.parametrize("preset", ["scanner_quectel_qeng", "scanner_sdr_cell_scan", "scanner_capture_example"])
def test_scanner_presets_load_and_tag_external_scanner(preset):
    from rtr_live.adapters.operator_file import ColumnMapping
    m = ColumnMapping.load(ROOT / "configs/live" / f"{preset}.json")
    assert m.observer_type == "external_scanner" and "not operator ground truth" in m.trust_note.lower()
    assert len(m.trust_note) <= 240


def test_quectel_preset_end_to_end(env):
    """Rows from a logged Quectel AT+QENG=\"servingcell\" CSV: hex cellID/LAC decoded, observer tagged, SINR out of
    range (a raw 0..250 module value) rejected with a reason instead of being stored as dB."""
    mp = env.settings.db_path.parent / "mappings"
    mp.mkdir(exist_ok=True)
    (mp / "scanner_quectel_qeng.json").write_text((ROOT / "configs/live/scanner_quectel_qeng.json").read_text())
    key = env.add_source("lab-scanner", "operator_file", ["file"])
    csv = ("utc_time,receiver_id,rat,mcc,mnc,cellid,pcid,earfcn,freq_band_ind,tac,lac,uarfcn,psc,rsrp,rsrq,sinr,rscp,ecio,lat,lon,pos_acc_m\n"
           "2026-12-01T10:00:00Z,Q1,LTE,404,45,81EF7D0,123,1650,3,2A64,,,,-91,-10,18,,,13.08,80.27,5\n"
           "2026-12-01T10:00:05Z,Q1,WCDMA,404,45,1A2B3C,,,,,00C1,10700,301,,,,-85,-9,13.08,80.27,5\n"
           "2026-12-01T10:00:10Z,Q1,LTE,404,45,81EF7D0,123,1650,3,2A64,,,,-91,-10,150,,,13.08,80.27,5\n")
    r = env.client.post("/ingest/measurement-file", params={"mapping": "scanner_quectel_qeng"}, content=csv.encode(),
                        headers={"X-RTR-Key": key, "X-RTR-Batch-Id": "qeng-1"})
    assert r.status_code == 200 and r.json()["accepted"] == 3, r.text
    rows = env.rows()
    assert [x["observer_type"] for x in rows] == ["external_scanner"] * 3
    assert (rows[0]["cell_id"], rows[0]["tac"]) == (0x81EF7D0, 0x2A64)
    assert (rows[1]["technology"], rows[1]["lac"], rows[1]["psc"], rows[1]["rscp_dbm"]) == ("UMTS", 0xC1, 301, -85)
    assert rows[2]["rssnr_db"] is None and json.loads(rows[2]["missing_reasons"])["rssnr_db"].startswith("out_of_range")
