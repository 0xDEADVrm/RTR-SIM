"""RTR-LIVE ingest API: authentication, signatures, replay, idempotency, ingest-side attacks, normalisation."""
import gzip
import json
import time

from rtr_live.client import new_batch, signed_request
from tests.live.conftest import Env, termux_item


def test_happy_path_stores_normalised_rows(env):
    r, doc, *_ = env.post([termux_item(0), termux_item(1)])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "accepted" and body["accepted"] == 2 and body["rejected"] == 0
    rows = env.rows()
    assert len(rows) == 2
    a, b = rows
    assert (a["technology"], a["mcc"], a["mnc"], a["cell_id"], a["pci"], a["tac"], a["earfcn"]) == ("LTE", "404", "45", 123456, 210, 12345, 1650)
    assert a["rsrp_dbm"] == -95 and a["rssnr_db"] == 12 and a["timing_advance"] is None        # UNAVAILABLE -> NULL, never 0
    assert "timing_advance" in json.loads(a["missing_reasons"])
    assert a["n_neighbours"] == 1 and a["source_type"] == "android_ue" and a["source_id"] == "phones"
    assert a["dt_prev_ms"] is None and b["dt_prev_ms"] == 10_000 and b["dt_basis"] == "monotonic"
    assert a["clock_quality"] == "ok" and a["device_boot_id"] == "boot-a"
    assert a["latitude"] == round(13.0827, 4)                                                   # privacy rounding
    nb = env.rows("SELECT * FROM neighbours WHERE record_key=?", (a["record_key"],))
    assert len(nb) == 1 and nb[0]["pci"] == 77 and nb[0]["rsrp_dbm"] == -108
    raw = env.store.query("SELECT body, body_sha256, status FROM raw_batches")[0]
    assert raw["status"] == "accepted" and json.loads(gzip.decompress(raw["body"]))["batch_id"] == doc["batch_id"]


def test_stream_interval_continues_across_batches(env):
    env.post([termux_item(0)])
    env.post([termux_item(1)])
    env.post([termux_item(2, boot="boot-b")])                    # phone rebooted: no interval across boots
    dts = [r["dt_prev_ms"] for r in env.rows()]
    assert dts == [None, 10_000, None]


def test_auth_failures(env):
    item = [termux_item(0)]
    assert env.post(item, key="rtrk_wrong")[0].status_code == 401
    assert env.post(item, key=env.read_key)[0].status_code == 403                     # wrong scope
    other, _ = env.enroll("analyst", "ue-other")                                       # device of another source
    assert env.post(item, priv=other, dev="ue-other")[0].status_code == 403
    assert env.post(item, dev="ue-nobody")[0].status_code == 403
    env.store.set_device_status(env.dev, "revoked")
    assert env.post(item)[0].status_code == 403


def test_bad_signature_and_tampering(env):
    h, body = signed_request(env.priv, env.ue_key, env.dev, new_batch("termux_cellinfo_v1", [termux_item(0)]))
    body = body[:-1] + bytes([body[-1] ^ 1])                     # flip one bit after signing
    r = env.client.post("/ingest/ue", content=body, headers=h)
    assert r.status_code == 401 and len(env.events("bad_signature")) == 1
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    assert env.post([termux_item(0)], priv=Ed25519PrivateKey.generate())[0].status_code == 401
    assert env.rows() == []


def test_replay_rejected(env):
    r, doc, h, body = env.post([termux_item(0)])
    assert r.status_code == 200
    r2 = env.client.post("/ingest/ue", content=body, headers=h)
    assert r2.status_code == 409 and "replayed" in r2.json()["detail"]
    assert len(env.rows()) == 1 and len(env.events("replayed_nonce")) == 1


def test_timestamp_outside_window(env):
    r = env.post([termux_item(0)], clock_offset_ms=-10 * 60 * 1000)[0]
    assert r.status_code == 401 and "server_time_ms" in r.json()["detail"]


def test_idempotent_retry_with_new_send_clock(env):
    items = [termux_item(0), termux_item(1)]
    batch = new_batch("termux_cellinfo_v1", items)
    assert env.post(items, batch=batch)[0].json()["status"] == "accepted"
    retry = dict(batch, device_clock_ms_at_send=batch["device_clock_ms_at_send"] + 5000)     # new nonce, new clock
    r = env.post(items, batch=retry)[0]
    assert r.status_code == 200 and r.json()["status"] == "duplicate"
    assert len(env.rows()) == 2 and env.store.counts()["batches"] == 1


def test_batch_id_reuse_with_other_content_is_conflict(env):
    batch = new_batch("termux_cellinfo_v1", [termux_item(0)])
    env.post([], batch=batch)
    r = env.post([], batch=dict(batch, items=[termux_item(5)]))[0]
    assert r.status_code == 409 and len(env.events("batch_id_conflict")) == 1


def test_same_report_in_two_batches_stored_once(env):
    it = termux_item(0)
    env.post([it])
    r = env.post([it, termux_item(1)])[0].json()
    assert r["accepted"] == 1 and r["duplicate_records"] == 1 and len(env.rows()) == 2


def test_body_limits(tmp_path):
    e = Env(tmp_path, max_body_bytes=4000, max_decompressed_bytes=50_000, max_items_per_batch=5)
    try:
        assert e.post([termux_item(i) for i in range(6)])[0].status_code == 413               # too many items
        bomb = {"batch_id": "b", "format": "termux_cellinfo_v1", "items": [termux_item(0)], "pad": "A" * 200_000}
        h, body = signed_request(e.priv, e.ue_key, e.dev, bomb)                                # compresses well
        assert len(body) < 4000
        assert e.client.post("/ingest/ue", content=body, headers=h).status_code == 413
    finally:
        e.close()


def test_excessive_neighbours_rejected_and_logged(env):
    flood = [{"type": "lte", "registered": False, "pci": i % 504, "earfcn": 1650, "rsrp": -100} for i in range(200)]
    r = env.post([termux_item(0, extra_cells=flood), termux_item(1)])[0].json()
    assert r["accepted"] == 1 and r["rejected"] == 1 and "exceeds" in r["errors"][0]["reason"]
    assert len(env.events("excessive_neighbours")) == 1


def test_report_rate_attack_is_quarantined(env):
    items = [termux_item(i, mono_step_s=0.1) for i in range(5)]          # 10 reports per second
    r = env.post(items)[0].json()
    assert r["accepted"] == 5 and r["quarantined"] == 4
    assert [x["quarantined"] for x in env.rows()] == [0, 1, 1, 1, 1]
    assert len(env.events("report_rate_too_high")) == 4


def test_no_service_goes_to_dead_letter(env):
    r = env.post([termux_item(0, registered=False)])[0].json()
    assert r["status"] == "rejected" and "no registered" in r["errors"][0]["reason"]
    dl = env.store.query("SELECT * FROM dead_letter")
    assert len(dl) == 1


def test_unknown_keys_logged_once_per_device(env):
    it = termux_item(0)
    it["cellinfo"][0]["brand_new_key"] = 7
    env.post([it])
    it2 = termux_item(1)
    it2["cellinfo"][0]["brand_new_key"] = 8
    env.post([it2])
    ev = env.events("adapter_unknown_keys")
    assert len(ev) == 1 and "brand_new_key" in ev[0]["detail"]


def test_record_for_another_device_and_wrong_source_type(env):
    from rtr_live.adapters.termux import parse_item
    rec = parse_item(termux_item(0), device_id="someone-else", source_id="phones").records[0]
    r = env.post([rec.model_dump(mode="json")], fmt="measurement_v1")[0].json()
    assert r["rejected"] == 1 and "does not match the authenticated device" in r["errors"][0]["reason"]
    mine = parse_item(termux_item(1), device_id=env.dev, source_id="phones").records[0]
    fake_sim = mine.model_dump(mode="json")
    fake_sim["provenance"]["source_type"] = "simulator"
    r = env.post([fake_sim], fmt="measurement_v1")[0].json()
    assert r["rejected"] == 1 and "does not match the authenticated source" in r["errors"][0]["reason"]
    ok = env.post([mine.model_dump(mode="json")], fmt="measurement_v1")[0].json()
    assert ok["accepted"] == 1


def test_simulator_source_cannot_send_termux(env):
    k = env.add_source("sim", "simulator", ["ue"])
    p, d = env.enroll("sim", "sim-dev")
    assert env.post([termux_item(0)], key=k, priv=p, dev=d)[0].status_code == 403


def test_rate_limit(tmp_path):
    e = Env(tmp_path, rate_batches_per_min=6)                    # burst 1
    try:
        codes = [e.post([termux_item(i)])[0].status_code for i in range(3)]
        assert codes[0] == 200 and 429 in codes and len(e.events("rate_limited")) >= 1
    finally:
        e.close()


def test_future_dated_report_rejected(env):
    r = env.post([termux_item(0, t_ms=int(time.time() * 1000) + 3_600_000)])[0].json()
    assert r["rejected"] == 1 and "after the batch send time" in r["errors"][0]["reason"]


def test_clock_skew_measured_from_send_clock(env):
    batch = new_batch("termux_cellinfo_v1", [termux_item(0)])
    batch["device_clock_ms_at_send"] -= 45_000                   # phone clock 45 s slow
    env.post([], batch=batch)
    row = env.rows()[0]
    assert row["clock_quality"] == "bad" and -47_000 < row["clock_skew_ms"] < -44_000


def test_read_endpoints_require_read_scope_and_hide_simulator(env):
    env.post([termux_item(0)])
    assert env.client.get("/observations/recent").status_code == 401
    assert env.client.get("/observations/recent", headers={"X-RTR-Key": env.ue_key}).status_code == 403
    rows = env.client.get("/observations/recent", params={"key": env.read_key}).json()
    assert len(rows) == 1 and rows[0]["cell_id"] == 123456
    assert env.client.get("/observations/recent", params={"key": env.read_key, "source_type": "simulator"}).json() == []
    batch_id = env.store.query("SELECT batch_id FROM raw_batches")[0][0]
    prov = env.client.get(f"/provenance/{batch_id}", headers={"X-RTR-Key": env.read_key}).json()
    assert prov["provenance"]["device_id"] == env.dev and len(prov["body_sha256"]) == 64 and "body" not in prov
    gj = env.client.get("/cells.geojson", headers={"X-RTR-Key": env.read_key}).json()
    assert gj["features"][0]["properties"]["kind"] == "observed_centroid"
    m = env.client.get("/metrics", headers={"X-RTR-Key": env.read_key}).text
    assert "rtr_live_observations 1" in m and "rtr_live_records_accepted_total 1" in m


def test_public_endpoints(env):
    assert env.client.get("/health").json()["status"] == "ok"
    from rtr_contracts import CONTRACTS_VERSION
    v = env.client.get("/schema").json()["x-contracts-version"]
    assert v == CONTRACTS_VERSION and v.split(".")[0] == "1"          # additive changes only: major stays 1
    html = env.client.get("/map").text
    assert "/static/vendor/maplibre-gl-4.7.1/maplibre-gl.js" in html and "unpkg" not in html and "cdn" not in html.lower()
    js = env.client.get("/static/vendor/maplibre-gl-4.7.1/maplibre-gl.js")
    import hashlib
    sums = dict(l.split("  ")[::-1] for l in env.client.get("/static/vendor/maplibre-gl-4.7.1/SHA256SUMS").text.split("\n") if l)
    assert js.status_code == 200 and hashlib.sha256(js.content).hexdigest() == sums["maplibre-gl.js"]
    c = env.client.get("/collector/rtr_collector.py")
    assert c.status_code == 200 and "def upload" in c.text and c.headers["x-content-sha256"] == hashlib.sha256(c.content).hexdigest()
