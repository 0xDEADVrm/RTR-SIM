"""RTR-AI inside RTR-LIVE: real signed uploads -> scored -> incidents -> analyst API, restart rebuild, scopes."""
import json
import time

import pytest

from rtr_live.client import new_batch, signed_request
from tests.live.conftest import Env, termux_item

GSM = {"type": "gsm", "registered": True, "mcc": 404, "mnc": 45, "lac": 100, "cid": 200, "arfcn": 50, "rssi": -60}


def _phones(env, n):
    return [env.enroll("phones", f"ue-ai-{k}") for k in range(n)]


def _send(env, phones, base_ms, steps, gsm_devices=(), gsm_from=10**9, per_batch=5):
    """Each phone reports every 10 s from one place (5 phones within ~50 m) and uploads every `per_batch` reports,
    round-robin like real collectors. Listed phones fall back to a strong 2G cell from step gsm_from on; the others
    stay on LTE."""
    for start in range(0, steps, per_batch):
        for k, (priv, dev) in enumerate(phones):
            items = []
            for i in range(start, min(start + per_batch, steps)):
                it = termux_item(i, t_ms=base_ms + i * 10_000 + k * 700, boot=f"b-{dev}", ci=123456 + (k % 2),
                                 pci=210 + (k % 2), rsrp=-95 + (i * 7 + k) % 5)
                it["location"]["latitude"] = 13.0827 + k * 1e-4
                if dev in gsm_devices and i >= gsm_from:
                    it["cellinfo"] = [GSM] + it["cellinfo"][1:]
                items.append(it)
            r, *_ = env.post(items, priv=priv, dev=dev)
            assert r.status_code == 200, r.text


@pytest.fixture
def aienv(tmp_path):
    e = Env(tmp_path, ai_ml_warmup=60)
    yield e
    e.close()


def test_every_stored_report_is_scored(aienv):
    env = aienv
    phones = _phones(env, 3)
    _send(env, phones, int(time.time() * 1000) - 900_000, 20)
    assert env.app.state.ai.drain(20)
    n_obs = env.rows("SELECT COUNT(*) n FROM observations")[0]["n"]
    scores = env.rows("SELECT * FROM ai_scores")
    assert n_obs == 60 and len(scores) == 60
    assert all(0 <= s["risk"] <= 1 and 0 <= s["integrity"] <= 1 for s in scores)
    st = env.client.get("/ai/status", headers={"X-RTR-Key": env.read_key}).json()
    assert st["ready"] and st["backlog_reports"] == 0 and st["engine"]["reports_seen"] == 60
    assert st["engine"]["anomaly_model"]["ready"]                      # 60 low-risk reports >= warm-up of 60
    assert env.client.get("/ai/status").status_code == 401


def test_downgrade_raises_a_high_alert_with_evidence(aienv):
    env = aienv
    phones = _phones(env, 5)
    downgraded = {phones[0][1], phones[1][1]}
    _send(env, phones, int(time.time() * 1000) - 900_000, 30, gsm_devices=downgraded, gsm_from=20)
    assert env.app.state.ai.drain(20)
    h = {"X-RTR-Key": env.read_key}
    alerts = env.client.get("/alerts", headers=h).json()
    gsm = [a for a in alerts if a["technology"] == "GSM" and a["kind"] == "infrastructure"]
    assert gsm, alerts
    a = gsm[0]
    assert a["level"] == "high" and a["n_devices_elevated"] >= 2 and a["cell_id"] == 200
    assert "downgrade" in a["detectors"] and any("2G" in r for r in a["reasons"])
    assert a["alternative_explanations"] and "not proof" in a["summary"]
    detail = env.client.get(f"/alerts/{a['incident_id']}", headers=h).json()
    assert detail["evidence"] and all(e["technology"] == "GSM" for e in detail["evidence"])
    assert {e["device_id"] for e in detail["evidence"]} == downgraded
    # LTE reports of the same period are not alerted
    lte_hot = env.rows("SELECT s.risk FROM ai_scores s JOIN observations o USING(record_key) WHERE o.technology='LTE' AND s.risk>=0.5")
    assert lte_hot == []
    assert env.client.get("/alerts", params={"level": "high"}, headers=h).json()


def test_analyst_verdicts_need_analyst_scope_and_do_not_change_scores(aienv):
    env = aienv
    phones = _phones(env, 5)
    _send(env, phones, int(time.time() * 1000) - 900_000, 30, gsm_devices={phones[0][1], phones[1][1]}, gsm_from=20)
    assert env.app.state.ai.drain(20)
    inc = env.client.get("/alerts", headers={"X-RTR-Key": env.read_key}).json()[0]["incident_id"]
    before = env.rows("SELECT record_key, risk, integrity FROM ai_scores ORDER BY record_key")
    url = f"/alerts/{inc}/status"
    assert env.client.post(url, json={"verdict": "false_positive"}, headers={"X-RTR-Key": env.read_key}).status_code == 403
    ak = env.add_source("soc", "reader", ["read", "analyst"])
    assert env.client.post(url, json={"verdict": "maybe"}, headers={"X-RTR-Key": ak}).status_code == 422
    assert env.client.post("/alerts/inc-nope/status", json={"verdict": "investigating"}, headers={"X-RTR-Key": ak}).status_code == 404
    r = env.client.post(url, json={"verdict": "confirmed_malicious", "note": "red-team exercise 12"}, headers={"X-RTR-Key": ak})
    assert r.status_code == 200
    d = env.client.get(f"/alerts/{inc}", headers={"X-RTR-Key": env.read_key}).json()
    assert d["feedback"][-1]["verdict"] == "confirmed_malicious" and d["feedback"][-1]["source_id"] == "soc"
    lst = env.client.get("/alerts", headers={"X-RTR-Key": env.read_key}).json()
    assert [a for a in lst if a["incident_id"] == inc][0]["analyst_verdict"] == "confirmed_malicious"
    assert env.rows("SELECT record_key, risk, integrity FROM ai_scores ORDER BY record_key") == before


def test_restart_rebuilds_state_without_rescoring_or_duplicating_alerts(tmp_path):
    env = Env(tmp_path, ai_ml_warmup=60)
    phones = _phones(env, 5)
    base = int(time.time() * 1000) - 900_000
    _send(env, phones, base, 30, gsm_devices={phones[0][1], phones[1][1]}, gsm_from=20)
    assert env.app.state.ai.drain(20)
    scores1 = env.rows("SELECT record_key, risk FROM ai_scores ORDER BY record_key")
    inc1 = env.rows("SELECT incident_id FROM ai_incidents ORDER BY incident_id")
    env.close()

    env2 = Env.__new__(Env)                                   # same database, new process state
    from fastapi.testclient import TestClient
    from rtr_live.config import Settings
    from rtr_live.service import create_app
    env2.settings = Settings(db_path=tmp_path / "live.db", ai_ml_warmup=60)
    env2.app = create_app(env2.settings)
    env2.client = TestClient(env2.app)
    env2.client.__enter__()
    env2.store = env2.app.state.store
    try:
        ai = env2.app.state.ai
        assert ai.drain(20)
        st = ai.status()
        assert st["rebuilt_from_history"] == 150 and st["scored_since_start"] == 0 and st["engine"]["reports_seen"] == 150
        assert env2.rows("SELECT record_key, risk FROM ai_scores ORDER BY record_key") == scores1
        assert env2.rows("SELECT incident_id FROM ai_incidents ORDER BY incident_id") == inc1
        # state survived: the rebuilt engine knows the cells (no warm-up from zero)
        assert st["engine"]["cells_tracked"] >= 3 and st["engine"]["anomaly_model"]["ready"]
    finally:
        env2.client.__exit__(None, None, None)


def test_simulator_replays_are_not_scored_by_default(tmp_path):
    from rtr_live.ingest import Ingestor  # noqa: F401  (import check)
    env = Env(tmp_path)
    try:
        assert env.app.state.ai.sources == ("android_ue", "operator_file")
    finally:
        env.close()
    env = Env(tmp_path / "b", ai_enabled=False)
    try:
        assert env.app.state.ai is None
        assert env.client.get("/alerts", headers={"X-RTR-Key": env.read_key}).status_code == 404
        r, *_ = env.post([termux_item(0)])
        assert r.status_code == 200                       # ingestion unaffected when AI is off
    finally:
        env.close()


def test_sse_carries_ai_and_alert_events(aienv):
    env = aienv
    bus = env.app.state.bus
    seen = []
    orig = bus.publish
    bus.publish = lambda item: (seen.append(item), orig(item))
    phones = _phones(env, 5)
    _send(env, phones, int(time.time() * 1000) - 900_000, 30, gsm_devices={phones[0][1], phones[1][1]}, gsm_from=20)
    assert env.app.state.ai.drain(20)
    kinds = {e.get("_event", "obs") for e in seen}
    assert {"obs", "ai", "alert"} <= kinds
    alert = [e for e in seen if e.get("_event") == "alert"][0]
    assert alert["change"] in ("opened", "escalated") and alert["source_type"] == "android_ue"
    json.dumps(alert, default=str)
