"""Real-measurement evaluation: analyst verdicts -> precision; independent known incidents -> recall / latency.
Output is labelled real and never mixed with simulator results."""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import pytest

from rtr_live.real_eval import evaluate_real, load_known_incidents, markdown
from tests.live.conftest import Env
from tests.live.test_ai_live import _phones, _send


def _iso(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def run(tmp_path):
    env = Env(tmp_path, ai_ml_warmup=60)
    phones = _phones(env, 5)
    base = int(time.time() * 1000) - 900_000
    _send(env, phones, base, 30, gsm_devices={phones[0][1], phones[1][1]}, gsm_from=20)
    assert env.app.state.ai.drain(20)
    yield env, base / 1000
    env.close()


def test_precision_recall_latency_from_independent_labels(run):
    env, base = run
    alerts = env.client.get("/alerts", params={"level": "high"}, headers={"X-RTR-Key": env.read_key}).json()
    gsm = [a for a in alerts if a["technology"] == "GSM"][0]
    ak = env.add_source("soc", "reader", ["read", "analyst"])
    assert env.client.post(f"/alerts/{gsm['incident_id']}/status", json={"verdict": "confirmed_malicious"},
                           headers={"X-RTR-Key": ak}).status_code == 200
    known = load_known_incidents(
        "incident_id,technology,mcc,mnc,cell_id,start_utc,end_utc,source\n"
        f"RT-1,GSM,404,45,200,{_iso(base + 190)},{_iso(base + 400)},red-team log\n"         # the 2G capture we ran
        f"RT-2,LTE,404,45,777777,{_iso(base)},{_iso(base + 400)},red-team log\n")            # never happened on air
    c = env.store.reader()
    try:
        res = evaluate_real(c, known)
    finally:
        c.close()
    assert res["data_kind"] == "real" and "Never combine with simulator" in res["disclaimer"]
    d = res["known_incident_detection"]
    assert (d["known_incidents"], d["detected"], d["missed"], d["recall"]) == (2, 1, 1, 0.5)
    rt1 = [x for x in d["incidents"] if x["incident_id"] == "RT-1"][0]
    assert rt1["detected"] and 0 <= rt1["latency_s"] <= 120 and gsm["incident_id"] in rt1["alert_ids"]
    r = res["alert_review"]
    assert r["by_verdict"]["confirmed_malicious"] == 1 and r["precision_over_reviewed"] == 1.0
    assert "REAL measurements" in markdown(res) and "| RT-2 | red-team log | no |" in markdown(res)


def test_without_known_incidents_recall_is_unknown_not_zero(run):
    env, _ = run
    c = env.store.reader()
    try:
        res = evaluate_real(c, None)
    finally:
        c.close()
    assert res["known_incident_detection"]["status"] == "unknown"
    assert res["alert_review"]["precision_over_reviewed"] is None          # nothing reviewed yet: no made-up number
    assert res["alert_review"]["by_verdict"].get("unreviewed", 0) >= 1


def test_known_incidents_file_is_validated(tmp_path):
    with pytest.raises(ValueError, match="missing columns"):
        load_known_incidents("incident_id,cell_id\nX,1\n")
    with pytest.raises(ValueError, match="timezone"):
        load_known_incidents("incident_id,technology,mcc,mnc,cell_id,start_utc,end_utc\nX,LTE,404,45,1,2026-12-01T10:00:00,2026-12-01T11:00:00\n")
    with pytest.raises(ValueError, match="end before start"):
        load_known_incidents("incident_id,technology,mcc,mnc,cell_id,start_utc,end_utc\nX,LTE,404,45,1,2026-12-01T11:00:00Z,2026-12-01T10:00:00Z\n")


def test_eval_real_cli_writes_separate_real_files(run, tmp_path):
    env, base = run
    kf = tmp_path / "known.csv"
    kf.write_text("incident_id,technology,mcc,mnc,cell_id,start_utc,end_utc,source\n"
                  f"RT-1,GSM,404,45,200,{_iso(base + 190)},{_iso(base + 400)},lab\n")
    out = tmp_path / "eval"
    p = subprocess.run([sys.executable, "-m", "rtr_live", "--db", str(env.settings.db_path), "eval-real",
                        "--known-incidents", str(kf), "--out", str(out)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    res = json.loads((out / "real_eval.json").read_text())
    assert res["data_kind"] == "real" and res["known_incident_detection"]["detected"] == 1
    assert (out / "real_eval.md").read_text().startswith("# RTR-AI on REAL measurements")
