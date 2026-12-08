"""Real HTTP: uvicorn in a thread, the actual Termux collector script as a subprocess, SSE, load generator."""
import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from rtr_live.config import Settings
from rtr_live.security import hash_api_key, new_api_key
from tests.live.conftest import LiveServer, termux_item

ROOT = Path(__file__).resolve().parents[2]
COLLECTOR = ROOT / "collectors" / "termux" / "rtr_collector.py"


@pytest.fixture
def server(tmp_path):
    with LiveServer(Settings(db_path=tmp_path / "srv" / "live.db")) as s:
        st = s.app.state.store
        s.ue_key, s.read_key = new_api_key(), new_api_key()
        st.add_source("phones", "android_ue", hash_api_key(s.ue_key), ["ue"])
        st.add_source("analyst", "reader", hash_api_key(s.read_key), ["read"])
        yield s


def fake_termux(bin_dir: Path, cells: list, location: dict | None):
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "cells.json").write_text(json.dumps(cells))
    (bin_dir / "loc.json").write_text(json.dumps(location or {}))
    scripts = {
        "termux-telephony-cellinfo": f'cat "{bin_dir}/cells.json"',
        "termux-location": f'cat "{bin_dir}/loc.json"',
        "termux-battery-status": 'echo \'{"percentage": 81, "status": "DISCHARGING"}\'',
        "getprop": 'case "$1" in ro.build.version.sdk) echo 34;; ro.product.model) echo Pixel-Test;; esac',
    }
    for name, body in scripts.items():
        p = bin_dir / name
        p.write_text("#!/bin/sh\n" + body + "\n")
        p.chmod(p.stat().st_mode | stat.S_IEXEC)


def run_collector(args, home: Path, bin_dir: Path, check=True):
    env = dict(os.environ, RTR_COLLECTOR_HOME=str(home), PATH=f"{bin_dir}:{os.environ['PATH']}")
    r = subprocess.run([sys.executable, str(COLLECTOR), *args], env=env, capture_output=True, text=True, timeout=60)
    if check and r.returncode != 0:
        raise AssertionError(r.stdout + r.stderr)
    return r


def test_phone_collector_end_to_end_with_offline_spool(server, tmp_path):
    home, bins = tmp_path / "phone" / ".rtr", tmp_path / "phone" / "bin"
    cells = termux_item(0)["cellinfo"]
    fake_termux(bins, cells, {"latitude": 13.0827, "longitude": 80.2707, "accuracy": 12.0, "provider": "network"})
    out = run_collector(["init", "--server", server.url, "--key", server.ue_key], home, bins).stdout
    cfg = json.loads((home / "collector.json").read_text())
    assert cfg["device_id"] in out and oct((home / "collector.json").stat().st_mode)[-3:] == "600"
    st = server.app.state.store
    # not yet enrolled -> server answers 403, item stays in the spool
    r = run_collector(["once", "--interval", "0", "--location-every", "1"], home, bins)
    assert "403" in r.stderr and len((home / "spool.jsonl").read_text().splitlines()) == 1
    st.enroll_device(cfg["device_id"], "phones", cfg["public_key"])
    r = run_collector(["flush"], home, bins)
    assert "sent 1" in r.stdout, r.stdout + r.stderr
    rows = [dict(x) for x in st.query("SELECT * FROM observations")]
    assert len(rows) == 1 and rows[0]["device_id"] == cfg["device_id"] and rows[0]["cell_id"] == 123456
    assert rows[0]["latitude"] == 13.0827 and rows[0]["api_level"] == 34 and rows[0]["device_model"] == "Pixel-Test"
    assert rows[0]["battery_pct"] == 81 and rows[0]["clock_quality"] == "ok" and rows[0]["collector_id"] == "termux"
    # server down: collect offline, then deliver later without duplicates
    good = cfg["server"]
    cfg["server"] = "http://127.0.0.1:9"
    (home / "collector.json").write_text(json.dumps(cfg))
    for _ in range(2):
        run_collector(["once", "--interval", "0"], home, bins)
    assert len((home / "spool.jsonl").read_text().splitlines()) == 2
    cfg["server"] = good
    (home / "collector.json").write_text(json.dumps(cfg))
    assert "sent 2" in run_collector(["flush"], home, bins).stdout
    assert st.counts()["observations"] == 3 and (home / "spool.jsonl").read_text() == ""
    dts = [x[0] for x in st.query("SELECT dt_prev_ms FROM observations ORDER BY record_key")]
    assert dts[0] is None and all(d is not None and d >= 0 for d in dts[1:])     # CLOCK_BOOTTIME intervals


def test_collector_reports_permission_problem(server, tmp_path):
    home, bins = tmp_path / "p" / ".rtr", tmp_path / "p" / "bin"
    fake_termux(bins, [], None)
    (bins / "termux-telephony-cellinfo").write_text('#!/bin/sh\necho \'{"error": "Not allowed to access cell info"}\'\n')
    run_collector(["init", "--server", server.url, "--key", server.ue_key], home, bins)
    r = run_collector(["capture", "--count", "1", "--interval", "0", "--out", str(tmp_path / "cap.jsonl")], home, bins)
    assert "Location permission" in r.stderr


def test_capture_then_inspect(server, tmp_path):
    home, bins = tmp_path / "c" / ".rtr", tmp_path / "c" / "bin"
    cells = termux_item(0)["cellinfo"]
    cells[0]["mystery_field"] = 1
    fake_termux(bins, cells, {"latitude": 13.0, "longitude": 80.0, "accuracy": 30})
    run_collector(["init", "--server", server.url, "--key", server.ue_key], home, bins)
    cap = tmp_path / "cap.jsonl"
    run_collector(["capture", "--count", "2", "--interval", "0", "--out", str(cap)], home, bins)
    r = subprocess.run([sys.executable, "-m", "rtr_live", "--db", str(tmp_path / "x.db"), "inspect-termux", str(cap)],
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    summary = json.loads(r.stdout[r.stdout.index("{\n"):])
    assert summary["items"] == 2 and summary["records"] == 2 and summary["unmapped_keys"] == ["mystery_field"]


def test_sse_stream_delivers_live_reports(server):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from rtr_live.client import new_batch, signed_request
    from rtr_live.security import public_key_b64
    p = Ed25519PrivateKey.generate()
    server.app.state.store.enroll_device("ue-sse", "phones", public_key_b64(p))
    got, ready = [], threading.Event()

    def listen():
        with httpx.stream("GET", f"{server.url}/stream/observations", params={"key": server.read_key}, timeout=20) as r:
            for line in r.iter_lines():
                if line.startswith("event: hello"):
                    ready.set()
                if line.startswith("data:") and "cell_id" in line:
                    got.append(json.loads(line[5:]))
                    return
    t = threading.Thread(target=listen, daemon=True)
    t.start()
    assert ready.wait(10)
    h, body = signed_request(p, server.ue_key, "ue-sse", new_batch("termux_cellinfo_v1", [termux_item(0)]))
    assert httpx.post(server.url + "/ingest/ue", content=body, headers=h).status_code == 200
    t.join(10)
    assert got and got[0]["cell_id"] == 123456 and got[0]["source_type"] == "android_ue"


def test_loadtest_smoke(server):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from rtr_live.loadtest import run
    from rtr_live.security import public_key_b64
    st = server.app.state.store
    privs = {}
    for i in range(20):
        p = Ed25519PrivateKey.generate()
        st.enroll_device(f"load-{i}", "phones", public_key_b64(p))
        privs[f"load-{i}"] = p
    res = run(server.url, server.ue_key, privs, batches=2, items=3, interval_s=0.2, concurrency=20)
    assert res["requests"] == 40 and res["errors"] == {} and st.counts()["observations"] == 120


def test_collector_mutual_tls(tmp_path):
    """Server requires a client certificate (mTLS); the collector presents one and verifies the server via a private CA."""
    import datetime as dt
    import ssl

    import uvicorn
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    def cert(name, issuer_key=None, issuer_name=None, ca=False, san=None):
        k = ec.generate_private_key(ec.SECP256R1())
        subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
        b = (x509.CertificateBuilder().subject_name(subj).issuer_name(issuer_name or subj).public_key(k.public_key())
             .serial_number(x509.random_serial_number()).not_valid_before(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=1))
             .not_valid_after(dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1))
             .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
             .add_extension(x509.SubjectKeyIdentifier.from_public_key(k.public_key()), critical=False)
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key((issuer_key or k).public_key()), critical=False))
        if ca:   # Python >= 3.13 verifies strictly (VERIFY_X509_STRICT): CA needs keyCertSign, all certs need SKI/AKI
            b = b.add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False,
                                              key_encipherment=False, data_encipherment=False, key_agreement=False,
                                              encipher_only=False, decipher_only=False), critical=True)
        if san:
            b = b.add_extension(x509.SubjectAlternativeName([x509.IPAddress(__import__("ipaddress").ip_address(san))]), critical=False)
        return k, b.sign(issuer_key or k, hashes.SHA256())

    def write(k, c, stem):
        kp, cp = tmp_path / f"{stem}.key", tmp_path / f"{stem}.pem"
        kp.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        cp.write_bytes(c.public_bytes(serialization.Encoding.PEM))
        return str(kp), str(cp)
    ca_k, ca_c = cert("rtr-test-ca", ca=True)
    srv_k, srv_c = cert("rtr-server", ca_k, ca_c.subject, san="127.0.0.1")
    cli_k, cli_c = cert("phone-1", ca_k, ca_c.subject)
    _, ca_pem = write(ca_k, ca_c, "ca")
    srv_key, srv_pem = write(srv_k, srv_c, "server")
    cli_key, cli_pem = write(cli_k, cli_c, "client")

    from tests.live.conftest import free_port
    from rtr_live.service import create_app
    app = create_app(Settings(db_path=tmp_path / "tls" / "live.db"))
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", ssl_keyfile=srv_key,
                                        ssl_certfile=srv_pem, ssl_ca_certs=ca_pem, ssl_cert_reqs=ssl.CERT_REQUIRED))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.05)
    try:
        key = new_api_key()
        app.state.store.add_source("phones", "android_ue", hash_api_key(key), ["ue"])
        url = f"https://127.0.0.1:{port}"
        with pytest.raises(httpx.HTTPError):                       # no client certificate -> TLS handshake refused
            httpx.get(url + "/health", verify=ssl.create_default_context(cafile=ca_pem)).raise_for_status()
        home, bins = tmp_path / "ph" / ".rtr", tmp_path / "ph" / "bin"
        fake_termux(bins, termux_item(0)["cellinfo"], {"latitude": 13.0, "longitude": 80.0, "accuracy": 10})
        run_collector(["init", "--server", url, "--key", key, "--ca-file", ca_pem, "--client-cert", cli_pem,
                       "--client-key", cli_key], home, bins)
        cfg = json.loads((home / "collector.json").read_text())
        app.state.store.enroll_device(cfg["device_id"], "phones", cfg["public_key"])
        r = run_collector(["once", "--interval", "0"], home, bins)
        assert "[ok]" in r.stdout, r.stdout + r.stderr
        assert app.state.store.counts()["observations"] == 1
    finally:
        srv.should_exit = True
        t.join(10)
