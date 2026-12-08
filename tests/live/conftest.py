import socket
import threading
import time

import pytest
import uvicorn
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from rtr_live.client import new_batch, signed_request
from rtr_live.config import Settings
from rtr_live.security import hash_api_key, new_api_key, public_key_b64
from rtr_live.service import create_app


def termux_item(i=0, *, t_ms=None, boot="boot-a", mono_step_s=10, rsrp=-95, ci=123456, pci=210, extra_cells=None,
                registered=True, location=True, **kw):
    t_ms = t_ms if t_ms is not None else int(time.time() * 1000) - 60_000 + i * mono_step_s * 1000
    cells = [{"type": "lte", "registered": registered, "mcc": 404, "mnc": 45, "ci": ci, "pci": pci, "tac": 12345,
              "earfcn": 1650, "rsrp": rsrp, "rsrq": -11, "rssnr": 12, "rssi": -65, "timing_advance": 2147483647,
              "asu": 45, "dbm": rsrp, "level": 3},
             {"type": "lte", "registered": False, "mcc": 2147483647, "mnc": 2147483647, "ci": 2147483647, "pci": 77,
              "earfcn": 1650, "rsrp": -108, "rsrq": -14}]
    cells += extra_cells or []
    it = {"device_utc_ms": t_ms, "boottime_ns": 5_000_000_000_000 + i * mono_step_s * 1_000_000_000, "boot_id": boot,
          "cellinfo": cells, "android_sdk": 34, "device_model": "TestPhone", "permission": "fine",
          "location": {"latitude": 13.0827 + i * 1e-4, "longitude": 80.2707, "accuracy": 15.0, "provider": "network"} if location else None,
          "location_age_ms": 2000 if location else None}
    it.update(kw)
    return it


class Env:
    def __init__(self, tmp_path, **settings):
        self.settings = Settings(db_path=tmp_path / "live.db", **settings)
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.store = self.app.state.store
        self.ue_key = self.add_source("phones", "android_ue", ["ue"])
        self.read_key = self.add_source("analyst", "reader", ["read"])
        self.file_key = self.add_source("operator-x", "operator_file", ["file"])
        self.priv, self.dev = self.enroll("phones", "ue-test-0001")

    def add_source(self, sid, stype, scopes):
        k = new_api_key()
        self.store.add_source(sid, stype, hash_api_key(k), scopes)
        return k

    def enroll(self, source, dev):
        p = Ed25519PrivateKey.generate()
        self.store.enroll_device(dev, source, public_key_b64(p))
        return p, dev

    def post(self, items, *, fmt="termux_cellinfo_v1", priv=None, dev=None, key=None, batch=None, **kw):
        doc = batch or new_batch(fmt, items, {"collector_id": "pytest", "app_version": "t"})
        h, body = signed_request(priv or self.priv, key or self.ue_key, dev or self.dev, doc, **kw)
        return self.client.post("/ingest/ue", content=body, headers=h), doc, h, body

    def rows(self, sql="SELECT * FROM observations ORDER BY record_key", args=()):
        return [dict(r) for r in self.store.query(sql, args)]

    def events(self, kind=None):
        return [dict(r) for r in self.store.query("SELECT * FROM integrity_events" + (" WHERE kind=?" if kind else ""),
                                                   (kind,) if kind else ())]

    def close(self):
        self.client.__exit__(None, None, None)


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.close()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class LiveServer:
    """A real uvicorn server in a background thread (real HTTP, real event loop, real SSE)."""

    def __init__(self, settings):
        self.app = create_app(settings)
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        t = time.time()
        while not self.server.started:
            if time.time() - t > 10:
                raise RuntimeError("server did not start")
            time.sleep(0.05)
        return self

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(10)
