"""Signing HTTP client for RTR-LIVE (used by simulator replay and the load test; the Termux collector has its own
stdlib-only copy of the same signing scheme)."""
from __future__ import annotations

import gzip
import json
import secrets
import time
import uuid

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .security import sign

UE_PATH = "/ingest/ue"


def signed_request(priv: Ed25519PrivateKey, api_key: str, device_id: str, payload: dict, *, gzip_body: bool = True,
                   clock_offset_ms: int = 0) -> tuple[dict, bytes]:
    raw = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json", "X-RTR-Key": api_key, "X-RTR-Device": device_id}
    if gzip_body:
        raw = gzip.compress(raw, mtime=0)
        headers["Content-Encoding"] = "gzip"
    ts = int(time.time() * 1000) + clock_offset_ms
    nonce = secrets.token_hex(16)
    headers.update({"X-RTR-Timestamp": str(ts), "X-RTR-Nonce": nonce,
                    "X-RTR-Signature": sign(priv, "POST", UE_PATH, ts, nonce, raw)})
    return headers, raw


def new_batch(fmt: str, items: list, collector: dict | None = None) -> dict:
    return {"batch_id": str(uuid.uuid4()), "format": fmt, "items": items, "collector": collector or {},
            "device_clock_ms_at_send": int(time.time() * 1000)}
