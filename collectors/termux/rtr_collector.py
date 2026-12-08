#!/data/data/com.termux/files/usr/bin/env python3
"""RTR-LIVE Termux collector: reads the phone's own cell information and sends signed batches to an RTR-LIVE server.

Runs on an Android phone inside Termux with the Termux:API app. It only READS what Android already exposes to apps
(serving/neighbour cells, signal levels, location, battery). It never collects IMSI, IMEI, phone number, SMS or calls,
and never transmits anything on cellular bands.

Setup (in Termux):
    pkg install python python-cryptography termux-api
    termux-setup-storage            # optional
    # Grant the Termux:API app Location permission ("Allow all the time" for background collection)
    python rtr_collector.py init --server http://<server-ip>:8787 --key <android_ue API key>
    # -> prints device_id and public key: enroll them on the server, then:
    termux-wake-lock
    python rtr_collector.py run --interval 10

Commands: init | run | once | capture | flush | show
Config & key: ~/.rtr/collector.json (0600). Offline spool: ~/.rtr/spool.jsonl (sent and truncated when the server answers).
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

VERSION = "0.1.0"
HOME = Path(os.environ.get("RTR_COLLECTOR_HOME", Path.home() / ".rtr"))
CFG, SPOOL = HOME / "collector.json", HOME / "spool.jsonl"
UE_PATH = "/ingest/ue"
FORMAT = "termux_cellinfo_v1"


# ------------------------------------------------------------------ keys / config
def _ed25519():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
    except ImportError:
        sys.exit("cryptography is missing: run `pkg install python-cryptography`")
    return Ed25519PrivateKey, Encoding, NoEncryption, PrivateFormat, PublicFormat


def load_cfg() -> dict:
    if not CFG.exists():
        sys.exit(f"not initialised: run `python {sys.argv[0]} init --server URL --key KEY` first")
    return json.loads(CFG.read_text())


def save_cfg(cfg: dict):
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = CFG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    os.chmod(tmp, 0o600)
    tmp.replace(CFG)


def private_key(cfg):
    Priv, *_ = _ed25519()
    return Priv.from_private_bytes(base64.b64decode(cfg["private_key"]))


def cmd_init(a):
    Priv, Enc, NoEnc, PrivFmt, PubFmt = _ed25519()
    if CFG.exists() and not a.force:
        sys.exit(f"{CFG} exists (use --force to replace the device identity)")
    k = Priv.generate()
    cfg = {"server": a.server.rstrip("/"), "api_key": a.key, "device_id": "ue-" + uuid.uuid4().hex[:16],
           "private_key": base64.b64encode(k.private_bytes(Enc.Raw, PrivFmt.Raw, NoEnc())).decode(),
           "public_key": base64.b64encode(k.public_key().public_bytes(Enc.Raw, PubFmt.Raw)).decode(),
           "clock_offset_ms": 0, "verify_tls": not a.insecure, "ca_file": a.ca_file,
           "client_cert": a.client_cert, "client_key": a.client_key}
    save_cfg(cfg)
    print("Device identity created (random; not linked to IMEI/IMSI).")
    print(f"  device_id : {cfg['device_id']}\n  public_key: {cfg['public_key']}")
    print("Enroll it on the server host:\n  .venv/bin/python -m rtr_live enroll-device --source <source-id> "
          f"--device-id {cfg['device_id']} --public-key {cfg['public_key']}")


# ------------------------------------------------------------------ sensors (Termux:API)
def termux_json(cmd: list[str], timeout: float):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        sys.exit(f"{cmd[0]} not found: run `pkg install termux-api` and install the Termux:API app")
    except subprocess.TimeoutExpired:
        return None, "timeout"
    txt = out.stdout.strip()
    if not txt:
        return None, (out.stderr.strip() or "empty output")[:200]
    try:
        return json.loads(txt), None
    except json.JSONDecodeError:
        return None, ("non-JSON output: " + txt[:160])


def boottime_ns():
    try:
        return time.clock_gettime_ns(time.CLOCK_BOOTTIME)     # counts deep sleep, unlike CLOCK_MONOTONIC
    except (AttributeError, OSError):
        return time.monotonic_ns()


def boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def getprop(name):
    try:
        return subprocess.run(["getprop", name], capture_output=True, text=True, timeout=3).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


class Poller:
    def __init__(self, a):
        self.a, self.n = a, 0
        self.loc, self.loc_at, self.batt = None, None, None
        sdk = getprop("ro.build.version.sdk")
        self.sdk = int(sdk) if sdk and sdk.isdigit() else None
        self.model = getprop("ro.product.model")

    def poll(self) -> dict | None:
        cells, err = termux_json(["termux-telephony-cellinfo"], self.a.timeout)
        if err or not isinstance(cells, list):
            msg = err or f"unexpected output type {type(cells).__name__}"
            if isinstance(cells, dict) and "error" in json.dumps(cells).lower():
                msg = json.dumps(cells)[:200]
            print(f"[warn] cellinfo: {msg}  (Android 10+ needs the Termux:API Location permission)", file=sys.stderr)
            return None
        if self.n % self.a.location_every == 0:
            loc, lerr = termux_json(["termux-location", "-p", self.a.provider, "-r", "once"], self.a.location_timeout)
            if isinstance(loc, dict) and "latitude" in loc:
                self.loc, self.loc_at = loc, time.monotonic()
            elif lerr:
                print(f"[warn] location: {lerr}", file=sys.stderr)
        if self.n % 30 == 0:
            b, _ = termux_json(["termux-battery-status"], 5)
            self.batt = b if isinstance(b, dict) else None
        self.n += 1
        loc_age = int((time.monotonic() - self.loc_at) * 1000) if self.loc_at else None
        stale = loc_age is not None and loc_age > self.a.max_location_age * 1000
        return {"device_utc_ms": int(time.time() * 1000), "boottime_ns": boottime_ns(), "boot_id": boot_id(),
                "cellinfo": cells, "location": None if stale else self.loc, "location_age_ms": None if stale else loc_age,
                "battery": {"percentage": self.batt.get("percentage")} if self.batt else None,
                "android_sdk": self.sdk, "device_model": self.model,
                "permission": "fine" if self.loc and self.a.provider == "gps" else ("coarse" if self.loc else None)}


# ------------------------------------------------------------------ spool & upload
def spool_append(item: dict):
    HOME.mkdir(parents=True, exist_ok=True)
    with open(SPOOL, "a") as f:
        f.write(json.dumps(item, separators=(",", ":")) + "\n")


def spool_read(limit: int) -> list:
    if not SPOOL.exists():
        return []
    out = []
    with open(SPOOL) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            if len(out) >= limit:
                break
    return out


def spool_drop(n: int):
    lines = SPOOL.read_text().splitlines(keepends=True) if SPOOL.exists() else []
    tmp = SPOOL.with_suffix(".tmp")
    tmp.write_text("".join(lines[n:]))
    tmp.replace(SPOOL)


def tls_context(cfg):
    """TLS for https:// servers: optional private CA (self-hosted server cert) and client certificate (mTLS)."""
    import ssl
    if not cfg["server"].startswith("https://"):
        return None
    if not cfg.get("verify_tls", True):
        ctx = ssl._create_unverified_context()
    else:
        ctx = ssl.create_default_context(cafile=cfg.get("ca_file") or None)
    if cfg.get("client_cert"):
        ctx.load_cert_chain(cfg["client_cert"], cfg.get("client_key") or None)
    return ctx


def http(cfg, method, path, body=None, headers=None, timeout=20):
    ctx = tls_context(cfg)
    req = urllib.request.Request(cfg["server"] + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except json.JSONDecodeError:
            return e.code, {}


def sync_clock(cfg):
    """Learn the server clock offset so signed timestamps fall in the replay window even if the phone clock is off.
    The raw device clock is still sent (device_clock_ms_at_send) so the server can measure the true skew."""
    t0 = time.time()
    code, body = http(cfg, "GET", "/health", timeout=10)
    if code == 200 and "server_time_ms" in body:
        rtt = time.time() - t0
        cfg["clock_offset_ms"] = int(body["server_time_ms"] - (t0 + rtt / 2) * 1000)
        save_cfg(cfg)
    return code


def upload(cfg, max_items: int) -> tuple[int, int]:
    """Send spooled items in batches. Returns (sent, remaining). Stops at the first failure (kept for retry)."""
    priv = private_key(cfg)
    sent = 0
    while True:
        items = spool_read(max_items)
        if not items:
            return sent, 0
        doc = {"batch_id": hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:32],  # stable on retry
               "format": FORMAT, "items": items, "device_clock_ms_at_send": int(time.time() * 1000),
               "collector": {"collector_id": "termux", "app_version": VERSION}}
        raw = gzip.compress(json.dumps(doc, separators=(",", ":")).encode(), mtime=0)
        ts = int(time.time() * 1000) + int(cfg.get("clock_offset_ms", 0))
        nonce = secrets.token_hex(16)
        msg = f"POST\n{UE_PATH}\n{ts}\n{nonce}\n{hashlib.sha256(raw).hexdigest()}".encode()
        headers = {"Content-Type": "application/json", "Content-Encoding": "gzip", "X-RTR-Key": cfg["api_key"],
                   "X-RTR-Device": cfg["device_id"], "X-RTR-Timestamp": str(ts), "X-RTR-Nonce": nonce,
                   "X-RTR-Signature": base64.b64encode(priv.sign(msg)).decode()}
        try:
            code, body = http(cfg, "POST", UE_PATH, raw, headers)
        except (urllib.error.URLError, OSError) as e:
            print(f"[warn] upload failed: {e}; {len(items)}+ items kept in spool", file=sys.stderr)
            return sent, len(items)
        if code == 200:
            spool_drop(len(items))
            sent += len(items)
            print(f"[ok] batch {doc['batch_id'][:8]} {body.get('status')}: accepted={body.get('accepted')} "
                  f"rejected={body.get('rejected')} quarantined={body.get('quarantined')}")
            for e in body.get("errors", [])[:3]:
                print(f"     item {e['index']}: {e['reason']}")
        elif code == 401 and "window" in str(body.get("detail", "")):
            print("[warn] clock outside replay window; re-syncing with server", file=sys.stderr)
            sync_clock(cfg)
            return sent, len(items)
        elif code in (400, 409, 413, 415, 422) and "nonce" not in str(body.get("detail", "")):
            print(f"[error] server rejected batch ({code}): {body.get('detail')}; moving it to spool.rejected", file=sys.stderr)
            with open(HOME / "spool.rejected", "a") as f:
                f.write(json.dumps(doc) + "\n")
            spool_drop(len(items))
        else:
            print(f"[warn] server answered {code}: {body.get('detail')}; will retry", file=sys.stderr)
            return sent, len(items)


# ------------------------------------------------------------------ commands
def cmd_run(a, once=False):
    cfg = load_cfg()
    try:
        sync_clock(cfg)
    except (urllib.error.URLError, OSError):
        print("[warn] server unreachable; collecting offline into the spool", file=sys.stderr)
    p = Poller(a)
    backoff = a.interval
    last_up = 0.0
    while True:
        t = time.monotonic()
        item = p.poll()
        if item:
            spool_append(item)
            reg = [c for c in item["cellinfo"] if isinstance(c, dict) and c.get("registered")]
            print(f"[poll] {len(item['cellinfo'])} cells ({len(reg)} serving) loc={'yes' if item['location'] else 'no'}")
        if once or time.monotonic() - last_up >= a.upload_every:
            try:
                _, remaining = upload(cfg, a.batch)
                backoff = a.interval if remaining == 0 else min(backoff * 2, 300)
            except Exception as e:  # noqa: BLE001 - never stop collecting because of an upload problem
                print(f"[warn] upload error: {e}", file=sys.stderr)
                backoff = min(backoff * 2, 300)
            last_up = time.monotonic()
        if once:
            return
        time.sleep(max(0.0, a.interval - (time.monotonic() - t)))


def cmd_capture(a):
    """Raw capture for verifying the adapter: writes JSONL that `python -m rtr_live inspect-termux FILE` reads."""
    p = Poller(a)
    with open(a.out, "a") as f:
        for _ in range(a.count):
            item = p.poll()
            if item:
                f.write(json.dumps(item) + "\n")
                print(f"captured {len(item['cellinfo'])} cells")
            time.sleep(a.interval)
    print(f"wrote {a.out}")


def cmd_flush(a):
    cfg = load_cfg()
    sync_clock(cfg)
    sent, remaining = upload(cfg, a.batch)
    print(f"sent {sent}, remaining {remaining}")


def cmd_show(a):
    cfg = load_cfg()
    n = sum(1 for _ in open(SPOOL)) if SPOOL.exists() else 0
    print(json.dumps({"server": cfg["server"], "device_id": cfg["device_id"], "public_key": cfg["public_key"],
                      "clock_offset_ms": cfg.get("clock_offset_ms"), "spooled_items": n}, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser("rtr_collector")
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("init"); x.add_argument("--server", required=True); x.add_argument("--key", required=True)
    x.add_argument("--force", action="store_true"); x.add_argument("--insecure", action="store_true",
                                                                    help="skip TLS verification (lab only; prefer --ca-file)")
    x.add_argument("--ca-file", help="CA certificate that signed the server certificate (self-hosted TLS)")
    x.add_argument("--client-cert", help="client certificate PEM for mutual TLS"); x.add_argument("--client-key", help="client key PEM")
    for name in ("run", "once", "capture"):
        x = sub.add_parser(name)
        x.add_argument("--interval", type=float, default=10.0, help="seconds between cell polls")
        x.add_argument("--location-every", type=int, default=3, help="refresh location every N polls")
        x.add_argument("--provider", choices=["gps", "network", "passive"], default="network")
        x.add_argument("--timeout", type=float, default=15.0); x.add_argument("--location-timeout", type=float, default=30.0)
        x.add_argument("--max-location-age", type=float, default=120.0, help="drop location older than this (s)")
        x.add_argument("--upload-every", type=float, default=30.0); x.add_argument("--batch", type=int, default=100)
        if name == "capture":
            x.add_argument("--out", default="capture.jsonl"); x.add_argument("--count", type=int, default=5)
    x = sub.add_parser("flush"); x.add_argument("--batch", type=int, default=100)
    sub.add_parser("show")
    a = p.parse_args(argv)
    {"init": cmd_init, "run": cmd_run, "once": lambda a: cmd_run(a, once=True), "capture": cmd_capture,
     "flush": cmd_flush, "show": cmd_show}[a.cmd](a)


if __name__ == "__main__":
    main()
