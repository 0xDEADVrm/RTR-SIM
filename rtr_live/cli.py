"""RTR-LIVE command line (run on the server host; admin operations touch the database directly).

  python -m rtr_live init                      create the database
  python -m rtr_live add-source ...            create a source and print its API key ONCE
  python -m rtr_live enroll-device ...         register a device's Ed25519 public key
  python -m rtr_live serve ...                 run the API (optionally TLS / mTLS)
  python -m rtr_live import-opencellid FILE    load an OpenCellID dump (weak reference prior)
  python -m rtr_live add-mapping FILE          install an operator-file column mapping
  python -m rtr_live inspect-termux FILE       check a raw Termux capture against the adapter
  python -m rtr_live export --out DIR          separated feature / evaluation parquet export
  python -m rtr_live eval-real --out DIR       alert precision (analyst verdicts) + recall/latency (known incidents)
  python -m rtr_live export-kml --out F.kml    estimated transmitters, observed cells, alerts, mobile-rogue tracks
  python -m rtr_live replay-sim RUN_DIR        stream an RTR-SIM run into the live service (labels never sent)
  python -m rtr_live loadtest                  N concurrent signed device streams; reports latency percentiles
  python -m rtr_live status                    counts and recent integrity events
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from .config import Settings
from .db import Store


def _store(a) -> Store:
    return Store(Path(a.db))


def cmd_init(a):
    s = _store(a)
    (Path(a.db).parent / "mappings").mkdir(parents=True, exist_ok=True)
    print(json.dumps({"db": str(Path(a.db).resolve()), **s.counts()}, indent=2))


def cmd_add_source(a):
    from .security import SCOPES, hash_api_key, new_api_key
    scopes = sorted(set(a.scopes.split(",")))
    if not set(scopes) <= SCOPES:
        sys.exit(f"unknown scope(s): {set(scopes) - SCOPES}; allowed {sorted(SCOPES)}")
    key = new_api_key()
    _store(a).add_source(a.id, a.type, hash_api_key(key), scopes, a.note or "")
    print(f"source '{a.id}' ({a.type}) scopes={','.join(scopes)}")
    print(f"API key (shown once, store it securely): {key}")


def cmd_enroll(a):
    from .security import load_public_key
    load_public_key(a.public_key)
    st = _store(a)
    if not st.query("SELECT 1 FROM sources WHERE source_id=? AND revoked=0", (a.source,)):
        sys.exit(f"unknown or revoked source '{a.source}'")
    st.enroll_device(a.device_id, a.source, a.public_key, a.note or "")
    print(f"device '{a.device_id}' enrolled for source '{a.source}'")


def cmd_revoke(a):
    st = _store(a)
    if a.device_id:
        st.set_device_status(a.device_id, "revoked")
        print(f"device '{a.device_id}' revoked")
    if a.source:
        st.revoke_source(a.source)
        print(f"source '{a.source}' revoked")


def cmd_status(a):
    st = _store(a)
    print(json.dumps(st.counts(), indent=2))
    for r in st.query("SELECT ts_ms, device_id, kind, detail FROM integrity_events ORDER BY id DESC LIMIT ?", (a.events,)):
        print(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(r["ts_ms"] / 1000)), r["kind"], r["device_id"], r["detail"])


def cmd_serve(a):
    import ssl

    import uvicorn
    os.environ["RTR_LIVE_DB_PATH"] = str(Path(a.db))
    kw = {}
    if a.ssl_certfile:
        kw.update(ssl_certfile=a.ssl_certfile, ssl_keyfile=a.ssl_keyfile)
        if a.ssl_ca_certs:                           # mutual TLS: every producer must present a client certificate
            kw.update(ssl_ca_certs=a.ssl_ca_certs, ssl_cert_reqs=ssl.CERT_REQUIRED)
    elif a.host not in ("127.0.0.1", "localhost"):
        print("WARNING: serving without TLS on a non-loopback address. Use --ssl-certfile/--ssl-keyfile (and "
              "--ssl-ca-certs for mTLS) or a TLS reverse proxy before exposing this beyond a trusted LAN.", file=sys.stderr)
    uvicorn.run("rtr_live.service:app_factory", factory=True, host=a.host, port=a.port, log_level=a.log_level, **kw)


def cmd_import_ocid(a):
    from .reference import import_opencellid
    mcc = set(a.mcc.split(",")) if a.mcc else None
    t = time.time()
    r = import_opencellid(_store(a), a.file, mcc=mcc, source=a.source)
    print(json.dumps({**r, "seconds": round(time.time() - t, 1)}))


def cmd_add_mapping(a):
    from .adapters.operator_file import ColumnMapping
    m = ColumnMapping.load(a.file)
    dst = Path(a.db).parent / "mappings" / f"{m.name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.file, dst)
    print(f"mapping '{m.name}' installed at {dst}")


def cmd_inspect_termux(a):
    from .adapters.termux import parse_item
    text = Path(a.file).read_text()
    items = json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    unknown, n_rec, errs = set(), 0, {}
    for it in items:
        res = parse_item(it, device_id="inspect", source_id="inspect")
        unknown |= res.unknown_keys
        n_rec += len(res.records)
        for e in res.errors:
            errs[e] = errs.get(e, 0) + 1
        for r in res.records[: 1 if a.quiet else 3]:
            print(r.radio.technology, r.radio.mcc, r.radio.mnc, "cell", r.radio.cell_id, "pci", r.radio.pci, "tac", r.radio.tac,
                  "| rsrp", r.measurements.rsrp_dbm, "ss_rsrp", r.measurements.ss_rsrp_dbm, "rssi", r.measurements.rssi_dbm,
                  "| neighbours", len(r.neighbours), "| missing", r.collection.missing_reasons)
    print(json.dumps({"items": len(items), "records": n_rec, "errors": errs, "unmapped_keys": sorted(unknown)}, indent=2))
    if unknown:
        print("Unmapped keys found: share this output so the adapter aliases can be extended.", file=sys.stderr)


def cmd_export(a):
    from .export import export
    m = export(_store(a), a.out, include_quarantined=a.include_quarantined)
    print(json.dumps(m["tables"], indent=2))


def cmd_export_kml(a):
    from .kml import build_kml
    st = _store(a)
    c = st.reader()
    try:
        doc, counts = build_kml(c, source_types=tuple(a.source_types.split(",")), alert_status=a.alerts)
    finally:
        c.close()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(json.dumps({"kml": str(out), **counts}, indent=2))


def cmd_eval_real(a):
    from .ai import AI_SCHEMA
    from .real_eval import evaluate_real, load_known_incidents, markdown
    st = _store(a)
    st.ensure_schema(AI_SCHEMA)                    # a database that never ran the AI simply has no alerts yet
    known = load_known_incidents(a.known_incidents) if a.known_incidents else None
    c = st.reader()
    try:
        res = evaluate_real(c, known, level=a.level)
    finally:
        c.close()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "real_eval.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "real_eval.md").write_text(markdown(res))
    print(markdown(res))


def _ensure_devices(st: Store, source: str, source_type: str, device_ids):
    """Create (or reuse) a source + per-device keys for local tools. Returns (api_key, {device_id: private_key})."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from .security import hash_api_key, new_api_key, public_key_b64
    key = new_api_key()
    if st.query("SELECT 1 FROM sources WHERE source_id=?", (source,)):
        with st.write() as c:
            c.execute("UPDATE sources SET key_hash=?, revoked=0 WHERE source_id=?", (hash_api_key(key), source))
    else:
        st.add_source(source, source_type, hash_api_key(key), ["ue"], f"local tool ({source_type})")
    privs = {}
    for d in device_ids:
        p = Ed25519PrivateKey.generate()
        st.enroll_device(d, source, public_key_b64(p), "local tool")
        privs[d] = p
    return key, privs


def cmd_replay_sim(a):
    from datetime import datetime, timezone

    import httpx
    from .adapters.simulator import iter_records
    from .client import new_batch, signed_request
    recs = list(iter_records(a.run_dir, source_id="rtr-sim-replay", retime_to=datetime.now(timezone.utc), limit=a.limit))
    if not recs:
        sys.exit("no records")
    st = _store(a)
    key, privs = _ensure_devices(st, "rtr-sim-replay", "simulator", sorted({r.device_id for r in recs}))
    st.close()
    recs.sort(key=lambda r: r.timestamp)
    t_sim0, t_wall0 = recs[0].timestamp, time.time()
    buf: dict[str, list] = {}
    sent = acc = 0
    import ssl
    verify = ssl.create_default_context(cafile=a.ca_file) if a.ca_file else True
    with httpx.Client(base_url=a.url, timeout=30, verify=verify) as cl:
        def flush(dev):
            nonlocal sent, acc
            items = [r.model_dump(mode="json") for r in buf.pop(dev)]
            for it in items:
                it["provenance"]["source_id"] = "rtr-sim-replay"
            h, body = signed_request(privs[dev], key, dev, new_batch("measurement_v1", items, {"collector_id": "replay-sim"}))
            r = cl.post("/ingest/ue", content=body, headers=h)
            r.raise_for_status()
            sent += 1
            acc += r.json()["accepted"]
        for rec in recs:
            if a.speed > 0:
                due = t_wall0 + (rec.timestamp - t_sim0).total_seconds() / a.speed
                if due > time.time():
                    for dev in list(buf):
                        flush(dev)
                    time.sleep(max(0.0, due - time.time()))
            buf.setdefault(rec.device_id, []).append(rec)
            if len(buf[rec.device_id]) >= a.batch:
                flush(rec.device_id)
        for dev in list(buf):
            flush(dev)
    print(json.dumps({"records": len(recs), "batches": sent, "accepted": acc, "devices": len(privs)}))


def cmd_loadtest(a):
    from .loadtest import run
    st = _store(a)
    key, privs = _ensure_devices(st, "loadtest", "android_ue", [f"load-{i:05d}" for i in range(a.streams)])
    st.close()
    res = run(a.url, key, privs, batches=a.batches, items=a.items, interval_s=a.interval, concurrency=a.concurrency)
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


def main(argv=None):
    s = Settings.from_env()
    p = argparse.ArgumentParser("rtr_live", description="RTR-LIVE real-measurement ingestion")
    p.add_argument("--db", default=str(s.db_path), help="SQLite database path (env RTR_LIVE_DB_PATH)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init").set_defaults(fn=cmd_init)
    x = sub.add_parser("add-source"); x.set_defaults(fn=cmd_add_source)
    x.add_argument("--id", required=True); x.add_argument("--type", required=True, choices=["android_ue", "operator_file", "simulator", "reader"])
    x.add_argument("--scopes", required=True, help="comma list of ue,file,read,admin,analyst"); x.add_argument("--note")
    x = sub.add_parser("enroll-device"); x.set_defaults(fn=cmd_enroll)
    x.add_argument("--source", required=True); x.add_argument("--device-id", required=True)
    x.add_argument("--public-key", required=True, help="base64 raw Ed25519 public key (printed by the collector)"); x.add_argument("--note")
    x = sub.add_parser("revoke"); x.set_defaults(fn=cmd_revoke); x.add_argument("--device-id"); x.add_argument("--source")
    x = sub.add_parser("status"); x.set_defaults(fn=cmd_status); x.add_argument("--events", type=int, default=20)
    x = sub.add_parser("serve"); x.set_defaults(fn=cmd_serve)
    x.add_argument("--host", default="127.0.0.1"); x.add_argument("--port", type=int, default=8787)
    x.add_argument("--ssl-certfile"); x.add_argument("--ssl-keyfile"); x.add_argument("--ssl-ca-certs", help="CA bundle for client certificates (enables mTLS)")
    x.add_argument("--log-level", default="info")
    x = sub.add_parser("import-opencellid"); x.set_defaults(fn=cmd_import_ocid)
    x.add_argument("file"); x.add_argument("--mcc", help="comma list, e.g. 404,405"); x.add_argument("--source", default="opencellid", choices=["opencellid", "operator"])
    x = sub.add_parser("add-mapping"); x.set_defaults(fn=cmd_add_mapping); x.add_argument("file")
    x = sub.add_parser("inspect-termux"); x.set_defaults(fn=cmd_inspect_termux); x.add_argument("file"); x.add_argument("--quiet", action="store_true")
    x = sub.add_parser("export"); x.set_defaults(fn=cmd_export); x.add_argument("--out", required=True); x.add_argument("--include-quarantined", action="store_true")
    x = sub.add_parser("export-kml"); x.set_defaults(fn=cmd_export_kml)
    x.add_argument("--out", required=True, help="output .kml file")
    x.add_argument("--source-types", default="android_ue,operator_file", help="comma list (simulator replays excluded by default)")
    x.add_argument("--alerts", choices=["all", "open", "closed"], default="all")
    x = sub.add_parser("eval-real"); x.set_defaults(fn=cmd_eval_real)
    x.add_argument("--out", default="data/live_eval", help="writes real_eval.json / real_eval.md (never mixed with simulator results)")
    x.add_argument("--known-incidents", help="CSV of independently known incidents: incident_id,technology,mcc,mnc,cell_id,start_utc,end_utc,source")
    x.add_argument("--level", choices=["elevated", "high"], default="high")
    x = sub.add_parser("replay-sim"); x.set_defaults(fn=cmd_replay_sim)
    x.add_argument("run_dir"); x.add_argument("--url", default="http://127.0.0.1:8787"); x.add_argument("--speed", type=float, default=0.0,
                   help="1.0 = real time, 10 = ten times faster, 0 = as fast as possible"); x.add_argument("--batch", type=int, default=20)
    x.add_argument("--limit", type=int); x.add_argument("--ca-file", help="CA for a self-hosted TLS server certificate")
    x = sub.add_parser("loadtest"); x.set_defaults(fn=cmd_loadtest)
    x.add_argument("--url", default="http://127.0.0.1:8787"); x.add_argument("--streams", type=int, default=1000)
    x.add_argument("--batches", type=int, default=3); x.add_argument("--items", type=int, default=6)
    x.add_argument("--interval", type=float, default=1.0); x.add_argument("--concurrency", type=int, default=1000); x.add_argument("--out")
    a = p.parse_args(argv)
    return a.fn(a)
