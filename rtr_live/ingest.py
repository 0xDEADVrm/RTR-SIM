"""Ingest pipeline: authenticate -> verify signature -> replay/rate checks -> decode -> adapt -> normalise -> reference
lookup -> one transaction (raw batch, observations, neighbours, dead letters, integrity events) -> publish live.

The raw request body is stored append-only next to the normalised rows, so any batch can be re-processed with a newer
adapter and its provenance (SHA-256, source, device, collector) is always traceable.
"""
from __future__ import annotations

import collections
import hashlib
import json
import threading
import time
import zlib

from rtr_contracts.measurement import MeasurementRecord
from rtr_contracts.schema import flatten

from . import reference
from .adapters import measurement_v1 as mv1_adapter
from .adapters import termux as termux_adapter
from .adapters.common import AdapterResult
from .adapters.operator_file import ColumnMapping, GenericCSVParser
from .bus import Bus
from .config import Settings
from .db import NB_COLUMNS, OBS_COLUMNS, Store, now_ms
from .normalize import StreamState, clock_quality, interval, stream_key
from .ratelimit import TokenBucket
from .security import hash_api_key, verify

ADAPTERS = {termux_adapter.FORMAT: termux_adapter.parse_item, mv1_adapter.FORMAT: mv1_adapter.parse_item}


class IngestError(Exception):
    def __init__(self, status: int, detail: str, headers: dict | None = None):
        super().__init__(detail)
        self.status, self.detail, self.headers = status, detail, headers or {}


def decode_body(raw: bytes, encoding: str | None, limit: int) -> bytes:
    if not encoding or encoding.lower() == "identity":
        return raw
    if encoding.lower() != "gzip":
        raise IngestError(415, f"unsupported Content-Encoding {encoding}")
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        out = d.decompress(raw, limit + 1)
    except zlib.error:
        raise IngestError(400, "invalid gzip body")
    if len(out) > limit or d.unconsumed_tail:
        raise IngestError(413, "decompressed body too large")
    return out


class Ingestor:
    def __init__(self, store: Store, settings: Settings, bus: Bus | None = None):
        self.store, self.s, self.bus = store, settings, bus
        self.batch_bucket = TokenBucket(settings.rate_batches_per_min)
        self.item_bucket = TokenBucket(settings.rate_items_per_min)
        self.metrics = collections.Counter()
        self.latency_ms = collections.deque(maxlen=5000)
        self._seen_unknown: set = set()
        self._streams: dict[str, StreamState] = {}
        self._mlock = threading.Lock()
        self.listeners: list = []                 # called after every committed batch (e.g. the AI worker's wake-up)

    # ------------------------------------------------------------------ auth
    def authenticate(self, api_key: str | None, scope: str):
        if not api_key:
            raise IngestError(401, "missing API key")
        src = self.store.source_by_key_hash(hash_api_key(api_key))
        if src is None:
            self._count("auth_failed")
            raise IngestError(401, "invalid API key")
        if scope not in src["scopes"].split(","):
            raise IngestError(403, f"API key lacks scope '{scope}'")
        return src

    def _count(self, k, n=1):
        with self._mlock:
            self.metrics[k] += n

    # ------------------------------------------------------------------ UE batches
    def handle_ue(self, headers: dict, raw: bytes, method: str, path: str) -> dict:
        t_start = time.perf_counter()
        h = {k.lower(): v for k, v in headers.items()}
        if len(raw) > self.s.max_body_bytes:
            raise IngestError(413, "request body too large")
        src = self.authenticate(h.get("x-rtr-key"), "ue")
        device_id = h.get("x-rtr-device", "")
        dev = self.store.device(device_id) if device_id else None
        if dev is None or dev["source_id"] != src["source_id"]:
            raise IngestError(403, "device not enrolled for this source")
        if dev["status"] != "active":
            raise IngestError(403, f"device is {dev['status']}")
        ts, nonce, sig = h.get("x-rtr-timestamp", ""), h.get("x-rtr-nonce", ""), h.get("x-rtr-signature", "")
        if not (ts.isdigit() and 8 <= len(nonce) <= 64 and sig):
            raise IngestError(401, "missing or malformed signature headers")
        if not verify(dev["public_key"], sig, method, path, ts, nonce, raw):
            self.store.log_event("bad_signature", src["source_id"], device_id, {"path": path})
            self._count("bad_signature")
            raise IngestError(401, "invalid signature")
        received = now_ms()
        skew = int(ts) - received
        if abs(skew) > self.s.replay_window_s * 1000:
            raise IngestError(401, f"request timestamp outside +-{self.s.replay_window_s}s window "
                                   f"(server_time_ms={received}); sync the collector clock offset via /health")
        if not self.store.use_nonce(device_id, nonce, self.s.replay_window_s * 1000):
            self.store.log_event("replayed_nonce", src["source_id"], device_id, {"nonce": nonce})
            self._count("replay_rejected")
            raise IngestError(409, "replayed request (nonce already used)")
        if not self.batch_bucket.take(device_id):
            self.store.log_event("rate_limited", src["source_id"], device_id, {"kind": "batches"})
            self._count("rate_limited")
            raise IngestError(429, "too many batches", {"Retry-After": "10"})
        body = decode_body(raw, h.get("content-encoding"), self.s.max_decompressed_bytes)
        try:
            doc = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise IngestError(422, "body is not valid JSON")
        if not isinstance(doc, dict) or not isinstance(doc.get("items"), list) or not isinstance(doc.get("batch_id"), str):
            raise IngestError(422, "body must be {batch_id: str, format: str, items: [...]}")
        batch_id, fmt = doc["batch_id"][:128], doc.get("format", "")
        if fmt not in ADAPTERS:
            raise IngestError(415, f"unknown format '{fmt}'; supported: {sorted(ADAPTERS)}")
        items = doc["items"]
        if not items or len(items) > self.s.max_items_per_batch:
            raise IngestError(413, f"batch must hold 1..{self.s.max_items_per_batch} items")
        if not self.item_bucket.take(device_id, len(items)):
            self.store.log_event("rate_limited", src["source_id"], device_id, {"kind": "items", "n": len(items)})
            self._count("rate_limited")
            raise IngestError(429, "too many items", {"Retry-After": "30"})
        sha = hashlib.sha256(raw).hexdigest()
        # Idempotency is on the items, not the raw bytes: a retry legitimately carries a new send-time clock.
        content = hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        dup = self._duplicate(batch_id, content, src["source_id"], device_id)
        if dup:
            return dup
        send_clock = doc.get("device_clock_ms_at_send")
        batch_skew = int(send_clock) - received if isinstance(send_clock, (int, float)) else None
        collector = doc.get("collector") if isinstance(doc.get("collector"), dict) else {}
        if fmt == termux_adapter.FORMAT and src["source_type"] != "android_ue":
            raise IngestError(403, "termux format is only accepted from android_ue sources")
        adapt = ADAPTERS[fmt]
        per_item: list[tuple[int, AdapterResult]] = []
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                per_item.append((i, AdapterResult(errors=["item is not an object"])))
                continue
            n_cells = len(it.get("cellinfo") or []) if fmt == termux_adapter.FORMAT else len(it.get("neighbours") or [])
            if n_cells > self.s.max_neighbours + 4:
                self.store.log_event("excessive_neighbours", src["source_id"], device_id, {"item": i, "n": n_cells})
                per_item.append((i, AdapterResult(errors=[f"{n_cells} cells in one report exceeds {self.s.max_neighbours}"])))
                continue
            res = adapt(it, device_id=device_id, source_id=src["source_id"], collector=collector, source_type=src["source_type"])
            if fmt == termux_adapter.FORMAT and isinstance(send_clock, (int, float)) and isinstance(it.get("device_utc_ms"), (int, float)) \
                    and it["device_utc_ms"] > send_clock + 60_000:
                res = AdapterResult(errors=["report timestamp is after the batch send time"])
            per_item.append((i, res))
            if res.unknown_keys:
                key = (device_id, frozenset(res.unknown_keys))
                if key not in self._seen_unknown:
                    self._seen_unknown.add(key)
                    self.store.log_event("adapter_unknown_keys", src["source_id"], device_id,
                                         {"format": fmt, "keys": sorted(res.unknown_keys)})
        prov = {"source_id": src["source_id"], "source_type": src["source_type"], "device_id": device_id,
                "collector": collector, "format": fmt, "device_clock_ms_at_send": send_clock,
                "clock_skew_ms": batch_skew, "content_encoding": h.get("content-encoding")}
        out = self._commit(batch_id, sha, raw, h.get("content-encoding"), fmt, src["source_id"], device_id, received,
                           per_item, batch_skew, prov, content_sha=content)
        self.latency_ms.append((time.perf_counter() - t_start) * 1000)
        return out

    def _duplicate(self, batch_id, sha, source_id, device_id):
        b = self.store.batch(batch_id)
        if b is None:
            return None
        if b["content_sha256"] != sha or b["source_id"] != source_id:
            self.store.log_event("batch_id_conflict", source_id, device_id, {"batch_id": batch_id})
            raise IngestError(409, "batch_id already used with different content")
        self._count("duplicate_batches")
        return {"batch_id": batch_id, "status": "duplicate", "accepted": b["n_accepted"], "rejected": b["n_rejected"],
                "quarantined": b["n_quarantined"], "body_sha256": b["body_sha256"], "server_time_ms": now_ms()}

    # ------------------------------------------------------------------ operator files
    def handle_file(self, headers: dict, raw: bytes, mapping: ColumnMapping) -> dict:
        h = {k.lower(): v for k, v in headers.items()}
        if len(raw) > self.s.max_body_bytes:
            raise IngestError(413, "file too large for one request; split it")
        src = self.authenticate(h.get("x-rtr-key"), "file")
        batch_id = (h.get("x-rtr-batch-id") or "")[:128]
        if not batch_id:
            raise IngestError(422, "X-RTR-Batch-Id header required (idempotency key)")
        body = decode_body(raw, h.get("content-encoding"), self.s.max_decompressed_bytes)
        sha = hashlib.sha256(raw).hexdigest()
        dup = self._duplicate(batch_id, sha, src["source_id"], None)
        if dup:
            return dup
        received = now_ms()
        per_item = []
        for i, rec in GenericCSVParser(mapping).parse(body, source_id=src["source_id"], batch_id=batch_id):
            per_item.append((i, AdapterResult(records=[rec]) if isinstance(rec, MeasurementRecord) else AdapterResult(errors=[rec])))
        if len(per_item) > 200_000:
            raise IngestError(413, "too many rows in one file")
        prov = {"source_id": src["source_id"], "source_type": src["source_type"], "mapping": mapping.name,
                "trust_boundary": mapping.trust_note, "format": "operator_file"}
        return self._commit(batch_id, sha, raw, h.get("content-encoding"), "operator_file", src["source_id"], None,
                            received, per_item, None, prov)

    # ------------------------------------------------------------------ shared write path
    def _stream(self, conn, key):
        st = self._streams.get(key)
        if st is None:
            r = conn.execute("SELECT boot_id, last_mono_ns, last_utc_ms FROM stream_state WHERE stream_key=?", (key,)).fetchone()
            st = StreamState(r["boot_id"], r["last_mono_ns"], r["last_utc_ms"]) if r else None
        return st

    def ingest_records(self, records: list[MeasurementRecord], *, batch_id: str, source_id: str, received: int,
                       batch_skew: int | None, boot_ids: dict | None = None) -> dict:
        """Write already-validated records (used by the simulator replay and by tests)."""
        per_item = [(i, AdapterResult(records=[r])) for i, r in enumerate(records)]
        return self._commit(batch_id, hashlib.sha256(batch_id.encode()).hexdigest(), None, None, "records", source_id,
                            None, received, per_item, batch_skew, {"source_id": source_id, "format": "records"},
                            boot_ids=boot_ids)

    def _commit(self, batch_id, sha, raw, encoding, fmt, source_id, device_id, received, per_item, batch_skew, prov,
                boot_ids=None, content_sha=None) -> dict:
        acc = rej = quar = dup_obs = 0
        errors, published = [], []
        recs = [(i, r) for i, res in per_item for r in res.records]
        recs.sort(key=lambda x: (x[1].device_id, x[1].time.device_monotonic_ns or 0, x[1].timestamp))
        q = clock_quality(batch_skew, self.s)
        dec = self.s.location_decimals
        with self.store.write() as c:
            for i, res in per_item:
                for e in res.errors:
                    rej += 1
                    errors.append({"index": i, "reason": e})
                    c.execute("INSERT INTO dead_letter(batch_id, item_index, received_ms, reason, payload) VALUES(?,?,?,?,?)",
                              (batch_id, i, received, e, None))
            for i, rec in recs:
                if c.execute("SELECT 1 FROM observations WHERE observation_id=?", (rec.observation_id,)).fetchone():
                    dup_obs += 1
                    continue
                key = stream_key(rec)
                boot = rec.time.device_boot_id or (boot_ids or {}).get(rec.device_id)
                utc_ms = int(rec.timestamp.timestamp() * 1000)
                dt, basis, new_state = interval(self._stream(c, key), boot, rec.time.device_monotonic_ns, utc_ms)
                rec.time.dt_prev_ms, rec.time.dt_basis = dt, basis
                rec.time.ingest_epoch_ms, rec.time.clock_skew_ms, rec.time.clock_quality = received, batch_skew, q
                row = flatten(rec)
                if row["latitude"] is not None:
                    row["latitude"], row["longitude"] = round(row["latitude"], dec), round(row["longitude"], dec)
                ref = reference.lookup(c, rec.radio.technology, rec.radio.mcc, rec.radio.mnc, rec.radio.cell_id,
                                       rec.radio.lac if rec.radio.technology in ("GSM", "UMTS") else rec.radio.tac,
                                       self.s.ref_recent_days)
                row.update(ref_known=ref.known, ref_confidence=ref.confidence, ref_recent_only=ref.recent_only, ref_source=ref.source,
                           dist_to_ref_m=round(reference.haversine_m(rec.location.latitude, rec.location.longitude, ref.lat, ref.lon), 1)
                           if (ref.known and rec.location is not None and ref.lat is not None) else None)
                if rec.location is None and self.s.cell_db_fallback and ref.known and ref.lat is not None:
                    # Coarse position = the serving cell's catalogued position, accuracy = its catalogued range. Tagged so
                    # nothing treats it as a measurement: loc_missing stays 1 and RTR-AI ignores it (no circular evidence).
                    mr = json.loads(row["missing_reasons"] or "{}")
                    mr["location"] = "cell_database_fallback"
                    row.update(latitude=round(ref.lat, dec), longitude=round(ref.lon, dec),
                               accuracy_m=float(max(ref.range_m or 1000, 100)), location_source="cell_database",
                               missing_reasons=json.dumps(mr, sort_keys=True))
                quarantined = int(dt is not None and dt < self.s.min_report_interval_ms)
                row.update(batch_id=batch_id, quarantined=quarantined)
                cur = c.execute(f"INSERT INTO observations({', '.join(OBS_COLUMNS)}) VALUES({', '.join('?' * len(OBS_COLUMNS))})",
                                [row[k] for k in OBS_COLUMNS])
                rk = cur.lastrowid
                if rec.neighbours:
                    c.executemany(f"INSERT INTO neighbours(record_key, {', '.join(NB_COLUMNS)}) VALUES(?{', ?' * len(NB_COLUMNS)})",
                                  [[rk] + [getattr(n, k) for k in NB_COLUMNS] for n in rec.neighbours])
                c.execute("INSERT INTO stream_state VALUES(?,?,?,?) ON CONFLICT(stream_key) DO UPDATE SET boot_id=excluded.boot_id, "
                          "last_mono_ns=excluded.last_mono_ns, last_utc_ms=excluded.last_utc_ms",
                          (key, new_state.boot_id, new_state.last_mono_ns, new_state.last_utc_ms))
                self._streams[key] = new_state
                if quarantined:
                    quar += 1
                    c.execute("INSERT INTO integrity_events(ts_ms, source_id, device_id, kind, detail) VALUES(?,?,?,?,?)",
                              (received, source_id, rec.device_id, "report_rate_too_high",
                               json.dumps({"observation_id": rec.observation_id, "dt_prev_ms": dt})))
                acc += 1
                published.append({"record_key": rk, **{k: row[k] for k in (
                    "device_id", "technology", "mcc", "mnc", "cell_id", "pci", "tac", "rsrp_dbm", "rsrq_db", "rssi_dbm",
                    "ss_rsrp_dbm", "latitude", "longitude", "accuracy_m", "timestamp_utc", "ingest_epoch_ms", "source_type",
                    "ref_known", "ref_confidence", "dist_to_ref_m", "quarantined", "n_neighbours", "clock_quality",
                    "location_source", "observer_type", "psc", "rscp_dbm")}})
            status = "accepted" if rej == 0 else ("partial" if acc or dup_obs else "rejected")
            c.execute("INSERT INTO raw_batches VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (batch_id, source_id, device_id, received, sha, content_sha or sha,
                       raw if self.s.store_raw_body else None, encoding, fmt,
                       len(per_item), acc, rej, quar, status, json.dumps(prov, default=str)))
        self._count("batches_" + status)
        self._count("records_accepted", acc)
        self._count("records_rejected", rej)
        self._count("records_quarantined", quar)
        self._count("records_duplicate", dup_obs)
        if self.bus:
            for p in published:
                self.bus.publish(p)
        if published:
            for fn in self.listeners:
                fn(published)
        return {"batch_id": batch_id, "status": status, "accepted": acc, "rejected": rej, "quarantined": quar,
                "duplicate_records": dup_obs, "errors": errors[:20], "body_sha256": sha, "server_time_ms": now_ms()}
