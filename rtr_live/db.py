"""SQLite store (WAL). Raw batches are append-only and kept apart from normalised rows; no label columns exist here.

One writer connection guarded by a lock (SQLite allows one writer); readers open their own connections.
For multi-node deployments the same schema maps onto PostgreSQL/PostGIS; that port is not implemented yet.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from rtr_contracts import CONTRACTS_VERSION, SCHEMA_VERSION

OBS_COLUMNS = [
    "observation_id", "batch_id", "device_id", "schema_version", "timestamp_utc", "ingest_epoch_ms", "clock_skew_ms",
    "clock_quality", "device_monotonic_ns", "device_boot_id", "dt_prev_ms", "dt_basis", "technology", "mcc", "mnc", "tac", "lac",
    "cell_id", "pci", "earfcn", "arfcn", "nrarfcn", "bandwidth_mhz", "timing_advance", "scs_khz", "band", "rsrp_dbm",
    "rsrq_db", "rssnr_db", "rssi_dbm", "ss_rsrp_dbm", "ss_rsrq_db", "ss_sinr_db", "latitude", "longitude",
    "accuracy_m", "loc_missing", "n_neighbours", "source_type", "source_id", "collector_id", "device_model",
    "os_version", "app_version", "sensor_confidence", "trust_note", "device_class", "android_version", "api_level",
    "permission_status", "freshness_s", "missing_reasons", "rrc_state", "battery_pct", "thermal_status",
    "ref_known", "ref_confidence", "dist_to_ref_m", "ref_recent_only", "ref_source", "quarantined",
    "psc", "uarfcn", "rscp_dbm", "ecno_db", "observer_type", "location_source",          # contracts 1.1.0 (migrated)
]
NB_COLUMNS = ["technology", "pci", "earfcn", "nrarfcn", "arfcn", "rsrp_dbm", "rsrq_db", "rssi_dbm", "ss_rsrp_dbm", "ss_rsrq_db",
              "psc", "uarfcn", "rscp_dbm"]

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sources(
  source_id TEXT PRIMARY KEY, source_type TEXT NOT NULL, key_hash TEXT NOT NULL UNIQUE, scopes TEXT NOT NULL,
  created_ms INTEGER NOT NULL, revoked INTEGER NOT NULL DEFAULT 0, note TEXT);
CREATE TABLE IF NOT EXISTS devices(
  device_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(source_id), public_key TEXT NOT NULL,
  enrolled_ms INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'active', note TEXT);
CREATE TABLE IF NOT EXISTS raw_batches(
  batch_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, device_id TEXT, received_ms INTEGER NOT NULL,
  body_sha256 TEXT NOT NULL, content_sha256 TEXT NOT NULL, body BLOB, content_encoding TEXT, format TEXT, n_items INTEGER, n_accepted INTEGER,
  n_rejected INTEGER, n_quarantined INTEGER, status TEXT NOT NULL, provenance TEXT);
CREATE TABLE IF NOT EXISTS observations(
  record_key INTEGER PRIMARY KEY AUTOINCREMENT,
  {", ".join(c + (" TEXT UNIQUE NOT NULL" if c == "observation_id" else "") for c in OBS_COLUMNS)});
CREATE INDEX IF NOT EXISTS obs_cell ON observations(mcc, mnc, cell_id);
CREATE INDEX IF NOT EXISTS obs_ingest ON observations(ingest_epoch_ms);
CREATE INDEX IF NOT EXISTS obs_device ON observations(device_id, ingest_epoch_ms);
CREATE TABLE IF NOT EXISTS neighbours(
  record_key INTEGER NOT NULL REFERENCES observations(record_key), {", ".join(NB_COLUMNS)});
CREATE INDEX IF NOT EXISTS nb_key ON neighbours(record_key);
CREATE TABLE IF NOT EXISTS dead_letter(
  id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, item_index INTEGER, received_ms INTEGER, reason TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS integrity_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, source_id TEXT, device_id TEXT, kind TEXT NOT NULL, detail TEXT);
CREATE INDEX IF NOT EXISTS ie_device ON integrity_events(device_id, ts_ms);
CREATE TABLE IF NOT EXISTS nonces(device_id TEXT NOT NULL, nonce TEXT NOT NULL, ts_ms INTEGER NOT NULL, PRIMARY KEY(device_id, nonce));
CREATE TABLE IF NOT EXISTS stream_state(
  stream_key TEXT PRIMARY KEY, boot_id TEXT, last_mono_ns INTEGER, last_utc_ms INTEGER);
CREATE TABLE IF NOT EXISTS ref_cells(
  radio TEXT NOT NULL, mcc TEXT NOT NULL, mnc TEXT NOT NULL, area INTEGER, cell INTEGER NOT NULL, unit INTEGER,
  lon REAL, lat REAL, range_m INTEGER, samples INTEGER, changeable INTEGER, created_s INTEGER, updated_s INTEGER,
  avg_signal INTEGER, source TEXT NOT NULL, imported_ms INTEGER, PRIMARY KEY(source, radio, mcc, mnc, area, cell));
CREATE INDEX IF NOT EXISTS ref_lookup ON ref_cells(mcc, mnc, cell);
"""


def now_ms() -> int:
    return int(time.time() * 1000)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._w = self._connect()
        self.lock = threading.Lock()
        with self.lock:
            self._w.executescript(SCHEMA_SQL)
            self._migrate()
            self._w.execute("INSERT OR IGNORE INTO meta VALUES('schema_version', ?)", (SCHEMA_VERSION,))
            self._w.execute("INSERT OR IGNORE INTO meta VALUES('contracts_version', ?)", (CONTRACTS_VERSION,))
            self._w.commit()

    def _migrate(self):
        """Add columns introduced after a database was created (additive only; existing rows get NULL)."""
        for table, cols in (("observations", OBS_COLUMNS), ("neighbours", NB_COLUMNS)):
            have = {r[1] for r in self._w.execute(f"PRAGMA table_info({table})")}
            for c in cols:
                if c not in have:
                    self._w.execute(f"ALTER TABLE {table} ADD COLUMN {c}")

    def _connect(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=30000")
        return c

    def ensure_schema(self, sql: str):
        """Idempotent CREATE ... IF NOT EXISTS script (executescript manages its own transaction)."""
        with self.lock:
            self._w.executescript(sql)
            self._w.commit()

    def reader(self) -> sqlite3.Connection:
        c = self._connect()
        c.execute("PRAGMA query_only=ON")
        return c

    @contextmanager
    def write(self):
        with self.lock:
            try:
                self._w.execute("BEGIN IMMEDIATE")
                yield self._w
                self._w.execute("COMMIT")
            except BaseException:
                self._w.execute("ROLLBACK")
                raise

    def query(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self.lock:
            return self._w.execute(sql, args).fetchall()

    def close(self):
        with self.lock:
            self._w.close()

    # ---- sources & devices --------------------------------------------------------------
    def add_source(self, source_id: str, source_type: str, key_hash: str, scopes: list[str], note: str = ""):
        with self.write() as c:
            c.execute("INSERT INTO sources VALUES(?,?,?,?,?,0,?)", (source_id, source_type, key_hash, ",".join(sorted(scopes)), now_ms(), note))

    def source_by_key_hash(self, key_hash: str):
        r = self.query("SELECT * FROM sources WHERE key_hash=? AND revoked=0", (key_hash,))
        return r[0] if r else None

    def enroll_device(self, device_id: str, source_id: str, public_key_b64: str, note: str = ""):
        with self.write() as c:
            c.execute("INSERT INTO devices VALUES(?,?,?,?, 'active', ?) ON CONFLICT(device_id) DO UPDATE SET "
                      "public_key=excluded.public_key, source_id=excluded.source_id, status='active', note=excluded.note",
                      (device_id, source_id, public_key_b64, now_ms(), note))

    def device(self, device_id: str):
        r = self.query("SELECT * FROM devices WHERE device_id=?", (device_id,))
        return r[0] if r else None

    def set_device_status(self, device_id: str, status: str):
        with self.write() as c:
            c.execute("UPDATE devices SET status=? WHERE device_id=?", (status, device_id))

    def revoke_source(self, source_id: str):
        with self.write() as c:
            c.execute("UPDATE sources SET revoked=1 WHERE source_id=?", (source_id,))

    # ---- replay protection --------------------------------------------------------------
    def use_nonce(self, device_id: str, nonce: str, window_ms: int) -> bool:
        """True if the nonce is fresh (and records it); False on replay. Prunes expired nonces."""
        t = now_ms()
        with self.write() as c:
            c.execute("DELETE FROM nonces WHERE ts_ms < ?", (t - 2 * window_ms,))
            try:
                c.execute("INSERT INTO nonces VALUES(?,?,?)", (device_id, nonce, t))
                return True
            except sqlite3.IntegrityError:
                return False

    def batch(self, batch_id: str):
        r = self.query("SELECT batch_id, source_id, device_id, received_ms, body_sha256, content_sha256, format, n_items, n_accepted, "
                       "n_rejected, n_quarantined, status, provenance FROM raw_batches WHERE batch_id=?", (batch_id,))
        return r[0] if r else None

    def log_event(self, kind: str, source_id: str | None, device_id: str | None, detail: dict | str):
        with self.write() as c:
            c.execute("INSERT INTO integrity_events(ts_ms, source_id, device_id, kind, detail) VALUES(?,?,?,?,?)",
                      (now_ms(), source_id, device_id, kind, json.dumps(detail) if not isinstance(detail, str) else detail))

    def counts(self) -> dict:
        q = lambda s: self.query(s)[0][0]
        return {"observations": q("SELECT COUNT(*) FROM observations"),
                "quarantined": q("SELECT COUNT(*) FROM observations WHERE quarantined=1"),
                "batches": q("SELECT COUNT(*) FROM raw_batches"), "dead_letter": q("SELECT COUNT(*) FROM dead_letter"),
                "integrity_events": q("SELECT COUNT(*) FROM integrity_events"),
                "devices": q("SELECT COUNT(*) FROM devices WHERE status='active'"),
                "ref_cells": q("SELECT COUNT(*) FROM ref_cells")}
