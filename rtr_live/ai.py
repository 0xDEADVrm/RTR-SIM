"""RTR-AI inside RTR-LIVE: every stored real report is scored as it arrives.

A single background thread follows the observations table in record_key order (the order the server received data),
scores each report with the causal rtr_ai engine, stores the assessment in ai_scores, maintains incidents in
ai_incidents and pushes 'ai' / 'alert' events to the live stream. On start-up it rebuilds the engine state by
replaying already-stored reports (no alerts are re-emitted), so scores do not depend on when the service restarted.

Analyst feedback (POST /alerts/{id}/status) is stored in ai_feedback. It is never fed back into scoring: it is the
source of real-world labels for offline evaluation (RTR-EVAL), kept separate from what the model sees.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque

from rtr_ai import __version__ as AI_VERSION
from rtr_ai.engine import Engine, EngineConfig, report_from_live
from rtr_ai.fusion import LearnedFusion
from rtr_ai.reference import ReferenceIndex

from .db import NB_COLUMNS, Store, now_ms

AI_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_scores(
  record_key INTEGER PRIMARY KEY, risk REAL NOT NULL, integrity REAL NOT NULL, anomaly REAL, evidence TEXT, reasons TEXT,
  incident_id TEXT, fusion TEXT, scored_ms INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS ai_scores_risk ON ai_scores(risk);
CREATE TABLE IF NOT EXISTS ai_incidents(
  incident_id TEXT PRIMARY KEY, kind TEXT NOT NULL, level TEXT NOT NULL, status TEXT NOT NULL, technology TEXT,
  mcc TEXT, mnc TEXT, cell_id INTEGER, opened_t REAL, last_t REAL, peak REAL, n_reports INTEGER, n_devices INTEGER,
  lat REAL, lon REAL, data TEXT NOT NULL, updated_ms INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS ai_inc_last ON ai_incidents(last_t);
CREATE TABLE IF NOT EXISTS ai_cells(
  technology TEXT NOT NULL, mcc TEXT NOT NULL, mnc TEXT NOT NULL, cell_id INTEGER NOT NULL, est_tx_lat REAL, est_tx_lon REAL,
  fit_rmse_m REAL, pos_sigma_m REAL, sigma_db REAL, path_loss_exponent REAL, n_points INTEGER, n_ta INTEGER,
  updated_ms INTEGER NOT NULL, PRIMARY KEY(technology, mcc, mnc, cell_id));
CREATE TABLE IF NOT EXISTS ai_feedback(
  id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT NOT NULL, verdict TEXT NOT NULL, note TEXT, source_id TEXT,
  ts_ms INTEGER NOT NULL);
"""
VERDICTS = ("investigating", "confirmed_malicious", "benign_explained", "false_positive")


def _incident_id(kind, cell, opened_t) -> str:
    h = hashlib.sha256(f"{kind}|{cell}|{opened_t:.3f}".encode()).hexdigest()[:16]
    return f"inc-{h}"


class AIWorker:
    def __init__(self, store: Store, settings, bus=None):
        self.store, self.s, self.bus = store, settings, bus
        store.ensure_schema(AI_SCHEMA)
        self.sources = tuple(x for x in settings.ai_sources.split(",") if x)
        fusion = None
        if settings.ai_fusion_path:
            fusion = LearnedFusion.load(settings.ai_fusion_path)
        self.engine = Engine(EngineConfig(ml_enabled=settings.ai_ml_enabled, ml_warmup=settings.ai_ml_warmup,
                                          elevated=settings.ai_elevated, high=settings.ai_high,
                                          min_devices_high=settings.ai_min_devices_high), self._reference(), fusion)
        self.engine.incidents._new_id = _incident_id
        self.cursor = 0
        self._fit_written: dict[tuple, int] = {}      # cell -> fit_seq last persisted to ai_cells
        self.wake = threading.Event()
        self.stop_ev = threading.Event()
        self.thread: threading.Thread | None = None
        self.latency_ms: deque = deque(maxlen=5000)
        self.scored = 0
        self.rebuilt = 0
        self.ready = False
        self.error: str | None = None

    def _reference(self):
        c = self.store.reader()
        try:
            return ReferenceIndex.from_sqlite(c)
        finally:
            c.close()

    # ------------------------------------------------------------------------------------------------------------ io
    def _fetch(self, c, after: int, limit: int, upto: int | None = None):
        sql = "SELECT * FROM observations WHERE record_key > ?" + (" AND record_key <= ?" if upto is not None else "")
        args = (after,) + ((upto,) if upto is not None else ())
        rows = c.execute(sql + " ORDER BY record_key LIMIT ?", args + (limit,)).fetchall()
        if not rows:
            return [], after
        keys = [r["record_key"] for r in rows]
        nbs: dict[int, list] = {}
        for n in c.execute(f"SELECT record_key, {', '.join(NB_COLUMNS)} FROM neighbours WHERE record_key BETWEEN ? AND ?",
                           (keys[0], keys[-1])):
            nbs.setdefault(n["record_key"], []).append(dict(n))
        out = [(dict(r), nbs.get(r["record_key"], [])) for r in rows if r["source_type"] in self.sources]
        return out, keys[-1]

    def rebuild(self):
        """Replay already-scored reports to restore engine state. Nothing is written or emitted."""
        c = self.store.reader()
        try:
            row = c.execute("SELECT value FROM meta WHERE key='ai_cursor'").fetchone()
            cursor = int(row[0]) if row else 0
            start = max(0, cursor - self.s.ai_rebuild_max_rows)
            pos = start
            while pos < cursor:
                rows, pos2 = self._fetch(c, pos, 5000, upto=cursor)
                if pos2 == pos:
                    break
                for r, nbs in rows:
                    self.engine.process(report_from_live(r, nbs))
                    self.rebuilt += 1
                pos = pos2
            self.cursor = cursor
        finally:
            c.close()

    def step(self, limit: int = 2000) -> int:
        c = self.store.reader()
        try:
            rows, last = self._fetch(c, self.cursor, limit)
        finally:
            c.close()
        if last == self.cursor:
            return 0
        t0 = time.perf_counter()
        scores, incidents, events, touched = [], {}, [], set()
        for r, nbs in rows:
            rep = report_from_live(r, nbs)
            touched.add(rep.cell)
            a = self.engine.process(rep)
            d = a.to_row()
            scores.append((r["record_key"], d["risk"], d["integrity"], d["anomaly"], json.dumps(d["evidence"]),
                           json.dumps(d["reasons"]), d["incident_id"], d["fusion"], now_ms()))
            if a.incident is not None:
                incidents[a.incident["incident_id"]] = a.incident
            ev = {"_event": "ai", "record_key": r["record_key"], "source_type": r["source_type"], "risk": d["risk"],
                  "integrity": d["integrity"], "reasons": d["reasons"], "incident_id": d["incident_id"],
                  "technology": r["technology"], "mcc": r["mcc"], "mnc": r["mnc"], "cell_id": r["cell_id"],
                  "latitude": r["latitude"], "longitude": r["longitude"]}
            events.append(ev)
            if a.change in ("opened", "escalated"):
                events.append({"_event": "alert", "change": a.change, "source_type": r["source_type"], **a.incident})
        for inc in self.engine.incidents.expire(self.engine.last_t):
            d = inc.to_dict()
            incidents[d["incident_id"]] = d
        with self.store.write() as w:
            w.executemany("INSERT OR REPLACE INTO ai_scores VALUES(?,?,?,?,?,?,?,?,?)", scores)
            for d in incidents.values():
                w.execute("INSERT INTO ai_incidents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(incident_id) DO "
                          "UPDATE SET level=excluded.level, status=excluded.status, last_t=excluded.last_t, peak=excluded.peak, "
                          "n_reports=excluded.n_reports, n_devices=excluded.n_devices, lat=excluded.lat, lon=excluded.lon, "
                          "data=excluded.data, updated_ms=excluded.updated_ms",
                          (d["incident_id"], d["kind"], d["level"], d["status"], d["technology"], d["mcc"], d["mnc"],
                           d["cell_id"], d["opened_t"], d["last_t"], d["peak_score"], d["n_reports"], d["n_devices"],
                           d["lat"], d["lon"], json.dumps(d), now_ms()))
            self._write_emitters(w, touched)
            w.execute("INSERT INTO meta VALUES('ai_cursor', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(last),))
        self.cursor = last
        self.scored += len(scores)
        if scores:
            per = 1e3 * (time.perf_counter() - t0) / len(scores)
            self.latency_ms.extend([per] * min(len(scores), 50))
        if self.bus:
            for e in events:
                self.bus.publish(e)
        return len(scores) or 1

    def _write_emitters(self, w, cells):
        rows = []
        for cell in cells:
            e = self.engine.emitter(cell)
            if e is None or self._fit_written.get(cell) == e["fit_seq"]:
                continue
            self._fit_written[cell] = e["fit_seq"]
            rows.append((e["technology"], e["mcc"], e["mnc"], e["cell_id"], e["est_tx_lat"], e["est_tx_lon"], e["fit_rmse_m"],
                         e["pos_sigma_m"], e["sigma_db"], e["path_loss_exponent"], e["n_points"], e["n_ta"], now_ms()))
        if rows:
            w.executemany("INSERT OR REPLACE INTO ai_cells VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    # ------------------------------------------------------------------------------------------------------- thread
    def _run(self):
        try:
            self.rebuild()
            with self.store.write() as w:                 # estimates are derived state: refresh them after a rebuild
                self._write_emitters(w, list(self.engine.cells))
            self.ready = True
            while not self.stop_ev.is_set():
                if self.step() == 0:
                    self.wake.wait(1.0)
                    self.wake.clear()
        except Exception as e:                 # surfaced on /ai/status; ingestion keeps working without AI
            self.error = f"{type(e).__name__}: {e}"
            raise

    def start(self):
        self.thread = threading.Thread(target=self._run, name="rtr-ai", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_ev.set()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=10)

    def notify(self, *_):
        self.wake.set()

    def drain(self, timeout: float = 30.0) -> bool:
        """Wait until every stored report has been scored (tests, CLI)."""
        end = time.time() + timeout
        while time.time() < end:
            c = self.store.reader()
            try:
                mx = c.execute("SELECT COALESCE(MAX(record_key), 0) FROM observations").fetchone()[0]
            finally:
                c.close()
            if self.ready and self.cursor >= mx:
                return True
            self.wake.set()
            time.sleep(0.02)
        return False

    def status(self) -> dict:
        c = self.store.reader()
        try:
            mx = c.execute("SELECT COALESCE(MAX(record_key), 0) FROM observations").fetchone()[0]
        finally:
            c.close()
        lat = sorted(self.latency_ms)
        q = (lambda p: round(lat[min(int(p * len(lat)), len(lat) - 1)], 3)) if lat else (lambda p: None)
        return {"ai_version": AI_VERSION, "ready": self.ready, "error": self.error, "scored_sources": list(self.sources),
                "cursor": self.cursor, "backlog_reports": max(mx - self.cursor, 0), "scored_since_start": self.scored,
                "rebuilt_from_history": self.rebuilt, "scoring_ms_per_report": {"p50": q(0.5), "p99": q(0.99)},
                "engine": self.engine.status(),
                "note": "Scores are risk evidence for an analyst, not proof that a base station is malicious."}
