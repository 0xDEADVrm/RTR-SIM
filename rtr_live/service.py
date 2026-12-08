"""RTR-LIVE HTTP API (FastAPI).

Write endpoints:  POST /ingest/ue (scope ue, Ed25519-signed), POST /ingest/measurement-file (scope file)
Read endpoints:   GET /observations/recent, /cells.geojson, /provenance/{batch_id}, /stream/observations (SSE),
                  /metrics  (scope read; key in X-RTR-Key header or ?key= for browsers / EventSource)
AI (RTR-AI):      GET /alerts, /alerts/{id}, /ai/status, /ai/scores/recent (scope read);
                  POST /alerts/{id}/status (scope analyst: analyst verdicts, stored as real-world labels for RTR-EVAL)
Public:           GET /health, /schema, /map
There is deliberately no remote admin API: sources and devices are managed with the CLI on the server host.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from rtr_contracts import CONTRACTS_VERSION, SCHEMA_VERSION
from rtr_contracts.schema import json_schema

from . import __version__
from .adapters.operator_file import ColumnMapping
from .bus import Bus
from .config import Settings
from .db import Store, now_ms
from .ingest import IngestError, Ingestor

WEB = Path(__file__).with_name("web")
COLLECTOR = Path(__file__).resolve().parents[1] / "collectors" / "termux" / "rtr_collector.py"
REAL_SOURCES = ("android_ue", "operator_file")


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    store = Store(s.db_path)
    bus = Bus(s.sse_queue_size)
    ing = Ingestor(store, s, bus)
    ai = None
    if s.ai_enabled:
        from .ai import AIWorker
        ai = AIWorker(store, s, bus)
        ing.listeners.append(ai.notify)

    @asynccontextmanager
    async def lifespan(app):
        bus.loop = asyncio.get_running_loop()
        if ai is not None:
            ai.start()
        yield
        if ai is not None:
            ai.stop()
        store.close()

    app = FastAPI(title="RTR-LIVE", version=__version__, lifespan=lifespan,
                  description="Real-measurement ingestion for Rogue Tower Radar. Outputs are observations and risk "
                              "evidence, not proof that a tower is malicious.")
    app.state.store, app.state.ingestor, app.state.bus, app.state.settings, app.state.ai = store, ing, bus, s, ai
    app.mount("/static", StaticFiles(directory=WEB), name="static")      # vendored MapLibre: no CDN at runtime

    def _err(e: IngestError):
        return JSONResponse({"detail": e.detail, "server_time_ms": now_ms()}, status_code=e.status, headers=e.headers)

    def _read(request: Request, key: str | None):
        try:
            return ing.authenticate(request.headers.get("x-rtr-key") or key, "read")
        except IngestError as e:
            raise HTTPException(e.status, e.detail)

    def _sources(source_type: str | None) -> tuple:
        if not source_type:
            return REAL_SOURCES                               # simulator data is never mixed in unless asked for
        st = tuple(x for x in source_type.split(",") if x in ("android_ue", "operator_file", "simulator"))
        if not st:
            raise HTTPException(422, "source_type must list android_ue, operator_file and/or simulator")
        return st

    @app.get("/health")
    def health():
        return {"status": "ok", "server_time_ms": now_ms(), "version": __version__, "schema_version": SCHEMA_VERSION,
                "contracts_version": CONTRACTS_VERSION}

    @app.get("/schema")
    def schema():
        return json_schema()

    @app.post("/ingest/ue")
    async def ingest_ue(request: Request):
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > s.max_body_bytes:
            return _err(IngestError(413, "request body too large"))
        raw = await request.body()
        try:
            return await run_in_threadpool(ing.handle_ue, dict(request.headers), raw, request.method, request.url.path)
        except IngestError as e:
            return _err(e)

    @app.post("/ingest/measurement-file")
    async def ingest_file(request: Request, mapping: str = Query(..., pattern=r"^[A-Za-z0-9_.-]{1,64}$")):
        mp = s.db_path.parent / "mappings" / f"{mapping}.json"
        if not mp.is_file():
            return _err(IngestError(404, f"mapping '{mapping}' not found in {mp.parent}"))
        raw = await request.body()
        try:
            return await run_in_threadpool(ing.handle_file, dict(request.headers), raw, ColumnMapping.load(mp))
        except IngestError as e:
            return _err(e)
        except ValueError as e:
            return _err(IngestError(422, f"mapping invalid: {e}"))

    @app.get("/provenance/{batch_id}")
    def provenance(batch_id: str, request: Request, key: str | None = None):
        _read(request, key)
        b = store.batch(batch_id)
        if b is None:
            raise HTTPException(404, "unknown batch")
        d = dict(b)
        d["provenance"] = json.loads(d["provenance"] or "{}")
        d["dead_letter"] = [dict(r) for r in store.query(
            "SELECT item_index, reason FROM dead_letter WHERE batch_id=? ORDER BY id LIMIT 100", (batch_id,))]
        return d

    @app.get("/observations/recent")
    def recent(request: Request, key: str | None = None, limit: int = Query(200, ge=1, le=5000),
               since_key: int = 0, source_type: str | None = None):
        _read(request, key)
        st = _sources(source_type)
        rows = store.query(
            f"SELECT record_key, device_id, technology, mcc, mnc, cell_id, pci, tac, rsrp_dbm, rsrq_db, rssi_dbm, ss_rsrp_dbm, "
            f"latitude, longitude, accuracy_m, timestamp_utc, ingest_epoch_ms, source_type, ref_known, ref_confidence, "
            f"dist_to_ref_m, quarantined, n_neighbours, clock_quality, location_source, observer_type, psc, rscp_dbm"
            + (", (SELECT MAX(s.risk, s.integrity) FROM ai_scores s WHERE s.record_key=observations.record_key) ai_risk"
               if ai is not None else "") +
            f" FROM observations WHERE record_key > ? AND source_type IN "
            f"({','.join('?' * len(st))}) ORDER BY record_key DESC LIMIT ?", (since_key, *st, limit))
        return [dict(r) for r in rows]

    @app.get("/cells.geojson")
    def cells(request: Request, key: str | None = None, source_type: str | None = None,
              bbox: str | None = Query(None, description="minLon,minLat,maxLon,maxLat: also return reference cells inside")):
        _read(request, key)
        st = _sources(source_type)
        feats = []
        emitters = {}
        if ai is not None:
            for e in store.query("SELECT * FROM ai_cells"):
                emitters[(e["technology"], e["mcc"], e["mnc"], e["cell_id"])] = dict(e)
        for r in store.query(
                f"SELECT technology, mcc, mnc, cell_id, COUNT(*) n, COUNT(DISTINCT device_id) devices, AVG(latitude) lat, "
                f"AVG(longitude) lon, MAX(ingest_epoch_ms) last_ms, SUM(quarantined) quarantined, MAX(ref_known) ref_known, "
                f"MAX(ref_confidence) ref_conf, AVG(rsrp_dbm) rsrp FROM observations WHERE latitude IS NOT NULL "
                f"AND COALESCE(location_source, '') != 'cell_database' AND source_type IN "
                f"({','.join('?' * len(st))}) GROUP BY technology, mcc, mnc, cell_id", st):
            props = {"kind": "observed_centroid", **{k: r[k] for k in r.keys() if k not in ("lat", "lon")},
                     "note": "mean device position while serving; NOT the tower position"}
            em = emitters.get((r["technology"], r["mcc"], r["mnc"], r["cell_id"]))
            if em is not None:
                props.update({k: em[k] for k in ("est_tx_lat", "est_tx_lon", "fit_rmse_m", "pos_sigma_m", "n_points", "n_ta")})
                feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [em["est_tx_lon"], em["est_tx_lat"]]},
                              "properties": {"kind": "estimated_emitter", "technology": r["technology"], "mcc": r["mcc"],
                                             "mnc": r["mnc"], "cell_id": r["cell_id"],
                                             **{k: em[k] for k in ("fit_rmse_m", "pos_sigma_m", "n_points", "n_ta",
                                                                   "path_loss_exponent", "sigma_db")},
                                             "note": "passive estimate from device reports (RSRP decay + timing advance); "
                                                     "not a surveyed tower position"}})
                feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [
                    [r["lon"], r["lat"]], [em["est_tx_lon"], em["est_tx_lat"]]]}, "properties": {"kind": "emitter_link"}})
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
                          "properties": props})
        if bbox:
            try:
                x0, y0, x1, y1 = (float(v) for v in bbox.split(","))
            except ValueError:
                raise HTTPException(422, "bbox must be minLon,minLat,maxLon,maxLat")
            for r in store.query("SELECT * FROM ref_cells WHERE lon BETWEEN ? AND ? AND lat BETWEEN ? AND ? LIMIT 5000", (x0, x1, y0, y1)):
                feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
                              "properties": {"kind": "reference", "source": r["source"], "technology": r["radio"],
                                             "mcc": r["mcc"], "mnc": r["mnc"], "area": r["area"], "cell_id": r["cell"],
                                             "range_m": r["range_m"], "samples": r["samples"]}})
        return {"type": "FeatureCollection", "features": feats}

    @app.get("/stream/observations")
    async def stream(request: Request, key: str | None = None, source_type: str | None = None):
        _read(request, key)
        st = set(_sources(source_type))
        q = bus.subscribe()

        async def gen():
            try:
                yield f"event: hello\ndata: {json.dumps({'server_time_ms': now_ms()})}\n\n"
                while True:
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=15)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            break
                        yield ": ping\n\n"
                        continue
                    if item.get("source_type") in st:
                        kind = item.get("_event", "obs")
                        data = {k: v for k, v in item.items() if k != "_event"}
                        yield f"event: {kind}\ndata: {json.dumps(data, default=str)}\n\n"
            finally:
                bus.unsubscribe(q)
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(request: Request, key: str | None = None):
        _read(request, key)
        lines = [f"# RTR-LIVE {__version__}"]
        for k, v in sorted(store.counts().items()):
            lines += [f"# TYPE rtr_live_{k} gauge", f"rtr_live_{k} {v}"]
        for k, v in sorted(ing.metrics.items()):
            lines += [f"# TYPE rtr_live_{k}_total counter", f"rtr_live_{k}_total {v}"]
        lat = sorted(ing.latency_ms)
        if lat:
            for qn in (0.5, 0.95, 0.99):
                lines.append(f'rtr_live_ingest_latency_ms{{quantile="{qn}"}} {lat[min(int(qn * len(lat)), len(lat) - 1)]:.2f}')
        if ai is not None:
            st = ai.status()
            lines += ["# TYPE rtr_ai_backlog_reports gauge", f"rtr_ai_backlog_reports {st['backlog_reports']}",
                      "# TYPE rtr_ai_scored_total counter", f"rtr_ai_scored_total {st['scored_since_start']}",
                      "# TYPE rtr_ai_open_incidents gauge", f"rtr_ai_open_incidents {st['engine']['open_incidents']}",
                      f"rtr_ai_model_ready {int(st['engine']['anomaly_model']['ready'])}"]
            if st["scoring_ms_per_report"]["p99"] is not None:
                lines.append(f'rtr_ai_scoring_ms{{quantile="0.99"}} {st["scoring_ms_per_report"]["p99"]}')
        lines += ["# TYPE rtr_live_sse_subscribers gauge", f"rtr_live_sse_subscribers {bus.subscribers}",
                  f"rtr_live_sse_dropped_total {bus.dropped}"]
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------------------------------------ RTR-AI
    def _need_ai():
        if ai is None:
            raise HTTPException(404, "RTR-AI is disabled on this server (RTR_LIVE_AI_ENABLED=0)")
        return ai

    @app.get("/ai/status")
    def ai_status(request: Request, key: str | None = None):
        _read(request, key)
        return _need_ai().status()

    @app.get("/alerts")
    def alerts(request: Request, key: str | None = None, status: str = Query("open", pattern="^(open|closed|all)$"),
               level: str = Query("elevated", pattern="^(elevated|high)$"), kind: str | None = None,
               limit: int = Query(200, ge=1, le=2000)):
        _read(request, key)
        _need_ai()
        sql, args = "SELECT i.data, (SELECT verdict FROM ai_feedback f WHERE f.incident_id=i.incident_id ORDER BY id DESC LIMIT 1) " \
                    "verdict FROM ai_incidents i WHERE 1=1", []
        if status != "all":
            sql += " AND i.status=?"
            args.append(status)
        if level == "high":
            sql += " AND i.level='high'"
        if kind:
            sql += " AND i.kind=?"
            args.append(kind)
        out = []
        for r in store.query(sql + " ORDER BY i.last_t DESC LIMIT ?", (*args, limit)):
            d = json.loads(r["data"])
            d["analyst_verdict"] = r["verdict"]
            out.append(d)
        return out

    @app.get("/alerts/{incident_id}")
    def alert(incident_id: str, request: Request, key: str | None = None):
        _read(request, key)
        _need_ai()
        rows = store.query("SELECT data FROM ai_incidents WHERE incident_id=?", (incident_id,))
        if not rows:
            raise HTTPException(404, "unknown incident")
        d = json.loads(rows[0]["data"])
        ks = [int(k) for k in d.get("evidence_record_keys", []) if k is not None][-50:]
        ev = []
        if ks:
            q = ",".join("?" * len(ks))
            for r in store.query(f"SELECT o.record_key, o.device_id, o.timestamp_utc, o.technology, o.mcc, o.mnc, o.cell_id, "
                                 f"o.pci, o.tac, o.lac, o.rsrp_dbm, o.rssi_dbm, o.latitude, o.longitude, o.accuracy_m, "
                                 f"o.batch_id, s.risk, s.integrity, s.reasons FROM observations o JOIN ai_scores s ON "
                                 f"s.record_key=o.record_key WHERE o.record_key IN ({q}) ORDER BY o.record_key", ks):
                e = dict(r)
                e["reasons"] = json.loads(e["reasons"] or "[]")
                ev.append(e)
        d["evidence"] = ev
        d["feedback"] = [dict(r) for r in store.query(
            "SELECT verdict, note, source_id, ts_ms FROM ai_feedback WHERE incident_id=? ORDER BY id", (incident_id,))]
        return d

    @app.post("/alerts/{incident_id}/status")
    def alert_verdict(incident_id: str, request: Request, payload: dict = Body(...)):
        from .ai import VERDICTS
        try:
            src = ing.authenticate(request.headers.get("x-rtr-key"), "analyst")
        except IngestError as e:
            raise HTTPException(e.status, e.detail)
        _need_ai()
        verdict, note = payload.get("verdict"), str(payload.get("note") or "")[:2000]
        if verdict not in VERDICTS:
            raise HTTPException(422, f"verdict must be one of {list(VERDICTS)}")
        if not store.query("SELECT 1 FROM ai_incidents WHERE incident_id=?", (incident_id,)):
            raise HTTPException(404, "unknown incident")
        with store.write() as c:
            c.execute("INSERT INTO ai_feedback(incident_id, verdict, note, source_id, ts_ms) VALUES(?,?,?,?,?)",
                      (incident_id, verdict, note, src["source_id"], now_ms()))
        return {"incident_id": incident_id, "verdict": verdict,
                "note": "stored as an analyst label for offline evaluation; it does not change live scoring"}

    @app.get("/ai/scores/recent")
    def ai_scores(request: Request, key: str | None = None, limit: int = Query(200, ge=1, le=5000),
                  min_risk: float = Query(0.0, ge=0, le=1)):
        _read(request, key)
        _need_ai()
        rows = store.query("SELECT s.record_key, s.risk, s.integrity, s.anomaly, s.evidence, s.reasons, s.incident_id, "
                           "o.device_id, o.technology, o.mcc, o.mnc, o.cell_id, o.latitude, o.longitude, o.timestamp_utc "
                           "FROM ai_scores s JOIN observations o ON o.record_key=s.record_key WHERE s.risk >= ? OR "
                           "s.integrity >= ? ORDER BY s.record_key DESC LIMIT ?", (min_risk, min_risk, limit))
        out = []
        for r in rows:
            d = dict(r)
            d["evidence"], d["reasons"] = json.loads(d["evidence"] or "{}"), json.loads(d["reasons"] or "[]")
            out.append(d)
        return out

    @app.get("/collector/rtr_collector.py", response_class=PlainTextResponse)
    def collector_script():
        """Convenience download for phones on the LAN (`curl -O http://SERVER:8787/collector/rtr_collector.py`).
        Over plain HTTP this is not tamper-proof: verify the printed SHA-256 against the repository copy."""
        if not COLLECTOR.is_file():
            raise HTTPException(404, "collector not bundled with this installation")
        data = COLLECTOR.read_bytes()
        return PlainTextResponse(data, headers={"X-Content-SHA256": hashlib.sha256(data).hexdigest()})

    @app.get("/map", response_class=HTMLResponse)
    def live_map():
        return (WEB / "map.html").read_text(encoding="utf-8")

    return app


def app_factory() -> FastAPI:
    """uvicorn entry point: `uvicorn rtr_live.service:app_factory --factory`."""
    return create_app()
