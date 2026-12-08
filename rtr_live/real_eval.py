"""Real-measurement evaluation (RTR-EVAL side). Kept physically separate from simulator evaluation.

Two independent kinds of real evidence, never mixed with each other or with simulator numbers:

  1. Analyst verdicts on alerts (table ai_feedback)       -> alert PRECISION and alert volume.
     Only reviewed alerts count; unreviewed alerts are reported as such (precision over a reviewed subset can be biased
     by which alerts analysts chose to review).
  2. An independent known-incidents file (CSV)             -> RECALL (missed detections) and detection LATENCY.
     For example an authorised red-team / test-lab log or operator-confirmed incidents:
       incident_id,technology,mcc,mnc,cell_id,start_utc,end_utc,source
     Without this file, missed detections on real data are unknown and are reported as unknown, not as zero.

Nothing here feeds back into live scoring. Output carries data_kind="real" and is written to its own files.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

VERDICT_POSITIVE = "confirmed_malicious"
VERDICT_NEGATIVE = ("false_positive", "benign_explained")
KNOWN_COLUMNS = ("incident_id", "technology", "mcc", "mnc", "cell_id", "start_utc", "end_utc")


def _epoch(s: str) -> float:
    d = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError(f"timestamp without timezone: {s!r} (use UTC, e.g. 2026-12-01T10:00:00Z)")
    return d.astimezone(timezone.utc).timestamp()


def load_known_incidents(path_or_text) -> list[dict]:
    text = Path(path_or_text).read_text() if isinstance(path_or_text, (str, Path)) and Path(str(path_or_text)).is_file() \
        else str(path_or_text)
    rows = list(csv.DictReader(io.StringIO(text)))
    if rows:
        missing = [c for c in KNOWN_COLUMNS if c not in rows[0]]
        if missing:
            raise ValueError(f"known-incidents file is missing columns: {missing}")
    out = []
    for r in rows:
        s, e = _epoch(r["start_utc"]), _epoch(r["end_utc"])
        if e < s:
            raise ValueError(f"incident {r['incident_id']}: end before start")
        out.append({"incident_id": r["incident_id"], "technology": r["technology"].strip(), "mcc": str(r["mcc"]).strip(),
                    "mnc": str(r["mnc"]).strip(), "cell_id": int(r["cell_id"]), "start": s, "end": e,
                    "source": (r.get("source") or "").strip()})
    return out


def _alerts(conn) -> list[dict]:
    q = ("SELECT i.data, (SELECT verdict FROM ai_feedback f WHERE f.incident_id=i.incident_id ORDER BY id DESC LIMIT 1) "
         "verdict FROM ai_incidents i")
    out = []
    for row in conn.execute(q):
        d = json.loads(row[0])
        d["verdict"] = row[1]
        out.append(d)
    return out


def evaluate_real(conn, known=None, *, level: str = "high") -> dict:
    levels = ("elevated", "high") if level == "elevated" else ("high",)
    alerts = [a for a in _alerts(conn) if a["level"] in levels]
    n_obs, t_lo, t_hi = conn.execute(
        "SELECT COUNT(*), MIN(timestamp_utc), MAX(timestamp_utc) FROM observations WHERE source_type != 'simulator'").fetchone()
    days = None
    if t_lo and t_hi:
        days = max((_epoch(t_hi) - _epoch(t_lo)) / 86400.0, 1e-9)

    # 1) analyst review of alerts -------------------------------------------------------------------------------
    by = {}
    for a in alerts:
        by[a["verdict"] or "unreviewed"] = by.get(a["verdict"] or "unreviewed", 0) + 1
    tp = by.get(VERDICT_POSITIVE, 0)
    fp = sum(by.get(v, 0) for v in VERDICT_NEGATIVE)
    review = {"alerts": len(alerts), "by_verdict": by, "reviewed": tp + fp + by.get("investigating", 0),
              "precision_over_reviewed": round(tp / (tp + fp), 4) if tp + fp else None,
              "alerts_per_day": round(len(alerts) / days, 3) if days else None,
              "note": "precision counts only alerts with a final verdict; unreviewed and 'investigating' are excluded"}

    # 2) independent known incidents --------------------------------------------------------------------------------
    detection = None
    if known is not None:
        rows, lat = [], []
        for k in known:
            hits = [a for a in alerts if a["kind"] == "infrastructure" and a["technology"] == k["technology"]
                    and str(a["mcc"]) == k["mcc"] and str(a["mnc"]) == k["mnc"] and int(a["cell_id"]) == k["cell_id"]
                    and a["last_t"] >= k["start"] - 60 and a["opened_t"] <= k["end"]]
            first = min((a["opened_t"] for a in hits), default=None)
            latency = None if first is None else round(max(first - k["start"], 0.0), 1)
            if latency is not None:
                lat.append(latency)
            rows.append({"incident_id": k["incident_id"], "source": k["source"], "detected": bool(hits),
                         "latency_s": latency, "alert_ids": [a["incident_id"] for a in hits]})
        n = len(rows)
        det = sum(r["detected"] for r in rows)
        detection = {"known_incidents": n, "detected": det, "missed": n - det,
                     "recall": round(det / n, 4) if n else None,
                     "median_latency_s": float(np.median(lat)) if lat else None,
                     "incidents": rows}

    return {"data_kind": "real", "level": level, "reports": int(n_obs or 0),
            "period_utc": [t_lo, t_hi], "alert_review": review,
            "known_incident_detection": detection if detection is not None else
            {"status": "unknown", "why": "no independent known-incidents file supplied: missed detections on real data "
                                         "cannot be counted from alerts alone"},
            "disclaimer": "Real measurements. Never combine with simulator results. Small samples: report counts, not "
                          "just rates."}


def markdown(res: dict) -> str:
    r = res["alert_review"]
    L = ["# RTR-AI on REAL measurements (not simulator)", "", f"> {res['disclaimer']}", "",
         f"Reports: {res['reports']} (period {res['period_utc'][0]} to {res['period_utc'][1]}). Alert level: {res['level']}.",
         "", "## Alert review (analyst verdicts)", "", "| Verdict | Alerts |", "|---|---|"]
    for v, n in sorted(r["by_verdict"].items()):
        L.append(f"| {v} | {n} |")
    L += ["", f"Precision over reviewed alerts: {r['precision_over_reviewed']}. Alerts per day: {r['alerts_per_day']}. "
              f"{r['note']}.", "", "## Detection of independently known incidents", ""]
    d = res["known_incident_detection"]
    if d.get("status") == "unknown":
        L.append(f"Unknown: {d['why']}.")
    else:
        L += [f"Detected {d['detected']} of {d['known_incidents']} (missed {d['missed']}); median time to alert "
              f"{d['median_latency_s']} s.", "", "| Incident | Source | Detected | Latency (s) |", "|---|---|---|---|"]
        for x in d["incidents"]:
            L.append(f"| {x['incident_id']} | {x['source']} | {'yes' if x['detected'] else 'no'} | "
                     f"{'' if x['latency_s'] is None else x['latency_s']} |")
    return "\n".join(L) + "\n"
