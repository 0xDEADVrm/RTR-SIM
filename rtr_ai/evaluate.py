"""Measure the engine on RTR-SIM runs with leakage-resistant splits (EP-S: whole seeds held out).

The engine sees observations and neighbour lists only. Labels and ground truth are joined AFTER scoring, for
measurement. Thresholds are chosen on validation seeds at a fixed false-positive rate on normal reports, then applied
unchanged to the test seeds. The optional learned fusion is fitted on training seeds only (gate S9 checks this).

These numbers describe performance on synthetic data from RTR-SIM. They are not evidence of performance on real
networks: no labelled real rogue-station data exists in this project.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from .engine import Engine, EngineConfig, reports_from_sim
from .fusion import INFRA, LearnedFusion, vector
from .reference import ReferenceIndex

REALISTIC = dict(schedule="randomized", sybil_stealth_level=1, rogue_tac_mode="random_unused",
                 label_policy="evidence_strict")
MAL, REP, BEN = "simulated_malicious", "reporter_integrity", "anomalous_benign"


def run_engine(ds, cfg: EngineConfig | None = None, fusion: LearnedFusion | None = None):
    """Score one simulator run in time order. Returns (per-report frame, incidents, engine)."""
    reps = reports_from_sim(ds.observations, ds.neighbours)
    eng = Engine(cfg or EngineConfig(), ReferenceIndex.from_sim(ds.reference_cells), fusion)
    rows, X = [], []
    t = time.perf_counter()
    for r in reps:
        a = eng.process(r)
        rows.append((r.key, r.t, r.technology, r.cell_id, a.risk, a.integrity))
        X.append(vector(a.evidence))
    dt = time.perf_counter() - t
    df = pd.DataFrame(rows, columns=["observation_id", "t", "technology", "cell_id", "risk", "integrity"])
    df["X"] = list(X)
    incs = [i.to_dict() for i in eng.incidents.history]
    return df, incs, {"reports": len(reps), "ms_per_report": 1e3 * dt / max(len(reps), 1), **eng.status(),
                      "emitters": eng.emitters()}


def emitter_localization(ds, emitters) -> dict:
    """Evaluation only: distance between each estimated transmitter and the TRUE position of legitimate cells from
    ground truth (never visible to the engine), next to the v0.2 map marker (mean device position)."""
    from .geo import dist_m
    ct = ds.cells_truth[(ds.cells_truth.role == "legit")].drop_duplicates("cell_id").set_index("cell_id")
    lat0, lon0 = ds.config.origin_lat, ds.config.origin_lon
    obs = ds.observations[ds.observations.accuracy_m <= 500]
    cen = obs.groupby("cell_id")[["latitude", "longitude"]].mean()
    est, base = [], []
    for e in emitters:
        cid = int(e["cell_id"])
        if cid not in ct.index:
            continue
        t = ct.loc[cid]
        tl, tn = lat0 + t.y_m / 111_320.0, lon0 + t.x_m / (111_320.0 * np.cos(np.radians(lat0)))
        est.append(dist_m(e["est_tx_lat"], e["est_tx_lon"], tl, tn))
        if cid in cen.index:
            base.append(dist_m(cen.loc[cid].latitude, cen.loc[cid].longitude, tl, tn))
    q = (lambda v, p: round(float(np.percentile(v, p)), 1) if v else None)
    return {"cells": len(est), "median_error_m": q(est, 50), "p90_error_m": q(est, 90),
            "mean_device_position_median_error_m": q(base, 50), "mean_device_position_p90_error_m": q(base, 90)}


def join_labels(df, ds):
    lab = ds.labels.merge(ds.events[["event_id", "scenario"]], on="event_id", how="left")
    out = df.merge(lab[["observation_id", "label_class", "scenario", "serving_is_rogue", "event_id"]], on="observation_id")
    out["scenario"] = out["scenario"].fillna("normal")
    return out


def _ids(v):
    if isinstance(v, str):
        v = json.loads(v or "[]")
    return {int(c) for c in (v if v is not None else [])}


def event_detection(ds, incidents, *, level="high") -> list[dict]:
    """Per malicious / reporter-integrity event: was an incident at >= level opened on its cell during the event?"""
    levels = {"elevated": ("elevated", "high"), "high": ("high",)}[level]
    out = []
    for ev in ds.events.itertuples(index=False):
        if ev.label_class not in (MAL, REP):
            continue
        s, e = ev.start_ts.timestamp(), ev.label_end_ts.timestamp()
        if ev.label_class == MAL:
            cells, kind = _ids(ev.rogue_cell_ids), "infrastructure"
        else:
            cells, kind = {int(json.loads(ev.params)["framed_cell_id"])}, "reporter_integrity"
        hits = [i for i in incidents if i["kind"] == kind and int(i["cell_id"]) in cells and i["level"] in levels
                and s - 60 <= i["last_t"] and i["opened_t"] <= e]
        first = min((i["opened_t"] for i in hits), default=None)
        out.append({"event_id": ev.event_id, "scenario": ev.scenario, "class": ev.label_class, "detected": bool(hits),
                    "latency_s": None if first is None else round(max(first - s, 0.0), 1),
                    "duration_s": round(e - s, 1)})
    return out


def false_alarms(ds, incidents, *, level="high") -> dict:
    """Incidents at >= level on cells that are not part of any malicious / reporter event."""
    levels = {"elevated": ("elevated", "high"), "high": ("high",)}[level]
    bad = set()
    for ev in ds.events.itertuples(index=False):
        bad |= _ids(ev.rogue_cell_ids)
        if ev.label_class == REP:
            bad.add(int(json.loads(ev.params)["framed_cell_id"]))
    hours = (ds.observations.timestamp.max() - ds.observations.timestamp.min()).total_seconds() / 3600
    fa = [i for i in incidents if i["level"] in levels and int(i["cell_id"]) not in bad]
    ct = ds.cells_truth
    benign_ev = set(ds.events.loc[ds.events.label_class == BEN, "event_id"])
    benign_cells = {int(c) for c in ct.loc[ct.event_id.isin(benign_ev), "cell_id"]}
    on_benign = sum(int(i["cell_id"]) in benign_cells for i in fa)
    return {"n": len(fa), "per_hour": round(len(fa) / max(hours, 1e-9), 3), "on_benign_event_cells": on_benign,
            "infrastructure": sum(i["kind"] == "infrastructure" for i in fa),
            "reporter_integrity": sum(i["kind"] == "reporter_integrity" for i in fa)}


def framing_alarms(ds, incidents, *, level="high") -> dict:
    """Reporter-poisoning events whose FRAMED (legitimate) cell also got an infrastructure incident at >= level during
    the event or within 5 minutes after it: the framing succeeded. false_alarms() leaves framed cells out, so without
    this count a detector that helps the attacker frame a cell would be invisible in the evaluation (v0.3.1)."""
    levels = {"elevated": ("elevated", "high"), "high": ("high",)}[level]
    n = framed = 0
    for ev in ds.events.itertuples(index=False):
        if ev.label_class != REP:
            continue
        n += 1
        c = int(json.loads(ev.params)["framed_cell_id"])
        s, e = ev.start_ts.timestamp(), ev.label_end_ts.timestamp()
        framed += any(i["kind"] == "infrastructure" and int(i["cell_id"]) == c and i["level"] in levels
                      and s - 60 <= i["last_t"] and i["opened_t"] <= e + 300 for i in incidents)
    return {"poisoning_events": n, "framed_cell_alerted": framed}


def _thr(neg_scores, fpr):
    neg = np.sort(np.asarray(neg_scores, float))
    k = int(np.floor(fpr * len(neg)))
    return float(neg[-k]) if k > 0 else float(neg[-1]) + 1e-9


def _ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if 0 < np.sum(y) < len(y) else None


def evaluate(seeds=range(1, 9), train=(1, 2, 3, 4), val=(5, 6), test=(7, 8), *, sim=None, realistic=True,
             target_fpr=0.01, fit_fusion=True, ml_enabled=True, progress=print) -> dict:
    from rtr_sim.config import SimConfig
    from rtr_sim.evaluation import check_fit_isolation, cross_seed_split
    from rtr_sim.generator import generate

    sim = dict(sim or dict(n_sites=40, n_devices=120, duration_s=3600, city_radius_m=1400))
    kw = {**sim, **(REALISTIC if realistic else {})}
    manifest = cross_seed_split(list(seeds), list(train), list(val), list(test), random_state=0)
    cfg = EngineConfig(ml_enabled=ml_enabled)
    data, runs = {}, {}
    for s in seeds:
        t = time.time()
        data[s] = generate(SimConfig(seed=s, **kw))
        df, incs, st = run_engine(data[s], cfg)
        runs[s] = (join_labels(df, data[s]), incs, st)
        progress(f"seed {s}: {st['reports']} reports, {st['ms_per_report']:.2f} ms/report, {time.time() - t:.0f}s")

    res = {"data_kind": "simulator", "protocol": "EP-S (cross-seed)", "split": {"train": list(train), "val": list(val), "test": list(test)},
           "simulator": kw, "target_fpr_on_val_normal": target_fpr, "engine": asdict(cfg),
           "disclaimer": "Synthetic RTR-SIM data only. Not evidence of real-world detection performance."}

    fusion, fit_check = None, None
    if fit_fusion:
        def fit(train_df, test_df):
            X = np.vstack(train_df.X.to_numpy())
            y = (train_df.label_class == MAL).to_numpy().astype(int)
            f = LearnedFusion.fit(X, y, provenance={"train_seeds": list(train)})
            return {"coef": np.round(f.coef, 10).tolist(), "intercept": round(f.intercept, 10)}
        tr = pd.concat([runs[s][0] for s in train], ignore_index=True)
        tr = tr[tr.label_class != REP]
        te = pd.concat([runs[s][0] for s in test], ignore_index=True)
        fit_check = check_fit_isolation(lambda a, b: fit(a, b), tr.drop(columns=["X"]).assign(X=tr.X), te)
        X, y = np.vstack(tr.X.to_numpy()), (tr.label_class == MAL).to_numpy().astype(int)
        fusion = LearnedFusion.fit(X, y, provenance={"train_seeds": list(train), "protocol": "EP-S"})
        res["learned_fusion"] = {"coef": dict(zip([f"{n}{suf}" for n in INFRA for suf in ("", "_avail")],
                                                  np.round(fusion.coef, 3).tolist())),
                                 "intercept": round(fusion.intercept, 3), "S9_fit_on_train_only": fit_check,
                                 "warning": fusion.meta["warning"]}

    def scored(split):
        d = pd.concat([runs[s][0] for s in split], ignore_index=True)
        if fusion is not None:
            d["risk_learned"] = [fusion.predict(x) * (1 - 0.7 * i) for x, i in zip(d.X, d.integrity)]
        return d

    V, T = scored(val), scored(test)
    variants = {"noisy_or": "risk", **({"learned_fusion": "risk_learned"} if fusion is not None else {})}
    res["report_level"] = {}
    for name, col in variants.items():
        thr = _thr(V.loc[V.label_class == "normal", col], target_fpr)
        thr_i = _thr(V.loc[V.label_class == "normal", "integrity"], target_fpr)
        m = {"threshold_risk": round(thr, 4), "threshold_integrity": round(thr_i, 4)}
        for cls, c, th in ((MAL, col, thr), (REP, "integrity", thr_i)):
            y = (T.label_class == cls).to_numpy().astype(int)
            m[cls] = {"pr_auc": _ap(y, T[c]), "prevalence": round(float(y.mean()), 4),
                      "recall_at_threshold": round(float((T.loc[y == 1, c] >= th).mean()), 4) if y.any() else None}
        m["normal_fpr_test"] = round(float((T.loc[T.label_class == "normal", col] >= thr).mean()), 4)
        m["benign_anomaly_alarm_rate"] = round(float((T.loc[T.label_class == BEN, col] >= thr).mean()), 4)
        per = {}
        for sc, g in T.groupby("scenario"):
            c, th = ("integrity", thr_i) if (g.label_class == REP).all() else (col, thr)
            per[sc] = {"n": int(len(g)), "alarm_rate": round(float((g[c] >= th).mean()), 4)}
            srv = g[g.serving_is_rogue.fillna(False).astype(bool)]
            if len(srv):
                per[sc]["alarm_rate_camped_on_rogue"] = round(float((srv[c] >= th).mean()), 4)
        m["per_scenario"] = per
        res["report_level"][name] = m

    def incident_level(level):
        ev, fa = [], {"n": 0, "hours": 0.0, "infrastructure": 0, "reporter_integrity": 0, "on_benign_event_cells": 0}
        fr = {"poisoning_events": 0, "framed_cell_alerted": 0}
        for s in test:
            ev += [{"seed": s, **e} for e in event_detection(data[s], runs[s][1], level=level)]
            for k, v in framing_alarms(data[s], runs[s][1], level=level).items():
                fr[k] += v
            f = false_alarms(data[s], runs[s][1], level=level)
            for k in ("n", "infrastructure", "reporter_integrity", "on_benign_event_cells"):
                fa[k] += f[k]
            fa["hours"] += (data[s].observations.timestamp.max() - data[s].observations.timestamp.min()).total_seconds() / 3600
        fa["per_hour"] = round(fa["n"] / max(fa["hours"], 1e-9), 3)
        by = {}
        for e in ev:
            b = by.setdefault(e["scenario"], {"events": 0, "detected": 0, "latencies_s": []})
            b["events"] += 1
            b["detected"] += e["detected"]
            if e["latency_s"] is not None:
                b["latencies_s"].append(e["latency_s"])
        return {"events": ev, "by_scenario": by, "false_alarm_incidents": fa, "framing": fr}

    res["incident_level_noisy_or"] = {"level": "high (>= 0.7 and >= 2 independent elevated devices)",
                                      **incident_level("high"),
                                      "note": "incidents use the default noisy-OR fusion (what ships live)"}
    res["incident_level_elevated"] = {"level": "elevated (>= 0.5): what an analyst sees in the alert panel; noisy",
                                      **incident_level("elevated")}
    loc = [emitter_localization(data[s], runs[s][2]["emitters"]) for s in test]
    cells = sum(x["cells"] for x in loc)
    res["emitter_localization"] = {"test_seeds": {s: x for s, x in zip(test, loc)}, "cells": cells,
                                   "note": "evaluation only: estimated transmitter vs ground-truth site position "
                                           "(sector antennas; RSRP only, the simulator emits no timing advance)"}
    res["throughput"] = {s: {"reports": runs[s][2]["reports"], "ms_per_report": round(runs[s][2]["ms_per_report"], 3)}
                         for s in seeds}
    return res, fusion


def markdown(res: dict) -> str:
    L = ["# RTR-AI evaluation on RTR-SIM (EP-S, held-out seeds)", "", f"> {res['disclaimer']}", "",
         f"Split: train {res['split']['train']}, val {res['split']['val']}, test {res['split']['test']}. "
         f"Thresholds set on validation normal reports at FPR {res['target_fpr_on_val_normal']:.0%}.", ""]
    for name, m in res["report_level"].items():
        L += [f"## Report level: {name}", "", "| class | PR-AUC | prevalence | recall at threshold |", "|---|---|---|---|"]
        for cls in (MAL, REP):
            c = m[cls]
            L.append(f"| {cls} | {c['pr_auc'] if c['pr_auc'] is None else round(c['pr_auc'], 3)} | {c['prevalence']} | "
                     f"{c['recall_at_threshold']} |")
        L += ["", f"Normal false-positive rate on test: {m['normal_fpr_test']}; benign-anomaly alarm rate: "
                  f"{m['benign_anomaly_alarm_rate']}.", "", "| scenario | reports | alarm rate | alarm rate (camped on rogue) |",
              "|---|---|---|---|"]
        for sc, p in sorted(m["per_scenario"].items()):
            L.append(f"| {sc} | {p['n']} | {p['alarm_rate']} | {p.get('alarm_rate_camped_on_rogue', '')} |")
        L.append("")
    inc = res["incident_level_noisy_or"]
    L += ["## Incident level (what an analyst sees live)", "", f"Level: {inc['level']}.", "",
          "| scenario | events | detected | median latency (s) |", "|---|---|---|---|"]
    for sc, b in sorted(inc["by_scenario"].items()):
        lat = f"{np.median(b['latencies_s']):.0f}" if b["latencies_s"] else "-"
        L.append(f"| {sc} | {b['events']} | {b['detected']} | {lat} |")
    fa = inc["false_alarm_incidents"]
    L += ["", f"High-level incidents on cells not involved in any malicious/reporter event: {fa['n']} in "
              f"{fa['hours']:.1f} h ({fa['per_hour']}/h; infrastructure {fa['infrastructure']}, reporter "
              f"{fa['reporter_integrity']}); {fa['on_benign_event_cells']} of them on cells created by benign events (new sites, "
              f"maintenance re-tunes), which are genuinely new cells an analyst should verify.", ""]
    if "framing" in inc:
        fr = inc["framing"]
        L += [f"Framing: the legitimate cell framed by a reporter-poisoning event also got a high infrastructure alert in "
              f"{fr['framed_cell_alerted']} of {fr['poisoning_events']} events (lower is better; these are false alarms on a "
              f"legitimate cell that the false-alert count above does not include).", ""]
    if "incident_level_elevated" in res:
        el = res["incident_level_elevated"]
        L += ["", "Elevated level (alert panel, noisy): " + ", ".join(
            f"{sc} {b['detected']}/{b['events']}" for sc, b in sorted(el["by_scenario"].items())) +
              f"; false elevated alerts {el['false_alarm_incidents']['n']} in {el['false_alarm_incidents']['hours']:.1f} h.", ""]
    if "emitter_localization" in res:
        L += ["## Emitter localization (evaluation against simulator truth)", "",
              "| test seed | cells | median error | 90th pct | mean device position median | 90th pct |", "|---|---|---|---|---|---|"]
        for sd, x in res["emitter_localization"]["test_seeds"].items():
            L.append(f"| {sd} | {x['cells']} | {x['median_error_m']} m | {x['p90_error_m']} m | "
                     f"{x['mean_device_position_median_error_m']} m | {x['mean_device_position_p90_error_m']} m |")
        L += ["", res["emitter_localization"]["note"] + ".", ""]
    if "learned_fusion" in res:
        L += [f"Learned fusion S9 fit-on-train-only check: {res['learned_fusion']['S9_fit_on_train_only']}. "
              f"{res['learned_fusion']['warning']}.", ""]
    tp = res["throughput"]
    L += [f"Engine throughput: {np.mean([v['ms_per_report'] for v in tp.values()]):.2f} ms per report "
          f"(single thread, all detectors + Isolation Forest).", ""]
    return "\n".join(L)


def compare(prev: dict, cur: dict) -> str:
    """Per-scenario change between two evaluation results of the same setup (e.g. v0.2 evidence vs v0.3)."""
    if prev.get("simulator") != cur.get("simulator") or prev.get("split") != cur.get("split"):
        return "Not comparable: the simulator settings or the split differ."
    L = ["| level | scenario | before: detected | after: detected | before: median latency | after: median latency |",
         "|---|---|---|---|---|---|"]
    for key, name in (("incident_level_noisy_or", "high"), ("incident_level_elevated", "elevated")):
        a, b = prev.get(key), cur.get(key)
        if a is None or b is None:
            continue
        for sc in sorted(set(a["by_scenario"]) | set(b["by_scenario"])):
            x, y = a["by_scenario"].get(sc), b["by_scenario"].get(sc)
            med = (lambda v: f"{np.median(v):.0f} s" if v else "-")
            L.append(f"| {name} | {sc} | {x['detected']}/{x['events'] if x else '-'} | {y['detected']}/{y['events'] if y else '-'} | "
                     f"{med(x['latencies_s']) if x else '-'} | {med(y['latencies_s']) if y else '-'} |")
        fa, fb = a["false_alarm_incidents"], b["false_alarm_incidents"]
        L.append(f"| {name} | false alerts | {fa['n']} | {fb['n']} | | |")
        if "framing" in a and "framing" in b:
            L.append(f"| {name} | framed cell alerted | {a['framing']['framed_cell_alerted']}/{a['framing']['poisoning_events']} | "
                     f"{b['framing']['framed_cell_alerted']}/{b['framing']['poisoning_events']} | | |")
    return "\n".join(L) + "\n"
