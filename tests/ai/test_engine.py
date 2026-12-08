"""RTR-AI engine: detectors, incidents, fast forest, fusion, determinism, causality (S8) and label separation."""
import math
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from rtr_ai import detectors as D
from rtr_ai.engine import Engine, EngineConfig, report_from_live, reports_from_sim
from rtr_ai.fusion import INFRA, LearnedFusion, noisy_or, vector
from rtr_ai.incidents import IncidentManager
from rtr_ai.ml import FastForest, OnlineIForest
from rtr_ai.reference import ReferenceIndex
from rtr_ai.state import Neighbour, Report

warnings.filterwarnings("ignore")


def rep(t, dev="d1", tech="LTE", cell=1001, pci=10, earfcn=1650, tac=7, rsrp=-95.0, rsrq=-11.0, snr=10.0,
        lat=13.0, lon=80.0, acc=10.0, nbs=(), **kw):
    return Report(key=f"{dev}-{t}", t=float(t), device=dev, source="android_ue", technology=tech, mcc="404", mnc="45",
                  cell_id=cell, pci=pci, earfcn=earfcn, tac=tac, rsrp=rsrp, rsrq=rsrq, snr=snr, lat=lat, lon=lon, acc=acc,
                  neighbours=list(nbs), **kw)


@pytest.fixture(scope="module")
def small_run():
    from rtr_sim.config import SimConfig
    from rtr_sim.generator import generate
    from rtr_ai.evaluate import REALISTIC
    return generate(SimConfig(seed=11, n_sites=25, n_devices=50, duration_s=2400, city_radius_m=1200, **REALISTIC))


# ------------------------------------------------------------------------------------------------------- detectors
def test_downgrade_needs_transition_or_context():
    from rtr_ai.state import DeviceState
    d = DeviceState(last_tech="LTE", last_t=100.0)
    r = rep(110, tech="GSM", rsrp=-60)
    assert D.downgrade(rep(110), d, {}).score == 0                       # LTE report: nothing to say
    alone = D.downgrade(r, d, {})
    ctx = D.downgrade(r, d, {"a": "LTE", "b": "LTE", "c": "NR", "e": "LTE"})
    assert 0.5 <= alone.score < ctx.score and ctx.score == pytest.approx(1.0)
    assert "4G/5G" in ctx.reason and "2G" in ctx.reason
    assert D.downgrade(rep(110, tech="GSM", rsrp=-95), None, {"a": "GSM", "b": "GSM", "c": "GSM"}).score == 0


def _profile(points):
    from rtr_ai.state import CellProfile
    p = CellProfile(points[0][0], (13.0, 80.0))
    for t, dev, lat, lon in points:
        p.update(rep(t, dev=dev, lat=lat, lon=lon, acc=10.0))
    return p


def test_mobility_fires_on_steady_motion_not_on_a_fixed_cell():
    rng = np.random.default_rng(5)
    moving, still = [], []
    for k in range(30):                               # 3 devices, 5 minutes, observation area drifts ~20 m per 10 s
        for d in range(3):
            moving.append((k * 10.0 + d, f"d{d}", 13.0 + k * 0.00018, 80.0 + d * 0.0003))
            still.append((k * 10.0 + d, f"d{d}", 13.0 + rng.normal(0, 0.0008), 80.0 + rng.normal(0, 0.0008)))
    nxt = rep(301.0, dev="d0", lat=13.0 + 30 * 0.00018, lon=80.0)
    pm, ps = _profile(moving), _profile(still)
    half = D.mobility(nxt, pm, young=True)
    assert half.score > 0 and "steadily in one direction" in half.reason
    pm.mob_fires.extend([290.0, 295.0])               # mobility already fired twice in the last 3 minutes
    full = D.mobility(nxt, pm, young=True)
    assert full.score == pytest.approx(min(1.0, 2 * half.score))  # persistence: half weight until it repeats
    assert D.mobility(nxt, pm, young=False).score < full.score     # an established cell needs stronger evidence
    assert D.mobility(rep(301.0, dev="d0", lat=13.0, lon=80.0), ps, young=True).score == 0
    assert not D.mobility(nxt, _profile(moving[:9]), young=True).available   # under 2.5 min of history


def test_downgrade_persistence_raises_confidence():
    from rtr_ai.state import DeviceState
    others = {"a": "LTE", "b": "LTE", "c": "NR"}
    r = rep(200, tech="GSM", rsrp=-80)
    brief = D.downgrade(r, DeviceState(last_tech="GSM", last_t=190.0, gsm_run=0), others)
    held = D.downgrade(r, DeviceState(last_tech="GSM", last_t=190.0, gsm_run=4), others)
    assert held.score > brief.score and "consecutive reports" in held.reason

def test_clone_of_an_established_cells_physical_identity():
    e = Engine(EngineConfig(ml_enabled=False, warmup_reports=0))
    for i in range(60):                                                  # established legit cell 1001, PCI 10
        e.process(rep(i * 10, dev=f"d{i % 3}", rsrp=-90 - i % 4))
    for i in range(60, 70):                                              # 10 minutes later: a new cell id, same PCI/channel
        e.process(rep(i * 10, dev=f"d{i % 3}", rsrp=-90 - i % 4))
    a = e.process(rep(800, dev="d1", cell=777001, rsrp=-70))
    assert a.evidence["identity"].score >= 0.85 and "1001" in a.evidence["identity"].reason
    b = e.process(rep(810, dev="d2", cell=1001, rsrp=-91))                # the legit cell itself is not accused
    assert b.evidence["identity"].score < 0.5


def test_pci_instability_of_the_same_cell_is_reporter_evidence():
    e = Engine(EngineConfig(ml_enabled=False))
    out = [e.process(rep(i * 10, pci=10 if i < 5 else 100 + i, rsrp=-90 - i % 3)) for i in range(9)]
    assert out[3].integrity == 0 and out[-1].integrity >= 0.6
    assert "different PCIs" in out[-1].evidence["reporter"].reason


def test_coordinated_clock_phase_is_detected_and_independent_phones_are_not():
    rng = np.random.default_rng(0)

    def run(phases):
        e = Engine(EngineConfig(ml_enabled=False))
        last = None
        for k in range(30):
            for d, ph in enumerate(phases):
                last = e.process(rep(k * 10 + ph + rng.normal(0, 0.1), dev=f"p{d}", rsrp=-90 - (k + d) % 5))
        return last
    assert run([3.0] * 10).integrity >= 0.6                              # ten phones, one shared clock phase
    assert run(list(rng.uniform(0, 10, 10))).integrity == 0               # ten phones, independent phases


def test_reference_absence_is_weak_and_not_coupled_to_novelty():
    # Absence from crowd data is weak on its own and is NOT restacked when the cell is also new: the two are the same
    # fact (uncatalogued), so coupling them produced a false alarm on every legitimate new site. Novelty carries the
    # newness; a catalogued cell seen far from its position stays strong.
    ref = ReferenceIndex()
    ref.add("LTE", "404", "45", 1, 13.0, 80.0, 1000, samples=50, changeable=0)
    assert D.reference(rep(0, cell=2), ref).score == pytest.approx(0.15)
    assert D.reference(rep(0, cell=2), ref, D.Evidence(0.5, True)).score == pytest.approx(0.15)  # novelty does not restack
    far = D.reference(rep(0, cell=1, lat=13.2), ref)
    assert far.score > 0.5 and "km from its reference" in far.reason
    assert not D.reference(rep(0, cell=2), ReferenceIndex()).available


def test_novelty_waits_for_an_established_area():
    e = Engine(EngineConfig(ml_enabled=False, warmup_reports=10))
    a = e.process(rep(0, cell=5))
    assert not a.evidence["new_cell"].available                          # cold start is not "new"
    for i in range(1, 200):
        e.process(rep(i * 5, dev=f"d{i % 4}", cell=5, rsrp=-90 - i % 4))
    b = e.process(rep(1000, dev="d1", cell=6, pci=99))
    assert b.evidence["new_cell"].score > 0.5


# -------------------------------------------------------------------------------------------------------- incidents
def test_one_device_never_makes_a_high_incident():
    m = IncidentManager()
    ev = {"downgrade": D.Evidence(0.9, True, "x")}
    for i in range(10):
        inc, ch = m.observe(rep(i, dev="solo"), 0.95, "infrastructure", ev)
    assert inc.level == "elevated"
    inc, ch = m.observe(rep(11, dev="second"), 0.95, "infrastructure", ev)
    assert inc.level == "high" and ch == "escalated"
    assert m.observe(rep(11 + 1801, dev="x"), 0.1, "infrastructure", ev) == (None, None)
    assert inc.status == "closed" and len(m.history) == 1


# ---------------------------------------------------------------------------------------------------- ml / fusion
def test_fast_forest_matches_sklearn_exactly():
    from sklearn.ensemble import IsolationForest
    rng = np.random.default_rng(1)
    X = rng.normal(size=(800, 15))
    m = IsolationForest(n_estimators=60, max_samples=256, random_state=0).fit(X)
    Y = rng.normal(size=(200, 15)) * 2
    np.testing.assert_allclose(FastForest(m).anomaly_many(Y), -m.score_samples(Y), atol=1e-12)


def test_online_forest_warmup_and_persistence(tmp_path):
    f = OnlineIForest(warmup=100, refit_every=50)
    rng = np.random.default_rng(2)
    assert f.score(np.zeros(15)) is None
    for _ in range(100):
        f.offer(rng.normal(size=15))
    assert f.ready and 0 <= f.score(np.zeros(15)) <= 1 and f.score(np.full(15, 9.0)) == 1.0
    f.save(tmp_path)
    g = OnlineIForest()
    assert g.load(tmp_path) and g.score(np.full(15, 9.0)) == f.score(np.full(15, 9.0))


def test_learned_fusion_roundtrip_and_labels(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.random((400, 2 * len(INFRA)))
    y = (X[:, 0] > 0.7).astype(int)
    f = LearnedFusion.fit(X, y, provenance={"train_seeds": [1]})
    assert f.meta["calibrated_on"] == "simulator" and "not validated on real data" in f.meta["warning"]
    f.save(tmp_path / "f.json")
    g = LearnedFusion.load(tmp_path / "f.json")
    assert g.predict(X[0]) == pytest.approx(f.predict(X[0]))
    ev = {"identity": D.Evidence(1.0, True), "signal": D.Evidence(0.5, False)}
    assert noisy_or(ev, INFRA) == pytest.approx(0.9) and vector(ev).shape == (2 * len(INFRA),)


# ---------------------------------------------------------------------------------------------- engine-level checks
def test_live_row_adapter_units_and_neighbours():
    row = {"record_key": 7, "timestamp_utc": "2026-12-01T10:00:00Z", "device_id": "ue1", "source_type": "android_ue",
           "technology": "NR", "mcc": "404", "mnc": "45", "cell_id": 2 ** 35 + 5, "pci": 300, "nrarfcn": 627264,
           "tac": 99, "ss_rsrp_dbm": -88.0, "rsrp_dbm": None, "ss_sinr_db": 7.0, "latitude": 13.0, "longitude": 80.0,
           "accuracy_m": 12.0, "quarantined": 1, "clock_quality": "bad"}
    r = report_from_live(row, [{"technology": "LTE", "pci": 4, "earfcn": 1650, "rsrp_dbm": -100.0}])
    assert (r.rsrp, r.snr, r.earfcn, r.cell_id, r.quarantined, r.clock_quality) == (-88.0, 7.0, 627264, 2 ** 35 + 5, True, "bad")
    assert r.t == pytest.approx(1796119200.0) and r.neighbours[0] == Neighbour("LTE", 4, 1650, -100.0)


def test_engine_is_deterministic_and_fast(small_run):
    reps = reports_from_sim(small_run.observations, small_run.neighbours)
    ref = ReferenceIndex.from_sim(small_run.reference_cells)
    e1, e2 = Engine(EngineConfig(ml_warmup=500), ref), Engine(EngineConfig(ml_warmup=500), ref)
    t = time.perf_counter()
    a = [e1.process(r).risk for r in reps]
    per_ms = 1e3 * (time.perf_counter() - t) / len(reps)
    assert a == [e2.process(r).risk for r in reps]
    assert per_ms < 3.0, per_ms                                          # measured ~0.3 ms on 2 vCPU
    assert e1.iforest.ready


def test_engine_is_causal_gate_s8(small_run):
    """Gate S8 on the real engine: deleting all later reports never changes an earlier report's scores."""
    from rtr_sim.evaluation import check_causality
    obs, nbs = small_run.observations, small_run.neighbours
    ref = ReferenceIndex.from_sim(small_run.reference_cells)

    def feature_fn(frame):
        reps = reports_from_sim(frame, nbs[nbs.observation_id.isin(frame.observation_id)])
        e = Engine(EngineConfig(ml_warmup=400, ml_refit_every=800), ref)
        out = {r.key: e.process(r) for r in reps}
        rows = [out[k] for k in frame.observation_id]
        return pd.DataFrame({"risk": [x.risk for x in rows], "integrity": [x.integrity for x in rows],
                             "anomaly": [np.nan if x.anomaly is None else x.anomaly for x in rows]}, index=frame.index)
    res = check_causality(obs, feature_fn, time_col="timestamp", n_cuts=2, seed=4)
    assert res == {"risk": True, "integrity": True, "anomaly": True}


def test_engine_never_sees_labels(small_run):
    """The engine input type has no label fields, and scoring works with ground truth absent entirely."""
    assert not {"label_class", "event_id", "is_rogue", "serving_is_rogue"} & set(Report.__dataclass_fields__)
    obs = small_run.observations.copy()
    assert not {"label_class", "event_id", "is_rogue"} & set(obs.columns)
    reps = reports_from_sim(obs.head(2000), small_run.neighbours)
    e = Engine(EngineConfig(ml_enabled=False))
    assert all(0 <= e.process(r).risk <= 1 for r in reps)
    import inspect
    import rtr_ai.engine, rtr_ai.detectors, rtr_ai.state, rtr_ai.ml   # noqa: E401
    for mod in (rtr_ai.engine, rtr_ai.detectors, rtr_ai.state, rtr_ai.ml):
        src = inspect.getsource(mod)
        assert "ground_truth" not in src and ".labels" not in src and "cells_truth" not in src


def test_simulated_attacks_are_detected_end_to_end(small_run):
    """Smoke-level detection on one held-out-style run (full EP-S numbers: docs/evidence/rtr_ai_eval_v0.1.md)."""
    from rtr_ai.evaluate import event_detection, run_engine
    df, incs, st = run_engine(small_run)
    det = {e["scenario"]: e["detected"] for e in event_detection(small_run, incs, level="elevated")}
    assert det["reporting_poisoning"] and det["downgrade_like"]
    assert sum(det.values()) >= 3, det
