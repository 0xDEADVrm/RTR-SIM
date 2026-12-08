"""Opt-in simulator realism options: randomized schedule, events_per_kind, Sybil stealth, rogue TAC, strict labels."""
import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from rtr_sim.config import PRESETS, SCHEDULE_STREAM_INDEX, ScenarioSpec, SimConfig, randomized_schedule
from rtr_sim.generator import STREAMS, generate
from tests.conftest import small_cfg

T0 = pd.Timestamp("2027-03-01T08:00:00Z")


def test_defaults_unchanged_and_hash_stable():
    c = SimConfig()
    assert (c.schedule, c.events_per_kind, c.sybil_stealth_level, c.rogue_tac_mode, c.label_policy) == \
        ("fixed", 1, 0, "legacy_max_plus_7", "legacy_geometric")
    assert c.config_hash() == "2c52f1be2bb50081"
    assert [(s.kind, s.start_s, s.duration_s) for s in c.scenarios] == \
        [(k, int(7200 * a), max(int(7200 * b), 60)) for k, a, b in PRESETS["standard"]]


@pytest.mark.parametrize("field,value", [("schedule", "randomized"), ("sybil_stealth_level", 1),
                                         ("rogue_tac_mode", "random_unused"), ("label_policy", "evidence_strict")])
def test_each_option_changes_hash(field, value):
    assert SimConfig(**{field: value}).config_hash() != SimConfig().config_hash()


def test_schedule_stream_appended():
    assert STREAMS[SCHEDULE_STREAM_INDEX] == "schedule" and len(STREAMS) == 11
    child = np.random.SeedSequence(9).spawn(len(STREAMS))[SCHEDULE_STREAM_INDEX]
    ref = np.random.default_rng(np.random.SeedSequence(entropy=9, spawn_key=(SCHEDULE_STREAM_INDEX,))).random(4)
    assert np.allclose(np.random.default_rng(child).random(4), ref)


def test_randomized_schedule_properties():
    a = randomized_schedule(3, 3600, 10)
    assert a == randomized_schedule(3, 3600, 10) and a != randomized_schedule(4, 3600, 10)
    spans = sorted((s.start_s, s.start_s + s.duration_s) for s in a)
    assert all(e1 <= s2 for (_, e1), (s2, _) in zip(spans[:-1], spans[1:])) and spans[0][0] >= 120 and spans[-1][1] <= 3480
    starts = {s: {x.kind: x.start_s for x in randomized_schedule(s, 3600, 10)} for s in range(1, 7)}
    assert len({v["reporting_poisoning"] for v in starts.values()}) >= 5          # no fixed time-of-run


def test_events_per_kind_and_min_gap():
    sched = randomized_schedule(1, 28800, 10, events_per_kind=3, min_gap_s=420)
    spans = sorted((s.start_s, s.start_s + s.duration_s) for s in sched)
    assert len(sched) == 30 and all(s2 - e1 >= 419 for (_, e1), (s2, _) in zip(spans[:-1], spans[1:]))
    with pytest.raises(ValidationError):
        SimConfig(events_per_kind=3)
    with pytest.raises(ValueError):
        randomized_schedule(1, 600, 10, events_per_kind=4)


def test_explicit_scenarios_win():
    sc = [ScenarioSpec(kind="mobile_anomaly", start_s=60, duration_s=300)]
    assert SimConfig(schedule="randomized", duration_s=600, scenarios=sc).scenarios == sc


@pytest.fixture(scope="module")
def sybil():
    out = {}
    for lvl in (0, 1, 2):
        ds = generate(small_cfg(n_devices=100, sybil_stealth_level=lvl))
        o = ds.observations.merge(ds.labels, on="observation_id")
        ev = ds.events[ds.events.scenario == "reporting_poisoning"].iloc[0]
        s = o[(o.event_id == ev.event_id) & (o.technology == "LTE")].copy()
        s["t_abs"] = (s.timestamp - T0).dt.total_seconds()
        out[lvl] = (ds, s)
    return out


def test_stealth0_keeps_legacy_artifacts(sybil):
    s = sybil[0][1]
    assert (s.accuracy_m == 200).all() and (np.abs(s.t_abs % 10) < 1e-3).all()
    assert s.groupby("device_id").rsrp_dbm.nunique().max() == 1


@pytest.mark.parametrize("lvl", [1, 2])
def test_stealth_removes_constants_but_keeps_attack(sybil, lvl):
    ds, s = sybil[lvl]
    assert len(s) > 30 and s.accuracy_m.nunique() > 2 and not (s.accuracy_m == 200).all()
    assert (np.minimum(s.t_abs % 10, 10 - s.t_abs % 10) > 1e-3).mean() > 0.95
    assert s.groupby("device_id").rsrp_dbm.nunique().median() > 3
    framed = json.loads(ds.events[ds.events.scenario == "reporting_poisoning"].iloc[0].params)["framed_cell_id"]
    assert (s.cell_id == framed).all() and (s.label_class == "reporter_integrity").all()


def test_rogue_tac_modes():
    sc = [ScenarioSpec(kind="mobile_anomaly", start_s=60, duration_s=300)]

    def tacs(mode):
        out = []
        for sd in range(1, 13):
            c = generate(SimConfig(seed=sd, n_sites=12, n_devices=20, duration_s=600, city_radius_m=1000, scenarios=sc,
                                   rogue_tac_mode=mode)).cells_truth
            legit = set(c[~c.is_rogue & (c.technology == "LTE")].area_code)
            out.append((int(c[c.role == "rogue_mobile"].area_code.iloc[0]), legit))
        return out
    legacy = [(t, l) for t, l in tacs("legacy_max_plus_7") if t not in l]
    assert legacy and all(t == max(l) + 7 for t, l in legacy) and len({t for t, _ in legacy}) == 1
    rnd = {t for t, l in tacs("random_unused") if t not in l}
    assert len(rnd) >= 2 and 12350 not in rnd


def test_strict_labels_cover_every_rogue_served_row():
    ds = generate(small_cfg(n_devices=80, label_policy="evidence_strict"))
    lab = ds.labels
    assert (lab[lab.serving_is_rogue].label_class == "simulated_malicious").all()
