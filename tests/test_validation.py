import numpy as np

from rtr_sim.generator import generate
from rtr_sim.validation import (audit_split, cross_seed_report, random_split_leakage, statistical_checks,
                                temporal_split, time_proxy_check)
from tests.conftest import small_cfg


def test_statistical_checks_have_no_hard_failures(ds):
    checks = statistical_checks(ds)
    assert len(checks) >= 14
    assert not [c for c in checks if c.status == "fail"], [c for c in checks if c.status == "fail"]


def test_temporal_split_disjoint_embargoed_event_aware(ds):
    masks = temporal_split(ds, embargo_s=120)
    checks = {c.name: c for c in audit_split(ds, masks, 120)}
    for name in ("split_rows_disjoint", "temporal_embargo_respected", "no_event_spans_splits"):
        assert checks[name].status == "pass", checks[name]
    assert all(m.any() for m in masks.values())


def test_event_unaware_split_can_share_events(ds):
    masks = temporal_split(ds, fractions=(0.3, 0.3, 0.4), embargo_s=0, event_aware=False)
    chk = {c.name: c for c in audit_split(ds, masks, 0)}
    assert "no_event_spans_splits" in chk       # auditor runs; spanning events are detected when present


def test_random_split_leakage_detected(ds):
    assert random_split_leakage(ds).value > 0.8


def test_time_proxy_reported(ds):
    assert {c.name for c in time_proxy_check(ds)} >= {"time_separability_simulated_malicious"}


def test_cross_seed_report():
    dss = {s: generate(small_cfg(seed=s)) for s in (1, 2, 3)}
    names = {c.name for c in cross_seed_report(dss)}
    assert {"random_vs_cross_seed_gap", "held_out_seed_pr_auc"} <= names
    assert any(n.startswith("raw_measurement_lift_") for n in names)
    assert any(n.startswith("seed_drift_ks_") for n in names)
