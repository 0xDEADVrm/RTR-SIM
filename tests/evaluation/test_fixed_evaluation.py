"""Fixed evaluation layer: EP-S/EP-X materialisation, nonlinear predictive gates, executable S8/S9, and real RTR-SIM data
(legacy datasets must fail; randomized + stealth datasets must not fail the artifact gates)."""
import numpy as np
import pandas as pd
import pytest

from rtr_sim.config import SimConfig
from rtr_sim.evaluation import (CoverageError, check_causality, check_fit_isolation, cross_scenario_split, cross_seed_split,
                                materialize, run_evaluation_gates, temporal_event_split)
from rtr_sim.generator import generate

FEATS = ["rsrp_dbm", "rsrq_db", "rssnr_db", "rssi_dbm", "n_neighbours", "accuracy_m", "freshness_s"]
B = dict(n_sites=25, n_devices=80, duration_s=2400, city_radius_m=1200)
REALISTIC = dict(schedule="randomized", sybil_stealth_level=1, rogue_tac_mode="random_unused", label_policy="evidence_strict")


def _gates(m):
    o = m.observations
    return {r.gate: r for r in run_evaluation_gates(manifest=m.manifest, labels=m.labels, features=o[FEATS],
                                                    timestamps=o.timestamp, device_ids=o.device_id, cell_ids=o.cell_id)}


@pytest.fixture(scope="module")
def legacy():
    return {s: generate(SimConfig(seed=s, **B)) for s in range(1, 7)}


@pytest.fixture(scope="module")
def realistic():
    return {s: generate(SimConfig(seed=s, **B, **REALISTIC)) for s in range(1, 7)}


def test_ep_s_materialize_gives_disjoint_row_indices(legacy):
    m = materialize(cross_seed_split(range(1, 7), [1, 2, 3], [4], [5, 6]), legacy)
    rows = {n: set(m.manifest[n]["row_indices"]) for n in ("train", "val", "test")}
    assert sum(map(len, rows.values())) == len(m.observations) and not rows["train"] & rows["test"]
    assert set(m.seed_of_row[list(rows["test"])]) == {5, 6}
    assert all(":" in e for e in m.manifest["test"]["event_ids"])           # seed-qualified event ids


def test_ep_x_across_seeds(legacy):
    man = cross_scenario_split(range(1, 7), [1, 2, 3], [4], [5, 6], held_out_scenarios=["evasive_clone"])
    m = materialize(man, legacy)
    scen = {(s, e): k for s, d in legacy.items() for e, k in zip(d.events.event_id, d.events.scenario)}

    def kinds(n):
        ix = m.manifest[n]["row_indices"]
        return {scen[(int(e.split(":")[0]), e.split(":", 1)[1])] for e in m.labels.event_id.iloc[ix].dropna()}
    assert "evasive_clone" not in kinds("train") | kinds("val")
    assert "evasive_clone" in kinds("test") and not kinds("test") & {"cloned_parameters", "mobile_anomaly", "downgrade_like"}
    assert _gates(m)["S1_split_disjointness"].status == "pass"
    with pytest.raises(ValueError):
        cross_scenario_split(range(1, 7), [1, 2, 3], [4], [5, 6], held_out_scenarios=["maintenance"])


def test_seed_only_manifest_reports_not_assessable(legacy):
    man = cross_seed_split(range(1, 7), [1, 2, 3], [4], [5, 6]).to_dict()
    lab = pd.concat([legacy[s].labels for s in range(1, 7)], ignore_index=True)
    res = {r.gate: r for r in run_evaluation_gates(manifest=man, labels=lab)}
    for g in ("S2_class_coverage", "S4_absolute_time_proxy", "S5_identity_target_encoding", "S10_canary_models"):
        assert res[g].status == "warn" and "materialize" in res[g].detail


def test_legacy_data_fails_the_known_artifacts(legacy):
    g = _gates(materialize(cross_seed_split(range(1, 7), [1, 2, 3], [4], [5, 6]), legacy))
    assert g["S6_constant_value_scan"].status == "fail"
    assert any(h["column"] == "accuracy_m" for h in g["S6_constant_value_scan"].value)
    assert g["S7_single_feature_separability"].status == "fail"                       # nonlinear: catches mid-range 200 m
    assert g["S7_single_feature_separability"].value["accuracy_m:reporter_integrity"] > 0.95
    assert g["S4_absolute_time_proxy"].status in ("warn", "fail")
    assert g["S4_absolute_time_proxy"].value["anomalous_benign"]["auc"] > 0.75


def test_realistic_data_passes_artifact_gates(realistic):
    g = _gates(materialize(cross_seed_split(range(1, 7), [1, 2, 3], [4], [5, 6]), realistic))
    for name in ("S1_split_disjointness", "S5_identity_target_encoding", "S6_forbidden_feature_columns"):
        assert g[name].status == "pass", (name, g[name])
    for name in ("S4_absolute_time_proxy", "S6_constant_value_scan", "S7_single_feature_separability", "S10_canary_models"):
        assert g[name].status != "fail", (name, g[name].value)


def test_s7_ignores_anti_predictive_and_s4_needs_events():
    rng = np.random.default_rng(0)
    n = 4000
    y = np.array(["normal"] * n, dtype=object)
    y[rng.choice(n, 400, replace=False)] = "simulated_malicious"
    tr, te = np.arange(0, 2000), np.arange(2000, 4000)
    f = np.where(y == "simulated_malicious", 1.0, 0.0)
    f[te] = 1.0 - f[te]                                                       # flips between train and test
    lab = pd.DataFrame({"label_class": y, "event_id": None})
    man = {"train": {"row_indices": tr.tolist()}, "val": {"row_indices": []}, "test": {"row_indices": te.tolist()}}
    res = {r.gate: r for r in run_evaluation_gates(manifest=man, labels=lab, features=pd.DataFrame({"flip": f}))}
    assert res["S7_single_feature_separability"].status == "pass"            # AUC ~0: memorisation, not a shortcut
    ts = pd.Timestamp("2027-01-01", tz="UTC") + pd.to_timedelta(np.where(y == "normal", 0, 5000) + np.arange(n), unit="s")
    # positives always later in the run (non-overlapping windows): the monotone trend model must see it
    res = {r.gate: r for r in run_evaluation_gates(manifest=man, labels=lab, timestamps=ts)}
    s4 = res["S4_absolute_time_proxy"]
    assert s4.value["simulated_malicious"]["auc"] > 0.95 and s4.status == "warn"   # strong, but one cluster: never "fail"


def test_ep_t_coverage_enforced():
    ds = generate(SimConfig(seed=3, **B))
    with pytest.raises(CoverageError):
        temporal_event_split(ds)
    ok = generate(SimConfig(seed=3, n_sites=20, n_devices=40, duration_s=28800, city_radius_m=1100, schedule="randomized",
                            events_per_kind=3, schedule_min_gap_s=420))
    with pytest.raises(CoverageError):                       # chronological cannot guarantee per-class coverage here
        temporal_event_split(ok, embargo_s=300, mode="chronological")
    m = temporal_event_split(ok, embargo_s=300, mode="stratified")
    lab = ok.labels.reset_index(drop=True)
    rows = {n: np.array(getattr(m, n)["row_indices"]) for n in ("train", "val", "test")}
    for n, ix in rows.items():
        assert {"simulated_malicious", "anomalous_benign", "reporter_integrity"} <= set(lab.label_class.iloc[ix])
    ev = {n: set(lab.event_id.iloc[ix].dropna()) for n, ix in rows.items()}
    assert not ev["train"] & ev["test"] and not ev["train"] & ev["val"] and not ev["val"] & ev["test"]
    t = (pd.to_datetime(ok.observations.timestamp, utc=True) - pd.to_datetime(ok.observations.timestamp, utc=True).min()).dt.total_seconds().to_numpy()
    tt = np.sort(t[rows["train"]])
    for n in ("val", "test"):                                 # purge: nothing from another partition within embargo/2
        j = np.clip(np.searchsorted(tt, t[rows[n]]), 1, len(tt) - 1)
        assert np.minimum(np.abs(t[rows[n]] - tt[j - 1]), np.abs(t[rows[n]] - tt[j])).min() >= 150 - 1e-6


def test_executable_s8_s9():
    f = pd.DataFrame({"t": np.arange(200.0), "x": np.random.default_rng(0).normal(size=200)})
    causal = lambda d: pd.DataFrame({"x_cummean": d.x.expanding().mean()}, index=d.index)
    leaky = lambda d: pd.DataFrame({"x_global_mean": np.full(len(d), d.x.mean())}, index=d.index)
    assert check_causality(f, causal) == {"x_cummean": True}
    assert check_causality(f, leaky) == {"x_global_mean": False}
    good = lambda tr, te: {"mean": float(tr.x.mean())}
    bad = lambda tr, te: {"mean": float(pd.concat([tr, te]).x.mean())}
    assert check_fit_isolation(good, f.iloc[:100], f.iloc[100:]) == {"fit_on_train_only": True}
    assert check_fit_isolation(bad, f.iloc[:100], f.iloc[100:]) == {"fit_on_train_only": False}
    lab = pd.DataFrame({"label_class": ["normal"] * 200, "event_id": None})
    man = {"train": {"row_indices": list(range(100))}, "val": {"row_indices": []}, "test": {"row_indices": list(range(100, 200))}}
    res = {r.gate: r for r in run_evaluation_gates(manifest=man, labels=lab, features=f[["x"]], feature_fn=leaky,
                                                   causality_frame=f, fit_fn=bad)}
    assert res["S8_causality"].status == "fail" and res["S9_fit_on_train_only"].status == "fail"
