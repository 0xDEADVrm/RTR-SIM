import json

import numpy as np
import pandas as pd
import pytest

from rtr_contracts.separation import SeparationError
from rtr_live.adapters.simulator import GroundTruthAccessError, _safe_read, iter_records
from rtr_live.evaluation import (brier, calibration_curve, detection_at_fpr, device_holdout, region_holdout, report,
                                 temporal_split, threshold_at_fpr)
from rtr_live.export import export, load_features
from rtr_sim.config import SimConfig
from rtr_sim.export import export_dataset
from rtr_sim.generator import generate
from tests.live.conftest import termux_item


@pytest.fixture(scope="module")
def sim_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim")
    return export_dataset(generate(SimConfig(seed=4, n_sites=10, n_devices=20, duration_s=600, city_radius_m=800)), d, validate=False)


def test_simulator_adapter_never_reads_ground_truth(sim_run, monkeypatch):
    seen = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append(str(p)), real(p, *a, **k))[1])
    recs = list(iter_records(sim_run))
    assert len(recs) == len(real(sim_run / "observations.parquet"))
    assert seen and not any("ground_truth" in s for s in seen)
    assert {r.provenance.source_type for r in recs} == {"simulator"} and recs[0].device_id.startswith("sim-")
    with pytest.raises(GroundTruthAccessError):
        _safe_read(sim_run, "ground_truth/observation_labels.parquet")
    with pytest.raises(GroundTruthAccessError):
        _safe_read(sim_run / "ground_truth" / "..", "observations.parquet") if False else _safe_read(sim_run / "ground_truth", "observations.parquet")


def test_simulator_records_ingest_through_api(sim_run, env):
    k = env.add_source("sim", "simulator", ["ue"])
    recs = list(iter_records(sim_run, limit=400))
    by_dev = {}
    for r in recs:
        by_dev.setdefault(r.device_id, []).append(r)
    dev, rr = max(by_dev.items(), key=lambda kv: len(kv[1]))
    p, _ = env.enroll("sim", dev)
    r = env.post([x.model_dump(mode="json") for x in rr], fmt="measurement_v1", key=k, priv=p, dev=dev)[0].json()
    assert r["accepted"] == len(rr) and r["rejected"] == 0
    rows = env.rows()
    assert {x["source_type"] for x in rows} == {"simulator"} and rows[1]["dt_basis"] == "monotonic"


def test_export_separates_features_eval_and_sources(sim_run, env, tmp_path):
    env.post([termux_item(i, mono_step_s=0.1 if i == 3 else 10) for i in range(4)])
    k = env.add_source("sim", "simulator", ["ue"])
    rec = next(iter_records(sim_run, limit=1))
    p, _ = env.enroll("sim", rec.device_id)
    env.post([rec.model_dump(mode="json")], fmt="measurement_v1", key=k, priv=p, dev=rec.device_id)
    m = export(env.store, tmp_path / "exp")
    assert set(m["tables"]) == {"android_ue", "simulator"}
    keys, X = load_features(tmp_path / "exp" / "android_ue" / "features.parquet")
    assert len(X) == 3 and m["tables"]["android_ue"]["excluded_quarantined"] == 1       # quarantined report kept out
    for forbidden in ("device_id", "timestamp_utc", "latitude", "cell_id", "ingest_epoch_ms", "device_monotonic_ns"):
        assert forbidden not in X.columns
    ev = pd.read_parquet(tmp_path / "exp" / "android_ue" / "eval.parquet")
    assert len(ev) == 4 and "rsrp_dbm" not in ev.columns and ev.quarantined.sum() == 1
    assert set(keys) <= set(ev.record_key)
    bad = pd.read_parquet(tmp_path / "exp" / "android_ue" / "features.parquet").assign(device_id="x")
    bad.to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(SeparationError):
        load_features(tmp_path / "bad.parquet")
    man = json.loads((tmp_path / "exp" / "manifest.json").read_text())
    assert len(man["tables"]["android_ue"]["features.parquet"]["sha256"]) == 64


def test_metrics_exact_values():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.0, 0.0, 0.5, 0.5, 1.0, 0.5])
    assert brier(y, p) == pytest.approx((0 + 0 + .25 + .25 + 0 + .25) / 6)
    cc = calibration_curve(y, p, n_bins=2)
    assert cc["ece"] == pytest.approx(4 / 6 * abs(0.625 - 0.5), abs=1e-4)     # reported to 4 decimals
    s_val, y_val = np.arange(100) / 100, np.zeros(100)
    th = threshold_at_fpr(y_val, s_val, 0.05)
    assert th == pytest.approx(0.95) and (s_val >= th).mean() == pytest.approx(0.05)
    d = detection_at_fpr(np.array([1, 1, 0, 0]), np.array([0.99, 0.5, 0.97, 0.1]), th)
    assert d["tpr"] == 0.5 and d["fpr"] == 0.5 and d["prevalence"] == 0.5
    assert threshold_at_fpr(y_val, s_val, 0.001) == float("inf")
    rep = report(y_val, s_val, np.array([1, 0, 1, 0]), np.array([.99, .1, .2, .3]), target_fpr=0.05, p_test=np.array([.9, .1, .2, .3]))
    assert rep["at_fixed_fpr"]["tpr"] == 0.5 and rep["pr_auc"] == pytest.approx((1 + 2 / 3) / 2) and "brier" in rep   # ranks: +,-,+,-


def test_live_splits_disjoint_and_reproducible():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({"device_id": rng.choice([f"d{i}" for i in range(40)], n),
                       "timestamp_utc": pd.date_range("2026-12-01", periods=n, freq="min", tz="UTC").map(lambda t: t.isoformat()),
                       "latitude": rng.uniform(12.9, 13.2, n), "longitude": rng.uniform(80.1, 80.4, n)})
    df.loc[:10, "latitude"] = np.nan
    for fn in (temporal_split, device_holdout, region_holdout):
        masks, desc = fn(df)
        assert not (masks["train"] & masks["test"]).any() and not (masks["val"] & masks["test"]).any()
        assert all(m.any() for m in masks.values()) and desc == fn(df)[1]
    m, _ = device_holdout(df)
    assert not set(df.device_id[m["train"]]) & set(df.device_id[m["test"]])
    m, _ = region_holdout(df)
    assert not m["train"][:11].any() and not m["test"][:11].any()
    m, d = temporal_split(df, embargo_s=7200)
    t = pd.to_datetime(df.timestamp_utc, format="ISO8601")
    assert (t[m["val"]].min() - t[m["train"]].max()).total_seconds() >= 7200
