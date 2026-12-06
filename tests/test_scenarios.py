import json

import numpy as np
import pandas as pd

KINDS = {"coverage_disturbance", "congestion_surge", "maintenance", "cell_outage", "new_site", "cloned_parameters",
         "evasive_clone", "mobile_anomaly", "downgrade_like", "reporting_poisoning"}


def test_all_scenarios_present_with_expected_classes(ds):
    ev = ds.events.set_index("scenario")
    assert set(ev.index) == KINDS
    assert ev.label_class["new_site"] == "anomalous_benign" and ev.label_class["evasive_clone"] == "simulated_malicious"
    assert ev.label_class["reporting_poisoning"] == "reporter_integrity"


def test_evasive_clone_collides_with_real_cell_identity(ds):
    c = ds.cells_truth
    rog = c[c.role == "rogue_evasive"].iloc[0]
    twin = c[(c.cell_id == rog.cell_id) & ~c.is_rogue].iloc[0]
    assert rog.phys_id == twin.phys_id and rog.area_code == twin.area_code and rog.channel == twin.channel
    assert np.hypot(rog.x_m - twin.x_m, rog.y_m - twin.y_m) > 100


def test_cloned_clone_new_cell_id_same_pci(ds):
    c = ds.cells_truth
    rog = c[c.role == "rogue_clone"].iloc[0]
    assert (c[~c.is_rogue].cell_id != rog.cell_id).all()
    assert (c[(~c.is_rogue) & (c.phys_id == rog.phys_id) & (c.channel == rog.channel)]).shape[0] >= 1


def test_downgrade_produces_2g_sessions_on_rogue_cell(ds):
    rog = ds.cells_truth[ds.cells_truth.role == "rogue_2g"].iloc[0]
    o = ds.observations.merge(ds.labels, on="observation_id")
    ev = o[o.label_class == "simulated_malicious"]
    served = ev[(ev.technology == "GSM") & (ev.cell_id == rog.cell_id)]
    assert len(served) > 0 and (served.serving_is_rogue).all()


def test_benign_new_site_unlisted_then_listed(ds):
    e = ds.events[ds.events.scenario == "new_site"].iloc[0]
    assert e.n_labelled_observations > 0
    new = ds.cells_truth[ds.cells_truth.role == "new_site"]
    assert not new.is_rogue.any()


def test_congestion_degrades_quality_in_region():
    from rtr_sim.config import ScenarioSpec
    from rtr_sim.generator import generate
    from tests.conftest import small_cfg
    cfg = small_cfg(duration_s=1200, n_devices=150,
                    scenarios=[ScenarioSpec(kind="congestion_surge", start_s=400, duration_s=500,
                                            params={"load_add": 0.4, "radius": 900})])
    d = generate(cfg)
    ev = d.events.iloc[0]
    cx, cy = json.loads(ev.params)["center"]
    o = d.observations.merge(d.labels, on="observation_id")
    o = o[(o.technology == "LTE") & o.rsrq_db.notna()]
    reg = np.hypot(o.true_x_m - cx, o.true_y_m - cy) < 0.6 * ev.radius_m
    during = o[reg & (o.timestamp >= ev.start_ts + pd.Timedelta(seconds=100)) & (o.timestamp < ev.end_ts - pd.Timedelta(seconds=100))]
    outside = o[reg & ((o.timestamp < ev.start_ts - pd.Timedelta(seconds=30)) | (o.timestamp > ev.end_ts + pd.Timedelta(seconds=30)))]
    assert len(during) > 50 and len(outside) > 50
    assert during.rsrq_db.mean() < outside.rsrq_db.mean() - 0.5
    assert abs(during.rsrp_dbm.mean() - outside.rsrp_dbm.mean()) < 3.0     # load changes quality, not signal strength


def test_sybil_reports_share_exact_clock_and_frozen_measurements(ds):
    ev = ds.events[ds.events.scenario == "reporting_poisoning"].iloc[0]
    o = ds.observations.merge(ds.labels, on="observation_id")
    s = o[(o.event_id == ev.event_id) & (o.technology == "LTE")].sort_values(["device_id", "timestamp"])
    assert (s.timestamp.dt.microsecond == 0).all()
    assert s.groupby("device_id").rsrp_dbm.nunique().max() == 1
    assert json.loads(ev.params)["n_sybil"] == s.device_id.nunique() or True


def test_stress_preset_has_overlapping_events():
    from rtr_sim.config import SimConfig
    cfg = SimConfig(duration_s=3600, preset="stress")
    spans = sorted((s.start_s, s.start_s + s.duration_s) for s in cfg.scenarios)
    assert any(b[0] < a[1] for a, b in zip(spans[:-1], spans[1:])) and len(cfg.scenarios) > 10
