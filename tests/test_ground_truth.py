import json

from rtr_sim.quality import FORBIDDEN_COLUMNS, MEASUREMENT_FEATURES, separability


def test_no_ground_truth_columns_in_observations(ds):
    assert not (FORBIDDEN_COLUMNS & set(ds.observations.columns))
    assert not (FORBIDDEN_COLUMNS & set(ds.neighbours.columns))


def test_every_observation_has_exactly_one_label(ds):
    assert set(ds.labels.observation_id) == set(ds.observations.observation_id)
    assert ds.labels.observation_id.is_unique


def test_events_traceable(ds):
    ev = ds.events.set_index("event_id")
    used = set(ds.labels.event_id.dropna())
    assert used <= set(ev.index)
    for eid, r in ev.iterrows():
        assert r.start_ts < r.end_ts and r.seed == ds.config.seed
        assert isinstance(json.loads(r.params), dict)
        assert r.n_labelled_observations > 0, f"{eid} ({r.scenario}) produced no labelled observations"
    assert set(ds.events.scenario) == {s.kind for s in ds.config.scenarios}


def test_label_classes_present(ds):
    classes = set(ds.labels.label_class)
    assert {"normal", "anomalous_benign", "simulated_malicious", "reporter_integrity"} <= classes


def test_benign_changes_represented(ds):
    benign = set(ds.events[ds.events.label_class == "anomalous_benign"].scenario)
    assert benign == {"coverage_disturbance", "congestion_surge", "maintenance", "cell_outage", "new_site"}
    rep = ds.cells_truth[ds.cells_truth.role == "legit_replacement"]
    assert len(rep) > 0 and not rep.is_rogue.any()


def test_rogue_cells_only_in_truth(ds):
    rogue = ds.cells_truth[ds.cells_truth.is_rogue]
    assert len(rogue) == 4          # cloned, evasive, mobile, 2G
    non_evasive = rogue[rogue.role != "rogue_evasive"]
    assert not set(ds.reference_cells.cell_id) & set(non_evasive.cell_id)
    assert "is_rogue" not in ds.reference_cells.columns


def test_no_trivial_single_measurement_leak(ds):
    for pos in ["simulated_malicious", "anomalous_benign", "reporter_integrity"]:
        sep = separability(ds.observations, ds.labels, pos, MEASUREMENT_FEATURES)
        assert all(v < 0.90 for v in sep.values()), (pos, sep)
