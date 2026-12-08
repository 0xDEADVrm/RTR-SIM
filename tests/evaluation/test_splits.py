import pandas as pd
import pytest

from rtr_sim.evaluation.splits import cross_seed_split, cross_scenario_split, temporal_event_split


def test_cross_seed_requires_disjoint_complete_seed_partition():
    m = cross_seed_split(range(1, 9), [1, 2, 3, 4], [5, 6], [7, 8])
    assert m.protocol == "EP-S"
    assert m.train["seeds"] == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        cross_seed_split(range(1, 9), [1, 2], [2, 3], [4, 5, 6, 7, 8])


def _dataset_for_splits():
    class DS: pass
    ds = DS()
    # 12 event blocks, 3 of each positive class, plus normal rows.
    times, ids, classes = [], [], []
    events = []
    for i, cls in enumerate(["simulated_malicious", "anomalous_benign", "reporter_integrity"] * 4):
        eid = f"e{i}"
        start = i * 100
        events.append({"event_id": eid, "scenario": f"scenario_{i}"})
        for j in range(4):
            times.append(start + j * 5); ids.append(eid); classes.append(cls)
    for i in range(100):
        times.append(i * 10 + 2); ids.append(None); classes.append("normal")
    order = sorted(range(len(times)), key=lambda i: times[i])
    ds.observations = pd.DataFrame({"timestamp": pd.to_datetime(["2027-01-01T00:00:00Z"] * len(times)) + pd.to_timedelta([times[i] for i in order], unit="s")})
    ds.labels = pd.DataFrame({"event_id": [ids[i] for i in order], "label_class": [classes[i] for i in order]})
    ds.events = pd.DataFrame(events)
    return ds


def test_cross_scenario_refuses_within_run_split():
    with pytest.raises(ValueError, match="within-run"):
        cross_scenario_split(_dataset_for_splits(), held_out_scenarios=["evasive_clone"])


def test_temporal_event_split_has_disjoint_rows_and_manifest():
    ds = _dataset_for_splits()
    m = temporal_event_split(ds, embargo_s=2, require_coverage=False)
    parts = [set(m.to_dict()[k]["row_indices"]) for k in ("train", "val", "test")]
    assert not parts[0] & parts[1]
    assert not parts[0] & parts[2]
    assert not parts[1] & parts[2]
    assert m.protocol == "EP-T"
    assert m.excluded_rows >= 0
