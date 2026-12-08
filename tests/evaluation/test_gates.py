import numpy as np
import pandas as pd

from rtr_sim.evaluation.gates import run_evaluation_gates


def test_gates_flag_planted_constant_and_time_proxy():
    n = 600
    labels = pd.DataFrame({"label_class": ["normal"] * 300 + ["simulated_malicious"] * 100 +
                           ["anomalous_benign"] * 100 + ["reporter_integrity"] * 100})
    # Deliberately make each class present in all partitions.
    train_ix, val_ix, test_ix = [], [], []
    for cls in labels.label_class.unique():
        cls_ix = np.flatnonzero(labels.label_class.to_numpy() == cls)
        train_ix.extend(cls_ix[:60]); val_ix.extend(cls_ix[60:80]); test_ix.extend(cls_ix[80:])
    manifest = {"train": {"row_indices": sorted(train_ix)},
                "val": {"row_indices": sorted(val_ix)},
                "test": {"row_indices": sorted(test_ix)}}
    # Plant a label-correlated constant feature and absolute-time shortcut.
    positive = labels.label_class.ne("normal").astype(int)
    features = pd.DataFrame({"planted_constant": positive * 200, "noise": np.random.default_rng(1).normal(size=n)})
    times = pd.to_datetime("2027-01-01T00:00:00Z") + pd.to_timedelta(positive * 1000 + np.arange(n), unit="s")
    results = run_evaluation_gates(manifest=manifest, labels=labels, features=features, timestamps=times,
                                   device_ids=[f"d{i%20}" for i in range(n)], cell_ids=[f"c{i%30}" for i in range(n)])
    by_name = {r.gate: r for r in results}
    assert by_name["S6_constant_value_scan"].status == "fail"
    assert by_name["S4_absolute_time_proxy"].status in {"warn", "fail"}
    assert by_name["S8_causality"].status == "warn"
    assert by_name["S9_fit_on_train_only"].status == "warn"


def test_ground_truth_column_is_rejected_from_feature_matrix():
    labels = pd.DataFrame({"label_class": ["normal"] * 60 + ["simulated_malicious"] * 60})
    ix = np.arange(120)
    manifest = {"train": {"row_indices": ix[:60].tolist()},
                "val": {"row_indices": ix[60:90].tolist()},
                "test": {"row_indices": ix[90:].tolist()}}
    features = pd.DataFrame({"event_id": ["e"] * 120, "rsrp_dbm": np.linspace(-110, -70, 120)})
    out = run_evaluation_gates(manifest=manifest, labels=labels, features=features,
                               forbidden_features={"event_id"})
    s6 = next(x for x in out if x.gate == "S6_forbidden_feature_columns")
    assert s6.status == "fail"


def test_split_overlap_and_failed_mutation_gates_are_reported():
    labels = pd.DataFrame({"label_class": ["normal"] * 40 + ["simulated_malicious"] * 40})
    manifest = {"train": {"row_indices": list(range(50)), "event_ids": ["shared"]},
                "val": {"row_indices": list(range(40, 60)), "event_ids": ["shared"]},
                "test": {"row_indices": list(range(60, 80)), "event_ids": ["test"]}}
    out = run_evaluation_gates(manifest=manifest, labels=labels,
                               causality_checks={"future_invariance": False},
                               fit_invariance_checks={"test_mutation_invariance": False})
    by_name = {x.gate: x for x in out}
    assert by_name["S1_split_disjointness"].status == "fail"
    assert by_name["S8_causality"].status == "fail"
    assert by_name["S9_fit_on_train_only"].status == "fail"
