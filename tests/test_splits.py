import pytest

from rtr_sim.splits import device_holdout, make_seed_splits


def test_seed_splits_disjoint_and_reproducible():
    assert make_seed_splits([1, 2], [3], [4]) == make_seed_splits([2, 1], [3], [4])
    with pytest.raises(ValueError):
        make_seed_splits([1, 2], [2], [3])


def test_device_holdout_reproducible(ds):
    ids = ds.devices_truth.device_id.tolist()
    a, b = device_holdout(ids, 0.2, 7), device_holdout(ids, 0.2, 7)
    assert a == b and not set(a["seen"]) & set(a["heldout"])
    assert len(a["heldout"]) == round(len(ids) * 0.2)
