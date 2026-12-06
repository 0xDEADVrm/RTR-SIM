from rtr_sim.generator import generate
from tests.conftest import small_cfg


def test_same_seed_same_dataset():
    a, b = generate(small_cfg()), generate(small_cfg())
    assert a.content_hash() == b.content_hash()
    assert a.observations.equals(b.observations)


def test_different_seed_differs():
    assert generate(small_cfg(seed=1)).content_hash() != generate(small_cfg(seed=2)).content_hash()


def test_config_hash_stable():
    assert small_cfg().config_hash() == small_cfg().config_hash()
