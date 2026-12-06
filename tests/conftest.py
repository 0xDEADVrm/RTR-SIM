import pytest

from rtr_sim.config import SimConfig
from rtr_sim.generator import generate


def small_cfg(seed=2027, **kw):
    base = dict(seed=seed, n_sites=30, n_devices=80, duration_s=1800, interval_s=10, city_radius_m=1300)
    base.update(kw)
    return SimConfig(**base)


@pytest.fixture(scope="session")
def ds():
    return generate(small_cfg())
