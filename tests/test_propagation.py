import numpy as np
import pytest

from rtr_sim.config import PropagationConfig
from rtr_sim.propagation import ShadowField, lte_quality, pathloss_db


@pytest.mark.parametrize("model", ["free_space", "okumura_hata", "uma_3gpp"])
def test_pathloss_increases_with_distance(model):
    p = PropagationConfig(model=model)
    d = np.array([[50.0, 100.0, 300.0, 800.0, 1500.0]])
    pl = pathloss_db(d, np.full((1, 5), 1850.0), p)[0]
    assert np.all(np.diff(pl) > 0)


@pytest.mark.parametrize("model", ["free_space", "uma_3gpp"])
def test_pathloss_increases_with_frequency(model):
    p = PropagationConfig(model=model)
    d = np.full((1, 2), 500.0)
    lo, hi = pathloss_db(d, np.array([[780.0, 2650.0]]), p)[0]
    assert hi > lo


def test_urban_model_exceeds_free_space():
    d, f = np.array([[500.0]]), np.array([[1850.0]])
    assert pathloss_db(d, f, PropagationConfig(model="uma_3gpp"))[0, 0] > pathloss_db(d, f, PropagationConfig(model="free_space"))[0, 0] + 15


def test_shadow_field_unit_variance_and_spatial_correlation():
    rng = np.random.default_rng(0)
    sf = ShadowField(rng, 400, 120.0, 350.0)
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [300.0, 0.0]])
    f = sf(xy)                       # (3, 400) across 400 independent cells
    assert abs(f.std() - 1.0) < 0.12
    c_near = np.corrcoef(f[0], f[1])[0, 1]
    c_far = np.corrcoef(f[0], f[2])[0, 1]
    assert c_near > 0.8 and c_near > c_far + 0.3


def test_lte_quality_ranges_and_interference_effect():
    rx = np.array([[-80.0, -250.0, -250.0], [-80.0, -85.0, -250.0]])
    rsrq, sinr = lte_quality(rx, np.array([0.6, 0.6, 0.6]), np.array([0, 0, 1]), np.array([0, 0]))
    assert np.all((rsrq >= -19.5) & (rsrq <= -3)) and np.all((sinr >= -20) & (sinr <= 30))
    assert rsrq[1] < rsrq[0] and sinr[1] < sinr[0]      # co-channel neighbour degrades quality


def test_fading_models(ds):
    from rtr_sim.config import SimConfig
    from rtr_sim.generator import _streams
    from rtr_sim.network import build_legit_network
    from rtr_sim.propagation import Propagation
    cfg = SimConfig(n_sites=10, n_devices=40, duration_s=600)
    net = build_legit_network(cfg, _streams(1)["city"]); net.finalize()
    res = {}
    for kind in ("none", "rayleigh", "rician"):
        c = cfg.model_copy(update={"propagation": PropagationConfig(fading=kind)})
        pr = Propagation(c, net, 40, np.random.default_rng(1), np.random.default_rng(2))
        res[kind] = np.concatenate([pr.fading_db(np.zeros(40)).ravel() for _ in range(5)])
    assert np.all(res["none"] == 0)
    assert res["rayleigh"].std() > res["rician"].std() > 0
    pr = Propagation(cfg, net, 40, np.random.default_rng(1), np.random.default_rng(2))
    a, b = pr.fading_db(np.zeros(40)), pr.fading_db(np.zeros(40))
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.5       # stationary devices: temporally correlated fading
    pr2 = Propagation(cfg, net, 40, np.random.default_rng(1), np.random.default_rng(2))
    a, b = pr2.fading_db(np.full(40, 14.0)), pr2.fading_db(np.full(40, 14.0))
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.3   # fast movers: decorrelated
