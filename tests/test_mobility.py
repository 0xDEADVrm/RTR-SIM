import numpy as np

from rtr_sim.config import SimConfig
from rtr_sim.fleet import Fleet
from rtr_sim.mobility import road_route


def _fleet():
    cfg = SimConfig(n_devices=200, duration_s=600)
    return cfg, Fleet(cfg, np.random.default_rng(1), np.random.default_rng(2))


def test_vehicles_stay_on_road_grid_and_inside_city():
    cfg, f = _fleet()
    S, rng = cfg.mobility.road_spacing_m, np.random.default_rng(3)
    veh = f.mclass == 2
    for _ in range(120):
        f.step(10.0, rng)
        on = (np.abs(f.pos[veh, 0] / S - np.round(f.pos[veh, 0] / S)) < 1e-6) | \
             (np.abs(f.pos[veh, 1] / S - np.round(f.pos[veh, 1] / S)) < 1e-6)
        assert on.all()
        assert (np.hypot(*f.pos.T) < cfg.city_radius_m * 1.1).all()


def test_stationary_do_not_move_and_speeds_bounded():
    cfg, f = _fleet()
    rng, p0 = np.random.default_rng(3), f.pos.copy()
    for _ in range(50):
        prev = f.pos.copy()
        f.step(10.0, rng)
        step = np.hypot(*(f.pos - prev).T)
        assert step[f.mclass == 1].max() <= 1.6 * 10.0 + 1e-6
        assert step[f.mclass == 2].max() <= 14.0 * 10.0 + 1e-6
    assert np.allclose(f.pos[f.mclass == 0], p0[f.mclass == 0])


def test_pedestrians_pause_and_enter_buildings():
    cfg, f = _fleet()
    rng, seen = np.random.default_rng(3), np.zeros(f.n, bool)
    for _ in range(100):
        f.step(10.0, rng)
        seen |= f.engine.paused
    assert seen[f.mclass == 1].mean() > 0.5 and not seen[f.mclass != 1].any()
    assert (f.engine.extra_loss()[f.engine.paused] > 0).all()


def test_road_route_follows_grid_with_speed_limit():
    t, x, y = road_route(np.random.default_rng(0), 300.0, 1500.0, 9.0, 800)
    assert len(t) == 801
    assert (((np.abs(x % 300) < 1e-6) | (np.abs(x % 300 - 300) < 1e-6)) | ((np.abs(y % 300) < 1e-6) | (np.abs(y % 300 - 300) < 1e-6))).all()
    assert np.hypot(np.diff(x), np.diff(y)).max() <= 9.0 + 1e-6


def test_handover_rates_scale_with_mobility(ds):
    o = ds.observations.sort_values(["device_id", "timestamp"])
    dev = ds.devices_truth.set_index("device_id")
    o = o[~o.device_id.map(dev.is_sybil)]
    ch = o.groupby("device_id").cell_id.apply(lambda s: (s != s.shift()).sum() - 1)
    med = ch.groupby(dev.mobility).median()
    assert med["stationary"] < med["pedestrian"] < med["vehicle"]
