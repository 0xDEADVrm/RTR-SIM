import numpy as np

from rtr_sim.config import SimConfig
from rtr_sim.generator import _streams
from rtr_sim.network import LTE, build_legit_network


def _net():
    cfg = SimConfig(n_sites=40, n_devices=20, duration_s=600)
    net = build_legit_network(cfg, _streams(5)["city"])
    net.finalize()
    return cfg, net


def test_multiband_layers_and_sectors():
    _, net = _net()
    assert len(set(net.channel[net.lte_cols])) >= 3
    assert {"macro", "micro"} <= set(net.site_type)
    for sid in range(40):
        cells = [r for r in net.rows if r["site_id"] == sid and r["rat"] == LTE]
        assert len(cells) % 3 == 0 and {r["sector"] for r in cells} == {0, 1, 2}


def test_cell_identity_rules():
    _, net = _net()
    lte = [r for r in net.rows if r["rat"] == LTE]
    ids = [r["cell_id"] for r in lte]
    assert len(ids) == len(set(ids)) and all(0 <= i < 2 ** 28 for i in ids)
    assert all(0 <= r["phys_id"] < 504 for r in lte)
    seen = {}
    for r in lte:   # no identical PCI on the same carrier within 300 m
        for q in seen.get(r["channel"], []):
            if q["phys_id"] == r["phys_id"] and q["site_id"] != r["site_id"]:
                assert np.hypot(q["x"] - r["x"], q["y"] - r["y"]) > 300
        seen.setdefault(r["channel"], []).append(r)


def test_neighbour_relations():
    cfg, net = _net()
    assert (net.rel.sum(1)[net.lte_cols] >= 8).all()
    i, j = np.nonzero(net.rel)
    assert (net.rat[i] == net.rat[j]).all() and not net.rel.diagonal().any()


def test_events_alter_network_consistently(ds):
    c = ds.cells_truth
    assert c[c.is_rogue].shape[0] == 4
    rep = c[c.role == "legit_replacement"]
    assert (rep.listed_from_s >= rep.t_on_s).all() and (rep.listed_from_s > 0).all()     # ANR delay
    new = c[c.role == "new_site"]
    assert len(new) > 0 and (new.listed_from_s > new.t_on_s).all()
    rel = ds.relations
    rogue_rows = set(c.index[c.is_rogue])
    assert not (set(rel.from_row) | set(rel.to_row)) & rogue_rows                       # rogues never in planned lists


def test_band_frequencies_consistent(ds):
    c = ds.cells_truth[ds.cells_truth.technology == "LTE"]
    assert set(c.freq_mhz.round(1)) <= {780.5, 1850.0, 2140.0, 2650.0}
