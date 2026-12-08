"""RTR-AI 0.3: emitter localization, distance-conditioned signal, duplicate_identity, overshadow, multi-hop downgrade,
UMTS mapping and cell-database positions. All causal; none of these reads labels."""
import math
import warnings

import numpy as np
import pytest

from rtr_ai import detectors as D
from rtr_ai.engine import Engine, EngineConfig, report_from_live
from rtr_ai.geo import fit_emitter, from_xy, ta_range, ta_unit_m, to_xy
from rtr_ai.state import CellProfile, DeviceState, Report

warnings.filterwarnings("ignore")
LAT0, LON0 = 13.0, 80.0


def rep(t, dev="d1", tech="LTE", cell=1001, pci=10, earfcn=1650, tac=7, rsrp=-95.0, rsrq=-11.0, snr=10.0,
        lat=LAT0, lon=LON0, acc=10.0, **kw):
    return Report(key=f"{dev}-{t}", t=float(t), device=dev, source="android_ue", technology=tech, mcc="404", mnc="45",
                  cell_id=cell, pci=pci, earfcn=earfcn, tac=tac, rsrp=rsrp, rsrq=rsrq, snr=snr, lat=lat, lon=lon, acc=acc,
                  **kw)


def at(x, y):
    return from_xy(x, y, LAT0, LON0)


# ------------------------------------------------------------------------------------------- emitter localization
def test_ta_units():
    assert ta_unit_m("LTE") == pytest.approx(78.12)
    assert ta_unit_m("NR", 30) == pytest.approx(39.06) and ta_unit_m("NR", 15) == pytest.approx(78.12)
    assert ta_unit_m("GSM") == pytest.approx(553.5) and ta_unit_m("UMTS") is None
    r, sd = ta_range("LTE", 4)
    assert r == pytest.approx(4.5 * 78.12) and sd > 22.0
    assert ta_range("LTE", None) is None


@pytest.mark.parametrize("use_ta", [False, True])
def test_gauss_newton_converges_to_the_transmitter(use_ta):
    rng = np.random.default_rng(3)
    errs = []
    for _ in range(25):
        tx, ty, p0, n = *rng.uniform(-400, 400, 2), rng.uniform(15, 35), rng.uniform(3.0, 4.0)
        x, y = rng.uniform(-1200, 1200, 150), rng.uniform(-1200, 1200, 150)
        d = np.maximum(np.hypot(x - tx, y - ty), 30)
        rsrp = p0 - 10 * n * np.log10(d) + rng.normal(0, 6, 150)
        rg = sd = None
        if use_ta:
            ta = np.floor(d / 78.12)
            keep = rng.random(150) < 0.3
            rg = np.where(keep, (ta + 0.5) * 78.12, np.nan)
            sd = np.where(keep, ta_range("LTE", 0)[1], np.nan)
        f = fit_emitter(x, y, rsrp, rng=rg, rng_sd=sd)
        errs.append(math.hypot(f.x - tx, f.y - ty))
        assert 1.6 <= f.n <= 5.5 and f.sigma_db == pytest.approx(6, abs=1.5)
    assert np.median(errs) < (15 if use_ta else 60)
    assert f.n_ta > 0 if use_ta else f.n_ta == 0


def test_degenerate_geometry_gives_no_fit_and_offset_ratio_flags_drift():
    assert fit_emitter(np.zeros(20), np.zeros(20), np.full(20, -80.0)) is None          # one spot: unidentifiable
    assert fit_emitter([0, 100], [0, 100], [-80, -90]) is None                          # too few points
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-500, 500, 80), rng.uniform(-500, 500, 80)
    good = fit_emitter(x, y, 20 - 35 * np.log10(np.maximum(np.hypot(x, y), 30)) + rng.normal(0, 4, 80))
    assert good.publishable and good.offset_ratio < 1.0


def test_signal_residual_is_distance_conditioned():
    """A phone under a legitimate tower is very strong but expected there; the same RSRP far away is not."""
    p = CellProfile(0.0, (LAT0, LON0))
    rng = np.random.default_rng(2)
    for k in range(120):
        x, y = rng.uniform(-800, 800, 2)
        lat, lon = at(x, y)
        p.add_fit_point(rep(k, dev=f"d{k % 6}", lat=lat, lon=lon,
                            rsrp=float(np.clip(20 - 35 * math.log10(max(math.hypot(x, y), 30)) + rng.normal(0, 4), -140, -44))))
    assert p.good_fit is not None
    near = D.signal(rep(500, rsrp=-50.0, lat=at(20, 10)[0], lon=at(20, 10)[1]), p)
    far = D.signal(rep(501, rsrp=-50.0, lat=at(700, 0)[0], lon=at(700, 0)[1]), p)
    assert near.score == 0 and far.score > 0.3 and "estimated transmitter" in far.reason


# -------------------------------------------------------------------------------------------- duplicate identity
def _obs(t, dev, pci=10, ch=1650, tac=7, lat=LAT0, lon=LON0, trusted=True, observer="ue", resid=None):
    return {"t": t, "device": dev, "observer": observer, "trusted": trusted, "lat": lat, "lon": lon, "pci": pci,
            "ch": ch, "tac": tac, "resid": resid}


def test_duplicate_identity_rules():
    r = rep(100, dev="ue1", pci=10)
    near = at(300, 0)
    assert not D.duplicate_identity(r, None, None).available
    scan = [_obs(95, "SCANNER-1", pci=220, lat=near[0], lon=near[1], observer="external_scanner")]
    a = D.duplicate_identity(r, scan, None)
    assert a.score == pytest.approx(0.9) and "licensed scanner" in a.reason and "two transmitters" in a.reason
    assert D.duplicate_identity(r, [{**scan[0], "trusted": False}], None).available is False    # untrusted: ignored
    assert D.duplicate_identity(r, [{**scan[0], "device": "ue1"}], None).available is False      # same device: ignored
    assert D.duplicate_identity(r, [{**scan[0], "t": 60}], None).available is False              # older than 30 s
    far = at(3000, 0)
    assert D.duplicate_identity(r, [{**scan[0], "lat": far[0], "lon": far[1]}], None).score == 0  # beyond 1 km
    # phone vs phone needs corroboration: ONE phone with another TAC is a faulty or fabricated report
    assert D.duplicate_identity(r, [_obs(95, "ue2", tac=99, lat=near[0], lon=near[1])], None).score == 0
    two = [_obs(95, "ue2", tac=99, lat=near[0], lon=near[1]), _obs(96, "ue3", tac=99, lat=near[0], lon=near[1]),
           _obs(97, "ue4", tac=r.tac, lat=near[0], lon=near[1])]
    b = D.duplicate_identity(r, two, None)
    assert b.score == pytest.approx(0.85) and "TAC 99" in b.reason
    # rule C (residual split) is OFF by default: sector main/side lobes produce two residual groups on legit cells
    split = [_obs(95, f"u{k}", resid=v, lat=at(20 * k, 0)[0], lon=at(20 * k, 0)[1])
             for k, v in enumerate([25, 26, 24, 27, 0, 1, -1])]
    assert D.duplicate_identity(rep(100, dev="u9"), split, -1.0).score == 0
    on = D.duplicate_identity(rep(100, dev="u9"), split, -1.0, rule_c=True)
    assert on.score == pytest.approx(0.85) and "two groups" in on.reason


def test_duplicate_identity_ignores_a_framing_burst():
    """v0.3.1 regression: a Sybil burst reports a LEGITIMATE cell's identity with random PCIs, from new, still-trusted
    devices. Single uncorroborated PCIs, or three or more PCIs for one identity, are not 'two transmitters'."""
    r = rep(100, dev="syb0", pci=317)
    near = at(200, 0)
    legit = [_obs(95 + k, f"ue{k}", pci=10, lat=near[0], lon=near[1]) for k in range(3)]
    assert D.duplicate_identity(r, legit, None).score == 0                                  # one fabricated PCI
    burst = legit + [_obs(98, f"syb{k}", pci=p, lat=near[0], lon=near[1]) for k, p in ((1, 268), (2, 12))]
    out = D.duplicate_identity(r, burst, None)
    assert not out.available and "incoherent" in out.reason                                 # 4 PCIs: incoherent
    clone = legit + [_obs(98, "ue9", pci=317, lat=near[0], lon=near[1])]                    # a corroborated clone
    assert D.duplicate_identity(r, clone, None).score == pytest.approx(0.9)


def test_scanner_and_ue_overlap_through_the_engine():
    """Overlapping captures: phones report cell 1001 with PCI 10; a licensed scanner 300 m away reports the same global
    cell id with PCI 220 within 30 s. The scanner's row carries duplicate-identity evidence, and so does the next
    phone report (the scanner is a trusted observer)."""
    e = Engine(EngineConfig(ml_enabled=False))
    for k in range(10):
        e.process(rep(k * 3, dev=f"ue{k % 3}", rsrp=-90 - k % 3))
    lat, lon = at(300, 0)
    s = e.process(rep(31, dev="SCANNER-1", pci=220, lat=lat, lon=lon, observer_type="external_scanner"))
    assert s.evidence["duplicate_identity"].score >= 0.85
    u = e.process(rep(33, dev="ue1", rsrp=-91))
    assert u.evidence["duplicate_identity"].score >= 0.85 and "licensed scanner" in u.evidence["duplicate_identity"].reason
    assert any("duplicate_identity" in x for x in u.top_reasons(5))


# ----------------------------------------------------------------------------------------------------- overshadow
def test_overshadow_needs_three_devices_and_strong_rsrp():
    p = CellProfile(0.0, (LAT0, LON0))
    for k in range(40):
        p.add_quality(rep(k, rsrp=-82.0, snr=15.0 + (k % 3), rsrq=-9.0))
    collapsed = rep(100, dev="a", rsrp=-82.0, snr=2.0, rsrq=-9.0)
    one = D.overshadow(collapsed, p, None)
    assert one.score == 0 and one.flag and "needs 3" in one.reason
    p.collapses.extend([(90.0, "b"), (95.0, "c")])
    three = D.overshadow(collapsed, p, None)
    assert three.score == pytest.approx(0.5) and "co-channel interference" in three.reason
    assert D.overshadow(collapsed, p, -8.0).score == 0          # RSRP weak for the distance: not this pattern
    assert D.overshadow(rep(100, rsrp=-82.0, snr=14.0), p, None).score == 0
    assert not D.overshadow(rep(100, rsrp=-60.0, snr=2.0), p, None).available   # no baseline at this level


# ------------------------------------------------------------------------------------------- multi-hop downgrade
def test_multi_hop_downgrade_chain():
    others = {"a": "LTE", "b": "NR", "c": "LTE"}
    dev = DeviceState(last_tech="UMTS", last_t=290.0)
    dev.rat_hist.extend([(0.0, "NR"), (150.0, "LTE"), (250.0, "UMTS")])
    chain = D.downgrade(rep(300, tech="GSM", rsrp=-65, pci=None, earfcn=None), dev, others)
    assert "NR -> LTE -> UMTS -> GSM" in chain.reason and chain.score == pytest.approx(1.0)
    single = DeviceState(last_tech="LTE", last_t=290.0)
    single.rat_hist.extend([(0.0, "LTE")])
    one = D.downgrade(rep(300, tech="GSM", rsrp=-80, pci=None, earfcn=None), single, {})
    hop3 = D.downgrade(rep(300, tech="GSM", rsrp=-80, pci=None, earfcn=None), dev, {})
    assert one.score == pytest.approx(0.5) and hop3.score == pytest.approx(0.7)         # 2 extra hops: +0.2
    umts = D.downgrade(rep(300, tech="UMTS", rsrp=-60, pci=None), single, others)
    assert umts.score > 0.5 and "3G" in umts.reason
    stale = DeviceState(last_tech="UMTS", last_t=290.0)
    stale.rat_hist.extend([(0.0, "LTE"), (250.0, "UMTS")])                               # UMTS -> GSM, LTE too old?
    assert "LTE -> UMTS -> GSM" in D.downgrade(rep(300, tech="GSM", pci=None, earfcn=None), stale, {}).reason
    assert D.downgrade(rep(300), dev, others).score == 0                                 # LTE report: nothing


def test_engine_records_rat_changes():
    e = Engine(EngineConfig(ml_enabled=False))
    for t, tech in ((0, "NR"), (10, "NR"), (20, "LTE"), (30, "UMTS"), (40, "GSM")):
        a = e.process(rep(t, tech=tech, pci=None if tech in ("GSM", "UMTS") else 10, cell=100 + t))
    assert [x[1] for x in e.devs["d1"].rat_hist] == ["NR", "LTE", "UMTS", "GSM"]
    assert "NR -> LTE -> UMTS -> GSM" in a.evidence["downgrade"].reason


# --------------------------------------------------------------------------------------- UMTS and coarse positions
def test_umts_live_row_maps_psc_uarfcn_rscp():
    row = {"record_key": 1, "timestamp_utc": "2026-12-01T10:00:00Z", "device_id": "ue", "technology": "UMTS",
           "mcc": "404", "mnc": "45", "cell_id": 26843545, "lac": 1234, "psc": 301, "uarfcn": 10700, "rscp_dbm": -85.0,
           "ecno_db": -9.0, "latitude": 13.0, "longitude": 80.0, "accuracy_m": 8.0, "observer_type": "ue"}
    r = report_from_live(row)
    assert (r.pci, r.earfcn, r.tac, r.rsrp, r.rsrq, r.observer_type) == (301, 10700, 1234, -85.0, -9.0, "ue")


def test_cell_database_positions_are_never_used():
    r = rep(0, loc_source="cell_database", acc=300.0)
    assert not r.located
    e = Engine(EngineConfig(ml_enabled=False))
    for k in range(60):
        e.process(rep(k * 10, dev=f"d{k % 4}", loc_source="cell_database", acc=300.0, rsrp=-90 - k % 5))
    p = e.cells[r.cell]
    assert len(p.fit_pts) == 0 and len(p.recent) == 0 and p.cx.n == 0 and not e.areas
    assert not D.mobility(r, p).available
