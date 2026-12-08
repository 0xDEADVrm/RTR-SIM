"""Independent numerical tests for rtr_sim.uma (3GPP TR 38.901 UMa).

Three independent evidence sources:
  1. tests/reference/uma_38901_reference.json - literals from a separate 60-digit decimal transcription of the
     spec equations (generator: tests/reference/make_uma_reference.py; never recomputed here).
  2. Third-party worked example (thesis, Telkom Univ. Purwokerto): d'BP = 368 m at 2.3 GHz and
     PL2 = 103.565 dB at d3D = 729.95 m (hBS 25 m, hUT 1.5 m, hE 1 m). Numerical cross-check only, not authoritative.
  3. Analytic invariants implied by the equations (continuity at d'BP, exact 22/40 dB/decade slopes, 20 log10 fc).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from rtr_sim import uma

REF = json.loads((Path(__file__).parent / "reference" / "uma_38901_reference.json").read_text())
ATOL = 2e-6    # dB; reference literals are rounded to 1e-9


# ------------------------------------------------------------------ 1. stored reference literals
@pytest.mark.parametrize("c", REF["cases"], ids=lambda c: f"f{c['f_mhz']}-hut{c['h_ut']}-d{c['d2d_m']}")
def test_against_independent_reference(c):
    d, f, hb, hu = c["d2d_m"], c["f_mhz"], c["h_bs"], c["h_ut"]
    assert uma.breakpoint_m(f, hb, hu) == pytest.approx(c["bp_m"], abs=1e-6)
    assert uma.los_pathloss_db(d, f, hb, hu) == pytest.approx(c["los_db"], abs=ATOL)
    assert uma.nlos_pathloss_db(d, f, hb, hu) == pytest.approx(c["nlos_db"], abs=ATOL)
    assert uma.los_probability(d, hu) == pytest.approx(c["p_los"], abs=1e-10)
    assert uma.expected_pathloss_db(d, f, hb, hu) == pytest.approx(c["expected_db"], abs=ATOL)


@pytest.mark.parametrize("c", REF["plos_only"], ids=lambda c: f"hut{c['h_ut']}-d{c['d2d_m']}")
def test_los_probability_reference_including_tall_ut(c):
    assert uma.los_probability(c["d2d_m"], c["h_ut"]) == pytest.approx(c["p_los"], abs=1e-10)


# ------------------------------------------------------------------ 2. third-party worked example
def test_third_party_breakpoints():
    assert uma.breakpoint_m(2300.0, 25.0, 1.5) == pytest.approx(368.0, abs=1e-9)
    assert uma.breakpoint_m(3500.0, 25.0, 1.5) == pytest.approx(560.0, abs=1e-9)
    assert uma.effective_heights_m(25.0, 1.5) == (24.0, 0.5)


def test_third_party_pl2_value():
    d2d = np.sqrt(729.95 ** 2 - 23.5 ** 2)          # the thesis gives d3D; convert to the 2-D distance
    assert d2d > uma.breakpoint_m(2300.0, 25.0, 1.5)  # i.e. the PL2 region
    assert uma.los_pathloss_db(d2d, 2300.0, 25.0, 1.5) == pytest.approx(103.565, abs=5e-3)


# ------------------------------------------------------------------ 3. analytic invariants
@pytest.mark.parametrize("f", [780.5, 1850.0, 2650.0])
def test_los_continuous_at_breakpoint(f):
    bp = float(uma.breakpoint_m(f, 25.0, 1.5))
    lo = uma.los_pathloss_db(bp - 1e-6, f, 25.0, 1.5)
    hi = uma.los_pathloss_db(bp + 1e-6, f, 25.0, 1.5)
    assert abs(float(hi - lo)) < 1e-5


def test_slopes_are_22_below_and_40_above_breakpoint_in_log_d3d():
    f, hb, hu = 2650.0, 25.0, 1.5            # d'BP = 424 m
    d3 = lambda d: np.sqrt(d ** 2 + (hb - hu) ** 2)
    below = (uma.los_pathloss_db(200.0, f, hb, hu) - uma.los_pathloss_db(20.0, f, hb, hu)) / np.log10(d3(200.0) / d3(20.0))
    above = (uma.los_pathloss_db(4000.0, f, hb, hu) - uma.los_pathloss_db(1000.0, f, hb, hu)) / np.log10(d3(4000.0) / d3(1000.0))
    assert float(below) == pytest.approx(22.0, abs=1e-9)
    assert float(above) == pytest.approx(40.0, abs=1e-9)


def test_frequency_dependence_is_20log10_fc():
    # LOS below both breakpoints (50 m < 125 m at 780.5 MHz) and NLOS' region (1000 m)
    los = uma.los_pathloss_db(50.0, 1850.0, 25.0, 1.5) - uma.los_pathloss_db(50.0, 780.5, 25.0, 1.5)
    assert float(los) == pytest.approx(20 * np.log10(1850.0 / 780.5), abs=1e-9)
    n = uma.nlos_pathloss_db(1000.0, 2650.0, 25.0, 1.5) - uma.nlos_pathloss_db(1000.0, 780.5, 25.0, 1.5)
    assert float(n) == pytest.approx(20 * np.log10(2650.0 / 780.5), abs=1e-9)


def test_breakpoint_scaling():
    b = uma.breakpoint_m
    assert float(b(2000.0, 25.0, 1.5) / b(1000.0, 25.0, 1.5)) == pytest.approx(2.0)
    assert float(b(1000.0, 49.0, 1.5) / b(1000.0, 25.0, 1.5)) == pytest.approx(48.0 / 24.0)
    assert float(b(1000.0, 25.0, 2.5) / b(1000.0, 25.0, 1.5)) == pytest.approx(1.5 / 0.5)


def test_nlos_never_below_los_and_distance_monotonic():
    d = np.geomspace(10, 5000, 600)
    for f in (780.5, 1850.0, 2650.0):
        los, nlos = uma.los_pathloss_db(d, f, 25.0, 1.5), uma.nlos_pathloss_db(d, f, 25.0, 1.5)
        assert np.all(nlos >= los - 1e-12)
        assert np.all(np.diff(los) > 0) and np.all(np.diff(nlos) > 0)
    for hut in (1.5, 10.0, 13.0):
        assert np.all(np.diff(uma.los_probability(d, hut)) <= 1e-15)


def test_los_probability_edges():
    assert float(uma.los_probability(10.0, 1.5)) == 1.0 and float(uma.los_probability(18.0, 1.5)) == 1.0
    assert float(uma.los_probability(18.0 + 1e-9, 1.5)) == pytest.approx(1.0, abs=1e-8)   # continuous at 18 m
    p = uma.los_probability(np.geomspace(10, 5000, 300), 1.5)
    assert np.all((p > 0) & (p <= 1))
    # hUT > 13 m raises LOS probability at mid distances (C' term)
    assert float(uma.los_probability(200.0, 20.0)) > float(uma.los_probability(200.0, 10.0))


# ------------------------------------------------------------------ boundaries, stability, rejection
def test_boundaries_and_clamping():
    for d in (10.0, 5000.0):
        assert np.isfinite(uma.expected_pathloss_db(d, 1850.0, 25.0, 1.5))
    for d in (0.0, 1e-12, 3.0, 9.999):          # below 10 m is clamped (documented)
        assert float(uma.expected_pathloss_db(d, 1850.0, 25.0, 1.5)) == float(uma.expected_pathloss_db(10.0, 1850.0, 25.0, 1.5))
    assert np.isfinite(uma.expected_pathloss_db(1e7, 1850.0, 25.0, 1.5))      # computed, outside validity range


def test_bad_inputs_rejected():
    for bad in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            uma.los_pathloss_db(bad, 1850.0, 25.0, 1.5)
    with pytest.raises(ValueError):
        uma.los_probability(np.array([10.0, np.nan]), 1.5)
    with pytest.raises(NotImplementedError):
        uma.los_pathloss_db(100.0, 1850.0, 25.0, 15.0)        # stochastic hE branch not implemented
    with pytest.raises(ValueError):
        uma.los_pathloss_db(100.0, 1850.0, 25.0, 1.0)         # h'UT = 0
    with pytest.raises(ValueError):
        uma.los_probability(100.0, 24.0)


def test_shapes_dtypes_and_broadcasting():
    d = np.random.default_rng(0).uniform(10, 3000, (7, 5))
    f = np.array([[780.5, 1850.0, 2140.0, 2650.0, 935.0]])
    out = uma.expected_pathloss_db(d, f, 25.0, 1.5)
    assert out.shape == (7, 5) and out.dtype == np.float64 and np.all(np.isfinite(out))
    out32 = uma.expected_pathloss_db(d.astype(np.float32), f.astype(np.float32), 25.0, 1.5)
    assert out32.dtype == np.float64 and np.max(np.abs(out32 - out)) < 1e-3
    assert uma.los_pathloss_db(100.0, 1850.0, 25.0, 1.5).shape == ()
