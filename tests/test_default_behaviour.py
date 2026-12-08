"""Default behaviour must be unchanged by v0.3 work (backward-compatibility contract)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from rtr_sim import uma
from rtr_sim.config import PropagationConfig, SimConfig
from rtr_sim.generator import generate
from rtr_sim.propagation import pathloss_db
from tests.conftest import small_cfg
from tests.legacy_reference import pathloss_db as legacy_pathloss_db

# Hashes of v0.2.0 configs (pure JSON/pydantic => platform independent).
PINNED_CONFIG_HASHES = {"default": "2c52f1be2bb50081", "small": "3a0f903c0a803fc3", "stress_3600": "de0661b085d74260"}


def test_config_hashes_unchanged_from_v02():
    assert SimConfig().config_hash() == PINNED_CONFIG_HASHES["default"]
    assert small_cfg().config_hash() == PINNED_CONFIG_HASHES["small"]
    assert SimConfig(preset="stress", duration_s=3600).config_hash() == PINNED_CONFIG_HASHES["stress_3600"]


def test_setting_new_option_changes_config_hash():
    h = SimConfig(propagation={"uma_los_equation": "tr38901_two_slope"}).config_hash()
    assert h != PINNED_CONFIG_HASHES["default"]


def test_default_is_legacy_and_pathloss_bit_identical_to_v02():
    p = PropagationConfig()
    assert p.uma_los_equation == "legacy_single_slope" and p.model == "uma_3gpp"
    rng = np.random.default_rng(0)
    d = rng.uniform(0, 6000, (50, 40))
    f = rng.choice([780.5, 935.0, 1850.0, 2140.0, 2650.0], (1, 40))
    for model in ("uma_3gpp", "okumura_hata", "free_space"):
        cfg = PropagationConfig(model=model)
        assert np.array_equal(pathloss_db(d, f, cfg), legacy_pathloss_db(d, f, cfg)), model


@pytest.mark.parametrize("f", [780.5, 1850.0, 2140.0, 2650.0])
def test_two_slope_deviation_from_legacy_is_small_in_expected_mode(f):
    """Documented bound (docs/propagation.md): |TR38901 - legacy| < 0.6 dB for hUT=1.5 m, 10 m..5 km, expected mode."""
    d = np.geomspace(10, 5000, 1000)[:, None]
    new = pathloss_db(d, np.full((1, 1), f), PropagationConfig(uma_los_equation="tr38901_two_slope"))
    old = pathloss_db(d, np.full((1, 1), f), PropagationConfig())
    assert np.max(np.abs(new - old)) < 0.6


def test_two_slope_selected_matches_uma_module():
    d = np.geomspace(10, 5000, 200)[:, None]
    f = np.full((1, 1), 1850.0)
    cfg = PropagationConfig(uma_los_equation="tr38901_two_slope")
    assert np.array_equal(pathloss_db(d, f, cfg), uma.expected_pathloss_db(d, f, cfg.bs_height_m, cfg.ut_height_m))


def test_unsupported_configs_rejected_explicitly():
    for ut in (15.0, 1.0, 0.5):
        with pytest.raises(ValidationError):
            PropagationConfig(uma_los_equation="tr38901_two_slope", ut_height_m=ut)
    with pytest.raises(ValidationError):
        PropagationConfig(uma_los_equation="bogus")
    PropagationConfig(model="free_space", uma_los_equation="legacy_single_slope", ut_height_m=15.0)   # legacy: no restriction


def test_golden_dataset_hash_matches_baseline_when_environment_matches():
    """Dataset recorded from the unmodified v0.2 baseline. Skipped (not failed) on other numpy/pandas versions;
    record your own with scripts/record_golden.py on the baseline checkout."""
    path = Path(__file__).parent / "golden" / "golden_dataset_hashes.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    match = [e for e in entries if e["numpy"] == np.__version__ and e["pandas"] == pd.__version__]
    if not match:
        pytest.skip(f"no golden hash recorded for numpy {np.__version__} / pandas {pd.__version__}")
    assert generate(small_cfg()).content_hash() == match[0]["small_cfg_dataset_hash"]
