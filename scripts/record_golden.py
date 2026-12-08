"""Record environment-pinned golden dataset hashes (run on the BASELINE code, before applying v0.3 changes).

Usage (Fish):  .venv/bin/python scripts/record_golden.py >> /dev/null   # writes tests/golden/golden_dataset_hashes.json
Hashes of generated datasets depend on numpy/pandas versions, so each entry is keyed by the versions it was
recorded with; tests/test_default_behaviour.py skips (does not fail) when no entry matches the running environment.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtr_sim.config import SimConfig  # noqa: E402
from rtr_sim.generator import generate  # noqa: E402


def small_cfg():
    return SimConfig(seed=2027, n_sites=30, n_devices=80, duration_s=1800, interval_s=10, city_radius_m=1300)


path = Path(__file__).resolve().parents[1] / "tests" / "golden" / "golden_dataset_hashes.json"
entries = json.loads(path.read_text()) if path.exists() else []
entry = {"numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0],
         "small_cfg_dataset_hash": generate(small_cfg()).content_hash(), "small_cfg_config_hash": small_cfg().config_hash()}
entries = [e for e in entries if (e["numpy"], e["pandas"]) != (entry["numpy"], entry["pandas"])] + [entry]
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(entries, indent=1) + "\n")
print(json.dumps(entry, indent=1))
