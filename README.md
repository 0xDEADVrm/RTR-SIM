# RTR-SIM v0.1 — Rogue Tower Radar simulator

Reproducible cellular-network simulator that produces **device-reported observations**, with
**ground truth kept in a separate folder** so RTR-AI never sees labels and RTR-EVAL can score it.

> Limits: synthetic data from simplified radio models (uncalibrated). Results on it are **not** evidence of
> real-world detection. No RF transmission is simulated or required.

## Run in VS Code
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                          # ~15 s
python -m rtr_sim generate --out data                       # full: 75 sites, 300 devices, 2 h, seed 2027
python -m rtr_sim generate --out data --seed 7 --devices 100 --duration 1800   # quick run
python -m rtr_sim suite --out data --train-seeds 1,2,3 --val-seeds 4 --test-seeds 5,6   # seed-level splits
python -m rtr_sim validate data/run_seed2027               # re-validate saved run against the schema
```

## Output (`data/run_seed<N>/`)
| Path | Purpose |
|---|---|
| `observations.parquet`, `neighbour_observations.parquet` | Model input (no labels) |
| `ground_truth/observation_labels.parquet` | class + event_id per observation (**RTR-EVAL only**) |
| `ground_truth/events.parquet`, `cells_truth.parquet`, `devices_truth.parquet` | Scenario, rogue-cell and Sybil truth |
| `reference/reference_cells.parquet` | OpenCellID-like noisy, incomplete public baseline |
| `manifest.json`, `quality_report.md/json` | Config, hashes, validation result, realism + leakage checks |

## Scenarios (class)
coverage_disturbance, maintenance (anomalous_benign) · cloned_parameters, mobile_anomaly, downgrade_like
(simulated_malicious) · reporting_poisoning (reporter_integrity). Everything else is `normal`.
Custom schedules: pass a JSON config with a `scenarios` list (see `configs/default.json`, `rtr_sim/config.py`).

## Design rules enforced by tests
Same config+seed ⇒ same dataset hash · every observation passes pydantic validation · missing values stay null
with a recorded reason · no ground-truth columns in features · every event traceable · no single measurement
separates classes (AUC < 0.90) · splits by seed/device, never by row.

## Known calibration caveats
Pedestrians change cells ~35×/h and vehicles far more in this dense layout; GSM share is tiny (2G appears mainly
in coverage holes and the downgrade scenario). Tune `network.py` / `signal.py` against real traces before drawing conclusions.
