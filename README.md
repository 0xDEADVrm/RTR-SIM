# RTR-SIM v0.2 — Rogue Tower Radar simulator

Reproducible cellular-network simulator that produces **device-reported observations**, with **ground truth in a
separate folder** so RTR-AI never sees labels and RTR-EVAL can score it.

> Synthetic data from simplified radio models, **not calibrated to a real network**. Results on it are not evidence of
> real-world detection. v0.2 datasets are **not comparable** with v0.1 (new propagation, bands, mobility, RNG use).

> **Scope (receive-only).** RTR never transmits on cellular bands, never connects to a base station, never intercepts
> traffic, and never collects IMSI, IMEI, phone numbers, SMS or calls. Alerts are risk evidence, not proof; detection
> is measured on simulator data only; the radio models are research approximations (no 3GPP compliance claim). These
> five guarantees are policy — see [SECURITY.md](SECURITY.md), enforced by `tests/test_scope_policy.py`.

## What changed in v0.2
| # | Engine | Module | Highlights |
|---|---|---|---|
| 1 | Radio propagation | `propagation.py`, `bands.py` | Free-space / Okumura-Hata (COST231) / 3GPP UMa path loss; frequency-dependent; shadowing with configurable σ, decorrelation distance and per-site correlation; Rician/Rayleigh multipath as an AR(1) process (slow when stationary, decorrelates with speed); sector antenna pattern |
| 2 | Cellular network | `network.py` | 4 LTE bands (B28/B3/B1/B7, different EARFCN, bandwidth, per-RE power), macro + micro sites, 3 sectors, PCI planning, 2G layer, **neighbour-relation graph**, ANR delay before new/retuned cells are listed, unlisted-cell detection |
| 3 | Mobility | `mobility.py`, `fleet.py` | Vehicles on a road grid (turns, intersection dwell), stop-and-go pedestrians who enter buildings, stationary devices; idle/connected RRC states; reselection/handover with band-priority bias, hysteresis and time-to-trigger; 2G fallback |
| 4 | Scenarios | `scenarios.py` | Benign: coverage disturbance, congestion surge, maintenance (retune), cell outage, **new site**. Malicious: cloned parameters, **evasive clone (same cell ID/PCI/TAC, near-matched power)**, road-following mobile rogue, 2G downgrade. Reporter: Sybil framing + replay. `standard` and overlapping `stress` presets |
| 5 | Validation | `validation.py` | Statistical realism checks, chronological split with embargo + event-aware audit, random-split leakage demonstration, timestamp-proxy check, cross-seed drift and held-out-seed generalisation (overall and per scenario) |

## Run in VS Code
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                             # Latest: 81 tests passed
python -m rtr_sim generate --config configs/default.json --out data  # 75 sites, 300 devices, 2 h
python -m rtr_sim generate --out data --seed 7 --devices 100 --duration 1800 --preset stress
python -m rtr_sim suite --out data --train-seeds 1,2,3 --val-seeds 4 --test-seeds 5,6
python -m rtr_sim audit --out audit --seeds 1,2,3 --sites 40 --devices 120 --duration 3600   # cross-seed validation
python -m rtr_sim validate data/run_seed2027          # re-check saved observations against the pydantic schema
```
Use `--config configs/default.json` to set propagation / network / mobility parameters and custom `scenarios`.

## Output (`data/run_seed<N>/`)
| Path | Purpose |
|---|---|
| `observations.parquet`, `neighbour_observations.parquet` | Model input (no labels) |
| `reference/reference_cells.parquet` | OpenCellID-like noisy, incomplete public baseline |
| `ground_truth/observation_labels.parquet` | class, event_id, true position, true serving cell, RRC state (**RTR-EVAL only**) |
| `ground_truth/events.parquet`, `cells_truth.parquet`, `devices_truth.parquet` | Scenarios, cells (band, power, role, rogue flag), devices (mobility, Sybil) |
| `ground_truth/network_relations.parquet` | Planned neighbour relations with listing times (operator config) |
| `manifest.json`, `quality_report.*`, `validation_report.*` | Config, hashes, schema result, realism + leakage checks |

## Classes
`normal` · `anomalous_benign` (coverage, congestion, maintenance, outage, new site) · `simulated_malicious` (cloned,
evasive clone, mobile rogue, downgrade) · `reporter_integrity` (Sybil). Cloned/evasive/mobile/new-site rows are
labelled only when the device actually saw the cell (serving or neighbour list), so labels depend on evidence.

## Use the validation engine correctly
* **Never** split rows randomly: the audit shows ~97% of random test rows have a same-device train row within 30 s.
  Use `temporal_split` (embargo, event-aware) or split by seed (`suite`) / device (`splits.device_holdout`).
* Timestamp is a label proxy (events occupy fixed windows). Exclude time-of-run from features.
* `raw_measurement_lift_*` shows how visible each attack is from raw measurements alone: mobile rogue and 2G
  downgrade are easy; the evasive clone is hard and needs neighbour-graph, spatial and consensus evidence.
* Plausibility bands in `validation.PLAUSIBLE` are engineering estimates. Replace them with values measured from real
  traces before making any realism claim.

## Known limitations
RSRP median ≈ -79 dBm is optimistic for dense urban; GSM share is ~0.3% (mostly the downgrade scenario); one operator;
no indoor/outdoor map, no 5G NR, no real terrain; UMa path loss uses the LOS/NLOS expectation, not per-link states;
connected-mode handover is approximated with a smaller hysteresis and 1-step time-to-trigger.

## Experiment Management

Run named, reproducible experiments with configuration tracking, dataset hashes,
and validation reports.

### Run an experiment

```bash
python -m rtr_sim experiment --id baseline-001

python -m rtr_sim experiment \
    --id baseline-seed-42 \
    --seed 42

python -m rtr_sim experiment \
    --id urban-stress-001 \
    --seed 101 \
    --sites 40 \
    --devices 120 \
    --duration 3600 \
    --preset stress

python -m rtr_sim experiment \
    --id custom-network-001 \
    --config configs/default.json
```

### Options

| Option | Description |
|---|---|
| `--id` | Required experiment identifier |
| `--out` | Output directory (default: `experiments`) |
| `--config` | JSON simulation configuration |
| `--seed` | Random seed |
| `--sites` | Number of network sites |
| `--devices` | Number of simulated devices |
| `--duration` | Simulation duration in seconds |
| `--preset` | `standard` or `stress` |
| `--no-validate` | Disable schema validation |

### Output structure

```text
experiments/
└── baseline-001/
    ├── experiment.json
    └── run_seed2027/
        ├── observations.parquet
        ├── neighbour_observations.parquet
        ├── manifest.json
        ├── validation_report.md
        ├── validation_report.json
        ├── quality_report.*
        ├── ground_truth/
        └── reference/
```

### Experiment metadata

`experiment.json` records:

- Experiment identifier and execution status.
- UTC creation and completion timestamps.
- Simulation seed and configuration hash.
- Generated dataset hash.
- Schema validation information.
- Relative paths to the run, manifest, and validation report.

### Reproducibility and safety

- Experiment identifiers must be unique and valid.
- Existing experiment directories are never overwritten.
- Configuration and dataset hashes support experiment tracking.
- Ground-truth labels remain separate from model input observations.
- Existing `generate`, `suite`, `audit`, and `validate` commands remain available.


## Validation caveats

The current seed-2027 audit reports 21 passes, 4 warnings, and 0 failures.

- The validation and test splits do not contain the `anomalous_benign` class.
- Random row splitting produces approximately 97% same-device neighbour leakage within 30 seconds. Use temporal splits and the configured embargo for evaluation.
- Reporter-integrity time separability is 0.917, above the 0.85 threshold. Exclude timestamp and time-of-run features from model inputs.

These warnings are evaluation limitations, not schema-validation failures.
See the generated `validation_report.md` for the complete audit.

## RTR-LIVE: real measurements (new)
Real Android phones (Termux collector) and authorised operator files feed a signed, validated ingestion service with a
live map. It shares the `measurement_v1` contract with RTR-SIM and keeps labels, identity and absolute time out of model
features. Setup, security model, measured capacity and limitations: [docs/rtr_live.md](docs/rtr_live.md).
```fish
.venv/bin/python -m pip install -r requirements.txt -r requirements-live.txt
.venv/bin/python -m rtr_live --help
```

## RTR-AI: real-time detection (new)
Every stored real report is scored as it arrives (rule detectors with plain-language reasons, an Isolation Forest that
learns your own network's normal behaviour, reporter-integrity checks) and grouped into alerts with evidence on the live
map. Alerts are risk evidence for an analyst, not proof. Measured on held-out simulator seeds only:
[docs/rtr_ai.md](docs/rtr_ai.md).

v0.3 adds duplicate-identity and overshadow detectors, estimated transmitter positions (map, `/cells.geojson`, KML
export), 3G (UMTS) in the measurement contract, and file presets for licensed receive-only scanners. What it improved
and what it did not (the evasive clone is still caught at most late): [CHANGELOG.md](CHANGELOG.md).
