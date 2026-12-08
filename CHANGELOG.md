# Changelog

## RTR-AI 0.3.1: framing fix — unreleased
### Fixed
- **`duplicate_identity` helped reporter-poisoning attacks frame a legitimate cell (bug introduced in 0.3.0).** Sybil
  devices reporting a legitimate cell's identity with random PCIs are trusted in their first reports, so v0.3.0 read
  their reports as "two transmitters claim one identity" and raised a HIGH infrastructure alert on the innocent cell:
  on 8 of 8 simulator seeds plus the demo run (v0.2: 5 of 8, all on training/validation seeds). Found during a
  live-replay dry run; the evaluation missed it because framed cells are excluded from the false-alert count.
  The detector now requires (a) coherence: at most two PCI/channel (or TAC) signatures for one identity within
  30 s and 1 km, and (b) corroboration: each signature seen by at least two devices, or a licensed scanner on either
  side. Framed cells alerted on the test seeds: 2/2 -> 0/2; other seeds now match v0.2 exactly.
### Added
- Evaluation counts framing explicitly (`framing_alarms`, `"framing"` in the JSON, a "Framing:" line in the report,
  and a row in `--compare`). Evidence `docs/evidence/rtr_ai_eval_v0.3.1.{json,md}`; fusion file refitted.
### Measured (held-out test seeds 7–8)
- Detection and latency identical to 0.3.0 at both levels; false high alerts 12 -> 12, false elevated 196 -> 194;
  malicious PR-AUC 0.264 -> 0.269. Still true (pre-existing since v0.2): on 5 of the 6 training/validation seeds the
  framed cell still gets a high alert from the identity/neighbour/anomaly detectors. Framing is not solved.

## RTR-AI 0.3.0, contracts 1.1.0 (UMTS), emitter localisation, scanner presets, KML — unreleased
Scope unchanged: receive-only, no subscriber identities or content, alerts are evidence not proof, results on
simulator data only, no 3GPP compliance claim. `tests/test_scope_policy.py` now also scans `rtr_ai/`, `rtr_live/kml.py`
and every file in `configs/live/`. Simulator untouched (golden hashes unchanged).
### Added
- `duplicate_identity` detector: the same cell identity seen within 30 s by another device (trusted reports only) with a
  different PCI/PSC or channel within 1 km (0.9) or a different TAC/LAC (0.85). A level-split rule exists but is off
  by default (`EngineConfig.duplicate_rule_c`): on training seeds it fired on normal sector lobes.
- `overshadow` detector (flag type): SINR/RSRQ collapse against the cell's RSRP-conditioned baseline with normal or
  high RSRP, on ≥ 3 devices in 2 minutes.
- Emitter localisation (`rtr_ai/geo.py`): bounded Gauss-Newton/Levenberg-Marquardt fit of a log-distance model with
  Huber weights, path-loss prior and TA rings (LTE 78.12 m/unit, NR scaled by subcarrier spacing, GSM 553.5 m), from
  trusted low-risk reports only; published only when well supported (`offset_ratio ≤ 1`, `pos_sigma_m ≤ 100`).
  Exposed as `est_tx_lat`, `est_tx_lon`, `fit_rmse_m`, `pos_sigma_m`, `n_points`, `n_ta` in the new `ai_cells` table,
  `/cells.geojson` (`estimated_emitter` points, `emitter_link` lines) and on the map. Held-out test seeds: median error
  78 m / 77 m vs 182 m / 195 m for the device centroid.
- Signal detector: distance-conditioned residual against the published fit (falls back to the v0.2 z-score).
- Downgrade: multi-hop chains NR→LTE→UMTS→GSM within 5 minutes (+0.1 per extra hop, max +0.2); drops to UMTS (0.35).
  A direct LTE→GSM drop scores exactly as in v0.2.
- `measurement_v1` 1.1.0 (additive): technology `UMTS` with `psc`, `uarfcn`, `rscp_dbm`, `ecno_db` (LAC only; TAC/PCI/
  EARFCN rejected); `observer_type` (`ue` / `operator` / `external_scanner`) and `location_source` as eval-only
  provenance. 1.0.0 payloads accepted unchanged; databases gain the new columns automatically on open.
- Termux adapter and operator-file path normalise WCDMA instead of dropping it. Operator-file mappings gain
  `observer_type`, `location_source`, `hex_columns` and `scale`.
- Scanner presets `configs/live/scanner_quectel_qeng.json` (Quectel engineering-mode logs; TAC base and SINR scale
  must be verified per module, see the preset comment) and `scanner_sdr_cell_scan.json` (neutral layout for SDR cell
  scanners). Both only read CSV files written by separately operated, licensed receive-only equipment.
- `RTR_LIVE_CELL_DB_FALLBACK` (off by default): reference position for unlocated reports, tagged
  `location_source="cell_database"`, still counted as location-missing, ignored by mobility/spatial detectors,
  centroids and KML.
- `rtr_live export-kml`: estimated transmitters, observed cells (centroid + spread circle, not a sector), alerts,
  mobile-rogue tracks.
- `rtr_ai evaluate-sim --compare PREV.json --name STEM`; elevated-level event detection; emitter-localisation
  evaluation (ground truth used in evaluation only). Evidence `docs/evidence/rtr_ai_eval_v0.3.{json,md}`.
- Tests: `tests/ai/test_v03_detectors.py`, `tests/live/test_contracts_v11.py`, `tests/live/test_v03_live.py`,
  `tests/evaluation/test_ai_v03_evaluation.py` (S8 causality per new detector). 485 passed, 1 skipped.
### Changed
- Fusion version `rtr-ai-fusion-2` (two new detector inputs); the simulator-calibrated fusion file was refitted and
  v0.2 fusion files are refused with a clear error.
- `/cells.geojson` reads the engine's cell table when RTR-AI is on; cell-database positions never move centroids.
### Measured (held-out test seeds 7–8, simulator only, 2 events per type)
- Evasive clone: **unchanged** vs v0.2: high 1/2 at 218 s, elevated 2/2 at 12 s and 218 s; camped reports flagged
  18.1% → 19.8%. v0.3 does not close the evasive-clone gap.
- Mobile rogue 1/2 → 2/2 at high level, but the extra detection is marginal (peak 0.704 vs 0.70) and came from v0.2
  detectors: treat as noise. Other attacks unchanged. False high alerts 12 → 12; false elevated 196 → 196.
- Throughput 0.39 → 0.48 ms per report.
### Not measured
- UMTS, multi-hop downgrade and TA ranging (the simulator generates none); scanner presets against real exports.

## Scope policy, RTR-AI 0.2.0, external captures, real-data evaluation — unreleased
### Added
- `SECURITY.md`: the five scope guarantees as explicit policy (receive-only; no IMSI/IMEI/MSISDN/SMS/calls; alerts
  are evidence, not proof; results measured on simulator data only; no 3GPP compliance claim). README scope notice.
- `tests/test_scope_policy.py`: fails the build if the collector runs anything outside its allow-list
  (`termux-telephony-cellinfo`, `termux-location`, `termux-battery-status`, `getprop`), if the data path gains a
  transmit / modem / base-station / identity-accessor token, or if the contract gains an identity or content field.
- External captures from licensed receive-only equipment through the operator-file path:
  `configs/live/scanner_capture_example.json` (mixed LTE/NR/GSM; TAC vs LAC handled per technology) with its own trust
  note (independent observer, not operator ground truth, not a rogue label).
- `rtr_live eval-real` and `rtr_live/real_eval.py`: alert precision from analyst verdicts, recall / missed incidents /
  time to alert from an independent known-incidents CSV; recall reported as unknown (not zero) without that file.
  Output labelled `"data_kind": "real"`; simulator evaluation output now labelled `"data_kind": "simulator"`.
- Evidence `docs/evidence/rtr_ai_eval_v0.2.{json,md}` (v0.1 kept for comparison); fusion file refitted.
### Changed (RTR-AI 0.2.0)
- Reference absence is always weak and no longer restacked with novelty (the same "uncatalogued" fact was counted
  twice). Held-out test seeds: benign new-site alarms 29% -> 0.9% of their reports; false high alerts 15 -> 12.
- Mobility detector rebuilt: local within-window spread as the scale, steady-direction check over three windows,
  2.5-minute minimum (was 6, longer than simulated mobile events), persistence, stricter for cells known since the
  start. Thresholds tuned on training seeds only.
- Downgrade: sustained 2G capture while the area stays on 4G/5G raises confidence.
- Held-out detection count unchanged (8 of 10 events): mobile rogue 2 -> 1 of 2, evasive clone 0 -> 1 of 2.

## RTR-AI 0.1.0 (integrated into RTR-LIVE) — unreleased
### Added
- `rtr_ai`: causal, deterministic real-time engine. Detectors with reasons (reference, novelty in established areas,
  identity/clone of an established cell's PCI+channel, spatial, mobility, 2G downgrade with area context, neighbour
  set, signal), reporter integrity (quarantine, clock, frozen measurements, per-cell PCI instability, Rayleigh test for
  clock-synchronised phones), online Isolation Forest trained on the deployment's own low-risk reports (exact fast
  scorer), noisy-OR fusion with integrity discount, optional simulator-calibrated logistic fusion, incidents (high needs
  two independent phones) with alternative explanations.
- RTR-LIVE: background scoring worker (state rebuilt from the database on restart), tables `ai_scores`,
  `ai_incidents`, `ai_feedback`; endpoints `/ai/status`, `/alerts`, `/alerts/{id}`, `POST /alerts/{id}/status`
  (new `analyst` scope), `/ai/scores/recent`; SSE `ai` and `alert` events; `/metrics` AI gauges; map alert panel and
  risk rings. `/observations/recent` gains an additive `ai_risk` field when AI is enabled.
- `python -m rtr_ai evaluate-sim | calibrate-fusion`; evidence `docs/evidence/rtr_ai_eval_v0.1.{json,md}`;
  `docs/rtr_ai.md`; tests `tests/ai`, `tests/live/test_ai_live.py`; CI suite `ai`.
### Changed
- `rtr_live serve` now runs RTR-AI by default (`RTR_LIVE_AI_ENABLED=0` restores ingestion-only behaviour).
### Fixed
- `check_causality` (S8) failed on timezone-aware timestamps.

## [0.4.2] - Evaluation integrity (splits, gates) + opt-in simulator realism — unreleased
### Added
- `rtr_sim.evaluation`: EP-S `cross_seed_split`, EP-X `cross_scenario_split` (across seeds, held-out attack kinds),
  EP-T `temporal_event_split` (chronological or stratified event blocks, embargo, coverage enforced), `materialize()`
  (row indices for any protocol), gates S1-S10 (`run_evaluation_gates`, `gate_report`, `gate_markdown`), executable
  mutation tests `check_causality` (S8) and `check_fit_isolation` (S9).
- Opt-in simulator options: `schedule`, `events_per_kind`, `schedule_min_gap_s`, `sybil_stealth_level`, `rogue_tac_mode`,
  `label_policy` (new RNG stream appended). Defaults produce bit-identical datasets (verified).
### Fixed (relative to the first v0.4.2 draft)
- EP-S manifests can now be gated (materialize); gates no longer fall back to whole-dataset in-sample scores.
- EP-X no longer splits within one run (it leaked time and cell identity by construction).
- S4/S7/S10 use nonlinear, predictive-only models: S7 now catches the Sybil `accuracy_m == 200` shortcut (AUC 1.0) the
  linear version missed; S4 adds a monotone-trend term and an event-clustered bootstrap (no fail on < 5 events).
- S8/S9 run real mutation tests instead of trusting caller-supplied booleans.
- Changelog entry order.


## RTR-LIVE 0.1.0 + rtr_contracts 1.0.0 — unreleased
### Added
- `rtr_contracts`: shared `measurement_v1` (GSM/LTE/NR, real-only fields, three clocks, provenance), committed JSON Schema,
  column roles, strict model-facing separation (`assert_model_facing`). RTR-SIM's schema is verified to be a strict subset.
- `rtr_live`: FastAPI ingestion service (per-source scoped API keys, Ed25519 device signatures, replay window + nonces,
  idempotent batches and records, rate/size limits, ingest-side attack detection, quarantine, dead-letter queue,
  append-only raw batches, clock normalisation, OpenCellID/operator reference lookup, SSE live stream, Prometheus metrics,
  live map with bundled MapLibre), adapters (Termux, measurement_v1, operator CSV, simulator replay without ground truth),
  separated parquet export, real-data evaluation metrics and live splits, load generator, CLI.
- `collectors/termux/rtr_collector.py`: Android collector (signing, offline spool, clock sync, TLS/mTLS).
- CI matrix (`.github/workflows/ci.yml`), PR leakage checklist, `docs/rtr_live.md`, load-test evidence.
### Not changed
- RTR-SIM behaviour and defaults. README only gains a pointer section.

## 0.3.0.dev1 — unreleased (v0.3.1 + v0.3.2)
### Added
- `rtr_sim/uma.py`: TR 38.901 UMa LOS (two-slope with breakpoint), NLOS, LOS probability, expected path loss.
- `propagation.uma_los_equation` = `legacy_single_slope` (default) | `tr38901_two_slope`.
- Independent reference tests (`tests/test_uma_38901.py`, `tests/reference/`), default-behaviour tests
  (`tests/test_default_behaviour.py`, `tests/legacy_reference.py`), `scripts/record_golden.py`, `docs/propagation.md`.
### Changed
- `SimConfig.config_hash()` omits post-v0.2 fields while at default (v0.2 hashes unchanged); new `config_schema_version` (=2).
### Not changed
- Default simulation output (verified bit-identical). README untouched.
### Known gaps (planned)
- v0.3.3 sampled LOS/NLOS; v0.3.4 validity warnings/strict mode; v0.3.5 full docs; per-link shadow-fading sigma;
  stochastic hE for hUT > 13 m; verify against the official 3GPP PDF.
