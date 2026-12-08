# Changelog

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
