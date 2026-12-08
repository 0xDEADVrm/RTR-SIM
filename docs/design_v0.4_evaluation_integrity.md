# RTR-SIM v0.4 — Leakage-resistant splitting and validation design

**Status: DESIGN ONLY.** Nothing in the simulator, CLI or defaults has been changed by this document. It proposes
changes for approval and records the evidence they are based on.
**Evidence:** `scripts/investigate_leakage.py` → `docs/evidence/leakage_investigation_v0.4.1.json` (reproduce:
`.venv/bin/python scripts/investigate_leakage.py`, ~2 min).
**Evidence scope (read this before citing any number):** 4 seeds, mid-size config (40 sites, 120 devices, 3600 s, radius
1400 m — *not* the 300-device default), ~41k observations per seed, ~12 Sybil devices and 1–10 events per class per seed.
Scores are HistGradientBoosting (`random_state=0`, default early stopping) on the held-out partition. **No confidence
intervals were computed; with 2 training and 2 test seeds, differences of a few hundredths of AUC are not reliable.**
An AUC of 1.000 below means "separable via a simulator artifact", never "detectable in the real world".

---
## 1. Measured findings

### 1.1 Split protocol leakage (identity target-encoding AUC on the test partition; 0.5 = no leakage)
Identifier statistics are fitted on the train partition and used to score test rows.

| Class | Identifier | Random rows | Time-blocked | **Device held-out** | Cross-seed |
|---|---|---|---|---|---|
| reporter_integrity | device_id | 0.948 | 0.500 | 0.500 | 0.5 |
| reporter_integrity | cell_id | 0.997 | 0.500 | **0.997** | 0.5 |
| simulated_malicious | device_id | 0.864 | 0.497 | 0.500 | 0.5 |
| simulated_malicious | cell_id | 0.954 | 0.737 | **0.925** | 0.5 |
| anomalous_benign | device_id | 0.880 | n/a (no positives in block) | 0.500 | 0.5 |
| anomalous_benign | cell_id | 0.894 | n/a | **0.786** | 0.5 |

Interpretation: random-row splits leak both device and cell identity. **A device-only hold-out within one run does not
fix this** — held-out devices still observe the same events and the same cells at the same time as training devices.
(Cross-seed identifiers are 0.5 partly because ids are seed-derived and cannot match; that is a property of the
protocol, not evidence that the features are harmless.)

### 1.2 Time-of-run proxy (single-feature AUC of absolute simulation time, trained on seeds 1–2, tested on 3–4)
| Class | Fixed schedule (current default) | Randomized schedule (prototype) |
|---|---|---|
| reporter_integrity | **0.967** | 0.482 |
| simulated_malicious | **0.871** | 0.582 |
| anomalous_benign | **0.896** | 0.596 |

The `standard` preset starts each event at the same fraction of the run in every seed, so absolute time predicts the
event windows across seeds. Randomizing the schedule (shuffled order, ±30% durations, random gaps — prototyped in the
script, not in the simulator) removes the proxy. Residual 0.58–0.60 is unexplained and may reflect the clean margins at
both ends of the run.

### 1.3 `reporter_integrity`: timestamps are only one of four independent artifacts
| Artifact | Measurement | Survives schedule randomization? | Survives dropping all timestamp features? |
|---|---|---|---|
| `accuracy_m == 200.0` (hard-coded in the Sybil location override) | all 339 Sybil rows (seed 1); normal range 12–480 m, 0 normal rows at 200; AUC 1.000 | yes | **yes** |
| Timestamp exactly on the 10 s grid (absolute sim time) | precision 0.988, recall 1.000 (3 of 39,950 normal rows on grid); AUC 1.000 | **yes (1.000)** | no (it *is* timestamp-derived) |
| Report interval exactly 10.000 s | precision 0.904, recall 0.94; AUC 0.998 | yes (0.995) | no |
| Frozen RSRP/RSRQ/RSSNR (one unique RSRP per Sybil device) | rolling-std AUC 0.912 | yes (0.920) | yes |

Multi-feature cross-seed ablation (train seeds 1–2, test 3–4; base rate 0.009):

| Feature set | ROC-AUC | PR-AUC |
|---|---|---|
| all features | 1.000 | 1.000 |
| **no timestamp-derived features** | **1.000** | **1.000** |
| no timestamps, no `accuracy_m` (raw radio identity kept) | 0.549 | 0.063 |
| no timestamps, no accuracy, no raw radio identity (`tac`,`pci`,`earfcn`) | 0.858 | 0.125 |
| ... and also no frozen-RSRP feature | 0.586 | 0.011 |
| canary: absolute time only | 0.967 | 0.124 |
| canary: raw cell_id only | 0.459 | 0.009 |

Interpretation: **dropping timestamps does not make `reporter_integrity` honest** — `accuracy_m` alone still gives
perfect separation. Once the artifacts are removed, single-row raw features carry almost no signal (PR-AUC 0.011 vs
base rate 0.009). That is scientifically the expected situation: Sybil detection needs cross-device and temporal evidence
(coordination, consistency with neighbours), not row-level radio values.

### 1.4 Other shortcuts
* **Mobile rogue TAC:** `tac == 12350` has precision 0.978 for `simulated_malicious` (89 rows) — a fixed constant
  (`max(legit TAC) + 7`) identical in every seed.
* **Raw radio identity columns hurt generalization:** removing `tac`/`pci`/`earfcn` (with accuracy also removed) moved
  `simulated_malicious` ROC-AUC 0.680 → 0.786 and `reporter_integrity` 0.549 → 0.858 (cross-seed). Interpreted as seed-specific
  memorization of identity-like parameters; unverified beyond this ablation.
* **Rogue 2G RSSI:** `rssi_dbm ∈ {-48, -57..-60}` is produced only by the rogue 2G cell (precision 1.000, class recall
  0.093 + ~0.05) — partly the instrument clip at −48 dBm, partly the rogue's EIRP. Treat as a *scenario-difficulty
  parameter to document*, not as an artifact to hide.
* **Benign anomalies** are not separable from raw rows without time (ROC-AUC 0.52–0.58): by design they are plausible
  confounds. With time features they reach 0.864 — again the time proxy.

### 1.5 Class coverage
Single seed, chronological 60/20/20, 120 s embargo, event-unaware (what the existing audit also reports):

| Split | normal | reporter_integrity | simulated_malicious | anomalous_benign | events |
|---|---|---|---|---|---|
| train | 22,539 | **0** | 266 | 1,174 | 7 |
| val | 5,458 | **0** | 175 | **0** | 3 |
| test | 6,675 | 339 | 32 | **0** | 2 |

Seed-level split (train seeds 1+2, val 3, test 4): every split has all 10 events and all classes
(reporter 680/336/340, malicious 1,638/702/746, benign 2,779/1,733/2,254).
A single standard-schedule run has **one** `reporter_integrity` event, so no within-run split can place it in train, val
and test. A device-aware **and** time-aware ("corner") design retains only 0.6²+0.2²+0.2² = 44% of rows before embargo.

### 1.6 Correction recorded
My first pass measured timestamp phase relative to the first *observed* report instead of the fixed simulation start, which
wrongly showed the exact-grid artifact as absent (precision 0.000). The delivered script uses absolute simulation time.

---
## 2. Design principles
1. **Unit of independence, in order of strength:** seed (network + devices + events) > event > device > time. Choose the
   protocol by the question being asked; state its non-guarantees.
2. **Fix artifacts at the source; do not hide them by dropping columns.** A feature the model may legitimately use must be
   free of simulator constants; a feature that cannot be made legitimate is forbidden *and* the artifact is fixed.
3. **Preserve legitimate temporal information** via causal, history-based features (§5), not by deleting timestamps.
4. **No silent default changes.** Every simulator change is opt-in; defaults stay bit-identical (golden tests).
5. **Gates before models.** No baseline result is reported unless the split and dataset pass the automated gates (§7).
6. **Canaries in every report:** a time-only and an identity-only model are always evaluated next to real models.
7. **Do not tune the simulator to a classifier.** Artifact removal is justified by realism and independence, never by
   improving or lowering a score.

## 3. Evaluation protocols
| ID | Name | Independence unit | Use | Coverage guarantee | Does **not** guarantee |
|---|---|---|---|---|---|
| **EP-S** (primary) | Cross-seed | whole run (network, devices, events, ids) | headline generalization | every split contains every scenario (by construction) | independence from the generator's own assumptions; real-world validity |
| **EP-X** | Cross-scenario | scenario kind | unseen-attack generalization (e.g. train on cloned/mobile/downgrade, test on evasive clone) | explicit; held-out kind absent from train by design | generalization to attacks outside the 4 modelled kinds |
| **EP-T** | Same-network temporal | event block + embargo (+ optional device group, "corner") | drift/temporal generalization within one network | requires ≥3 instances per class per run (§4.2) and stratified block assignment | independence across *networks*; low row retention in corner mode |
| ~~Random rows~~ | — | none | **forbidden** | — | — |
| ~~Device-only within a run~~ | — | none (events/cells shared) | **forbidden** | — | — |

Rules common to all protocols:
* **Embargo** ≥ max(longest feature window, event aftermath/ANR delay) + margin (event `label_end − end`, default ANR 300 s).
* **No event spans two splits** (purge rows of straddling events).
* **Splits are lists in a manifest** (seeds / event ids / device groups / time blocks) written before any model is fit.
* **Test partition is used once** per reported experiment; thresholds and hyper-parameters are chosen on validation only.
* **Aggregates and normalizers are fitted inside the split:** any cross-device or windowed feature is computed per split
  partition from data ≤ t; scalers/encoders/unsupervised models are fitted on train rows only.
* Proposed default EP-S partition: 8 seeds → train {1,2,3,4}, val {5,6}, test {7,8}; plus leave-seeds-out rotation for
  variance. Mid-size configs for development, default-size for final numbers.

## 4. Simulator changes (all opt-in; defaults unchanged; require approval)
### 4.1 Schedule randomization — fixes the time-of-run proxy (§1.2)
`schedule: "fixed" (default) | "randomized"`; randomized = seeded shuffle of kinds, ±30% duration jitter, random gaps,
clean margins; new RNG stream `schedule` **appended** to `STREAMS` (append-safe: verified that existing streams are
unchanged when a stream is added). Opt-in flag on `generate`, `suite`, `experiment`.
### 4.2 `events_per_kind`
Allow ≥3 instances per scenario kind so EP-T can put each class in train, val and test. Required run length scales
(30 events × ~300 s ≈ 2.5 h of events → ≥ 4 h run); cost ≈ 2× current default.
### 4.3 Sybil realism — `sybil_stealth_level` (0 = legacy default)
| Level | Behaviour |
|---|---|
| 0 | legacy: `accuracy_m = 200`, exact-grid clock, zero-jitter interval, frozen measurements |
| 1 | `accuracy_m` drawn from the device's own accuracy model; timestamp jitter drawn from the normal-device distribution plus a small *shared* offset (coordination remains detectable only **across devices**); measurements re-measured each report with normal fading/noise |
| 2 | level 1 with weaker coordination (smaller shared offset) — a harder setting |
Level reported in every manifest; **evaluation datasets must use level ≥ 1** (a level-0 result is labelled "artifact-dominated").
### 4.4 `rogue_tac_mode`: `legacy_max_plus_7` (default) | `random_unused`
Removes the cross-seed constant `12350` while keeping the *semantic* signal "TAC unknown to the baseline".
### 4.5 Documented, not changed
Rogue 2G EIRP/RSSI saturation (scenario-difficulty parameter, listed in the scan allow-list with justification).

## 5. Feature policy (timestamps handled, not deleted)
| Group | Examples | Policy |
|---|---|---|
| Measurements | rsrp, rsrq, rssnr, rssi, n_neighbours, technology, freshness, accuracy, location-missing, permission | **Allowed** (after §4.3 level ≥ 1) |
| Raw identifiers | observation_id, device_id, raw cell_id | **Forbidden** as model inputs |
| Raw radio identity | tac, pci, earfcn | **Excluded from baselines by default** (§1.4); allowed only through history-relative features |
| Absolute time | timestamp, t_abs, hour/time-of-run, sub-second phase, grid offset | **Forbidden** (label proxy); used only for splitting, ordering, windowing |
| Causal temporal (allowed) | inter-report interval statistics per device, time since this cell was first seen *in the same partition's past*, handovers in last N min, neighbour-set change vs previous report, dwell time on cell | **Allowed** — must pass the causality test: feature at *t* is unchanged if all rows after *t* are deleted |
| Cross-device (allowed) | report-time dispersion across devices within a window, consensus of neighbour lists, agreement of claimed location with serving-cell reference position | **Allowed**, computed per split partition, causal windows |
| Behavioural-timing group | interval regularity, clock coordination | **Allowed but reported as a separate ablation group** so reliance on timing behaviour is visible |

## 6. Provenance of splits (feeds v0.4.5)
`splits.json` / experiment manifest records: protocol id, seed lists or event/device/time-block lists, embargo, thresholds,
simulator version, config hash, `schedule`, `sybil_stealth_level`, `rogue_tac_mode`, feature policy version, gate results,
generation timestamp, package versions. Reports must label each number as *measured output*, *assumption* or *interpretation*.

## 7. Automated validation gates (proposed thresholds — to be calibrated in v0.4.2, **not tuned to pass**)
| Gate | Check | Proposed rule | Measured on current default data |
|---|---|---|---|
| S1 | rows/events/seeds/devices disjoint as the protocol requires; embargo respected; no straddling events | fail on any violation | existing audit covers temporal case |
| S2 | class coverage per split | fail if any positive class has 0 events in val/test; warn if < 2 events or < 100 rows | **fails** for chronological single-run (§1.5) |
| S3 | prevalence stability per split | warn if class prevalence differs > 2× from overall | not yet measured |
| S4 | time-proxy: cross-split AUC of absolute time per class | warn > 0.60, fail > 0.65 | **fails**: 0.967/0.871/0.896 (fixed) vs 0.482/0.582/0.596 (randomized) |
| S5 | identity target-encoding AUC (device_id, cell_id) | fail > 0.55 under the chosen protocol | **fails** for random rows and device-only; passes cross-seed |
| S6 | constant-value scan: value with precision ≥ 0.95 and class recall ≥ 0.5 → fail; precision ≥ 0.8 & support ≥ 20 → warn; allow-list with written justification | as stated | **fails**: `accuracy_m=200`, exact-grid phase, `dt=10.0`; warns: `tac=12350`, rogue RSSI |
| S7 | single-feature held-out AUC | warn > 0.85, fail > 0.95 unless allow-listed | **fails** (accuracy, phase, interval) |
| S8 | causality test for every derived feature | fail on any dependence on future rows | not yet implemented |
| S9 | fit-on-train-only test | fail if changing test rows changes fitted parameters | not yet implemented |
| S10 | canary models | time-only / identity-only PR-AUC lift > 2× base rate → dataset unfit for reporting | time-only lift ≈ 14× (reporter, fixed schedule: PR-AUC 0.124 vs base rate 0.009) |

Each gate gets a **positive-control test**: a synthetic dataset with a planted leak (constant value, time proxy, identity
reuse, split overlap) that the gate must flag, plus a clean dataset it must pass.

## 8. Baseline evaluation design (only after gates pass)
* **Tasks:** (a) `simulated_malicious` vs rest (benign anomalies are hard negatives); (b) `reporter_integrity` vs rest,
  reported separately; (c) 4-class secondary. Never pool the headline.
* **Models:** transparent rule-based detector (per-cell history); Isolation Forest fitted on normal train rows only;
  logistic regression; HistGradientBoosting. Fixed seeds, recorded versions.
* **Metrics:** precision, recall, F1, PR-AUC (always next to class prevalence), ROC-AUC (secondary), confusion matrix,
  FPR, FNR, per-scenario recall, event-level recall and detection latency, benign-vs-malicious confusion.
* **Thresholds:** chosen on validation (fixed FPR budget or max-F1), then frozen for test.
* **Uncertainty:** bootstrap over seeds/events (cluster bootstrap), not rows; report intervals.
* **Always report:** feature set, ablation groups (§5), canary results, gate status, `sybil_stealth_level`.
* **Claims policy:** results are statements about the *simulator's data*, not real networks. Distinguish mathematical
  correctness, implementation correctness, statistical plausibility, real-world calibration and operational effectiveness.

## 9. Implementation plan
| Step | Content | Files (new unless noted) | Acceptance criteria | Priority |
|---|---|---|---|---|
| v0.4.1 | Leakage investigation — **done** (this document + script + evidence) | `scripts/investigate_leakage.py`, `docs/evidence/`, this doc | evidence reproducible | P0 |
| v0.4.2 | Splitting library: EP-S, EP-X, EP-T (purged, embargoed, stratified event blocks, optional corner), manifest, CLI `split`; refuse forbidden protocols | `rtr_sim/evaluation/splits.py`, `cli.py` (edit), extends `splits.py`/`validation.temporal_split` | deterministic; disjointness/embargo/coverage tests; forbidden protocols rejected; existing tests green | P0 |
| v0.4.3 | Gates S1–S10 + quality metrics (duplicates, device/cell continuity, temporal/spatial consistency, event distribution, rogue exposure, label consistency); CLI `audit-split`; planted-leak positive controls | `rtr_sim/evaluation/gates.py`, `validation.py` (edit) | each gate catches its planted leak and passes the clean control | P1 |
| v0.4.4 | Opt-in simulator realism: `schedule`, `events_per_kind`, `sybil_stealth_level`, `rogue_tac_mode`; appended RNG stream | `config.py`, `scenarios.py`, `generator.py` (edit) | default output bit-identical (golden + legacy tests); S4/S6 pass on level ≥ 1 randomized data | P0 |
| v0.4.5 | Provenance in manifest/experiments | `export.py`, `experiment.py` (edit) | experiments reproduce from saved config + split manifest | P1 |
| then | Baseline evaluation (roadmap v0.5.3) | `rtr_sim/evaluation/` | only runs on gate-passing splits | P1 |
| later | Remaining v0.3 (sampled LOS, validity checks, docs) — separate workstream, **propagation not declared complete** | per v0.3 plan | per v0.3 | P2 |

## 10. Decisions requested
1. **D1** EP-S as the primary protocol; 8 seeds (4/2/2); mid-size for development, default-size for final results?
2. **D2** Add opt-in `schedule: randomized` and `events_per_kind` (default `fixed`, 1)?
3. **D3** Add `sybil_stealth_level` (0/1/2 as in §4.3) and require level ≥ 1 for evaluation datasets?
4. **D4** Add `rogue_tac_mode`?
5. **D5** Gate thresholds in §7 as starting points (calibrated on randomized data before use)?
6. **D6** Primary tasks (a) and (b) reported separately, benign as hard negatives?
7. **D7** Exclude raw `tac/pci/earfcn` from baseline features by default?
8. **D8** Baseline set: rules, Isolation Forest, logistic regression, HistGB?

## 11. Limitations of this investigation
Mid-size data, 4 seeds, 12 Sybil devices per seed, no confidence intervals; single-feature and one multi-feature learner
with default early stopping; the randomized schedule is a prototype in a script, not simulator code; the residual 0.58–0.60
time AUC is unexplained; thresholds in §7 are proposals; nothing here shows how real devices or networks behave.
Real-device timing jitter and accuracy distributions are **assumed**, not measured, in the proposed stealth levels.
