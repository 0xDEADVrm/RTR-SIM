# RTR-AI: real-time detection engine (v0.3.1)

RTR-AI scores every real phone report that RTR-LIVE stores, as it arrives, and groups suspicious reports into alerts
an analyst can verify on the live map. The same code scores RTR-SIM runs offline, so it can be measured on held-out
simulator seeds.

**What it is not.** It cannot prove that a physical transmitter is malicious. Without RF hardware it only sees what
consenting phones report, and new sites, maintenance, coverage holes and buggy phones can produce the same evidence.
Every alert says this, and lists the benign explanations an analyst should rule out. No labelled real rogue-station
data exists in this project, so **no real-world detection rate is claimed**.

## 1. How it works

```
phone (Termux) ── signed batch ──> RTR-LIVE ingest ──> observations (SQLite)
                                          │ commit
                                          ▼
                              rtr-ai worker thread (record_key order)
                     detectors + Isolation Forest ─> fusion ─> ai_scores
                                                          └──> incidents ─> ai_incidents
                                          │
                              SSE "ai" / "alert" events ──> /map, /alerts
```

* **Causal and deterministic.** Each detector reads state built from earlier reports only; then the report is folded
  in. The same reports in the same order give identical scores. On restart the worker replays up to
  `ai_rebuild_max_rows` stored reports to rebuild state (nothing is re-emitted or re-written), so scores do not depend
  on when the service restarted. Tested.
* **What the engine sees.** Reports only: cell identity, radio levels, neighbours, location, timing and the ingest
  integrity flags. Never labels, ground truth, IMSI/IMEI, phone numbers, SMS or calls (none are collected).
* **Processing order** is the order the server received data. Phones that upload late are scored late, with the
  context available then.

### Detectors (each returns a score, whether it had enough evidence, and a plain-language reason)

| Detector | Evidence | Benign explanations to rule out |
|---|---|---|
| reference | cell absent from OpenCellID/operator data (always weak: crowd data is incomplete, and a new legitimate site is absent too; newness is judged only by new_cell, so the same fact is not counted twice), recently added entry, or seen far from its reference position | incomplete crowd data, new legitimate cell |
| new_cell | a cell appears in an area whose coverage is already established (not judged during cold start) | new site, temporary cell, maintenance |
| identity | an established cell's PCI / channel / TAC changes; a new cell id announces the PCI+channel of an established nearby cell (clone signature); same-PCI neighbour on the same channel | operator re-planning |
| spatial | report far outside the area where this cell is usually observed | GPS error, long-range edge coverage |
| mobility | the observation centroid travels steadily in one direction across three windows (2.5 to 15 min), far compared with how spread out the observing devices are within each window; cells known since the deployment started need much stronger evidence; full weight only once it has fired twice in 3 min | devices travelling together |
| downgrade | 4G/5G to 2G while other phones nearby stay on 4G/5G, with an unusually strong 2G signal; more confident when the phone stays held on 2G for consecutive reports. Since v0.3 also multi-hop chains within 5 minutes (NR→LTE→UMTS→GSM, +0.1 per extra hop, at most +0.2) and drops to UMTS (weaker base score 0.35). A direct LTE→GSM drop scores exactly as in v0.2 | coverage hole, outage, 2G-only setting |
| duplicate_identity (v0.3) | within 30 s, another device (trusted reports only) sees the **same cell identity** with a different PCI/PSC or channel within 1 km (0.9), or a different TAC/LAC (0.85). Since v0.3.1 only when the identity shows at most two signatures and each is corroborated (two or more devices, or a licensed scanner): one phone with a wrong PCI, or a burst of random PCIs, is a reporter problem, not a second transmitter. A third rule, two clusters of the same identity separated by a large distance-corrected level gap, is implemented but **off by default** (`duplicate_rule_c`): on training seeds sector lobes of normal cells trigger it | neighbouring cells re-planned, data from mis-configured scanners |
| overshadow (v0.3) | SINR or RSRQ collapses (≥ 7 dB SINR / ≥ 4 dB RSRQ below what this cell usually shows at the same RSRP) while the RSRP is normal or high, on ≥ 3 devices within 2 minutes (0.5 at 3, 0.7 at ≥ 4); a flag-type detector (it never fires alone at high) | interference, congestion, indoor reflections |
| neighbours | neighbour list unlike the cell's established neighbourhood | indoor/floor change, re-planning |
| signal | signal far above the cell's usual level. Since v0.3, when the cell has a published emitter fit (below), the level is compared with what the fitted path-loss model predicts **at this distance** (residual z-score, capped at 0.6) instead of the cell's overall level | standing next to a site, repeaters |
| anomaly | Isolation Forest learned online from **this deployment's** own low-risk reports (warm-up `ai_ml_warmup`); features are relative to the cell's / device's history, with no identity, absolute time or position | unusual but legitimate conditions |
| reporter | impossible report rate (quarantine), bad clock, frozen RSRP/RSRQ/SNR, one cell reported with changing PCIs, clock-phase-synchronised reports from several phones (Rayleigh test) | broken clock, buggy collector |

The Isolation Forest is scored by a packed numpy traversal that reproduces scikit-learn's score exactly (tested) in
about 0.03 ms instead of about 5 ms per call.

### Emitter localisation (v0.3)

For each cell the engine fits a transmitter position from located, trusted, low-risk reports (at least 30 reports,
spread over at least 60 m, refitted every 25 new points): a bounded Gauss-Newton / Levenberg-Marquardt least-squares
fit of the log-distance model `RSRP = P0 − 10·n·log10(d)`, with Huber re-weighting against outliers, a weak prior on
the path-loss exponent (n = 3.5 ± 0.6, bounded 1.6–5.5) and timing-advance rings when reports carry TA (LTE 78.12 m per
unit; NR 78.12 m / 2^μ from the subcarrier spacing; GSM 553.5 m). Outputs: `est_tx_lat`, `est_tx_lon`, `fit_rmse_m`
(RMS range residual in metres: against the TA rings when at least 3 reports carry TA, otherwise against the
RSRP-implied distance), `pos_sigma_m` (1-sigma position uncertainty from the fit covariance scaled by the reduced
chi-square; a **lower bound**: on simulated sector cells the true median error was about 5× this value), `n_points`,
`n_ta`.

**Publish rule.** A fit is used (on the map, in KML, in the signal detector) only if the estimate is no farther from the
observers' centroid than their own spread (`offset_ratio ≤ 1`) and `pos_sigma_m ≤ 100`. Without this rule the fits
were worse than the plain centroid (p90 error 598 m on training seeds); with it they are better (see section 3).
Reports from a cell's own suspected rogue period (rule risk ≥ `fit_max_risk`, 0.4) and reports with integrity ≥ 0.3
never enter the fit. Ground truth is used only by the evaluation, never by the engine.

The simulator has no timing advance, so the TA term is unit-tested but not measured.

### Two scores per report

* **risk**: is the serving cell suspicious? Default fusion is a transparent noisy-OR with fixed weights, so every point
  of risk traces to a detector reason. Risk is multiplied by `1 - 0.7 × integrity`, so reports that look fabricated
  cannot raise infrastructure alarms against a legitimate cell (framing).
* **integrity**: does the report itself look fabricated or coordinated?

An optional logistic fusion can be fitted on simulator **training** seeds (`python -m rtr_ai calibrate-fusion`). It is
labelled "simulator-calibrated" in its file, in `/ai/status` and on every score. It is off unless you set
`RTR_LIVE_AI_FUSION_PATH`.

### Incidents (alerts)

Per (kind, cell): opens at risk ≥ `ai_elevated` (0.5); becomes **high** only when the peak reaches `ai_high` (0.7)
**and** at least `ai_min_devices_high` (2) different phones produced elevated reports (one phone alone is never enough);
closes after 30 quiet minutes. Each alert carries reasons, detectors, an approximate position (mean position of the
reporting phones, not the tower), the alternative explanations, and the record keys of its evidence. Every piece of
evidence links back to the signed raw batch through `/provenance/{batch_id}`.

## 2. Use it

RTR-AI is on by default in `rtr_live serve` (`RTR_LIVE_AI_ENABLED=0` turns it off; ingestion is unaffected).

```fish
.venv/bin/python -m rtr_live add-source --id soc --type reader --scopes read,analyst   # key prints once
.venv/bin/python -m rtr_live serve --host 0.0.0.0 --port 8787
curl -s -H "X-RTR-Key: $READ_KEY" http://127.0.0.1:8787/ai/status
curl -s -H "X-RTR-Key: $READ_KEY" "http://127.0.0.1:8787/alerts?level=high"
curl -s -X POST -H "X-RTR-Key: $SOC_KEY" -H "Content-Type: application/json" \
     -d '{"verdict":"benign_explained","note":"new operator site, confirmed"}' \
     http://127.0.0.1:8787/alerts/INCIDENT_ID/status
```

| Method | Path | Scope | Purpose |
|---|---|---|---|
| GET | `/ai/status` | read | readiness, backlog, scoring latency, model warm-up, fusion in use |
| GET | `/alerts` | read | `status=open/closed/all`, `level=elevated/high`, `kind=infrastructure/reporter_integrity` |
| GET | `/alerts/{id}` | read | alert with evidence reports (scores, reasons, batch ids) and analyst feedback |
| POST | `/alerts/{id}/status` | analyst | verdict `investigating / confirmed_malicious / benign_explained / false_positive` |
| GET | `/ai/scores/recent` | read | latest scored reports (`min_risk=`) |
| SSE | `/stream/observations` | read | adds `event: ai` (per report) and `event: alert` (opened / escalated) |

Analyst verdicts never change live scoring. They are stored in `ai_feedback` as the first real-world labels for offline
evaluation (RTR-EVAL), separate from what the engine sees.

Settings (environment `RTR_LIVE_<NAME>`): `ai_enabled`, `ai_sources` (default `android_ue,operator_file`; simulator
replays are not scored unless listed), `ai_ml_enabled`, `ai_ml_warmup`, `ai_elevated`, `ai_high`,
`ai_min_devices_high`, `ai_rebuild_max_rows`, `ai_fusion_path`.

**First days of a deployment.** The engine starts with no knowledge of your network: novelty is not judged until an
area is established, and the anomaly model scores only after its warm-up. Import OpenCellID for your area
(`rtr_live import-opencellid`) to get the reference detector from day one.

## 3. Measured on RTR-SIM (held-out seeds)

Evidence: `docs/evidence/rtr_ai_eval_v0.3.json` and `.md` (v0.1 and v0.2 kept alongside). Reproduce, with the per-scenario
comparison against v0.2:
`.venv/bin/python -m rtr_ai evaluate-sim --out docs/evidence --name rtr_ai_eval_v0.3 --compare docs/evidence/rtr_ai_eval_v0.2.json`
(about 4 minutes). All output is labelled `"data_kind": "simulator"`; real-data results come only from
`rtr_live eval-real` and are never merged with these.

Setup: realistic simulator options (randomised schedule, stealthy Sybils, random rogue TAC, strict labels), 40 sites,
120 phones, 1 h per seed, about 42,000 reports per seed. EP-S: train seeds 1–4 (used to fit the optional learned
fusion and to tune detector thresholds, including every v0.3 threshold and the emitter publish rule), validation 5–6
(report thresholds set at 1% false positives on normal reports), test 7–8, never used for tuning. Default noisy-OR
fusion:

| Held-out attack (2 events each) | High alert v0.1 | v0.2 | v0.3 | Time to high alert (v0.3) | Camped reports flagged v0.2 → v0.3 |
|---|---|---|---|---|---|
| 2G downgrade | 2 / 2 | 2 / 2 | 2 / 2 | 8 s, 13 s | 81% → 81% |
| Cloned parameters (new cell id, cloned PCI) | 2 / 2 | 2 / 2 | 2 / 2 | 15 s, 3 s | 95% → 95% |
| Reporter poisoning (stealthy Sybils) | 2 / 2 | 2 / 2 | 2 / 2 | 12 s, 8 s | 100% → 100% of poisoned reports |
| Mobile rogue (cell on wheels) | 2 / 2 | 1 / 2 | 2 / 2 | 191 s, 108 s | 17% → 20% |
| Evasive clone (same cell id) | 0 / 2 | 1 / 2 | 1 / 2 | 218 s (other: missed) | 18% → 20% |

**Evasive clone, v0.3 vs v0.2 on test seeds 7 and 8 (the comparison the v0.3 plan asked for).** Both versions were run
on the same data and scored by the same evaluation code:

| Level | v0.2 | v0.3 |
|---|---|---|
| High alert | 1 / 2, at 218 s | 1 / 2, at 218 s |
| Elevated alert (noisy panel) | 2 / 2, at 12 s and 218 s | 2 / 2, at 12 s and 218 s |
| Camped reports flagged | 18.1% | 19.8% |

**v0.3 did not improve evasive-clone detection at alert level.** The new detectors were built for it and do see part of
it at report level (on training seeds the distance-conditioned signal residual fires on 17% of evasive-camped reports
vs 2.8% of normal ones, and a ≥ 7 dB SINR collapse occurs on 24% vs 5%), but not consistently enough, across enough
phones, to raise an alert earlier without adding false alerts. An exact clone (same identity, same PCI, same channel)
is invisible to `duplicate_identity` by construction; that detector is for partial clones and for conflicts between
independent observers (phones vs scanners).

| Measure on the test seeds | v0.1 | v0.2 | v0.3 |
|---|---|---|---|
| Attack events detected (high) | 8 / 10 | 8 / 10 | 9 / 10 |
| False high alerts in 2 h (cells not under attack) | 15 | 12 | 12 |
| ...of which on cells from benign events (new sites, maintenance) | 12 | 9 | 9 |
| False elevated alerts in 2 h | – | 196 | 196 |
| Normal reports flagged | 0.88% | 0.80% | 0.80% |
| Benign-anomaly reports flagged | 8.4% | 3.2% | 3.3% |
| PR-AUC, malicious reports (prevalence 2.4%) | 0.277 | 0.268 | 0.264 |
| PR-AUC, poisoned reports (prevalence 0.8%) | 0.979 | 0.979 | 0.979 |

The ninth detection (mobile rogue on seed 7) is **marginal**: its alert peaked at 0.704 against the 0.70 threshold, and
its evidence came from v0.2 detectors (reference, novelty, identity, neighbours, anomaly), not from the new ones. With
2 events per type, treat it as noise, not as an improvement.

**Emitter localisation** (evaluation only: estimate vs simulator site position; sector antennas, RSRP only, no TA):

| Test seed | Cells with a published estimate | Median error | 90th pct | Mean device position: median | 90th pct |
|---|---|---|---|---|---|
| 7 | 108 | 78 m | 255 m | 182 m | 295 m |
| 8 | 113 | 77 m | 210 m | 195 m | 289 m |

The estimate is about 2.4× closer than the device centroid at the median and modestly better at the 90th percentile.
Cells whose fit fails the publish rule get no estimate (on training seeds about 37% of cells).

The learned fusion (simulator-calibrated, off by default, refitted as `rtr-ai-fusion-2`; v0.2 fusion files are refused)
gives malicious PR-AUC 0.327 (v0.2: 0.320) and flags 50% of evasive-clone camped reports (v0.2: 50%). Gate S8
(causality) runs on the real engine in `tests/ai` and, per v0.3 detector, in `tests/evaluation`; S9 (fusion fitted on
train seeds only) passes. Speed: about 0.48 ms per report, single thread (v0.2: 0.39 ms).

Small samples: 2 test events per attack type. Treat these as a working-system check, not precise rates. UMTS,
multi-hop downgrade and timing-advance ranging are **not measured**: the simulator generates none of them.

**v0.3.1 framing fix.** v0.3.0's duplicate-identity detector let a reporter-poisoning attack frame the legitimate
cell (a high infrastructure alert on the innocent cell on both test seeds). Fixed in v0.3.1; evidence
`docs/evidence/rtr_ai_eval_v0.3.1.{json,md}`: framed cell alerted 0 of 2 test events, every other number unchanged
or marginally better (false elevated 196 → 194, malicious PR-AUC 0.264 → 0.269). The evaluation now reports framing
explicitly, because framed cells are not in the false-alert count.

## 4. Limitations
* **Framing is not solved.** On 5 of the 6 training/validation seeds (and in v0.2) the framed legitimate cell still
  gets a high infrastructure alert from the identity, neighbour and anomaly evidence the Sybils fabricate before the
  reporter checks catch them. Alerts carry the reporting devices: check for a simultaneous reporter-integrity alert
  on the same cell before acting.

* All numbers above are synthetic. They show the engine works on the scenarios RTR-SIM models; they do not show it
  works on real networks.
* The evasive clone (same cell identity, small power advantage, 120–220 m from the real cell) is caught at most late
  and unreliably (1 of 2 test events at high level, after 218 s), unchanged by v0.3. Detecting it reliably needs
  measurements phones do not expose (for example timing advance from many devices, or independent scanner data).
* Tried and rejected in v0.3 (documented so nobody re-adds them blindly): a raw-RSRP "two groups" duplicate rule (fired
  on about 25% of normal cell pairs; the distance-corrected version still 15%; kept as opt-in `duplicate_rule_c`), and
  a "sudden jump against this phone's own pocket history" signal (fired on 3.5% of normal reports; removed).
* Emitter positions are fitted to sector-antenna data with an omnidirectional model; `pos_sigma_m` understates the
  real error (about 5× on simulated cells). Treat an estimate as "where to look first", not as a site position.
* UMTS, multi-hop downgrade and TA ranging are unit-tested only. Quectel/SDR presets are untested against real
  exports (no sample files were available); verify one known cell first.
* Mobile rogues need at least 2.5 minutes of located reports from 3 or more devices before mobility can judge them.
* Real networks have PCI collisions, unlisted cells and odd TACs. Expect more benign alerts than in simulation until
  thresholds are tuned on your own analyst-labelled data.
* Termux:API key names are not verified on every Android version; Android exposes timing advance only while connected.
* Single process, single scoring thread (about 0.5 ms per report, roughly 2,000 reports/s); ingestion saturates first.
* Tested on Python 3.13 in CI-like conditions; your machine runs 3.14.

## 5. Responsible use

Defensive monitoring of networks you are responsible for, with phones whose users consented. RTR-AI only reads
reports; it never transmits, never interacts with base stations and never collects subscriber identities.
