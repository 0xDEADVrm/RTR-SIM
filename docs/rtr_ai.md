# RTR-AI: real-time detection engine (v0.1.0)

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
| reference | cell absent from OpenCellID/operator data (weak alone, strong when also newly appeared), or seen far from its reference position | incomplete crowd data, new legitimate cell |
| new_cell | a cell appears in an area whose coverage is already established (not judged during cold start) | new site, temporary cell, maintenance |
| identity | an established cell's PCI / channel / TAC changes; a new cell id announces the PCI+channel of an established nearby cell (clone signature); same-PCI neighbour on the same channel | operator re-planning |
| spatial | report far outside the area where this cell is usually observed | GPS error, long-range edge coverage |
| mobility | the area where a cell is observed moves over 15 min, seen by several devices | devices travelling together |
| downgrade | 4G/5G to 2G while other phones nearby stay on 4G/5G, with an unusually strong 2G signal | coverage hole, outage, 2G-only setting |
| neighbours | neighbour list unlike the cell's established neighbourhood | indoor/floor change, re-planning |
| signal | signal far above the cell's usual level | standing next to a site, repeaters |
| anomaly | Isolation Forest learned online from **this deployment's** own low-risk reports (warm-up `ai_ml_warmup`); features are relative to the cell's / device's history, with no identity, absolute time or position | unusual but legitimate conditions |
| reporter | impossible report rate (quarantine), bad clock, frozen RSRP/RSRQ/SNR, one cell reported with changing PCIs, clock-phase-synchronised reports from several phones (Rayleigh test) | broken clock, buggy collector |

The Isolation Forest is scored by a packed numpy traversal that reproduces scikit-learn's score exactly (tested) in
about 0.03 ms instead of about 5 ms per call.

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

Evidence: `docs/evidence/rtr_ai_eval_v0.1.json` and `.md`. Reproduce:
`.venv/bin/python -m rtr_ai evaluate-sim --out docs/evidence` (about 5 minutes).

Setup: realistic simulator options (randomised schedule, stealthy Sybils, random rogue TAC, strict labels), 40 sites,
120 phones, 1 h per seed, about 42,000 reports per seed. EP-S: train seeds 1–4 (used only to fit the optional learned
fusion), validation 5–6 (thresholds set at 1% false positives on normal reports), test 7–8. Default noisy-OR fusion:

| Held-out attack (2 events each) | Alert raised (high) | Median time to alert | Reports flagged while camped on the rogue cell |
|---|---|---|---|
| 2G downgrade | 2 / 2 | 11 s | 81% |
| Cloned parameters (new cell id, cloned PCI) | 2 / 2 | 9 s | 95% |
| Mobile rogue (cell on wheels) | 2 / 2 | 23 s | 82% |
| Reporter poisoning (stealthy Sybils) | 2 / 2 | 10 s | 100% of poisoned reports |
| Evasive clone (same cell id) | **0 / 2** | – | 5% |

* False alarms: 15 high alerts in 2 test hours on cells not involved in an attack; 12 of these were cells created by
  benign events (new sites, maintenance re-tunes): real new cells an analyst should check anyway. That leaves 3 in
  2 hours on ordinary cells.
* Report level: normal false-positive rate 0.9% at the validation threshold; PR-AUC 0.28 for malicious reports
  (prevalence 2.4%) and 0.98 for poisoned reports (prevalence 0.8%). The malicious PR-AUC is low partly because strict
  labels include every report that merely *lists* a rogue cell as a neighbour, which a serving-cell detector rarely
  flags.
* The learned fusion (simulator-calibrated) raises malicious PR-AUC to 0.32 and evasive-clone recall to 46% of camped
  reports, but lowers mobile-rogue recall. It stays off by default.
* Gate S8 (causality) is run on the real engine in `tests/ai`; S9 (fusion fitted on train seeds only) passes.
* Speed: 0.34 ms per report, single thread, all detectors plus the Isolation Forest.

Small samples: 2 test events per attack type. Treat these as a working-system check, not a precise rate.

## 4. Limitations

* All numbers above are synthetic. They show the engine works on the scenarios RTR-SIM models; they do not show it
  works on real networks.
* The evasive clone (same cell identity, small power advantage, 120–220 m from the real cell) is mostly not detected.
  Detecting it reliably needs measurements phones do not expose (or RF hardware, which is out of scope).
* Real networks have PCI collisions, unlisted cells and odd TACs. Expect more benign alerts than in simulation until
  thresholds are tuned on your own analyst-labelled data.
* Termux:API key names are not verified on every Android version; Android exposes timing advance only while connected.
* Single process, single scoring thread (about 0.3 ms per report, roughly 3,000 reports/s); ingestion saturates first.
* Tested on Python 3.13 in CI-like conditions; your machine runs 3.14.

## 5. Responsible use

Defensive monitoring of networks you are responsible for, with phones whose users consented. RTR-AI only reads
reports; it never transmits, never interacts with base stations and never collects subscriber identities.
