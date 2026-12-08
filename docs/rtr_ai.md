# RTR-AI: real-time detection engine (v0.2.0)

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
| downgrade | 4G/5G to 2G while other phones nearby stay on 4G/5G, with an unusually strong 2G signal; more confident when the phone stays held on 2G for consecutive reports | coverage hole, outage, 2G-only setting |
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

Evidence: `docs/evidence/rtr_ai_eval_v0.2.json` and `.md` (v0.1 kept alongside for comparison). Reproduce:
`.venv/bin/python -m rtr_ai evaluate-sim --out docs/evidence` (about 5 minutes). All output is labelled
`"data_kind": "simulator"`; real-data results come only from `rtr_live eval-real` and are never merged with these.

Setup: realistic simulator options (randomised schedule, stealthy Sybils, random rogue TAC, strict labels), 40 sites,
120 phones, 1 h per seed, about 42,000 reports per seed. EP-S: train seeds 1–4 (used to fit the optional learned
fusion and, in v0.2, to tune the new mobility thresholds), validation 5–6 (thresholds set at 1% false positives on
normal reports), test 7–8, never used for tuning. Default noisy-OR fusion:

| Held-out attack (2 events each) | High alert, v0.1 | High alert, v0.2 | Time to alert (v0.2) | Camped reports flagged (v0.2) |
|---|---|---|---|---|
| 2G downgrade | 2 / 2 | 2 / 2 | 8 s, 13 s | 81% |
| Cloned parameters (new cell id, cloned PCI) | 2 / 2 | 2 / 2 | 15 s, 3 s | 95% |
| Reporter poisoning (stealthy Sybils) | 2 / 2 | 2 / 2 | 12 s, 8 s | 100% of poisoned reports |
| Mobile rogue (cell on wheels) | 2 / 2 | 1 / 2 | 108 s | 17% |
| Evasive clone (same cell id) | 0 / 2 | 1 / 2 | 218 s | 18% |

| Measure on the test seeds | v0.1 | v0.2 |
|---|---|---|
| Attack events detected | 8 / 10 | 8 / 10 |
| False high alerts in 2 h (cells not under attack) | 15 | 12 |
| ...of which on cells from benign events (new sites, maintenance) | 12 | 9 |
| Normal reports flagged | 0.88% | 0.80% |
| Benign-anomaly reports flagged | 8.4% | 3.2% |
| New-site reports flagged | 29% | 0.9% |
| PR-AUC, malicious reports (prevalence 2.4%) | 0.277 | 0.268 |
| PR-AUC, poisoned reports (prevalence 0.8%) | 0.979 | 0.979 |

What changed in v0.2 and why the numbers moved:

* **Newness is no longer counted twice.** "Not in OpenCellID" and "new in this area" describe the same fact, and adding
  them pushed legitimate new sites over the alert threshold. Reference absence is now always weak; novelty alone
  carries newness. Benign new-site alarms fell from 29% to 0.9% of their reports.
* **Mobile rogues are now caught by moving, not by being uncatalogued.** v0.1 caught them through that same double
  count. The mobility detector was rebuilt (local spread instead of the cell's all-time spread, a steady-direction
  check, 2.5-minute minimum instead of 6, persistence, stricter for cells known since the start). On the training
  seeds this raised mobile detection from 2 to 3 of 4; on the held-out test seeds it went from 2 to 1 of 2, and
  detection takes longer (108 s). With 2 events per type this swing is within noise; it is reported as measured.
* **Sustained 2G capture** raises downgrade confidence beyond a one-off reselection.
* One of the two evasive clones is now caught (by the rebuilt mobility and neighbour evidence), late (218 s).

The learned fusion (simulator-calibrated, off by default) gives malicious PR-AUC 0.320 and flags 50% of
evasive-clone camped reports, refitted on the v0.2 detectors. Gate S8 (causality) runs on the real engine in
`tests/ai`; S9 (fusion fitted on train seeds only) passes. Speed: about 0.39 ms per report, single thread.

Small samples: 2 test events per attack type. Treat these as a working-system check, not precise rates.

## 4. Limitations

* All numbers above are synthetic. They show the engine works on the scenarios RTR-SIM models; they do not show it
  works on real networks.
* The evasive clone (same cell identity, small power advantage, 120–220 m from the real cell) is caught at most late
  and unreliably (1 of 2 test events, after 218 s). Detecting it reliably needs measurements phones do not expose.
* Mobile rogues need at least 2.5 minutes of located reports from 3 or more devices before mobility can judge them.
* Real networks have PCI collisions, unlisted cells and odd TACs. Expect more benign alerts than in simulation until
  thresholds are tuned on your own analyst-labelled data.
* Termux:API key names are not verified on every Android version; Android exposes timing advance only while connected.
* Single process, single scoring thread (about 0.3 ms per report, roughly 3,000 reports/s); ingestion saturates first.
* Tested on Python 3.13 in CI-like conditions; your machine runs 3.14.

## 5. Responsible use

Defensive monitoring of networks you are responsible for, with phones whose users consented. RTR-AI only reads
reports; it never transmits, never interacts with base stations and never collects subscriber identities.
