# RTR-LIVE: real-measurement ingestion (v0.1.0, contracts 1.1.0)

RTR-LIVE takes cellular measurements from real Android phones (and authorised operator files), checks and normalises
them into the shared `measurement_v1` contract, stores them with full provenance, and shows them live on a map.
It is the real-data counterpart of RTR-SIM.

**What it is not.** It has no RF hardware, so it cannot verify what a tower transmits. Everything it shows is what
devices *reported*. An "unknown cell" is a lead to investigate, not proof of a rogue base station. There are no
detection models in this release; this is the data foundation they will run on.

## 1. Architecture and trust boundaries

```
 Android phone (Termux collector)  ──signed, gzip, HTTPS/mTLS──┐
 Operator drive-test / OSS export  ──API key, HTTPS────────────┤
 RTR-SIM run (replay, simulator)   ──signed, separate source───┤
                                                               ▼
                              ┌──────────── RTR-LIVE ingest ────────────┐
                              │ auth (per-source API key + scope)       │
                              │ Ed25519 device signature, replay window │
                              │ nonce store, rate limits, size limits   │
                              │ idempotent batches + records            │
                              │ adapters -> measurement_v1 (validated)  │
                              │ clocks: device UTC / boottime / ingest  │
                              │ OpenCellID / operator reference lookup  │
                              └───────┬───────────────┬─────────────────┘
                     raw_batches (append-only)   observations + neighbours   dead_letter, integrity_events
                                      │
                       live SSE stream ──> /map        export ──> features.parquet  (model-facing only)
                                                                  eval.parquet      (identity, clocks, location)
SIM (synthetic) ─┐
                 ├─> [measurement_v1] -> RTR-AI (features only, no labels)
LIVE (real) ─────┘                              │
                                                ▼
                                       RTR-EVAL (labels only, joins by record_key)
```

| Boundary | Enforced by |
|---|---|
| A device can only submit data for itself | `X-RTR-Device` must be enrolled to the authenticated source; record `device_id` must match |
| A source can only submit its own kind of data | record `source_type` must equal the source's type (a simulator key cannot inject "real" data, and vice versa) |
| No labels in RTR-LIVE | the DB has no label columns; the simulator adapter refuses any path inside `ground_truth/` (tested) |
| Features never carry identity, location, absolute time or clocks | `rtr_contracts.separation.assert_model_facing` (strict allow-list) on every export and in `load_features` |
| Real and simulator data never mix | `source_type` on every row; API reads default to real only; export writes separate directories |
| Operator files are not ground truth | trust note on every operator record: correct serving-cell parameters, never rogue labels |
| OpenCellID is a weak prior | `ref_confidence` heuristic; cells first seen < 30 days ago are flagged `ref_recent_only` and capped at 0.3 |
| No remote admin | sources and devices are managed only with the CLI on the server host |

## 2. Run it (Kali, Fish shell)

```fish
cd ~/RTR-SIM-gh
.venv/bin/python -m pip install -r requirements.txt -r requirements-live.txt
.venv/bin/python -m pytest -q                                   # full suite incl. tests/live

.venv/bin/python -m rtr_live init                               # creates data/live/rtr_live.db
.venv/bin/python -m rtr_live add-source --id my-phones --type android_ue --scopes ue
.venv/bin/python -m rtr_live add-source --id analyst --type reader --scopes read
# each prints an API key ONCE: store both

ip -4 addr show                                                 # find the laptop's LAN address
.venv/bin/python -m rtr_live serve --host 0.0.0.0 --port 8787   # prints a warning without TLS (see section 4)
```
Open `http://127.0.0.1:8787/map`, paste the **read** key, press Connect. RTR-AI scores every stored report and shows
alerts in the left panel and on the map ([rtr_ai.md](rtr_ai.md)).

### Phone (Android, Termux)
Install **Termux** and **Termux:API** from the same source (for example both from F-Droid): the two apps must be signed alike, so mixing sources breaks Termux:API. Grant the
Termux:API app **Location** permission ("Allow all the time" for background use). Without it, Android 10+ returns no cell
info ("Not allowed to access cell info").

```sh
pkg install python python-cryptography termux-api
curl -O http://<laptop-ip>:8787/collector/rtr_collector.py
python rtr_collector.py init --server http://<laptop-ip>:8787 --key <my-phones key>
```
It prints a random `device_id` and public key (never IMEI/IMSI). On the laptop:
```fish
.venv/bin/python -m rtr_live enroll-device --source my-phones --device-id ue-xxxxxxxxxxxxxxxx --public-key <base64>
```
Back on the phone:
```sh
python rtr_collector.py capture --count 5 --out first.jsonl    # day-one format check (section 6)
termux-wake-lock
python rtr_collector.py run --interval 10                      # polls every 10 s, uploads every 30 s
```
Reports appear on the map within one upload interval. If the server is unreachable the collector keeps collecting into
`~/.rtr/spool.jsonl` and delivers later; retries are idempotent (no duplicates).

### Cell reference data (OpenCellID)
Create an OpenCellID account, download the per-MCC files from its Downloads page (e.g. 404 and 405 for India), then:
```fish
.venv/bin/python -m rtr_live import-opencellid ~/Downloads/404.csv.gz --mcc 404,405
```
OpenCellID data is crowd-sourced and licensed CC BY-SA 4.0; respect its token and attribution terms. Authorised operator
site lists in the same CSV layout can be imported with `--source operator` and then outrank crowd entries.

### Operator measurement files
```fish
.venv/bin/python -m rtr_live add-source --id operator-x --type operator_file --scopes file
.venv/bin/python -m rtr_live add-mapping configs/live/drive_test_example.json
curl -X POST "http://127.0.0.1:8787/ingest/measurement-file?mapping=drive_test_example" \
     -H "X-RTR-Key: <operator-x key>" -H "X-RTR-Batch-Id: dt-2026-12-08" --data-binary @drive_test.csv
```
Vendor formats differ: copy the example mapping and set your column names, or subclass `MeasurementFileParser`.

### External captures from licensed test equipment (receive-only)
Measurements logged by separately operated, licensed receive-only equipment (a cellular scanner, a test-network
analyser, an SDR used as a receiver) are imported as files through the same operator-file path. RTR itself never
drives a radio. The example mapping carries its own trust note: such a capture is an **independent observer** that may
itself see an anomaly, not operator ground truth and not a rogue-cell label. Its rows are scored by RTR-AI like phone
reports.
```fish
.venv/bin/python -m rtr_live add-source --id lab-scanner --type operator_file --scopes file
.venv/bin/python -m rtr_live add-mapping configs/live/scanner_capture_example.json
curl -X POST "http://127.0.0.1:8787/ingest/measurement-file?mapping=scanner_capture_example" \
     -H "X-RTR-Key: <lab-scanner key>" -H "X-RTR-Batch-Id: scan-2026-12-08-a" --data-binary @scan.csv
```
Expected columns: `utc_time` (e.g. `2026-12-01T10:00:00Z`), `receiver_id`, `rat` (LTE/NR/GSM), `mcc`, `mnc`,
`cell_id`, `pci`, `tac` (LTE/NR) or `lac` (GSM), `earfcn`/`arfcn`/`nrarfcn`, `rsrp`, `rsrq`, `sinr`, `rssi`, `lat`,
`lon`, `pos_acc_m`. Leave a column empty when it does not apply; a GSM row with a TAC is rejected by the contract.
Rename the right-hand side of the mapping to match your equipment's export. Only capture where you are authorised to.

Rows imported through any scanner mapping are tagged `observer_type="external_scanner"` (phones are `ue`, operator
files `operator`). The tag is evaluation/provenance metadata: it is shown on the map, but the engine treats scanner
rows like any other report.

**Scanner presets** (both only *read* CSV files; RTR never opens a serial port or sends a command to any device):

| Preset | For | Verify before trusting |
|---|---|---|
| `scanner_quectel_qeng.json` | a CSV your own logger wrote from a Quectel module's engineering-mode "servingcell" responses (LTE and WCDMA rows) | `cellID` and `LAC` are hexadecimal in Quectel's documentation; the preset also treats `TAC` as hex, which is **not confirmed**: check one row against a known cell and remove `tac` from `hex_columns` if your module prints decimals. SINR is mapped as dB (Quectel forum); some firmware prints a raw 0–250 value, for which the preset's comment gives the `scale` line to add. Out-of-range values are rejected with a reason, never kept. |
| `scanner_sdr_cell_scan.json` | receive-only SDR cell scanners that decode broadcast MIB/SIB1 | SDR tools print different formats; convert to the preset's neutral columns. Rows without a cell id are rejected (the contract requires one). |

Mappings gained two optional keys: `hex_columns` (decode these columns from hexadecimal; bad values are dropped with
reason `not_hex`) and `scale` (`{"field": {"mul": m, "add": a}}`, applied before range checks).

### 3G (UMTS/WCDMA)
`measurement_v1` (contracts 1.1.0, additive) now carries UMTS: `psc` (0–511), `uarfcn`, `rscp_dbm` (−120 to −24) and
`ecno_db` (−24 to 1), with `lac` (a UMTS row with a TAC, PCI or EARFCN is rejected). The Termux adapter and the
operator-file path normalise WCDMA rows instead of dropping them. RTR-AI scores them (PSC in place of PCI, UARFCN in
place of the channel, RSCP/EcNo in place of RSRP/RSRQ) and the downgrade detector understands NR→LTE→UMTS→GSM chains.
The simulator does not model UMTS, so UMTS detection is unit-tested only, not measured. Existing 1.0.0 payloads are
accepted unchanged; existing databases gain the new columns automatically on first open.

### Cell-database fallback position (off by default)
`RTR_LIVE_CELL_DB_FALLBACK=1`: when a report has no GPS fix but its cell is in the imported reference data, the report
gets the reference position, `location_source="cell_database"`, the reference range as its accuracy (at least 100 m)
and `missing_reasons.location="cell_database_fallback"`. It is still counted as "location missing". Such positions are
**never** used by the mobility and spatial detectors, never move observed-cell centroids and are left out of KML; they
only let the map show roughly where an unlocated report came from. Default behaviour is unchanged.

### KML export (Google Earth and other GIS tools)
```fish
.venv/bin/python -m rtr_live export-kml --out data/rtr.kml                              # phones + operator/scanner files
.venv/bin/python -m rtr_live export-kml --out data/rtr.kml --alerts open --source-types android_ue
```
Folders: **Estimated transmitters** (RTR-AI emitter fits that passed the publish rule, with fit RMSE and uncertainty),
**Observed cells** (mean position of the observing devices plus a circle of their RMS spread, labelled "NOT an antenna
sector"), **Alerts** (position = mean of the reporting phones) and **Mobile-rogue tracks**. Cell-database fallback
positions are excluded.

### Real-data evaluation (kept separate from simulator results)
```fish
.venv/bin/python -m rtr_live eval-real --out data/live_eval                                   # alert precision only
.venv/bin/python -m rtr_live eval-real --known-incidents known.csv --out data/live_eval       # + recall and latency
```
Two independent kinds of real evidence, never merged with each other or with simulator numbers:
* **Analyst verdicts** on alerts give precision (over reviewed alerts only) and alerts per day.
* An **independent known-incidents file**, for example an authorised red-team or test-lab log, gives recall, missed
  incidents and time to alert:
  `incident_id,technology,mcc,mnc,cell_id,start_utc,end_utc,source` (UTC timestamps with `Z`).
  Without it, missed detections on real data are reported as **unknown**, never as zero.

Output: `real_eval.json` (with `"data_kind": "real"`) and `real_eval.md`. Simulator evaluation output carries
`"data_kind": "simulator"`.

### Simulator replay (SIM→LIVE regression)
```fish
.venv/bin/python -m rtr_sim generate --out data/sim --seed 7
.venv/bin/python -m rtr_live replay-sim data/sim/run_seed7 --speed 10    # 10x real time; labels are never sent
```
Pick "Simulator replay" on the map to watch it. Replayed rows are `source_type=simulator`.

### Export for analysis
```fish
.venv/bin/python -m rtr_live export --out data/live_export
```
`<source_type>/features.parquet` (model-facing only), `eval.parquet` (identity, clocks, location, provenance),
`neighbours.parquet`, and `manifest.json` with SHA-256 hashes. Quarantined reports are excluded from features.

## 3. API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | none | status, `server_time_ms` (collectors sync their clock offset from it) |
| GET | `/schema` | none | `measurement_v1` JSON Schema with column roles |
| POST | `/ingest/ue` | `ue` key + Ed25519 signature | batches: `termux_cellinfo_v1` or `measurement_v1` |
| POST | `/ingest/measurement-file?mapping=NAME` | `file` key | CSV body, `X-RTR-Batch-Id` header (idempotency) |
| GET | `/observations/recent` | `read` | latest rows (`since_key`, `source_type`) |
| GET | `/cells.geojson` | `read` | observed cells (mean device position, not tower position); with RTR-AI on, also `estimated_emitter` points and `emitter_link` lines (centroid → estimate) carrying `est_tx_lat`, `est_tx_lon`, `fit_rmse_m`, `pos_sigma_m`, `n_points`, `n_ta`; `bbox=` adds reference cells |
| GET | `/stream/observations` | `read` (`?key=`) | Server-Sent Events, one event per stored report |
| GET | `/provenance/{batch_id}` | `read` | batch hash, source, device, collector, clock skew, dead letters |
| GET | `/metrics` | `read` | Prometheus text: counts, counters, ingest latency quantiles |
| GET | `/map` | none (data needs `read`) | live map; MapLibre is bundled, no CDN at runtime |
| GET | `/collector/rtr_collector.py` | none | collector download, with `X-Content-SHA256` |
| GET | `/ai/status`, `/alerts`, `/alerts/{id}`, `/ai/scores/recent` | `read` | RTR-AI live scoring and alerts ([rtr_ai.md](rtr_ai.md)) |
| POST | `/alerts/{id}/status` | `analyst` | analyst verdict, stored as a real-world label for offline evaluation |

**Signed request (UE).** Headers `X-RTR-Key`, `X-RTR-Device`, `X-RTR-Timestamp` (ms), `X-RTR-Nonce` (8–64 chars),
`X-RTR-Signature` = base64 Ed25519 signature over
`"POST\n/ingest/ue\n{timestamp}\n{nonce}\n{sha256_hex(body bytes as sent)}"`. Body (optionally gzip):
`{"batch_id", "format", "items": [...], "device_clock_ms_at_send", "collector": {...}}`.

| Status | Meaning |
|---|---|
| 200 | `accepted`, `partial` (some items dead-lettered) or `duplicate` (same batch_id and items: nothing written) |
| 401 | bad/missing key or signature, or timestamp outside ±300 s (response carries `server_time_ms`) |
| 403 | wrong scope, device not enrolled/revoked, or format not allowed for the source type |
| 409 | replayed nonce, or batch_id reused with different items (logged as an integrity event) |
| 413 / 415 / 422 | size limits (body, decompressed, items), unsupported encoding/format, malformed body |
| 429 | rate limit per device (batches/min, items/min), with `Retry-After` |

## 4. Security notes
* **TLS.** Plain HTTP is for a trusted lab LAN only. For anything else, run with TLS, ideally mutual TLS:
  ```fish
  .venv/bin/python -m rtr_live serve --host 0.0.0.0 --ssl-certfile server.pem --ssl-keyfile server.key --ssl-ca-certs ca.pem
  ```
  ```sh
  python rtr_collector.py init --server https://<ip>:8787 --key <key> --ca-file ca.pem --client-cert phone.pem --client-key phone.key
  ```
  Python 3.13+ verifies certificates strictly: every certificate needs Subject/Authority Key Identifiers, the CA needs
  `keyUsage=keyCertSign`, the server certificate needs a `subjectAltName` with the IP or hostname. Example (Fish):
  ```fish
  openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout ca.key -out ca.pem -days 365 -subj "/CN=rtr-ca" \
      -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" -addext "subjectKeyIdentifier=hash"
  printf "basicConstraints=CA:FALSE\nsubjectAltName=IP:192.168.1.10\nsubjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid\n" > server.ext
  openssl req -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -keyout server.key -out server.csr -subj "/CN=rtr-server"
  openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out server.pem -days 365 -extfile server.ext
  ```
  Repeat the last two lines for each phone (`phone.key`/`phone.pem`) without the `subjectAltName` line.
  This flow is tested end to end (`tests/live/test_live_server.py::test_collector_mutual_tls`).
* **Keys.** API keys are 256-bit random tokens stored as SHA-256 hashes; the device private key never leaves the phone
  (`~/.rtr/collector.json`, mode 0600). Revoke with `rtr_live revoke --device-id ...` or `--source ...`.
* **Ingest-side attacks** are recorded in `integrity_events` (visible with `rtr_live status`): bad signatures, replays,
  rate limiting, oversized neighbour lists (> 64 cells in one report: rejected), report rates faster than 500 ms per
  stream (stored but `quarantined` and excluded from features), batch-id conflicts, and unknown adapter keys.
* **Attestation is not truth.** A valid signature proves which enrolled device sent a report, not that the radio values
  are true. Sybil and poisoning analysis remain necessary.

## 5. Clocks (why there are three)
| Field | Source | Used for |
|---|---|---|
| `timestamp_utc` | phone wall clock | evaluation only (time-of-run is a label proxy in RTR-SIM; real clocks also drift) |
| `device_monotonic_ns` + `device_boot_id` | Android `CLOCK_BOOTTIME` (counts deep sleep) | only differences: `dt_prev_ms` per device and subscription; a reboot resets the stream |
| `ingest_epoch_ms` | server | evaluation only |
| `clock_skew_ms`, `clock_quality` | phone clock at send vs server (ok ≤ 2 s, suspect ≤ 30 s, else bad) | evaluation and data quality |

Skew is measured from the batch's send time, not from report times, so a backlog uploaded hours later is not mistaken for a bad clock.

## 6. Known unknowns: check these on day one
* **Termux:API key names.** The adapter maps keys from Android's CellInfo getters with aliases. They were **not**
  verified against the Termux:API source (it could not be fetched from here). Run `capture` on the phone, copy the file
  to the laptop and run `.venv/bin/python -m rtr_live inspect-termux first.jsonl`. Any `unmapped_keys` show where an
  alias is needed; the server also logs them once per device as `adapter_unknown_keys`.
* **MNC leading zeros.** If Termux reports MNC as a number, "045" and "45" are indistinguishable; such rows carry
  `missing_reasons.mnc = from_integer_leading_zeros_ambiguous`.
* **Neighbour detail.** Many phones report neighbours with PCI/EARFCN/RSRP only; CID/TAC are usually unavailable (stored as NULL with a reason).
* **3G (WCDMA)** is accepted since contracts 1.1.0; check that your phone's Termux output gives `psc`/`uarfcn`/`rscp`
  (`inspect-termux` lists unmapped keys). **CDMA** cells are still outside `measurement_v1` and are dropped (counted
  in adapter notes).
* **Scanner exports.** The Quectel preset's TAC base and SINR scale are not confirmed for every module/firmware
  (see the presets table). Verify one known cell before relying on scanner data.

## 7. Measured capacity (evidence: `docs/evidence/live_loadtest_v0.1.json`)
1,000 enrolled devices, 3 signed gzip batches of 6 reports each, single uvicorn process with SQLite, **load generator on
the same 2-vCPU machine** (dedicated hardware will do better):

| Cadence per phone | Offered | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|
| 30 s (collector default) | 33 req/s | 4.0 ms | 9.6 ms | **16.3 ms** | 0 |
| 10 s | 100 req/s | 3.7 ms | 12.2 ms | **18.1 ms** | 0 |
| 5 s (uvloop/httptools) | 200 req/s | 3.6 ms | 15.9 ms | **27.5 ms** | 0 |
| 2 s (overload) | 500 req/s | 1.0 s | 10.7 s | 12.8 s | 0 |

The roadmap target (p99 < 50 ms with 1,000 UE streams) is met at realistic and 6× realistic load. The single process
saturates at about 140–150 requests/s (about 900 reports/s); beyond that, latency is queueing. The first attempt, at a
1 s cadence with signing inside the timed loop, gave p99 24 s, and is kept in the evidence file.

## 8. Not built yet (be explicit about this)
* Native Android (Kotlin) collector: the Termux collector is the working path; the `measurement_v1` ingest format is
  ready for a native app.
* PostgreSQL/PostGIS, Redis/Kafka, multi-process scaling: the rate limiter, stream state and SSE bus are in-process.
* Workstream B2/B3/B5: building/indoor data, terrain/DEM, ray tracing: not started.
* A6 operator calibration: needs two or more weeks of real data. Do not claim RTR-SIM realism until it exists.
* Detection is now built (RTR-AI, [rtr_ai.md](rtr_ai.md)), but it is measured on simulator data only. Real-world
  detection performance is unknown until analyst-labelled real incidents exist.

## 9. Responsible use
Collect only from devices you own or whose users gave informed consent. Reports contain location, which is personal
data: keep `location_decimals` coarse (default 4 ≈ 11 m; 3 ≈ 110 m), limit retention, and follow applicable law (for
example India's DPDP Act). The collector never reads IMSI, IMEI, phone numbers, SMS or calls, and nothing in RTR
transmits on cellular bands.
