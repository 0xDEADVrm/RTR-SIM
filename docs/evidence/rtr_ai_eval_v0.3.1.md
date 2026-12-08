# RTR-AI evaluation on RTR-SIM (EP-S, held-out seeds)

> Synthetic RTR-SIM data only. Not evidence of real-world detection performance.

Split: train [1, 2, 3, 4], val [5, 6], test [7, 8]. Thresholds set on validation normal reports at FPR 1%.

## Report level: noisy_or

| class | PR-AUC | prevalence | recall at threshold |
|---|---|---|---|
| simulated_malicious | 0.269 | 0.0238 | 0.2677 |
| reporter_integrity | 0.979 | 0.0084 | 1.0 |

Normal false-positive rate on test: 0.0078; benign-anomaly alarm rate: 0.0308.

| scenario | reports | alarm rate | alarm rate (camped on rogue) |
|---|---|---|---|
| cell_outage | 699 | 0.0086 |  |
| cloned_parameters | 715 | 0.2937 | 0.945 |
| congestion_surge | 560 | 0.0036 |  |
| coverage_disturbance | 467 | 0.0021 |  |
| downgrade_like | 559 | 0.483 | 0.8133 |
| evasive_clone | 448 | 0.0759 | 0.1983 |
| maintenance | 1466 | 0.0703 |  |
| mobile_anomaly | 295 | 0.0881 | 0.2095 |
| new_site | 636 | 0.0094 |  |
| normal | 78217 | 0.0078 |  |
| reporting_poisoning | 715 | 1.0 |  |

## Report level: learned_fusion

| class | PR-AUC | prevalence | recall at threshold |
|---|---|---|---|
| simulated_malicious | 0.331 | 0.0238 | 0.3173 |
| reporter_integrity | 0.979 | 0.0084 | 1.0 |

Normal false-positive rate on test: 0.0074; benign-anomaly alarm rate: 0.0363.

| scenario | reports | alarm rate | alarm rate (camped on rogue) |
|---|---|---|---|
| cell_outage | 699 | 0.0 |  |
| cloned_parameters | 715 | 0.3343 | 0.9725 |
| congestion_surge | 560 | 0.0125 |  |
| coverage_disturbance | 467 | 0.0021 |  |
| downgrade_like | 559 | 0.5116 | 0.8178 |
| evasive_clone | 448 | 0.1496 | 0.5 |
| maintenance | 1466 | 0.0819 |  |
| mobile_anomaly | 295 | 0.1627 | 0.4095 |
| new_site | 636 | 0.0173 |  |
| normal | 78217 | 0.0074 |  |
| reporting_poisoning | 715 | 1.0 |  |

## Incident level (what an analyst sees live)

Level: high (>= 0.7 and >= 2 independent elevated devices).

| scenario | events | detected | median latency (s) |
|---|---|---|---|
| cloned_parameters | 2 | 2 | 9 |
| downgrade_like | 2 | 2 | 11 |
| evasive_clone | 2 | 1 | 218 |
| mobile_anomaly | 2 | 2 | 149 |
| reporting_poisoning | 2 | 2 | 10 |

High-level incidents on cells not involved in any malicious/reporter event: 12 in 2.0 h (5.999/h; infrastructure 12, reporter 0); 9 of them on cells created by benign events (new sites, maintenance re-tunes), which are genuinely new cells an analyst should verify.

Framing: the legitimate cell framed by a reporter-poisoning event also got a high infrastructure alert in 0 of 2 events (lower is better; these are false alarms on a legitimate cell that the false-alert count above does not include).


Elevated level (alert panel, noisy): cloned_parameters 2/2, downgrade_like 2/2, evasive_clone 2/2, mobile_anomaly 2/2, reporting_poisoning 2/2; false elevated alerts 194 in 2.0 h.

## Emitter localization (evaluation against simulator truth)

| test seed | cells | median error | 90th pct | mean device position median | 90th pct |
|---|---|---|---|---|---|
| 7 | 108 | 77.6 m | 255.1 m | 181.7 m | 294.7 m |
| 8 | 113 | 76.9 m | 209.6 m | 194.7 m | 289.3 m |

evaluation only: estimated transmitter vs ground-truth site position (sector antennas; RSRP only, the simulator emits no timing advance).

Learned fusion S9 fit-on-train-only check: {'fit_on_train_only': True}. simulator-calibrated: not validated on real data.

Engine throughput: 0.47 ms per report (single thread, all detectors + Isolation Forest).

## Change against rtr_ai_eval_v0.3.json

| level | scenario | before: detected | after: detected | before: median latency | after: median latency |
|---|---|---|---|---|---|
| high | cloned_parameters | 2/2 | 2/2 | 9 s | 9 s |
| high | downgrade_like | 2/2 | 2/2 | 11 s | 11 s |
| high | evasive_clone | 1/2 | 1/2 | 218 s | 218 s |
| high | mobile_anomaly | 2/2 | 2/2 | 149 s | 149 s |
| high | reporting_poisoning | 2/2 | 2/2 | 10 s | 10 s |
| high | false alerts | 12 | 12 | | |
| elevated | cloned_parameters | 2/2 | 2/2 | 9 s | 9 s |
| elevated | downgrade_like | 2/2 | 2/2 | 11 s | 11 s |
| elevated | evasive_clone | 2/2 | 2/2 | 115 s | 115 s |
| elevated | mobile_anomaly | 2/2 | 2/2 | 149 s | 149 s |
| elevated | reporting_poisoning | 2/2 | 2/2 | 10 s | 10 s |
| elevated | false alerts | 196 | 194 | | |
