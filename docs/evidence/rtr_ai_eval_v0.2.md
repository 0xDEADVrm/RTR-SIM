# RTR-AI evaluation on RTR-SIM (EP-S, held-out seeds)

> Synthetic RTR-SIM data only. Not evidence of real-world detection performance.

Split: train [1, 2, 3, 4], val [5, 6], test [7, 8]. Thresholds set on validation normal reports at FPR 1%.

## Report level: noisy_or

| class | PR-AUC | prevalence | recall at threshold |
|---|---|---|---|
| simulated_malicious | 0.268 | 0.0238 | 0.2633 |
| reporter_integrity | 0.979 | 0.0084 | 1.0 |

Normal false-positive rate on test: 0.008; benign-anomaly alarm rate: 0.0316.

| scenario | reports | alarm rate | alarm rate (camped on rogue) |
|---|---|---|---|
| cell_outage | 699 | 0.0086 |  |
| cloned_parameters | 715 | 0.2937 | 0.945 |
| congestion_surge | 560 | 0.0036 |  |
| coverage_disturbance | 467 | 0.0043 |  |
| downgrade_like | 559 | 0.4812 | 0.8133 |
| evasive_clone | 448 | 0.067 | 0.181 |
| maintenance | 1466 | 0.0716 |  |
| mobile_anomaly | 295 | 0.0746 | 0.1714 |
| new_site | 636 | 0.0094 |  |
| normal | 78217 | 0.008 |  |
| reporting_poisoning | 715 | 1.0 |  |

## Report level: learned_fusion

| class | PR-AUC | prevalence | recall at threshold |
|---|---|---|---|
| simulated_malicious | 0.32 | 0.0238 | 0.3173 |
| reporter_integrity | 0.979 | 0.0084 | 1.0 |

Normal false-positive rate on test: 0.0075; benign-anomaly alarm rate: 0.0368.

| scenario | reports | alarm rate | alarm rate (camped on rogue) |
|---|---|---|---|
| cell_outage | 699 | 0.0 |  |
| cloned_parameters | 715 | 0.3385 | 0.9679 |
| congestion_surge | 560 | 0.0125 |  |
| coverage_disturbance | 467 | 0.0021 |  |
| downgrade_like | 559 | 0.5098 | 0.8178 |
| evasive_clone | 448 | 0.1496 | 0.5 |
| maintenance | 1466 | 0.0846 |  |
| mobile_anomaly | 295 | 0.1559 | 0.3905 |
| new_site | 636 | 0.0142 |  |
| normal | 78217 | 0.0075 |  |
| reporting_poisoning | 715 | 1.0 |  |

## Incident level (what an analyst sees live)

Level: high (>= 0.7 and >= 2 independent elevated devices).

| scenario | events | detected | median latency (s) |
|---|---|---|---|
| cloned_parameters | 2 | 2 | 9 |
| downgrade_like | 2 | 2 | 11 |
| evasive_clone | 2 | 1 | 218 |
| mobile_anomaly | 2 | 1 | 108 |
| reporting_poisoning | 2 | 2 | 10 |

High-level incidents on cells not involved in any malicious/reporter event: 12 in 2.0 h (5.999/h; infrastructure 12, reporter 0); 9 of them on cells created by benign events (new sites, maintenance re-tunes), which are genuinely new cells an analyst should verify.

Learned fusion S9 fit-on-train-only check: {'fit_on_train_only': True}. simulator-calibrated: not validated on real data.

Engine throughput: 0.38 ms per report (single thread, all detectors + Isolation Forest).
