# RTR-AI evaluation on RTR-SIM (EP-S, held-out seeds)

> Synthetic RTR-SIM data only. Not evidence of real-world detection performance.

Split: train [1, 2, 3, 4], val [5, 6], test [7, 8]. Thresholds set on validation normal reports at FPR 1%.

## Report level: noisy_or

| class | PR-AUC | prevalence | recall at threshold |
|---|---|---|---|
| simulated_malicious | 0.277 | 0.0238 | 0.2881 |
| reporter_integrity | 0.979 | 0.0084 | 1.0 |

Normal false-positive rate on test: 0.0088; benign-anomaly alarm rate: 0.0839.

| scenario | reports | alarm rate | alarm rate (camped on rogue) |
|---|---|---|---|
| cell_outage | 699 | 0.0057 |  |
| cloned_parameters | 715 | 0.2951 | 0.9541 |
| congestion_surge | 560 | 0.0036 |  |
| coverage_disturbance | 467 | 0.0086 |  |
| downgrade_like | 559 | 0.4794 | 0.8133 |
| evasive_clone | 448 | 0.0268 | 0.0517 |
| maintenance | 1466 | 0.0853 |  |
| mobile_anomaly | 295 | 0.3051 | 0.819 |
| new_site | 636 | 0.2925 |  |
| normal | 78217 | 0.0088 |  |
| reporting_poisoning | 715 | 1.0 |  |

## Report level: learned_fusion

| class | PR-AUC | prevalence | recall at threshold |
|---|---|---|---|
| simulated_malicious | 0.322 | 0.0238 | 0.3114 |
| reporter_integrity | 0.979 | 0.0084 | 1.0 |

Normal false-positive rate on test: 0.0099; benign-anomaly alarm rate: 0.0415.

| scenario | reports | alarm rate | alarm rate (camped on rogue) |
|---|---|---|---|
| cell_outage | 699 | 0.0 |  |
| cloned_parameters | 715 | 0.3245 | 0.9771 |
| congestion_surge | 560 | 0.0321 |  |
| coverage_disturbance | 467 | 0.0021 |  |
| downgrade_like | 559 | 0.5098 | 0.8178 |
| evasive_clone | 448 | 0.1362 | 0.4569 |
| maintenance | 1466 | 0.0716 |  |
| mobile_anomaly | 295 | 0.1695 | 0.4286 |
| new_site | 636 | 0.055 |  |
| normal | 78217 | 0.0099 |  |
| reporting_poisoning | 715 | 1.0 |  |

## Incident level (what an analyst sees live)

Level: high (>= 0.7 and >= 2 independent elevated devices).

| scenario | events | detected | median latency (s) |
|---|---|---|---|
| cloned_parameters | 2 | 2 | 9 |
| downgrade_like | 2 | 2 | 11 |
| evasive_clone | 2 | 0 | - |
| mobile_anomaly | 2 | 2 | 23 |
| reporting_poisoning | 2 | 2 | 10 |

High-level incidents on cells not involved in any malicious/reporter event: 15 in 2.0 h (7.499/h; infrastructure 15, reporter 0); 12 of them on cells created by benign events (new sites, maintenance re-tunes), which are genuinely new cells an analyst should verify.

Learned fusion S9 fit-on-train-only check: {'fit_on_train_only': True}. simulator-calibrated: not validated on real data.

Engine throughput: 0.34 ms per report (single thread, all detectors + Isolation Forest).
