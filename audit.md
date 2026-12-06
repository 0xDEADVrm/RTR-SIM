# RTR-SIM validation report

pass 21 · warn 4 · fail 0

Ranges are engineering plausibility bands, not measured ground truth.

| status | check | value | expected | note |
|---|---|---|---|---|
| PASS | lte_rsrp_median_dbm | -84.0 | [-105.0, -70.0] |  |
| PASS | lte_rsrp_p05_dbm | -105.0 | [-125.0, -85.0] |  |
| PASS | lte_rsrp_p95_dbm | -57.0 | [-75.0, -45.0] |  |
| PASS | lte_rsrq_median_db | -10.0 | [-14.0, -8.0] |  |
| PASS | mean_neighbours_per_obs | 5.213 | [3.0, 7.0] |  |
| PASS | handovers_per_h_stationary_median | 0.0 | [0.0, 3.0] |  |
| PASS | handovers_per_h_pedestrian_median | 21.997 | [3.0, 60.0] |  |
| PASS | handovers_per_h_vehicle_median | 92.987 | [40.0, 300.0] |  |
| PASS | pingpong_rate | 0.02 | [0.0, 0.15] |  |
| PASS | rsrp_vs_log10_distance_slope | -33.132 | [-50.0, -12.0] |  |
| PASS | stationary_rsrp_lag1_autocorr | 0.904 | [0.4, 1.0] |  |
| PASS | rsrp_lag1_autocorr_by_mobility | {"pedestrian": 0.925, "stationary": 0.904, "vehicle": 0.779} | informational |  |
| PASS | normal_rsrp_ks_first_vs_second_half | 0.011 | [0.0, 0.1] |  |
| PASS | rsrp_rsrq_spearman | 0.447 | [0.0, 1.0] |  |
| PASS | missing_values_have_reasons | True | all nulls explained |  |
| PASS | split_rows_disjoint | 0 | 0 shared rows |  |
| PASS | temporal_embargo_respected | {"train->val": 240.3, "val->test": 240.1} | >= 120.0s between splits |  |
| PASS | no_event_spans_splits | 0 | 0 events in >1 split |  |
| PASS | train_has_attack_and_benign_classes | anomalous_benign,normal,simulated_malicious | malicious + benign present |  |
| WARN | val_has_attack_and_benign_classes | normal,simulated_malicious | malicious + benign present | missing: ['anomalous_benign'] |
| WARN | test_has_attack_and_benign_classes | normal,reporter_integrity,simulated_malicious | malicious + benign present | missing: ['anomalous_benign'] |
| WARN | random_row_split_neighbour_leakage | 0.969 | informational | 97% of randomly-split test rows have a same-device train row within 30s: never evaluate on random row splits |
| PASS | time_separability_simulated_malicious | 0.697 | < 0.85 |  |
| PASS | time_separability_anomalous_benign | 0.782 | < 0.85 |  |
| WARN | time_separability_reporter_integrity | 0.919 | < 0.85 | exclude timestamp / time-of-run from model features |
