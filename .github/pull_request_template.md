## What changes

## Leakage and trust-boundary checklist (required for ingestion, adapters, features, splits)
- [ ] No new path from `ground_truth/` (SIM) or labels/incidents (LIVE) into ingestion or features.
- [ ] No absolute time, ingest time, device identity, location or cell identity added to a model-facing table
      (`rtr_contracts.separation.assert_model_facing` passes; new feature columns were added to `MODEL_FACING_COLUMNS` deliberately).
- [ ] No new timestamp/device/seed/region leakage path in splits (temporal embargo, device and region hold-outs still hold).
- [ ] Simulator and real data stay in separate tables/exports (`source_type`).
- [ ] Contract change? `measurement_v1.json` regenerated; breaking change approved by SIM and LIVE owners (semver MAJOR).
- [ ] Security: auth/signature/replay/rate-limit behaviour unchanged or covered by tests.

## Tests
- [ ] `python -m pytest -q` passes locally.

Reviewers: one engineer + one security/evaluation reviewer.
