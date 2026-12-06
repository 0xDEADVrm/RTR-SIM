import json

import numpy as np


def test_missing_stays_null_not_zero(ds):
    o = ds.observations
    # 0 is a legal RSSNR (dB), so only check fields where 0 is physically impossible
    for c in ["rsrp_dbm", "rssi_dbm", "latitude", "longitude", "accuracy_m"]:
        assert not (o[c] == 0).any(), c
    assert o.rsrq_db.isna().any() and o.rssnr_db.isna().any() and o.latitude.isna().any()


def test_missing_has_reason(ds):
    o = ds.observations
    lte = o[o.technology == "LTE"]
    r = lte.missing_reasons.map(json.loads)
    assert (r[lte.rsrq_db.isna()].map(lambda d: "rsrq_db" in d)).all()
    assert (r[lte.rssnr_db.isna()].map(lambda d: "rssnr_db" in d)).all()
    assert (r[lte.latitude.isna()].map(lambda d: "location" in d)).all()


def test_rat_field_consistency(ds):
    o = ds.observations
    lte, gsm = o[o.technology == "LTE"], o[o.technology == "GSM"]
    assert lte.tac.notna().all() and lte.pci.notna().all() and lte.lac.isna().all()
    assert gsm.lac.notna().all() and gsm.rsrp_dbm.isna().all() and gsm.rssi_dbm.notna().all()


def test_timestamps_utc_and_in_range(ds):
    ts = ds.observations.timestamp
    assert str(ts.dt.tz) == "UTC"
    assert (ts.max() - ts.min()).total_seconds() < ds.config.duration_s + 15
