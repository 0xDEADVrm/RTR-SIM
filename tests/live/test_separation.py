import pandas as pd
import pytest

from rtr_contracts.schema import MODEL_FACING_COLUMNS
from rtr_contracts.separation import SIM_GROUND_TRUTH, SeparationError, assert_model_facing, offending_columns, to_model_facing


def test_allowed_columns_pass():
    assert_model_facing(pd.DataFrame(columns=MODEL_FACING_COLUMNS))


@pytest.mark.parametrize("col", sorted(SIM_GROUND_TRUTH) + ["timestamp_utc", "timestamp", "ingest_epoch_ms", "device_id",
                                                             "latitude", "cell_id", "record_key", "clock_skew_ms",
                                                             "device_monotonic_ns", "label_x", "true_position", "gt_scenario"])
def test_forbidden_columns_rejected(col):
    with pytest.raises(SeparationError):
        assert_model_facing(pd.DataFrame(columns=["rsrp_dbm", col]))


def test_strict_mode_rejects_unlisted_columns_and_helper_drops_them():
    df = pd.DataFrame({"rsrp_dbm": [-90], "my_new_feature": [1], "event_id": ["e"]})
    assert offending_columns(df.columns) == ["event_id", "my_new_feature"]
    assert offending_columns(df.columns, strict=False) == ["event_id"]
    assert list(to_model_facing(df).columns) == ["rsrp_dbm"]
