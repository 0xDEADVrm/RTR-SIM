"""Model-facing feature separation, enforced in code (roadmap C5)."""
from __future__ import annotations

import pandas as pd

from .schema import EVAL_ONLY_COLUMNS, KEY_COLUMNS, MODEL_FACING_COLUMNS

# Ground-truth names RTR-SIM can emit (ground_truth/*) plus label-like names that must never be features.
SIM_GROUND_TRUTH = {"label_class", "event_id", "is_rogue", "serving_is_rogue", "rogue_in_neighbours", "scenario",
                    "is_sybil", "role", "ev_code", "ground_truth", "true_x_m", "true_y_m", "true_cell_id",
                    "rrc_connected", "seed", "cls", "class", "label", "y_true", "incident_id", "confirmed"}
FORBIDDEN_FEATURE_COLUMNS = (SIM_GROUND_TRUTH | set(EVAL_ONLY_COLUMNS) | set(KEY_COLUMNS)
                             | {"timestamp", "ingest_time", "utc_epoch_ms", "t_abs", "time_of_run", "hour"})
FORBIDDEN_PREFIXES = ("gt_", "truth_", "label", "true_")


class SeparationError(AssertionError):
    """A column that must not reach a model was found in a feature table."""


def offending_columns(columns, *, strict: bool = True) -> list[str]:
    cols = list(columns)
    bad = {c for c in cols if c in FORBIDDEN_FEATURE_COLUMNS or c.startswith(FORBIDDEN_PREFIXES)}
    if strict:                       # anything not deliberately allow-listed is rejected too
        bad |= {c for c in cols if c not in MODEL_FACING_COLUMNS}
    return sorted(bad)


def assert_model_facing(df: pd.DataFrame, *, strict: bool = True) -> pd.DataFrame:
    bad = offending_columns(df.columns, strict=strict)
    if bad:
        raise SeparationError(f"columns not allowed in a model-facing table: {bad}")
    return df


def to_model_facing(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only allow-listed feature columns (safe default for callers holding a mixed table)."""
    return df[[c for c in df.columns if c in MODEL_FACING_COLUMNS]].copy()
