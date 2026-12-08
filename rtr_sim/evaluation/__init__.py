"""Leakage-resistant evaluation protocols and dataset gates (EP-S primary; EP-X across seeds; EP-T same-network)."""
from .gates import GateResult, gate_markdown, gate_report, run_evaluation_gates
from .mutation import check_causality, check_fit_isolation
from .splits import (CoverageError, Materialized, SplitManifest, cross_scenario_split, cross_seed_split, materialize,
                     temporal_event_split)

__all__ = ["CoverageError", "GateResult", "Materialized", "SplitManifest", "check_causality", "check_fit_isolation",
           "cross_scenario_split", "cross_seed_split", "gate_markdown", "gate_report", "materialize",
           "run_evaluation_gates", "temporal_event_split"]
