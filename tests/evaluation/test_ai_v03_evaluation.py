"""v0.3 evaluation pieces: gate S8 on every new detector's evidence, the elevated-level / localization outputs of
evaluate-sim, and the v0.2 -> v0.3 comparison."""
import copy
import json
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

SMALL = dict(n_sites=20, n_devices=50, duration_s=2400, city_radius_m=1100)


@pytest.fixture(scope="module")
def run():
    from rtr_ai.evaluate import REALISTIC
    from rtr_sim.config import SimConfig
    from rtr_sim.generator import generate
    return generate(SimConfig(seed=21, **SMALL, **REALISTIC))


def test_gate_s8_holds_for_each_new_detector(run):
    """Deleting all later reports never changes an earlier report's evidence, detector by detector (emitter fits,
    the 30 s identity window, quality baselines and RAT chains are all built from the past only)."""
    from rtr_ai.engine import Engine, EngineConfig, reports_from_sim
    from rtr_ai.reference import ReferenceIndex
    from rtr_sim.evaluation import check_causality
    obs, nbs = run.observations, run.neighbours
    ref = ReferenceIndex.from_sim(run.reference_cells)
    names = ["signal", "duplicate_identity", "overshadow", "downgrade", "mobility"]

    def feature_fn(frame):
        e = Engine(EngineConfig(ml_enabled=False), ref)
        out = {r.key: e.process(r) for r in reports_from_sim(frame, nbs[nbs.observation_id.isin(frame.observation_id)])}
        rows = [out[k] for k in frame.observation_id]
        return pd.DataFrame({n: [x.evidence[n].score if x.evidence[n].available else np.nan for x in rows] for n in names}
                            | {"risk": [x.risk for x in rows]}, index=frame.index)
    res = check_causality(obs, feature_fn, time_col="timestamp", n_cuts=2, seed=9)
    assert res == {n: True for n in names + ["risk"]}


def test_evaluate_reports_elevated_level_localization_and_compares(run):
    from rtr_ai.evaluate import compare, evaluate, markdown
    res, fusion = evaluate(seeds=range(31, 35), train=(31, 32), val=(33,), test=(34,), sim=SMALL, fit_fusion=False)
    assert res["data_kind"] == "simulator"
    assert {"by_scenario", "false_alarm_incidents"} <= set(res["incident_level_elevated"])
    fr = res["incident_level_noisy_or"]["framing"]                      # v0.3.1: framed legitimate cells are counted
    assert fr["poisoning_events"] >= 1 and 0 <= fr["framed_cell_alerted"] <= fr["poisoning_events"]
    loc = res["emitter_localization"]["test_seeds"][34]
    assert loc["cells"] > 0 and loc["median_error_m"] is not None and loc["mean_device_position_median_error_m"] is not None
    md = markdown(res)
    assert "Emitter localization" in md and "Elevated level" in md and "Framing:" in md
    same = json.loads(json.dumps(res, default=str))
    table = compare(same, same)
    assert "| high |" in table and "| elevated |" in table
    other = copy.deepcopy(same)
    other["split"]["test"] = [99]
    assert compare(same, other).startswith("Not comparable")
