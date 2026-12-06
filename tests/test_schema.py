import pytest
from pydantic import ValidationError

from rtr_sim.schemas import Radio
from rtr_sim.validate import validate_dataset


def test_all_generated_observations_validate(ds):
    ok, errs = validate_dataset(ds.observations, ds.neighbours)
    assert errs == []
    assert ok == len(ds.observations)


def test_rat_specific_rules_enforced():
    with pytest.raises(ValidationError):   # LTE without PCI
        Radio(technology="LTE", mcc="404", mnc="45", tac=1, cell_id=1, earfcn=1650)
    with pytest.raises(ValidationError):   # GSM carrying LTE fields
        Radio(technology="GSM", mcc="404", mnc="45", lac=1, arfcn=10, cell_id=1, pci=5)


def test_observation_ids_unique(ds):
    assert ds.observations.observation_id.is_unique
