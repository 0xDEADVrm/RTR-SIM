
import json

import pytest

from rtr_sim.config import SimConfig
from rtr_sim.experiment import run_experiment


def small_cfg(seed=2027, **kw):
    base = dict(
        seed=seed,
        n_sites=30,
        n_devices=80,
        duration_s=1800,
        interval_s=10,
        city_radius_m=1300,
    )
    base.update(kw)
    return SimConfig(**base)


def test_experiment_completes_and_writes_metadata(tmp_path):
    run_dir = run_experiment(
        cfg=small_cfg(),
        experiment_id="test-baseline",
        out_dir=tmp_path,
    )

    experiment_dir = tmp_path / "test-baseline"
    metadata_path = experiment_dir / "experiment.json"

    assert run_dir.exists()
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "validation_report.json").exists()
    assert metadata_path.exists()

    metadata = json.loads(metadata_path.read_text())

    assert metadata["experiment_id"] == "test-baseline"
    assert metadata["status"] == "completed"
    assert metadata["seed"] == 2027
    assert metadata["config_hash"]
    assert metadata["dataset_hash"]
    assert metadata["run_dir"] == run_dir.name


def test_existing_experiment_is_not_overwritten(tmp_path):
    run_experiment(
        cfg=small_cfg(),
        experiment_id="collision-test",
        out_dir=tmp_path,
    )

    with pytest.raises(FileExistsError):
        run_experiment(
            cfg=small_cfg(seed=2028),
            experiment_id="collision-test",
            out_dir=tmp_path,
        )


@pytest.mark.parametrize(
    "experiment_id",
    ["", "../outside", "with spaces", "-invalid", "invalid/id"],
)
def test_invalid_experiment_ids_are_rejected(tmp_path, experiment_id):
    with pytest.raises(ValueError):
        run_experiment(
            cfg=small_cfg(),
            experiment_id=experiment_id,
            out_dir=tmp_path,
        )


def test_ground_truth_remains_separate(tmp_path):
    run_dir = run_experiment(
        cfg=small_cfg(),
        experiment_id="ground-truth-test",
        out_dir=tmp_path,
    )

    assert (run_dir / "observations.parquet").exists()
    assert (
        run_dir / "ground_truth" / "observation_labels.parquet"
    ).exists()
    assert not (run_dir / "observations_with_labels.parquet").exists()
