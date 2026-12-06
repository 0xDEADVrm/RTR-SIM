
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rtr_sim.compare import compare_experiments


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def create_experiment(
    experiments_dir: Path,
    experiment_id: str,
    *,
    status: str = "completed",
    config_hash: str = "config-123",
    dataset_hash: str = "dataset-123",
    manifest_path: str = "run_seed42/manifest.json",
    run_dir: str = "run_seed42",
    files_sha256: dict | None = None,
) -> Path:
    """Create a small experiment fixture with verifiable dataset files."""
    experiment_dir = experiments_dir / experiment_id
    run_path = experiment_dir / run_dir
    run_path.mkdir(parents=True, exist_ok=True)

    dataset_files = {
        "observations.parquet": b"test-observations",
        "ground_truth/events.parquet": b"test-events",
    }

    actual_hashes = {}

    for relative_path, content in dataset_files.items():
        file_path = run_path / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)

        actual_hashes[relative_path] = hashlib.sha256(
            content
        ).hexdigest()

    if files_sha256 is None:
        files_sha256 = actual_hashes

    manifest = {
        "seed": 42,
        "rtr_sim_version": "0.2",
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
        "rows": {
            "observations.parquet": 2,
            "ground_truth/events.parquet": 1,
        },
        "validation_summary": {
            "pass": 5,
            "warn": 0,
            "fail": 0,
        },
        "schema_validation": {
            "validated": True,
            "n_valid": 2,
            "n_total": 2,
            "errors": [],
        },
        "files_sha256": files_sha256,
    }

    actual_manifest_path = experiment_dir / manifest_path
    write_json(actual_manifest_path, manifest)

    metadata = {
        "experiment_id": experiment_id,
        "status": status,
        "seed": 42,
        "config_hash": config_hash,
        "dataset_hash": dataset_hash,
        "run_dir": run_dir,
        "manifest": manifest_path,
    }

    write_json(experiment_dir / "experiment.json", metadata)

    return experiment_dir


def test_compare_two_completed_experiments(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    create_experiment(
        experiments_dir,
        "experiment-one",
        config_hash="config-123",
        dataset_hash="dataset-123",
    )

    create_experiment(
        experiments_dir,
        "experiment-two",
        config_hash="config-123",
        dataset_hash="dataset-456",
    )

    output = tmp_path / "comparison.json"

    report = compare_experiments(
        ["experiment-one", "experiment-two"],
        experiments_dir=experiments_dir,
        out=output,
    )

    assert report["experiment_count"] == 2
    assert report["same_configuration"] is True
    assert report["same_dataset"] is False
    assert len(report["experiments"]) == 2
    assert output.is_file()

    saved_report = json.loads(output.read_text(encoding="utf-8"))
    assert saved_report == report


def test_rejects_fewer_than_two_experiments(tmp_path):
    with pytest.raises(ValueError, match="At least two"):
        compare_experiments(
            ["experiment-one"],
            experiments_dir=tmp_path,
            out=tmp_path / "comparison.json",
        )


def test_rejects_duplicate_experiment_ids(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        compare_experiments(
            ["experiment-one", "experiment-one"],
            experiments_dir=tmp_path,
            out=tmp_path / "comparison.json",
        )


def test_rejects_incomplete_experiment(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    create_experiment(
        experiments_dir,
        "experiment-one",
        status="running",
    )

    create_experiment(
        experiments_dir,
        "experiment-two",
    )

    with pytest.raises(ValueError, match="not completed"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_missing_manifest(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
    )

    create_experiment(experiments_dir, "experiment-two")

    (experiment_dir / "run_seed42" / "manifest.json").unlink()

    with pytest.raises(FileNotFoundError, match="Required file"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_corrupted_manifest(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
    )

    create_experiment(experiments_dir, "experiment-two")

    (experiment_dir / "run_seed42" / "manifest.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid JSON"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_manifest_config_hash_mismatch(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
    )

    create_experiment(experiments_dir, "experiment-two")

    manifest_path = experiment_dir / "run_seed42" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["config_hash"] = "tampered-config-hash"
    write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="Configuration hash mismatch"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_manifest_dataset_hash_mismatch(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
    )

    create_experiment(experiments_dir, "experiment-two")

    manifest_path = experiment_dir / "run_seed42" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_hash"] = "tampered-dataset-hash"
    write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="Dataset hash mismatch"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_experiment_path_traversal(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    with pytest.raises(ValueError, match="experiment_id"):
        compare_experiments(
            ["../outside", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_manifest_path_traversal(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    create_experiment(
        experiments_dir,
        "experiment-one",
        manifest_path="../outside.json",
    )

    create_experiment(experiments_dir, "experiment-two")

    with pytest.raises(ValueError, match="Invalid manifest path"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_run_directory_path_traversal(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    create_experiment(
        experiments_dir,
        "experiment-one",
        run_dir="../outside",
    )

    create_experiment(experiments_dir, "experiment-two")

    with pytest.raises(ValueError, match="run directory"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_modified_dataset_file(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
    )

    create_experiment(experiments_dir, "experiment-two")

    dataset_file = (
        experiment_dir / "run_seed42" / "observations.parquet"
    )
    dataset_file.write_bytes(b"modified-observations")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_missing_dataset_file(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
    )

    create_experiment(experiments_dir, "experiment-two")

    dataset_file = (
        experiment_dir / "run_seed42" / "observations.parquet"
    )
    dataset_file.unlink()

    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_dataset_file_path_traversal(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
        files_sha256={
            "../outside.parquet": "a" * 64,
        },
    )

    create_experiment(experiments_dir, "experiment-two")

    with pytest.raises(ValueError, match="dataset file path"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_invalid_sha256_digest(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    create_experiment(
        experiments_dir,
        "experiment-one",
        files_sha256={
            "observations.parquet": "invalid-digest",
        },
    )

    create_experiment(experiments_dir, "experiment-two")

    with pytest.raises(ValueError, match="Invalid SHA-256 digest"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_rejects_missing_files_sha256_mapping(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    experiment_dir = create_experiment(
        experiments_dir,
        "experiment-one",
    )

    create_experiment(experiments_dir, "experiment-two")

    manifest_path = experiment_dir / "run_seed42" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("files_sha256")
    write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="files_sha256"):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=tmp_path / "comparison.json",
        )


def test_does_not_overwrite_existing_report(tmp_path):
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()

    create_experiment(experiments_dir, "experiment-one")
    create_experiment(experiments_dir, "experiment-two")

    output = tmp_path / "comparison.json"
    original_content = '{"preserve": true}\n'
    output.write_text(original_content, encoding="utf-8")

    with pytest.raises(FileExistsError):
        compare_experiments(
            ["experiment-one", "experiment-two"],
            experiments_dir=experiments_dir,
            out=output,
        )

    assert output.read_text(encoding="utf-8") == original_content
