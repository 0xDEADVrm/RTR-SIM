
"""Compare completed RTR-SIM experiments and verify their integrity."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .experiment import validate_experiment_id


_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}\Z")


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Required file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")

    return data


def _resolve_inside(base: Path, relative: str, description: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Missing or invalid {description}.")

    candidate = (base / relative).resolve()
    if not candidate.is_relative_to(base.resolve()):
        raise ValueError(f"Invalid {description}: path escapes its directory.")

    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_dataset_files(run_dir: Path, manifest: dict, experiment_id: str) -> None:
    files = manifest.get("files_sha256")

    if not isinstance(files, dict) or not files:
        raise ValueError(
            f"Missing or invalid files_sha256 mapping: {experiment_id}"
        )

    for relative_path, expected_digest in files.items():
        file_path = _resolve_inside(
            run_dir,
            relative_path,
            f"dataset file path for '{experiment_id}'",
        )

        if not isinstance(expected_digest, str) or not _SHA256_RE.fullmatch(
            expected_digest
        ):
            raise ValueError(
                f"Invalid SHA-256 digest for '{experiment_id}': "
                f"{relative_path}"
            )

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found for '{experiment_id}': {file_path}"
            )

        actual_digest = _sha256(file_path)
        if actual_digest.lower() != expected_digest.lower():
            raise ValueError(
                f"SHA-256 mismatch for '{experiment_id}': {relative_path}"
            )


def compare_experiments(
    experiment_ids: list[str],
    experiments_dir: str | Path = "experiments",
    out: str | Path = "comparison.json",
) -> dict:
    """Compare completed experiments after verifying their dataset files."""
    if len(experiment_ids) < 2:
        raise ValueError("At least two experiment IDs are required.")

    for experiment_id in experiment_ids:
        validate_experiment_id(experiment_id)

    if len(set(experiment_ids)) != len(experiment_ids):
        raise ValueError("Experiment IDs must be unique.")

    root = Path(experiments_dir).resolve()
    results = []

    for experiment_id in experiment_ids:
        experiment_dir = _resolve_inside(
            root,
            experiment_id,
            f"experiment ID '{experiment_id}'",
        )

        metadata_path = experiment_dir / "experiment.json"
        metadata = _read_json(metadata_path)

        if metadata.get("experiment_id") != experiment_id:
            raise ValueError(f"Experiment ID mismatch: {metadata_path}")

        if metadata.get("status") != "completed":
            raise ValueError(f"Experiment '{experiment_id}' is not completed.")

        run_dir_relative = metadata.get("run_dir")
        run_dir = _resolve_inside(
            experiment_dir,
            run_dir_relative,
            f"run directory for '{experiment_id}'",
        )

        if not run_dir.is_dir():
            raise FileNotFoundError(
                f"Run directory not found for '{experiment_id}': {run_dir}"
            )

        manifest_relative = metadata.get("manifest")
        manifest_path = _resolve_inside(
            experiment_dir,
            manifest_relative,
            f"manifest path for '{experiment_id}'",
        )

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {manifest_path}"
            )

        if not manifest_path.is_relative_to(run_dir):
            raise ValueError(
                f"Invalid manifest path for '{experiment_id}': "
                "manifest must be inside its run directory."
            )

        manifest = _read_json(manifest_path)

        if manifest.get("config_hash") != metadata.get("config_hash"):
            raise ValueError(f"Configuration hash mismatch: {experiment_id}")

        if manifest.get("dataset_hash") != metadata.get("dataset_hash"):
            raise ValueError(f"Dataset hash mismatch: {experiment_id}")

        _verify_dataset_files(run_dir, manifest, experiment_id)

        results.append({
            "experiment_id": experiment_id,
            "status": metadata["status"],
            "seed": manifest.get("seed"),
            "rtr_sim_version": manifest.get("rtr_sim_version"),
            "config_hash": manifest.get("config_hash"),
            "dataset_hash": manifest.get("dataset_hash"),
            "rows": manifest.get("rows", {}),
            "validation_summary": manifest.get("validation_summary", {}),
            "schema_validation": manifest.get("schema_validation", {}),
        })

    config_hashes = {item["config_hash"] for item in results}
    dataset_hashes = {item["dataset_hash"] for item in results}

    report = {
        "comparison_version": "1.1",
        "experiment_count": len(results),
        "same_configuration": len(config_hashes) == 1,
        "same_dataset": len(dataset_hashes) == 1,
        "experiments": results,
    }

    output_path = Path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation prevents overwriting an existing report, including
    # when another process creates it between the check and the write.
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")

    return report
