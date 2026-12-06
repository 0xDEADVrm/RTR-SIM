"""Experiment management built around the existing RTR-SIM pipeline."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .config import SimConfig
from .export import export_dataset
from .generator import generate


_EXPERIMENT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def validate_experiment_id(experiment_id: str) -> str:
    """Validate and return a safe experiment identifier."""
    if not isinstance(experiment_id, str) or not _EXPERIMENT_ID_RE.fullmatch(
        experiment_id
    ):
        raise ValueError(
            "experiment_id must be 1-64 characters, start with a letter "
            "or digit, and contain only letters, digits, '.', '_' or '-'."
        )
    return experiment_id


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_metadata(path: Path, metadata: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_experiment(
    cfg: SimConfig,
    experiment_id: str,
    out_dir: str | Path,
    validate: bool = True,
) -> Path:
    """Run and export one experiment without overwriting existing results."""
    validate_experiment_id(experiment_id)

    output_root = Path(out_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    experiment_dir = output_root / experiment_id
    experiment_dir.mkdir(exist_ok=False)

    metadata_path = experiment_dir / "experiment.json"
    metadata = {
        "experiment_id": experiment_id,
        "status": "running",
        "created_at_utc": _utc_now(),
        "seed": cfg.seed,
        "config_hash": cfg.config_hash(),
    }

    try:
        _write_metadata(metadata_path, metadata)

        dataset = generate(cfg)
        run_dir = export_dataset(
            dataset,
            experiment_dir,
            validate=validate,
        )

        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        metadata.update({
            "status": "completed",
            "completed_at_utc": _utc_now(),
            "run_dir": str(run_dir.relative_to(experiment_dir)),
            "config_hash": manifest.get("config_hash"),
            "dataset_hash": manifest.get("dataset_hash"),
            "schema_validation": manifest.get("schema_validation"),
            "validation_report": str(
                (run_dir / "validation_report.json").relative_to(
                    experiment_dir
                )
            ),
            "manifest": str(manifest_path.relative_to(experiment_dir)),
        })

        _write_metadata(metadata_path, metadata)
        return run_dir

    except Exception as exc:
        metadata.update({
            "status": "failed",
            "failed_at_utc": _utc_now(),
            "error_type": type(exc).__name__,
            "error": str(exc),
        })

        try:
            _write_metadata(metadata_path, metadata)
        except OSError:
            pass

        raise
