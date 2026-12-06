"""Parquet export + manifest. Ground truth is written to a separate ground_truth/ folder."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import scipy

from . import __version__
from .generator import Dataset
from .quality import quality_report, report_markdown
from .validate import validate_dataset
from .validation import full_audit, report_markdown as val_md, report_to_dict


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export_dataset(ds: Dataset, out_dir: str | Path, validate: bool = True) -> Path:
    root = Path(out_dir) / f"run_seed{ds.config.seed}"
    (root / "ground_truth").mkdir(parents=True, exist_ok=True)
    (root / "reference").mkdir(exist_ok=True)
    layout = {
        "observations.parquet": ds.observations, "neighbour_observations.parquet": ds.neighbours,
        "ground_truth/observation_labels.parquet": ds.labels, "ground_truth/events.parquet": ds.events,
        "ground_truth/cells_truth.parquet": ds.cells_truth, "ground_truth/devices_truth.parquet": ds.devices_truth,
        "reference/reference_cells.parquet": ds.reference_cells,
        "ground_truth/network_relations.parquet": ds.relations,
    }
    for rel, df in layout.items():
        df.to_parquet(root / rel, engine="pyarrow", index=False)

    n_valid, errs = (validate_dataset(ds.observations, ds.neighbours) if validate else (None, []))
    rep = quality_report(ds)
    (root / "quality_report.json").write_text(json.dumps(rep, indent=2, default=float))
    (root / "quality_report.md").write_text(report_markdown(rep))
    checks = full_audit(ds)
    (root / "validation_report.md").write_text(val_md(checks))
    (root / "validation_report.json").write_text(json.dumps(report_to_dict(checks), indent=2, default=str))
    manifest = {
        "rtr_sim_version": __version__, "seed": ds.config.seed, "config_hash": ds.config.config_hash(),
        "config": json.loads(ds.config.model_dump_json()), "dataset_hash": ds.content_hash(),
        "rows": {rel: len(df) for rel, df in layout.items()},
        "files_sha256": {rel: _sha(root / rel) for rel in layout},
        "validation_summary": report_to_dict(checks)["summary"],
        "schema_validation": {"validated": validate, "n_valid": n_valid, "n_total": len(ds.observations), "errors": errs},
        "env": {"numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__, "scipy": scipy.__version__},
        "note": "ground_truth/ must never be used as model input; use only for RTR-EVAL.",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return root
