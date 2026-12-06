
"""RTR-SIM command-line interface."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import SimConfig
from .compare import compare_experiments
from .experiment import run_experiment
from .export import export_dataset
from .generator import generate
from .splits import make_seed_splits
from .validation import full_audit, report_markdown as val_md
from .validate import validate_dataset


def _csv_ints(value: str | list[int] | None) -> list[int]:
    """Parse comma-separated or whitespace-separated integer seeds."""
    if value is None:
        return []

    if isinstance(value, list):
        return [int(item) for item in value]

    return [
        int(item.strip())
        for item in value.replace(",", " ").split()
        if item.strip()
    ]


def build_parser() -> argparse.ArgumentParser:
    """Build and return the RTR-SIM argument parser."""
    parser = argparse.ArgumentParser(
        prog="rtr_sim",
        description="RTR-SIM simulation and validation framework",
    )

    subparsers = parser.add_subparsers(
        dest="cmd",
        required=True,
    )

    def add_common_arguments(command_parser):
        command_parser.add_argument(
            "--out",
            default="data",
            help="Output directory",
        )
        command_parser.add_argument(
            "--config",
            help="Path to simulation JSON configuration",
        )
        command_parser.add_argument(
            "--sites",
            type=int,
            default=None,
        )
        command_parser.add_argument(
            "--devices",
            type=int,
            default=None,
        )
        command_parser.add_argument(
            "--duration",
            type=int,
            default=None,
        )
        command_parser.add_argument(
            "--no-validate",
            action="store_true",
        )
        command_parser.add_argument(
            "--preset",
            choices=["standard", "stress"],
            default=None,
        )

    # Generate command
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate one simulation dataset",
    )
    add_common_arguments(generate_parser)
    generate_parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    # Suite command
    suite_parser = subparsers.add_parser(
        "suite",
        help="Generate multiple simulation datasets",
    )
    add_common_arguments(suite_parser)

    suite_parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds to generate, for example --seeds 11 12 13",
    )
    suite_parser.add_argument(
        "--train-seeds",
        default=None,
        help="Legacy comma-separated training seeds",
    )
    suite_parser.add_argument(
        "--val-seeds",
        default=None,
        help="Legacy comma-separated validation seeds",
    )
    suite_parser.add_argument(
        "--test-seeds",
        default=None,
        help="Legacy comma-separated test seeds",
    )

    # Audit command
    audit_parser = subparsers.add_parser(
        "audit",
        help="Run cross-seed dataset audit",
    )
    add_common_arguments(audit_parser)
    audit_parser.add_argument(
        "--seeds",
        default="1,2,3",
        help="Comma-separated seeds",
    )

    # Experiment command
    experiment_parser = subparsers.add_parser(
        "experiment",
        help="Run and register an experiment",
    )
    add_common_arguments(experiment_parser)
    experiment_parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )
    experiment_parser.add_argument(
        "--id",
        required=True,
        help="Experiment identifier",
    )

    # Compare command
    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare completed experiments",
    )
    compare_parser.add_argument(
        "experiment_ids",
        nargs="+",
        help="Experiment IDs to compare",
    )
    compare_parser.add_argument(
        "--experiments-dir",
        default="experiments",
    )
    compare_parser.add_argument(
        "--out",
        default="comparison.json",
    )

    # Validate command
    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate an existing simulation run",
    )
    validate_parser.add_argument(
        "run_dir",
        help="Path to the run directory",
    )

    return parser


def _build_config(args, seed: int | None = None) -> SimConfig:
    """Build configuration while preserving JSON values and nested objects."""
    config_data = {}

    if getattr(args, "config", None):
        config_path = Path(args.config)

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}"
            )

        config_data = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if not isinstance(config_data, dict):
            raise ValueError(
                "Configuration file must contain a JSON object."
            )

    # Apply only explicitly supplied CLI overrides.
    overrides = {
        "sites": "n_sites",
        "devices": "n_devices",
        "duration": "duration_s",
    }

    for argument, config_key in overrides.items():
        value = getattr(args, argument, None)

        if value is not None:
            config_data[config_key] = value

    preset = getattr(args, "preset", None)

    if preset is not None:
        config_data["preset"] = preset

    selected_seed = seed

    if selected_seed is None:
        selected_seed = getattr(args, "seed", None)

    if selected_seed is not None:
        config_data["seed"] = selected_seed
    elif "seed" not in config_data:
        config_data["seed"] = 42

    # Preserve scenarios and nested configuration supplied by JSON.
    return SimConfig.model_validate(config_data)


def _run(
    cfg: SimConfig,
    out: str | Path,
    validate: bool = True,
) -> Path:
    """Generate and export one dataset."""
    dataset = generate(cfg)

    run_dir = export_dataset(
        dataset,
        out,
        validate=validate,
    )

    print(
        f"[seed {cfg.seed}] "
        f"{len(dataset.observations):,} observations -> {run_dir}"
    )

    print(
        dataset.labels.label_class.value_counts().to_string()
    )

    return run_dir


def _run_suite(args) -> dict:
    """Generate a suite after checking all requested output paths."""
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.seeds is not None:
        seeds = list(args.seeds)

        if not seeds:
            raise ValueError("At least one seed is required.")

        if len(seeds) != len(set(seeds)):
            raise ValueError("Suite seeds must be unique.")

        splits = {"all": seeds}

    else:
        train_seeds = _csv_ints(args.train_seeds or "1,2,3")
        val_seeds = _csv_ints(args.val_seeds or "4")
        test_seeds = _csv_ints(args.test_seeds or "5,6")

        splits = make_seed_splits(
            train_seeds,
            val_seeds,
            test_seeds,
        )

        seeds = (
            train_seeds
            + val_seeds
            + test_seeds
        )

        if len(seeds) != len(set(seeds)):
            raise ValueError("Suite seeds must be unique.")

    # Preflight all output directories before generating anything.
    existing = [
        output_dir / f"run_seed{seed}"
        for seed in seeds
        if (output_dir / f"run_seed{seed}").exists()
    ]

    if existing:
        paths = ", ".join(str(path) for path in existing)

        raise FileExistsError(
            f"Suite output directories already exist: {paths}"
        )

    for current_seed in seeds:
        cfg = _build_config(args, seed=current_seed)

        _run(
            cfg,
            output_dir,
            validate=not args.no_validate,
        )

    splits_path = output_dir / "splits.json"

    splits_path.write_text(
        json.dumps(splits, indent=2) + "\n",
        encoding="utf-8",
    )

    print("splits:", splits)

    return splits


def _run_audit(args) -> None:
    """Generate multiple datasets and perform a cross-seed audit."""
    seeds = _csv_ints(args.seeds)

    if not seeds:
        raise ValueError("At least one audit seed is required.")

    if len(seeds) != len(set(seeds)):
        raise ValueError("Audit seeds must be unique.")

    datasets = {
        current_seed: generate(
            _build_config(args, seed=current_seed)
        )
        for current_seed in seeds
    }

    primary_seed = seeds[0]

    additional_datasets = {
        seed: dataset
        for seed, dataset in datasets.items()
        if seed != primary_seed
    }

    checks = full_audit(
        datasets[primary_seed],
        additional_datasets or None,
    )

    report = val_md(
        checks,
        f"RTR-SIM audit (seeds {seeds})",
    )

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "audit_report.md"

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    print(report)
    print(f"\nAudit report saved to: {report_path}")


def _run_validation(run_dir: str | Path) -> dict:
    """Validate a run directory and return a JSON-compatible summary."""
    root = Path(run_dir)

    if not root.is_dir():
        raise FileNotFoundError(
            f"Run directory not found: {root}"
        )

    observations_path = root / "observations.parquet"
    neighbours_path = root / "neighbour_observations.parquet"

    if not observations_path.is_file():
        raise FileNotFoundError(
            f"Observations file not found: {observations_path}"
        )

    if not neighbours_path.is_file():
        raise FileNotFoundError(
            f"Neighbour observations file not found: {neighbours_path}"
        )

    observations = pd.read_parquet(observations_path)
    neighbours = pd.read_parquet(neighbours_path)

    n_total = len(observations)

    n_valid, errors = validate_dataset(
        observations,
        neighbours,
    )

    result = {
        "run_dir": str(root),
        "n_total": n_total,
        "n_valid": n_valid,
        "n_invalid": n_total - n_valid,
        "errors": errors,
    }

    print(
        json.dumps(
            result,
            indent=2,
        )
    )

    return result


def main(argv=None):
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "generate":
        cfg = _build_config(args)

        return _run(
            cfg,
            args.out,
            validate=not args.no_validate,
        )

    if args.cmd == "suite":
        return _run_suite(args)

    if args.cmd == "audit":
        return _run_audit(args)

    if args.cmd == "experiment":
        cfg = _build_config(args)

        run_dir = run_experiment(
            cfg=cfg,
            experiment_id=args.id,
            out_dir=args.out,
            validate=not args.no_validate,
        )

        print(
            f"[experiment {args.id}] completed -> {run_dir}"
        )

        return run_dir

    if args.cmd == "compare":
        report = compare_experiments(
            experiment_ids=args.experiment_ids,
            experiments_dir=args.experiments_dir,
            out=args.out,
        )

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        return report

    if args.cmd == "validate":
        return _run_validation(args.run_dir)

    parser.error(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
