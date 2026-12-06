
"""Benchmark RTR-SIM dataset validation and export results as JSON."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rtr_sim.validate import validate_dataset


def benchmark(
    run_dir: Path,
    limit: int | None = None,
) -> dict:
    """Load a dataset, benchmark validation, and return a JSON-ready report."""

    observations_path = run_dir / "observations.parquet"
    neighbours_path = run_dir / "neighbour_observations.parquet"

    for path in (observations_path, neighbours_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {path}")

    obs = pd.read_parquet(observations_path)
    nb = pd.read_parquet(neighbours_path)

    tracemalloc.start()
    start = time.perf_counter()

    try:
        valid, errors = validate_dataset(obs, nb, limit=limit)
        elapsed = time.perf_counter() - start
        _, peak_memory = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    checked = min(len(obs), limit) if limit is not None else len(obs)
    invalid = checked - valid

    return {
        "benchmark_version": "1.0",
        "benchmark": "rtr_sim_validator",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": version("pandas"),
            "pydantic": version("pydantic"),
        },
        "dataset": {
            "run_directory": str(run_dir),
            "observations_total": len(obs),
            "neighbours_total": len(nb),
            "observations_checked": checked,
            "limit": limit,
        },
        "performance": {
            "elapsed_seconds": round(elapsed, 4),
            "tracemalloc_peak_bytes": peak_memory,
            "tracemalloc_peak_mb": round(
                peak_memory / (1024 ** 2), 2
            ),
            "observations_per_second": round(
                checked / elapsed, 2
            ) if elapsed > 0 else None,
        },
        "validation": {
            "valid": valid,
            "invalid": invalid,
            "error_count": len(errors),
            "errors": errors,
            "passed": valid == checked and not errors,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark the RTR-SIM dataset validator."
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("data-recovered/run_seed2027"),
        help="Dataset run directory.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/validator_seed2027.json"),
        help="JSON report output path.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Validate only the first N observations.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing JSON report.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero.")

    if args.output.exists() and not args.force:
        parser.error(
            f"Output already exists: {args.output}. "
            "Choose another path or use --force."
        )

    try:
        report = benchmark(args.run_dir, args.limit)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )

        print(json.dumps(report, indent=2))
        print(f"\nJSON report saved: {args.output}")

        return 0 if report["validation"]["passed"] else 1

    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
