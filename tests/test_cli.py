
import json

import pandas as pd
import pytest

from rtr_sim.cli import main


def test_cli_generate_and_manifest(tmp_path):
    main([
        "generate",
        "--out", str(tmp_path),
        "--sites", "20",
        "--devices", "40",
        "--duration", "1000",
        "--seed", "11",
    ])

    root = tmp_path / "run_seed11"
    manifest = json.loads((root / "manifest.json").read_text())

    assert (
        manifest["schema_validation"]["n_valid"]
        == manifest["schema_validation"]["n_total"] > 0
    )
    assert (root / "ground_truth" / "events.parquet").exists()
    assert not (
        root / "observations.parquet"
    ).samefile(root / "ground_truth" / "observation_labels.parquet")


def test_cli_validate_existing_run(tmp_path, capsys):
    main([
        "generate",
        "--out", str(tmp_path),
        "--sites", "10",
        "--devices", "20",
        "--duration", "1000",
        "--seed", "21",
    ])

    # Clear the output produced by the generate command.
    capsys.readouterr()

    run_dir = tmp_path / "run_seed21"

    main(["validate", str(run_dir)])

    # Capture only the validation command's output.
    result = json.loads(capsys.readouterr().out)

    assert result["n_total"] > 0
    assert result["n_valid"] == result["n_total"]
    assert result["n_invalid"] == 0
    assert result["errors"] == []


def test_cli_validate_missing_run_directory(tmp_path):
    missing_dir = tmp_path / "missing_run"

    with pytest.raises(FileNotFoundError, match="Run directory not found"):
        main(["validate", str(missing_dir)])


def test_cli_validate_missing_observations_file(tmp_path):
    run_dir = tmp_path / "run_without_observations"
    run_dir.mkdir()

    (run_dir / "neighbour_observations.parquet").touch()

    with pytest.raises(FileNotFoundError, match="Observations file not found"):
        main(["validate", str(run_dir)])


def test_cli_validate_missing_neighbours_file(tmp_path):
    run_dir = tmp_path / "run_without_neighbours"
    run_dir.mkdir()

    (run_dir / "observations.parquet").touch()

    with pytest.raises(
        FileNotFoundError,
        match="Neighbour observations file not found",
    ):
        main(["validate", str(run_dir)])


def test_cli_validate_invalid_observation(tmp_path, capsys):
    run_dir = tmp_path / "invalid_run"
    run_dir.mkdir()

    observations = pd.DataFrame([
        {
            "observation_id": "invalid-001",
            "device_id": "device-001",
            "timestamp": "2026-12-06T10:00:00Z",
            "technology": "LTE",
            "mcc": 404,
            "mnc": 45,
            "tac": 100,
            "lac": None,
            "cell_id": 12345,
            "pci": 10,
            "earfcn": 100,
            "arfcn": None,
            "rsrp_dbm": -90.0,
            "rsrq_db": -10.0,
            "rssnr_db": 10.0,
            "rssi_dbm": -70.0,
            "latitude": None,
            "longitude": None,
            "accuracy_m": None,
            "source": "test",
            "schema_version": "1.0",
            "android_version": 14,
            "api_level": 34,
            "device_class": "test",
            "permission_status": "granted",
            "freshness_s": 0.0,
            "missing_reasons": "[]",
        }
    ])

    neighbours = pd.DataFrame(columns=[
        "observation_id",
        "technology",
        "pci",
        "earfcn",
        "arfcn",
        "rsrp_dbm",
        "rssi_dbm",
    ])

    observations.to_parquet(
        run_dir / "observations.parquet",
        index=False,
    )
    neighbours.to_parquet(
        run_dir / "neighbour_observations.parquet",
        index=False,
    )

    main(["validate", str(run_dir)])

    result = json.loads(capsys.readouterr().out)

    assert result["n_total"] == 1
    assert result["n_valid"] == 0
    assert result["n_invalid"] == 1
    assert len(result["errors"]) == 1


def test_build_config_preserves_json_and_applies_explicit_overrides(tmp_path):
    from rtr_sim.cli import build_parser, _build_config

    config_file = tmp_path / "custom.json"
    config_file.write_text(json.dumps({
        "seed": 101, "n_sites": 25, "n_devices": 50,
        "duration_s": 1200, "interval_s": 10, "city_radius_m": 1300,
        "network": {"micro_fraction": 0.4},
    }))

    args = build_parser().parse_args([
        "generate", "--config", str(config_file),
        "--devices", "60", "--seed", "202",
    ])
    cfg = _build_config(args)

    assert cfg.seed == 202
    assert cfg.n_sites == 25
    assert cfg.n_devices == 60
    assert cfg.duration_s == 1200
    assert cfg.network.micro_fraction == 0.4


def test_suite_rejects_duplicate_seeds(tmp_path):
    from rtr_sim.cli import main

    with pytest.raises(ValueError, match="unique"):
        main(["suite", "--out", str(tmp_path), "--seeds", "11", "11"])
    assert not (tmp_path / "run_seed11").exists()


def test_suite_rejects_existing_output_before_generation(tmp_path):
    from rtr_sim.cli import main

    (tmp_path / "run_seed11").mkdir()
    with pytest.raises(FileExistsError, match="already exist"):
        main(["suite", "--out", str(tmp_path), "--seeds", "11", "12"])
    assert not (tmp_path / "run_seed12").exists()


def test_legacy_seed_split_options_are_supported(tmp_path):
    from rtr_sim.cli import main

    main([
        "suite", "--out", str(tmp_path),
        "--train-seeds", "11,12", "--val-seeds", "13",
        "--test-seeds", "14", "--sites", "10",
        "--devices", "20", "--duration", "600", "--no-validate",
    ])

    splits = json.loads((tmp_path / "splits.json").read_text())
    assert splits == {"train": [11, 12], "val": [13], "test": [14]}

    for seed in [11, 12, 13, 14]:
        assert (tmp_path / f"run_seed{seed}" / "manifest.json").exists()
