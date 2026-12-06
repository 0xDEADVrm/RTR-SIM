import json

from rtr_sim.cli import main


def test_cli_generate_and_manifest(tmp_path):
    main(["generate", "--out", str(tmp_path), "--sites", "20", "--devices", "40", "--duration", "900", "--seed", "11"])
    root = tmp_path / "run_seed11"
    m = json.loads((root / "manifest.json").read_text())
    assert m["schema_validation"]["n_valid"] == m["schema_validation"]["n_total"] > 0
    assert (root / "ground_truth" / "events.parquet").exists()
    assert not (root / "observations.parquet").samefile(root / "ground_truth" / "observation_labels.parquet")
