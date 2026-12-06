"""Command line: python -m rtr_sim generate|suite|validate"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import SimConfig
from .export import export_dataset
from .generator import generate
from .splits import make_seed_splits
from .validation import cross_seed_report, full_audit, report_markdown as val_md
from .validate import validate_dataset


def _cfg(a, seed=None) -> SimConfig:
    base = SimConfig.from_json(a.config).model_dump(exclude={"scenarios"}) if a.config else {}
    if a.config:
        raw = json.loads(Path(a.config).read_text())
        if "scenarios" in raw:
            base["scenarios"] = raw["scenarios"]
    for k in ("sites", "devices", "duration"):
        v = getattr(a, k, None)
        if v:
            base[{"sites": "n_sites", "devices": "n_devices", "duration": "duration_s"}[k]] = v
    if getattr(a, "preset", None):
        base["preset"] = a.preset
    base["seed"] = seed if seed is not None else (a.seed if a.seed is not None else base.get("seed", 2027))
    if "duration_s" in base and not (a.config and "scenarios" in json.loads(Path(a.config).read_text())):
        base.pop("scenarios", None)
    return SimConfig.model_validate(base)


def _run(cfg, out, validate) -> Path:
    ds = generate(cfg)
    root = export_dataset(ds, out, validate=validate)
    print(f"[seed {cfg.seed}] {len(ds.observations):,} observations -> {root}")
    print(ds.labels.label_class.value_counts().to_string())
    return root


def main(argv=None):
    p = argparse.ArgumentParser("rtr_sim")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "suite", "audit"):
        s = sub.add_parser(name)
        s.add_argument("--out", default="data")
        s.add_argument("--config")
        s.add_argument("--sites", type=int)
        s.add_argument("--devices", type=int)
        s.add_argument("--duration", type=int)
        s.add_argument("--no-validate", action="store_true")
        s.add_argument("--preset", choices=["standard", "stress"])
        if name == "audit":
            s.add_argument("--seeds", default="1,2,3")
        elif name == "generate":
            s.add_argument("--seed", type=int)
        else:
            s.add_argument("--train-seeds", default="1,2,3")
            s.add_argument("--val-seeds", default="4")
            s.add_argument("--test-seeds", default="5,6")
    v = sub.add_parser("validate")
    v.add_argument("run_dir")
    a = p.parse_args(argv)

    if a.cmd == "generate":
        _run(_cfg(a), a.out, not a.no_validate)
    elif a.cmd == "audit":
        seeds = [int(x) for x in a.seeds.split(",")]
        dss = {sd: generate(_cfg(a, sd)) for sd in seeds}
        checks = full_audit(dss[seeds[0]], {k: v for k, v in dss.items() if k != seeds[0]})
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out / "audit_report.md").write_text(val_md(checks, f"RTR-SIM audit (seeds {seeds})"))
        print(val_md(checks, f"RTR-SIM audit (seeds {seeds})"))
    elif a.cmd == "suite":
        ints = lambda s: [int(x) for x in s.split(",") if x]
        sp = make_seed_splits(ints(a.train_seeds), ints(a.val_seeds), ints(a.test_seeds))
        for seed in sum(sp.values(), []):
            a.seed = seed
            _run(_cfg(a, seed), a.out, not a.no_validate)
        (Path(a.out) / "splits.json").write_text(json.dumps(sp, indent=2))
        print("splits:", sp)
    else:
        root = Path(a.run_dir)
        ok, errs = validate_dataset(pd.read_parquet(root / "observations.parquet"),
                                    pd.read_parquet(root / "neighbour_observations.parquet"))
        print(f"valid observations: {ok:,}; errors: {errs or 'none'}")
