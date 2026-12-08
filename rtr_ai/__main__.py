"""python -m rtr_ai evaluate-sim | calibrate-fusion  (offline measurement on RTR-SIM; nothing here touches live data)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rtr_ai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("evaluate-sim", "calibrate-fusion"):
        x = sub.add_parser(name)
        x.add_argument("--seeds", type=int, default=8, help="seeds 1..N (EP-S: first half train, then val, then test)")
        x.add_argument("--duration-s", type=int, default=3600)
        x.add_argument("--sites", type=int, default=40)
        x.add_argument("--devices", type=int, default=120)
        x.add_argument("--legacy", action="store_true", help="legacy simulator defaults instead of the realistic options")
        x.add_argument("--target-fpr", type=float, default=0.01)
        x.add_argument("--out", type=Path, default=Path("docs/evidence"))
        x.add_argument("--compare", type=Path, help="previous evaluation JSON (same setup) to print per-scenario changes")
        x.add_argument("--name", default="rtr_ai_eval", help="output file stem")
    a = ap.parse_args(argv)
    from .evaluate import evaluate, markdown
    n = a.seeds
    if n < 4:
        sys.exit("need at least 4 seeds")
    seeds = list(range(1, n + 1))
    k_tr, k_va = n // 2, max(1, n // 4)
    res, fusion = evaluate(seeds, seeds[:k_tr], seeds[k_tr:k_tr + k_va], seeds[k_tr + k_va:],
                           sim=dict(n_sites=a.sites, n_devices=a.devices, duration_s=a.duration_s, city_radius_m=1400),
                           realistic=not a.legacy, target_fpr=a.target_fpr)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "evaluate-sim":
        md = markdown(res)
        if a.compare:
            from .evaluate import compare
            prev = json.loads(a.compare.read_text())
            md += f"\n## Change against {a.compare.name}\n\n" + compare(prev, json.loads(json.dumps(res, default=str)))
        (a.out / f"{a.name}.json").write_text(json.dumps(res, indent=1, default=str))
        (a.out / f"{a.name}.md").write_text(md)
        print(md)
    else:
        p = a.out / "rtr_ai_fusion_sim_calibrated.json"
        fusion.save(p)
        print(f"wrote {p}. It is SIMULATOR-CALIBRATED; enable it in RTR-LIVE only deliberately with "
              f"RTR_LIVE_AI_FUSION_PATH={p}")


if __name__ == "__main__":
    main()
