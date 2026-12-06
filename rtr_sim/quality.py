"""Dataset quality + leakage report."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

FORBIDDEN_COLUMNS = {"label_class", "event_id", "is_rogue", "serving_is_rogue", "rogue_in_neighbours",
                     "scenario", "is_sybil", "role", "ev_code", "ground_truth"}
MEASUREMENT_FEATURES = ["rsrp_dbm", "rsrq_db", "rssnr_db", "rssi_dbm", "n_neighbours", "freshness_s"]


def separability(obs: pd.DataFrame, labels: pd.DataFrame, positive: str, cols=MEASUREMENT_FEATURES,
                 max_n: int = 20000, seed: int = 0) -> dict[str, float]:
    """max(AUC, 1-AUC) of each single feature separating `positive` class from normal (0.5 = none, 1 = trivial)."""
    rng = np.random.default_rng(seed)
    out = {}
    pos = obs[labels.label_class.values == positive]
    neg = obs[labels.label_class.values == "normal"]
    for c in cols:
        a, b = pos[c].dropna().values, neg[c].dropna().values
        if len(a) < 20 or len(b) < 20:
            continue
        a = rng.choice(a, min(len(a), max_n), replace=False)
        b = rng.choice(b, min(len(b), max_n), replace=False)
        auc = mannwhitneyu(a, b).statistic / (len(a) * len(b))
        out[c] = float(max(auc, 1 - auc))
    return out


def quality_report(ds) -> dict:
    o, nb, lab, cfg = ds.observations, ds.neighbours, ds.labels, ds.config
    miss = {c: float(o[c].isna().mean()) for c in ["rsrp_dbm", "rsrq_db", "rssnr_db", "latitude"]}
    lte = o[o.technology == "LTE"]
    ho = o.sort_values(["device_id", "timestamp"]).groupby("device_id")["cell_id"].apply(lambda s: int((s != s.shift()).sum() - 1))
    hours = cfg.duration_s / 3600
    rep = {
        "config_hash": cfg.config_hash(), "seed": cfg.seed, "dataset_hash": ds.content_hash(),
        "n_observations": len(o), "n_neighbour_rows": len(nb), "n_devices": int(o.device_id.nunique()),
        "n_cells_truth": len(ds.cells_truth), "n_rogue_cells": int(ds.cells_truth.is_rogue.sum()),
        "class_counts": lab.label_class.value_counts().to_dict(),
        "per_event_labelled": dict(zip(ds.events.event_id, ds.events.n_labelled_observations)),
        "technology_share": o.technology.value_counts(normalize=True).round(4).to_dict(),
        "lte_rsrp_percentiles": lte.rsrp_dbm.quantile([.05, .25, .5, .75, .95]).round(1).to_dict(),
        "lte_rsrq_median": float(lte.rsrq_db.median()), "lte_rssnr_median": float(lte.rssnr_db.median()),
        "mean_neighbours_per_obs": float(o.n_neighbours.mean()),
        "cell_changes_per_device_hour_median": float(ho.median() / hours),
        "missing_rate": miss,
        "missing_reason_counts": pd.Series([k for s in o.missing_reasons for k in json.loads(s)]).value_counts().to_dict(),
        "leaked_columns_in_observations": sorted(FORBIDDEN_COLUMNS & set(o.columns)),
        "single_feature_separability": {p: separability(o, lab, p) for p in
                                        ["simulated_malicious", "anomalous_benign", "reporter_integrity"]},
    }
    rep["warnings"] = [f"{p}:{f} separability {v:.2f} (>0.90)" for p, d in rep["single_feature_separability"].items()
                       for f, v in d.items() if v > 0.90]
    return rep


def report_markdown(rep: dict) -> str:
    L = ["# RTR-SIM dataset quality report", "", f"- seed: `{rep['seed']}`  config: `{rep['config_hash']}`",
         f"- dataset hash: `{rep['dataset_hash'][:24]}...`",
         f"- observations: {rep['n_observations']:,}  neighbour rows: {rep['n_neighbour_rows']:,}  devices: {rep['n_devices']}",
         f"- rogue cells (ground truth only): {rep['n_rogue_cells']}", "", "## Class counts"]
    L += [f"- {k}: {v:,}" for k, v in rep["class_counts"].items()]
    L += ["", "## Per-event labelled observations"] + [f"- {k}: {v}" for k, v in rep["per_event_labelled"].items()]
    L += ["", "## Realism checks (compare with real-world expectations, not proof of realism)",
          f"- technology share: {rep['technology_share']}", f"- LTE RSRP percentiles (5/25/50/75/95): {rep['lte_rsrp_percentiles']}",
          f"- median RSRQ {rep['lte_rsrq_median']:.1f} dB, median RSSNR {rep['lte_rssnr_median']:.1f} dB",
          f"- mean neighbours/observation: {rep['mean_neighbours_per_obs']:.2f}",
          f"- median cell changes per device-hour: {rep['cell_changes_per_device_hour_median']:.1f}",
          "", "## Missingness", f"- null rates: {rep['missing_rate']}", f"- reasons: {rep['missing_reason_counts']}",
          "", "## Leakage checks", f"- ground-truth columns present in observations: {rep['leaked_columns_in_observations'] or 'none'}",
          "- single-feature separability (0.5 = none, 1.0 = trivially separable):"]
    for p, d in rep["single_feature_separability"].items():
        L.append(f"  - {p}: " + ", ".join(f"{k}={v:.2f}" for k, v in d.items()))
    L += ["", "## Warnings"] + ([f"- {w}" for w in rep["warnings"]] or ["- none"])
    return "\n".join(L) + "\n"
