"""Evaluation split protocols for RTR-SIM (design: docs/design_v0.4_evaluation_integrity.md).

EP-S  cross_seed_split       whole runs (network, devices, events, identifiers) are the independence unit. PRIMARY.
EP-X  cross_scenario_split   EP-S plus held-out attack kinds: those kinds never appear in train/val.
EP-T  temporal_event_split   one run, chronological, embargoed, whole events; answers a same-network question only.

Random-row and within-run device-only splits are not provided: measured identity leakage up to 0.997 AUC. A within-run
EP-X is refused for the same reason (measured on real RTR-SIM data: time proxy 1.00, cell-identity AUC 0.74).

`materialize(manifest, datasets)` turns seed-based manifests into row-aligned tables plus per-partition row indices,
which every gate in gates.py needs.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import KIND_CLASS

POSITIVE_CLASSES = ("simulated_malicious", "anomalous_benign", "reporter_integrity")
MALICIOUS_KINDS = tuple(sorted(k for k, c in KIND_CLASS.items() if c == "simulated_malicious"))


class CoverageError(ValueError):
    """A split cannot give every partition the required class/event coverage."""


@dataclass(frozen=True)
class SplitManifest:
    protocol: str
    train: dict
    val: dict
    test: dict
    seed: int
    embargo_s: float = 0.0
    excluded_rows: int = 0
    notes: tuple[str, ...] = ()
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return p

    @classmethod
    def read(cls, path: str | Path) -> "SplitManifest":
        d = json.loads(Path(path).read_text())
        d["notes"] = tuple(d.get("notes", ()))
        return cls(**d)


def _seed_partitions(seed_ids, train, val, test, random_state):
    ids = sorted({int(x) for x in seed_ids})
    if len(ids) < 3:
        raise ValueError("cross-seed evaluation requires at least 3 distinct seeds")
    if train is None and val is None and test is None:
        if len(ids) < 8:
            raise ValueError("default allocation requires at least 8 seeds; provide explicit partitions for development")
        order = [ids[i] for i in np.random.default_rng(random_state).permutation(len(ids))]
        n_tr, n_va = max(1, round(len(ids) * 0.5)), max(1, round(len(ids) * 0.25))
        train, val, test = order[:n_tr], order[n_tr:n_tr + n_va], order[n_tr + n_va:]
    elif train is None or val is None or test is None:
        raise ValueError("provide all of train, val and test seed lists, or none")
    parts = [sorted(map(int, p)) for p in (train, val, test)]
    if any(len(p) != len(set(p)) for p in parts):
        raise ValueError("seed lists must not contain duplicates")
    if not all(parts):
        raise ValueError("train, val and test partitions must all be non-empty")
    if any(set(parts[i]) & set(parts[j]) for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("split partitions must be disjoint")
    if set().union(*map(set, parts)) != set(ids):
        raise ValueError("every supplied seed must appear in exactly one partition")
    return parts


def cross_seed_split(seed_ids: Sequence[int], train: Sequence[int] | None = None, val: Sequence[int] | None = None,
                     test: Sequence[int] | None = None, random_state: int = 0) -> SplitManifest:
    """EP-S. Seed lists only; call materialize(manifest, datasets) to get row indices for the gates."""
    tr, va, te = _seed_partitions(seed_ids, train, val, test, random_state)
    return SplitManifest("EP-S", {"seeds": tr}, {"seeds": va}, {"seeds": te}, random_state,
                         notes=("Whole simulation runs are the independence unit.",
                                "Does not establish real-world validity or independence from generator assumptions."))


def cross_scenario_split(seed_ids, train: Sequence[int] | None = None, val: Sequence[int] | None = None,
                         test: Sequence[int] | None = None, *, held_out_scenarios: Sequence[str],
                         random_state: int = 0) -> SplitManifest:
    """EP-X across seeds. Held-out attack kinds are absent from train/val; test keeps them and drops the other malicious
    kinds, so every malicious test positive comes from an attack kind the model never saw."""
    if hasattr(seed_ids, "labels") or hasattr(seed_ids, "observations"):
        raise ValueError("cross_scenario_split no longer accepts a single dataset: a within-run scenario hold-out shares "
                         "devices, cells and time with training (measured time proxy 1.00, cell-identity AUC 0.74). "
                         "Pass seed ids and explicit train/val/test seed lists, then materialize().")
    held = sorted(set(map(str, held_out_scenarios)))
    bad = set(held) - set(MALICIOUS_KINDS)
    if not held or bad:
        raise ValueError(f"held_out_scenarios must be a non-empty subset of {MALICIOUS_KINDS}; got {held}")
    tr, va, te = _seed_partitions(seed_ids, train, val, test, random_state)
    other = sorted(set(MALICIOUS_KINDS) - set(held))
    return SplitManifest("EP-X", {"seeds": tr, "exclude_scenarios": held}, {"seeds": va, "exclude_scenarios": held},
                         {"seeds": te, "exclude_scenarios": other}, random_state, parameters={"held_out_scenarios": held},
                         notes=("Held-out attack kinds never appear in train or validation.",
                                "Answers 'does it generalise to an unseen attack kind', not cross-network validity."))


PRECEDENCE = {"anomalous_benign": 0, "reporter_integrity": 1, "simulated_malicious": 2}


def _stratified_parts(t, labels, fractions, embargo_s, random_state):
    """Event blocks (events closer than the embargo merged) dealt out per class; rows belong to the nearest block's
    territory; rows within embargo/2 of a boundary between blocks of different partitions are purged."""
    ev = labels.event_id.astype(object).to_numpy()
    cls = labels.label_class.astype(str).to_numpy()
    spans = []
    for e in [x for x in pd.unique(ev) if pd.notna(x)]:
        m = ev == e
        c = max(set(cls[m]) - {"normal"} or {"anomalous_benign"}, key=lambda k: PRECEDENCE.get(k, -1))
        spans.append([float(t[m].min()), float(t[m].max()), [str(e)], c])
    spans.sort()
    units = []
    for sp in spans:
        if units and sp[0] - units[-1][1] < embargo_s:
            u = units[-1]
            u[1], u[2] = max(u[1], sp[1]), u[2] + sp[2]
            u[3] = max(u[3], sp[3], key=lambda k: PRECEDENCE.get(k, -1))
        else:
            units.append(list(sp))
    if len(units) < 3:
        raise CoverageError(f"only {len(units)} event block(s) after merging events closer than {embargo_s:.0f}s; "
                            "use schedule_min_gap_s > embargo or cross_seed_split")
    rng = np.random.default_rng(random_state)
    assign = {}
    for c in sorted({u[3] for u in units}):
        ids = [i for i, u in enumerate(units) if u[3] == c]
        ids = [ids[j] for j in rng.permutation(len(ids))]
        n = len(ids)
        n_va, n_te = round(n * fractions[1]), round(n * fractions[2])
        if n >= 3:
            n_va, n_te = max(n_va, 1), max(n_te, 1)
        n_va, n_te = min(n_va, max(n - 1, 0)), min(n_te, max(n - 1 - n_va, 0))
        for j, i in enumerate(ids):
            assign[i] = 2 if j < n_te else (1 if j < n_te + n_va else 0)
    bnd = np.array([(units[k][1] + units[k + 1][0]) / 2 for k in range(len(units) - 1)])
    owner = np.searchsorted(bnd, t, side="right")
    part = np.array([assign[i] for i in range(len(units))])[owner]
    for k, b in enumerate(bnd):
        if assign[k] != assign[k + 1]:
            part[np.abs(t - b) < embargo_s / 2] = -1
    names = ["train", "val", "test"]
    return [{"row_indices": np.flatnonzero(part == i).tolist(),
             "event_ids": sorted(e for k, u in enumerate(units) if assign[k] == i for e in u[2])} for i in range(3)], names


def temporal_event_split(dataset, *, fractions=(0.6, 0.2, 0.2), embargo_s: float = 120.0, random_state: int = 0,
                         require_coverage: bool = True, min_events_per_class: int = 1,
                         mode: str = "chronological") -> SplitManifest:
    """EP-T: one run, chronological, embargo bands, whole-event assignment. Raises CoverageError (by default) when a
    positive class would be missing from a partition: generate with schedule='randomized', events_per_kind>=3 and
    schedule_min_gap_s > embargo, or use EP-S."""
    if embargo_s < 0:
        raise ValueError("embargo_s must be >= 0")
    if len(fractions) != 3 or not np.isclose(sum(fractions), 1.0) or min(fractions) <= 0:
        raise ValueError("fractions must be three positive values summing to 1")
    obs, labels = dataset.observations.reset_index(drop=True), dataset.labels.reset_index(drop=True)
    if len(obs) != len(labels) or "timestamp" not in obs or "event_id" not in labels:
        raise ValueError("observations and labels must be row-aligned and include timestamp/event_id")
    ts = pd.to_datetime(obs.timestamp, utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamps must all be valid")
    t = (ts - ts.min()).dt.total_seconds().to_numpy()
    if mode not in ("chronological", "stratified"):
        raise ValueError("mode must be 'chronological' or 'stratified'")
    total = float(t.max())
    b1, b2 = total * fractions[0], total * (fractions[0] + fractions[1])
    if mode == "stratified":
        parts, names = _stratified_parts(t, labels, fractions, embargo_s, random_state)
        for p in parts:
            if not p["row_indices"]:
                raise CoverageError("EP-T produced an empty partition")
        return _finish_ept(parts, names, labels, obs, random_state, embargo_s, require_coverage, min_events_per_class,
                           mode, fractions)
    bounds = [(0.0, b1), (b1, b2), (b2, total + 1e-9)]
    inner = [(lo + (embargo_s if i else 0.0), hi - (embargo_s if i < 2 else 0.0)) for i, (lo, hi) in enumerate(bounds)]
    masks = [(t >= lo) & (t < hi) for lo, hi in inner]
    ev = labels.event_id.astype(object).to_numpy()
    names = ["train", "val", "test"]
    assigned: dict[str, list[str]] = {n: [] for n in names}
    for e in [x for x in pd.unique(ev) if pd.notna(x)]:
        em = ev == e
        counts = [int((m & em).sum()) for m in masks]
        for i in range(3):
            masks[i] &= ~em
        if max(counts) == 0:
            continue                                     # event lies entirely inside embargo bands: purged
        w = int(np.argmax(counts))
        masks[w] |= em & (t >= inner[w][0]) & (t < inner[w][1])
        assigned[names[w]].append(str(e))
    parts = []
    for n, m in zip(names, masks):
        ix = np.flatnonzero(m)
        if not len(ix):
            raise CoverageError("EP-T produced an empty partition; adjust duration, fractions or embargo")
        parts.append({"row_indices": ix.tolist(), "event_ids": sorted(assigned[n]),
                      "time_min_s": float(t[ix].min()), "time_max_s": float(t[ix].max())})
    return _finish_ept(parts, names, labels, obs, random_state, embargo_s, require_coverage, min_events_per_class,
                       mode, fractions)


def _finish_ept(parts, names, labels, obs, random_state, embargo_s, require_coverage, min_events_per_class, mode, fractions):
    missing = []
    for n, p in zip(names, parts):
        cls = labels.label_class.to_numpy()[p["row_indices"]]
        evs = labels.event_id.to_numpy()[p["row_indices"]]
        for c in POSITIVE_CLASSES:
            k = len({e for e, cc in zip(evs, cls) if cc == c and pd.notna(e)})
            if k < min_events_per_class:
                missing.append(f"{n}/{c}: {k} events")
    notes = ["Chronological same-network evaluation; not independent across networks."]
    if missing:
        msg = "; ".join(missing)
        if require_coverage:
            raise CoverageError(f"EP-T coverage insufficient ({msg}). Generate with schedule='randomized', "
                                "events_per_kind>=3 and schedule_min_gap_s > embargo, or use cross_seed_split.")
        notes.append("coverage insufficient: " + msg)
    return SplitManifest("EP-T", *parts, random_state, embargo_s,
                         excluded_rows=len(obs) - sum(len(p["row_indices"]) for p in parts), notes=tuple(notes),
                         parameters={"fractions": list(fractions), "mode": mode})


@dataclass
class Materialized:
    observations: pd.DataFrame
    labels: pd.DataFrame
    events: pd.DataFrame
    manifest: dict                    # manifest dict whose partitions carry row_indices into the tables above
    seed_of_row: np.ndarray


def materialize(manifest: SplitManifest | Mapping, datasets) -> Materialized:
    """Row-aligned tables + row indices for any protocol. `datasets`: {seed: Dataset} for EP-S/EP-X, or one Dataset for
    EP-T. Scenario exclusions (EP-X) drop the excluded events' rows from that partition only."""
    m = manifest.to_dict() if isinstance(manifest, SplitManifest) else dict(manifest)
    if m["protocol"] == "EP-T" or not isinstance(datasets, Mapping):
        ds = datasets if not isinstance(datasets, Mapping) else next(iter(datasets.values()))
        seed = getattr(getattr(ds, "config", None), "seed", -1)
        return Materialized(ds.observations.reset_index(drop=True), ds.labels.reset_index(drop=True), ds.events, m,
                            np.full(len(ds.observations), seed))
    order = [s for n in ("train", "val", "test") for s in m[n]["seeds"]]
    missing = [s for s in order if s not in datasets]
    if missing:
        raise KeyError(f"datasets for seeds {missing} are required")
    obs = pd.concat([datasets[s].observations for s in order], ignore_index=True)
    lab = pd.concat([datasets[s].labels for s in order], ignore_index=True)
    evs = pd.concat([datasets[s].events.assign(seed=s) for s in order], ignore_index=True)
    seed_of = np.concatenate([np.full(len(datasets[s].observations), s) for s in order])
    scen = {}
    for s in order:
        scen.update({(s, e): k for e, k in zip(datasets[s].events.event_id, datasets[s].events.scenario)})
    row_scen = np.array([scen.get((s, e)) if pd.notna(e) else None for s, e in zip(seed_of, lab.event_id)], dtype=object)
    out = dict(m)
    for n in ("train", "val", "test"):
        part = dict(m[n])
        rows = np.isin(seed_of, part["seeds"])
        excl = set(part.get("exclude_scenarios", ()))
        if excl:
            rows &= ~np.isin(row_scen, list(excl))
        part["row_indices"] = np.flatnonzero(rows).tolist()
        part["event_ids"] = sorted({f"{s}:{e}" for s, e in zip(seed_of[rows], lab.event_id.to_numpy()[rows]) if pd.notna(e)})
        out[n] = part
    lab = lab.assign(event_id=[f"{s}:{e}" if pd.notna(e) else None for s, e in zip(seed_of, lab.event_id)])
    return Materialized(obs, lab, evs, out, seed_of)
