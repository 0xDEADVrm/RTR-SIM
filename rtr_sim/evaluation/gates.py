"""Automated dataset/split integrity gates S1-S10.

Each gate returns pass / warn / fail. "pass" means the implemented check did not detect the tested failure mode; it is
not proof of zero leakage. Thresholds are engineering choices from docs/design_v0.4_evaluation_integrity.md, checked on
legacy (leaky) and randomized+stealth RTR-SIM data (tests/evaluation/test_gates_real_data.py).

Fixes relative to the first v0.4.2 draft:
* every gate that needs partitions requires row indices (use splits.materialize); no whole-dataset in-sample fallback;
* S4/S7/S10 use nonlinear models (a value or time window in the middle of a range is caught) and count only predictive
  AUC (an anti-predictive score is train-only memorisation, not an exploitable shortcut);
* S4 uses an event-clustered bootstrap and never fails on fewer than 5 events per partition (reported as warn);
* S6 always includes the shared contract's forbidden columns (rtr_contracts.separation);
* S8/S9 run executable mutation tests (mutation.py) when given the feature/fit functions.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .mutation import check_causality, check_fit_isolation

POSITIVES = ("simulated_malicious", "anomalous_benign", "reporter_integrity")


@dataclass(frozen=True)
class GateResult:
    gate: str
    status: str
    value: object
    expected: str
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _forbidden_default() -> set[str]:
    try:
        from rtr_contracts.separation import FORBIDDEN_FEATURE_COLUMNS
        return set(FORBIDDEN_FEATURE_COLUMNS)
    except ImportError:                                  # rtr_sim used without the contracts package
        return {"label_class", "event_id", "scenario", "is_rogue", "serving_is_rogue", "timestamp", "device_id", "cell_id"}


def _rows(manifest: Mapping, name: str):
    part = manifest.get(name) or {}
    v = part.get("row_indices") if isinstance(part, Mapping) else None
    return None if v is None else np.asarray(v, dtype=int)


def _subsample(ix: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    return ix if len(ix) <= n else np.sort(np.random.default_rng(seed).choice(ix, n, replace=False))


def _hgb_auc(xtr, ytr, xte, yte) -> float | None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    if ytr.sum() < 20 or yte.sum() < 20 or yte.sum() == len(yte) or ytr.sum() == len(ytr):
        return None
    xtr = np.asarray(xtr, float).reshape(len(ytr), -1)
    if np.unique(xtr[~np.isnan(xtr)]).size < 2:
        return None
    m = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(xtr, ytr)
    return float(roc_auc_score(yte, m.predict_proba(np.asarray(xte, float).reshape(len(yte), -1))[:, 1]))


# ----------------------------------------------------------------------------------------------- S4 time proxy
def _cluster_hist(t, y_pos, keys_pos, block_key, edges):
    """Per-cluster time histograms: positives clustered by event, negatives by time block (for the bootstrap)."""
    out = []
    for sel, keys in ((y_pos, keys_pos), (~y_pos, block_key)):
        codes, _ = pd.factorize(pd.Series(keys[sel]), use_na_sentinel=False)   # rows without an event id form one cluster
        H = np.zeros((codes.max() + 1 if len(codes) else 0, len(edges) - 1))
        if len(codes):
            np.add.at(H, (codes, np.clip(np.digitize(t[sel], edges) - 1, 0, len(edges) - 2)), 1)
        out.append(H)
    return out


def _auc_from_score(score, tep, ten) -> float:
    w = (score[:, None] > score[None, :]) + 0.5 * (score[:, None] == score[None, :])
    return float(tep @ w @ ten / max(tep.sum() * ten.sum(), 1))


def _binned_auc(trp, trn, tep, ten) -> float:
    """Max of two train-fitted time models scored on test (predictive only, never flipped):
    (a) per-window positive rate: catches events recurring in the same time windows across runs (fixed schedules);
    (b) monotone trend: catches 'positives are later/earlier in the run' even when windows do not overlap."""
    prior = trp.sum() / max(trp.sum() + trn.sum(), 1)
    rate = (trp + 2 * prior) / (trp + trn + 2)
    idx = np.arange(len(trp), dtype=float)
    mp, mn = (idx @ trp) / max(trp.sum(), 1), (idx @ trn) / max(trn.sum(), 1)
    trend = idx * (1.0 if mp >= mn else -1.0)
    return max(_auc_from_score(rate, tep, ten), _auc_from_score(trend, tep, ten))


def _time_proxy(t, y_cls, event_ids, tr, te, *, bins, block_s, draws, warn, min_events):
    lo, hi = float(np.nanmin(t)), float(np.nanmax(t)) + 1e-9
    edges = np.linspace(lo, hi, bins + 1)
    block = np.floor((t - lo) / block_s).astype(int).astype(str)
    res = {}
    rng = np.random.default_rng(0)
    for c in POSITIVES:
        ytr, yte = y_cls[tr] == c, y_cls[te] == c
        if ytr.sum() < 20 or yte.sum() < 20:
            continue
        trp, trn = _cluster_hist(t[tr], ytr, event_ids[tr], block[tr], edges)
        tep, ten = _cluster_hist(t[te], yte, event_ids[te], block[te], edges)
        point = _binned_auc(trp.sum(0), trn.sum(0), tep.sum(0), ten.sum(0))
        boots = [_binned_auc(*[H[rng.integers(0, len(H), len(H))].sum(0) for H in (trp, trn, tep, ten)]) for _ in range(draws)]
        lo90 = float(np.quantile(boots, 0.05))
        verdict = "pass" if point <= warn else ("fail" if lo90 > warn and min(len(trp), len(tep)) >= min_events else "warn")
        res[c] = {"auc": round(point, 3), "ci90_low": round(lo90, 3), "events_train": len(trp), "events_test": len(tep),
                  "verdict": verdict}
    return res


# ----------------------------------------------------------------------------------------------- main entry
def run_evaluation_gates(*, manifest: Mapping, labels: pd.DataFrame, features: pd.DataFrame | None = None,
                         timestamps=None, device_ids=None, cell_ids=None, forbidden_features=(),
                         allowlisted_constants=(), causality_checks: Mapping[str, bool] | None = None,
                         fit_invariance_checks: Mapping[str, bool] | None = None,
                         feature_fn: Callable | None = None, causality_frame: pd.DataFrame | None = None,
                         fit_fn: Callable | None = None,
                         prevalence_ratio_warn: float = 2.0, time_auc_warn: float = 0.60, time_bins: int = 40,
                         time_block_s: float = 600.0, bootstrap_draws: int = 300, min_events_for_fail: int = 5,
                         identity_auc_fail: float = 0.55, constant_precision_fail: float = 0.95,
                         constant_recall_fail: float = 0.50, single_feature_warn: float = 0.85,
                         single_feature_fail: float = 0.95, canary_lift_fail: float = 2.0,
                         max_fit_rows: int = 60_000) -> list[GateResult]:
    """Run S1-S10. `manifest`: SplitManifest.to_dict() or splits.materialize(...).manifest (with row_indices).
    `features` must be model-facing only. For S8 pass `feature_fn` + `causality_frame` (or precomputed
    `causality_checks`); for S9 pass `fit_fn(train_df, test_df) -> params` (or `fit_invariance_checks`)."""
    if hasattr(manifest, "to_dict"):
        manifest = manifest.to_dict()
    out: list[GateResult] = []
    names = ("train", "val", "test")
    parts = {n: manifest.get(n) or {} for n in names}
    rows = {n: _rows(manifest, n) for n in names}
    have_rows = all(rows[n] is not None for n in names)
    y = labels.reset_index(drop=True)
    ycls = y.label_class.astype(str).to_numpy()
    ev = y.event_id.astype(object).to_numpy() if "event_id" in y else np.full(len(y), None, dtype=object)
    no_rows = "row indices unavailable: call rtr_sim.evaluation.materialize(manifest, datasets) first"

    # S1 ------------------------------------------------------------------------------------------------------
    sets = {n: set(rows[n].tolist()) for n in names} if have_rows else None
    row_ov = sum(len(sets[a] & sets[b]) for i, a in enumerate(names) for b in names[i + 1:]) if sets else 0
    seed_ov = sum(len(set(parts[a].get("seeds", [])) & set(parts[b].get("seeds", []))) for i, a in enumerate(names) for b in names[i + 1:])
    ev_ov = sum(len(set(parts[a].get("event_ids", [])) & set(parts[b].get("event_ids", []))) for i, a in enumerate(names) for b in names[i + 1:])
    emb = float(manifest.get("embargo_s", 0.0) or 0.0)
    gaps = []
    if emb > 0 and all("time_min_s" in parts[n] for n in names):
        gaps = [float(parts[b]["time_min_s"]) - float(parts[a]["time_max_s"]) for a, b in zip(names[:-1], names[1:])]
    if have_rows and "exclude_scenarios" in parts["train"]:
        held = set(parts["train"]["exclude_scenarios"])
        leak = [e for n in ("train", "val") for e in parts[n].get("event_ids", []) if any(e.endswith(":" + h) for h in held)]
        ev_ov += len(leak)
    ok1 = row_ov == 0 and seed_ov == 0 and ev_ov == 0 and all(g >= emb - 1e-6 for g in gaps)
    out.append(GateResult("S1_split_disjointness", "pass" if ok1 else "fail",
                          {"row_overlap": row_ov, "seed_overlap": seed_ov, "event_overlap": ev_ov,
                           "temporal_gaps_s": [round(g, 1) for g in gaps]}, "no shared rows/seeds/events; embargo respected"))

    # S2 / S3 -------------------------------------------------------------------------------------------------
    if not have_rows:
        out += [GateResult("S2_class_coverage", "warn", None, "positive classes in every partition", no_rows),
                GateResult("S3_prevalence_stability", "warn", None, f"prevalence ratio <= {prevalence_ratio_warn}", no_rows)]
    else:
        miss, low = [], []
        for n in names:
            pc = pd.Series(ycls[rows[n]])
            pe = pd.Series(ev[rows[n]])
            for c in POSITIVES:
                k_ev = pe[(pc == c).to_numpy()].dropna().nunique()
                k_rows = int((pc == c).sum())
                if k_rows == 0:
                    miss.append(f"{n}:{c}")
                elif k_ev < 2 or k_rows < 100:
                    low.append(f"{n}:{c}({k_ev} ev,{k_rows} rows)")
        out.append(GateResult("S2_class_coverage", "fail" if miss else ("warn" if low else "pass"), len(miss),
                              "every positive class present in train/val/test (>=2 events, >=100 rows)",
                              ("missing " + ", ".join(miss) + "; " if miss else "") + ("low: " + ", ".join(low) if low else "")))
        overall = pd.Series(ycls).value_counts(normalize=True)
        worst = 1.0
        for n in names:
            prev = pd.Series(ycls[rows[n]]).value_counts(normalize=True)
            for c in POSITIVES:
                base, p = float(overall.get(c, 0)), float(prev.get(c, 0))
                if base > 0 and p > 0:
                    worst = max(worst, p / base, base / p)
        out.append(GateResult("S3_prevalence_stability", "pass" if worst <= prevalence_ratio_warn else "warn", round(worst, 3),
                              f"max prevalence ratio <= {prevalence_ratio_warn}"))

    # S4 ------------------------------------------------------------------------------------------------------
    if timestamps is None or len(timestamps) != len(y) or not have_rows:
        out.append(GateResult("S4_absolute_time_proxy", "warn", None, "time-of-run AUC per class",
                              "timestamps missing/misaligned" if have_rows else no_rows))
    else:
        ts = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True), utc=True, errors="coerce")
        t = (ts - ts.min()).dt.total_seconds().to_numpy()
        evk = np.where(pd.isna(ev), None, ev).astype(object)
        res = _time_proxy(t, ycls, evk, rows["train"], rows["test"], bins=time_bins, block_s=time_block_s,
                          draws=bootstrap_draws, warn=time_auc_warn, min_events=min_events_for_fail)
        verdicts = {r["verdict"] for r in res.values()}
        status = "fail" if "fail" in verdicts else ("warn" if "warn" in verdicts or not res else "pass")
        out.append(GateResult("S4_absolute_time_proxy", status, res,
                              f"train->test binned time AUC <= {time_auc_warn}; fail needs 90% CI low > {time_auc_warn} "
                              f"and >= {min_events_for_fail} events per partition",
                              "" if res else "too few positives to assess"))

    # S5 ------------------------------------------------------------------------------------------------------
    from sklearn.metrics import roc_auc_score
    ids = {"device_id": device_ids, "cell_id": cell_ids}
    scores = {}
    if have_rows:
        tr, te = rows["train"], rows["test"]
        for key, vals in ids.items():
            if vals is None or len(vals) != len(y):
                continue
            v = pd.Series(vals).astype("string").reset_index(drop=True)
            for c in POSITIVES:
                ytr, yte = (ycls[tr] == c).astype(int), (ycls[te] == c).astype(int)
                if ytr.sum() < 10 or yte.sum() < 10 or yte.sum() == len(yte):
                    continue
                prior = ytr.mean()
                st = pd.Series(ytr).groupby(v.iloc[tr].to_numpy()).agg(["mean", "count"])
                enc = (st["mean"] * st["count"] + prior * 5) / (st["count"] + 5)
                scores[f"{key}:{c}"] = round(float(roc_auc_score(yte, v.iloc[te].map(enc).fillna(prior).to_numpy())), 3)
    if scores:
        worst = max(scores.values())
        out.append(GateResult("S5_identity_target_encoding", "fail" if worst > identity_auc_fail else "pass", scores,
                              f"train-encoded identity AUC on test <= {identity_auc_fail}"))
    else:
        out.append(GateResult("S5_identity_target_encoding", "warn", None, f"identity AUC <= {identity_auc_fail}",
                              no_rows if not have_rows else "device_id/cell_id not supplied or too few positives"))

    # S6 / S7 -------------------------------------------------------------------------------------------------
    if features is None or len(features) != len(y):
        out += [GateResult("S6_forbidden_feature_columns", "warn", None, "features supplied", "feature matrix unavailable"),
                GateResult("S6_constant_value_scan", "warn", None, "features supplied", "feature matrix unavailable"),
                GateResult("S7_single_feature_separability", "warn", None, "features supplied", "feature matrix unavailable")]
    else:
        X = features.reset_index(drop=True)
        forbidden = _forbidden_default() | set(forbidden_features)
        leaked = sorted(c for c in X.columns if c in forbidden)
        out.append(GateResult("S6_forbidden_feature_columns", "fail" if leaked else "pass", leaked,
                              "no identifiers, timestamps, locations or ground-truth columns"))
        hits = []
        neg = ycls == "normal"
        for col in X.columns:
            if col in allowlisted_constants or col in leaked:
                continue
            for c in POSITIVES:
                pos = ycls == c
                if pos.sum() < 20 or neg.sum() < 20:
                    continue
                el = pos | neg
                for val, sup in X.loc[pos, col].dropna().value_counts().head(20).items():
                    if sup < 20:
                        continue
                    match = (X.loc[el, col] == val).to_numpy()
                    prec = float(pos[el][match].mean())
                    rec = float(sup / pos.sum())
                    if prec >= 0.80:
                        hits.append({"column": col, "value": str(val), "class": c, "support": int(sup),
                                     "precision": round(prec, 3), "recall": round(rec, 3)})
        hard = [h for h in hits if h["precision"] >= constant_precision_fail and h["recall"] >= constant_recall_fail]
        out.append(GateResult("S6_constant_value_scan", "fail" if hard else ("warn" if hits else "pass"), hard or hits,
                              f"no value with precision >= {constant_precision_fail} and class recall >= {constant_recall_fail}"))
        if not have_rows:
            out.append(GateResult("S7_single_feature_separability", "warn", None, "held-out single-feature AUC", no_rows))
        else:
            tr, te = _subsample(rows["train"], max_fit_rows), _subsample(rows["test"], max_fit_rows, 1)
            single = {}
            for col in X.select_dtypes(include=[np.number]).columns:
                if col in leaked:
                    continue
                z = X[col].to_numpy(dtype=float)
                for c in POSITIVES:
                    a = _hgb_auc(z[tr], (ycls[tr] == c).astype(int), z[te], (ycls[te] == c).astype(int))
                    if a is not None and a > single_feature_warn:
                        single[f"{col}:{c}"] = round(a, 3)
            worst = max(single.values(), default=0.5)
            out.append(GateResult("S7_single_feature_separability",
                                  "fail" if worst > single_feature_fail else ("warn" if single else "pass"), single,
                                  f"held-out nonlinear single-feature AUC: warn > {single_feature_warn}, fail > {single_feature_fail}"))

    # S8 / S9 -------------------------------------------------------------------------------------------------
    if feature_fn is not None and causality_frame is not None:
        causality_checks = {**(causality_checks or {}), **check_causality(causality_frame, feature_fn)}
    if fit_fn is not None and have_rows and features is not None:
        X = features.reset_index(drop=True)
        fit_invariance_checks = {**(fit_invariance_checks or {}),
                                 **check_fit_isolation(fit_fn, X.iloc[rows["train"]], X.iloc[rows["test"]])}
    for gate, checks, expected in (("S8_causality", causality_checks, "derived features unchanged when later rows are deleted"),
                                   ("S9_fit_on_train_only", fit_invariance_checks, "fitted parameters unchanged when test rows are scrambled")):
        if not checks:
            out.append(GateResult(gate, "warn", None, expected, "not run: pass feature_fn+causality_frame / fit_fn"))
        else:
            failed = sorted(k for k, v in checks.items() if not v)
            out.append(GateResult(gate, "fail" if failed else "pass", failed or len(checks), expected,
                                  "failed: " + ", ".join(failed) if failed else "all checks passed"))

    # S10 -----------------------------------------------------------------------------------------------------
    if not have_rows:
        out.append(GateResult("S10_canary_models", "warn", None, f"canary lift <= {canary_lift_fail}", no_rows))
    else:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score
        tr, te = _subsample(rows["train"], max_fit_rows), _subsample(rows["test"], max_fit_rows, 1)
        can = {}
        if timestamps is not None and len(timestamps) == len(y):
            ts = pd.to_datetime(pd.Series(timestamps).reset_index(drop=True), utc=True, errors="coerce")
            t = (ts - ts.min()).dt.total_seconds().to_numpy().reshape(-1, 1)
            from sklearn.ensemble import HistGradientBoostingClassifier
            per = {}
            for c in POSITIVES:
                ytr, yte = (ycls[tr] == c).astype(int), (ycls[te] == c).astype(int)
                if ytr.sum() < 10 or yte.sum() < 10:
                    continue
                m = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(t[tr], ytr)
                per[c] = round(float(average_precision_score(yte, m.predict_proba(t[te])[:, 1])) / max(yte.mean(), 1e-12), 3)
            can["time_only"] = per
        for name, vals in (("device_id_only", device_ids), ("cell_id_only", cell_ids)):
            if vals is None or len(vals) != len(y):
                continue
            z = pd.Series(vals).astype("string").fillna("<NA>").reset_index(drop=True)
            codes = pd.Index(z.iloc[tr].unique()).get_indexer(z)          # unseen test identities -> -1
            per = {}
            for c in POSITIVES:
                ytr, yte = (ycls[tr] == c).astype(int), (ycls[te] == c).astype(int)
                if ytr.sum() < 10 or yte.sum() < 10:
                    continue
                # train-fitted per-identity rate (equivalent to a one-hot logistic model, without the memory cost)
                rate = pd.Series(ytr).groupby(codes[tr]).mean()
                s = pd.Series(codes[te]).map(rate).fillna(ytr.mean()).to_numpy()
                per[c] = round(float(average_precision_score(yte, s)) / max(yte.mean(), 1e-12), 3)
            can[name] = per
        lifts = {f"{k}:{c}": v for k, d in can.items() for c, v in d.items()}
        identity_worst = max((v for k, v in lifts.items() if not k.startswith("time_only")), default=0.0)
        time_worst = max((v for k, v in lifts.items() if k.startswith("time_only")), default=0.0)
        # time-only lift is diagnostic (S4 owns the time verdict, with uncertainty); identity canaries decide S10
        status = "fail" if identity_worst > canary_lift_fail else ("warn" if time_worst > canary_lift_fail else "pass")
        out.append(GateResult("S10_canary_models", status, can, f"identity-only PR-AUC lift <= {canary_lift_fail} (time-only reported)"))
    return out


def gate_report(results: list[GateResult]) -> dict:
    st = [r.status for r in results]
    return {"status": "fail" if "fail" in st else ("warn" if "warn" in st else "pass"),
            "summary": {k: st.count(k) for k in ("pass", "warn", "fail")}, "gates": [r.to_dict() for r in results]}


def gate_markdown(results: list[GateResult], title: str = "RTR evaluation gates") -> str:
    rep = gate_report(results)
    lines = [f"# {title}", "", f"overall **{rep['status'].upper()}** | {rep['summary']}", "",
             "A pass means the implemented check found nothing; it is not proof of zero leakage.", "",
             "| status | gate | value | detail |", "|---|---|---|---|"]
    for r in results:
        v = json.dumps(r.value, default=str)
        lines.append(f"| {r.status.upper()} | {r.gate} | {v[:180]} | {r.detail} |")
    return "\n".join(lines) + "\n"
