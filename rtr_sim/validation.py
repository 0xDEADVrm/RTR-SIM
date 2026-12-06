"""Validation engine: statistical realism, temporal leakage audit and cross-seed generalisation.

Checks compare against *engineering plausibility ranges*, not measured ground truth. A pass means "not obviously
wrong", never "calibrated to a real network".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu, spearmanr

PLAUSIBLE = {   # name: (low, high)
    "lte_rsrp_median_dbm": (-105.0, -70.0), "lte_rsrp_p05_dbm": (-125.0, -85.0), "lte_rsrp_p95_dbm": (-75.0, -45.0),
    "lte_rsrq_median_db": (-14.0, -8.0), "mean_neighbours_per_obs": (3.0, 7.0),
    "handovers_per_h_stationary_median": (0.0, 3.0), "handovers_per_h_pedestrian_median": (3.0, 60.0),
    "handovers_per_h_vehicle_median": (40.0, 300.0), "pingpong_rate": (0.0, 0.15),
    "rsrp_vs_log10_distance_slope": (-50.0, -12.0), "stationary_rsrp_lag1_autocorr": (0.4, 1.0),
    "normal_rsrp_ks_first_vs_second_half": (0.0, 0.10), "rsrp_rsrq_spearman": (0.0, 1.0),
}
FEATURES = ["rsrp_dbm", "rsrq_db", "rssnr_db", "rssi_dbm", "n_neighbours", "freshness_s"]


@dataclass
class Check:
    name: str
    status: str            # pass | warn | fail
    value: float | str | None
    expected: str
    detail: str = ""


def _range_check(name, value, lo=None, hi=None, hard=False) -> Check:
    lo, hi = (lo, hi) if lo is not None else PLAUSIBLE[name]
    ok = value is not None and not np.isnan(value) and lo <= value <= hi
    return Check(name, "pass" if ok else ("fail" if hard else "warn"),
                 None if value is None or np.isnan(value) else round(float(value), 3), f"[{lo}, {hi}]")


# =============================================================== 1. statistical validation
def statistical_checks(ds) -> list[Check]:
    o, lab, dev, cells = ds.observations, ds.labels, ds.devices_truth.set_index("device_id"), ds.cells_truth
    ok = ~o.device_id.map(dev.is_sybil).values                     # Sybil reports are intentionally tampered
    o, lab = o[ok].reset_index(drop=True), lab[ok].reset_index(drop=True)
    lte = o[o.technology == "LTE"]
    out = [_range_check("lte_rsrp_median_dbm", lte.rsrp_dbm.median()),
           _range_check("lte_rsrp_p05_dbm", lte.rsrp_dbm.quantile(.05)),
           _range_check("lte_rsrp_p95_dbm", lte.rsrp_dbm.quantile(.95)),
           _range_check("lte_rsrq_median_db", lte.rsrq_db.median()),
           _range_check("mean_neighbours_per_obs", o.n_neighbours[o.n_neighbours >= 0].mean())]
    # handover statistics by mobility class + ping-pong
    s = o.sort_values(["device_id", "timestamp"])
    s["mob"] = s.device_id.map(dev.mobility)
    s["prev"] = s.groupby("device_id").cell_id.shift()
    s["prev2"] = s.groupby("device_id").cell_id.shift(2)
    s["chg"] = s.prev.notna() & (s.cell_id != s.prev)
    hours = (s.timestamp.max() - s.timestamp.min()).total_seconds() / 3600
    per_dev = s.groupby(["mob", "device_id"]).chg.sum() / hours
    for m in ("stationary", "pedestrian", "vehicle"):
        out.append(_range_check(f"handovers_per_h_{m}_median", per_dev[m].median() if m in per_dev.index.get_level_values(0) else np.nan))
    ho = s.chg.sum()
    out.append(_range_check("pingpong_rate", float(((s.chg) & (s.cell_id == s.prev2)).sum() / ho) if ho else np.nan))
    # distance dependence: RSRP vs log10(distance to serving cell) (normal LTE rows, unambiguous cell ids)
    uniq = cells[(cells.technology == "LTE") & ~cells.mobile & ~cells.is_rogue].drop_duplicates("cell_id", keep=False)
    j = lab.join(uniq.set_index("cell_id")[["x_m", "y_m"]], on="true_cell_id")
    m = (o.technology == "LTE") & (lab.label_class == "normal") & j.x_m.notna() & o.rsrp_dbm.notna()
    if m.sum() > 200:
        dist = np.maximum(np.hypot(j.true_x_m[m] - j.x_m[m], j.true_y_m[m] - j.y_m[m]), 30.0)
        out.append(_range_check("rsrp_vs_log10_distance_slope", float(np.polyfit(np.log10(dist), o.rsrp_dbm[m], 1)[0])))
    # temporal correlation: lag-1 autocorrelation of RSRP while camped on the same cell
    d = s[(s.technology == "LTE")].copy()
    d["r1"] = d.groupby("device_id").rsrp_dbm.shift()
    d = d[(d.cell_id == d.prev) & d.r1.notna() & d.rsrp_dbm.notna()]
    ac = {}
    for mname, g in d.groupby("mob"):
        gm = g.assign(a=g.rsrp_dbm - g.groupby("device_id").rsrp_dbm.transform("mean"),
                      b=g.r1 - g.groupby("device_id").r1.transform("mean"))
        ac[mname] = float((gm.a * gm.b).sum() / np.sqrt((gm.a ** 2).sum() * (gm.b ** 2).sum()))
    out.append(_range_check("stationary_rsrp_lag1_autocorr", ac.get("stationary", np.nan)))
    out.append(Check("rsrp_lag1_autocorr_by_mobility", "pass", json.dumps({k: round(v, 3) for k, v in ac.items()}),
                     "informational"))
    # stationarity of the normal class over time
    t = (lte.timestamp - lte.timestamp.min()).dt.total_seconds()
    nrm = (lab.label_class[lte.index] == "normal").values
    half = t.max() / 2
    a, b = lte.rsrp_dbm[nrm & (t < half).values].dropna(), lte.rsrp_dbm[nrm & (t >= half).values].dropna()
    out.append(_range_check("normal_rsrp_ks_first_vs_second_half", float(ks_2samp(a, b).statistic) if len(a) and len(b) else np.nan))
    r = lte[["rsrp_dbm", "rsrq_db"]].dropna()
    out.append(_range_check("rsrp_rsrq_spearman", float(spearmanr(r.rsrp_dbm, r.rsrq_db)[0]) if len(r) > 50 else np.nan))
    # missingness consistency
    miss_ok = all(("rsrq_db" in json.loads(x)) for x in lte.missing_reasons[lte.rsrq_db.isna()].head(2000))
    out.append(Check("missing_values_have_reasons", "pass" if miss_ok else "fail", bool(miss_ok), "all nulls explained"))
    return out


# =============================================================== 2. temporal leakage
def temporal_split(ds, fractions=(0.6, 0.2, 0.2), embargo_s: float = 120.0, event_aware: bool = True) -> dict[str, np.ndarray]:
    """Chronological train/val/test boolean masks with an embargo gap; events crossing a boundary are dropped
    from every split except the one holding most of their rows."""
    o, lab = ds.observations, ds.labels
    t = (o.timestamp - o.timestamp.min()).dt.total_seconds().values
    T = t.max()
    b1, b2 = T * fractions[0], T * (fractions[0] + fractions[1])
    masks = {"train": t < b1 - embargo_s, "val": (t >= b1 + embargo_s) & (t < b2 - embargo_s), "test": t >= b2 + embargo_s}
    if event_aware:
        eid = lab.event_id.values
        for ev in pd.unique(eid[pd.notna(eid)]):
            m = eid == ev
            counts = {k: int((v & m).sum()) for k, v in masks.items()}
            keep = max(counts, key=counts.get)
            for k in masks:
                if k != keep:
                    masks[k] = masks[k] & ~m
    return masks


def audit_split(ds, masks: dict[str, np.ndarray], embargo_s: float = 120.0) -> list[Check]:
    o, lab = ds.observations, ds.labels
    t = (o.timestamp - o.timestamp.min()).dt.total_seconds().values
    names = list(masks)
    out = []
    overlap = sum(int((masks[a] & masks[b]).sum()) for i, a in enumerate(names) for b in names[i + 1:])
    out.append(Check("split_rows_disjoint", "pass" if overlap == 0 else "fail", overlap, "0 shared rows"))
    gaps = {}
    for a, b in zip(names[:-1], names[1:]):
        if masks[a].any() and masks[b].any():
            gaps[f"{a}->{b}"] = float(t[masks[b]].min() - t[masks[a]].max())
    out.append(Check("temporal_embargo_respected", "pass" if all(g >= embargo_s for g in gaps.values()) else "fail",
                     json.dumps({k: round(v, 1) for k, v in gaps.items()}), f">= {embargo_s}s between splits"))
    shared = [ev for ev in pd.unique(lab.event_id.dropna())
              if sum(bool((masks[k] & (lab.event_id.values == ev)).any()) for k in names) > 1]
    out.append(Check("no_event_spans_splits", "pass" if not shared else "fail", len(shared), "0 events in >1 split",
                     ",".join(map(str, shared[:5]))))
    for k in names:
        present = set(lab.label_class[masks[k]])
        miss = {"simulated_malicious", "anomalous_benign"} - present
        out.append(Check(f"{k}_has_attack_and_benign_classes", "pass" if not miss else "warn", ",".join(sorted(present)),
                         "malicious + benign present", f"missing: {sorted(miss)}" if miss else ""))
    return out


def random_split_leakage(ds, delta_s: float = 30.0, test_frac: float = 0.2, seed: int = 0) -> Check:
    """Why random row splits are invalid: share of test rows with a same-device train row within delta_s."""
    o = ds.observations
    t = (o.timestamp - o.timestamp.min()).dt.total_seconds().values
    test = np.random.default_rng(seed).random(len(o)) < test_frac
    df = pd.DataFrame({"dev": o.device_id.values, "t": t, "test": test}).sort_values(["dev", "t"])
    prev_train = df.groupby("dev").apply(lambda g: pd.Series(np.where(~g.test, g.t, np.nan), index=g.index).ffill(),
                                         include_groups=False)
    prev_train = prev_train.reset_index(level=0, drop=True).reindex(df.index)
    near = ((df.t - prev_train) <= delta_s)[df.test]
    frac = float(near.mean())
    return Check("random_row_split_neighbour_leakage", "warn" if frac > 0.5 else "pass", round(frac, 3), "informational",
                 f"{frac:.0%} of randomly-split test rows have a same-device train row within {delta_s:.0f}s: "
                 "never evaluate on random row splits")


def time_proxy_check(ds, max_n: int = 20000) -> list[Check]:
    """Timestamp must not act as a label proxy. Events occupy fixed windows, so report how separable time is."""
    o, lab = ds.observations, ds.labels
    t = (o.timestamp - o.timestamp.min()).dt.total_seconds().values
    rng = np.random.default_rng(0)
    out = []
    for cls in ("simulated_malicious", "anomalous_benign", "reporter_integrity"):
        a, b = t[lab.label_class.values == cls], t[lab.label_class.values == "normal"]
        if len(a) < 20:
            continue
        a, b = rng.choice(a, min(len(a), max_n), replace=False), rng.choice(b, min(len(b), max_n), replace=False)
        auc = mannwhitneyu(a, b).statistic / (len(a) * len(b))
        sep = float(max(auc, 1 - auc))
        out.append(Check(f"time_separability_{cls}", "pass" if sep < 0.85 else "warn", round(sep, 3), "< 0.85",
                         "exclude timestamp / time-of-run from model features" if sep >= 0.85 else ""))
    return out


# =============================================================== 3. cross-seed generalisation
def _fit(X, y, iters=100):
    """HistGradientBoosting on columns that vary (constant/all-null columns break its binning)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    cols = [c for c in X.columns if X[c].nunique(dropna=True) > 1]
    clf = HistGradientBoostingClassifier(max_iter=iters, random_state=0).fit(X[cols], y)
    return lambda Z: clf.predict_proba(Z[cols])[:, 1]


def cross_seed_report(datasets: dict[int, object], positive: str = "simulated_malicious") -> list[Check]:
    """datasets: seed -> Dataset. Compares feature drift between seeds and random-split vs held-out-seed performance."""
    from sklearn.metrics import average_precision_score

    seeds = sorted(datasets)
    out: list[Check] = []
    norm = {s: datasets[s].observations[datasets[s].labels.label_class.values == "normal"] for s in seeds}
    for f in FEATURES[:5]:
        if min(int(norm[s][f].notna().sum()) for s in seeds) < 50:
            out.append(Check(f"seed_drift_ks_{f}", "pass", "skipped", "needs >= 50 non-null rows per seed",
                             "feature is almost always null in normal data"))
            continue
        ks = [ks_2samp(norm[a][f].dropna(), norm[b][f].dropna()).statistic for i, a in enumerate(seeds) for b in seeds[i + 1:]]
        mx = float(max(ks))
        out.append(Check(f"seed_drift_ks_{f}", "pass" if mx < 0.2 else "warn", round(mx, 3), "< 0.20 across seed pairs"))

    def xy(s):
        o, l = datasets[s].observations, datasets[s].labels
        keep = l.label_class.isin(["normal", positive]).values
        X = o.loc[keep, FEATURES].astype(float)
        return X, (l.label_class.values[keep] == positive).astype(int)

    if len(seeds) >= 2:
        X0, y0 = xy(seeds[0])
        rng = np.random.default_rng(0)
        te = rng.random(len(X0)) < 0.3
        ap_rand = average_precision_score(y0[te], _fit(X0[~te], y0[~te])(X0[te]))
        pred = _fit(X0, y0)
        aps = [average_precision_score(xy(s)[1], pred(xy(s)[0])) for s in seeds[1:]]
        ap_x, prev = float(np.mean(aps)), float(np.mean([xy(s)[1].mean() for s in seeds[1:]]))
        out.append(Check("random_split_pr_auc", "pass", round(float(ap_rand), 3), "informational (inflated by row leakage)"))
        out.append(Check("held_out_seed_pr_auc", "pass", round(ap_x, 3), f"informational (base rate {prev:.3f})"))
        gap = float(ap_rand - ap_x)
        out.append(Check("random_vs_cross_seed_gap", "warn" if gap > 0.15 else "pass", round(gap, 3), "<= 0.15",
                         "random-split scores overstate generalisation" if gap > 0.15 else ""))
        out.append(Check("measurement_only_baseline_above_chance", "pass" if ap_x > 1.5 * prev else "warn",
                         round(ap_x / max(prev, 1e-9), 2), "PR-AUC / base-rate > 1.5",
                         "scenario is not trivially detectable from raw measurements" if ap_x <= 1.5 * prev else
                         "raw measurements carry some signal (expected for strong rogues)"))
        out += _per_scenario(datasets, seeds)
    return out


def _per_scenario(datasets, seeds) -> list[Check]:
    """Held-out-seed PR-AUC / base rate per attack scenario using raw measurements only: shows which attacks are
    trivially visible (e.g. 2G downgrade) and which need neighbour/graph/consensus evidence."""
    from sklearn.metrics import average_precision_score

    def rows(sd, kind):
        d = datasets[sd]
        scen = d.labels.event_id.map(d.events.set_index("event_id").scenario)
        keep = ((scen == kind) | (d.labels.label_class == "normal")).values
        return d.observations.loc[keep, FEATURES].astype(float), (scen.values[keep] == kind).astype(int)

    out = []
    for kind in ("cloned_parameters", "evasive_clone", "mobile_anomaly", "downgrade_like"):
        X0, y0 = rows(seeds[0], kind)
        if y0.sum() < 20:
            continue
        pred = _fit(X0, y0, 80)
        ratios = []
        for sd in seeds[1:]:
            X, y = rows(sd, kind)
            if y.sum() >= 20:
                ratios.append(average_precision_score(y, pred(X)) / max(y.mean(), 1e-9))
        if ratios:
            r = float(np.mean(ratios))
            out.append(Check(f"raw_measurement_lift_{kind}", "pass", round(r, 1), "informational (PR-AUC / base rate)",
                             "easy from raw measurements" if r > 20 else "needs richer evidence" if r < 5 else "moderate"))
    return out


# =============================================================== report
def report_to_dict(checks: list[Check]) -> dict:
    n = {k: sum(c.status == k for c in checks) for k in ("pass", "warn", "fail")}
    return {"summary": n, "checks": [asdict(c) for c in checks]}


def report_markdown(checks: list[Check], title="RTR-SIM validation report") -> str:
    n = report_to_dict(checks)["summary"]
    icon = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
    L = [f"# {title}", "", f"pass {n['pass']} · warn {n['warn']} · fail {n['fail']}", "",
         "Ranges are engineering plausibility bands, not measured ground truth.", "",
         "| status | check | value | expected | note |", "|---|---|---|---|---|"]
    L += [f"| {icon[c.status]} | {c.name} | {c.value} | {c.expected} | {c.detail} |" for c in checks]
    return "\n".join(L) + "\n"


def full_audit(ds, extra_datasets: dict | None = None, embargo_s: float = 120.0) -> list[Check]:
    checks = statistical_checks(ds)
    masks = temporal_split(ds, embargo_s=embargo_s)
    checks += audit_split(ds, masks, embargo_s) + [random_split_leakage(ds)] + time_proxy_check(ds)
    if extra_datasets:
        checks += cross_seed_report({ds.config.seed: ds, **extra_datasets})
    return checks
