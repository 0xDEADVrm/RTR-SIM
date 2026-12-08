"""RTR-SIM v0.4.1 leakage investigation (evidence for docs/design_v0.4_evaluation_integrity.md).

Measures, on freshly generated data, which features/protocols create shortcuts. Deterministic (fixed seeds,
HistGradientBoosting random_state=0). Does NOT modify the simulator. Run from the repository root:
    .venv/bin/python scripts/investigate_leakage.py            # ~2-3 min, writes docs/evidence/leakage_investigation_v0.4.1.json
Config: 40 sites, 120 devices, 3600 s, radius 1400 m, seeds 1-4 (mid-size; NOT the 300-device default).
All AUCs are single- or multi-feature HistGB scores on rows of the *held-out* partition; AUC 1.0 here means
"separable by a simulator artifact", not "detectable in the real world".
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtr_sim.config import PRESETS, ScenarioSpec, SimConfig  # noqa: E402
from rtr_sim.generator import generate  # noqa: E402
from rtr_sim.splits import device_holdout  # noqa: E402

BASE = dict(n_sites=40, n_devices=120, duration_s=3600, city_radius_m=1400)
T0 = pd.Timestamp("2027-03-01T08:00:00Z")                 # SimConfig.start_time default
CLS = ["reporter_integrity", "simulated_malicious", "anomalous_benign"]
TIME_FEATS = ["t_abs", "phase_off", "on_grid", "subsec_ms", "dt_prev", "dt_std5"]
RAW = ["rsrp", "rsrq", "n_nb", "acc", "fresh", "loc_null", "perm", "tech", "rsrp_std5", "tac", "pci", "earfcn"]
NUM = TIME_FEATS + RAW


def gen(seed, scenarios=None):
    return generate(SimConfig(seed=seed, scenarios=scenarios, **BASE))


def randomized_schedule(seed, duration=3600):
    """PROTOTYPE of an opt-in randomized schedule (not part of the simulator): shuffled kinds, +-30% durations, random gaps."""
    rng = np.random.default_rng(seed + 1000)
    kinds = [k for k, _, _ in PRESETS["standard"]]
    rng.shuffle(kinds)
    base = {k: d for k, _, d in PRESETS["standard"]}
    durs = [max(60, int(duration * base[k] * rng.uniform(0.7, 1.3))) for k in kinds]
    gaps = rng.dirichlet(np.ones(len(kinds) + 1)) * (duration - sum(durs) - 600)
    t, out = 300 + gaps[0], []
    for k, d, g in zip(kinds, durs, gaps[1:]):
        out.append(ScenarioSpec(kind=k, start_s=int(t), duration_s=d))
        t += d + g
    return out


def frame(ds):
    o, l = ds.observations, ds.labels
    t_abs = (o.timestamp - T0).dt.total_seconds().values       # absolute simulation time (not relative to first report)
    df = pd.DataFrame({
        "device_id": o.device_id.values, "cell_id": o.cell_id.values, "t_abs": t_abs, "cls": l.label_class.values,
        "event_id": l.event_id.values, "rsrp": o.rsrp_dbm.values, "rsrq": o.rsrq_db.values, "rssi": o.rssi_dbm.values,
        "n_nb": o.n_neighbours.values, "acc": o.accuracy_m.values, "fresh": o.freshness_s.values,
        "loc_null": o.latitude.isna().astype(float).values, "perm": pd.Categorical(o.permission_status).codes.astype(float),
        "tech": (o.technology == "GSM").astype(float).values, "tac": o.tac.astype(float).values,
        "pci": o.pci.astype(float).values, "earfcn": o.earfcn.astype(float).values})
    df["phase_off"] = np.minimum(t_abs % 10, 10 - t_abs % 10)
    df["on_grid"] = (df.phase_off < 1e-3).astype(float)
    df["subsec_ms"] = np.round((t_abs * 1000) % 1000, 0)
    df = df.sort_values(["device_id", "t_abs"])
    g = df.groupby("device_id")
    df["dt_prev"] = g.t_abs.diff()
    df["dt_std5"] = g.dt_prev.transform(lambda s: s.rolling(5, min_periods=3).std())
    df["rsrp_std5"] = g.rsrp.transform(lambda s: s.rolling(5, min_periods=3).std())
    return df.sort_index()


def sub(df, pos):
    return df[df.cls.isin(["normal", pos])]


def fit_predict(tr, te, feats, pos, iters=60):
    a, b = sub(tr, pos), sub(te, pos)
    if (a.cls == pos).sum() < 20 or (b.cls == pos).sum() < 20:
        return None, None
    feats = [f for f in feats if a[f].nunique(dropna=True) > 1]
    if not feats:
        return None, None                              # constant feature in this training slice: AUC undefined
    m = HistGradientBoostingClassifier(max_iter=iters, random_state=0).fit(a[feats], (a.cls == pos).astype(int))
    return (b.cls == pos).astype(int).values, m.predict_proba(b[feats])[:, 1]


def auc(tr, te, feats, pos):
    y, s = fit_predict(tr, te, feats, pos)
    return float(roc_auc_score(y, s)) if y is not None else None


def auc_te(tr, te, key, pos):
    """Identity leakage: target-encode an identifier on the train partition and score the test partition."""
    a, b = sub(tr, pos), sub(te, pos)
    if (b.cls == pos).sum() < 20:
        return None
    prior, r = (a.cls == pos).mean(), (a.cls == pos).groupby(a[key]).agg(["mean", "count"])
    enc = (r["mean"] * r["count"] + prior * 5) / (r["count"] + 5)
    return float(roc_auc_score((b.cls == pos).astype(int), b[key].map(enc).fillna(prior)))


def r3(x):
    return None if x is None else round(float(x), 3)


def main():
    out = {"config": BASE, "seeds": [1, 2, 3, 4]}
    std = {s: frame(gen(s)) for s in (1, 2, 3, 4)}
    rnd = {s: frame(gen(s, randomized_schedule(s))) for s in (1, 2, 3, 4)}
    tr_s, te_s = pd.concat([std[1], std[2]]), pd.concat([std[3], std[4]])
    tr_r, te_r = pd.concat([rnd[1], rnd[2]]), pd.concat([rnd[3], rnd[4]])
    d1 = std[1]
    msk = np.random.default_rng(0).random(len(d1)) < 0.7
    rand_tr, rand_te = d1[msk], d1[~msk]
    cut = d1.t_abs.max() * 0.7
    tb_tr, tb_te = d1[d1.t_abs < cut - 120], d1[d1.t_abs >= cut + 120]
    hold = set(device_holdout(d1.device_id.unique(), 0.3, 1)["heldout"])
    dv_tr, dv_te = d1[~d1.device_id.isin(hold)], d1[d1.device_id.isin(hold)]

    out["base_rates_seed1"] = d1.cls.value_counts().to_dict()
    # A. single-feature held-out AUC by protocol
    A = []
    for pos in CLS:
        for f in NUM:
            A.append({"class": pos, "feature": f, "random_rows": r3(auc(rand_tr, rand_te, [f], pos)),
                      "cross_seed_fixed_schedule": r3(auc(tr_s, te_s, [f], pos)),
                      "cross_seed_randomized_schedule": r3(auc(tr_r, te_r, [f], pos))})
    out["A_single_feature_auc"] = A
    # B. identity leakage
    B = []
    for pos in CLS:
        for key in ("device_id", "cell_id"):
            B.append({"class": pos, "identifier": key, "random_rows": r3(auc_te(rand_tr, rand_te, key, pos)),
                      "time_block": r3(auc_te(tb_tr, tb_te, key, pos)), "device_heldout": r3(auc_te(dv_tr, dv_te, key, pos)),
                      "cross_seed": r3(auc_te(tr_s, te_s, key, pos))})
    out["B_identity_target_encoding_auc"] = B
    # C. reporter_integrity anatomy
    ri, on = d1.cls == "reporter_integrity", d1.on_grid == 1
    nrm = d1.cls == "normal"
    out["C_reporter_integrity"] = {
        "on_grid_precision": r3((ri & on).sum() / on.sum()), "on_grid_recall": r3((ri & on).sum() / ri.sum()),
        "normal_rows_on_grid": int((nrm & on).sum()), "normal_rows": int(nrm.sum()),
        "sybil_accuracy_m_values": {str(k): int(v) for k, v in d1[ri].acc.value_counts().items()},
        "normal_accuracy_m_range": [float(d1[nrm].acc.min()), float(d1[nrm].acc.max())],
        "sybil_rsrp_unique_per_device_max": int(d1[ri].groupby("device_id").rsrp.nunique().max())}
    # D. coverage
    def cov(parts):
        return {n: {**{k: int(d.cls.value_counts().get(k, 0)) for k in ["normal"] + CLS}, "events": int(d.event_id.dropna().nunique())}
                for n, d in parts.items()}
    T = d1.t_abs.max()
    b1, b2 = T * 0.6, T * 0.8
    out["D_coverage"] = {
        "single_seed_chronological_60_20_20_embargo120": cov({"train": d1[d1.t_abs < b1 - 120],
                                                              "val": d1[(d1.t_abs >= b1 + 120) & (d1.t_abs < b2 - 120)],
                                                              "test": d1[d1.t_abs >= b2 + 120]}),
        "seed_level_train12_val3_test4": cov({"train": tr_s, "val": std[3], "test": std[4]})}
    out["E_corner_split_row_retention_60_20_20"] = round(0.6 ** 2 + 0.2 ** 2 + 0.2 ** 2, 3)
    # F. constant-value artifact scan (pooled fixed-schedule seeds)
    pool = pd.concat(std.values())
    pool["phase_r"], pool["dt_prev_r"] = pool.phase_off.round(3), pool.dt_prev.round(3)
    F = []
    for pos in CLS:
        s = pool[pool.cls.isin(["normal", pos])]
        for c in ["rsrp", "rsrq", "rssi", "n_nb", "acc", "fresh", "pci", "earfcn", "tac", "phase_r", "dt_prev_r", "subsec_ms", "loc_null", "perm"]:
            for v, cnt in s[s.cls == pos][c].round(3).value_counts().head(5).items():
                prec = (s[s[c].round(3) == v].cls == pos).mean()
                if cnt >= 20 and prec >= 0.8:
                    F.append({"class": pos, "column": c, "value": float(v), "support": int(cnt), "precision": r3(prec),
                              "recall_of_class": r3(cnt / (s.cls == pos).sum())})
    out["F_constant_value_artifacts"] = F
    # G. feature-set ablation + canaries (multi-feature, cross-seed fixed schedule)
    ident = ("tac", "pci", "earfcn")
    sets = {"all_features": NUM, "no_time_features": RAW, "no_time_no_accuracy": [f for f in RAW if f != "acc"],
            "no_time_no_acc_no_radio_identity": [f for f in RAW if f != "acc" and f not in ident],
            "no_time_no_acc_no_identity_no_frozen_rsrp": [f for f in RAW if f not in ("acc", "rsrp_std5") + ident],
            "CANARY_time_only(t_abs)": ["t_abs"], "CANARY_cell_id_only": ["cell_id"]}
    G = []
    for pos in CLS:
        for name, feats in sets.items():
            y, s = fit_predict(tr_s, te_s, feats, pos)
            if y is not None:
                G.append({"class": pos, "feature_set": name, "roc_auc": r3(roc_auc_score(y, s)),
                          "pr_auc": r3(average_precision_score(y, s)), "base_rate": r3(y.mean())})
    out["G_feature_set_ablation_cross_seed"] = G
    path = Path(__file__).resolve().parents[1] / "docs" / "evidence" / "leakage_investigation_v0.4.1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {path}")
    print(json.dumps({k: out[k] for k in ("base_rates_seed1", "C_reporter_integrity", "D_coverage", "F_constant_value_artifacts")}, indent=1, default=float))
    print(pd.DataFrame(B).to_string(index=False))
    print(pd.DataFrame(G).to_string(index=False))
    flagged = pd.DataFrame(A)
    flagged = flagged[(flagged[["random_rows", "cross_seed_fixed_schedule", "cross_seed_randomized_schedule"]].max(axis=1) > 0.8)]
    print(flagged.to_string(index=False))


if __name__ == "__main__":
    main()
