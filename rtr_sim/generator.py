"""Main simulation loop. Produces observations, labels (ground truth) and truth tables separately."""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SimConfig
from .fleet import NS, Fleet
from .network import GSM, LTE, build_legit_network
from .scenarios import PRECEDENCE, build_events
from .signal import SENTINEL, ShadowField, lte_quality, received_power

LTE_MIN, GSM_MIN, HYST = -118.0, -100.0, 5.0
K_LTE, K_GSM = 6, 4
REASONS = {1: "modem_unsupported", 2: "transient_dropout", 3: "permission_denied", 4: "api_unavailable"}
STREAMS = ["city", "devices", "events", "shadow", "noise", "missing", "poison", "ref"]


@dataclass
class Dataset:
    observations: pd.DataFrame
    neighbours: pd.DataFrame
    labels: pd.DataFrame            # GROUND TRUTH
    events: pd.DataFrame            # GROUND TRUTH
    cells_truth: pd.DataFrame       # GROUND TRUTH
    devices_truth: pd.DataFrame     # GROUND TRUTH
    reference_cells: pd.DataFrame   # OpenCellID-like public reference (incomplete, noisy)
    config: SimConfig

    TABLES = ("observations", "neighbours", "labels", "events", "cells_truth", "devices_truth", "reference_cells")

    def content_hash(self) -> str:
        h = hashlib.sha256()
        for name in self.TABLES:
            df = getattr(self, name)
            h.update(name.encode())
            h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
        return h.hexdigest()


def _streams(seed: int) -> dict:
    return {n: np.random.default_rng(s) for n, s in zip(STREAMS, np.random.SeedSequence(seed).spawn(len(STREAMS)))}


def generate(cfg: SimConfig) -> Dataset:
    rs = _streams(cfg.seed)
    net = build_legit_network(cfg, rs["city"])
    fleet = Fleet(cfg, rs["devices"])
    events = build_events(cfg, net, fleet, rs["events"])
    net.finalize()
    shadow = ShadowField(rs["shadow"], net.n)
    rn, rm, rp = rs["noise"], rs["missing"], rs["poison"]

    D, rows_ix = fleet.n, np.arange(fleet.n)
    lte, gsm = net.lte_cols, net.gsm_cols
    lte_local = -np.ones(net.n, int); lte_local[lte] = np.arange(len(lte))
    gsm_local = -np.ones(net.n, int); gsm_local[gsm] = np.arange(len(gsm))
    load_l, ch_l = net.load[lte].astype(float), net.channel[lte]
    prev = -np.ones(D, int)
    cos_lat = np.cos(np.radians(cfg.origin_lat))
    obs_chunks: list[dict] = []
    nb_chunks: list[dict] = []
    key0 = 0

    for step in range(cfg.n_steps):
        t = float(step * cfg.interval_s)
        rx = received_power(fleet.pos, net.positions(t), net, shadow, fleet.indoor_loss, fleet.bias, rn)
        att_all, att_lte = np.zeros(D), np.zeros(D)
        for ev in events:
            if ev.active(t):
                a, l = ev.modifiers(t, fleet.pos, rn)
                att_all += a; att_lte += l
        rx -= att_all[:, None]
        rx[:, lte] -= att_lte[:, None]
        rx = np.where(net.active(t)[None, :], rx, SENTINEL)
        rx_l, rx_g = rx[:, lte], rx[:, gsm]

        # ---- cell selection with hysteresis; LTE preferred, 2G fallback ----
        hl, hg = np.zeros_like(rx_l), np.zeros_like(rx_g)
        m = prev >= 0
        ml = m & (net.rat[np.maximum(prev, 0)] == LTE)
        mg = m & ~ml
        hl[rows_ix[ml], lte_local[prev[ml]]] = HYST
        hg[rows_ix[mg], gsm_local[prev[mg]]] = HYST
        bl, bg = np.argmax(rx_l + hl, axis=1), np.argmax(rx_g + hg, axis=1)
        best_l, best_g = rx_l[rows_ix, bl], rx_g[rows_ix, bg]
        use_l = best_l >= LTE_MIN
        use_g = ~use_l & (best_g >= GSM_MIN)
        has = use_l | use_g
        serv = np.where(use_l, lte[bl], np.where(use_g, gsm[bg], -1))
        prev = serv.copy()
        sv = np.maximum(serv, 0)

        rsrq, rssnr = lte_quality(rx_l, load_l, ch_l, bl)
        rsrp = np.where(use_l, np.clip(np.round(best_l), -140, -44), np.nan)
        rsrq = np.where(use_l, np.round(rsrq), np.nan)
        rssnr = np.where(use_l, np.round(rssnr), np.nan)
        rssi = np.where(use_g, np.clip(np.round(best_g), -110, -48), np.nan)

        cell_id, area, phys, chan = net.cell_id[sv].copy(), net.area[sv].copy(), net.phys_id[sv].copy(), net.channel[sv].copy()

        # ---- neighbour lists ----
        tl = rx_l.copy(); tl[rows_ix, bl] = SENTINEL
        ol = np.argsort(-tl, axis=1)[:, :K_LTE]
        vl = (np.take_along_axis(tl, ol, 1) >= -122) & use_l[:, None] & fleet.nb_ok[:, None]
        tg = rx_g.copy(); tg[rows_ix, bg] = SENTINEL
        og = np.argsort(-tg, axis=1)[:, :K_GSM]
        vg = (np.take_along_axis(tg, og, 1) >= GSM_MIN) & use_g[:, None] & fleet.nb_ok[:, None]
        nb_cols_l, nb_cols_g = lte[ol], gsm[og]

        # ---- reporter manipulation (Sybil framing + frozen/replayed measurements) ----
        tampered = np.zeros(D, bool)
        loc_override = None
        for ev in events:
            if ev.kind == "reporting_poisoning" and ev.active(t):
                sm = ev.sybil & use_l
                fr = net.rows[ev.frame_row]
                new = sm & np.isnan(ev.frozen[:, 0])
                ev.frozen[new] = np.c_[rsrp, rsrq, rssnr][new]
                rsrp[sm], rsrq[sm], rssnr[sm] = ev.frozen[sm, 0], ev.frozen[sm, 1], ev.frozen[sm, 2]
                cell_id[sm], area[sm], chan[sm] = fr["cell_id"], fr["area"], fr["channel"]
                phys[sm] = (fr["phys_id"] + rp.integers(1, 503, D)[sm]) % 504   # inconsistent PCI
                loc_override = (sm, np.array([fr["x"], fr["y"]]) + rp.normal(0, 150, (D, 2)))
                tampered |= sm

        # ---- missingness / device behaviour ----
        u = rm.random((D, 4))
        rsrq_c = np.where(~use_l, 0, np.where(~fleet.rsrq_ok, 1, np.where(u[:, 0] < 0.01, 2, 0)))
        rssnr_c = np.where(~use_l, 0, np.where(~fleet.rssnr_ok, 1, np.where(u[:, 1] < 0.01, 2, 0)))
        loc_c = np.where(fleet.perm == "denied", 3, np.where(u[:, 2] < 0.02, 2, 0))
        nb_c = np.where(has & ~fleet.nb_ok, 4, 0)
        rsrq = np.where(rsrq_c > 0, np.nan, rsrq)
        rssnr = np.where(rssnr_c > 0, np.nan, rssnr)
        fresh = np.round(np.minimum(rm.exponential(2.0, D), 30.0), 1)
        rep = has & (u[:, 3] >= cfg.report_dropout)

        claimed = fleet.pos + rn.normal(0, 1, (D, 2)) * fleet.loc_sigma[:, None]
        acc = np.round(fleet.loc_sigma * (0.8 + 0.8 * rn.random(D)), 0)
        if loc_override is not None:
            sm, lo = loc_override
            claimed[sm], acc[sm], loc_c[sm] = lo[sm], 200.0, 0
        lat = cfg.origin_lat + claimed[:, 1] / 111_320.0
        lon = cfg.origin_lon + claimed[:, 0] / (111_320.0 * cos_lat)
        lat, lon, acc = (np.where(loc_c > 0, np.nan, a) for a in (lat, lon, acc))

        ts = t + fleet.phase + np.clip(rn.normal(0, 0.4, D), -1, 1)
        ts = np.where(tampered, t, ts)                                   # Sybils share an exact clock

        # ---- ground-truth labelling (kept separate from features) ----
        ev_idx = -np.ones(D, int)
        s_rogue = net.is_rogue[sv] & has
        nb_rogue = ((net.is_rogue[nb_cols_l] & vl).any(1)) | ((net.is_rogue[nb_cols_g] & vg).any(1))
        for ev in sorted(events, key=lambda e: PRECEDENCE[e.label_class]):
            mk = ev.affected(t, fleet.pos)
            if ev.kind in ("cloned_parameters", "mobile_anomaly"):   # evidence-bearing observations only
                seen = (net.ev_code[sv] == ev.idx) & has
                seen |= ((net.ev_code[nb_cols_l] == ev.idx) & vl).any(1) | ((net.ev_code[nb_cols_g] == ev.idx) & vg).any(1)
                mk = mk & seen
            ev_idx[mk & rep] = ev.idx

        keys = np.where(rep, key0 + np.cumsum(rep) - 1, -1)
        key0 += int(rep.sum())
        n_nb = vl.sum(1) + vg.sum(1)
        obs_chunks.append(dict(
            key=keys[rep], dev=rows_ix[rep], ts=ts[rep], rat=np.where(use_l, LTE, GSM)[rep], cell_id=cell_id[rep],
            area=area[rep], phys=phys[rep], chan=chan[rep], rsrp=rsrp[rep], rsrq=rsrq[rep], rssnr=rssnr[rep],
            rssi=rssi[rep], lat=lat[rep], lon=lon[rep], acc=acc[rep], fresh=fresh[rep], n_nb=n_nb[rep],
            rsrq_c=rsrq_c[rep], rssnr_c=rssnr_c[rep], loc_c=loc_c[rep], nb_c=nb_c[rep], ev=ev_idx[rep],
            s_rogue=s_rogue[rep], nb_rogue=nb_rogue[rep]))
        for mask, cols, ordr, top, rat in ((vl, nb_cols_l, ol, tl, LTE), (vg, nb_cols_g, og, tg, GSM)):
            mk = mask & rep[:, None]
            dv, kk = np.nonzero(mk)
            if len(dv):
                cc = cols[dv, kk]
                pw = np.clip(np.round(np.take_along_axis(top, ordr, 1)[dv, kk]), -140 if rat == LTE else -110,
                             -44 if rat == LTE else -48)
                nb_chunks.append(dict(key=keys[dv], rat=np.full(len(dv), rat),
                                      pci=np.where(rat == LTE, net.phys_id[cc], -1), chan=net.channel[cc], pw=pw))
        fleet.step(cfg.interval_s, rn)

    return _assemble(cfg, net, fleet, events, obs_chunks, nb_chunks, rs["ref"])


def _assemble(cfg, net, fleet, events, obs_chunks, nb_chunks, rng_ref) -> Dataset:
    cat = lambda ch, k: np.concatenate([c[k] for c in ch])
    O = {k: cat(obs_chunks, k) for k in obs_chunks[0]}
    n = len(O["key"])
    t0 = np.datetime64(pd.Timestamp(cfg.start_time).tz_convert("UTC").tz_localize(None), "ms")
    to_ts = lambda s: pd.to_datetime(t0 + (np.asarray(s) * 1000).astype("timedelta64[ms]"), utc=True)
    obs_id = np.array([str(uuid.uuid5(NS, f"{cfg.seed}:obs:{k}")) for k in O["key"]])
    is_l = O["rat"] == LTE

    def nint(values, mask):
        s = pd.array(np.where(mask, values, 0), dtype="Int64")
        s[~mask] = pd.NA
        return s

    reasons = []
    names = [("rsrq_db", O["rsrq_c"]), ("rssnr_db", O["rssnr_c"]), ("location", O["loc_c"]), ("neighbours", O["nb_c"])]
    for i in range(n):
        reasons.append(json.dumps({f: REASONS[int(c[i])] for f, c in names if c[i] > 0}, sort_keys=True))
    d = O["dev"]
    obs = pd.DataFrame({
        "observation_id": obs_id, "device_id": fleet.ids[d], "timestamp": to_ts(O["ts"]),
        "technology": np.where(is_l, "LTE", "GSM"), "mcc": cfg.mcc, "mnc": cfg.mnc,
        "tac": nint(O["area"], is_l), "lac": nint(O["area"], ~is_l), "cell_id": O["cell_id"].astype("int64"),
        "pci": nint(O["phys"], is_l), "earfcn": nint(O["chan"], is_l), "arfcn": nint(O["chan"], ~is_l),
        "rsrp_dbm": O["rsrp"], "rsrq_db": O["rsrq"], "rssnr_db": O["rssnr"], "rssi_dbm": O["rssi"],
        "latitude": O["lat"], "longitude": O["lon"], "accuracy_m": O["acc"], "n_neighbours": O["n_nb"].astype("int64"),
        "source": "SIMULATOR", "schema_version": "1.0", "android_version": fleet.android[d].astype("int64"),
        "api_level": fleet.api[d].astype("int64"), "device_class": fleet.dclass[d], "permission_status": fleet.perm[d],
        "freshness_s": O["fresh"], "missing_reasons": reasons,
    })
    # neighbours
    key2id = dict(zip(O["key"].tolist(), obs_id.tolist()))
    N = {k: cat(nb_chunks, k) for k in nb_chunks[0]} if nb_chunks else {k: np.array([]) for k in ("key", "rat", "pci", "chan", "pw")}
    nl = N["rat"] == LTE
    nb = pd.DataFrame({
        "observation_id": [key2id[k] for k in N["key"].tolist()],
        "technology": np.where(nl, "LTE", "GSM"),
        "pci": nint(N["pci"], nl) if len(nl) else pd.array([], dtype="Int64"),
        "earfcn": nint(N["chan"], nl) if len(nl) else pd.array([], dtype="Int64"),
        "arfcn": nint(N["chan"], ~nl) if len(nl) else pd.array([], dtype="Int64"),
        "rsrp_dbm": np.where(nl, N["pw"], np.nan), "rssi_dbm": np.where(~nl, N["pw"], np.nan)})

    # ground truth tables
    ev_ids = np.array([e.event_id for e in events] + [None], dtype=object)
    cls = np.array([e.label_class for e in events] + ["normal"], dtype=object)
    labels = pd.DataFrame({"observation_id": obs_id, "event_id": ev_ids[O["ev"]], "label_class": cls[O["ev"]],
                           "serving_is_rogue": O["s_rogue"], "rogue_in_neighbours": O["nb_rogue"]})
    n_lab = labels.groupby("event_id").size()
    ev_df = pd.DataFrame([dict(
        event_id=e.event_id, scenario=e.kind, label_class=e.label_class, start_ts=to_ts([e.start_s])[0],
        end_ts=to_ts([e.end_s])[0], label_end_ts=to_ts([e.label_end_s])[0], radius_m=e.radius, seed=cfg.seed,
        params=json.dumps(e.params, sort_keys=True, default=float),
        rogue_cell_ids=json.dumps([int(net.cell_id[c]) for c in e.rogue_cells]),
        n_labelled_observations=int(n_lab.get(e.event_id, 0))) for e in events])
    cells = pd.DataFrame({
        "cell_id": net.cell_id.astype("int64"), "technology": np.where(net.rat == LTE, "LTE", "GSM"),
        "site_id": net.site_id.astype("int64"), "sector": net.sector.astype("int64"), "x_m": net.x.astype(float),
        "y_m": net.y.astype(float), "area_code": net.area.astype("int64"), "phys_id": net.phys_id.astype("int64"),
        "channel": net.channel.astype("int64"), "t_on_s": net.t_on.astype(float),
        "t_off_s": np.where(np.isinf(net.t_off.astype(float)), -1.0, net.t_off.astype(float)),
        "mobile": net.mob.astype(bool), "is_rogue": net.is_rogue.astype(bool),
        "event_id": [ev_ids[c] if c >= 0 else None for c in net.ev_code], "role": net.role})
    devs = pd.DataFrame({"device_id": fleet.ids, "mobility": np.array(["stationary", "pedestrian", "vehicle"])[fleet.mclass],
                         "device_class": fleet.dclass, "is_sybil": fleet.is_sybil,
                         "indoor_loss_db": fleet.indoor_loss.round(2), "rsrp_bias_db": fleet.bias.round(2)})
    # public-reference-like table: cells present at t=0, ~10% missing, ~60 m position error, no PCI
    base = [i for i, r in enumerate(net.rows) if r["t_on"] == 0.0 and not r["is_rogue"]]
    keep = [i for i in base if rng_ref.random() > 0.10]
    err = rng_ref.normal(0, 60, (len(keep), 2))
    ref = pd.DataFrame({
        "mcc": cfg.mcc, "mnc": cfg.mnc, "technology": np.where(net.rat[keep] == LTE, "LTE", "GSM"),
        "area_code": net.area[keep].astype("int64"), "cell_id": net.cell_id[keep].astype("int64"),
        "latitude": cfg.origin_lat + (net.y[keep] + err[:, 1]) / 111_320.0,
        "longitude": cfg.origin_lon + (net.x[keep] + err[:, 0]) / (111_320.0 * np.cos(np.radians(cfg.origin_lat))),
        "samples": rng_ref.integers(3, 400, len(keep))})
    obs = obs.sort_values(["timestamp", "device_id"], kind="stable")
    order = obs.index
    obs = obs.reset_index(drop=True)
    labels = labels.loc[order].reset_index(drop=True)
    return Dataset(obs, nb, labels, ev_df, cells, devs, ref, cfg)
