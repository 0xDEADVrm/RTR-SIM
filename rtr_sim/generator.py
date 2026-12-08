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
from .propagation import SENTINEL, Propagation, lte_quality
from .scenarios import EVIDENCE_KINDS, PRECEDENCE, build_events

LTE_MIN, GSM_MIN = -118.0, -100.0
LTE_STAY, GSM_STAY = -121.0, -103.0
PRIO_THRESH = -105.0
K_NB = 6
REASONS = {1: "modem_unsupported", 2: "transient_dropout", 3: "permission_denied", 4: "api_unavailable"}
STREAMS = ["city", "devices", "events", "shadow", "fading", "noise", "missing", "poison", "ref", "mobility", "schedule"]


@dataclass
class Dataset:
    observations: pd.DataFrame
    neighbours: pd.DataFrame
    labels: pd.DataFrame            # GROUND TRUTH
    events: pd.DataFrame            # GROUND TRUTH
    cells_truth: pd.DataFrame       # GROUND TRUTH
    devices_truth: pd.DataFrame     # GROUND TRUTH
    reference_cells: pd.DataFrame   # OpenCellID-like public reference (incomplete, noisy)
    relations: pd.DataFrame         # planned neighbour relations (operator configuration)
    config: SimConfig

    TABLES = ("observations", "neighbours", "labels", "events", "cells_truth", "devices_truth", "reference_cells", "relations")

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
    fleet = Fleet(cfg, rs["devices"], rs["mobility"])
    events = build_events(cfg, net, fleet, rs["events"])
    net.finalize()
    prop = Propagation(cfg, net, fleet.n, rs["shadow"], rs["fading"])
    rn, rm, rp, rmob = rs["noise"], rs["missing"], rs["poison"], rs["mobility"]
    mc, nc = cfg.mobility, cfg.network

    D, rows_ix = fleet.n, np.arange(fleet.n)
    lte, gsm = net.lte_cols, net.gsm_cols
    lte_local = -np.ones(net.n, int); lte_local[lte] = np.arange(len(lte))
    _, ch_idx = np.unique(net.channel[lte], return_inverse=True)
    bias_l = net.prio[lte].astype(float)
    is_lte = net.rat == LTE
    prev, cand, cand_cnt = -np.ones(D, int), -np.ones(D, int), np.zeros(D, int)
    conn = np.zeros(D, bool)
    cos_lat = np.cos(np.radians(cfg.origin_lat))
    stealth = cfg.sybil_stealth_level
    sybil_clock: dict = {}
    obs_chunks: list[dict] = []
    nb_chunks: list[dict] = []
    key0 = 0

    for step in range(cfg.n_steps):
        t = float(step * cfg.interval_s)
        cell_xy, act = net.positions(t), net.active(t)
        rx = prop.received(fleet.pos, cell_xy, fleet.loss_eff(), fleet.bias, fleet.speed)
        att_all, att_lte = np.zeros(D), np.zeros(D)
        load_add = np.zeros(net.n)
        for ev in events:
            if ev.active(t):
                a, l = ev.modifiers(t, fleet.pos, rn)
                att_all += a; att_lte += l
                load_add = load_add + ev.load_add(t, cell_xy)
        rx = rx - att_all[:, None]
        rx[:, lte] -= att_lte[:, None]
        rx = np.where(act[None, :], rx, SENTINEL)
        load_t = np.clip(net.load.astype(float) + load_add, 0.05, 0.98)
        rx_l, rx_g = rx[:, lte], rx[:, gsm]

        # ---- RRC state, cell (re)selection / handover: priority bias, hysteresis, time-to-trigger ----
        u = rmob.random(D)
        conn = np.where(conn, u > mc.p_conn_to_idle, u < mc.p_idle_to_conn)
        hyst = np.where(conn, mc.conn_hyst_db, mc.idle_hyst_db)
        pv = np.maximum(prev, 0)
        rx_cur = np.where(prev >= 0, rx[rows_ix, pv], SENTINEL)
        cur_l = (prev >= 0) & is_lte[pv]
        cur_ok = (prev >= 0) & (rx_cur >= np.where(cur_l, LTE_STAY, GSM_STAY))
        score = rx_l + np.where(rx_l >= PRIO_THRESH, bias_l[None, :], 0.0)
        keep = cur_l & cur_ok
        score[rows_ix[keep], lte_local[pv][keep]] += hyst[keep]
        bl = np.argmax(score, axis=1)
        best_l, bl_g = rx_l[rows_ix, bl], lte[bl]
        bg = np.argmax(rx_g, axis=1)
        best_g = rx_g[rows_ix, bg]
        lte_ok, g_ok = best_l >= LTE_MIN, best_g >= GSM_MIN
        cand_cnt = np.where(bl_g == cand, cand_cnt + 1, 1)
        cand = bl_g
        sw = lte_ok & (bl_g != prev) & (cand_cnt >= np.where(conn, mc.ttt_conn_steps, mc.ttt_idle_steps))
        new = prev.copy()
        new = np.where((cur_ok & cur_l & sw) | (cur_ok & ~cur_l & lte_ok), bl_g, new)
        new = np.where(~cur_ok & lte_ok, bl_g, new)
        new = np.where(~cur_ok & ~lte_ok & g_ok, gsm[bg], new)
        new = np.where(~cur_ok & ~lte_ok & ~g_ok, -1, new)
        cand_cnt = np.where(new != prev, 0, cand_cnt)
        prev = serv = new
        has = serv >= 0
        sv = np.maximum(serv, 0)
        use_l, use_g = has & is_lte[sv], has & ~is_lte[sv]

        rsrq, rssnr = lte_quality(rx_l, load_t[lte], ch_idx, np.maximum(lte_local[sv], 0))
        rx_s = rx[rows_ix, sv]
        rsrp = np.where(use_l, np.clip(np.round(rx_s), -140, -44), np.nan)
        rsrq = np.where(use_l, np.round(rsrq), np.nan)
        rssnr = np.where(use_l, np.round(rssnr), np.nan)
        rssi = np.where(use_g, np.clip(np.round(rx_s), -110, -48), np.nan)

        true_cell = net.cell_id[sv].copy()
        cell_id, area, phys, chan = true_cell.copy(), net.area[sv].copy(), net.phys_id[sv].copy(), net.channel[sv].copy()

        # ---- neighbour reports: planned relations + (probabilistically) detected unlisted cells ----
        listed = (t >= net.listed_from)[None, :]
        elig = net.rel[sv] & listed
        unlisted = (~elig) & (rx >= PRIO_THRESH) & (rn.random((D, net.n)) < nc.unlisted_detect_p)
        okc = (elig | unlisted) & (net.rat[None, :] == net.rat[sv][:, None])
        okc[rows_ix, sv] = False
        thr = np.where(is_lte[sv], -122.0, GSM_MIN)[:, None]
        sc = np.where(okc & (rx >= thr), rx, SENTINEL)
        top = np.argsort(-sc, axis=1)[:, :K_NB]
        tvals = np.take_along_axis(sc, top, 1)
        vnb = (tvals > SENTINEL + 1) & has[:, None] & fleet.nb_ok[:, None]

        # ---- reporter manipulation (Sybil framing + frozen/replayed measurements) ----
        tampered = np.zeros(D, bool)
        loc_override = None
        for ev in events:
            if ev.kind == "reporting_poisoning" and ev.active(t):
                sm = ev.sybil & use_l
                fr = net.rows[ev.frame_row]
                if stealth == 0:                                              # legacy: frozen/replayed measurements
                    new_f = sm & np.isnan(ev.frozen[:, 0])
                    ev.frozen[new_f] = np.c_[rsrp, rsrq, rssnr][new_f]
                    rsrp[sm], rsrq[sm], rssnr[sm] = ev.frozen[sm, 0], ev.frozen[sm, 1], ev.frozen[sm, 2]
                cell_id[sm], area[sm], chan[sm] = fr["cell_id"], fr["area"], fr["channel"]
                phys[sm] = (fr["phys_id"] + rp.integers(1, 503, D)[sm]) % 504   # inconsistent PCI
                if stealth == 0:
                    loc_override = (sm, np.array([fr["x"], fr["y"]]) + rp.normal(0, 150, (D, 2)))
                else:       # claimed position follows each device's own accuracy model; measurements stay genuine
                    loc_override = (sm, np.array([fr["x"], fr["y"]]) + rp.normal(0, 1, (D, 2)) * fleet.loc_sigma[:, None])
                    st = sybil_clock.get(ev.idx)
                    if st is None:
                        st = sybil_clock[ev.idx] = {"phase": float(rp.uniform(0, cfg.interval_s)),
                                                    "dev_off": rp.normal(0, 1.5, D) if stealth == 2 else np.zeros(D)}
                    sybil_clock["_step"] = (st["phase"] + float(rp.normal(0, 0.15)), st["dev_off"])
                tampered |= sm

        # ---- missingness / device behaviour ----
        um = rm.random((D, 4))
        rsrq_c = np.where(~use_l, 0, np.where(~fleet.rsrq_ok, 1, np.where(um[:, 0] < 0.01, 2, 0)))
        rssnr_c = np.where(~use_l, 0, np.where(~fleet.rssnr_ok, 1, np.where(um[:, 1] < 0.01, 2, 0)))
        loc_c = np.where(fleet.perm == "denied", 3, np.where(um[:, 2] < 0.02, 2, 0))
        nb_c = np.where(has & ~fleet.nb_ok, 4, 0)
        rsrq = np.where(rsrq_c > 0, np.nan, rsrq)
        rssnr = np.where(rssnr_c > 0, np.nan, rssnr)
        fresh = np.round(np.minimum(rm.exponential(2.0, D), 30.0), 1)
        rep = has & (um[:, 3] >= cfg.report_dropout)

        claimed = fleet.pos + rn.normal(0, 1, (D, 2)) * fleet.loc_sigma[:, None]
        acc = np.round(fleet.loc_sigma * (0.8 + 0.8 * rn.random(D)), 0)
        if loc_override is not None:
            sm, lo = loc_override
            if stealth == 0:
                claimed[sm], acc[sm], loc_c[sm] = lo[sm], 200.0, 0
            else:
                claimed[sm] = lo[sm]                                         # keeps device accuracy/permission semantics
        lat = cfg.origin_lat + claimed[:, 1] / 111_320.0
        lon = cfg.origin_lon + claimed[:, 0] / (111_320.0 * cos_lat)
        lat, lon, acc = (np.where(loc_c > 0, np.nan, a) for a in (lat, lon, acc))

        ts = t + fleet.phase + np.clip(rn.normal(0, 0.4, D), -1, 1)
        if stealth == 0:
            ts = np.where(tampered, t, ts)                               # Sybils share an exact clock (legacy)
        elif tampered.any():                                             # shared phase + small offsets, own jitter
            shared_phase, dev_off = sybil_clock["_step"]
            ts = np.where(tampered, ts - fleet.phase + shared_phase + dev_off, ts)

        # ---- ground-truth labelling (kept separate from features) ----
        ev_idx = -np.ones(D, int)
        s_rogue = net.is_rogue[sv] & has
        nb_rogue = (net.is_rogue[top] & vnb).any(1)
        for ev in sorted(events, key=lambda e: PRECEDENCE[e.label_class]):
            mk = ev.affected(t, fleet.pos)
            if ev.kind in EVIDENCE_KINDS:                                # evidence-bearing observations only
                seen = ((net.ev_code[sv] == ev.idx) & has) | ((net.ev_code[top] == ev.idx) & vnb).any(1)
                mk = (seen if ev.label_active(t) else np.zeros(D, bool)) if cfg.label_policy == "evidence_strict" else (mk & seen)
            if cfg.label_policy == "evidence_strict" and ev.rogue_cells and ev.label_active(t):
                mk = mk | ((net.ev_code[sv] == ev.idx) & has & net.is_rogue[sv])   # camped on this event's rogue cell
            ev_idx[mk & rep] = ev.idx

        keys = np.where(rep, key0 + np.cumsum(rep) - 1, -1)
        key0 += int(rep.sum())
        obs_chunks.append(dict(
            key=keys[rep], dev=rows_ix[rep], ts=ts[rep], rat=np.where(use_l, LTE, GSM)[rep], cell_id=cell_id[rep],
            area=area[rep], phys=phys[rep], chan=chan[rep], rsrp=rsrp[rep], rsrq=rsrq[rep], rssnr=rssnr[rep],
            rssi=rssi[rep], lat=lat[rep], lon=lon[rep], acc=acc[rep], fresh=fresh[rep], n_nb=vnb.sum(1)[rep],
            rsrq_c=rsrq_c[rep], rssnr_c=rssnr_c[rep], loc_c=loc_c[rep], nb_c=nb_c[rep], ev=ev_idx[rep],
            s_rogue=s_rogue[rep], nb_rogue=nb_rogue[rep], tx=fleet.pos[rep, 0], ty=fleet.pos[rep, 1],
            conn=conn[rep], true_cell=true_cell[rep]))
        mk = vnb & rep[:, None]
        dv, kk = np.nonzero(mk)
        if len(dv):
            cc, lt = top[dv, kk], is_lte[top[dv, kk]]
            pw = np.where(lt, np.clip(np.round(tvals[dv, kk]), -140, -44), np.clip(np.round(tvals[dv, kk]), -110, -48))
            nb_chunks.append(dict(key=keys[dv], rat=np.where(lt, LTE, GSM), pci=np.where(lt, net.phys_id[cc], -1),
                                  chan=net.channel[cc], pw=pw))
        fleet.step(cfg.interval_s, rmob)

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
                           "serving_is_rogue": O["s_rogue"], "rogue_in_neighbours": O["nb_rogue"],
                           "true_x_m": O["tx"].round(1), "true_y_m": O["ty"].round(1), "rrc_connected": O["conn"],
                           "true_cell_id": O["true_cell"].astype("int64")})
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
        "freq_mhz": net.freq.astype(float), "bw_mhz": net.bw.astype(float), "eirp_dbm": net.eirp.astype(float).round(2),
        "site_type": net.site_type, "listed_from_s": np.where(np.isinf(net.listed_from.astype(float)), -1.0, net.listed_from.astype(float)),
        "mobile": net.mob.astype(bool), "is_rogue": net.is_rogue.astype(bool),
        "event_id": [ev_ids[c] if c >= 0 else None for c in net.ev_code], "role": net.role})
    devs = pd.DataFrame({"device_id": fleet.ids, "mobility": np.array(["stationary", "pedestrian", "vehicle"])[fleet.mclass],
                         "device_class": fleet.dclass, "is_sybil": fleet.is_sybil,
                         "indoor_loss_db": fleet.indoor_loss.round(2), "rsrp_bias_db": fleet.bias.round(2)})
    # public-reference-like table: cells present at t=0, ~10% missing, ~60 m position error, no PCI
    base = [i for i, r in enumerate(net.rows) if r["t_on"] == 0.0 and not r["is_rogue"] and r["role"] == "legit"]
    keep = [i for i in base if rng_ref.random() > 0.10]
    err = rng_ref.normal(0, 60, (len(keep), 2))
    ref = pd.DataFrame({
        "mcc": cfg.mcc, "mnc": cfg.mnc, "technology": np.where(net.rat[keep] == LTE, "LTE", "GSM"),
        "area_code": net.area[keep].astype("int64"), "cell_id": net.cell_id[keep].astype("int64"),
        "latitude": cfg.origin_lat + (net.y[keep] + err[:, 1]) / 111_320.0,
        "longitude": cfg.origin_lon + (net.x[keep] + err[:, 0]) / (111_320.0 * np.cos(np.radians(cfg.origin_lat))),
        "samples": rng_ref.integers(3, 400, len(keep))})
    ri, rj = np.nonzero(net.rel)
    relations = pd.DataFrame({"from_cell_id": net.cell_id[ri].astype("int64"), "to_cell_id": net.cell_id[rj].astype("int64"),
                              "from_row": ri.astype("int64"), "to_row": rj.astype("int64"),
                              "to_listed_from_s": net.listed_from[rj].astype(float)})
    obs = obs.sort_values(["timestamp", "device_id"], kind="stable")
    order = obs.index
    obs = obs.reset_index(drop=True)
    labels = labels.loc[order].reset_index(drop=True)
    return Dataset(obs, nb, labels, ev_df, cells, devs, ref, relations, cfg)
