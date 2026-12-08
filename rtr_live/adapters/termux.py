"""Termux:API adapter (`termux-telephony-cellinfo`, `termux-location`, `termux-battery-status`).

Key names: mapped with aliases because Termux:API output varies across versions and devices. The mapping below was
written from Android's CellInfo getters, NOT verified against the Termux:API source; every key the adapter does not map
is reported in AdapterResult.unknown_keys (the service logs it once per device), and `python -m rtr_live inspect-termux`
checks a real capture. Android 10+ returns no cell info unless Termux:API has the location permission.

Units (Android reference, CellSignalStrengthLte): RSRP dBm (-140..-43), RSSNR dB (-20..30), timing advance 0..1282
(only during an active RRC connection), bandwidth kHz (converted to MHz here). Values outside the contract ranges are
dropped to None with a reason; RSSNR that only fits after /10 is rescaled and flagged (older devices used 0.1 dB).
"""
from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError

from rtr_contracts.measurement import (Collection, DeviceState, Location, MeasurementRecord, Measurements, Neighbour,
                                       Provenance, Radio, TimeBlock)

from .common import AdapterResult, clean, deterministic_id, first

FORMAT = "termux_cellinfo_v1"
TECH = {"lte": "LTE", "nr": "NR", "gsm": "GSM", "wcdma": "UMTS", "umts": "UMTS"}
UNSUPPORTED = {"cdma", "tdscdma"}
LOCATION_PROVIDER = {"gps": "gps", "network": "network", "fused": "fused"}
COMMON_KEYS = {"type", "registered", "asu", "level", "dbm", "timestamp", "connection_status", "alpha_long", "alpha_short"}
SDK_TO_ANDROID = {26: 8, 27: 8, 28: 9, 29: 10, 30: 11, 31: 12, 32: 12, 33: 13, 34: 14, 35: 15, 36: 16, 37: 17}

K = {  # field -> accepted key aliases (first present wins)
    "mcc": ["mcc", "mccString", "mcc_string"], "mnc": ["mnc", "mncString", "mnc_string"],
    "cell_id": ["ci", "eci", "cid", "nci", "cell_id"], "pci": ["pci"], "tac": ["tac"], "lac": ["lac"],
    "earfcn": ["earfcn"], "nrarfcn": ["nrarfcn", "nr_arfcn"], "arfcn": ["arfcn"], "bandwidth": ["bandwidth"],
    "bands": ["bands"], "ta": ["timing_advance", "timingAdvance", "ta"],
    "rsrp": ["rsrp"], "rsrq": ["rsrq"], "rssnr": ["rssnr", "snr"], "rssi": ["rssi"], "cqi": ["cqi"],
    "ss_rsrp": ["ss_rsrp", "ssRsrp"], "ss_rsrq": ["ss_rsrq", "ssRsrq"], "ss_sinr": ["ss_sinr", "ssSinr"],
    "csi": ["csi_rsrp", "csiRsrp", "csi_rsrq", "csiRsrq", "csi_sinr", "csiSinr"], "bsic": ["bsic"],
    # UMTS (CellIdentityWcdma / CellSignalStrengthWcdma). Key names unverified like the rest: unmapped keys are logged.
    "psc": ["psc"], "uarfcn": ["uarfcn"], "rscp": ["rscp"], "ecno": ["ecno", "ec_no", "ecNo"],
}


def _mcc_mnc(cell: dict, used: set, reasons: dict):
    mcc, mnc = first(cell, K["mcc"], used), first(cell, K["mnc"], used)
    out = []
    for v, width, name in ((mcc, 3, "mcc"), (mnc, 2, "mnc")):
        if v is None or str(v).strip() in ("", "null") or (isinstance(v, (int, float)) and (v < 0 or v >= 1000)):
            out.append(None)
            continue
        s = str(v).strip()
        if isinstance(v, (int, float)):
            # Integers lose leading zeros: "045" and "45" are indistinguishable. Pad to the minimum width and say so.
            s = str(int(v)).zfill(width)
            if name == "mnc":
                reasons["mnc"] = "from_integer_leading_zeros_ambiguous"
        out.append(s if s.isdigit() else None)
    return out


def _radio_and_meas(cell: dict, tech: str, used: set, reasons: dict):
    mcc, mnc = _mcc_mnc(cell, used, reasons)
    r = {"technology": tech, "mcc": mcc, "mnc": mnc}
    m = {}
    cid_max = {"GSM": 65535, "UMTS": 2 ** 28 - 1, "LTE": 2 ** 28 - 1, "NR": 2 ** 36 - 1}[tech]
    r["cell_id"] = clean(first(cell, K["cell_id"], used), 0, cid_max, "cell_id", reasons, integer=True)
    if tech == "GSM":
        r["lac"] = clean(first(cell, K["lac"], used), 0, 65535, "lac", reasons, integer=True)
        r["arfcn"] = clean(first(cell, K["arfcn"], used), 0, 1023, "arfcn", reasons, integer=True)
        first(cell, K["bsic"], used)
        rssi = first(cell, K["rssi"], used)
        if rssi is None:
            rssi = first(cell, ["dbm"], used)
        m["rssi_dbm"] = clean(rssi, -120, -25, "rssi_dbm", reasons)
        r["timing_advance"] = clean(first(cell, K["ta"], used), 0, 219, "timing_advance", reasons, integer=True)
    elif tech == "UMTS":
        r["lac"] = clean(first(cell, K["lac"], used), 0, 65535, "lac", reasons, integer=True)
        r["psc"] = clean(first(cell, K["psc"], used), 0, 511, "psc", reasons, integer=True)
        r["uarfcn"] = clean(first(cell, K["uarfcn"], used), 0, 16383, "uarfcn", reasons, integer=True)
        rscp = first(cell, K["rscp"], used)
        if rscp is None and "dbm" in cell:              # CellSignalStrengthWcdma.getDbm() returns RSCP
            rscp = cell["dbm"]
            reasons["rscp_dbm"] = "from_dbm"
        m["rscp_dbm"] = clean(rscp, -120, -24, "rscp_dbm", reasons)
        m["ecno_db"] = clean(first(cell, K["ecno"], used), -24, 1, "ecno_db", reasons)
    elif tech == "LTE":
        r["tac"] = clean(first(cell, K["tac"], used), 0, 65535, "tac", reasons, integer=True)
        r["pci"] = clean(first(cell, K["pci"], used), 0, 503, "pci", reasons, integer=True)
        r["earfcn"] = clean(first(cell, K["earfcn"], used), 0, 262143, "earfcn", reasons, integer=True)
        bw = clean(first(cell, K["bandwidth"], used), 1, 400_000, "bandwidth_mhz", reasons)
        r["bandwidth_mhz"] = bw / 1000.0 if bw is not None and bw > 400 else bw
        r["timing_advance"] = clean(first(cell, K["ta"], used), 0, 1282, "timing_advance", reasons, integer=True)
        rsrp = first(cell, K["rsrp"], used)
        if rsrp is None and "dbm" in cell:            # CellSignalStrengthLte.getDbm() returns RSRP
            rsrp = cell["dbm"]
            reasons["rsrp_dbm"] = "from_dbm"
        m["rsrp_dbm"] = clean(rsrp, -144, -44, "rsrp_dbm", reasons)
        m["rsrq_db"] = clean(first(cell, K["rsrq"], used), -34, 3, "rsrq_db", reasons)
        m["rssnr_db"] = clean(first(cell, K["rssnr"], used), -20, 30, "rssnr_db", reasons, scale_tenths=True)
        m["rssi_dbm"] = clean(first(cell, K["rssi"], used), -120, -25, "rssi_dbm", reasons)
        first(cell, K["cqi"], used)
    else:  # NR
        r["tac"] = clean(first(cell, K["tac"], used), 0, 16777215, "tac", reasons, integer=True)
        r["pci"] = clean(first(cell, K["pci"], used), 0, 1007, "pci", reasons, integer=True)
        r["nrarfcn"] = clean(first(cell, K["nrarfcn"], used), 0, 3279165, "nrarfcn", reasons, integer=True)
        ssr = first(cell, K["ss_rsrp"], used)
        if ssr is None and "dbm" in cell:
            ssr = cell["dbm"]
            reasons["ss_rsrp_dbm"] = "from_dbm"
        m["ss_rsrp_dbm"] = clean(ssr, -156, -31, "ss_rsrp_dbm", reasons)
        m["ss_rsrq_db"] = clean(first(cell, K["ss_rsrq"], used), -43, 20, "ss_rsrq_db", reasons)
        m["ss_sinr_db"] = clean(first(cell, K["ss_sinr"], used), -23, 40, "ss_sinr_db", reasons)
        r["timing_advance"] = clean(first(cell, K["ta"], used), 0, 3846, "timing_advance", reasons, integer=True)
        for k in K["csi"]:
            first(cell, [k], used)
    bands = first(cell, K["bands"], used)
    if isinstance(bands, list) and bands:
        r["band"] = clean(bands[0], 1, 262, "band", reasons, integer=True)
    return r, m


def _neighbour(cell: dict, tech: str) -> Neighbour | None:
    used, reasons = set(), {}
    r, m = _radio_and_meas(cell, tech, used, reasons)
    try:
        return Neighbour(technology=tech, pci=r.get("pci"), earfcn=r.get("earfcn"), nrarfcn=r.get("nrarfcn"),
                         arfcn=r.get("arfcn"), rsrp_dbm=m.get("rsrp_dbm"), rsrq_db=m.get("rsrq_db"),
                         rssi_dbm=m.get("rssi_dbm"), ss_rsrp_dbm=m.get("ss_rsrp_dbm"), ss_rsrq_db=m.get("ss_rsrq_db"),
                         psc=r.get("psc"), uarfcn=r.get("uarfcn"), rscp_dbm=m.get("rscp_dbm"))
    except ValidationError:
        return None


def _location(loc, reasons: dict):
    if not isinstance(loc, dict):
        reasons["location"] = "not_reported"
        return None
    try:
        acc = float(loc.get("accuracy"))
        if acc <= 0:
            raise ValueError
        return Location(latitude=float(loc["latitude"]), longitude=float(loc["longitude"]), accuracy_m=acc,
                        location_source=LOCATION_PROVIDER.get(str(loc.get("provider", "")).lower(), "unknown"))
    except (KeyError, TypeError, ValueError, ValidationError):
        reasons["location"] = "invalid"
        return None


def parse_item(item: dict, *, device_id: str, source_id: str, collector: dict | None = None,
               source_type: str = "android_ue") -> AdapterResult:
    """One collector poll -> one MeasurementRecord per registered (serving) GSM/UMTS/LTE/NR cell."""
    res = AdapterResult()
    collector = collector or {}
    cells = item.get("cellinfo")
    if not isinstance(cells, list):
        res.errors.append("cellinfo missing or not a list")
        return res
    try:
        utc_ms = int(item["device_utc_ms"])
        ts = datetime.fromtimestamp(utc_ms / 1000.0, tz=timezone.utc)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        res.errors.append("device_utc_ms missing or invalid")
        return res
    mono = item.get("boottime_ns")
    mono = int(mono) if isinstance(mono, (int, float)) and mono >= 0 else None
    boot_id = str(item.get("boot_id") or "")[:64] or None

    serving, neigh = [], []
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        t = str(cell.get("type", "")).lower()
        if t in UNSUPPORTED:
            if cell.get("registered"):
                res.notes.append(f"registered {t.upper()} cell not in contract (dropped)")
            continue
        if t not in TECH:
            res.unknown_keys.add(f"type={t}")
            continue
        (serving if cell.get("registered") else neigh).append((cell, TECH[t]))
    if not serving:
        res.errors.append("no registered GSM/UMTS/LTE/NR serving cell (no service, airplane mode, CDMA-only or permission missing)")
        return res
    neighbours = [n for n in (_neighbour(c, t) for c, t in neigh) if n is not None]
    for c, _ in neigh:
        res.unknown_keys |= {k for k in c if k not in COMMON_KEYS and not any(k in v for v in K.values())}

    sdk = item.get("android_sdk")
    sdk = int(sdk) if isinstance(sdk, (int, float)) and 26 <= sdk <= 40 else None
    perm = item.get("permission") if item.get("permission") in ("fine", "coarse", "denied") else None
    batt = item.get("battery") if isinstance(item.get("battery"), dict) else {}
    for slot, (cell, tech) in enumerate(serving):
        used, reasons = set(COMMON_KEYS), {}
        r, m = _radio_and_meas(cell, tech, used, reasons)
        res.unknown_keys |= {k for k in cell if k not in used}
        if r.get("cell_id") is None or r.get("mcc") is None or r.get("mnc") is None:
            res.errors.append(f"serving {tech} cell identity unavailable (cell_id/mcc/mnc)")
            continue
        loc = _location(item.get("location"), reasons)
        loc_age = item.get("location_age_ms")
        ta = r.get("timing_advance")
        try:
            rec = MeasurementRecord(
                observation_id=deterministic_id(device_id, boot_id, mono, utc_ms, tech, r["cell_id"], slot),
                device_id=device_id, timestamp=ts,
                time=TimeBlock(device_monotonic_ns=mono, device_boot_id=boot_id),
                radio=Radio(**{k: v for k, v in r.items() if v is not None or k in ("technology",)}),
                measurements=Measurements(**{k: v for k, v in m.items() if v is not None}),
                location=loc, neighbours=neighbours[:64],
                collection=Collection(source="ANDROID", schema_version="1.0", api_level=sdk,
                                      android_version=SDK_TO_ANDROID.get(sdk) if sdk else None,
                                      permission_status=perm,
                                      freshness_s=round(loc_age / 1000.0, 3) if isinstance(loc_age, (int, float)) and loc_age >= 0 else None,
                                      missing_reasons={k: v for k, v in sorted(reasons.items())}),
                device_state=DeviceState(rrc_state="CONNECTED" if (tech == "LTE" and ta is not None) else "UNKNOWN",
                                         battery_pct=int(batt["percentage"]) if isinstance(batt.get("percentage"), (int, float)) and 0 <= batt["percentage"] <= 100 else None),
                provenance=Provenance(source_type="android_ue", source_id=source_id,
                                      collector_id=str(collector.get("collector_id") or "")[:64] or None,
                                      device_model=str(item.get("device_model") or "")[:64] or None,
                                      os_version=str(sdk) if sdk else None,
                                      app_version=str(collector.get("app_version") or "")[:32] or None,
                                      trust_note="termux-api cellinfo; modem-reported values, not RF-verified",
                                      observer_type="ue"))
            res.records.append(rec)
        except ValidationError as e:
            res.errors.append(f"contract validation failed: {e.errors()[0]['loc']}: {e.errors()[0]['msg']}"[:300])
    return res
