import copy

from rtr_live.adapters.termux import parse_item
from tests.live.conftest import termux_item


def parse(it):
    return parse_item(it, device_id="d1", source_id="s1", collector={"collector_id": "c", "app_version": "1"})


def test_dual_registration_nsa_and_neighbours():
    nr = {"type": "nr", "registered": True, "mcc": "404", "mnc": "045", "nci": 68719476700, "pci": 900, "tac": 70000,
          "nrarfcn": 636666, "ss_rsrp": -98, "ss_rsrq": -11, "ss_sinr": 14, "csi_rsrp": 2147483647}
    gsm_nb = {"type": "gsm", "registered": False, "lac": 100, "cid": 200, "arfcn": 50, "rssi": -80}
    wcdma = {"type": "wcdma", "registered": False, "psc": 10}
    item = termux_item(0, extra_cells=[nr, gsm_nb, wcdma])
    res = parse(copy.deepcopy(item))
    assert res.errors == [] and len(res.records) == 2
    lte, nrr = res.records
    assert lte.radio.technology == "LTE" and nrr.radio.technology == "NR"
    assert nrr.radio.mnc == "045" and nrr.radio.cell_id == 68719476700 and nrr.measurements.ss_rsrp_dbm == -98
    assert {n.technology for n in lte.neighbours} == {"LTE", "GSM", "UMTS"}           # 3G kept since contracts 1.1.0
    assert [n.psc for n in lte.neighbours if n.technology == "UMTS"] == [10]
    assert lte.radio.mnc == "45" and lte.collection.missing_reasons["mnc"] == "from_integer_leading_zeros_ambiguous"
    assert lte.observation_id != nrr.observation_id
    assert parse(copy.deepcopy(item)).records[0].observation_id == lte.observation_id     # same report -> same id


def test_sentinels_scaling_units_and_out_of_range():
    it = termux_item(0)
    c = it["cellinfo"][0]
    c.update(rssnr=150, bandwidth=20000, rsrq=-2147483647, rsrp=-200, timing_advance=7, bands=[3])
    r = parse(it).records[0]
    mr = r.collection.missing_reasons
    assert r.measurements.rssnr_db == 15.0 and mr["rssnr_db"] == "scaled_from_0.1dB"
    assert r.radio.bandwidth_mhz == 20.0 and r.radio.band == 3
    assert r.measurements.rsrq_db is None and mr["rsrq_db"] == "unavailable"
    assert r.measurements.rsrp_dbm is None and mr["rsrp_dbm"].startswith("out_of_range")
    assert r.radio.timing_advance == 7 and r.device_state.rrc_state == "CONNECTED"


def test_rsrp_from_dbm_fallback_and_unknown_keys():
    it = termux_item(0)
    c = it["cellinfo"][0]
    del c["rsrp"]
    c["vendor_magic"] = 1
    res = parse(it)
    assert res.records[0].measurements.rsrp_dbm == -95 and res.records[0].collection.missing_reasons["rsrp_dbm"] == "from_dbm"
    assert "vendor_magic" in res.unknown_keys


def test_rejections():
    it = termux_item(0)
    it["cellinfo"][0]["ci"] = 2147483647
    assert "identity unavailable" in parse(it).errors[0]
    assert "no registered" in parse(termux_item(0, registered=False)).errors[0]
    assert parse({"cellinfo": {"error": "permission"}, "device_utc_ms": 1}).errors
    assert parse({"cellinfo": [], "device_utc_ms": "x"}).errors


def test_location_handling():
    r = parse(termux_item(0)).records[0]
    assert r.location.accuracy_m == 15.0 and r.collection.freshness_s == 2.0
    bad = termux_item(0)
    bad["location"] = {"latitude": 13.0, "longitude": 80.0}                              # no accuracy -> not trusted
    r = parse(bad).records[0]
    assert r.location is None and r.collection.missing_reasons["location"] == "invalid"
    assert parse(termux_item(0, location=False)).records[0].location is None


def test_sentinels_exact_for_36bit_nci():
    from rtr_live.adapters.common import clean
    r = {}
    assert clean(9223372036854775807, 0, 2 ** 36 - 1, "nci", r) is None and r["nci"] == "unavailable"
    assert clean(2 ** 36 - 2, 0, 2 ** 36 - 1, "nci", {}) == 2 ** 36 - 2
    assert clean(2147483647, -144, -44, "rsrp", {}) is None
    assert clean(float("nan"), -144, -44, "rsrp", {}) is None and clean(True, 0, 9, "x", {}) is None


def test_umts_serving_cell_is_normalised_not_dropped():
    """A 3G-only phone used to produce no record at all. It now yields a UMTS record with LAC (never TAC), PSC, UARFCN,
    RSCP and Ec/No; the location provider is recorded as location_source."""
    it = termux_item(0)
    it["cellinfo"] = [{"type": "wcdma", "registered": True, "mcc": "404", "mnc": "45", "lac": 1234, "cid": 26843545,
                       "psc": 301, "uarfcn": 10700, "dbm": -85, "ecno": -9}]
    it["location"]["provider"] = "gps"
    res = parse(it)
    assert res.errors == [] and len(res.records) == 1
    r = res.records[0]
    assert (r.radio.technology, r.radio.lac, r.radio.tac, r.radio.psc, r.radio.uarfcn) == ("UMTS", 1234, None, 301, 10700)
    assert r.measurements.rscp_dbm == -85 and r.collection.missing_reasons["rscp_dbm"] == "from_dbm"
    assert r.measurements.ecno_db == -9 and r.location.location_source == "gps"
    assert r.provenance.observer_type == "ue"
    bad = parse({**it, "cellinfo": [{**it["cellinfo"][0], "psc": 900, "ecno": 5}]}).records[0]
    assert bad.radio.psc is None and bad.measurements.ecno_db is None                  # out of range -> None + reason
    assert bad.collection.missing_reasons["psc"].startswith("out_of_range")
