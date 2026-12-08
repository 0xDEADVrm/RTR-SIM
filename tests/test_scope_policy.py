"""Scope policy guard (SECURITY.md): RTR stays receive-only and never carries subscriber identities or content.

These tests fail the build if a change adds a cellular-transmit / base-station / interception path, makes the phone
collector run anything outside its allow-list, or introduces an IMSI/IMEI/MSISDN/SMS/call field into the contract.
They are structural: they read the source and the contract, so they hold even as the implementation grows.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR = ROOT / "collectors" / "termux" / "rtr_collector.py"

# The ONLY telephony/location/battery reads the collector may do. Each returns data the OS already exposes to an app.
ALLOWED_COMMANDS = {"termux-telephony-cellinfo", "termux-location", "termux-battery-status", "getprop"}
# Non-data utility/setup names allowed to appear (wake-lock keeps the CPU awake; the others are setup/package names).
ALLOWED_UTILITY = {"termux-wake-lock", "termux-setup-storage", "termux-api"}

# Tokens that would mean transmission, base-station control, interception, or identity/content *capture*. These are
# acquisition forms only: the plain words "IMSI"/"IMEI" are allowed because they appear in honest disclaimers ("never
# collects IMSI, IMEI"). Identity/content FIELDS are caught structurally by the contract test below.
FORBIDDEN_TOKENS = [
    "termux-sms", "termux-call", "termux-telephony-deviceinfo",            # SMS, calls, IMEI via Termux
    "getsubscriberid", "getdeviceid", "getline1number", "getimei",         # Android identity accessors
    "srsenb", "srsran", "osmocom", "openbts", "yatebts", "hackrf_transfer", "uhd_usrp",  # base-station / SDR-tx stacks
    "/dev/ttyusb", "/dev/ttyacm", "at+c", "modem.write", "start_tx", "set_tx(",          # modem / transmit paths
]

DATA_PATH_SOURCES = [
    COLLECTOR,
    *(ROOT / "rtr_live" / "adapters").glob("*.py"),
    ROOT / "rtr_live" / "ingest.py",
    ROOT / "rtr_live" / "normalize.py",
    ROOT / "rtr_live" / "kml.py",
    *(ROOT / "rtr_ai").glob("*.py"),                   # the engine only reads reports; it never drives a radio
    *(ROOT / "configs" / "live").glob("*.json"),        # scanner presets map FILES from external, licensed receivers
]


def _text(p: Path) -> str:
    return p.read_text(encoding="utf-8").lower()


def test_collector_runs_only_allowlisted_commands():
    found = set(re.findall(r"termux-[a-z-]+", COLLECTOR.read_text(encoding="utf-8")))
    extra = found - ALLOWED_COMMANDS - ALLOWED_UTILITY
    assert not extra, f"collector references non-allowlisted termux command(s): {sorted(extra)}"


@pytest.mark.parametrize("path", DATA_PATH_SOURCES, ids=lambda p: p.name)
def test_no_transmit_or_identity_tokens_in_data_path(path):
    body = _text(path)
    hit = [t for t in FORBIDDEN_TOKENS if t.lower() in body]
    assert not hit, f"{path.name} contains forbidden transmit/identity token(s): {hit}"


def test_measurement_contract_has_no_identity_or_content_field():
    from rtr_contracts.schema import EVAL_ONLY_COLUMNS, KEY_COLUMNS, MODEL_FACING_COLUMNS
    cols = [c.lower() for c in MODEL_FACING_COLUMNS + EVAL_ONLY_COLUMNS + KEY_COLUMNS]
    banned = ("imsi", "imei", "msisdn", "sms", "call", "subscriber", "phone_number", "msg_content")
    bad = [c for c in cols if any(b in c for b in banned)]
    assert not bad, f"contract exposes a forbidden field: {bad}"


def test_collector_states_it_never_transmits():
    body = _text(COLLECTOR)
    assert "never transmits" in body and ("imei/imsi" in body or "imsi" in body)


def test_security_policy_exists():
    pol = (ROOT / "SECURITY.md").read_text(encoding="utf-8").lower()
    for phrase in ("receive-only", "never transmits", "imsi", "not proof", "simulator data", "3gpp"):
        assert phrase in pol, f"SECURITY.md is missing the {phrase!r} guarantee"
