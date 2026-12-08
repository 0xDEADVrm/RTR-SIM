"""RTR-AI: real-time cellular anomaly detection over device-reported measurements.

Runs inside RTR-LIVE (every stored report is scored as it arrives) and offline over RTR-SIM runs (same code, for
measurement). It sees reports only: never labels, never ground truth.

Outputs are risk assessments with evidence. Without RF hardware nothing here can prove that a physical transmitter is
malicious; benign causes (new sites, maintenance, coverage problems, device quirks) can produce the same evidence.
"""
__version__ = "0.1.0"
