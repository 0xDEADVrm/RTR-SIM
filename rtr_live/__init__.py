"""RTR-LIVE: real-measurement ingestion for Rogue Tower Radar.

Ingests device-reported cellular measurements (Android/Termux collectors, authorized operator files, simulator replay),
normalises them to rtr_contracts.measurement_v1, stores raw batches append-only beside normalised rows, and streams
them live. It never reads RTR-SIM ground truth and never writes labels.

Results from this service are observations and risk evidence, not proof that a physical tower is malicious: it cannot
verify radio transmissions (no RF hardware).
"""
__version__ = "0.1.0"
