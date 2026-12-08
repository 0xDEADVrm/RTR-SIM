"""Service settings. Every value can be overridden by an RTR_LIVE_<NAME> environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class Settings:
    db_path: Path = Path("data/live/rtr_live.db")
    max_body_bytes: int = 2_000_000              # compressed request body
    max_decompressed_bytes: int = 20_000_000     # zip-bomb guard
    max_items_per_batch: int = 500
    max_neighbours: int = 64                     # more than this in one report is treated as an attack, not data
    replay_window_s: int = 300                   # signed request timestamp must be within +-window of server time
    rate_batches_per_min: float = 120.0          # per device (token bucket)
    rate_items_per_min: float = 3000.0           # per device
    min_report_interval_ms: int = 500            # faster serving-cell reports in one stream are quarantined
    clock_ok_ms: int = 2_000                     # |device clock - server clock| below this: "ok"
    clock_suspect_ms: int = 30_000               # below this: "suspect", else "bad"
    location_decimals: int = 4                   # stored lat/lon precision (4 ~ 11 m; 3 ~ 110 m); privacy control
    ref_recent_days: int = 30                    # reference cells first seen this recently are "recent only"
    sse_queue_size: int = 1000
    store_raw_body: bool = True                  # raw batch bytes kept append-only for provenance / re-processing
    cell_db_fallback: bool = False               # no GPS in a report: store the reference cell's catalogued position,
                                                 # tagged location_source="cell_database" (coarse; ignored by RTR-AI)
    # ---- RTR-AI (real-time scoring of every stored report) ----
    ai_enabled: bool = True
    ai_sources: str = "android_ue,operator_file"  # simulator replays are not scored unless listed here
    ai_ml_enabled: bool = True                   # Isolation Forest learned from this deployment's own normal traffic
    ai_ml_warmup: int = 2000                     # low-risk reports before the anomaly model starts scoring
    ai_elevated: float = 0.5                     # incident opens at this risk
    ai_high: float = 0.7                         # "high" also needs >= ai_min_devices_high independent devices
    ai_min_devices_high: int = 2
    ai_rebuild_max_rows: int = 200_000           # reports replayed at start-up to restore the engine state
    ai_fusion_path: str = ""                     # optional learned fusion JSON (simulator-calibrated); "" = noisy-OR

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        s = cls()
        for f in fields(cls):
            env = os.environ.get("RTR_LIVE_" + f.name.upper())
            if env is not None:
                cur = getattr(s, f.name)
                if isinstance(cur, bool):
                    val = env.lower() in ("1", "true", "yes")
                elif isinstance(cur, Path):
                    val = Path(env)
                else:
                    val = type(cur)(env)
                setattr(s, f.name, val)
        for k, v in overrides.items():
            setattr(s, k, Path(v) if k == "db_path" else v)
        return s
