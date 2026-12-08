"""Export stored observations as two physically separate tables per source type:

  <out>/<source_type>/features.parquet   record_key + model-facing columns only (checked by assert_model_facing)
  <out>/<source_type>/eval.parquet       record_key + evaluation-only columns (identity, location, clocks, provenance)
  <out>/<source_type>/neighbours.parquet record_key + neighbour measurements
  <out>/manifest.json                    hashes, counts, filters, contract version

Real (android_ue, operator_file) and simulator data are never written to the same table. Quarantined reports are
excluded from features by default (they remain in eval.parquet, flagged, for integrity analysis).
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from rtr_contracts import CONTRACTS_VERSION, SCHEMA_VERSION
from rtr_contracts.schema import EVAL_ONLY_COLUMNS, MODEL_FACING_COLUMNS
from rtr_contracts.separation import assert_model_facing

from . import __version__
from .db import Store


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_features(path: str | Path) -> tuple[pd.Series, pd.DataFrame]:
    """(record_key, X). X is guaranteed to contain only allow-listed model-facing columns."""
    df = pd.read_parquet(path)
    return df.pop("record_key"), assert_model_facing(df)


def export(store: Store, out: str | Path, *, include_quarantined: bool = False, since_ms: int | None = None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    conn = store.reader()
    where, args = ("WHERE ingest_epoch_ms >= ?", (since_ms,)) if since_ms else ("", ())
    obs = pd.read_sql_query(f"SELECT * FROM observations {where} ORDER BY record_key", conn, params=args)
    nb = pd.read_sql_query("SELECT * FROM neighbours", conn)
    conn.close()
    manifest = {"exported_at_utc": datetime.now(timezone.utc).isoformat(), "rtr_live_version": __version__,
                "schema_version": SCHEMA_VERSION, "contracts_version": CONTRACTS_VERSION, "python": platform.python_version(),
                "filters": {"include_quarantined_in_features": include_quarantined, "since_ms": since_ms},
                "note": "features.parquet holds no identity, location, clock or label columns; join to eval.parquet "
                        "only inside RTR-EVAL", "tables": {}}
    for st, g in obs.groupby("source_type"):
        d = out / st
        d.mkdir(exist_ok=True)
        feat_rows = g if include_quarantined else g[g.quarantined == 0]
        cols = [c for c in MODEL_FACING_COLUMNS if c in feat_rows.columns]
        feats = feat_rows[["record_key"] + cols]
        assert_model_facing(feats.drop(columns=["record_key"]))
        ev = g[["record_key"] + [c for c in EVAL_ONLY_COLUMNS if c in g.columns]]
        nbs = nb[nb.record_key.isin(g.record_key)]
        files = {"features.parquet": feats, "eval.parquet": ev, "neighbours.parquet": nbs}
        for name, df in files.items():
            df.to_parquet(d / name, index=False)
        manifest["tables"][st] = {name: {"rows": len(df), "sha256": _sha(d / name)} for name, df in files.items()}
        manifest["tables"][st]["excluded_quarantined"] = int((g.quarantined == 1).sum()) if not include_quarantined else 0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
