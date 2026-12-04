from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path


class SQLiteCache:
    """Small process-safe SQLite cache for completed subset evaluations."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS evaluations (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self._db.commit()

    def get(self, key: str):
        with self._lock:
            row = self._db.execute("SELECT payload FROM evaluations WHERE cache_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, payload: dict) -> None:
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO evaluations(cache_key,payload) VALUES (?,?)", (key, text))
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


SCHEMA_VERSION = "e2-plain-v1"  # ordinary run parameters only; old rows never hit


def make_cache_key(*, dataset, landmark_tag, encoding, modality, seed, fields,
                   fields_order=None, protocol="", schema_version=SCHEMA_VERSION,
                   **_unused) -> str:
    """Cache key from ordinary run parameters.

    File/content hashes and task identities are deliberately ignored; callers
    keep per-run cache files so reuse is limited to the same search run.
    """
    return json.dumps({
        "dataset": dataset, "landmark_tag": landmark_tag, "encoding": encoding,
        "modality": modality, "seed": int(seed), "fields": sorted(fields),
        "fields_order": list(fields_order) if fields_order is not None else list(fields),
        "protocol": protocol,
        "schema_version": schema_version,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
