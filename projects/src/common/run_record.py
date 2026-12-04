"""Small, plain run record: one config plus one append-only log.

This is experiment bookkeeping, not an input-identity or permission gate.  It
records the paths and options actually passed to a command, the stage status,
and any error, so a result directory is self-describing without file hashes or
receipts.
"""

from __future__ import annotations

import json
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n"


def _write_config(path: Path, payload: Mapping[str, Any]) -> None:
    text = _json_text(payload)
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite a different run config: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@contextmanager
def run_record(
    out: str | Path,
    *,
    stage: str,
    config: Mapping[str, Any],
) -> Iterator[dict[str, Any]]:
    """Write ``run_config.json`` and ``run.log`` around one command."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = _now()
    config_payload = {"stage": stage, "started_at": started, "config": dict(config)}
    _write_config(out / "run_config.json", config_payload)
    record: dict[str, Any] = {"stage": stage, "started_at": started, "config": dict(config),
                              "status": "running", "summary": {}}
    log_path = out / "run.log"

    def emit(event: str, **values: Any) -> None:
        line = {"time": _now(), "event": event, **values}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False, default=str, allow_nan=False) + "\n")

    emit("start", stage=stage, config=dict(config))
    try:
        yield record
    except BaseException as exc:
        record["status"] = "failed"
        record["finished_at"] = _now()
        record["error"] = f"{type(exc).__name__}: {exc}"
        emit("error", error=record["error"], traceback=traceback.format_exc())
        _write_config(out / "run_record.json", record)
        raise
    else:
        if record.get("status") == "running":
            record["status"] = "complete"
        record["finished_at"] = _now()
        emit("end", status=record["status"], summary=record.get("summary", {}))
        _write_config(out / "run_record.json", record)
