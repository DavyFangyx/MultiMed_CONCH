from __future__ import annotations

import json
from pathlib import Path

import pytest

from common.run_record import run_record


def test_run_record_writes_config_log_and_summary(tmp_path: Path) -> None:
    with run_record(tmp_path, stage="synthetic", config={"dataset": "S", "fold": 0}) as record:
        record["summary"] = {"rows": 2}
    config = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    result = json.loads((tmp_path / "run_record.json").read_text(encoding="utf-8"))
    log = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert config["config"] == {"dataset": "S", "fold": 0}
    assert result["status"] == "complete"
    assert result["summary"] == {"rows": 2}
    assert '"event": "start"' in log and '"event": "end"' in log


def test_run_record_logs_error_and_reraises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="boom"):
        with run_record(tmp_path, stage="synthetic", config={}):
            raise ValueError("boom")
    result = json.loads((tmp_path / "run_record.json").read_text(encoding="utf-8"))
    assert result["status"] == "failed"
    assert "boom" in result["error"]
    assert '"event": "error"' in (tmp_path / "run.log").read_text(encoding="utf-8")
