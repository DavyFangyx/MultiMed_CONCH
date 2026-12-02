"""The graph stages must not invoke the legacy plotting workflow."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "scripts" / "field_profile_analysis.py"


def test_graph_help_works_without_legacy_dependencies():
    result = subprocess.run(
        [sys.executable, str(ENTRY), "--graph-stage=smoke", "--help"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "preflight,structure,predict,summarize,meta,smoke" in result.stdout
    assert "ModuleNotFoundError" not in result.stderr


def test_missing_snapshot_does_not_start_legacy_analysis(tmp_path):
    output = tmp_path / "isolated"
    result = subprocess.run(
        [sys.executable, str(ENTRY), "--graph-stage", "preflight", "--out", str(output)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 2
    report = json.loads(result.stdout)
    assert report["status"] == "blocked"
    assert "snapshot" in report["error"].lower() or "dataset" in report["error"].lower()
    assert not output.exists()


def test_invalid_snapshot_is_reported_without_repair(tmp_path):
    snapshot = {
        "dataset": "SYNTHETIC-INVALID", "patients": ["p1", "p2"],
        "labels": {"p1": {"time": 1, "event": 1}},
        "fields": {"demographic.sex_at_birth": {"category": "D"}},
        "nodes": {"demographic.sex_at_birth": {
            "R": {"p1": "observed", "p2": "unknown"}, "V": {"p1": "F"},
        }},
        "folds": [{"train": ["p1"], "test": ["p2"]}],
    }
    source = tmp_path / "input.json"
    original = json.dumps(snapshot)
    source.write_text(original)
    result = subprocess.run(
        [sys.executable, str(ENTRY), "--graph-stage", "preflight", "--snapshot", str(source),
         "--out", str(tmp_path / "isolated")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 2
    assert source.read_text() == original
    payload = json.loads(result.stdout)
    assert payload["status"] in {"partial", "blocked"}
