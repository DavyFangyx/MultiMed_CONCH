from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "r3r4_summarize.py"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=ROOT,
                          text=True, capture_output=True)


def test_summary_works_without_expected_labels(tmp_path) -> None:
    predictions = tmp_path / "predictions.json"
    support = tmp_path / "support.json"
    predictions.write_text(json.dumps([{
        "dataset": "SYNTH", "field": "f", "model": "mlp", "view": "full", "fold": 0,
        "patients": [{"patient_id": "p1", "time": 1.0, "event": 1, "risk": 0.1}],
    }]), encoding="utf-8")
    support.write_text(json.dumps({"SYNTH": {"folds": {"0": ["p1"]}, "fields": ["f"]}}),
                       encoding="utf-8")
    result = _run("--predictions", str(predictions), "--expected-support", str(support),
                  "--out", str(tmp_path / "out"), "--n-bootstrap", "2")
    assert result.returncode == 0


def test_snapshot_input_is_read_directly_without_manifest_gate(tmp_path) -> None:
    source_snapshot = ROOT / "results/field_pool_snapshots_20261202_RSTATE/research/TCGA-KIRC/snapshot.json"
    source_manifest = source_snapshot.parent.parent.parent / "snapshot_fingerprints.json"
    snapshot_dir = tmp_path / "TCGA-KIRC"
    snapshot_dir.mkdir()
    snapshot = json.loads(source_snapshot.read_text(encoding="utf-8"))
    snapshot["nodes"]["demographic.sex_at_birth"]["R"]["TCGA-3Z-A93Z"] = "changed"
    target = snapshot_dir / "snapshot.json"
    target.write_text(json.dumps(snapshot), encoding="utf-8")
    shutil.copy(source_manifest, snapshot_dir / "snapshot_fingerprints.json")
    predictions = tmp_path / "predictions.json"
    predictions.write_text("[]", encoding="utf-8")
    result = _run("--predictions", str(predictions), "--snapshot", str(target),
                  "--out", str(tmp_path / "out"), "--n-bootstrap", "2")
    assert result.returncode == 0


def test_snapshot_supplies_expected_support_without_manifest(tmp_path) -> None:
    snapshot = ROOT / "results/field_pool_snapshots_20261202_RSTATE/research/TCGA-KIRC/snapshot.json"
    predictions = tmp_path / "predictions.json"
    predictions.write_text("[]", encoding="utf-8")
    out = tmp_path / "out"
    result = _run("--predictions", str(predictions), "--snapshot", str(snapshot),
                  "--out", str(out), "--n-bootstrap", "2")
    assert result.returncode == 0, result.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "partial"
    assert summary["rows"] == []
