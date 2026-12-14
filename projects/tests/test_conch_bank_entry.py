"""Entry-guard tests for CONCH prompt banks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "Clinic_Analyzer", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from evaluate import resolve_field_indices  # noqa: E402


def _prompt_pt_dir(tmp_path: Path) -> str:
    bank = tmp_path / "bank"
    pt_dir = bank / "embeddings" / "pt"
    pt_dir.mkdir(parents=True)
    (bank / "field_index.json").write_text(json.dumps({
        "schema": "field_bank.inventory.v2",
        "encoding": "prompt",
        "encoding_family": "prompt",
        "fields": ["field_a", "pathology_detail::extranodal_extension"],
        "inventory": {},
    }), encoding="utf-8")
    return str(pt_dir)


@pytest.mark.parametrize("onehot_fields", [
    '["field_a"]',
    '["field_a", "pathology_detail::extranodal_extension"]',
])
def test_prompt_bank_rejects_onehot_fields(tmp_path, onehot_fields):
    """--onehot_fields on a prompt bank must never silently load the FULL bank."""
    with pytest.raises(ValueError, match="prompt banks do not support"):
        resolve_field_indices(_prompt_pt_dir(tmp_path), field_onehot=onehot_fields)
