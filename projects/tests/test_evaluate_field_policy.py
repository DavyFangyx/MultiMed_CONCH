from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT / "Clinic_Analyzer", PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate import resolve_field_indices  # noqa: E402


def _bank(tmp_path: Path, fields: list[str]) -> tuple[Path, Path]:
    clinic_dir = tmp_path / "TCGA-TEST" / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt"
    clinic_dir.mkdir(parents=True)
    index_path = clinic_dir.parent.parent / "field_index.json"
    index_path.write_text(json.dumps({"fields": fields}), encoding="utf-8")
    return clinic_dir, index_path


def test_default_path_checks_actual_bank_fields(tmp_path: Path) -> None:
    clinic_dir, _ = _bank(tmp_path, ["primary_site", "diagnoses[].ajcc_pathologic_stage"])
    indices, fields, fp = resolve_field_indices(str(clinic_dir))
    assert indices is None
    assert fields == ["primary_site", "diagnoses[].ajcc_pathologic_stage"]
    assert fp

    _bank(tmp_path / "m", ["primary_site", "demographic.age_is_obfuscated"])
    with pytest.raises(ValueError, match="non-D/P"):
        resolve_field_indices(str(tmp_path / "m" / "TCGA-TEST" / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt"))


def test_default_path_checks_bank_fingerprint(tmp_path: Path) -> None:
    clinic_dir, _ = _bank(tmp_path, ["primary_site", "diagnoses[].ajcc_pathologic_stage"])
    indices, fields, fp = resolve_field_indices(str(clinic_dir))
    assert indices is None and fp
    with pytest.raises(SystemExit, match="指纹不一致"):
        resolve_field_indices(str(clinic_dir), bank_fp="wrong-fingerprint")


def test_default_path_requires_identifiable_fields(tmp_path: Path) -> None:
    clinic_dir = tmp_path / "TCGA-TEST" / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt"
    clinic_dir.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="cannot confirm"):
        resolve_field_indices(str(clinic_dir))


def test_missing_requested_fields_fail_instead_of_silent_intersection(tmp_path: Path) -> None:
    clinic_dir, _ = _bank(tmp_path, ["primary_site", "diagnoses[].ajcc_pathologic_stage"])
    template = tmp_path / "fields.json"
    template.write_text(
        json.dumps({"fields": ["primary_site", "diagnoses[].age_at_diagnosis"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing 1 fields"):
        resolve_field_indices(str(clinic_dir), field_template=str(template))


def test_default_path_rejects_outcome_fields_and_allows_declared_m(tmp_path: Path) -> None:
    clinic_dir, _ = _bank(tmp_path, ["primary_site", "demographic.cause_of_death_source"])
    with pytest.raises(ValueError, match="non-D/P"):
        resolve_field_indices(str(clinic_dir))

    clinic_dir2, _ = _bank(tmp_path / "m", ["primary_site", "demographic.age_is_obfuscated"])
    indices, fields, _ = resolve_field_indices(str(clinic_dir2), allow_management_fields=True)
    assert indices is None
    assert fields == ["primary_site", "demographic.age_is_obfuscated"]
