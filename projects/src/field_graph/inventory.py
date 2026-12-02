"""Read-only field registration and pool inventory for the OS main cohorts.

This stage answers one question before any graph or model work starts: for the
patients actually covered by the existing splits, which raw clinical fields
exist, how are they classified, why did the old filter drop them, can their
values be known at landmark 0, and which pool may use them.

It deliberately does not build the graph snapshot, encode fields, or train a
model.  Original data, filter templates, field banks and old results are read
only; every product is written under one explicit output directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_STATS_ROOT = PROJECT_ROOT / "rawdata_stats"
ANALYZER_DIR = PROJECT_ROOT / "Clinic_Analyzer"
SPLIT_ROOT = ANALYZER_DIR / "data" / "splits" / "5foldcv"
DATASETS_CONFIG = PROJECT_ROOT / "datasets.json"
DEFAULT_CLASSIFICATION_PATH = (
    PROJECT_ROOT / "ClinicDatasets" / "field_classification" / "csv"
    / "gdc_portal_field_classification.csv"
)
DEFAULT_FILTER_RULES_PATH = PROJECT_ROOT / "templates" / "field_filter_rules.json"
LANDMARK_TIME = 0
LABEL_EVENT_THRESHOLD = 100
DERIVED_TSS_FIELD = "field_signal_03_tss_code"

# Explicit policy version.  Any semantic change to pool admission must change
# this token so old inventory directories are not mistaken for the new rules.
POOL_POLICY_VERSION = "field-pool-inventory-2026-12-02"

POOL_POLICY = {
    "version": POOL_POLICY_VERSION,
    "formal_model_categories": ["D", "P"],
    "research_categories": ["D", "P", "M"],
    "outcome_category_excluded": "O",
    "alignment_subcategories": ["标识符", "关联链接"],
    "audit_subcategories": ["系统元数据"],
    "time_anchor_rule": "days_to_* except days_to_birth; index_date",
    "management_reference_rule": "M fields outside identifier/link/audit blocks that are usable at landmark 0",
    "alias_rule": "R5 aliases are registered but not removed; formal and research pools both keep locally present aliases",
    "formal_admission": "D/P with V or R variation, usable at landmark 0; aliases are not excluded",
    "research_admission": "D/P/M with V or R variation, usable at landmark 0",
    "value_state_rule": "V uses only real values from landmark-qualified slots; R uses observed/placeholder/missing from the same slots; untrimmed values are audit only; R and V availability are judged separately, so post-landmark V does not remove pre-landmark R variation",
    "not_estimable_rule": "no value and no R-state variation are reported as not estimable, never filled",
    "landmark": LANDMARK_TIME,
    "label_event_threshold": LABEL_EVENT_THRESHOLD,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _undefined_as_null(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _undefined_as_null(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_undefined_as_null(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(_undefined_as_null(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_text(path, text, encoding="utf-8")


def _write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    if path.exists():
        if path.read_text(encoding=encoding) == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding=encoding)


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    _write_text(path, buffer.getvalue(), encoding="utf-8-sig")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def _as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _as_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _mapping_entity(stripped: str) -> str:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from ClinicDatasets.gdc_field_tables import mapping_entity

    return mapping_entity(stripped)


def _leaf(path: str) -> str:
    return path.replace("[]", "").split(".")[-1]


def container_paths(paths: Sequence[str]) -> set[str]:
    """Paths that are containers of another scanned path, not scalar fields."""
    ordered = sorted(set(str(path) for path in paths))
    containers: set[str] = set()
    for path in ordered:
        if any(
            other != path and (other.startswith(path + ".") or other.startswith(path + "[]"))
            for other in ordered
        ):
            containers.add(path)
    return containers


def is_time_anchor_path(path: str) -> bool:
    """Slot-time fields used by the landmark mask; days_to_birth is an age value."""
    leaf = _leaf(path).lower()
    if leaf == "days_to_birth":
        return False
    if leaf.startswith("days_to_"):
        return True
    return leaf == "index_date"


def load_classification(path: str | Path | None = None) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    source = Path(path) if path is not None else DEFAULT_CLASSIFICATION_PATH
    rows: list[dict[str, str]] = []
    mapping: dict[str, dict[str, str]] = {}
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            entity = str(raw.get("entity", "")).strip()
            field = str(raw.get("field", "")).strip()
            category = str(raw.get("category", "")).strip().upper()
            if not entity or not field:
                continue
            if category not in {"D", "P", "M", "O"}:
                raise ValueError(f"invalid authoritative category {category!r} for {entity}.{field}")
            key = f"{entity}.{field}"
            if key in mapping:
                raise ValueError(f"duplicate authoritative classification row: {key}")
            record = {
                "entity": entity,
                "field": field,
                "category": category,
                "subcategory": str(raw.get("subcategory", "")).strip(),
                "definition": str(raw.get("definition", "")).strip(),
                "note": str(raw.get("note", "")).strip(),
            }
            mapping[key] = record
            rows.append(record)
    if not rows:
        raise ValueError(f"classification table is empty: {source}")
    return mapping, rows


def alias_groups(rules: Mapping[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for group in (rules.get("R5_alias") or {}).get("groups") or []:
        canonical = str(group.get("canonical") or "").strip()
        aliases = [str(item).strip() for item in (group.get("aliases") or []) if str(item).strip()]
        if not canonical or not aliases:
            continue
        groups.append({"canonical": canonical, "aliases": aliases, "note": str(group.get("note") or "").strip()})
    return groups


def _alias_lookup(groups: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for group in groups:
        canonical = str(group["canonical"])
        for alias in group["aliases"]:
            lookup[str(alias)] = canonical
    return lookup


def _match_alias(path: str, lookup: Mapping[str, str]) -> str | None:
    if path in lookup:
        return lookup[path]
    leaf = _leaf(path)
    for alias, canonical in lookup.items():
        if "." not in alias and alias == leaf:
            return canonical
    return None


def classify_field_path(
    path: str,
    all_paths: Sequence[str],
    classification: Mapping[str, Mapping[str, str]],
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Map one raw path to the authoritative entity/field and a structural role."""
    containers = container_paths(all_paths)
    aliases = aliases or {}
    stripped = str(path).replace("[]", "")
    entity = _mapping_entity(stripped)
    leaf = stripped.split(".")[-1]
    key = f"{entity}.{leaf}"
    row = classification.get(key)
    category = row["category"] if row else None
    subcategory = row["subcategory"] if row else ""
    alias_of = _match_alias(path, aliases)
    role = "field"
    category_source = "classification_table"
    note = ""

    if path in containers:
        role = "container"
        category = None
        subcategory = ""
        category_source = "structural_container"
        key = ""
    elif row is not None and subcategory in {"标识符", "关联链接"}:
        role = "alignment"
        category_source = "classification_subcategory"
    elif row is not None and subcategory == "系统元数据":
        role = "audit_metadata"
        category_source = "classification_subcategory"
    elif row is None and (leaf == "id" or leaf.endswith("_id")):
        id_key = f"{entity}.id"
        id_row = classification.get(id_key)
        if id_row is not None:
            row = id_row
            category = id_row["category"]
            subcategory = id_row["subcategory"]
            key = id_key
            role = "alignment"
            category_source = "raw_record_id_to_entity_id"
        else:
            role = "alignment"
            category = None
            subcategory = ""
            key = ""
            category_source = "raw_record_id_without_classification"
            note = "raw record/association id; classification table has no exact entity.id row"
            if stripped == "project.project_id":
                note = (
                    "raw nested project.project_id; authoritative table has case.project_id; "
                    "alignment only, no category guessed"
                )
    elif row is None:
        role = "unmapped"
        category = None
        subcategory = ""
        category_source = "not_in_classification"
        note = "path is not in the authoritative entity+field classification; no category guessed"

    return {
        "field_path": str(path),
        "classification_entity": entity,
        "classification_field": leaf,
        "classification_key": key,
        "category": category or "",
        "subcategory": subcategory,
        "role": role,
        "category_source": category_source,
        "alias_of": alias_of or "",
        "note": note,
    }


def pool_decision(
    *,
    category: str | None,
    subcategory: str = "",
    role: str = "field",
    temporal: str = "static",
    observed: int = 0,
    placeholder: int = 0,
    missing: int = 0,
    unique_count: int = 0,
    alias_of: str | None = None,
    time_anchor: bool = False,
) -> dict[str, Any]:
    """Decide formal/research pool membership from the policy in POOL_POLICY."""
    r_variable = sum(1 for value in (observed, placeholder, missing) if value > 0) > 1
    v_variable = int(unique_count) > 1
    varies = r_variable or v_variable
    in_formal = False
    in_research = False
    current_use: list[str] = []
    formal_reason = ""
    research_reason = ""
    admission_basis = ""

    if role == "container":
        current_use = ["container_only"]
        research_reason = "container_not_a_field"
    elif role == "alignment":
        current_use = ["alignment_only"]
        research_reason = "alignment_only"
    elif role == "audit_metadata":
        current_use = ["audit_only"]
        research_reason = "system_metadata_audit_only"
    elif role == "unmapped":
        current_use = ["unmapped_classification"]
        research_reason = "classification_unmapped"
    elif category == "O":
        current_use = ["outcome_excluded"]
        research_reason = "category_O"
    elif time_anchor:
        current_use = ["time_anchor_only"]
        research_reason = "time_anchor_not_a_feature"
    elif not varies:
        if temporal == "post_landmark_only":
            current_use = ["excluded_post_landmark"]
            research_reason = "v_post_landmark_only_no_r_variation"
        else:
            current_use = ["not_estimable"]
            research_reason = "no_value_or_state_variation"
    elif category in {"D", "P"}:
        # R5 only records alias relations; aliases are not removed from the
        # formal pool here.  R-state variation also admits a field: a constant
        # V with varying observed/placeholder/missing can still carry signal.
        in_formal = True
        in_research = True
        current_use = ["formal_model", "research_graph"]
        admission_basis = "V_and_R" if v_variable and r_variable else "V" if v_variable else "R"
    elif category == "M":
        in_research = True
        current_use = ["management_reference", "research_graph"]
        formal_reason = "category_M"
    else:
        current_use = ["unmapped_classification"]
        research_reason = "classification_unmapped"

    if not in_formal and not formal_reason:
        if category in {"D", "P", "M"} and in_research:
            formal_reason = f"category_{category}" if category == "M" else "not_admitted_to_formal"
    return {
        "in_formal_dp_pool": in_formal,
        "in_research_pool": in_research,
        "current_use": current_use,
        "formal_exclusion_reason": formal_reason,
        "research_exclusion_reason": research_reason,
        "formal_admission_basis": admission_basis,
        "r_variable": r_variable,
        "v_variable": v_variable,
    }


def _split_ids(study: str) -> list[str]:
    ids: set[str] = set()
    for index in range(5):
        path = SPLIT_ROOT / study / f"splits_{index}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing outer split: {path}")
        for row in _read_csv(path):
            for column in ("train", "test"):
                value = str(row.get(column, "")).strip()
                if value:
                    ids.add(value)
    return sorted(ids)


def _label_stats(dataset: str) -> dict[str, Any]:
    from common.patient_set import endpoint_label_path

    path = endpoint_label_path(dataset, "OS", analyzer_dir=ANALYZER_DIR)
    if not path.is_file():
        raise FileNotFoundError(f"OS label metadata missing: {path}")
    ids: set[str] = set()
    events: set[str] = set()
    times: dict[str, float] = {}
    for row in _read_csv(path):
        pid = str(row.get("case_id", "")).strip()
        if not pid:
            raise ValueError(f"label row lacks case_id: {path}")
        ids.add(pid)
        censorship = _as_float(row.get("censorship"))
        if censorship == 0:
            events.add(pid)
        time = _as_float(row.get("survival_months"))
        if time > 0:
            times[pid] = time
    return {"path": path, "ids": ids, "events": events, "times": times}


def _load_cases(dataset: str) -> dict[str, Any]:
    from common.datasets import (
        canonical_dataset_name,
        get_dataset_clinic_files,
        get_dataset_project_ids,
        load_dataset_configs,
    )
    from common.patient_set import display_to_study

    configs = load_dataset_configs(str(DATASETS_CONFIG))
    canonical = canonical_dataset_name(dataset, configs)
    raw_paths = [Path(path) for path in get_dataset_clinic_files(canonical, configs)]
    project_ids = {str(value) for value in get_dataset_project_ids(canonical, configs)}
    cases: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    for path in raw_paths:
        payload = _read_json(path)
        if not isinstance(payload, list):
            raise ValueError(f"clinical JSON must be a list: {path}")
        for case in payload:
            if not isinstance(case, dict):
                raise ValueError(f"clinical JSON contains non-object case: {path}")
            pid = str(case.get("submitter_id", "")).strip()
            if not pid:
                raise ValueError(f"raw clinical case lacks submitter_id: {path}")
            if project_ids and str(case.get("project", {}).get("project_id", "")).strip() not in project_ids:
                continue
            if pid in cases:
                duplicate_ids.append(pid)
                continue
            cases[pid] = case
    if duplicate_ids:
        raise ValueError(f"duplicate raw clinical submitter_id values: {sorted(set(duplicate_ids))[:20]}")
    return {
        "canonical": canonical,
        "study": display_to_study(canonical),
        "raw_paths": raw_paths,
        "cases": cases,
    }


def _field_paths(dataset: str) -> dict[str, Any]:
    local = RAW_STATS_ROOT / dataset / "landmark_0" / "field_stats.csv"
    shared = RAW_STATS_ROOT / "_shared" / "landmark_0" / "field_stats.csv"
    if local.is_file():
        rows = _read_csv(local)
        source = local
    elif shared.is_file():
        rows = [row for row in _read_csv(shared) if str(row.get("dataset", "")) == dataset]
        source = shared
    else:
        raise FileNotFoundError(f"field stats missing for {dataset}: {local} / {shared}")
    paths = sorted({str(row.get("field_path", "")).strip() for row in rows if str(row.get("field_path", "")).strip()})
    if not paths:
        raise ValueError(f"field stats has no field_path rows for {dataset}: {source}")
    return {"paths": paths, "source": source, "rows": rows}


def _old_filter(dataset: str) -> dict[str, Any]:
    log_dir = RAW_STATS_ROOT / dataset / "landmark_0" / "fliter_log"
    exclusion_path = log_dir / "exclusion_log.csv"
    kept_path = RAW_STATS_ROOT / dataset / "landmark_0" / "kept_fields.json"
    excluded: dict[str, dict[str, str]] = {}
    if exclusion_path.is_file():
        for row in _read_csv(exclusion_path):
            field = str(row.get("field", "")).strip()
            if field:
                excluded[field] = {
                    "rule": str(row.get("rule", "")).strip(),
                    "trigger": str(row.get("trigger", "")).strip(),
                    "coverage": str(row.get("coverage", "")).strip(),
                    "n_unique": str(row.get("n_unique", "")).strip(),
                    "mode_share": str(row.get("mode_share", "")).strip(),
                }
    kept = set()
    if kept_path.is_file():
        payload = _read_json(kept_path)
        kept = {str(value) for value in payload.get("fields", [])}
    return {"exclusion_path": exclusion_path, "kept_path": kept_path, "excluded": excluded, "kept": kept}


def _support_flag(support_n: int, split_n: int) -> str:
    if support_n <= 0:
        return "no_support"
    if support_n < 2:
        return "insufficient"
    coverage = support_n / split_n if split_n else 0.0
    if support_n < 10 or coverage < 0.05:
        return "low"
    return "ok"


def _v_temporal_status(family: str | None, observed: int, masked: int) -> str:
    """V availability at landmark; post-diagnosis real values are masked."""
    if family is None:
        return "static" if observed > 0 else "no_values"
    if observed > 0 and masked > 0:
        return "pre_landmark_partial"
    if observed > 0:
        return "pre_landmark"
    if masked > 0:
        return "post_landmark_only"
    return "no_values"


def _r_temporal_status(observed: int, placeholder: int, missing: int) -> str:
    """R availability from the same landmark-qualified slots as V."""
    return "variable_pre_landmark" if sum(1 for value in (observed, placeholder, missing) if value > 0) > 1 else "constant_pre_landmark"


def _support_basis(observed: int, placeholder: int, missing: int, unique_count: int) -> tuple[str, int]:
    """Support is measured on the channel actually admitted: V, else minority R state."""
    if int(unique_count) > 1 and observed > 0:
        return "V", observed
    counts = [value for value in (observed, placeholder, missing) if value > 0]
    if len(counts) > 1:
        return "R", min(counts)
    return "", 0


def _iter_leaf_tokens(value: Any) -> Iterable[Any]:
    """Yield leaf tokens so list-internal placeholders are not treated as values."""
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_leaf_tokens(item)
        return
    if isinstance(value, dict):
        if not value:
            yield None
        else:
            yield json.dumps(value, ensure_ascii=False, sort_keys=True)
        return
    yield value


def classify_raw_values(values: Sequence[Any]) -> dict[str, Any]:
    """Three-state classification over one patient's qualifying raw values.

    Placeholders inside lists are recognized recursively.  If real values and
    placeholders coexist, the real values are kept for V and the original
    composition is retained for audit.
    """
    from common.missingness import classify_raw_value

    valid: list[Any] = []
    sentinel = 0
    null = 0
    composition: list[str] = []
    sentinel_tokens: list[str] = []
    for value in values:
        for token in _iter_leaf_tokens(value):
            state = classify_raw_value(token)
            if state == "valid":
                valid.append(token)
            elif state == "sentinel":
                sentinel += 1
                sentinel_tokens.append(str(token))
            else:
                null += 1
            if len(composition) < 5:
                composition.append(str(token))
    if valid:
        state = "observed"
    elif sentinel > 0:
        state = "placeholder"
    else:
        state = "missing"
    return {
        "state": state,
        "valid_values": valid,
        "valid_count": len(valid),
        "sentinel_count": sentinel,
        "null_count": null,
        "mixed_real_placeholder": bool(valid and sentinel),
        "composition_example": "|".join(composition),
        "composition_tokens": [str(token) for token in _iter_leaf_tokens_all(values)],
        "sentinel_tokens": sentinel_tokens,
    }


def _iter_leaf_tokens_all(values: Sequence[Any]) -> Iterable[Any]:
    for value in values:
        yield from _iter_leaf_tokens(value)


def _landmark_raw_values(case: dict, field_path: str, landmark_state: Any,
                         landmark_time: float) -> list[Any]:
    """All raw values from landmark-qualified slots, including placeholders.

    This mirrors the Field Bank slot selection so R and V see the same slots.
    The untrimmed case is used separately only for masked/raw audit.
    """
    from common.fields import extract_path_values, get_primary_diagnosis
    from discovery.landmark import extract_from_objects, passing_family_objects, timed_family_for_field
    from discovery.longitudinal import FOLLOW_UP_FAMILIES, extract_derived_raw_values, is_derived_field

    if is_derived_field(field_path):
        return extract_derived_raw_values(field_path, landmark=landmark_state)

    family, remainder = timed_family_for_field(field_path)
    objects: list[Any] | None = None
    if isinstance(landmark_state, dict) and "current_follow_up" in landmark_state:
        if family in FOLLOW_UP_FAMILIES:
            current = landmark_state.get("current_follow_up")
            if not isinstance(current, dict):
                return []
            if family == "follow_ups_molecular_tests":
                objects = [item for item in (current.get("molecular_tests") or []) if isinstance(item, dict)]
            elif family == "follow_ups_other_clinical_attributes":
                objects = [item for item in (current.get("other_clinical_attributes") or []) if isinstance(item, dict)]
            else:
                objects = [current]
    elif landmark_state is not None and not (
        isinstance(landmark_state, dict) and landmark_state.get("no_mask")
    ):
        passed_family, passed_remainder, passed_objects = passing_family_objects(field_path, landmark_state)
        if passed_family is not None:
            family, remainder, objects = passed_family, passed_remainder, passed_objects

    raw_values = extract_from_objects(objects, remainder) if objects is not None else extract_path_values(case, field_path)
    use_primary = family == "diagnoses" or (family is None and field_path.startswith("diagnoses[]"))
    if use_primary:
        diagnoses = objects if objects is not None else case.get("diagnoses", [])
        diag_remainder = remainder if family == "diagnoses" else field_path[len("diagnoses[]"):].lstrip(".")
        leaf = field_path.split(".")[-1].replace("[]", "")
        if "." not in diag_remainder:
            primary = get_primary_diagnosis(diagnoses if isinstance(diagnoses, list) else [])
            if primary and leaf in primary:
                return [primary.get(leaf)]
    return raw_values


def _availability(cases: Mapping[str, dict[str, Any]], split_ids: Sequence[str], paths: Sequence[str],
                  dataset_name: str) -> dict[str, dict[str, Any]]:
    from common.fields import collapse_patient_values, extract_path_values
    from discovery.landmark import resolve_landmark, timed_family_for_field

    landmarks = {
        pid: resolve_landmark(cases[pid], True, landmark_time=LANDMARK_TIME, dataset_name=dataset_name)
        for pid in split_ids
    }
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        observed = placeholder = missing = raw_observed = 0
        raw_placeholder = raw_missing = mixed = 0
        values: list[str] = []
        composition_examples: list[str] = []
        family, _ = timed_family_for_field(path)
        for pid in split_ids:
            qualified = classify_raw_values(
                _landmark_raw_values(cases[pid], path, landmarks[pid], LANDMARK_TIME)
            )
            raw_full = extract_path_values(cases[pid], path)
            raw_state = classify_raw_values(raw_full)
            if qualified["state"] == "observed":
                observed += 1
                collapsed = collapse_patient_values(qualified["valid_values"])
                if collapsed is not None:
                    values.append(str(collapsed))
                if qualified["mixed_real_placeholder"]:
                    mixed += 1
                if qualified["composition_example"] and len(composition_examples) < 5:
                    composition_examples.append(qualified["composition_example"])
            elif qualified["state"] == "placeholder":
                placeholder += 1
            else:
                missing += 1
            if raw_state["state"] == "observed":
                raw_observed += 1
            elif raw_state["state"] == "placeholder":
                raw_placeholder += 1
            else:
                raw_missing += 1
        unique_values = sorted(set(values))
        masked = max(0, raw_observed - observed)
        result[path] = {
            "observed": observed,
            "placeholder": placeholder,
            "missing": missing,
            "masked": masked,
            "raw_observed": raw_observed,
            "raw_placeholder": raw_placeholder,
            "raw_missing": raw_missing,
            "mixed_real_placeholder": mixed,
            "unique_count": len(unique_values),
            "example_values": "|".join(unique_values[:5]),
            "composition_example": "|".join(composition_examples[:5]),
            "timed_family": family or "",
            "temporal": _v_temporal_status(family, observed, masked),
            "r_temporal": _r_temporal_status(observed, placeholder, missing),
        }
    return result


def _tss_availability(split_ids: Sequence[str]) -> dict[str, Any]:
    values: dict[str, int] = {}
    for pid in split_ids:
        parts = str(pid).split("-")
        if len(parts) < 2 or parts[0] != "TCGA" or len(parts[1]) != 2:
            raise ValueError(f"invalid TCGA barcode for TSS: {pid}")
        values[parts[1]] = values.get(parts[1], 0) + 1
    unique = sorted(values)
    return {
        "observed": len(split_ids),
        "placeholder": 0,
        "missing": 0,
        "masked": 0,
        "raw_observed": len(split_ids),
        "raw_placeholder": 0,
        "raw_missing": 0,
        "mixed_real_placeholder": 0,
        "unique_count": len(unique),
        "example_values": "|".join(unique[:5]),
        "composition_example": "",
        "timed_family": "",
        "temporal": "static",
        "r_temporal": "constant_pre_landmark",
    }


def _alias_rows(dataset: str, paths: Sequence[str], groups: Sequence[Mapping[str, Any]],
                classification: Mapping[str, Mapping[str, str]]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    alias_of_by_path: dict[str, str] = {}
    for group in groups:
        canonical = str(group["canonical"])
        canonical_matches = [path for path in paths if path == canonical or _leaf(path) == _leaf(canonical)]
        for alias in group["aliases"]:
            alias_matches = [path for path in paths if path == alias or ("." not in alias and _leaf(path) == alias)]
            for path in alias_matches:
                alias_of_by_path[path] = canonical
            alias_category = ""
            if alias_matches:
                mapped = classify_field_path(alias_matches[0], paths, classification, {alias: canonical})
                alias_category = mapped["category"]
            rows.append({
                "dataset": dataset,
                "canonical": canonical,
                "alias": alias,
                "canonical_local": bool(canonical_matches),
                "canonical_paths": "|".join(canonical_matches),
                "alias_local": bool(alias_matches),
                "alias_paths": "|".join(alias_matches),
                "alias_category": alias_category,
                "current_use": "research_alias_only" if alias_matches else "not_present",
                "note": str(group.get("note") or ""),
            })
    return rows, alias_of_by_path


def _old_filter_status(path: str, old: Mapping[str, Any]) -> dict[str, str]:
    excluded = old.get("excluded") or {}
    if path in excluded:
        record = excluded[path]
        return {
            "old_filter_status": f"excluded:{record.get('rule', '')}",
            "old_exclusion_rule": record.get("rule", ""),
            "old_exclusion_trigger": record.get("trigger", ""),
        }
    if path in (old.get("kept") or set()):
        return {"old_filter_status": "kept", "old_exclusion_rule": "", "old_exclusion_trigger": ""}
    return {"old_filter_status": "not_recorded", "old_exclusion_rule": "", "old_exclusion_trigger": ""}


def build_dataset_inventory(dataset: str, classification: Mapping[str, Mapping[str, str]],
                            groups: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    loaded = _load_cases(dataset)
    canonical = loaded["canonical"]
    study = loaded["study"]
    split_ids = _split_ids(study)
    labels = _label_stats(canonical)
    missing_cases = sorted(set(split_ids) - set(loaded["cases"]))
    if missing_cases:
        raise ValueError(f"split patients lack raw clinical cases for {canonical}: {missing_cases[:20]}")
    field_info = _field_paths(canonical)
    paths = list(field_info["paths"])
    old = _old_filter(canonical)
    alias_rows, alias_of_by_path = _alias_rows(canonical, paths, groups, classification)
    aliases = _alias_lookup(groups)
    availability = _availability(loaded["cases"], split_ids, paths, canonical)
    rows: list[dict[str, Any]] = []
    containers = container_paths(paths)
    for path in paths:
        mapped = classify_field_path(path, paths, classification, aliases)
        counts = availability[path]
        decision = pool_decision(
            category=mapped["category"] or None,
            subcategory=mapped["subcategory"],
            role=mapped["role"],
            temporal=counts["temporal"],
            observed=counts["observed"],
            placeholder=counts["placeholder"],
            missing=counts["missing"],
            unique_count=counts["unique_count"],
            alias_of=mapped["alias_of"] or None,
            time_anchor=is_time_anchor_path(path),
        )
        old_status = _old_filter_status(path, old)
        support_basis, support_n = _support_basis(
            counts["observed"], counts["placeholder"], counts["missing"], counts["unique_count"]
        )
        rows.append({
            "dataset": canonical,
            **mapped,
            **old_status,
            "timed_family": counts["timed_family"],
            "temporal_status": counts["temporal"],
            "r_temporal_status": counts["r_temporal"],
            "v_available": bool(decision["v_variable"] and counts["observed"] > 0),
            "r_available": bool(decision["r_variable"]),
            "v_post_landmark_only": counts["temporal"] == "post_landmark_only",
            "split_patients": len(split_ids),
            "observed_patients": counts["observed"],
            "placeholder_patients": counts["placeholder"],
            "missing_patients": counts["missing"],
            "masked_patients": counts["masked"],
            "raw_observed_patients": counts["raw_observed"],
            "raw_placeholder_patients": counts["raw_placeholder"],
            "raw_missing_patients": counts["raw_missing"],
            "mixed_real_placeholder_patients": counts["mixed_real_placeholder"],
            "coverage": (counts["observed"] / len(split_ids)) if split_ids else 0.0,
            "support_basis": support_basis,
            "support_n": support_n,
            "support_flag": _support_flag(support_n, len(split_ids)) if mapped["role"] == "field" else "not_applicable",
            "value_unique_count": counts["unique_count"],
            "example_values": counts["example_values"],
            "raw_composition_example": counts["composition_example"],
            "alias_of": mapped["alias_of"],
            **decision,
        })
    # The explicit TSS barcode rule is a management reference, never a formal feature.
    tss = _tss_availability(split_ids)
    tss_decision = pool_decision(
        category="M",
        subcategory="",
        role="field",
        temporal=tss["temporal"],
        observed=tss["observed"],
        placeholder=tss["placeholder"],
        missing=tss["missing"],
        unique_count=tss["unique_count"],
        alias_of=None,
        time_anchor=False,
    )
    rows.append({
        "dataset": canonical,
        "field_path": DERIVED_TSS_FIELD,
        "classification_entity": "derived",
        "classification_field": "tss_code",
        "classification_key": "",
        "category": "M",
        "subcategory": "",
        "role": "field",
        "category_source": "explicit_auxiliary_rule",
        "alias_of": "",
        "note": "derived from patient barcode second segment; management reference only",
        "old_filter_status": "not_recorded",
        "old_exclusion_rule": "",
        "old_exclusion_trigger": "",
        "timed_family": "",
        "temporal_status": tss["temporal"],
        "r_temporal_status": tss["r_temporal"],
        "v_available": True,
        "r_available": False,
        "v_post_landmark_only": False,
        "split_patients": len(split_ids),
        "observed_patients": tss["observed"],
        "placeholder_patients": tss["placeholder"],
        "missing_patients": tss["missing"],
        "masked_patients": tss["masked"],
        "raw_observed_patients": tss["raw_observed"],
        "raw_placeholder_patients": tss["raw_placeholder"],
        "raw_missing_patients": tss["raw_missing"],
        "mixed_real_placeholder_patients": tss["mixed_real_placeholder"],
        "coverage": 1.0,
        "support_basis": "V",
        "support_n": tss["observed"],
        "support_flag": _support_flag(tss["observed"], len(split_ids)),
        "value_unique_count": tss["unique_count"],
        "example_values": tss["example_values"],
        "raw_composition_example": tss["composition_example"],
        **tss_decision,
    })

    # Local classification keys represented by at least one raw path.
    local_keys = {
        row["classification_key"] for row in rows
        if row.get("classification_key") and row.get("role") in {"field", "alignment", "audit_metadata"}
    }
    unavailable = [
        {
            "dataset": canonical,
            "entity": item["entity"],
            "field": item["field"],
            "category": item["category"],
            "subcategory": item["subcategory"],
            "status": "unavailable_local",
            "note": "classification row has no matching local raw path; not fabricated",
        }
        for key, item in sorted(classification.items())
        if key not in local_keys
    ]

    by_category = {"D": 0, "P": 0, "M": 0, "O": 0}
    for row in rows:
        category = row.get("category")
        if category in by_category and row.get("role") == "field":
            by_category[category] += 1
    summary = {
        "dataset": canonical,
        "study": study,
        "split_patients": len(split_ids),
        "label_patients": len(labels["ids"]),
        "label_minus_split": len(labels["ids"] - set(split_ids)),
        "split_minus_label": len(set(split_ids) - labels["ids"]),
        "split_events": len(labels["events"] & set(split_ids)),
        "label_path": str(labels["path"]),
        "raw_case_count": len(loaded["cases"]),
        "field_stats_source": str(field_info["source"]),
        "local_field_paths": len(paths),
        "containers": len(containers),
        "derived_fields": 1,
        "category_D": by_category["D"],
        "category_P": by_category["P"],
        "category_M": by_category["M"],
        "category_O": by_category["O"],
        "alignment_fields": sum(1 for row in rows if row.get("role") == "alignment"),
        "audit_metadata_fields": sum(1 for row in rows if row.get("role") == "audit_metadata"),
        "time_anchor_fields": sum(1 for row in rows if row.get("current_use") == ["time_anchor_only"]),
        "unmapped_fields": sum(1 for row in rows if row.get("role") == "unmapped"),
        "formal_dp_pool": sum(1 for row in rows if row.get("in_formal_dp_pool")),
        "formal_state_only": sum(
            1 for row in rows if row.get("in_formal_dp_pool") and row.get("formal_admission_basis") == "R"
        ),
        "formal_alias": sum(1 for row in rows if row.get("in_formal_dp_pool") and row.get("alias_of")),
        "research_dp_pool": sum(
            1 for row in rows if row.get("in_research_pool") and row.get("category") in {"D", "P"}
        ),
        "research_m_pool": sum(
            1 for row in rows if row.get("in_research_pool") and row.get("category") == "M"
        ),
        "research_pool_total": sum(1 for row in rows if row.get("in_research_pool")),
        "mixed_value_placeholder_fields": sum(
            1 for row in rows if int(row.get("mixed_real_placeholder_patients") or 0) > 0
        ),
        "not_estimable": sum(1 for row in rows if row.get("research_exclusion_reason") == "no_value_or_state_variation"),
        "low_support_formal": sum(
            1 for row in rows if row.get("in_formal_dp_pool")
            and row.get("support_flag") in {"insufficient", "low"}
        ),
        "v_post_landmark_only": sum(1 for row in rows if row.get("v_post_landmark_only")),
        "r_usable_v_post_landmark": sum(
            1 for row in rows if row.get("in_research_pool") and row.get("v_post_landmark_only") and row.get("r_available")
        ),
        "old_kept": len(old.get("kept") or set()),
        "old_excluded": len(old.get("excluded") or {}),
        "aliases_local": sum(1 for row in alias_rows if row["alias_local"]),
        "aliases_missing": sum(1 for row in alias_rows if not row["alias_local"]),
        "unavailable_classification_fields": len(unavailable),
        "paths": paths,
    }
    return {"summary": summary, "rows": rows, "aliases": alias_rows, "unavailable": unavailable}, rows


def _pool_fingerprint(rows: Sequence[Mapping[str, Any]], predicate) -> dict[str, Any]:
    fields = [f"{row['dataset']}\t{row['field_path']}" for row in rows if predicate(row)]
    text = "\n".join(fields) + ("\n" if fields else "")
    return {
        "n": len(fields),
        "fields": fields,
        "order_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _fingerprints(datasets: Sequence[str], classification_path: Path, filter_rules_path: Path,
                  dataset_info: Mapping[str, Mapping[str, Any]],
                  pool_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "classification_csv": {"path": str(classification_path), "sha256": _sha256(classification_path)},
        "filter_rules_json": {"path": str(filter_rules_path), "sha256": _sha256(filter_rules_path)},
        "datasets_json": {"path": str(DATASETS_CONFIG), "sha256": _sha256(DATASETS_CONFIG)},
        "pool_policy": {"version": POOL_POLICY_VERSION, "sha256": hashlib.sha256(
            json.dumps(POOL_POLICY, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()},
        "datasets": {},
    }
    for dataset in datasets:
        info = dataset_info[dataset]
        old = _old_filter(dataset)
        entry = {
            "label_csv": {"path": str(info["label_path"]), "sha256": _sha256(info["label_path"])},
            "split_csv": {},
            "raw_json": {},
            "field_stats": {"path": str(info["field_stats_source"]), "sha256": _sha256(info["field_stats_source"])},
            "old_filter_files": {},
        }
        exclusion_path = Path(old["exclusion_path"])
        kept_path = Path(old["kept_path"])
        if exclusion_path.is_file():
            entry["old_filter_files"]["exclusion_log"] = {
                "path": str(exclusion_path), "sha256": _sha256(exclusion_path)
            }
        if kept_path.is_file():
            entry["old_filter_files"]["kept_fields"] = {
                "path": str(kept_path), "sha256": _sha256(kept_path)
            }
        for index in range(5):
            path = SPLIT_ROOT / info["study"] / f"splits_{index}.csv"
            entry["split_csv"][str(path)] = _sha256(path)
        loaded = _load_cases(dataset)
        for path in loaded["raw_paths"]:
            entry["raw_json"][str(path)] = _sha256(path)
        result["datasets"][dataset] = entry
    result["pools"] = {
        "formal_dp": _pool_fingerprint(pool_rows, lambda row: bool(row.get("in_formal_dp_pool"))),
        "research": _pool_fingerprint(pool_rows, lambda row: bool(row.get("in_research_pool"))),
        "research_minus_formal": _pool_fingerprint(
            pool_rows,
            lambda row: bool(row.get("in_research_pool")) and not bool(row.get("in_formal_dp_pool")),
        ),
    }
    return result


def _r_environment() -> dict[str, Any]:
    checked_at = _now()
    rscript = shutil.which("Rscript")
    if not rscript:
        return {
            "status": "blocked",
            "reason": "Rscript not found on PATH",
            "command": "command -v Rscript",
            "checked_at": checked_at,
        }
    command = [rscript, "-e", "cat(requireNamespace('metafor', quietly=TRUE))"]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "status": "blocked",
            "reason": f"Rscript check failed: {exc}",
            "command": command,
            "checked_at": checked_at,
        }
    stdout = completed.stdout.strip()
    stderr = completed.stderr.strip()
    ok = completed.returncode == 0 and stdout.upper().endswith("TRUE")
    return {
        "status": "ok" if ok else "blocked",
        "reason": "" if ok else "metafor::rma.mv environment is not usable",
        "command": command,
        "returncode": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "checked_at": checked_at,
    }


def _restored_status(row: Mapping[str, Any]) -> str:
    if row.get("in_formal_dp_pool"):
        return "restored_to_formal"
    if row.get("in_research_pool"):
        return "restored_to_research"
    uses = list(row.get("current_use") or [])
    if uses == ["not_estimable"]:
        return "still_not_estimable"
    if uses == ["outcome_excluded"]:
        return "still_excluded_outcome"
    if uses == ["time_anchor_only"]:
        return "registered_time_anchor"
    if uses == ["alignment_only"]:
        return "registered_alignment_only"
    if uses == ["audit_only"]:
        return "registered_audit_only"
    if uses == ["excluded_post_landmark"]:
        return "still_excluded_post_landmark"
    if uses == ["unmapped_classification"]:
        return "still_unmapped"
    return "registered_other"


def _completion_matrix(r_environment: Mapping[str, Any], totals: Mapping[str, Any]) -> str:
    r_status = str(r_environment.get("status"))
    r_detail = str(r_environment.get("reason") or r_environment.get("stdout") or "")
    return f"""# 字段池盘点完成矩阵（2026-12-02）

本文件按三类状态分开报告：代码缺口、环境阻塞、未执行。只读盘点已执行，
不代表后续图、编码、三臂或实验一本体已经完成。

## 代码缺口

| 项 | 状态 | 入口/证据 | 说明 |
|---|---|---|---|
| 分类驱动的只读字段注册与两池盘点 | 已实现（本轮） | `src/field_graph/inventory.py`、`--graph-stage inventory` | 本目录 `field_registry.csv`、`formal_dp_pool.csv`、`research_pool.csv` |
| 完整研究池快照接入 `build_project_snapshot` | 未实现 | `src/field_graph/data.py` 仍读 `field_index.json` 并补 TSS/诊断年份 | 盘点只读，不改快照构建 |
| 恢复字段的 CONCH 模板与 one-hot/数值编码身份 | 未实现 | `src/field_graph/prediction.py::encode_snapshot_features` 依赖旧 bank 模板 | 新字段无模板时会明确失败，不复制 canonical 编码 |
| 结构阶段 M 取值、完整反向/联合超边、结构区间、逐折边 v | 未实现 | `src/field_graph/structure.py` | 当前结构边为点估计，fold 边 `v` 明确未计算 |
| 三臂高基数/连续条件模型、校准、Cox/one-hot 对照、中心分组迁移 | 未实现 | `src/field_graph/prediction.py` | 当前替身仅支持训练侧精确条件组 |
| 实验一本体在新 D/P 池下的固定配置/全字段/表观搜索/嵌套验证/配对 bootstrap/报表 | 未实现 | `experiments/Tests/` 与既有 nested/queue 入口 | 字段池变化后旧结果只作历史口径 |
| 噪声底筛选与正式作业表 | 未实现 | 依赖实验三逐折预测与本次盘点的字段清单 | 未生成正式训练作业 |
| 等价/压缩/高基数单例/缺失门控独立模拟 | 未实现 | `--graph-stage smoke` 目前覆盖 XOR、外层决定集与三臂分解冒烟 | 扩展模拟仍缺 |

## 环境阻塞

| 项 | 状态 | 检查 | 说明 |
|---|---|---|---|
| Rscript / metafor::rma.mv | {r_status} | `{r_detail}` | 未以其他统计模型替代 |

## 未执行

| 项 | 状态 | 说明 |
|---|---|---|
| 真实数据 structure 全量 | 未执行 | 仅有合成冒烟与旧 preflight，未在本轮字段池上运行 |
| 真实数据 predict 三臂全量 | 未执行 | 未训练，未生成正式评分 |
| 真实数据 summarize / meta 全量 | 未执行 | 无真实全量预测输入 |
| 实验一本体全量训练与配对 bootstrap | 未执行 | 等待新字段池接入 |
| 中心分组迁移重训 | 未执行 | 代码缺口与执行均未完成 |

## 本轮盘点规模

- 癌种数：{totals.get('datasets')}
- 癌种×本地字段路径单元（含容器）：{totals.get('local_field_paths_total')}
- 去重后的字段路径并集：{totals.get('unique_field_paths_union')}
- 正式 D/P 池癌种×字段单元：{totals.get('formal_dp_units')}
- 其中仅靠 R 状态变化准入：{totals.get('formal_state_only_units')}
- 其中本地存在的别名：{totals.get('formal_alias_units')}
- 研究池癌种×字段单元：{totals.get('research_units')}
- 正式池中低支持或支持不足单元：{totals.get('low_support_formal_units')}
- 实值与占位词混合的字段单元：{totals.get('mixed_value_placeholder_units')}
- V 仅诊断后可得、R 仍可用的单元：{totals.get('r_usable_v_post_landmark_units')} / 全部 V 仅诊断后 {totals.get('v_post_landmark_only_units')}
- 旧 kept 字段癌种×字段单元（仅对照，不沿用为门槛）：{totals.get('old_kept_units')}
"""


def run_inventory(datasets: Sequence[str], out_dir: str | Path, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the read-only registry and write every product under ``out_dir``."""
    config = dict(config or {})
    out = Path(out_dir)
    classification_path = Path(config.get("classification_path") or DEFAULT_CLASSIFICATION_PATH)
    filter_rules_path = Path(config.get("filter_rules_path") or DEFAULT_FILTER_RULES_PATH)
    classification, classification_rows = load_classification(classification_path)
    rules = _read_json(filter_rules_path)
    groups = alias_groups(rules)

    dataset_results: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    all_aliases: list[dict[str, Any]] = []
    all_unavailable: list[dict[str, Any]] = []
    dataset_info: dict[str, dict[str, Any]] = {}
    validation_errors: list[str] = []
    validation_warnings: list[str] = []

    for dataset in datasets:
        result, rows = build_dataset_inventory(dataset, classification, groups)
        summary = result["summary"]
        dataset_results.append(summary)
        all_rows.extend(result["rows"])
        all_aliases.extend(result["aliases"])
        all_unavailable.extend(result["unavailable"])
        dataset_info[summary["dataset"]] = summary

        # Local invariants; failures stop a clean status, never a silent pass.
        for row in result["rows"]:
            if row["in_formal_dp_pool"] and row["category"] not in {"D", "P"}:
                validation_errors.append(f"{summary['dataset']}:{row['field_path']}: formal pool contains {row['category']}")
            if row["in_formal_dp_pool"] and row["role"] != "field":
                validation_errors.append(f"{summary['dataset']}:{row['field_path']}: formal pool contains role {row['role']}")
            if row["in_research_pool"] and row["category"] not in {"D", "P", "M"}:
                validation_errors.append(f"{summary['dataset']}:{row['field_path']}: research pool contains {row['category']}")
            if row["in_formal_dp_pool"] and not row["in_research_pool"]:
                validation_errors.append(f"{summary['dataset']}:{row['field_path']}: formal pool is not a subset of research pool")
            if row["role"] == "unmapped":
                validation_warnings.append(f"{summary['dataset']}:{row['field_path']}: classification unmapped")
        for alias in result["aliases"]:
            if not alias["alias_local"] and alias["canonical_local"]:
                validation_warnings.append(
                    f"{summary['dataset']}: alias {alias['alias']} absent; canonical {alias['canonical']} present; not copied"
                )

    # Delivery files.
    registry_columns = [
        "dataset", "field_path", "classification_entity", "classification_field", "classification_key",
        "category", "subcategory", "role", "category_source", "alias_of", "note",
        "old_filter_status", "old_exclusion_rule", "old_exclusion_trigger",
        "timed_family", "temporal_status", "r_temporal_status",
        "v_available", "r_available", "v_post_landmark_only",
        "split_patients", "observed_patients",
        "placeholder_patients", "missing_patients", "masked_patients",
        "raw_observed_patients", "raw_placeholder_patients", "raw_missing_patients",
        "mixed_real_placeholder_patients",
        "coverage", "support_basis", "support_n", "support_flag",
        "value_unique_count", "example_values", "raw_composition_example",
        "in_formal_dp_pool", "in_research_pool", "current_use", "formal_admission_basis",
        "formal_exclusion_reason", "research_exclusion_reason", "r_variable", "v_variable",
    ]
    _write_csv(out / "field_registry.csv", registry_columns, all_rows)
    _write_csv(out / "formal_dp_pool.csv", registry_columns,
               [row for row in all_rows if row["in_formal_dp_pool"]])
    _write_csv(out / "research_pool.csv", registry_columns,
               [row for row in all_rows if row["in_research_pool"]])
    _write_csv(out / "pool_diff.csv", registry_columns + ["pool_diff_reason"],
               [{**row, "pool_diff_reason": row["formal_exclusion_reason"]}
                for row in all_rows if row["in_research_pool"] and not row["in_formal_dp_pool"]])
    _write_csv(out / "exclusions.csv", registry_columns,
               [row for row in all_rows if not row["in_research_pool"]])
    _write_csv(out / "alias_registry.csv", [
        "dataset", "canonical", "alias", "canonical_local", "canonical_paths",
        "alias_local", "alias_paths", "alias_category", "current_use", "note",
    ], all_aliases)
    _write_csv(out / "unavailable_classification_fields.csv", [
        "dataset", "entity", "field", "category", "subcategory", "status", "note",
    ], all_unavailable)

    restored = []
    for row in all_rows:
        if row["old_exclusion_rule"] and row["role"] in {"field", "audit_metadata", "alignment"}:
            restored.append({
                "dataset": row["dataset"],
                "field_path": row["field_path"],
                "category": row["category"],
                "old_exclusion_rule": row["old_exclusion_rule"],
                "old_exclusion_trigger": row["old_exclusion_trigger"],
                "new_use": "|".join(row["current_use"]),
                "in_formal_dp_pool": row["in_formal_dp_pool"],
                "in_research_pool": row["in_research_pool"],
                "restored_status": _restored_status(row),
            })
    _write_csv(out / "restored_fields.csv", [
        "dataset", "field_path", "category", "old_exclusion_rule", "old_exclusion_trigger",
        "new_use", "in_formal_dp_pool", "in_research_pool", "restored_status",
    ], restored)

    scale_columns = [
        "dataset", "study", "split_patients", "label_patients", "label_minus_split", "split_minus_label",
        "split_events", "raw_case_count", "local_field_paths", "containers", "derived_fields",
        "category_D", "category_P", "category_M", "category_O", "alignment_fields",
        "audit_metadata_fields", "time_anchor_fields", "unmapped_fields",
        "formal_dp_pool", "formal_state_only", "formal_alias",
        "research_dp_pool", "research_m_pool", "research_pool_total",
        "mixed_value_placeholder_fields",
        "not_estimable", "low_support_formal",
        "v_post_landmark_only", "r_usable_v_post_landmark",
        "old_kept", "old_excluded",
        "aliases_local", "aliases_missing", "unavailable_classification_fields",
        "label_path", "field_stats_source",
    ]
    _write_csv(out / "field_scale_summary.csv", scale_columns, dataset_results)

    unique_paths = sorted({row["field_path"] for row in all_rows if row["role"] == "field"})
    totals = {
        "datasets": len(dataset_results),
        "split_patients_total": sum(item["split_patients"] for item in dataset_results),
        "local_field_paths_total": sum(item["local_field_paths"] for item in dataset_results),
        "unique_field_paths_union": len(unique_paths),
        "classification_rows": len(classification_rows),
        "classification_categories": {
            category: sum(1 for row in classification_rows if row["category"] == category)
            for category in ("D", "P", "M", "O")
        },
        "formal_dp_units": sum(1 for row in all_rows if row["in_formal_dp_pool"]),
        "formal_state_only_units": sum(
            1 for row in all_rows if row["in_formal_dp_pool"] and row["formal_admission_basis"] == "R"
        ),
        "formal_alias_units": sum(
            1 for row in all_rows if row["in_formal_dp_pool"] and row["alias_of"]
        ),
        "research_units": sum(1 for row in all_rows if row["in_research_pool"]),
        "research_dp_units": sum(1 for row in all_rows if row["in_research_pool"] and row["category"] in {"D", "P"}),
        "research_m_units": sum(1 for row in all_rows if row["in_research_pool"] and row["category"] == "M"),
        "low_support_formal_units": sum(
            1 for row in all_rows if row["in_formal_dp_pool"] and row["support_flag"] in {"insufficient", "low"}
        ),
        "mixed_value_placeholder_units": sum(
            1 for row in all_rows if int(row.get("mixed_real_placeholder_patients") or 0) > 0
        ),
        "v_post_landmark_only_units": sum(1 for row in all_rows if row["v_post_landmark_only"]),
        "r_usable_v_post_landmark_units": sum(
            1 for row in all_rows if row["in_research_pool"] and row["v_post_landmark_only"] and row["r_available"]
        ),
        "old_kept_units": sum(item["old_kept"] for item in dataset_results),
        "old_excluded_units": sum(item["old_excluded"] for item in dataset_results),
        "alias_rows": len(all_aliases),
        "aliases_missing": sum(1 for row in all_aliases if not row["alias_local"]),
        "unavailable_classification_rows": len(all_unavailable),
        "cancer_field_units_note": "sum over datasets; unique_field_paths_union is the de-duplicated path count",
    }
    fingerprints = _fingerprints([item["dataset"] for item in dataset_results], classification_path,
                                 filter_rules_path, dataset_info, all_rows)
    r_environment = _r_environment()
    report = {
        "status": "complete" if not validation_errors else "partial",
        "stage": "inventory",
        "generated_at": _now(),
        "run_metadata": {
            "argv": list(sys.argv),
            "cwd": str(Path.cwd()),
            "python": sys.executable,
            "python_version": sys.version.split()[0],
        },
        "policy": POOL_POLICY,
        "datasets": dataset_results,
        "totals": totals,
        "fingerprints": fingerprints,
        "r_environment": r_environment,
        "validation": {
            "ok": not validation_errors,
            "errors": validation_errors,
            "warnings": validation_warnings,
        },
    }
    _write_json(out / "preflight.json", report)
    _write_json(out / "fingerprints.json", fingerprints)
    _write_json(out / "r_environment.json", r_environment)
    _write_text(out / "completion_matrix.md", _completion_matrix(r_environment, totals))
    return {
        "status": report["status"],
        "out": str(out),
        "totals": totals,
        "validation": report["validation"],
        "r_environment": r_environment,
    }


__all__ = [
    "POOL_POLICY",
    "POOL_POLICY_VERSION",
    "alias_groups",
    "build_dataset_inventory",
    "classify_field_path",
    "container_paths",
    "is_time_anchor_path",
    "load_classification",
    "pool_decision",
    "run_inventory",
]
