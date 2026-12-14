"""Snapshot loading and validation for the field-information graph.

The graph code deliberately consumes a small JSON-compatible snapshot rather
than reaching into the clinical JSON files.  A snapshot keeps the complete
patient support and the observation gate for every node, which makes a
missing-value problem visible instead of silently taking an intersection.

The supported boundary is::

    {
      "dataset": "TCGA-TEST",
      "patients": ["p1", "p2"],
      "labels": {"p1": {"time": 3.0, "event": 1}, ...},
      "fields": {"demographic.sex_at_birth": {"category": "D"}},
      "nodes": {"demographic.sex_at_birth": {
          "R": {"p1": "observed", "p2": "not reported"},
          "V": {"p1": "F"}
      }},
      "folds": [{"train": ["p1"], "test": ["p2"]}]
    }

``V`` is intentionally sparse: a key is present only when a real value was
observed.  ``R`` must contain every patient.  Raw tokens in ``R`` are retained
as supplied; only their gate meaning is interpreted during validation and
structure calculation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.field_policy import (  # noqa: E402
    AUXILIARY_FIELDS as _AUXILIARY_FIELDS,
    DEFAULT_CLASSIFICATION_PATH,
    classification_candidates as _classification_candidates,
    authoritative_categories,
    is_observed_state,
    r_state_token,
)

_CATEGORIES = {"D", "P", "M", "O"}


def load_snapshot(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load a JSON snapshot, or return a shallow copy of an in-memory dict.

    No normalization or patient filtering is done here.  Call :func:`preflight`
    before passing the snapshot to the graph stages.
    """

    if isinstance(source, dict):
        return dict(source)
    path = Path(source)
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"snapshot root must be an object: {path}")
    return value


def load(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Short alias used by callers that already use ``load`` for snapshots."""

    return load_snapshot(source)


def _field_entries(fields: Any) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(fields, dict):
        entries: list[tuple[str, dict[str, Any]]] = []
        for key, value in fields.items():
            entries.append((str(key), dict(value) if isinstance(value, dict) else {"category": value}))
        return entries
    if isinstance(fields, list):
        entries = []
        for item in fields:
            if not isinstance(item, dict):
                entries.append((str(item), {}))
                continue
            key = item.get("field_id", item.get("id", item.get("path", item.get("name"))))
            if key is None and item.get("entity") is not None and item.get("field") is not None:
                key = f"{item['entity']}.{item['field']}"
            if key is None:
                key = ""
            entries.append((str(key), dict(item)))
        return entries
    return []


def _labels_map(labels: Any) -> dict[str, dict[str, Any]]:
    if isinstance(labels, dict):
        return {str(pid): dict(value) for pid, value in labels.items() if isinstance(value, dict)}
    if isinstance(labels, list):
        output = {}
        for item in labels:
            if isinstance(item, dict) and item.get("patient_id") is not None:
                output[str(item["patient_id"])] = dict(item)
        return output
    return {}


def _node_map(nodes: Any) -> dict[str, dict[str, Any]]:
    if isinstance(nodes, dict):
        return {str(key): dict(value) for key, value in nodes.items() if isinstance(value, dict)}
    if isinstance(nodes, list):
        output = {}
        for item in nodes:
            if isinstance(item, dict):
                key = item.get("field_id", item.get("id", item.get("field")))
                if key is not None:
                    output[str(key)] = dict(item)
        return output
    return {}


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **extra}


def _file_sha256(path: str | Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight(
    data: dict[str, Any],
    classification_path: str | Path | None = None,
    *,
    allow_outcome_fields: bool = False,
) -> dict[str, Any]:
    """Validate a snapshot without modifying it.

    The report keeps both sides of every support mismatch.  Callers should
    stop on ``ok=False``; the function never repairs, truncates, or intersects
    patient sets.
    """

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if not isinstance(data, dict):
        return {"ok": False, "errors": [_error("root", "snapshot must be an object")], "warnings": []}

    raw_patients = data.get("patients")
    patients = [str(x) for x in raw_patients] if isinstance(raw_patients, list) else []
    duplicate_patients = sorted({x for x in patients if patients.count(x) > 1})
    if not patients:
        errors.append(_error("patients_missing", "patients must be a non-empty list"))
    if duplicate_patients:
        errors.append(_error("duplicate_patients", "patients contains duplicates", patients=duplicate_patients))
    patient_set = set(patients)

    labels = _labels_map(data.get("labels"))
    label_ids = set(labels)
    if label_ids != patient_set:
        errors.append(_error(
            "label_support_mismatch",
            "labels must contain exactly the complete patient support",
            missing_labels=sorted(patient_set - label_ids),
            extra_labels=sorted(label_ids - patient_set),
        ))
    for pid, label in labels.items():
        if "time" not in label or "event" not in label:
            errors.append(_error("label_columns", f"label for {pid} lacks time/event", patient_id=pid))
            continue
        try:
            value = float(label["time"])
            if not math.isfinite(value) or value <= 0:
                errors.append(_error("invalid_time", f"label time must be finite and >0 for {pid}", patient_id=pid))
        except (TypeError, ValueError):
            errors.append(_error("invalid_time", f"non-numeric label time for {pid}", patient_id=pid))
        if label["event"] not in (0, 1, False, True):
            errors.append(_error("invalid_event", f"event must be 0/1 for {pid}", patient_id=pid))

    field_entries = _field_entries(data.get("fields"))
    if not field_entries:
        errors.append(_error("fields_missing", "fields must be a non-empty object or list"))
    try:
        authority = authoritative_categories(classification_path)
    except (FileNotFoundError, OSError, ValueError) as exc:
        errors.append(_error("classification_unreadable", str(exc)))
        authority = {}

    field_ids: list[str] = []
    categories: dict[str, str] = {}
    field_info_by_id: dict[str, dict[str, Any]] = {}
    for field_id, info in field_entries:
        if not field_id:
            errors.append(_error("field_id_missing", "field entry has no field_id/path"))
            continue
        if field_id in field_ids:
            errors.append(_error("duplicate_field", f"duplicate field {field_id}", field_id=field_id))
        field_ids.append(field_id)
        field_info_by_id[field_id] = info
        declared = str(info.get("category", "")).strip().upper()
        if str(info.get("field_kind", "")).strip() == "group" or info.get("derived_coordinate"):
            # Registered logical groups are defined by the C group layer; a
            # derived routing coordinate (exposure domain / OCA semantic group)
            # has no single GDC source.  Both still go through the node R/V
            # support checks below; only the table category lookup is skipped.
            category = declared
        else:
            match = next((authority[key] for key in _classification_candidates(field_id, info) if key in authority), None)
            if match is None and field_id in _AUXILIARY_FIELDS and declared == "M":
                match = "M"
                if not info.get("source") or not info.get("derivation"):
                    errors.append(_error("auxiliary_provenance", f"auxiliary field requires source and derivation metadata: {field_id}", field_id=field_id))
            if match is None:
                errors.append(_error("field_unclassified", f"field is absent from authoritative classification: {field_id}", field_id=field_id))
            elif declared and declared != match:
                errors.append(_error("category_mismatch", f"declared category for {field_id} disagrees with authoritative table", field_id=field_id, declared=declared, authoritative=match))
            category = match or declared
        if category not in _CATEGORIES:
            errors.append(_error("invalid_category", f"invalid category for {field_id}: {category!r}", field_id=field_id))
        if category == "O" and not allow_outcome_fields:
            errors.append(_error("outcome_field_input", f"O-category field cannot enter field graph: {field_id}", field_id=field_id))
        categories[field_id] = category

    provenance = data.get("provenance") if isinstance(data.get("provenance"), dict) else {}
    if provenance.get("field_pool_source") == "accepted_inventory":
        pool = str(provenance.get("inventory_pool", ""))
        expected_fields = provenance.get("inventory_fields")
        if not isinstance(expected_fields, list) or [str(value) for value in expected_fields] != field_ids:
            errors.append(_error(
                "inventory_field_mismatch",
                "snapshot fields must exactly follow the accepted inventory pool and order",
                inventory_pool=pool,
                expected=expected_fields if isinstance(expected_fields, list) else None,
            ))
        dataset = str(data.get("dataset", ""))
        text = "\n".join(f"{dataset}\t{field}" for field in field_ids) + ("\n" if field_ids else "")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != provenance.get("inventory_dataset_order_sha256"):
            errors.append(_error("inventory_order_hash", "snapshot field order hash disagrees with accepted inventory"))
        if not provenance.get("inventory_dir"):
            errors.append(_error("inventory_dir_missing", "accepted-inventory snapshot lacks inventory_dir provenance"))
        allowed_categories = {"D", "P"} if pool == "formal" else {"D", "P", "M"} if pool == "research" else set()
        if not allowed_categories:
            errors.append(_error("inventory_pool_invalid", f"unknown inventory pool: {pool!r}"))
        for field_id in field_ids:
            info = field_info_by_id.get(field_id, {})
            if info.get("role") and info.get("role") != "field":
                errors.append(_error("inventory_role", f"non-field inventory role in snapshot: {field_id}", field_id=field_id, role=info.get("role")))
            if categories.get(field_id) not in allowed_categories:
                errors.append(_error("inventory_category", f"category not allowed in {pool} snapshot: {field_id}", field_id=field_id, category=categories.get(field_id)))
            if pool == "formal" and info.get("in_formal_dp_pool") is False:
                errors.append(_error("formal_pool_flag", f"field is not marked formal in inventory: {field_id}", field_id=field_id))

    nodes = _node_map(data.get("nodes"))
    for field_id in field_ids:
        if str(field_info_by_id.get(field_id, {}).get("field_kind", "")) == "group":
            continue
        if field_id not in nodes:
            errors.append(_error("node_missing", f"no R/V node snapshot for {field_id}", field_id=field_id))
            continue
        node = nodes[field_id]
        r_values = node.get("R")
        v_values = node.get("V")
        if not isinstance(r_values, dict):
            errors.append(_error("r_missing", f"R for {field_id} must be a patient mapping", field_id=field_id))
            continue
        r_ids = {str(pid) for pid in r_values}
        if r_ids != patient_set:
            errors.append(_error("r_support_mismatch", f"R for {field_id} must contain every patient", field_id=field_id, missing=sorted(patient_set-r_ids), extra=sorted(r_ids-patient_set)))
        if not isinstance(v_values, dict):
            errors.append(_error("v_missing", f"V for {field_id} must be a mapping (possibly empty)", field_id=field_id))
            continue
        v_ids = {str(pid) for pid in v_values}
        if not v_ids <= patient_set:
            errors.append(_error("v_extra_patients", f"V for {field_id} contains unknown patients", field_id=field_id, extra=sorted(v_ids-patient_set)))
        observed_ids = {str(pid) for pid, state in r_values.items() if is_observed_state(state)}
        unavailable = node.get("V_unavailable") or {}
        if not isinstance(unavailable, dict):
            errors.append(_error("v_unavailable_schema", f"V_unavailable for {field_id} must be a mapping", field_id=field_id))
            unavailable = {}
        unavailable_ids = {str(pid) for pid in unavailable}
        field_info = field_info_by_id.get(field_id, {})
        if unavailable and not (
                str(field_info.get("field_kind", "")) == "group_column"
                and str(field_info.get("value_type", "")) == "numeric"):
            errors.append(_error(
                "v_unavailable_scope",
                f"V_unavailable is only allowed on numeric semantic group columns: {field_id}",
                field_id=field_id,
            ))
        if not unavailable_ids <= observed_ids:
            errors.append(_error("v_unavailable_extra", f"V_unavailable for {field_id} is not a subset of observed R", field_id=field_id))
        if unavailable_ids & v_ids:
            errors.append(_error("v_unavailable_overlap", f"V and V_unavailable overlap for {field_id}", field_id=field_id))
        if observed_ids != v_ids | unavailable_ids:
            errors.append(_error(
                "rv_gate_mismatch",
                f"V support must equal observed R support for {field_id}; no values are inferred",
                field_id=field_id,
                observed_without_value=sorted(observed_ids-v_ids-unavailable_ids),
                value_without_observed=sorted(v_ids-observed_ids),
            ))
        unavailable_values = node.get("V_unavailable_values") or {}
        if unavailable and not isinstance(unavailable_values, dict):
            errors.append(_error("v_unavailable_values_schema",
                                 f"V_unavailable_values for {field_id} must be a mapping",
                                 field_id=field_id))
            unavailable_values = {}
        if unavailable and set(str(pid) for pid in unavailable_values) != unavailable_ids:
            errors.append(_error("v_unavailable_values_keys",
                                 f"V_unavailable_values keys must match V_unavailable for {field_id}",
                                 field_id=field_id))
        for pid, reason in unavailable.items():
            if str(reason) != "numeric_conflict":
                errors.append(_error("v_unavailable_reason", f"unknown V_unavailable reason for {field_id}:{pid}", field_id=field_id, reason=reason))
            values = unavailable_values.get(pid)
            if not isinstance(values, (list, tuple)) or len(values) < 2:
                errors.append(_error("v_unavailable_evidence",
                                     f"V_unavailable for {field_id}:{pid} lacks at least two source values",
                                     field_id=field_id, patient_id=pid))
                continue
            numbers = []
            for value in values:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    number = None
                if number is None or not math.isfinite(number):
                    errors.append(_error("v_unavailable_evidence",
                                         f"V_unavailable for {field_id}:{pid} has a non-finite value",
                                         field_id=field_id, patient_id=pid, value=value))
                    break
                numbers.append(number)
            if len(numbers) == len(values) and len(set(numbers)) < 2:
                errors.append(_error("v_unavailable_evidence",
                                     f"V_unavailable for {field_id}:{pid} values are not distinct",
                                     field_id=field_id, patient_id=pid))

    folds = data.get("folds")
    if not isinstance(folds, list) or not folds:
        errors.append(_error("folds_missing", "folds must be a non-empty list"))
    else:
        if len(folds) != 5:
            errors.append(_error("fold_count", f"exactly five outer folds are required, got {len(folds)}"))
        test_occurrences: Counter[str] = Counter()
        for index, fold in enumerate(folds):
            if not isinstance(fold, dict) or not isinstance(fold.get("train"), list) or not isinstance(fold.get("test"), list):
                errors.append(_error("fold_schema", f"fold {index} needs train/test lists", fold=index))
                continue
            train_list = [str(x) for x in fold["train"]]
            test_list = [str(x) for x in fold["test"]]
            train, test = set(train_list), set(test_list)
            duplicate_train = sorted(pid for pid, count in Counter(train_list).items() if count > 1)
            duplicate_fold_test = sorted(pid for pid, count in Counter(test_list).items() if count > 1)
            if duplicate_train or duplicate_fold_test:
                errors.append(_error("fold_duplicate_ids", f"fold {index} contains duplicate IDs", fold=index, train=duplicate_train, test=duplicate_fold_test))
            if not train or not test:
                errors.append(_error("fold_empty", f"fold {index} train/test must both be non-empty", fold=index))
            test_occurrences.update(test)
            if train & test:
                errors.append(_error("fold_overlap", f"fold {index} train/test overlap", fold=index, overlap=sorted(train&test)))
            if train | test != patient_set:
                errors.append(_error("fold_support_mismatch", f"fold {index} train/test do not cover patients exactly", fold=index, missing=sorted(patient_set-(train|test)), extra=sorted((train|test)-patient_set)))
        missing_test = sorted(patient_set - set(test_occurrences))
        duplicate_test = sorted(pid for pid, count in test_occurrences.items() if count != 1)
        extra_test = sorted(set(test_occurrences) - patient_set)
        if missing_test or duplicate_test or extra_test:
            errors.append(_error("test_coverage", "outer test folds must cover each patient exactly once", missing=missing_test, duplicate_or_extra=duplicate_test + extra_test))

    digest_payload = {
        "dataset": data.get("dataset"), "patients": patients, "labels": labels,
        "fields": field_ids, "categories": categories, "nodes": data.get("nodes"),
        "folds": folds, "provenance": data.get("provenance", {}),
    }
    digest = hashlib.sha256(json.dumps(digest_payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "dataset": data.get("dataset"),
        "counts": {"patients": len(patients), "fields": len(field_ids), "folds": len(folds) if isinstance(folds, list) else 0},
        "categories": categories,
        "patient_fingerprint": digest,
        "snapshot_fingerprint": digest,
    }


def require_preflight(data: dict[str, Any], classification_path: str | Path | None = None) -> dict[str, Any]:
    """Validate and return the report, raising with all errors on failure."""

    report = preflight(data, classification_path)
    if not report["ok"]:
        details = "; ".join(item["message"] for item in report["errors"])
        raise ValueError(f"field graph preflight failed: {details}")
    return report


def _read_split_folds(split_root: Path, study: str) -> list[dict[str, Any]]:
    folds = []
    for index in range(5):
        path = split_root / study / f"splits_{index}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing outer split: {path}")
        train, test = [], []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("train"):
                    train.append(str(row["train"]).strip())
                if row.get("test"):
                    test.append(str(row["test"]).strip())
        folds.append({"fold": index, "train": sorted(train), "test": sorted(test)})
    return folds


def _inventory_pool_rows(inventory_dir: str | Path, dataset: str, pool: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Read the accepted inventory pool; never fall back to the old bank."""
    if pool not in {"formal", "research"}:
        raise ValueError(f"unknown snapshot pool {pool!r}; expected formal or research")
    inv = Path(inventory_dir)
    csv_name = "formal_dp_pool.csv" if pool == "formal" else "research_pool.csv"
    pool_key = "formal_dp" if pool == "formal" else "research"
    pool_path = inv / csv_name
    registry_path = inv / "field_registry.csv"
    fingerprints_path = inv / "fingerprints.json"
    for path in (pool_path, registry_path, fingerprints_path):
        if not path.is_file():
            raise FileNotFoundError(f"accepted inventory file missing: {path}")
    with pool_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            {key: str(value).strip() for key, value in raw.items()}
            for raw in csv.DictReader(handle)
            if str(raw.get("dataset", "")).strip() == dataset
        ]
    if not rows:
        raise ValueError(f"inventory pool {pool} has no rows for {dataset}: {pool_path}")
    field_paths = [row.get("field_path", "") for row in rows]
    if any(not field for field in field_paths):
        raise ValueError(f"inventory pool {pool} has empty field_path rows for {dataset}")
    if len(set(field_paths)) != len(field_paths):
        raise ValueError(f"inventory pool {pool} has duplicate fields for {dataset}")
    allowed = {"D", "P"} if pool == "formal" else {"D", "P", "M"}
    for row in rows:
        if row.get("role") != "field":
            raise ValueError(f"{dataset}:{row.get('field_path')}: inventory role {row.get('role')!r} cannot enter a snapshot")
        if row.get("category") not in allowed:
            raise ValueError(f"{dataset}:{row.get('field_path')}: category {row.get('category')!r} is not allowed in the {pool} pool")
        if row.get("in_research_pool", "").lower() != "true":
            raise ValueError(f"{dataset}:{row.get('field_path')}: row is not marked in_research_pool")
        if pool == "formal" and row.get("in_formal_dp_pool", "").lower() != "true":
            raise ValueError(f"{dataset}:{row.get('field_path')}: row is not marked in_formal_dp_pool")

    with fingerprints_path.open("r", encoding="utf-8-sig") as handle:
        fingerprints = json.load(handle)
    pool_fp = (fingerprints.get("pools") or {}).get(pool_key) or {}
    stored_fields = pool_fp.get("fields")
    if not isinstance(stored_fields, list):
        raise ValueError(f"inventory fingerprints lack pools.{pool_key}.fields")
    expected = [value for value in stored_fields if str(value).split("\t", 1)[0] == dataset]
    actual = [f"{dataset}\t{field}" for field in field_paths]
    if expected != actual:
        raise ValueError(
            f"inventory {pool} field order/content disagrees with fingerprints for {dataset}: "
            f"expected {len(expected)} rows, got {len(actual)}"
        )
    full_text = "\n".join(str(value) for value in stored_fields) + ("\n" if stored_fields else "")
    observed_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    if observed_hash != pool_fp.get("order_sha256"):
        raise ValueError(f"inventory {pool} order hash mismatch: {pool_path}")
    dataset_text = "\n".join(actual) + "\n"
    metadata = {
        "inventory_dir": str(inv),
        "inventory_pool": pool,
        "inventory_pool_file": str(pool_path),
        "inventory_pool_sha256": _file_sha256(pool_path),
        "inventory_registry_sha256": _file_sha256(registry_path),
        "inventory_fingerprints_sha256": _file_sha256(fingerprints_path),
        "inventory_pool_order_sha256": pool_fp.get("order_sha256"),
        "inventory_dataset_order_sha256": hashlib.sha256(dataset_text.encode("utf-8")).hexdigest(),
        "inventory_policy_version": (fingerprints.get("pool_policy") or {}).get("version", ""),
        "inventory_fields": field_paths,
    }
    return rows, metadata


def build_project_snapshot(
    dataset: str,
    *,
    inventory_dir: str | Path,
    pool: str = "research",
    project_root: str | Path | None = None,
    fields: list[str] | None = None,
    classification_path: str | Path | None = None,
    landmark_time: int = 0,
) -> dict[str, Any]:
    """Build a snapshot from the accepted inventory pool.

    ``inventory_dir`` is mandatory: the old filtered bank index is never used
    to decide the field range.  ``pool=formal`` takes the accepted D/P rows and
    ``pool=research`` the accepted D/P/M rows from that inventory; counts come
    from the inventory provenance rather than historical 441/511 constants.
    Both use the same fixed split patient support; field availability never
    intersects the patient set.  Molecular source attributes are registered as
    context for the grouped fields and are not scalar inputs.
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    import sys
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    from common.datasets import canonical_dataset_name, get_dataset_clinic_files, get_dataset_project_ids, load_dataset_configs
    from common.fields import collapse_patient_values
    from common.patient_set import (
        display_to_study,
        endpoint_for_dataset,
        endpoint_label_path,
        endpoint_split_root,
    )
    from discovery.landmark import resolve_landmark
    from .inventory import DERIVED_TSS_FIELD, _landmark_raw_values, classify_raw_values
    from .molecular_groups import (
        GROUP_SPECS, PENDING_C_PATHS, SOURCE_PREFIX, build_patient_molecular_groups,
        group_registration,
    )
    from .pathology_group import GROUP as PATHOLOGY_GROUP, SPEC as PATHOLOGY_SPEC, build_patient_pathology_groups
    from .record_groups import ALL_SPECS as RECORD_GROUP_SPECS, build_patient_record_groups

    if int(landmark_time) != 0:
        raise ValueError("the accepted inventory was built for landmark_0; other landmark times are not supported")
    config_path = root / "datasets.json"
    configs = load_dataset_configs(str(config_path))
    canonical = canonical_dataset_name(dataset, configs)
    if canonical not in configs:
        raise ValueError(f"dataset not found in {config_path}: {dataset}")
    endpoint = endpoint_for_dataset(canonical)
    study = display_to_study(canonical)
    label_path = endpoint_label_path(canonical, endpoint, analyzer_dir=root / "Clinic_Analyzer")
    if not label_path.is_file():
        raise FileNotFoundError(f"{endpoint} label metadata missing: {label_path}")
    labels: dict[str, dict[str, Any]] = {}
    with label_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            pid = str(row.get("case_id", "")).strip()
            if not pid:
                raise ValueError(f"label row lacks case_id: {label_path}")
            if pid in labels:
                raise ValueError(f"duplicate label patient: {pid}")
            try:
                time = float(row.get("survival_months", "nan"))
                raw_censorship = float(row.get("censorship", "nan"))
                if raw_censorship not in (0, 1) or not math.isfinite(time) or time <= 0:
                    raise ValueError("invalid time or censorship")
                censorship = int(raw_censorship)
            except (TypeError, ValueError):
                raise ValueError(f"invalid OS label for {pid}: {row}")
            labels[pid] = {"time": time, "event": 1 - censorship if censorship in (0, 1) else censorship}
    label_ids = sorted(labels)
    raw_paths = [Path(path) for path in get_dataset_clinic_files(canonical, configs)]
    project_ids = {str(value) for value in get_dataset_project_ids(canonical, configs)}
    cases, seen_case_ids = [], set()
    duplicate_case_ids = []
    for raw_path in raw_paths:
        with raw_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list):
            raise ValueError(f"clinical JSON must be a list: {raw_path}")
        for case in payload:
            if not isinstance(case, dict):
                raise ValueError(f"clinical JSON contains non-object case: {raw_path}")
            pid = str(case.get("submitter_id", "")).strip()
            if not pid:
                raise ValueError(f"raw clinical case lacks submitter_id: {raw_path}")
            case_project = str(case.get("project", {}).get("project_id", "")).strip()
            if project_ids and case_project not in project_ids:
                continue
            if pid in seen_case_ids:
                duplicate_case_ids.append(pid)
                continue
            seen_case_ids.add(pid)
            cases.append(case)
    if duplicate_case_ids:
        raise ValueError(f"duplicate raw clinical submitter_id values: {sorted(set(duplicate_case_ids))[:20]}")
    case_by_id = {str(case.get("submitter_id", "")).strip(): case for case in cases if str(case.get("submitter_id", "")).strip()}
    split_root = endpoint_split_root(endpoint, root=root)
    folds = _read_split_folds(split_root, study)
    split_ids = sorted({pid for fold in folds for pid in fold["train"] + fold["test"]})
    # The declared split coverage is the study support.  Label-only patients
    # remain visible in provenance and are never silently added to the graph.
    patients = split_ids
    missing_labels = set(patients) - set(labels)
    if missing_labels:
        raise ValueError(f"split patients lack labels: {sorted(missing_labels)}")
    labels = {pid: labels[pid] for pid in patients}
    missing_case_ids = sorted(set(patients) - set(case_by_id))
    if missing_case_ids:
        raise ValueError(f"raw clinical cases missing for declared patient support ({len(missing_case_ids)}): {missing_case_ids[:20]}")
    inventory_rows, inventory_meta = _inventory_pool_rows(inventory_dir, canonical, pool)
    inventory_fields = [row["field_path"] for row in inventory_rows]
    registry_grouped = []
    registry_pending = []
    registry_group_rows = {}
    registry_path = Path(inventory_dir) / "field_registry.csv"
    if registry_path.is_file():
        with registry_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for raw in csv.DictReader(handle):
                if str(raw.get("dataset", "")).strip() != canonical:
                    continue
                use = str(raw.get("current_use", "")).strip()
                if use == "grouped_context":
                    registry_grouped.append(str(raw.get("field_path", "")))
                elif use == "legacy_content_pending":
                    registry_pending.append(str(raw.get("field_path", "")))
                path = str(raw.get("field_path", ""))
                if path in GROUP_SPECS or path == PATHOLOGY_GROUP or path in RECORD_GROUP_SPECS:
                    registry_group_rows[path] = raw
    if fields is not None and list(fields) != inventory_fields:
        raise ValueError("explicit fields disagree with accepted inventory; snapshot field range must follow the accepted list")
    authority = authoritative_categories(classification_path)
    field_rows: dict[str, dict[str, Any]] = {}
    for row in inventory_rows:
        field_id = row["field_path"]
        category = str(row.get("category", "")).upper()
        if field_id in GROUP_SPECS or field_id == PATHOLOGY_GROUP or field_id in RECORD_GROUP_SPECS:
            field_rows[field_id] = {
                "category": category,
                "role": row.get("role", "field"),
                "current_use": row.get("current_use", "formal_model+research_graph"),
                "alias_of": "",
                "support_flag": row.get("support_flag", ""),
                "in_formal_dp_pool": row.get("in_formal_dp_pool", "").lower() == "true",
                "inventory_pool": pool,
                "sources": "group_registration",
                "field_kind": "group",
                "group_registration": True,
            }
            continue
        authoritative = next(
            (authority[key] for key in _classification_candidates(field_id, {}) if key in authority), None
        )
        if authoritative is None and field_id in _AUXILIARY_FIELDS:
            authoritative = "M"
        if authoritative is None:
            raise ValueError(f"inventory field absent from authoritative classification: {field_id}")
        if authoritative != category:
            raise ValueError(f"inventory category disagrees with authoritative table for {field_id}: {category} vs {authoritative}")
        info = {
            "category": category,
            "role": row.get("role", ""),
            "current_use": row.get("current_use", ""),
            "alias_of": row.get("alias_of", ""),
            "support_flag": row.get("support_flag", ""),
            "in_formal_dp_pool": row.get("in_formal_dp_pool", "").lower() == "true",
            "inventory_pool": pool,
            "sources": "accepted_inventory",
        }
        if field_id == DERIVED_TSS_FIELD:
            info.update(dict(_AUXILIARY_FIELDS[field_id]))
        field_rows[field_id] = info

    # G registration: molecular source attributes are context for the two
    # logical groups, never independent scalar model fields.
    grouped_source_fields = sorted(set(registry_grouped))
    pending_c = sorted(set(registry_pending))
    for field_id, info in field_rows.items():
        if field_id in GROUP_SPECS:
            info["encoding_scope"] = "group"
            info["grouped_into"] = field_id
        elif field_id in pending_c:
            info["encoding_scope"] = "pending_C"
            info["pending_reason"] = "explicit path-level unresolved C definition; not a scalar formal input"

    registered_groups = group_registration()
    registered_groups[PATHOLOGY_GROUP] = dict(PATHOLOGY_SPEC)
    for group, spec in RECORD_GROUP_SPECS.items():
        registered_groups[group] = dict(spec)
    for group, spec in registered_groups.items():
        raw = registry_group_rows.get(group) or {}
        spec["in_formal_dp_pool"] = str(raw.get("in_formal_dp_pool", "")).lower() == "true"
        spec["in_research_pool"] = str(raw.get("in_research_pool", "")).lower() == "true"
        spec["support_flag"] = raw.get("support_flag", "not_estimable")
        spec["current_use"] = raw.get("current_use", "registered_not_estimable")

    landmarks = {
        pid: resolve_landmark(case_by_id[pid], True, landmark_time=0, dataset_name=canonical)
        for pid in patients
    }
    object_rows = {}
    unknown_object_rows = []
    for pid in patients:
        grouped_rows, unknown = build_patient_molecular_groups(
            case_by_id[pid], landmarks[pid], pid, canonical
        )
        grouped_rows.extend(build_patient_pathology_groups(
            case_by_id[pid], landmarks[pid], pid, canonical
        ))
        grouped_rows.extend(build_patient_record_groups(
            case_by_id[pid], landmarks[pid], pid, canonical
        ))
        object_rows[pid] = grouped_rows
        unknown_object_rows.extend(unknown)
    nodes: dict[str, dict[str, dict[str, Any]]] = {}
    for field_id in field_rows:
        if field_rows[field_id].get("field_kind") == "group":
            continue
        r_values: dict[str, str] = {}
        v_values: dict[str, Any] = {}
        r_composition: dict[str, str] = {}
        for pid in patients:
            if field_id == DERIVED_TSS_FIELD:
                parts = str(pid).split("-")
                if len(parts) == 3 and parts[0] == "TCGA" and len(parts[1]) == 2:
                    r_values[pid] = "observed"
                    v_values[pid] = parts[1]
                else:
                    raise ValueError(f"invalid TCGA barcode for TSS: {pid}")
                continue
            classified = classify_raw_values(
                _landmark_raw_values(case_by_id[pid], field_id, landmarks[pid], 0)
            )
            if classified["state"] == "observed":
                r_values[pid] = "observed"
                collapsed = collapse_patient_values(classified["valid_values"])
                if collapsed is None:
                    raise ValueError(f"observed R without a usable value for {field_id}:{pid}")
                v_values[pid] = collapsed
                if classified["mixed_real_placeholder"]:
                    r_composition[pid] = "|".join(classified["composition_tokens"])
            else:
                r_values[pid] = r_state_token(classified)
        node = {"R": r_values, "V": v_values}
        if r_composition:
            node["R_composition"] = r_composition
        nodes[field_id] = node

    provenance = {
        "endpoint": endpoint,
        "field_pool_source": "accepted_inventory",
        "inventory_dir": inventory_meta["inventory_dir"],
        "inventory_pool": pool,
        "inventory_policy_version": inventory_meta["inventory_policy_version"],
        "inventory_pool_file": inventory_meta["inventory_pool_file"],
        "inventory_pool_sha256": inventory_meta["inventory_pool_sha256"],
        "inventory_registry_sha256": inventory_meta["inventory_registry_sha256"],
        "inventory_fingerprints_sha256": inventory_meta["inventory_fingerprints_sha256"],
        "inventory_pool_order_sha256": inventory_meta["inventory_pool_order_sha256"],
        "inventory_dataset_order_sha256": inventory_meta["inventory_dataset_order_sha256"],
        "inventory_fields": inventory_fields,
        "grouped_source_fields": sorted(grouped_source_fields),
        "registered_group_fields": sorted(registered_groups),
        "pending_C_fields": sorted(pending_c),
        "classification_path": str(Path(classification_path) if classification_path else DEFAULT_CLASSIFICATION_PATH),
        "classification_sha256": _file_sha256(classification_path or DEFAULT_CLASSIFICATION_PATH),
        "label_path": str(label_path),
        "label_sha256": _file_sha256(label_path),
        "landmark_time": 0,
        "case_ids": sorted(case_by_id),
        "label_minus_cases": sorted(set(patients) - set(case_by_id)),
        "cases_minus_labels": sorted(set(case_by_id) - set(patients)),
        "label_minus_splits": sorted(set(label_ids) - set(split_ids)),
        "splits_minus_labels": sorted(set(split_ids) - set(label_ids)),
        "source_fingerprints": {
            "classification_csv": _file_sha256(classification_path or DEFAULT_CLASSIFICATION_PATH),
            "label_csv": _file_sha256(label_path),
            "raw_json": {str(path): _file_sha256(path) for path in raw_paths},
            "split_csv": {str(split_root / study / f"splits_{index}.csv"): _file_sha256(split_root / study / f"splits_{index}.csv") for index in range(5)},
        },
    }
    return {
        "schema": "field_graph.snapshot.v2",
        "dataset": canonical,
        "pool": pool,
        "patients": patients,
        "labels": labels,
        "fields": field_rows,
        "nodes": nodes,
        "groups": registered_groups,
        "object_rows": object_rows,
        "unknown_object_rows": unknown_object_rows,
        "pending_C_fields": sorted(pending_c),
        "folds": folds,
        "provenance": provenance,
    }


__all__ = [
    "DEFAULT_CLASSIFICATION_PATH",
    "authoritative_categories",
    "build_project_snapshot",
    "is_observed_state",
    "load",
    "load_snapshot",
    "preflight",
    "require_preflight",
]
