"""Formal grouped molecular fields for the main pipeline.

Two logical groups (``molecular_marker`` and ``molecular_lab``) keep the
original molecular-test attributes inside one record, encode each component
separately and expose object rows per patient.  This module does not invent
clinical rules: it consumes the existing D/E landmark gate and the user's
record fallback rules.  The old atomic molecular scalar paths remain inventory
context, but are never encoded as independent model fields.
"""
from __future__ import annotations

import collections
import json
import re
from typing import Any, Mapping, Sequence

from common.missingness import classify_raw_value
from common.types import to_numeric
from discovery.landmark import passing_family_objects

GROUP_SPECS: dict[str, dict[str, Any]] = {
    "molecular_marker": {
        "category": "D",
        "role": "field",
        "current_use": "formal_model+research_graph",
        "in_formal_dp_pool": True,
        "in_research_pool": True,
        "components": [
            "object_type", "gene_symbol", "site_or_fusion", "antigen",
            "method", "result", "value", "unit",
        ],
        "source_fields": [
            "follow_ups[].molecular_tests[]", "gene_symbol", "aa_change",
            "second_gene_symbol", "antigen", "molecular_analysis_method",
            "test_result", "test_value", "test_units",
        ],
        "context_categories": {"gene_symbol": "P", "site_or_fusion": "P",
                               "antigen": "P", "method": "P", "unit": "M"},
    },
    "molecular_lab": {
        "category": "D",
        "role": "field",
        "current_use": "formal_model+research_graph",
        "in_formal_dp_pool": True,
        "in_research_pool": True,
        "components": [
            "laboratory_test", "method", "result", "value", "unit",
        ],
        "source_fields": [
            "follow_ups[].molecular_tests[]", "laboratory_test",
            "molecular_analysis_method", "test_result", "test_value",
            "test_units",
        ],
        "context_categories": {"laboratory_test": "P", "method": "P", "unit": "M"},
    },
}
MARKER_BRANCHES = frozenset({"gene", "fusion", "antigen"})
SOURCE_PREFIX = "follow_ups[].molecular_tests[]"
R_STATES = ("observed", "placeholder", "missing")
CAT_COMPONENTS = frozenset({
    "object_type", "gene_symbol", "site_or_fusion", "antigen",
    "laboratory_test", "method", "result", "unit",
})
# Explicit, path-level unresolved C items only.  Pathology is now represented
# by per-detail object rows (not the old earliest-detail selection), and its
# site/method readout is implemented; neither is pending.  The remaining items
# are the imaging finding sub-structure (A/B not adjudicated).
PENDING_C_PATHS = frozenset({
    # imaging finding sub-structure remains explicitly pending (follow-up A/B)
    "follow_ups[].imaging_findings",
    "follow_ups[].imaging_result",
    "follow_ups[].imaging_type",
})


def _valid(v) -> bool:
    return classify_raw_value(v) == "valid"


def _sentinel(v) -> bool:
    return classify_raw_value(v) == "sentinel"


def _record_order(record: Mapping[str, Any]) -> int:
    # Prefer the source submitter id (e.g. ..._molecular_test26); UUIDs do not
    # encode record order and must not drive the same-batch fallback.
    for key in ("submitter_id", "record_id", "molecular_test_id"):
        match = re.search(r"(\d+)$", str(record.get(key) or ""))
        if match:
            return int(match.group(1))
        if record.get(key):
            return 1
    return 1


def _object_identity(rec: Mapping[str, Any]) -> tuple[str, str, list[str]]:
    gene = str(rec.get("gene_symbol") or "").strip() if _valid(rec.get("gene_symbol")) else ""
    second = str(rec.get("second_gene_symbol") or "").strip() if _valid(rec.get("second_gene_symbol")) else ""
    aa = str(rec.get("aa_change") or "").strip() if _valid(rec.get("aa_change")) else ""
    antigen = str(rec.get("antigen") or "").strip() if _valid(rec.get("antigen")) else ""
    lab = str(rec.get("laboratory_test") or "").strip() if _valid(rec.get("laboratory_test")) else ""
    targets = []
    if gene:
        targets.append("gene")
    if antigen:
        targets.append("antigen")
    if lab:
        targets.append("lab")
    ambiguity = []
    if second and not gene:
        ambiguity.append("second_gene_without_gene")
    if aa and not gene:
        ambiguity.append("aa_without_gene")
    if len(targets) > 1:
        ambiguity.append("multi_target:" + "+".join(targets))
    if gene:
        if second:
            return "fusion", f"{gene}->{second}", ambiguity
        if aa:
            return "gene", f"{gene}@{aa}", ambiguity
        return "gene", gene, ambiguity
    if antigen:
        return "antigen", antigen, ambiguity
    if lab:
        return "lab", lab, ambiguity
    return "unknown", "", ambiguity


def _component_state(rec: Mapping[str, Any], branch: str, component: str) -> dict[str, Any]:
    if component == "object_type":
        return {"R": "observed", "V": branch}
    if component == "gene_symbol":
        v = rec.get("gene_symbol")
        return {"R": "observed", "V": str(v).strip()} if _valid(v) else {"R": "missing", "V": None}
    if component == "site_or_fusion":
        key = "second_gene_symbol" if branch == "fusion" else "aa_change"
        v = rec.get(key)
        return {"R": "observed", "V": str(v).strip(), "source": key} if _valid(v) else {"R": "missing", "V": None}
    if component == "antigen":
        v = rec.get("antigen")
        return {"R": "observed", "V": str(v).strip()} if _valid(v) else {"R": "missing", "V": None}
    if component == "laboratory_test":
        v = rec.get("laboratory_test")
        return {"R": "observed", "V": str(v).strip()} if _valid(v) else {"R": "missing", "V": None}
    if component in ("method", "result"):
        key = "molecular_analysis_method" if component == "method" else "test_result"
        v = rec.get(key)
        if _valid(v):
            return {"R": "observed", "V": str(v).strip()}
        if _sentinel(v):
            return {"R": "placeholder", "V": None, "placeholder_token": str(v).strip()}
        return {"R": "missing", "V": None}
    if component == "value":
        v = rec.get("test_value")
        if _valid(v):
            number = to_numeric(v)
            if number is None:
                return {"R": "observed", "V": None, "nonnumeric": str(v).strip()}
            return {"R": "observed", "V": float(number), "raw": str(v).strip()}
        if _sentinel(v):
            return {"R": "placeholder", "V": None, "placeholder_token": str(v).strip()}
        return {"R": "missing", "V": None}
    if component == "unit":
        u = rec.get("test_units")
        if _valid(u):
            return {"R": "observed", "V": str(u).strip(), "source_unit_state": "observed"}
        if _sentinel(u):
            return {"R": "placeholder", "V": "not report", "source_unit_state": "placeholder",
                    "source_raw": str(u).strip()}
        return {"R": "placeholder", "V": "not report", "source_unit_state": "missing", "source_raw": None}
    raise ValueError(f"unknown molecular component: {component}")


def _group_rows(records: Sequence[Mapping[str, Any]], patient: str, dataset: str,
                follow_paths: Mapping[int, tuple[int, int]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    unknown: list[dict[str, Any]] = []
    for rec in records:
        branch, key, ambiguity = _object_identity(rec)
        if branch == "unknown":
            unknown.append({
                "dataset": dataset, "patient": patient, "record_id": rec.get("submitter_id") or rec.get("molecular_test_id"),
                "molecular_test_id": rec.get("molecular_test_id"),
                "timepoint_category": rec.get("timepoint_category"),
                "days_to_test": rec.get("days_to_test"),
                "gene_symbol": rec.get("gene_symbol"),
                "second_gene_symbol": rec.get("second_gene_symbol"),
                "aa_change": rec.get("aa_change"),
                "antigen": rec.get("antigen"),
                "laboratory_test": rec.get("laboratory_test"),
                "test_result": rec.get("test_result"),
                "test_value": rec.get("test_value"),
                "test_units": rec.get("test_units"),
                "molecular_analysis_method": rec.get("molecular_analysis_method"),
                "variant_type": rec.get("variant_type"),
                "chromosome": rec.get("chromosome"),
            })
            continue
        group = "molecular_marker" if branch in MARKER_BRANCHES else "molecular_lab"
        grouped[(group, branch, key)].append(rec)
    rows: list[dict[str, Any]] = []
    for (group, branch, key), recs in sorted(grouped.items()):
        methods = {str(r.get("molecular_analysis_method")).strip() for r in recs
                   if _valid(r.get("molecular_analysis_method"))}
        units = {str(r.get("test_units")).strip() for r in recs if _valid(r.get("test_units"))}
        comparable_days = [r.get("days_to_test") for r in recs]
        if len(recs) > 1 and len(methods) > 1:
            selected_ids = {r.get("submitter_id") or r.get("molecular_test_id") for r in recs}
            rule = "method_layer_keep"
        elif len(recs) > 1 and len(units) <= 1 and all(day is not None for day in comparable_days):
            max_day = max(float(day) for day in comparable_days)
            top = [r for r in recs if r.get("days_to_test") is not None and float(r.get("days_to_test")) == max_day]
            if len(top) == 1:
                selected_ids = {top[0].get("submitter_id") or top[0].get("molecular_test_id")}
                rule = "nearest_comparable_day"
            else:
                chosen = min(top, key=_record_order)
                selected_ids = {chosen.get("submitter_id") or chosen.get("molecular_test_id")}
                rule = "same_day_earliest_fallback"
        elif len(recs) > 1:
            chosen = min(recs, key=_record_order)
            selected_ids = {chosen.get("submitter_id") or chosen.get("molecular_test_id")}
            rule = "earliest_fallback_same_batch"
        else:
            selected_ids = {recs[0].get("submitter_id") or recs[0].get("molecular_test_id")}
            rule = "single"
        for rec in recs:
            rid = rec.get("submitter_id") or rec.get("molecular_test_id")
            fi, mi = follow_paths.get(id(rec), (-1, -1))
            components = {component: _component_state(rec, branch, component)
                          for component in GROUP_SPECS[group]["components"]}
            rows.append({
                "group": group,
                "dataset": dataset,
                "patient": patient,
                "branch": branch,
                "object_key": key,
                "record_id": rid,
                "molecular_test_id": rec.get("molecular_test_id"),
                "follow_up_index": fi,
                "molecular_index": mi,
                "timepoint_category": rec.get("timepoint_category"),
                "days_to_test": rec.get("days_to_test"),
                "components": components,
                "selected": 1 if rid in selected_ids else 0,
                "selection_rule": rule,
                "group_true_conflict": False,
                "group_method_variation": len(methods) > 1,
                "source": {k: rec.get(k) for k in (
                    "gene_symbol", "second_gene_symbol", "aa_change", "antigen",
                    "laboratory_test", "test_result", "test_value", "test_units",
                    "molecular_analysis_method", "biospecimen_type", "chromosome",
                    "variant_type", "chromosomal_translocation",
                )},
            })
    return rows, unknown


def build_patient_molecular_groups(case: Mapping[str, Any], landmark: Mapping[str, Any],
                                   patient: str, dataset: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build grouped object rows for one patient from the current D gate."""
    family, remainder, objects = passing_family_objects(
        "follow_ups[].molecular_tests[].test_result", landmark
    )
    if family != "follow_ups_molecular_tests":
        raise ValueError(f"unexpected molecular family: {family!r}")
    follow_paths = {}
    for fi, follow in enumerate(case.get("follow_ups") or []):
        for mi, rec in enumerate(follow.get("molecular_tests") or []):
            if isinstance(rec, dict):
                follow_paths[id(rec)] = (fi, mi)
    return _group_rows([o for o in objects if isinstance(o, dict)], patient, dataset, follow_paths)


def group_registration() -> dict[str, dict[str, Any]]:
    """Registered logical fields for G/pool/field views."""
    return {name: {
        **spec,
        "logical_field": True,
        "components": list(spec["components"]),
        "source_fields": list(spec["source_fields"]),
        "context_categories": dict(spec.get("context_categories") or {}),
    } for name, spec in GROUP_SPECS.items()}


def pending_c_fields() -> list[str]:
    return sorted(PENDING_C_PATHS)


def _component_value(row: Mapping[str, Any], component: str) -> Mapping[str, Any]:
    return row["components"][component]


def _numeric_project_key(row: Mapping[str, Any], group: str) -> str:
    """Semantic context key for numeric scaling (together with the unit).

    Molecular groups scale within the measured object / laboratory test;
    pathology measurements within the measurement type; treatment within the
    treatment type; other object families within their stable group/branch or
    object key.  The unit component is added separately by the encoder.
    """
    components = row.get("components") or {}
    if group == "molecular_marker":
        return str(row.get("object_key") or "")
    if group == "molecular_lab":
        return str((row.get("source") or {}).get("laboratory_test") or row.get("object_key") or "")
    if group == "pathology_detail":
        value = (components.get("measurement_type") or {}).get("V")
        return str(value or "unknown")
    if group == "treatment_event":
        value = (components.get("treatment_type") or {}).get("V")
        if value is None:
            value = row.get("treatment_type")
        return str(value or "unknown")
    if group == "oca_record":
        value = (components.get("semantic_group") or {}).get("V")
        return str(value or row.get("branch") or "unknown")
    if group == "family_pedigree":
        value = (components.get("relationship_type") or {}).get("V")
        return str(value or "unknown")
    if group == "family_summary":
        value = (components.get("relationship_primary_diagnosis") or {}).get("V")
        return str(value or "unknown")
    return str(row.get("branch") or row.get("object_key") or "unknown")


def fit_group_encoding(snapshot: Mapping[str, Any], train_ids: Sequence[str], group: str,
                       *, rare_threshold: int = 1, spec_override: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fit one grouped-field component encoder on training selected rows.

    Returns a self-contained asset: layout, component vocab/statistics,
    object-row matrix Z, shared R block view, selected mask and patient ranges.
    No row is dropped; patients with no object keep an empty range.
    """
    import numpy as np

    if spec_override is None and group not in GROUP_SPECS:
        raise ValueError(f"unknown molecular group: {group}")
    spec = dict(spec_override or GROUP_SPECS[group])
    patients = [str(pid) for pid in snapshot.get("patients", [])]
    train = [str(pid) for pid in train_ids]
    unknown = sorted(set(train) - set(patients))
    if unknown:
        raise ValueError(f"group training patients absent from snapshot: {unknown[:20]}")
    rows = [row for pid in patients for row in (snapshot.get("object_rows") or {}).get(pid, [])
            if row.get("group") == group]
    train_rows = [row for row in rows if str(row.get("patient")) in set(train) and row.get("selected") == 1]
    components = list(spec["components"])
    component_types = dict(spec.get("component_types") or {})
    unit_component = str(spec.get("unit_component") or "unit")
    layout = []
    offset = 0
    vocab: dict[str, list[str]] = {}
    contexts: dict[tuple[str, str, str], dict[str, Any]] = {}
    for component in components:
        if component_types.get(component, "categorical" if component in CAT_COMPONENTS else "numeric") != "numeric":
            categories = sorted({
                str(_component_value(row, component)["V"])
                for row in train_rows
                if _component_value(row, component)["R"] == "observed"
                and _component_value(row, component)["V"] is not None
            })
            vocab[component] = categories
            width = len(categories)
            v_type = "unordered"
        else:
            width = 1
            v_type = "numeric"
            grouped: dict[tuple[str, str, str], list[float]] = collections.defaultdict(list)
            for row in train_rows:
                value = _component_value(row, component)
                if value["R"] != "observed" or not isinstance(value["V"], (int, float)):
                    continue
                project = _numeric_project_key(row, group)
                unit = (str(_component_value(row, unit_component)["V"])
                        if unit_component in components else "__no_unit__")
                grouped[(component, str(project), unit)].append(float(value["V"]))
            for context, values in grouped.items():
                arr = np.asarray(values, dtype=float)
                contexts[context] = {
                    "n": len(values),
                    "mean": float(arr.mean()),
                    "std": float(arr.std()),
                }
        layout.append({
            "group": group, "component": component, "v_type": v_type,
            "v_width": int(width), "offset_r": offset,
            "offset_v": offset + 3, "offset_gate": offset + 3 + int(width),
            "block_width": 3 + int(width) + (1 if width > 0 else 0),
            "categories": list(vocab.get(component, [])),
        })
        offset += 3 + int(width) + (1 if width > 0 else 0)

    width = offset
    Z = np.zeros((len(rows), width), dtype=np.float32)
    R = np.zeros((len(rows), width), dtype=np.float32)
    selected_mask = np.zeros(len(rows), dtype=np.uint8)
    row_patient = []
    row_record = []
    row_meta = []
    unseen = collections.Counter()
    no_vocab = collections.Counter()
    numeric_unsupported = collections.Counter()
    missing_gate = collections.Counter()
    for row_index, row in enumerate(rows):
        row_patient.append(str(row["patient"]))
        row_record.append(str(row.get("record_id", "")))
        selected_mask[row_index] = 1 if row.get("selected") == 1 else 0
        for block in layout:
            component = block["component"]
            value = _component_value(row, component)
            state = str(value["R"])
            state_index = R_STATES.index(state)
            Z[row_index, block["offset_r"] + state_index] = 1.0
            R[row_index, block["offset_r"] + state_index] = 1.0
            v_width = int(block["v_width"])
            if v_width == 0:
                if state == "observed" and value["V"] is not None:
                    no_vocab[component] += 1
                continue
            if block["v_type"] == "unordered":
                if state == "observed" and value["V"] is not None:
                    categories = block["categories"]
                    text = str(value["V"])
                    if text in categories:
                        Z[row_index, block["offset_v"] + categories.index(text)] = 1.0
                        Z[row_index, block["offset_gate"]] = 1.0
                    else:
                        unseen[component] += 1
                        Z[row_index, block["offset_gate"]] = 1.0
                else:
                    if float(Z[row_index, block["offset_gate"]]) != 0.0:
                        missing_gate[component] += 1
            else:
                if state == "observed" and isinstance(value["V"], (int, float)):
                    project = _numeric_project_key(row, group)
                    unit = (str(_component_value(row, unit_component)["V"])
                            if unit_component in components else "__no_unit__")
                    stats = contexts.get((component, str(project), unit))
                    if stats is None:
                        numeric_unsupported[component] += 1
                    else:
                        scale = stats["std"] or 1.0
                        Z[row_index, block["offset_v"]] = (float(value["V"]) - stats["mean"]) / scale
                        Z[row_index, block["offset_gate"]] = 1.0
                else:
                    if float(Z[row_index, block["offset_gate"]]) != 0.0:
                        missing_gate[component] += 1
        row_meta.append({
            "row_index": row_index,
            "dataset": row.get("dataset"),
            "patient": row.get("patient"),
            "group": group,
            "branch": row.get("branch"),
            "object_key": row.get("object_key"),
            "record_id": row.get("record_id"),
            "selected": int(row.get("selected", 0)),
            "selection_rule": row.get("selection_rule"),
            "components": {component: dict(_component_value(row, component))
                           for component in components},
            "source": dict(row.get("source") or {}),
        })

    patient_ranges = {}
    for pid in patients:
        indices = [i for i, value in enumerate(row_patient) if value == pid]
        patient_ranges[pid] = {
            "start": min(indices) if indices else None,
            "end": max(indices) + 1 if indices else None,
            "n_rows": len(indices),
            "n_selected": sum(int(selected_mask[i]) for i in indices),
        }
    encoder = {
        "group": group,
        "components": components,
        "layout": layout,
        "categories": vocab,
        "numeric_contexts": {f"{k[0]}\t{k[1]}\t{k[2]}": v for k, v in contexts.items()},
        "rare_threshold": int(rare_threshold),
        "train_selected_ids": sorted({
            str(row["patient"]) for row in train_rows
        }),
        "n_train_selected_rows": len(train_rows),
        "selected_policy": "only selected==1 rows fit statistics; selected0 remains audit-only",
    }
    return {
        "encoder": encoder,
        "Z": Z,
        "R": R,
        "selected_mask": selected_mask,
        "row_patient": row_patient,
        "row_record": row_record,
        "patient_ranges": patient_ranges,
        "metadata": row_meta,
        "checks": {
            "n_rows": len(rows),
            "n_selected_rows": int(selected_mask.sum()),
            "n_unseen_test_values": sum(unseen.values()),
            "n_no_train_vocab_values": sum(no_vocab.values()),
            "n_numeric_unsupported": sum(numeric_unsupported.values()),
            "n_missing_gate_violations": sum(missing_gate.values()),
            "unseen_by_component": dict(unseen),
            "no_train_vocab_by_component": dict(no_vocab),
            "numeric_unsupported_by_component": dict(numeric_unsupported),
        },
    }


def group_patient_variation(rows: Sequence[Mapping[str, Any]], split_patients: Sequence[str],
                            components: Sequence[str]) -> dict[str, Any]:
    """Patient-level R/V variation for one grouped field.

    Object cardinality alone is not patient variation: all patients carrying
    the same two-object set are still constant.  Missing vs observed is R
    variation and can make a constant-content group estimable.
    """
    patients = [str(pid) for pid in split_patients]
    by_patient: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    has_real = False
    for row in rows:
        by_patient[str(row["patient"])].append(row)
        for component in components:
            if row["components"][component].get("R") == "observed":
                has_real = True
    signatures = []
    for pid in patients:
        patient_rows = by_patient.get(pid, [])
        if not patient_rows:
            continue
        signature = []
        for row in patient_rows:
            signature.append(tuple(
                (component, row["components"][component].get("R"),
                 row["components"][component].get("V"))
                for component in components
            ))
        signatures.append(tuple(sorted(signature, key=str)))
    observed = sum(1 for pid in patients if by_patient.get(pid))
    missing = len(patients) - observed
    r_states = {state for state in ({"observed"} if observed else set()) | ({"missing"} if missing else set())}
    unique_count = len(set(signatures))
    return {
        "observed": observed, "missing": missing,
        "r_states": r_states, "r_variable": len(r_states) > 1,
        "unique_count": unique_count, "v_variable": unique_count > 1,
        "has_real": has_real,
        "estimable": observed > 0 and has_real and (len(r_states) > 1 or unique_count > 1),
    }


def group_support_flag(support_n: int, split_n: int) -> str:
    if support_n <= 0:
        return "no_support"
    if support_n < 2:
        return "insufficient"
    coverage = support_n / split_n if split_n else 0.0
    if support_n < 10 or coverage < 0.05:
        return "low"
    return "ok"


def inventory_group_rows(cases: Mapping[str, Mapping[str, Any]], split_ids: Sequence[str],
                         dataset: str) -> list[dict[str, Any]]:
    """Register the two logical groups as G rows using actual D-qualified objects.

    This is the shared inventory/G registration view: source molecular atomic
    rows are marked grouped_context by the caller and never enter scalar pools.
    Groups with no usable object rows are registered as ``not_estimable`` and
    do not enter formal/research pools.
    """
    from discovery.landmark import resolve_landmark

    patients = [str(pid) for pid in split_ids]
    by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in GROUP_SPECS}
    for pid in patients:
        case = cases.get(pid)
        if not isinstance(case, Mapping):
            continue
        landmark = resolve_landmark(case, True, landmark_time=0, dataset_name=dataset)
        rows, _unknown = build_patient_molecular_groups(case, landmark, pid, dataset)
        for row in rows:
            if row.get("selected") == 1:
                by_group[row["group"]].append(row)
    out = []
    for group, spec in GROUP_SPECS.items():
        rows = by_group[group]
        observed = len({row["patient"] for row in rows})
        missing = len(patients) - observed
        by_patient = collections.defaultdict(list)
        has_real = False
        for row in rows:
            by_patient[row["patient"]].append(row)
            for component in spec["components"]:
                if row["components"][component].get("R") == "observed":
                    has_real = True
        patient_signatures = []
        for patient_rows in by_patient.values():
            signature = []
            for row in patient_rows:
                component_signature = tuple(
                    (component, row["components"][component].get("R"),
                     row["components"][component].get("V"))
                    for component in spec["components"]
                )
                signature.append(component_signature)
            patient_signatures.append(tuple(sorted(signature, key=str)))
        unique_count = len(set(patient_signatures))
        r_states = {state for state in ({"observed"} if observed else set()) | ({"missing"} if missing else set())}
        r_variable = len(r_states) > 1
        v_variable = unique_count > 1
        # G variation is patient-level R/V content, not merely object cardinality.
        # No-object groups, or groups with no R/V variation, remain registered
        # but are not estimable/formal inputs.
        estimable = observed > 0 and has_real and (r_variable or v_variable)
        example = ";".join(sorted({str(row["object_key"]) for row in rows})[:5])
        out.append({
            "dataset": dataset,
            "field_path": group,
            "classification_entity": "group",
            "classification_field": group,
            "classification_key": "",
            "category": spec["category"],
            "subcategory": "分子检测/化验组合",
            "role": "field",
            "category_source": "group_registration",
            "alias_of": "",
            "note": "registered logical molecular group; atomic source paths are grouped_context",
            "old_filter_status": "",
            "old_exclusion_rule": "",
            "old_exclusion_trigger": "",
            "timed_family": "follow_ups_molecular_tests",
            "temporal_status": "",
            "r_temporal_status": "",
            "r_state_frequency": json.dumps({k: v for k, v in {"observed": observed, "missing": missing}.items() if v}, sort_keys=True),
            "r_state_count": len(r_states),
            "v_available": bool(estimable),
            "r_available": observed > 0,
            "v_post_landmark_only": False,
            "split_patients": len(patients),
            "observed_patients": observed,
            "placeholder_patients": 0,
            "missing_patients": missing,
            "masked_patients": 0,
            "raw_observed_patients": observed,
            "raw_placeholder_patients": 0,
            "raw_missing_patients": missing,
            "mixed_real_placeholder_patients": 0,
            "coverage": (observed / len(patients)) if patients else 0.0,
            "support_basis": "object_rows",
            "support_n": observed,
            "support_flag": group_support_flag(observed, len(patients)) if estimable else "not_estimable",
            "value_unique_count": unique_count,
            "example_values": example,
            "raw_composition_example": "",
            "in_formal_dp_pool": bool(estimable),
            "in_research_pool": bool(estimable),
            "current_use": "formal_model+research_graph" if estimable else "registered_not_estimable",
            "formal_admission_basis": "object_rows" if estimable else "",
            "formal_exclusion_reason": "" if estimable else "no_usable_object_rows_or_no_variation",
            "research_exclusion_reason": "" if estimable else "no_usable_object_rows_or_no_variation",
            "r_variable": r_variable,
            "v_variable": v_variable,
            "group_registration": True,
            "field_kind": "group",
        })
    return out


def load_patient_matrix_view(bank_dir: str, patient: str, *,
                             scalar_fields: Sequence[str] | None = None,
                             groups: Sequence[str] | None = None,
                             apply_selected_mask: bool = True,
                             r_only: bool | None = None) -> dict[str, Any]:
    """Read one patient's scalar matrix and per-group object-row matrices.

    This is the formal consumer interface for ordinary or onehot-alias banks.
    Scalar fields are returned with their internal R block; group rows default
    to ``selected_mask==1`` and an object-less patient returns an empty group
    matrix rather than being dropped.  ``r_only`` selects the shared R view
    without V/gate columns.
    """
    import json
    import numpy as np
    from pathlib import Path
    import torch

    bank = Path(bank_dir).resolve()
    project_root = Path(__file__).resolve().parents[2]

    def resolve_ref(value: Any, base_dir: Path) -> Path:
        p = Path(str(value))
        if p.is_absolute():
            return p
        candidates = [base_dir / p, project_root / p, project_root.parent / p, Path.cwd() / p]
        # Existing indexes may store paths relative to projects (results/...)
        # or to CONCH-main (projects/results/...); accept both explicitly.
        if str(p).startswith("projects/"):
            candidates.insert(0, project_root.parent / p)
        elif str(p).startswith("results/"):
            candidates.insert(0, project_root / p)
        for candidate in candidates:
            if candidate.is_file() or candidate.is_dir():
                return candidate.resolve()
        return (base_dir / p).resolve()

    index = json.loads((bank / "field_index.json").read_text(encoding="utf-8"))
    base = resolve_ref(index.get("alias_of") or ".", bank)
    if not (base / "field_index.json").is_file():
        base = bank
    scalar_all = [str(f) for f in index.get("fields", [])]
    scalar_sel = scalar_all if scalar_fields is None else [str(f) for f in scalar_fields]
    unknown_scalar = sorted(set(scalar_sel) - set(scalar_all))
    if unknown_scalar:
        raise ValueError(f"scalar fields absent from bank: {unknown_scalar}")
    ridx = bank_ref = None
    # ordinary/alias both store scalar embeddings in the base bank
    pt_path = base / "embeddings" / "pt" / f"{patient}.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(f"patient scalar embedding missing: {pt_path}")
    payload = torch.load(pt_path, weights_only=False)
    scalar_matrix = payload["matrix"].detach().cpu().numpy()
    if scalar_matrix.shape[0] != len(scalar_all):
        raise ValueError(f"scalar matrix field dimension mismatch for {patient}")
    field_pos = {field: i for i, field in enumerate(scalar_all)}
    chosen_positions = [field_pos[f] for f in scalar_sel]
    scalar_out = scalar_matrix[chosen_positions]
    scalar_r = scalar_out[:, 0:3] if scalar_out.ndim == 2 and scalar_out.shape[1] >= 3 else scalar_out
    if r_only is None:
        is_r_only = bool(index.get("alias_r_only"))
        if not is_r_only:
            is_r_only = str(index.get("encoding_family", "")).endswith("_r3") or str(index.get("view", "")) == "r_only"
        if not is_r_only:
            base_index_path = base / "field_index.json"
            if base_index_path.is_file():
                base_index = json.loads(base_index_path.read_text(encoding="utf-8"))
                is_r_only = str(base_index.get("encoding_family", "")).endswith("_r3")
    else:
        is_r_only = bool(r_only)
    if is_r_only:
        scalar_out = scalar_r
    group_index_path = resolve_ref(index.get("group_index") or "groups/group_index.json", base)
    group_index_all = {}
    if group_index_path.is_file():
        group_index_all = json.loads(group_index_path.read_text(encoding="utf-8")).get("groups", {})
    elif groups:
        raise FileNotFoundError(f"group index not found: {group_index_path}")
    group_sel = list(group_index_all) if groups is None else [str(g) for g in groups]
    unknown_groups = sorted(set(group_sel) - set(group_index_all))
    if unknown_groups:
        raise ValueError(f"groups absent from bank: {unknown_groups}")
    groups_out = {}
    for group in group_sel:
        info = group_index_all[group]
        gindex_path = resolve_ref(info["index"], base)
        matrix_path = resolve_ref(info["matrix_file"], base)
        gindex = json.loads(gindex_path.read_text(encoding="utf-8"))
        array = np.load(matrix_path, allow_pickle=True)
        ranges = gindex.get("patients", {}).get(patient) or {"start": None, "end": None, "n_rows": 0, "n_selected": 0}
        start, end = ranges.get("start"), ranges.get("end")
        if start is None or end is None:
            Z = np.zeros((0, int(array["Z"].shape[1])), dtype=np.float32)
            R = np.zeros((0, int(array["R"].shape[1])), dtype=np.float32)
            mask = np.zeros(0, dtype=np.uint8)
            records = []
        else:
            Z = array["Z"][start:end]
            R = array["R"][start:end]
            mask = array["selected_mask"][start:end]
            records = [str(x) for x in array["row_record"][start:end]]
        if apply_selected_mask:
            keep = mask.astype(bool)
            Z = Z[keep]; R = R[keep]; mask = mask[keep]; records = [x for x, ok in zip(records, keep) if ok]
        if is_r_only:
            rcols = []
            for block in gindex.get("layout", []):
                rcols.extend(range(int(block["offset_r"]), int(block["offset_r"]) + 3))
            Z = Z[:, rcols] if Z.size else np.zeros((0, len(rcols)), dtype=np.float32)
            R = R[:, rcols] if R.size else np.zeros((0, len(rcols)), dtype=np.float32)
        groups_out[group] = {
            "matrix": Z, "R": R, "selected_mask": mask,
            "record_ids": records,
            "n_rows": int(Z.shape[0]),
            "empty": bool(Z.shape[0] == 0),
            "group_index": str(gindex_path),
        }
    return {
        "dataset": index.get("dataset"),
        "patient": patient,
        "alias_of": index.get("alias_of", ""),
        "r_only": is_r_only,
        "scalar": {"fields": scalar_sel, "matrix": scalar_out, "R": scalar_r},
        "groups": groups_out,
    }
