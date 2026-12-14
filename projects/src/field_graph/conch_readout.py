"""CONCH prompt view for patient-level semantic readout columns.

The main pipeline represents object content as one row per patient and readout
column.  This module turns that same readout state into the R/V sentence pairs
approved for the Exp4 CONCH template trial.  It reuses
``patient_readout.patient_readout_content`` so column identity, selected-object
rules, content-layer three-state values, numeric-conflict handling and
deterministic set order match the ordinary readout semantics; the model R
sentence and V sentence use the same two-state/legal-V convention as type-wise
encoding (``observed`` vs ``no_valid_value``; no V sentence when no legal V
value exists).  Only the text representation changes.

Template contract
-----------------
* One template row per ``(group, component)``; templates are registered by
  component, never derived from a column ID or an auto-spec fallback.
* Placeholders are named.  ``{speech}``, ``{state}`` and ``{value}`` are
  mandatory.  Identity placeholders (``site_text``, ``object``,
  ``method_text``, ``unit_text``, ``outcome``, ``semantic_group``, ``type``,
  ``domain``, ``relationship``, ``cancer`` and the pathology measurement
  identity) are filled from the column key.
* Missing templates, missing required identity or unknown placeholders raise
  ``ReadoutTemplateError``; the prompt path never silently falls back to the
  old auto-generated scalar template.

Set values are joined with ``"; "`` after member-internal commas are kept
(``Neck, Left; Neck, Right``).  Integral numeric values are written without a
trailing ``.0``.  Missing/placeholder/numeric-conflict states never produce a
V sentence; the model R sentence records the two-state
``observed``/``no_valid_value`` state, while the content-layer three-state
values remain available in the source/audit records.
"""
from __future__ import annotations

import json
import math
import string
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from field_graph.patient_readout import patient_readout_content
from field_graph.field_encoding_config import (
    legal_real_tokens_for, placeholder_tokens_for, resolve_field_kind,
)
from field_graph.shared_rv_view import part_state, shared_r_state, split_parts

TEMPLATE_SCHEMA = "field_graph.conch_readout_templates.v1"
_OPTIONAL_EMPTY = frozenset({
    "identity", "method_prefix", "method_suffix", "unit_phrase", "method_phrase",
})
_SITE_COMPONENTS = frozenset({
    "lymph_node_dissection_method", "lymph_nodes_tested", "lymph_nodes_positive",
})


class ReadoutTemplateError(ValueError):
    """A readout column cannot be rendered from the registered templates."""


def load_conch_readout_templates(path: str | Path) -> dict[str, Any]:
    """Load and index a component-level CONCH template registry."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ReadoutTemplateError(f"CONCH template file missing: {path}") from exc
    if not isinstance(payload, dict):
        raise ReadoutTemplateError(f"CONCH template file must be a JSON object: {path}")
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in payload.get("rows") or []:
        group = str((raw or {}).get("group", "")).strip()
        component = str((raw or {}).get("component", "")).strip()
        if not group or not component:
            raise ReadoutTemplateError(f"template row lacks group/component: {raw!r}")
        key = (group, component)
        if key in rows:
            raise ReadoutTemplateError(f"duplicate template row: {group}::{component}")
        row = dict(raw)
        for name in ("speech", "r_template", "v_template"):
            if not str(row.get(name, "")).strip():
                raise ReadoutTemplateError(
                    f"template row {group}::{component} lacks {name!r}")
        rows[key] = row
    scalars = {str(name): dict(row) for name, row in (payload.get("scalars") or {}).items()}
    return {
        "schema": str(payload.get("schema") or TEMPLATE_SCHEMA),
        "rows": rows,
        "scalars": scalars,
        "path": str(path),
    }


def _fmt_number(value: float | int) -> str:
    """Render a numeric V without changing its round-trip value.

    ``format(value, "g")`` defaults to six significant digits and silently
    rounds values such as ``1.23456789`` or ``1234567.89``.  Integers are
    written without a trailing ``.0``; all other finite floats use Python's
    shortest round-trip representation (``repr``).  Non-finite values are
    rejected instead of entering a CONCH sentence.
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    number = float(value)
    if not math.isfinite(number):
        raise ReadoutTemplateError(
            f"non-finite numeric V cannot enter a CONCH sentence: {value!r}")
    if number.is_integer():
        return str(int(number))
    text = repr(number)
    if float(text) != number:
        raise ReadoutTemplateError(
            f"numeric V did not round-trip through its sentence text: {value!r} -> {text!r}")
    return text


def _two_state(state: Any) -> str:
    """Project a content-layer R state to the type-wise model vocabulary."""
    return "observed" if str(state) == "observed" else "no_valid_value"


def _scalar_legal_text(field: str, kind: str, node: Mapping[str, Any],
                       pid: str) -> str | None:
    """Return the legal V text for one scalar field, or None if no valid V.

    The content-layer V is filtered with the same field-scoped placeholder and
    legal-token rules as the type-wise encoder.  No value is fitted or joined
    from test patients here; this is a rendering step only.
    """
    raw = (node.get("V") or {}).get(pid)
    if raw is None:
        return None
    real, _, _ = part_state(
        split_parts(raw), placeholder_tokens_for(field), legal_real_tokens_for(field)
    )
    if not real:
        return None
    if kind == "numeric":
        if len(real) != 1:
            return None
        return str(real[0])
    return ", ".join(sorted(set(real)))


def _value_text(column: Mapping[str, Any], state: Mapping[str, Any]) -> str | None:
    if state.get("unavailable_reason"):
        return None
    if state.get("R") != "observed":
        return None
    value = state.get("V")
    if value is None:
        return None
    if column.get("value_type") == "numeric":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ReadoutTemplateError(
                f"numeric readout column {column.get('id')!r} has non-numeric V: {value!r}")
        return _fmt_number(value)
    members = value if isinstance(value, (list, tuple)) else [value]
    members = [str(member) for member in members]
    if not members:
        return None
    return "; ".join(members)


def _require_key(key: Mapping[str, str], name: str, column_id: str) -> str:
    value = str(key.get(name, "")).strip()
    if not value:
        raise ReadoutTemplateError(
            f"column {column_id!r} lacks identity key {name!r} for its template")
    return value


def _column_identity(column: Mapping[str, Any]) -> dict[str, str]:
    group = str(column.get("group", ""))
    component = str(column.get("component", ""))
    column_id = str(column.get("id", ""))
    key = {str(name): str(value) for name, value in (column.get("key") or {}).items()}
    identity: dict[str, str] = {}
    if group == "pathology_detail":
        if component in _SITE_COMPONENTS:
            identity["site_text"] = _require_key(key, "site", column_id)
        parts: list[str] = []
        if "measurement_type" in key:
            parts.append(f"measurement type {key['measurement_type']}")
        if "unit" in key:
            unit = key["unit"]
            parts.append("unit " + ("not reported" if unit == "not report" else unit))
        identity["identity"] = f" ({', '.join(parts)})" if parts else ""
    elif group in {"molecular_marker", "molecular_lab"}:
        identity["object"] = _require_key(key, "object", column_id)
        method = _require_key(key, "method", column_id)
        identity["method"] = method
        identity["method_text"] = "not reported" if method == "not report" else method
        if group == "molecular_marker":
            identity["method_prefix"] = "" if method == "not report" else f"{method} "
            identity["method_suffix"] = (
                ", with method not reported" if method == "not report" else "")
        if "unit" in key:
            unit = key["unit"]
            identity["unit"] = unit
            identity["unit_text"] = "not reported" if unit == "not report" else unit
            if group == "molecular_marker":
                identity["unit_phrase"] = (
                    " with unit not reported" if unit == "not report" else f" in {unit}")
            else:
                identity["unit_phrase"] = (
                    ", with unit not reported" if unit == "not report" else f" {unit}")
        else:
            identity["unit"] = ""
            identity["unit_text"] = "not reported"
            identity["unit_phrase"] = ""
        if group == "molecular_lab":
            unit_not_report = key.get("unit") == "not report"
            method_not_report = method == "not report"
            if method_not_report and unit_not_report:
                identity["method_phrase"] = " and method not reported"
            elif method_not_report:
                identity["method_phrase"] = ", with method not reported"
            else:
                identity["method_phrase"] = f", with method {method}"
    elif group == "treatment_event":
        identity["type"] = _require_key(key, "type", column_id)
    elif group == "oca_record":
        # The semantic-group array column carries the groups as its value and
        # has no key of its own; its template does not use one.
        if "semantic_group" in key:
            identity["semantic_group"] = key["semantic_group"]
        if "outcome" in key:
            identity["outcome"] = key["outcome"]
    elif group == "family_pedigree":
        if "relationship" in key:
            identity["relationship"] = key["relationship"]
        if "cancer" in key:
            identity["cancer"] = key["cancer"]
    elif group == "family_summary":
        identity["cancer"] = _require_key(key, "cancer", column_id)
    elif group == "exposure":
        # The domain-array column has no domain key; its template does not use
        # one.  Component columns carry the domain and their templates require
        # it, so _render raises if it is ever absent.
        if "domain" in key:
            identity["domain"] = key["domain"]
    else:
        raise ReadoutTemplateError(
            f"column {column_id!r} has unsupported readout group {group!r}")
    return identity


def _render(template: str, values: Mapping[str, str], *, column_id: str) -> str:
    needed = []
    for _, field_name, _, _ in string.Formatter().parse(template):
        if field_name:
            needed.append(field_name)
    missing = [name for name in needed
               if name not in values and name not in _OPTIONAL_EMPTY]
    if missing:
        raise ReadoutTemplateError(
            f"template for {column_id!r} requires missing identity {missing}")
    return template.format(**values)


def _template_for(templates: Mapping[str, Any], column: Mapping[str, Any]) -> dict[str, Any]:
    key = (str(column.get("group")), str(column.get("component")))
    row = (templates.get("rows") or {}).get(key)
    if row is None:
        raise ReadoutTemplateError(
            f"no CONCH template for readout column {column.get('id')!r} ({key[0]}::{key[1]})")
    return row


def build_column_prompt_view(
    snapshot: Mapping[str, Any],
    encoder: Mapping[str, Any],
    patient_ids: Sequence[str],
    templates: Mapping[str, Any],
    *,
    columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build R/V sentences for readout columns and the requested patients.

    ``snapshot`` is the current content snapshot (object rows, selected==1),
    ``encoder`` is a ``readout_index.json`` payload, and ``templates`` is the
    registry returned by :func:`load_conch_readout_templates`.
    """
    known = {str(column["id"]): column for column in (encoder.get("columns") or [])}
    if columns is None:
        selected_ids = [str(column["id"]) for column in (encoder.get("columns") or [])]
    else:
        selected_ids = [str(value) for value in columns]
        unknown = [value for value in selected_ids if value not in known]
        if unknown:
            raise ReadoutTemplateError(f"requested readout columns absent from encoder: {unknown}")
    ids = [str(pid) for pid in patient_ids]
    if not ids:
        raise ReadoutTemplateError("no patients requested for the CONCH prompt view")
    columns_by_id = {column_id: known[column_id] for column_id in selected_ids}
    identities: dict[str, dict[str, str]] = {}
    template_rows: dict[str, dict[str, Any]] = {}
    for column_id, column in columns_by_id.items():
        identities[column_id] = _column_identity(column)
        template_rows[column_id] = _template_for(templates, column)
    sentences: dict[str, dict[str, str]] = {}
    for column_id in selected_ids:
        sentences[f"{column_id}:R"] = {}
        sentences[f"{column_id}:V"] = {}
    records: list[dict[str, Any]] = []
    for pid in ids:
        content = patient_readout_content(encoder, snapshot, pid)
        by_id = {str(row["id"]): row for row in content}
        for column_id in selected_ids:
            column = columns_by_id[column_id]
            state = by_id.get(column_id)
            if state is None:
                raise ReadoutTemplateError(
                    f"readout content for patient {pid!r} lacks column {column_id!r}")
            row = template_rows[column_id]
            values = dict(identities[column_id])
            values["speech"] = str(row["speech"])
            values["state"] = _two_state(state.get("R"))
            r_sentence = _render(str(row["r_template"]), values, column_id=column_id)
            sentences[f"{column_id}:R"][pid] = r_sentence
            value_text = _value_text(column, state)
            v_sentence = None
            if value_text is not None:
                values["value"] = value_text
                v_sentence = _render(str(row["v_template"]), values, column_id=column_id)
                sentences[f"{column_id}:V"][pid] = v_sentence
            records.append({
                "patient": pid,
                "dataset": str(snapshot.get("dataset", "")),
                "column_id": column_id,
                "group": str(column.get("group")),
                "component": str(column.get("component")),
                "key": dict(column.get("key") or {}),
                "value_type": str(column.get("value_type")),
                "identity": dict(identities[column_id]),
                "R": _two_state(state.get("R")),
                "V": state.get("V"),
                "V_text": value_text or "",
                "V_unavailable_reason": state.get("unavailable_reason") or "",
                "R_sentence": r_sentence,
                "V_sentence": v_sentence or "",
            })
    return {
        "schema": "field_graph.conch_readout_prompt_view.v1",
        "dataset": str(snapshot.get("dataset", "")),
        "patients": ids,
        "columns": [columns_by_id[column_id] for column_id in selected_ids],
        "column_ids": selected_ids,
        "sentences": sentences,
        "records": records,
        "template_path": str(templates.get("path", "")),
        "template_schema": str(templates.get("schema", "")),
    }


def build_scalar_prompt_view(
    snapshot: Mapping[str, Any],
    patient_ids: Sequence[str],
    templates: Mapping[str, Any],
    *,
    fields: Sequence[str],
    template_resolver: Callable[[str], Mapping[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Build two-state model-R / legal-V sentences for scalar fields.

    A field uses its registered scalar template when present.  Otherwise the
    optional ``template_resolver`` (the existing FIELD_BANK/spec resolver) may
    supply ``speech``/``r_template``/``v_template``/``convert``.  V uses the
    existing raw-value text (unique, sorted set members), never a z-scored
    ordinary value.  Missing templates raise; they never fall back to a
    column-ID-derived sentence.
    """
    from discovery.converters import convert_value

    selected = [str(field) for field in fields]
    nodes = snapshot.get("nodes") or {}
    missing = [field for field in selected if field not in nodes]
    if missing:
        raise ReadoutTemplateError(f"requested scalar fields absent from snapshot: {missing}")
    scalars = templates.get("scalars") or {}
    resolved: dict[str, Mapping[str, Any]] = {}
    absent: list[str] = []
    for field in selected:
        row = scalars.get(field)
        if row is None and template_resolver is not None:
            row = template_resolver(field)
        if row is None:
            absent.append(field)
        else:
            resolved[field] = row
    if absent:
        raise ReadoutTemplateError(f"no CONCH scalar template for fields: {absent}")
    from discovery.field_bank_spec import load_official_field_meta
    official_meta = load_official_field_meta()
    ids = [str(pid) for pid in patient_ids]
    sentences: dict[str, dict[str, str]] = {f"{field}:R": {} for field in selected}
    sentences.update({f"{field}:V": {} for field in selected})
    records: list[dict[str, Any]] = []
    for field in selected:
        row = resolved[field]
        node = nodes[field]
        kind = resolve_field_kind(field, official_meta)
        for pid in ids:
            if pid not in (node.get("R") or {}):
                raise ReadoutTemplateError(f"scalar field {field!r} lacks R for patient {pid!r}")
            state = _two_state(shared_r_state(
                field, node["R"][pid], (node.get("V") or {}).get(pid)))
            values = {"speech": str(row.get("speech") or field), "state": state}
            r_sentence = _render(str(row.get("r_template") or
                                      "The record status of the {speech} is {state}."),
                                 values, column_id=field)
            sentences[f"{field}:R"][pid] = r_sentence
            v_sentence = None
            value_text = ""
            legal_value = None
            if state == "observed":
                legal_text = _scalar_legal_text(field, kind, node, pid)
                if legal_text is not None:
                    legal_value = legal_text
                    value_text = convert_value(legal_text, str(row.get("convert") or ""))
                    values["value"] = value_text
                    v_sentence = _render(str(row.get("v_template") or
                                              "The recorded {speech} was {value}."),
                                         values, column_id=field)
                    sentences[f"{field}:V"][pid] = v_sentence
            records.append({
                "patient": pid,
                "dataset": str(snapshot.get("dataset", "")),
                "column_id": field,
                "group": "scalar",
                "component": field,
                "key": {},
                "value_type": str((snapshot.get("fields") or {}).get(field, {}).get("value_type")
                                  or "scalar"),
                "identity": {"speech": str(row.get("speech") or field)},
                "R": state,
                "V": legal_value,
                "V_text": value_text,
                "V_unavailable_reason": "" if v_sentence else "no_valid_value",
                "R_sentence": r_sentence,
                "V_sentence": v_sentence or "",
            })
    return {
        "schema": "field_graph.conch_scalar_prompt_view.v1",
        "dataset": str(snapshot.get("dataset", "")),
        "patients": ids,
        "column_ids": selected,
        "sentences": sentences,
        "records": records,
        "template_path": str(templates.get("path", "")),
    }


def build_column_prompt_view_from_states(
    states: Mapping[str, Mapping[str, Any]],
    columns: Sequence[Mapping[str, Any]],
    patient_ids: Sequence[str],
    templates: Mapping[str, Any],
    *,
    dataset: str = "",
) -> dict[str, Any]:
    """Render a column prompt view from a precomputed patient-state cache.

    ``states[patient][column_id]`` must be the same dict returned by
    ``patient_readout_content`` (R/V/value_type/unavailable_reason).  This is
    the batch path: the expensive object-row aggregation runs once per dataset,
    while each fold/view renders only its own columns.
    """
    known = {str(column["id"]): column for column in columns}
    selected_ids = list(known)
    ids = [str(pid) for pid in patient_ids]
    if not ids:
        raise ReadoutTemplateError("no patients requested for the CONCH prompt view")
    if not selected_ids:
        raise ReadoutTemplateError("no columns requested for the CONCH prompt view")
    identities: dict[str, dict[str, str]] = {}
    template_rows: dict[str, dict[str, Any]] = {}
    for column_id, column in known.items():
        identities[column_id] = _column_identity(column)
        template_rows[column_id] = _template_for(templates, column)
    sentences: dict[str, dict[str, str]] = {}
    for column_id in selected_ids:
        sentences[f"{column_id}:R"] = {}
        sentences[f"{column_id}:V"] = {}
    records: list[dict[str, Any]] = []
    for pid in ids:
        if pid not in states:
            raise ReadoutTemplateError(f"state cache lacks patient {pid!r}")
        by_id = states[pid]
        for column_id in selected_ids:
            column = known[column_id]
            if column_id not in by_id:
                raise ReadoutTemplateError(
                    f"state cache for patient {pid!r} lacks column {column_id!r}")
            state = by_id[column_id]
            row = template_rows[column_id]
            values = dict(identities[column_id])
            values["speech"] = str(row["speech"])
            values["state"] = _two_state(state.get("R"))
            r_sentence = _render(str(row["r_template"]), values, column_id=column_id)
            sentences[f"{column_id}:R"][pid] = r_sentence
            value_text = _value_text(column, state)
            v_sentence = None
            if value_text is not None:
                values["value"] = value_text
                v_sentence = _render(str(row["v_template"]), values, column_id=column_id)
                sentences[f"{column_id}:V"][pid] = v_sentence
            records.append({
                "patient": pid,
                "dataset": str(dataset),
                "column_id": column_id,
                "group": str(column.get("group")),
                "component": str(column.get("component")),
                "key": dict(column.get("key") or {}),
                "value_type": str(column.get("value_type")),
                "identity": dict(identities[column_id]),
                "R": _two_state(state.get("R")),
                "V": state.get("V"),
                "V_text": value_text or "",
                "V_unavailable_reason": state.get("unavailable_reason") or "",
                "R_sentence": r_sentence,
                "V_sentence": v_sentence or "",
            })
    return {
        "schema": "field_graph.conch_readout_prompt_view.v1",
        "dataset": str(dataset),
        "patients": ids,
        "columns": [known[column_id] for column_id in selected_ids],
        "column_ids": selected_ids,
        "sentences": sentences,
        "records": records,
        "template_path": str(templates.get("path", "")),
        "template_schema": str(templates.get("schema", "")),
    }


def iter_sentences(view: Mapping[str, Any], *, channel: str | None = None) -> Iterable[str]:
    """Yield the unique sentences of one or both prompt channels."""
    values: set[str] = set()
    for node, per_patient in (view.get("sentences") or {}).items():
        if channel is not None and not str(node).endswith(f":{channel}"):
            continue
        values.update(str(sentence) for sentence in per_patient.values())
    return sorted(values)


def collect_view_sentences(views: Iterable[Mapping[str, Any] | None], *,
                           r_only: bool = False) -> set[str]:
    """Collect unique sentences from one or more prompt views."""
    sentences: set[str] = set()
    for source in views:
        if not source:
            continue
        for node, per_patient in (source.get("sentences") or {}).items():
            if r_only and not str(node).endswith(":R"):
                continue
            sentences.update(str(sentence) for sentence in per_patient.values())
    return sentences


def assemble_prompt_features(
    views: Iterable[Mapping[str, Any] | None],
    by_sentence: Mapping[str, Sequence[float]],
    *,
    r_only: bool = False,
) -> dict[str, dict[str, list[float]]]:
    """Assemble node/patient vectors from precomputed sentence vectors."""
    features: dict[str, dict[str, list[float]]] = {}
    missing: list[str] = []
    for source in views:
        if not source:
            continue
        for node, per_patient in (source.get("sentences") or {}).items():
            if r_only and not str(node).endswith(":R"):
                continue
            bucket: dict[str, list[float]] = {}
            for pid, sentence in per_patient.items():
                vector = by_sentence.get(str(sentence))
                if vector is None:
                    missing.append(str(sentence))
                    continue
                bucket[str(pid)] = list(vector)
            features[str(node)] = bucket
    if missing:
        raise ReadoutTemplateError(
            f"shared sentence vectors miss {len(set(missing))} sentences: {sorted(set(missing))[:3]}")
    return features


__all__ = [
    "TEMPLATE_SCHEMA", "ReadoutTemplateError", "load_conch_readout_templates",
    "build_column_prompt_view", "build_column_prompt_view_from_states",
    "build_scalar_prompt_view", "iter_sentences",
    "collect_view_sentences", "assemble_prompt_features",
]
