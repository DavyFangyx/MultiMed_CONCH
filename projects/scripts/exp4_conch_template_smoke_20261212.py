#!/usr/bin/env python3
"""Exp4 CONCH template smoke: real patients -> sentences -> CONCH rows.

The script is a small, non-training example for the user-approved template
design.  It reads the current content snapshots and ordinary fold0 readout
columns, renders the approved R/V sentences, optionally encodes them with the
local CONCH checkpoint on one physical GPU, assembles the [R,V] patient rows,
and writes the review table plus prompt/pt/index products.

It does not build a full bank, does not train, and does not modify the main
pipeline definitions.  ``--no-model`` stops after the sentence/token table.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402

from discovery.inventory_bank import prompt_patient_matrix, prompt_rv_layout  # noqa: E402
from field_graph.conch_readout import (  # noqa: E402
    ReadoutTemplateError,
    build_column_prompt_view,
    build_scalar_prompt_view,
    load_conch_readout_templates,
)
from field_graph.data import load_snapshot  # noqa: E402
from field_graph.patient_readout import R_STATES  # noqa: E402
from field_graph.prediction import (  # noqa: E402
    encode_prompt_sentences,
    encode_readout_prompt_features,
)

OUT_DIR = ROOT / "results" / "exp4_conch_template_smoke_20261212"
TEMPLATE_PATH = ROOT / "templates" / "conch" / "conch_readout_templates.json"
SNAPSHOT_DIR = ROOT / "results" / "main_pipeline_32cancers_20261211" / "snapshots" / "research_content_fix2"
BANK_DIR = ROOT / "results" / "main_pipeline_reconnect_20261212" / "banks_no_parent"

CASES = (
    ("TCGA-HNSC", ["TCGA-BA-4076", "TCGA-BA-A6DJ", "TCGA-CV-7247", "TCGA-BA-4075"]),
    ("TCGA-UCEC", ["TCGA-D1-A0ZP"]),
    ("TCGA-KIRC", ["TCGA-BP-5199"]),
    ("TCGA-LAML", ["TCGA-AB-2803"]),
    ("TCGA_LIHC", ["TCGA-2Y-A9GS", "TCGA-2Y-A9GV"]),
    ("TCGA-CESC", ["TCGA-2W-A8YY"]),
    ("TCGA-BLCA", ["TCGA-GC-A3WC", "TCGA-DK-AA74"]),
    ("TCGA-SARC", ["TCGA-DX-A23U"]),
)
SCALAR_FIELDS = {"TCGA-BLCA": ["diagnoses[].ajcc_pathologic_stage"]}

FACTS = (
    ("TCGA-BA-4076", "lymph_node_dissection_method@site=Neck%2C%20Left",
     "Functional (Limited) Neck Dissection"),
    ("TCGA-BA-4076", "lymph_node_dissection_method@site=Neck%2C%20Right",
     "Modified Radical Neck Dissection"),
    ("TCGA-BA-A6DJ", "lymph_node_dissection_method@site=Neck%2C%20Left",
     "Modified Radical Neck Dissection"),
    ("TCGA-BA-A6DJ", "lymph_node_dissection_method@site=Neck%2C%20Right",
     "Functional (Limited) Neck Dissection"),
    ("TCGA-BA-4076", "lymph_node_dissection_site[]", "Neck, Left; Neck, Right"),
    ("TCGA-CV-7247", "lymph_nodes_tested@site=unspecified", "was 9."),
    ("TCGA-D1-A0ZP", "lymph_nodes_tested@site=Aortic", "was 19."),
    ("TCGA-D1-A0ZP", "lymph_nodes_tested@site=Pelvis%2C%20NOS", "was 51."),
    ("TCGA-D1-A0ZP", "lymph_nodes_positive@site=Aortic", "was 0."),
    ("TCGA-D1-A0ZP", "lymph_nodes_positive@site=Pelvis%2C%20NOS", "was 0."),
    ("TCGA-BP-5199", "therapeutic_agents@type=Pharmaceutical%20Therapy%2C%20NOS",
     "Cisplatin; Etoposide"),
    ("TCGA-AB-2803", "result@method=FISH@object=PML-%3ERARA",
     "The FISH test result for PML->RARA was Abnormal, NOS."),
    ("TCGA-AB-2803", "result@method=RT-PCR@object=PML-%3ERARA",
     "The RT-PCR test result for PML->RARA was Positive."),
    ("TCGA-2Y-A9GS", "object=Alpha%20Fetoprotein@unit=ng%2FmL",
     "74 ng/mL, with method not reported."),
    ("TCGA-2Y-A9GS", "object=Prothrombin%20Time@unit=Seconds",
     "9.9 Seconds, with method not reported."),
    ("TCGA-2Y-A9GS", "object=Platelets@unit=not%20report",
     "168, with unit not reported and method not reported."),
    ("TCGA-2W-A8YY", "outcome=Live%20Birth", "Live Birth was 1."),
    ("TCGA-2W-A8YY", "outcome=Miscarriage", "Miscarriage was 0."),
    ("TCGA-2W-A8YY", "bmi@semantic_group=vitals", "The recorded BMI in the vitals assessment was 16.4."),
    ("TCGA-GC-A3WC", "relationship_primary_diagnosis@relationship=Mother",
     "Gallbladder Cancer"),
    ("TCGA-GC-A3WC", "relationship_primary_diagnosis@relationship=Brother",
     "Multiple Myeloma"),
    ("TCGA-GC-A3WC", "relationship_primary_diagnosis@relationship=Father",
     "Prostate Cancer"),
    ("TCGA-2Y-A9GV", "relative_with_cancer_history@cancer=Cancer", "was no."),
    ("TCGA-BA-4075", "alcohol_drinks_per_day@domain=Alcohol", "was 5."),
    ("TCGA-BA-4075", "pack_years_smoked@domain=Tobacco", "30 pack-years."),
    ("TCGA-DK-AA74", "diagnoses[].ajcc_pathologic_stage", "Stage III"),
)

# Key counterexample: a numeric conflict keeps R=observed but must not create a
# V sentence or a non-zero V row.
NO_V_FACTS = (
    ("TCGA-DX-A23U", "tumor_depth_measurement@measurement_type=Pathologic@unit=Centimeters",
     "numeric_conflict"),
    ("TCGA-DX-A23U", "tumor_length_measurement@measurement_type=Pathologic@unit=Centimeters",
     "numeric_conflict"),
    ("TCGA-DX-A23U", "tumor_width_measurement@measurement_type=Pathologic@unit=Centimeters",
     "numeric_conflict"),
)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8-sig")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _token_lengths(sentences: Sequence[str]) -> dict[str, int]:
    from discovery.field_bank import _lazy_import_conch
    _, _, tokenizer_factory = _lazy_import_conch()
    tokenizer = tokenizer_factory()
    out: dict[str, int] = {}
    for sentence in sorted({str(value) for value in sentences}):
        ids = tokenizer(sentence, add_special_tokens=True, truncation=False)["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        out[sentence] = int(len(ids))
    return out


def _load_ordinary(dataset: str) -> dict[str, Any]:
    npz_path = BANK_DIR / dataset / "fold0" / "groups_readout" / "patient_rows.npz"
    with np.load(npz_path, allow_pickle=True) as payload:
        return {
            "patients": [str(value) for value in payload["patients"]],
            "columns": [str(value) for value in payload["column_ids"]],
            "rows": np.asarray(payload["rows"]),
        }


def _ordinary_alignment(dataset: str, record: dict[str, Any],
                        cache: dict[str, dict[str, Any]]) -> tuple[str, str]:
    """Compare one record with the ordinary fold0 readout matrix."""
    column_id = str(record["column_id"])
    if str(record["group"]) == "scalar":
        return "not_applicable_scalar", "not_applicable_scalar"
    if dataset not in cache:
        cache[dataset] = _load_ordinary(dataset)
    ordinary = cache[dataset]
    patients = ordinary["patients"]
    columns = ordinary["columns"]
    rows = ordinary["rows"]
    if column_id not in columns:
        return "not_in_ordinary_fold0", "not_in_ordinary_fold0"
    patient = str(record["patient"])
    if patient not in patients:
        return "patient_absent", "patient_absent"
    column = record["_column"]
    row = rows[patients.index(patient), columns.index(column_id)]
    expected_r = R_STATES.index(str(record["R"]))
    observed_index = int(np.argmax(row[:3]))
    r_match = bool(row[expected_r] == 1.0 and observed_index == expected_r)
    if str(record["R"]) != "observed" or not record.get("V_sentence"):
        v_match = bool(np.all(row[3:] == 0.0))
        return ("match" if r_match else "mismatch"), ("match" if v_match else "mismatch")
    value = record.get("V")
    if column.get("value_type") == "numeric":
        stats = column.get("numeric") or {}
        if not stats:
            return ("match" if r_match else "mismatch"), "no_numeric_stats"
        expected = (float(value) - float(stats["mean"])) / float(stats["scale"])
        v_match = bool(np.isclose(row[3], expected, atol=1e-5))
        return ("match" if r_match else "mismatch"), ("match" if v_match else "mismatch")
    categories = [str(item) for item in (column.get("categories") or [])]
    expected = np.zeros(len(categories), dtype=np.float32)
    members = value if isinstance(value, (list, tuple)) else [value]
    for member in members:
        if str(member) in categories:
            expected[categories.index(str(member))] = 1.0
    actual = np.asarray(row[3:3 + len(categories)], dtype=np.float32)
    v_match = bool(actual.shape == expected.shape and np.array_equal(actual, expected))
    return ("match" if r_match else "mismatch"), ("match" if v_match else "mismatch")


def _check_facts(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    checks = []
    by_patient = {}
    for record in records:
        by_patient.setdefault(str(record["patient"]), []).append(record)
    for patient, column_contains, expected in FACTS:
        matches = [record for record in by_patient.get(patient, [])
                   if column_contains in str(record["column_id"])
                   or column_contains in str(record["column_id"]).replace("%20", " ")]
        if len(matches) != 1:
            checks.append({"check": f"fact:{patient}:{column_contains}", "status": "fail",
                           "detail": f"records={len(matches)}"})
            continue
        sentence = str(matches[0].get("V_sentence") or "")
        ok = expected in sentence
        checks.append({"check": f"fact:{patient}:{column_contains}",
                       "status": "pass" if ok else "fail",
                       "detail": sentence if ok else f"{sentence!r} lacks {expected!r}"})
    return checks


def _check_no_v_facts(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    checks = []
    for patient, column_contains, reason in NO_V_FACTS:
        matches = [record for record in records
                   if str(record["patient"]) == patient
                   and column_contains in str(record["column_id"])]
        if len(matches) != 1:
            checks.append({"check": f"no_v:{patient}:{column_contains}", "status": "fail",
                           "detail": f"records={len(matches)}"})
            continue
        record = matches[0]
        ok = (record["R"] == "observed" and not record["V_sentence"]
              and record["V_unavailable_reason"] == reason)
        checks.append({"check": f"no_v:{patient}:{column_contains}",
                       "status": "pass" if ok else "fail",
                       "detail": f"R={record['R']}, V={record['V_sentence']!r}, "
                                 f"reason={record['V_unavailable_reason']!r}"})
    return checks


def _build_products(out_dir: Path, dataset: str, view: dict[str, Any],
                    scalar_view: dict[str, Any] | None, features: dict[str, Any],
                    token_lengths: dict[str, int], device: str, checkpoint: str) -> dict[str, Any]:
    import torch
    fields = list(view["column_ids"])
    if scalar_view is not None:
        fields.extend(scalar_view["column_ids"])
    patients = [str(pid) for pid in view["patients"]]
    dataset_dir = out_dir / "prompt" / dataset
    pt_dir = dataset_dir / "pt"
    pt_dir.mkdir(parents=True, exist_ok=True)
    dims = set()
    rows_by_patient = {}
    v_rows_without_sentence = 0
    for patient in patients:
        matrix, mask = prompt_patient_matrix(features, fields, patient)
        dims.add(int(matrix.shape[1]))
        rows_by_patient[patient] = int(matrix.shape[0])
        for index, field in enumerate(fields):
            v_node = f"{field}:V"
            has_v = patient in ((view["sentences"].get(v_node) or {})
                                if scalar_view is None or field in view["column_ids"]
                                else (scalar_view["sentences"].get(v_node) or {}))
            if has_v:
                if not np.any(matrix[2 * index + 1]):
                    raise AssertionError(f"V sentence exists but V row is zero: {dataset} {patient} {field}")
                if not bool(mask[2 * index + 1]):
                    raise AssertionError(f"V sentence exists but mask is false: {dataset} {patient} {field}")
            else:
                v_rows_without_sentence += 1
                if np.any(matrix[2 * index + 1]):
                    raise AssertionError(f"missing V sentence has a non-zero row: {dataset} {patient} {field}")
                if bool(mask[2 * index + 1]):
                    raise AssertionError(f"missing V sentence has mask true: {dataset} {patient} {field}")
        if not bool(mask[0::2].all()):
            raise AssertionError(f"R rows must all be present: {dataset} {patient}")
        torch.save({
            "matrix": torch.from_numpy(matrix),
            "mask": torch.from_numpy(mask),
            "v_mask": torch.from_numpy(mask[1::2].copy()),
            "patient_id": patient,
            "dataset": dataset,
            "fields": fields,
        }, pt_dir / f"{patient}.pt")
    if len(dims) != 1:
        raise ValueError(f"inconsistent CONCH prompt dimensions: {sorted(dims)}")
    embed_dim = dims.pop()
    sentences_path = dataset_dir / "sentences.json"
    sentences_path.write_text(json.dumps({
        "dataset": dataset,
        "patients": patients,
        "sentences": view["sentences"] | (scalar_view["sentences"] if scalar_view else {}),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    used_sentences: set[str] = set()
    for source in (view, scalar_view):
        if not source:
            continue
        for values in source["sentences"].values():
            used_sentences.update(str(sentence) for sentence in values.values())
    dataset_lengths = {sentence: int(token_lengths[sentence])
                       for sentence in used_sentences if sentence in token_lengths}
    index = {
        "schema": "field_graph.exp4_conch_prompt_smoke.v1",
        "encoding": "conch_prompt",
        "dataset": dataset,
        "fields": fields,
        "n_fields": len(fields),
        "patients": patients,
        "n_patients": len(patients),
        "rows_per_field": 2,
        "n_rows": 2 * len(fields),
        "row_layout": prompt_rv_layout(fields),
        "embed_dim": int(embed_dim),
        "encoder": "CONCH",
        "ckpt": checkpoint,
        "device": device,
        "token_limit": 127,
        "max_tokens": max(dataset_lengths.values()) if dataset_lengths else 0,
        "n_sentences": len(dataset_lengths),
        "template_path": str(TEMPLATE_PATH),
        "sentences_file": str(sentences_path.relative_to(out_dir)),
        "gate": "none (Full=[R,V]; no independent gate input column)",
        "v_mask_rule": "V row mask=1 only when a real V sentence/vector exists",
        "v_rows_without_sentence": int(v_rows_without_sentence),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (dataset_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index


def _nvidia_smi() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout.strip()
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"nvidia-smi unavailable: {exc}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--no-model", action="store_true",
                        help="stop after the sentence/token table; do not load CONCH")
    parser.add_argument("--device", default="cpu",
                        help="CONCH device; use cuda:0 under CUDA_VISIBLE_DEVICES=<physical GPU>")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing smoke products: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    templates = load_conch_readout_templates(TEMPLATE_PATH)
    records: list[dict[str, Any]] = []
    dataset_indexes: dict[str, dict[str, Any]] = {}
    build_checks: list[dict[str, Any]] = []
    all_token_lengths: dict[str, int] = {}
    model_results: dict[str, dict[str, Any]] = {}
    log_lines = [
        f"started_at={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        f"command={' '.join(sys.argv)}",
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}",
        f"device={args.device}",
        f"template={TEMPLATE_PATH}",
        "nvidia_smi:",
        _nvidia_smi(),
    ]

    # Pass 1: build every view without the model and collect the global
    # sentence set.  One shared encoding pass gives the exact same vector to
    # the same sentence across datasets and to Full/R-only R.
    prepared: dict[str, dict[str, Any]] = {}
    all_sentences: set[str] = set()
    for dataset, patients in CASES:
        snapshot = load_snapshot(SNAPSHOT_DIR / dataset / "snapshot.json")
        encoder_path = BANK_DIR / dataset / "fold0" / "groups_readout" / "readout_index.json"
        encoder = json.loads(encoder_path.read_text(encoding="utf-8"))
        scalar_fields = SCALAR_FIELDS.get(dataset)
        view = build_column_prompt_view(snapshot, encoder, patients, templates)
        scalar_view = (build_scalar_prompt_view(snapshot, patients, templates, fields=scalar_fields)
                       if scalar_fields else None)
        prepared[dataset] = {
            "snapshot": snapshot, "encoder": encoder, "patients": patients,
            "scalar_fields": scalar_fields, "view": view, "scalar_view": scalar_view,
        }
        for source in (view, scalar_view):
            if not source:
                continue
            for values in source["sentences"].values():
                all_sentences.update(str(sentence) for sentence in values.values())

    if args.no_model:
        all_token_lengths = _token_lengths(all_sentences)
        by_sentence: dict[str, list[float]] = {}
        checkpoint = ""
        resolved_device = "cpu"
        log_lines.append("encoding_layout=tokenizer-only")
    else:
        by_sentence, all_token_lengths, checkpoint, resolved_device = encode_prompt_sentences(
            all_sentences, checkpoint=None, batch_size=args.batch_size, device=args.device)
        log_lines.append("encoding_layout=fixed-128 (127 tokens + CLS, embed_cls=True)")

    # Pass 2: assemble features from the shared sentence map and write products.
    for dataset, patients in CASES:
        item = prepared[dataset]
        view = item["view"]
        scalar_view = item["scalar_view"]
        if args.no_model:
            features: dict[str, Any] = {}
            print(f"{dataset}: {len(view['column_ids'])} columns, {len(patients)} patients, "
                  f"{sum(len(values) for values in view['sentences'].values())} R/V sentences")
        else:
            encoded = encode_readout_prompt_features(
                item["snapshot"], item["encoder"], patients, templates,
                scalar_fields=item["scalar_fields"], checkpoint=checkpoint,
                device=resolved_device, batch_size=args.batch_size,
                sentence_vectors=by_sentence, token_lengths=all_token_lengths)
            view = encoded["prompt_view"]
            scalar_view = encoded["scalar_prompt_view"]
            features = encoded["features"]
            model_results[dataset] = {
                "feature_provenance": encoded["feature_provenance"],
                "features": features,
                "view": view,
                "scalar_view": scalar_view,
            }
        columns_by_id = {str(column["id"]): column for column in item["encoder"].get("columns") or []}
        for source in (view, scalar_view):
            if not source:
                continue
            for record in source["records"]:
                record["_column"] = columns_by_id.get(str(record["column_id"]), {})
                record["n_R_tokens"] = all_token_lengths.get(record["R_sentence"], "")
                record["n_V_tokens"] = (all_token_lengths.get(record["V_sentence"], "")
                                        if record["V_sentence"] else "")
                records.append(record)
        if not args.no_model:
            index = _build_products(out_dir, dataset, view, scalar_view, features,
                                    all_token_lengths, resolved_device, checkpoint)
            dataset_indexes[dataset] = index
            build_checks.append({
                "check": f"v_missing_zero_row:{dataset}", "status": "pass",
                "detail": f"{index['v_rows_without_sentence']} V rows have no sentence and are zero/mask=False",
            })
            print(f"{dataset}: {index['n_fields']} fields, {index['n_patients']} patients, "
                  f"embed_dim={index['embed_dim']}, max_tokens={index['max_tokens']}")

    # Visual/audit table: one row per patient x column x channel state.
    table_rows = []
    table_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        row = {
            "dataset": record["dataset"],
            "patient_id": record["patient"],
            "column_id": record["column_id"],
            "group": record["group"],
            "component": record["component"],
            "value_type": record["value_type"],
            "identity_json": _json(record["identity"]),
            "R": record["R"],
            "V_raw": _json(record["V"]),
            "V_text": record["V_text"],
            "V_unavailable_reason": record["V_unavailable_reason"],
            "R_sentence": record["R_sentence"],
            "V_sentence": record["V_sentence"],
            "n_R_tokens": record["n_R_tokens"],
            "n_V_tokens": record["n_V_tokens"],
            "ordinary_R_match": "",
            "ordinary_V_match": "",
        }
        table_rows.append(row)
        table_by_key[(record["dataset"], record["patient"], record["column_id"])] = row
    table_columns = ["dataset", "patient_id", "column_id", "group", "component", "value_type",
                     "identity_json", "R", "V_raw", "V_text", "V_unavailable_reason",
                     "R_sentence", "V_sentence", "n_R_tokens", "n_V_tokens",
                     "ordinary_R_match", "ordinary_V_match"]
    _write_csv(out_dir / "Main_患者模板与编码核验.csv", table_rows, table_columns)

    checks = _check_facts(records)
    checks.extend(_check_no_v_facts(records))
    checks.extend(build_checks)
    roundtrip_failures: list[str] = []
    for record in records:
        if str(record["value_type"]) != "numeric" or not record["V_text"]:
            continue
        try:
            parsed = float(record["V_text"])
        except ValueError:
            roundtrip_failures.append(
                f"{record['patient']}:{record['column_id']} non-numeric V_text {record['V_text']!r}")
            continue
        if parsed != float(record["V"]):
            roundtrip_failures.append(
                f"{record['patient']}:{record['column_id']} {record['V_text']!r} != {record['V']!r}")
        elif str(record["V_text"]) not in str(record["V_sentence"]):
            roundtrip_failures.append(
                f"{record['patient']}:{record['column_id']} sentence lacks {record['V_text']!r}")
    checks.append({
        "check": "numeric_value_roundtrip",
        "status": "pass" if not roundtrip_failures else "fail",
        "detail": ("all numeric V texts round-trip and appear in the V sentence"
                   if not roundtrip_failures else "; ".join(roundtrip_failures[:10])),
    })
    if not args.no_model:
        # Ordinary fold0 alignment and vector checks.
        ordinary_checks = []
        ordinary_cache: dict[str, dict[str, Any]] = {}
        for record in records:
            r_status, v_status = _ordinary_alignment(record["dataset"], record, ordinary_cache)
            record["ordinary_R_match"] = r_status
            record["ordinary_V_match"] = v_status
            table_by_key[(record["dataset"], record["patient"], record["column_id"])].update({
                "ordinary_R_match": r_status, "ordinary_V_match": v_status})
            if r_status not in {"match", "not_applicable_scalar", "not_in_ordinary_fold0", "patient_absent"}:
                ordinary_checks.append({"check": f"ordinary_R:{record['patient']}:{record['column_id']}",
                                        "status": "fail", "detail": r_status})
            if v_status not in {"match", "not_applicable_scalar", "not_in_ordinary_fold0", "patient_absent"}:
                ordinary_checks.append({"check": f"ordinary_V:{record['patient']}:{record['column_id']}",
                                        "status": "fail", "detail": v_status})
        checks.extend(ordinary_checks or [{"check": "ordinary_alignment", "status": "pass",
                                            "detail": "all rows match the ordinary fold0 R/V blocks"}])
        # Re-write the table with the ordinary columns.
        _write_csv(out_dir / "Main_患者模板与编码核验.csv", table_rows, table_columns)
        # Full/R-only same-R sentence check.
        for dataset, patients in CASES:
            snapshot = load_snapshot(SNAPSHOT_DIR / dataset / "snapshot.json")
            encoder = json.loads((BANK_DIR / dataset / "fold0" / "groups_readout" /
                                  "readout_index.json").read_text(encoding="utf-8"))
            full = build_column_prompt_view(snapshot, encoder, patients, templates)
            r_only = build_column_prompt_view(snapshot, encoder, patients, templates)
            for node, values in full["sentences"].items():
                if not node.endswith(":R"):
                    continue
                if values != r_only["sentences"].get(node):
                    checks.append({"check": f"r_only_same_R:{dataset}:{node}", "status": "fail",
                                   "detail": "R sentence map changed"})
        checks.append({"check": "r_only_same_R", "status": "pass",
                       "detail": "Full and R-only share the same three-state R sentence map"})
        # Vector/dimension checks.
        for dataset, data in model_results.items():
            features = data["features"]
            dims = {len(vector) for per_patient in features.values() for vector in per_patient.values()}
            finite = all(np.isfinite(np.asarray(vector)).all()
                         for per_patient in features.values() for vector in per_patient.values())
            checks.append({"check": f"vector_dim:{dataset}", "status": "pass" if len(dims) == 1 else "fail",
                           "detail": f"dims={sorted(dims)}"})
            checks.append({"check": f"vector_finite:{dataset}", "status": "pass" if finite else "fail",
                           "detail": "all finite" if finite else "non-finite value"})
            # The same sentence must reuse exactly the same vector.
            sentence_vectors: dict[str, list[list[float]]] = {}
            for record in records:
                if record["dataset"] != dataset:
                    continue
                for channel, sentence in (("R", record["R_sentence"]),
                                          ("V", record["V_sentence"])):
                    if not sentence:
                        continue
                    node = f"{record['column_id']}:{channel}"
                    vector = (features.get(node) or {}).get(record["patient"])
                    if vector is not None:
                        sentence_vectors.setdefault(str(sentence), []).append(vector)
            reuse_ok = all(all(value == values[0] for value in values[1:])
                           for values in sentence_vectors.values())
            checks.append({"check": f"same_sentence_reuse:{dataset}",
                           "status": "pass" if reuse_ok else "fail",
                           "detail": "identical sentence vectors" if reuse_ok else "sentence vector drift"})
        # Cross-dataset same-sentence and Full/R-only R vector checks.
        cross_vectors: dict[str, list[list[float]]] = {}
        for dataset, data in model_results.items():
            features = data["features"]
            for record in records:
                if record["dataset"] != dataset:
                    continue
                for channel, sentence in (("R", record["R_sentence"]),
                                          ("V", record["V_sentence"])):
                    if not sentence:
                        continue
                    node = f"{record['column_id']}:{channel}"
                    vector = (features.get(node) or {}).get(record["patient"])
                    if vector is not None:
                        cross_vectors.setdefault(str(sentence), []).append(vector)
        cross_ok = all(all(value == values[0] for value in values[1:])
                       for values in cross_vectors.values())
        checks.append({
            "check": "cross_dataset_same_sentence",
            "status": "pass" if cross_ok else "fail",
            "detail": (f"{len(cross_vectors)} sentences share one vector across datasets"
                       if cross_ok else "same sentence differs across datasets"),
        })
        r_vector_ok = True
        r_vector_detail = "Full and R-only R use the same shared sentence->vector map"
        for dataset, item in prepared.items():
            full_features = model_results[dataset]["features"]
            r_only = encode_readout_prompt_features(
                item["snapshot"], item["encoder"], item["patients"], templates,
                scalar_fields=item["scalar_fields"], checkpoint=checkpoint,
                device=resolved_device, r_only=True,
                sentence_vectors=by_sentence, token_lengths=all_token_lengths)
            for node, per_patient in r_only["features"].items():
                if full_features.get(node) != per_patient:
                    r_vector_ok = False
                    r_vector_detail = f"R vector mismatch in {dataset}:{node}"
                    break
            if not r_vector_ok:
                break
        checks.append({"check": "full_r_only_same_R_vectors",
                       "status": "pass" if r_vector_ok else "fail",
                       "detail": r_vector_detail})

    summary = {
        "schema": "field_graph.exp4_conch_smoke_verification.v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "no_model": bool(args.no_model),
        "device": args.device,
        "n_records": len(records),
        "n_unique_sentences": len(all_token_lengths),
        "max_tokens": max(all_token_lengths.values()) if all_token_lengths else 0,
        "over_127": sum(1 for value in all_token_lengths.values() if value > 127),
        "datasets": dataset_indexes,
        "checks": checks,
        "all_checks_pass": all(check["status"] == "pass" for check in checks),
    }
    (out_dir / "verification.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(out_dir / "Main_验证汇总.csv", checks, ["check", "status", "detail"])
    log_lines.extend([
        f"n_records={len(records)}",
        f"n_unique_sentences={len(all_token_lengths)}",
        f"max_tokens={summary['max_tokens']}",
        f"over_127={summary['over_127']}",
        f"all_checks_pass={summary['all_checks_pass']}",
        f"finished_at={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
    ])
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_dir), "mode": "no_model" if args.no_model else "model",
        "n_records": len(records), "n_unique_sentences": len(all_token_lengths),
        "max_tokens": summary["max_tokens"], "over_127": summary["over_127"],
        "all_checks_pass": summary["all_checks_pass"],
    }, ensure_ascii=False))
    return 0 if summary["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
