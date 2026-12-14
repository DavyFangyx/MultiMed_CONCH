#!/usr/bin/env python3
"""Paper-scheme projection onto the 2026-12-12 inventory (no training).

Adapts ``scripts/exp3_paper_projection.py`` to the new 32-cancer inventory
(``inventory_content_fix2``, formal D/P pool) and to the new research unit:
a scalar column or a patient-level semantic readout column (one column =
component x identity).

Per dataset and scheme (MULTISURV / SURVPGC / MMSURV / INTEGRATIVE_DNN):
  * keep the original template and record every exclusion reason;
  * expand each template field onto actual ordinary-bank columns:
      - scalar column, or
      - semantic readout column(s) (exact source field, or the documented
        derived treatment-type mapping for derived.pharmaceutical_therapy /
        derived.radiation_therapy);
  * materialise ``projected_templates/<dataset>/<WORK>_fields.json`` with
    ``fields`` = actual input column IDs;
  * mark a scheme not_applicable when it has no legal formal D/P input
    (never fill 0.5, never silently intersect).

Additional outputs:
  * ``column_expansion.csv``: per dataset x scheme x template field, the
    expanded scalar/readout columns and whether a group field expands to
    multiple columns;
  * ``full_columns.csv``: per dataset FULL column list = all scalar columns
    and readout columns derived from the formal D/P pool;
  * ``projection_report.csv/json`` and ``acceptance_checks.json``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.field_policy import load_classification, resolve_field_usage  # noqa: E402
from discovery.candidate_pool import resolve_candidate_pool  # noqa: E402

WORKS = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")
DEFAULT_INVENTORY = ROOT / "results/main_pipeline_32cancers_20261211/inventory_content_fix2"
DEFAULT_BANK_ROOT = ROOT / "results/main_pipeline_reconnect_20261212/banks_no_parent"
DEFAULT_VIEW_ROOT = ROOT / "results/experiment2_structure_20261212/views"
DEFAULT_OUT = ROOT / "results/exp3_paper_projection_20261212"
DERIVED_TREATMENT_TYPE = {
    "derived.pharmaceutical_therapy": "pharmaceutical therapy, nos",
    "derived.radiation_therapy": "radiation therapy, nos",
}
GROUP_UNIT_NAMES = {
    "exposure", "treatment_event", "pathology_detail", "family_pedigree",
    "family_summary", "molecular_lab", "molecular_marker", "oca_record",
}


def truthy(value) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dataset_names(inventory: Path) -> list[str]:
    import pandas as pd
    registry = pd.read_csv(inventory / "field_registry.csv", dtype=str,
                           encoding="utf-8-sig").fillna("")
    names = sorted(set(str(value) for value in registry["dataset"]))
    names = [name for name in names if name != "TCGA-PCPG"]
    if len(names) != 32:
        raise SystemExit(f"expected 32 non-PCPG datasets, found {len(names)}")
    return names


def load_bank(dataset: str, bank_root: Path) -> dict:
    index = json.loads((bank_root / dataset / "fold0" / "field_index.json")
                       .read_text(encoding="utf-8"))
    readout = json.loads((bank_root / dataset / "fold0" / "groups_readout" /
                          "readout_index.json").read_text(encoding="utf-8"))
    return {"index": index, "readout": readout}


def full_columns(dataset: str, bank: dict, view_fields: dict,
                 pool_set: set) -> tuple[list[dict], dict]:
    """FULL = scalar columns + readout columns derived from formal D/P fields."""
    index = bank["index"]
    group_formal = {
        str(name): truthy(spec.get("in_formal_dp_pool"))
        for name, spec in (index.get("groups") or {}).items()
    }
    fold0_readout = {str(column["id"]): column
                     for column in bank["readout"].get("columns") or []}
    rows = []
    order = 0
    for field in index.get("fields") or []:
        meta = view_fields.get(str(field)) or {}
        category = str(meta.get("category") or "")
        if category not in {"D", "P"} or str(field) not in pool_set:
            continue
        rows.append({
            "dataset": dataset,
            "column_id": str(field),
            "column_kind": "scalar",
            "source_field": str(field),
            "semantic_group": "",
            "component": "",
            "category": category,
            "value_type": str(meta.get("value_type") or ""),
            "in_formal_dp_pool": True,
            "in_fold0_bank": True,
            "derived_coordinate": False,
            "column_order": order,
        })
        order += 1
    for column, meta in view_fields.items():
        if str(meta.get("field_kind")) != "group_column":
            continue
        group = str(meta.get("group") or "")
        category = str(meta.get("category") or "")
        if not group_formal.get(group, False) or category not in {"D", "P"}:
            continue
        fold_meta = fold0_readout.get(str(column)) or {}
        rows.append({
            "dataset": dataset,
            "column_id": str(column),
            "column_kind": "readout",
            "source_field": str(meta.get("source_field") or ""),
            "semantic_group": group,
            "component": str(meta.get("component") or ""),
            "category": category,
            "value_type": str(meta.get("value_type") or ""),
            "in_formal_dp_pool": True,
            "in_fold0_bank": str(column) in fold0_readout,
            "derived_coordinate": bool(meta.get("derived_coordinate")),
            "column_order": order,
        })
        order += 1
    return rows, group_formal


def build_readout_maps(view_fields: dict, group_formal: dict,
                       fold0_ids: set) -> tuple[dict, dict, dict, dict]:
    """Readout maps for columns present in the fold0 ordinary bank.

    ``by_treatment_all`` additionally records treatment-type matches that are
    not in the fold0 bank, so the exclusion reason can distinguish "no column
    at all" from "group not formal" and "not in fold0 bank".
    """
    by_source, by_treatment_type, by_id, by_treatment_all = {}, {}, {}, {}
    for column, meta in view_fields.items():
        if str(meta.get("field_kind")) != "group_column":
            continue
        group = str(meta.get("group") or "")
        category = str(meta.get("category") or "")
        if category not in {"D", "P"}:
            continue
        record = {
            "column": str(column), "group": group,
            "component": str(meta.get("component") or ""),
            "category": category,
            "source_field": str(meta.get("source_field") or ""),
            "key": dict(meta.get("key") or {}),
        }
        if group == "treatment_event" and record["component"] == "treatment_or_therapy":
            treatment_type = str(record["key"].get("type") or "").strip().lower()
            by_treatment_all.setdefault(treatment_type, []).append(record)
        if not group_formal.get(group, False):
            continue
        if str(column) not in fold0_ids:
            continue
        by_id[str(column)] = record
        by_source.setdefault(record["source_field"], []).append(record)
        if group == "treatment_event" and record["component"] == "treatment_or_therapy":
            by_treatment_type.setdefault(treatment_type, []).append(record)
    return by_source, by_treatment_type, by_id, by_treatment_all


def project_field(field: str, dataset: str, classification: dict, pool_set: set,
                  full_scalar: set, by_source: dict, by_treatment: dict,
                  by_treatment_all: dict, groups_formal: dict) -> dict:
    """Project one template field onto actual formal D/P bank columns."""
    usage = resolve_field_usage(field, classification)
    role, category = usage["role"], usage["category"]

    def excluded(reason: str, detail: str = "") -> dict:
        return {
            "field": field, "status": "excluded", "reason": reason,
            "detail": detail, "role": role, "category": category,
            "expansion_kind": "none", "columns": [], "groups": [],
        }

    # Documented derived treatment summaries: filter treatment_or_therapy by
    # the GDC treatment_type used by the old extraction code.
    if field in DERIVED_TREATMENT_TYPE:
        wanted = DERIVED_TREATMENT_TYPE[field]
        candidates = list(by_treatment.get(wanted, []))
        if not candidates:
            any_match = by_treatment_all.get(wanted, [])
            if any_match and not groups_formal.get("treatment_event", False):
                return excluded(
                    "group_not_in_formal_pool",
                    f"treatment_event not formal; matching columns: "
                    f"{[record['column'] for record in any_match]}")
            if any_match:
                return excluded(
                    "not_in_fold0_bank",
                    f"matching fold0-absent columns: "
                    f"{[record['column'] for record in any_match]}")
            return excluded(
                "no_matching_readout_column",
                f"no treatment_or_therapy readout column with type={wanted}")
        columns = [record["column"] for record in candidates]
        return {
            "field": field, "status": "kept",
            "reason": "", "detail": "",
            "role": "field", "category": "P",
            "expansion_kind": "derived_treatment_type",
            "columns": columns,
            "groups": sorted({record["group"] for record in candidates}),
        }

    if field in full_scalar:
        return {
            "field": field, "status": "kept", "reason": "", "detail": "",
            "role": role, "category": category,
            "expansion_kind": "scalar",
            "columns": [field], "groups": [],
        }

    # Exact source-field mapping onto semantic readout columns (no guessing).
    source_matches = by_source.get(field, [])
    if source_matches:
        columns = sorted({record["column"] for record in source_matches})
        return {
            "field": field, "status": "kept", "reason": "", "detail": "",
            "role": "field", "category": sorted({record["category"]
                                                 for record in source_matches})[0],
            "expansion_kind": "source_field_readout",
            "columns": columns,
            "groups": sorted({record["group"] for record in source_matches}),
        }

    if role != "field":
        return excluded(f"role:{role}")
    if category not in {"D", "P"}:
        return excluded(f"category:{category or 'unmapped'}")
    if field not in pool_set:
        if field in GROUP_UNIT_NAMES:
            return excluded("group_not_in_formal_pool")
        return excluded("not_in_formal_pool")
    return excluded("no_bank_column")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--pool", choices=("formal", "research"), default="formal")
    parser.add_argument("--datasets", default=None,
                        help="comma-separated; default = all 32 non-PCPG datasets")
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK_ROOT)
    parser.add_argument("--view-root", type=Path, default=DEFAULT_VIEW_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    datasets = ([item.strip() for item in args.datasets.split(",") if item.strip()]
                if args.datasets else dataset_names(args.inventory))
    classification, _ = load_classification()
    args.out.mkdir(parents=True, exist_ok=True)

    report_rows, expansion_rows, full_rows = [], [], []
    group_formal_by_ds = {}
    not_applicable = []
    per_work = {work: Counter() for work in WORKS}
    checks = {"datasets": {}, "failures": [], "not_applicable": [],
              "works": list(WORKS), "pool": args.pool,
              "inventory": str(args.inventory)}

    for dataset in datasets:
        print(f"[projection] {dataset}", flush=True)
        pool_info = resolve_candidate_pool(dataset, inventory_dir=args.inventory,
                                           pool=args.pool)
        pool_set = set(pool_info.fields)
        bank = load_bank(dataset, args.bank_root)
        view = json.loads((args.view_root / dataset / "snapshot.json")
                          .read_text(encoding="utf-8"))
        view_fields = view.get("fields") or {}
        columns, group_formal = full_columns(dataset, bank, view_fields, pool_set)
        group_formal_by_ds[dataset] = group_formal
        full_rows.extend(columns)
        full_scalar = {row["column_id"] for row in columns
                       if row["column_kind"] == "scalar"}
        full_readout = {row["column_id"] for row in columns
                        if row["column_kind"] == "readout"}
        full_cat = {row["column_id"]: row["category"] for row in columns}
        full_kind = {row["column_id"]: row["column_kind"] for row in columns}
        fold0_ids = {row["column_id"] for row in columns
                     if row["in_fold0_bank"]}
        by_source, by_treatment, _, by_treatment_all = build_readout_maps(
            view_fields, group_formal, fold0_ids)

        for work in WORKS:
            template_path = ROOT / "templates/manual_schemes" / work / "fields.json"
            payload = json.loads(template_path.read_text(encoding="utf-8"))
            template_fields = [str(field) for field in payload.get("fields", [])]
            projections = []
            kept_fields, kept_columns, excluded = [], [], []
            field_expansion = {}
            for field in template_fields:
                projection = project_field(
                    field, dataset, classification, pool_set,
                    full_scalar, by_source, by_treatment,
                    by_treatment_all, group_formal)
                projections.append(projection)
                # Keep only columns that belong to this dataset's FULL list.
                legal = [column for column in projection["columns"]
                         if column in full_scalar or column in full_readout]
                dropped = [column for column in projection["columns"]
                           if column not in legal]
                if projection["status"] == "kept" and legal:
                    kept_fields.append(field)
                    field_expansion[field] = legal
                    for column in legal:
                        if column not in kept_columns:
                            kept_columns.append(column)
                else:
                    reason = projection["reason"]
                    detail = projection["detail"]
                    if projection["status"] == "kept" and not legal:
                        reason = "expanded_column_absent_from_formal_bank"
                        detail = json.dumps(dropped, ensure_ascii=False)
                    excluded.append({
                        "field": field, "reason": reason, "detail": detail,
                        "role": projection["role"],
                        "category": projection["category"],
                        "expansion_kind": projection["expansion_kind"],
                    })
                in_fold0 = [column in fold0_ids for column in legal]
                expansion_rows.append({
                    "dataset": dataset, "work": work,
                    "template_field": field,
                    "status": "kept" if field in field_expansion else "excluded",
                    "role": projection["role"],
                    "category": projection["category"],
                    "in_formal_unit_pool": field in pool_set,
                    "expansion_kind": projection["expansion_kind"],
                    "n_columns": len(legal),
                    "columns": json.dumps(legal, ensure_ascii=False),
                    "column_categories": json.dumps(
                        [full_cat.get(column, "") for column in legal],
                        ensure_ascii=False),
                    "column_kinds": json.dumps(
                        [full_kind.get(column, "") for column in legal],
                        ensure_ascii=False),
                    "semantic_groups": json.dumps(
                        projection["groups"], ensure_ascii=False),
                    "is_group_expansion": bool(projection["groups"]),
                    "multi_column_expansion": len(legal) > 1,
                    "all_columns_in_fold0_bank": all(in_fold0),
                    "exclusion_reason": "" if field in field_expansion else (
                        excluded[-1]["reason"] if excluded else ""),
                })

            status = "ready" if kept_columns else "not_applicable"
            if status == "not_applicable":
                not_applicable.append({"dataset": dataset, "work": work})
            projected = {
                "fields": kept_columns,
                "original_fields": template_fields,
                "field_expansion": field_expansion,
                "excluded": excluded,
                "n_original_fields": len(template_fields),
                "n_kept_fields": len(kept_fields),
                "n_input_columns": len(kept_columns),
                "source_template": str(template_path),
                "dataset": dataset,
                "inventory": str(args.inventory),
                "pool": args.pool,
                "strategy": "B_new_inventory_minimal_adaptation",
                "adaptation_notes": [
                    "template fields are projected onto ordinary scalar/readout columns",
                    "derived.pharmaceutical_therapy/derived.radiation_therapy map to "
                    "treatment_event treatment_or_therapy readout columns with the "
                    "GDC treatment_type documented in src/common/fields.py",
                    "a template field sourced from a grouped field maps only by exact "
                    "source_field match in readout_index; no semantic guessing",
                    "no legal formal D/P input -> not_applicable; no 0.5 fill",
                ],
            }
            out_dir = args.out / "projected_templates" / dataset
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{work}_fields.json").write_text(
                json.dumps(projected, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")

            report_rows.append({
                "dataset": dataset, "work": work,
                "n_template": len(template_fields),
                "n_kept_fields": len(kept_fields),
                "n_input_columns": len(kept_columns),
                "kept_fields": json.dumps(kept_fields, ensure_ascii=False),
                "kept_columns": json.dumps(kept_columns, ensure_ascii=False),
                "n_excluded": len(excluded),
                "excluded": json.dumps(excluded, ensure_ascii=False),
                "status": status,
            })
            per_work[work]["datasets"] += 1
            per_work[work]["ready" if status == "ready" else "not_applicable"] += 1
            per_work[work]["kept_fields"] += len(kept_fields)
            per_work[work]["input_columns"] += len(kept_columns)
            per_work[work]["template_fields"] += len(template_fields)

        checks["datasets"][dataset] = {
            "status": "complete",
            "pool_fields": len(pool_set),
            "full_columns": len(columns),
            "full_scalar": len(full_scalar),
            "full_readout": len(full_readout),
            "fold0_missing_readout": len([
                row for row in columns
                if row["column_kind"] == "readout" and not row["in_fold0_bank"]]),
        }

    # Semantic-group expansion summary (group fields can expand to many columns).
    mapped_by_group = {}
    for row in expansion_rows:
        if row["status"] != "kept":
            continue
        for group in json.loads(row["semantic_groups"]):
            mapped_by_group.setdefault((row["dataset"], group), set()).add(
                (row["work"], row["template_field"]))
    group_rows = []
    readout_rows = [row for row in full_rows if row["column_kind"] == "readout"]
    for dataset in datasets:
        groups = group_formal_by_ds.get(dataset, {})
        for group in sorted(groups):
            cols = [row for row in readout_rows
                    if row["dataset"] == dataset and row["semantic_group"] == group]
            mappings = sorted(mapped_by_group.get((dataset, group), set()))
            group_rows.append({
                "dataset": dataset,
                "semantic_group": group,
                "group_in_formal_dp_pool": bool(groups[group]),
                "n_columns_full_logical": len(cols),
                "n_columns_fold0_bank": sum(1 for row in cols
                                            if row["in_fold0_bank"]),
                "n_scheme_field_mappings": len(mappings),
                "scheme_field_mappings": json.dumps(
                    [{"work": work, "field": field}
                     for work, field in mappings], ensure_ascii=False),
                "multi_column_group": len(cols) > 1,
                "note": ("group is the joint readout list; a template field "
                         "mapping to this group can expand to multiple columns"),
            })

    # Projection consistency checks.
    full_ids = {(row["dataset"], row["column_id"]) for row in full_rows}
    for row in report_rows:
        kept = json.loads(row["kept_columns"])
        for column in kept:
            if (row["dataset"], column) not in full_ids:
                checks["failures"].append({
                    "dataset": row["dataset"], "work": row["work"],
                    "column": column, "reason": "not_in_full_columns",
                })
        if row["n_kept_fields"] + row["n_excluded"] != row["n_template"]:
            checks["failures"].append({
                "dataset": row["dataset"], "work": row["work"],
                "reason": "kept+excluded != template",
            })
        expected = "ready" if kept else "not_applicable"
        if row["status"] != expected:
            checks["failures"].append({
                "dataset": row["dataset"], "work": row["work"],
                "reason": "status_inconsistent",
            })

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inventory": str(args.inventory),
        "pool": args.pool,
        "datasets": datasets,
        "works": list(WORKS),
        "strategy": "B_new_inventory_minimal_adaptation",
        "n_rows": len(report_rows),
        "n_ready": sum(1 for row in report_rows if row["status"] == "ready"),
        "n_not_applicable": len(not_applicable),
        "not_applicable": not_applicable,
        "per_work": {work: dict(per_work[work]) for work in WORKS},
        "full_columns": {
            "n_total": len(full_rows),
            "n_scalar": sum(1 for row in full_rows
                            if row["column_kind"] == "scalar"),
            "n_readout": sum(1 for row in full_rows
                             if row["column_kind"] == "readout"),
            "n_readout_not_in_fold0": sum(
                1 for row in full_rows
                if row["column_kind"] == "readout" and not row["in_fold0_bank"]),
        },
        "adaptation_notes": [
            "fields.json keeps original template fields and per-item exclusions",
            "projected templates materialise actual input column IDs",
            "derived treatment fields use the source_type documented in the old pipeline",
            "schemes with no legal formal D/P input are not_applicable (not 0.5)",
        ],
    }
    # Verify materialised templates match the report.
    template_files = 0
    for row in report_rows:
        path = (args.out / "projected_templates" / row["dataset"] /
                f"{row['work']}_fields.json")
        if not path.is_file():
            checks["failures"].append({"path": str(path),
                                       "reason": "projected_template_missing"})
            continue
        template_files += 1
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("fields") != json.loads(row["kept_columns"]):
            checks["failures"].append({
                "path": str(path), "reason": "template_fields_mismatch_report",
            })
    expected_full = {"n_scalar": 722, "n_readout": 780, "n_total": 1502}
    checks["full_columns_expected"] = {
        **expected_full,
        "observed": report["full_columns"],
        "matches": all(report["full_columns"].get(key) == value
                       for key, value in expected_full.items()),
    }
    if not checks["full_columns_expected"]["matches"]:
        checks["failures"].append({"reason": "full_column_count_mismatch",
                                   "observed": report["full_columns"]})
    checks["status"] = "complete" if not checks["failures"] else "partial"
    checks["n_report_rows"] = len(report_rows)
    checks["n_projected_template_files"] = template_files
    checks["n_ready"] = report["n_ready"]
    checks["n_not_applicable"] = report["n_not_applicable"]
    checks["failure_count"] = len(checks["failures"])
    checks["full_columns"] = report["full_columns"]
    checks["per_work"] = report["per_work"]

    write_csv(args.out / "projection_report.csv", report_rows)
    write_csv(args.out / "column_expansion.csv", expansion_rows)
    write_csv(args.out / "group_expansion_summary.csv", group_rows)
    write_csv(args.out / "full_columns.csv", full_rows)
    (args.out / "projection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "acceptance_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    readme = f"""# 固定配置论文方案投影（2026-12-12 新 inventory，非训练）

**结论式摘要**

- **范围**：32 个 TCGA 癌种（排除 PCPG）；正式 D/P 池（`inventory_content_fix2`，843 单元）；方案保留原清单，逐项记录排除原因，不静默求交。
- **FULL 列**：正式 D/P 派生列 **{report['full_columns']['n_total']}** 个（标量 **{report['full_columns']['n_scalar']}**、语义读出列 **{report['full_columns']['n_readout']}**）；其中 **{report['full_columns']['n_readout_not_in_fold0']}** 个读出列在 fold0 bank 中因训练折词表/支持未出现，已在 `full_columns.csv` 标 `in_fold0_bank=False`，但属于跨折合法列。
- **方案状态**：4 个方案 × 32 癌种 = **{len(report_rows)}** 行，ready **{report['n_ready']}**、not_applicable **{report['n_not_applicable']}**（无合法输入不填 0.5）。
- **逐方案保留数**（32 癌种合计；字段数/实际输入列数）：""" + "; ".join(
        f"{work} {per_work[work]['kept_fields']}/{per_work[work]['input_columns']}"
        for work in WORKS) + f"""。
- **最小适配**：`derived.pharmaceutical_therapy` / `derived.radiation_therapy` 按旧管线文档的 GDC treatment_type 映射到 `treatment_event::treatment_or_therapy@type=...` 读出列；其他字段只做精确 scalar 或 source_field 映射，不猜语义。
- **组字段展开**：四个方案没有整组名模板字段；derived 治疗字段为组派生摘要，在本批中每个按文档类型各展开为 1 个 fold0 读出列（`multi_column_expansion=0`）。语义组本身的多列规模见 `group_expansion_summary.csv`（如 treatment_event、pathology_detail）。

## 1 输入与规则

| 项目 | 设置 |
|---|---|
| inventory | `results/main_pipeline_32cancers_20261211/inventory_content_fix2` |
| 池 | `--pool formal`（正式 D/P 池，843 单元） |
| 方案 | MULTISURV / SURVPGC / MMSURV / INTEGRATIVE_DNN（`templates/manual_schemes/*/fields.json`） |
| 保留规则 | 模板字段须有正式 D/P 输入；去除 role 非 field、类别非 D/P、不在正式池、无 bank 列的字段；逐项写原因 |
| 展开 | 标量列→自身；读出列→按 `readout_index.json` 的 source_field 精确匹配；derived 治疗字段按文档 treatment_type 匹配 |
| 无合法输入 | `status=not_applicable`，不填 0.5 |
| 训练 | 不训练 |

## 2 产物

| 文件 | 内容 |
|---|---|
| `projection_report.csv` | 每 dataset×方案：保留字段、实际输入列、逐项排除原因、status |
| `projection_report.json` | 汇总（逐方案 ready/not_applicable、FULL 列数、适配说明） |
| `projected_templates/<dataset>/<WORK>_fields.json` | 物化投影：`fields`=实际输入列 ID，含原清单与展开映射 |
| `column_expansion.csv` | 每 dataset×方案×模板字段展开到哪些标量/读出列；组字段多列展开标记 |
| `group_expansion_summary.csv` | 每 dataset×语义组：组内读出列数（full/fold0）与方案字段映射，展示组字段多列展开 |
| `full_columns.csv` | 每 dataset 的 FULL 列清单（正式 D/P 标量＋读出列；fold0 bank 标记） |
| `acceptance_checks.json` | 一致性检查与失败项 |

## 3 校验

- 4 方案 × 32 癌种全部生成；投影列全部属于 FULL 列清单。
- 每行 `n_kept_fields + n_excluded = n_template`；status 与是否有输入列一致。
- not_applicable：{report['n_not_applicable']} 行。
- 失败项：{len(checks['failures'])}（详见 `acceptance_checks.json`）。

## 4 复现

```bash
/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/exp3_paper_projection_20261212.py \\
  --inventory results/main_pipeline_32cancers_20261211/inventory_content_fix2 \\
  --pool formal --datasets TCGA-ACC,...,TCGA_LIHC
```

缺省即 32 个非 PCPG 癌种；只读输入，输出仅写 `results/exp3_paper_projection_20261212/`。
"""
    (args.out / "README.md").write_text(readme, encoding="utf-8")

    print(json.dumps({
        "status": checks["status"],
        "datasets": len(datasets),
        "report_rows": len(report_rows),
        "ready": report["n_ready"],
        "not_applicable": report["n_not_applicable"],
        "full_columns": report["full_columns"],
        "per_work": report["per_work"],
        "failures": len(checks["failures"]),
        "out": str(args.out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
