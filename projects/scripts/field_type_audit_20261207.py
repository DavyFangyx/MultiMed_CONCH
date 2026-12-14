#!/usr/bin/env python3
"""Read-only audit: official field type vs actual fitted type, 12-cancer research pool.

For every actual research unit (511 expected) records:
- official GDC type (gdc_clinical_dictionary + load_official_field_meta) and
  the official numeric flag (_is_numeric_type);
- observed V evidence (support count, unique values after the real
  _field_value_for_onehot normalization, examples, all-numeric check with the
  same to_numeric used by fit_onehot_encoder, constant flag);
- structure-graph side (nodes.csv: representation / boundaries / schema_type;
  numeric fields with <=5 unique values keep original_discrete by rule and
  that is NOT a type conflict);
- current one-hot fitted v_type per fold (fit_onehot_encoder re-run on each
  fold's training patients with the real function, rare_threshold=5) plus the
  materialized bank encoder v_type for comparison.

No training, no writes to any formal product, no rule changes.  Verdicts only
flag disagreements with concrete evidence; absence of evidence is recorded as
undeterminable, never as "official wrong" or "code wrong".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.types import to_numeric  # noqa: E402
from discovery.field_bank_spec import (  # noqa: E402
    _is_numeric_type,
    load_official_field_meta,
)
from field_graph.prediction import (  # noqa: E402
    _field_value_for_onehot,
    fit_onehot_encoder,
)

DATASETS = [
    "TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
    "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
    "TCGA-STAD", "TCGA_LIHC",
]
SNAPSHOT_ROOT = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "research"
STRUCTURE_ROOT = ROOT / "results" / "field_structure_pairwise_20261203_rstate_research"
BANK_ROOT = (ROOT / "outputs")  # {DS}/field_bank/onehot_inventory/.../rv2/research/fold{k}
OUT_ROOT = ROOT / "results" / "field_type_audit_20261207"

MAIN_COLUMNS = [
    "dataset", "field", "category", "official_type", "official_numeric",
    "official_has_enum", "v_support_n", "v_unique_values", "v_examples",
    "v_all_numeric", "v_constant", "onehot_v_type_by_fold", "onehot_cross_fold_variation",
    "bank_encoder_v_type_matches_refit", "structure_v_representation",
    "structure_v_boundaries", "structure_schema_type", "verdict", "note",
]


def _join_values(values):
    return [_field_value_for_onehot(v) for v in values]


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []
    log_lines.append("field_type_audit_20261207 start")
    official = load_official_field_meta()
    main_rows: list[dict] = []
    disagree_rows: list[dict] = []
    total_units = 0
    for dataset in DATASETS:
        snap_path = SNAPSHOT_ROOT / dataset / "snapshot.json"
        if not snap_path.is_file():
            raise FileNotFoundError(f"missing research snapshot: {snap_path}")
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
        patients = [str(p) for p in snapshot["patients"]]
        nodes = snapshot["nodes"]
        fields_meta = snapshot["fields"]
        folds = snapshot.get("folds") or []
        structure_path = STRUCTURE_ROOT / dataset / "nodes.csv"
        structure = pd.read_csv(structure_path)
        structure_by = {}
        for _, row in structure.iterrows():
            structure_by[(str(row["field"]), str(row["channel"]))] = row
        bank_fold_types: dict[int, dict[str, str]] = {}
        bank_ok = True
        for fold in range(5):
            bank_path = (BANK_ROOT / dataset / "field_bank" / "onehot_inventory"
                         / "field-pool-inventory-2026-12-02-rstate" / "rv2"
                         / "research" / f"fold{fold}" / "landmark_0"
                         / "metadata" / "encoder.json")
            if not bank_path.is_file():
                bank_ok = False
                continue
            payload = json.loads(bank_path.read_text(encoding="utf-8"))
            encoder = payload.get("encoder") or {}
            bank_fold_types[fold] = {
                str(b["field"]): str(b.get("v_type", "none"))
                for b in encoder.get("fields", [])
            }
        if not bank_ok:
            log_lines.append(f"[warn] {dataset}: some fold bank encoders missing; "
                             "bank comparison partial")
        for field, meta in snapshot["fields"].items():
            if meta.get("category") == "O":
                continue
            total_units += 1
            node = nodes[field]
            v_map = node.get("V") or {}
            v_values = [v_map[pid] for pid in patients if pid in v_map]
            joined = _join_values(v_values)
            unique = sorted({str(v) for v in joined})
            all_numeric = bool(joined) and all(
                to_numeric(v) is not None for v in joined
            )
            official_type = str(official.get(field, {}).get("type") or "")
            # official enum detection: dictionary 'type' text contains 'enum'
            has_enum = "enum" in {t.strip().lower() for t in official_type.split("|")}
            # structure side
            v_row = structure_by.get((field, "V"))
            r_row = structure_by.get((field, "R"))
            # one-hot per fold with the real current function
            fold_types = []
            for fold_info in folds:
                train_ids = [str(p) for p in fold_info.get("train", [])]
                encoder = fit_onehot_encoder(snapshot, train_ids, fields=[field],
                                             rare_threshold=5)
                block = encoder["fields"][0]
                fold_types.append(str(block.get("v_type", "none")))
            unique_fold_types = sorted(set(fold_types))
            fold_summary = ", ".join(
                f"{t}:{fold_types.count(t)}" for t in unique_fold_types
            )
            cross_fold_variation = len(unique_fold_types) > 1
            bank_match = True
            for fold, v_type in enumerate(fold_types):
                bank_type = (bank_fold_types.get(fold) or {}).get(field)
                if bank_type is not None and bank_type != v_type:
                    bank_match = False
                    break
            # verdict
            verdict = "一致"
            note = ""
            official_numeric = _is_numeric_type(official_type)
            if not v_values:
                verdict = "不可判断"
                note = "无观测V(训练V全无);v_type=none属不可判断,非类型错误"
            elif official_type == "":
                verdict = "待判定"
                note = "官方类型缺失(字典/映射无该字段条目)"
            elif official_numeric:
                if not all_numeric:
                    verdict = "分歧-官方数值/实测含非数值"
                    note = "官方integer/number,但观测V含不可to_numeric值(多值串或文本混入)"
                elif cross_fold_variation:
                    verdict = ("折间支持变化" if "none" in fold_types
                               else "分歧-跨折判型不一致")
                    note = f"当前fit_onehot_encoder各折v_type不同: {fold_summary}"
            else:
                if has_enum and all_numeric:
                    verdict = "官方枚举/编码按连续"
                    note = ("官方enum(字典枚举值形如1988/1995/2009),实测全数字,"
                            "当前fit_onehot_encoder判continuous;数字枚举按连续编码属"
                            "当前逻辑口径,是否改为类别/有序编码待用户裁定,不自动定级")
                elif all_numeric:
                    verdict = "分歧-官方非数值/实测全数值"
                    note = ("官方类型非numeric(string等),但全部观测V可to_numeric"
                            "(可能数字枚举或计数;不自动定级,也不据字典顺序定序)")
                elif cross_fold_variation:
                    verdict = ("折间支持变化" if "none" in fold_types
                               else "分歧-跨折判型不一致")
                    note = f"当前fit_onehot_encoder各折v_type不同: {fold_summary}"
            if all_numeric and len(unique) == 1:
                note = (note + "; " if note else "") + "观测V为常数(判型依据弱,样本不足)"
                if verdict == "一致":
                    verdict = "待判定"
            if cross_fold_variation and "none" in fold_types:
                note = (note + "; " if note else "") + (
                    "某折训练患者V全无(v_type=none),属样本边界效应,"
                    "非代码误判")
            row = {
                "dataset": dataset,
                "field": field,
                "category": meta.get("category", ""),
                "official_type": official_type,
                "official_numeric": bool(_is_numeric_type(official_type)),
                "official_has_enum": has_enum,
                "v_support_n": len(v_values),
                "v_unique_values": len(unique),
                "v_examples": " | ".join(unique[:3]),
                "v_all_numeric": all_numeric,
                "v_constant": len(unique) <= 1,
                "onehot_v_type_by_fold": fold_summary,
                "onehot_cross_fold_variation": cross_fold_variation,
                "bank_encoder_v_type_matches_refit": bank_match,
                "structure_v_representation": str(v_row["representation"])
                if v_row is not None else "",
                "structure_v_boundaries": str(v_row["boundaries"])
                if v_row is not None else "",
                "structure_schema_type": str(v_row["schema_type"])
                if v_row is not None else "",
                "verdict": verdict,
                "note": note,
            }
            main_rows.append(row)
            if verdict not in ("一致", "不可判断"):
                disagree_rows.append(row)
        log_lines.append(f"{dataset}: {len(snapshot['fields'])} fields processed")
    main_df = pd.DataFrame(main_rows, columns=MAIN_COLUMNS)
    main_df.to_csv(OUT_ROOT / "Main_字段类型核对.csv", index=False,
                   encoding="utf-8-sig")
    disagree_df = pd.DataFrame(disagree_rows, columns=MAIN_COLUMNS)
    disagree_df.to_csv(OUT_ROOT / "Main_判型分歧.csv", index=False,
                       encoding="utf-8-sig")
    # per-dataset disagreement raw-value evidence
    evidence_dir = OUT_ROOT / "补充证据"
    evidence_dir.mkdir(exist_ok=True)
    for dataset in DATASETS:
        sub = [r for r in disagree_rows if r["dataset"] == dataset]
        if not sub:
            continue
        snap = json.loads(
            (SNAPSHOT_ROOT / dataset / "snapshot.json").read_text(encoding="utf-8"))
        rows = []
        for r in sub:
            node = snap["nodes"][r["field"]]
            v_map = node.get("V") or {}
            values = _join_values([v_map[p] for p in snap["patients"]
                                   if p in v_map])
            rows.append({
                "field": r["field"], "verdict": r["verdict"],
                "official_type": r["official_type"],
                "n_values": len(values),
                "unique_values": " | ".join(sorted({str(v) for v in values})[:30]),
            })
        pd.DataFrame(rows).to_csv(evidence_dir / f"{dataset}_分歧原值.csv",
                                  index=False, encoding="utf-8-sig")
    counts = main_df["verdict"].value_counts().to_dict()
    log_lines.append(f"total units: {total_units}")
    log_lines.append(f"verdict counts: {counts}")
    log_lines.append("field_type_audit_20261207 done")
    (OUT_ROOT / "audit.log").write_text("\n".join(log_lines) + "\n",
                                        encoding="utf-8")
    print(f"total units: {total_units}")
    print(f"verdict counts: {counts}")
    print(f"disagreement rows: {len(disagree_rows)}")
    for r in disagree_rows[:15]:
        print(f"  {r['dataset']} {r['field']} [{r['verdict']}] {r['note'][:80]}")
    print(f"outputs written to {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
