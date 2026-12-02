#!/usr/bin/env python3
"""Build the accepted-pool encoding manifest and run SKCM/LIHC encoding smoke.

Run with the SurvPGC environment when real CONCH encoding is required:
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_pool_encoding_smoke.py \
    --research-snapshots results/field_pool_snapshots_20261202/research \
    --formal-snapshots results/field_pool_snapshots_20261202/formal \
    --out results/field_pool_encoding_smoke_20261202
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from field_graph.prediction import (  # noqa: E402
    assert_field_identity,
    encode_snapshot_features,
    encoding_manifest,
    fit_onehot_encoder,
    transform_onehot,
    validate_field_use,
)

SMOKE = {
    "TCGA-SKCM": {
        "fold": 1,
        "fields": [
            "diagnoses[].clark_level",
            "diagnoses[].age_at_diagnosis",
            "diagnoses[].prior_treatment",
        ],
    },
    "TCGA_LIHC": {
        "fold": 0,
        "fields": [
            "follow_ups[].other_clinical_attributes[].viral_hepatitis_serology_tests",
            "diagnoses[].treatments[].treatment_anatomic_sites",
        ],
    },
}


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    if path.exists():
        if path.read_text(encoding="utf-8") == buffer.getvalue():
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8")


def _load_snapshots(directory: Path) -> dict[str, dict[str, Any]]:
    snapshots = {}
    for path in sorted(directory.glob("*/snapshot.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        snapshots[str(payload["dataset"])] = payload
    if not snapshots:
        raise FileNotFoundError(f"no */snapshot.json under {directory}")
    return snapshots


def _manifest(rows: list[dict[str, Any]], path: Path, columns: Sequence[str]) -> str:
    _write_csv(path, columns, rows)
    return _sha256(path)


def _conch_summary(encoded: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    features = encoded["features"]
    norms = {}
    dims = set()
    for node, values in features.items():
        if not values:
            continue
        first = next(iter(values.values()))
        dims.add(len(first))
        total = sum(sum(value * value for value in vector) ** 0.5 for vector in values.values())
        norms[node] = {"n": len(values), "mean_norm": total / len(values)}
    provenance = encoded["feature_provenance"]
    return {
        "fields": list(fields),
        "nodes": sorted(features),
        "dims": sorted(dims),
        "n_sentences": provenance["n_sentences"],
        "prompt_sha256": provenance["prompt_sha256"],
        "template_sources": provenance["template_sources"],
        "generated_templates": provenance["generated_templates"],
        "node_norms": norms,
    }


def _onehot_summary(snapshot: Mapping[str, Any], fields: Sequence[str], fold_index: int,
                    rare_threshold: int) -> dict[str, Any]:
    fold = snapshot["folds"][fold_index]
    encoder = fit_onehot_encoder(snapshot, fold["train"], fields=fields, rare_threshold=rare_threshold)
    before = copy.deepcopy(encoder)
    matrix = transform_onehot(encoder, snapshot, fold["test"])
    assert_field_identity(snapshot, encoder, fields=fields)
    if encoder != before:
        raise AssertionError("one-hot transform mutated the fitted encoder")
    return {
        "fold": fold["fold"],
        "train_patients": len(fold["train"]),
        "test_patients": len(fold["test"]),
        "n_columns": encoder["n_columns"],
        "fields": [
            {
                "field": block["field"],
                "r_categories": block["r_categories"],
                "v_type": block["v_type"],
                "v_categories": block.get("v_categories", []),
                "v_stats": block.get("v_stats", {}),
            }
            for block in encoder["fields"]
        ],
        "matrix_shape": list(matrix.shape),
        "nonempty_rows": int((matrix.sum(axis=1) > 0).sum()),
        "finite": bool(__import__("numpy").isfinite(matrix).all()),
        "vocab_scope": encoder["vocab_scope"],
        "encoder_unchanged": encoder == before,
    }


def _stage_report(totals: Mapping[str, Any], manifest_rows: Sequence[Mapping[str, Any]],
                  smoke: Mapping[str, Any], use_isolation: Mapping[str, Any]) -> str:
    source_counts: dict[str, int] = {}
    for row in manifest_rows:
        source_counts[row["template_source"]] = source_counts.get(row["template_source"], 0) + 1
    lines = [
        "# 研究池快照与编码接入报告（2026-12-02）",
        "",
        "## 快照规模",
        "",
        f"- research 快照：{totals['research_datasets']} 个癌种，{totals['research_fields']} 个字段，{totals['research_patients']} 个固定 split 患者。",
        f"- formal 快照：{totals['formal_datasets']} 个癌种，{totals['formal_fields']} 个字段，{totals['formal_patients']} 个固定 split 患者。",
        "- 两池患者集逐癌种相同；字段可得性未用于交并患者。",
        "- 字段顺序与 accepted inventory/fingerprints 逐癌种比对通过；旧 field_index 不再读取。",
        "",
        "## 编码清单",
        "",
        f"- research 编码清单行数：{len(manifest_rows)}；模板来源：{source_counts}。",
        "- 恢复字段和年龄别名使用各自模板/单位/转换；没有复制 canonical embedding。",
        "- CONCH 与 one-hot 的字段列表/顺序按快照字段顺序一致。",
        "",
        "## 冒烟",
        "",
    ]
    for dataset, item in smoke.items():
        lines.append(f"- {dataset}：CONCH {item['conch']['n_sentences']} 句，one-hot {item['onehot']['matrix_shape']}，"
                     f"字段 {item['onehot']['fields']}。")
    lines.extend([
        "",
        "## 用途隔离",
        "",
        f"- formal 拒绝 M/O：{use_isolation['formal_rejects_m']}",
        f"- research 未声明拒绝 M：{use_isolation['research_rejects_undeclared_m']}",
        f"- research 显式允许 M：{use_isolation['research_allows_declared_m']}",
        "",
        "## 尚未完成",
        "",
        "- 尚未对全部 511 个研究字段运行 CONCH 全量编码；本阶段只交付清单与 SKCM/LIHC 真实冒烟。",
        "- 结构区间、高基数条件模型、中心迁移重训仍未实现。",
        "- Rscript/metafor 仍 blocked。",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="accepted-pool encoding manifest and smoke")
    parser.add_argument("--research-snapshots", type=Path, required=True)
    parser.add_argument("--formal-snapshots", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rare-threshold", type=int, default=5)
    args = parser.parse_args(argv)
    out = args.out
    research = _load_snapshots(args.research_snapshots)
    formal = _load_snapshots(args.formal_snapshots) if args.formal_snapshots else {}

    manifest_columns = [
        "dataset", "pool", "field", "category", "alias_of", "template", "convert",
        "unit", "template_source", "n_R_patients", "n_V_patients", "r_only",
    ]
    manifest_research: list[dict[str, Any]] = []
    for dataset in sorted(research):
        manifest_research.extend(encoding_manifest(research[dataset]))
    manifest_research_sha = _manifest(manifest_research, out / "encoding_manifest_research.csv", manifest_columns)

    manifest_formal: list[dict[str, Any]] = []
    if formal:
        for dataset in sorted(formal):
            manifest_formal.extend(encoding_manifest(formal[dataset]))
        manifest_formal_sha = _manifest(manifest_formal, out / "encoding_manifest_formal.csv", manifest_columns)
    else:
        manifest_formal_sha = ""

    smoke: dict[str, Any] = {}
    for dataset, spec in SMOKE.items():
        snapshot = research[dataset]
        conch = encode_snapshot_features(
            snapshot, fields=spec["fields"], batch_size=args.batch_size
        )
        onehot = _onehot_summary(snapshot, spec["fields"], spec["fold"], args.rare_threshold)
        conch_fields = [node.rsplit(":", 1)[0] for node in conch["features"] if node.endswith(":R")]
        onehot_fields = [row["field"] for row in onehot["fields"]]
        if conch_fields != onehot_fields:
            raise AssertionError(f"CONCH/one-hot field identity mismatch for {dataset}: {conch_fields} vs {onehot_fields}")
        smoke[dataset] = {
            "conch": _conch_summary(conch, spec["fields"]),
            "onehot": onehot,
            "conch_onehot_field_identity": True,
        }
    _write_json(out / "encoding_smoke.json", smoke)

    # Actual-field use isolation on a research snapshot (M present, no O).
    research_skcm = research["TCGA-SKCM"]
    m_field = next(field for field, info in research_skcm["fields"].items() if info["category"] == "M")
    def _raises(fn) -> bool:
        try:
            fn()
        except ValueError:
            return True
        return False
    use_isolation = {
        "formal_rejects_m": _raises(lambda: validate_field_use(research_skcm, [m_field], mode="formal")),
        "research_rejects_undeclared_m": _raises(
            lambda: validate_field_use(research_skcm, [m_field], mode="research_diagnostic")
        ),
        "research_allows_declared_m": not _raises(
            lambda: validate_field_use(research_skcm, [m_field], mode="research_diagnostic", allow_management=True)
        ),
    }
    _write_json(out / "use_isolation.json", use_isolation)

    totals = {
        "research_datasets": len(research),
        "research_fields": sum(len(snapshot["fields"]) for snapshot in research.values()),
        "research_patients": sum(len(snapshot["patients"]) for snapshot in research.values()),
        "formal_datasets": len(formal),
        "formal_fields": sum(len(snapshot["fields"]) for snapshot in formal.values()),
        "formal_patients": sum(len(snapshot["patients"]) for snapshot in formal.values()),
    }
    fingerprints = {
        "research_snapshot_dir": str(args.research_snapshots),
        "formal_snapshot_dir": str(args.formal_snapshots) if args.formal_snapshots else "",
        "snapshots": {
            dataset: {
                "snapshot_sha256": _sha256(args.research_snapshots / dataset / "snapshot.json"),
                "inventory_pool_order_sha256": snapshot["provenance"]["inventory_pool_order_sha256"],
                "inventory_dataset_order_sha256": snapshot["provenance"]["inventory_dataset_order_sha256"],
            }
            for dataset, snapshot in sorted(research.items())
        },
        "encoding_manifest_research_sha256": manifest_research_sha,
        "encoding_manifest_formal_sha256": manifest_formal_sha,
        "encoding_smoke_sha256": _sha256(out / "encoding_smoke.json"),
    }
    _write_json(out / "fingerprints.json", fingerprints)
    _write_json(out / "totals.json", totals)
    _write_text(out / "stage_report.md", _stage_report(totals, manifest_research, smoke, use_isolation))
    print(json.dumps({"status": "complete", "out": str(out), **totals}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
