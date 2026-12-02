#!/usr/bin/env python3
"""字段实验 07 准备:写字段组 fields.json + 指纹 + 臂清单。只读官方 t0 bank,不重编码。

产出 outputs/field_signal/07_modality_background/:
  {TCGA-KIRC,TCGA_LIHC}/{stage,grade,age,mol}.fields.json   ({"fields": [...]},行序=bank 行序)
  {TCGA-KIRC,TCGA_LIHC}/bank_fingerprint.json               (bank 字段表指纹 + sha256)
  {TCGA-KIRC,TCGA_LIHC}/arm_manifest.json                   (臂 -> 模态/字段组/设备)
用系统 python3 即可(无第三方依赖)。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "field_signal" / "07_modality_background"
BANK_SUFFIX = Path("field_bank") / "prompt" / "landmark_0"

# 组定义(07 文档):LIHC 肝炎字段已被实验 06 占用,第 4 组用分子检验组
GROUPS = {
    "TCGA-KIRC": {
        "stage": [
            "diagnoses[].ajcc_pathologic_stage",
            "diagnoses[].ajcc_pathologic_t",
            "diagnoses[].ajcc_pathologic_n",
            "diagnoses[].ajcc_pathologic_m",
            "diagnoses[].ajcc_staging_system_edition",
        ],
        "grade": ["diagnoses[].tumor_grade"],
        "age": ["demographic.age_at_index"],
        "mol": [
            "follow_ups[].molecular_tests[].laboratory_test",
            "follow_ups[].molecular_tests[].test_result",
        ],
    },
    "TCGA_LIHC": {
        "stage": [
            "diagnoses[].ajcc_pathologic_stage",
            "diagnoses[].ajcc_pathologic_t",
            "diagnoses[].ajcc_pathologic_n",
            "diagnoses[].ajcc_pathologic_m",
            "diagnoses[].ajcc_staging_system_edition",
        ],
        "grade": ["diagnoses[].tumor_grade"],
        "age": ["demographic.age_at_index"],
        "mol": [
            "follow_ups[].molecular_tests[].laboratory_test",
            "follow_ups[].molecular_tests[].test_value",
            "follow_ups[].molecular_tests[].test_units",
        ],
    },
}

# 臂 = 组 k 时 {"C", "PC", "GC"};基础臂 P/G 无字段组
def arm_specs() -> dict:
    specs = {}
    for ds in GROUPS:
        specs[ds] = [{"arm": "P", "modality": "survp_f", "group": None},
                     {"arm": "G", "modality": "survg_f", "group": None}]
        for group in ("stage", "grade", "age", "mol"):
            specs[ds].append({"arm": f"C_{group}", "modality": "mlp_clinic_flatten", "group": group})
            specs[ds].append({"arm": f"PC_{group}", "modality": "survpc_f", "group": group})
            specs[ds].append({"arm": f"GC_{group}", "modality": "survgc_f", "group": group})
    return specs


def bank_fingerprint(fields: list[str]) -> str:
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_all = {}
    for ds, groups in GROUPS.items():
        bank_dir = ROOT / "outputs" / ds / BANK_SUFFIX
        index_path = bank_dir / "field_index.json"
        if not index_path.is_file():
            raise SystemExit(f"bank field_index 缺失: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        bank_fields = list(index["fields"])
        fp = bank_fingerprint(bank_fields)
        out_dir = OUTPUT_ROOT / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bank_fingerprint.json").write_text(
            json.dumps({"bank_dir": str(bank_dir), "bank_fp": fp,
                        "n_fields": len(bank_fields), "fields": bank_fields},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        spec_map = {}
        for gname, gfields in groups.items():
            missing = [f for f in gfields if f not in bank_fields]
            if missing:
                raise SystemExit(f"[{ds}] 组 {gname} 字段不在 bank: {missing}")
            # 按 bank 原行序排列(03 口径:保留原字段顺序)
            gfields = sorted(gfields, key=bank_fields.index)
            order = [bank_fields.index(f) for f in gfields]
            assert order == sorted(order), f"[{ds}] {gname} 行序非单调: {order}"
            (out_dir / f"{gname}.fields.json").write_text(
                json.dumps({"fields": gfields}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
            spec_map[gname] = {"fields": gfields, "field_idx": order}
        manifest_all[ds] = {"bank_dir": str(bank_dir), "bank_fp": fp,
                            "groups": spec_map, "arms": arm_specs()[ds]}
        (out_dir / "arm_manifest.json").write_text(
            json.dumps(manifest_all[ds], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"[prep] {ds}: bank_fp={fp} n_fields={len(bank_fields)} "
              f"groups={ {g: len(v['fields']) for g, v in spec_map.items()} } "
              f"arms={len(manifest_all[ds]['arms'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
