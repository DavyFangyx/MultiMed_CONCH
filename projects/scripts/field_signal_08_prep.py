#!/usr/bin/env python3
"""字段实验 08 准备:记录 bank 指纹 + 字段组引用(直接复用 07 的组文件),无新编码。

只读:
  - 官方 t0 bank 的 field_index.json(重新计算指纹,与 07 的 bank_fingerprint.json 核对)
  - outputs/field_signal/07_modality_background/{ds}/{stage,grade,age,mol}.fields.json(08 直接引用,不改动)

产出 outputs/field_signal/08_pgc_completion/:
  {TCGA-KIRC,TCGA_LIHC}/arm_manifest.json
    {bank_dir, bank_fp, groups: {k: {fields, field_idx, template(指向 07 组文件)}}, arms}
用系统 python3 即可(无第三方依赖)。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "field_signal" / "08_pgc_completion"
INPUT07_ROOT = ROOT / "outputs" / "field_signal" / "07_modality_background"
BANK_SUFFIX = Path("field_bank") / "prompt" / "landmark_0"

DATASETS = ("TCGA-KIRC", "TCGA_LIHC")
GROUPS = ("stage", "grade", "age", "mol")


def bank_fingerprint(fields: list[str]) -> str:
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def arm_specs() -> list[dict]:
    """PG / PGC_full / PGC_k(组文件复用 07)。"""
    specs = [{"arm": "PG", "modality": "survpg_f", "group": None},
             {"arm": "PGC_full", "modality": "survpgc_f", "group": None}]
    for group in GROUPS:
        specs.append({"arm": f"PGC_{group}", "modality": "survpgc_f", "group": group})
    return specs


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        bank_dir = ROOT / "outputs" / ds / BANK_SUFFIX
        index_path = bank_dir / "field_index.json"
        if not index_path.is_file():
            raise SystemExit(f"bank field_index 缺失: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        bank_fields = list(index["fields"])
        fp = bank_fingerprint(bank_fields)

        # 与 07 的指纹留痕核对(bank 自 07 起不得重建)
        fp07_path = INPUT07_ROOT / ds / "bank_fingerprint.json"
        if not fp07_path.is_file():
            raise SystemExit(f"07 指纹缺失: {fp07_path}")
        fp07 = json.loads(fp07_path.read_text(encoding="utf-8"))["bank_fp"]
        if fp != fp07:
            raise SystemExit(f"[{ds}] bank 指纹与 07 不一致: now={fp} fp07={fp07}——bank 已重建,停止")

        spec_map = {}
        for gname in GROUPS:
            tpl_path = INPUT07_ROOT / ds / f"{gname}.fields.json"
            if not tpl_path.is_file():
                raise SystemExit(f"[{ds}] 07 组文件缺失: {tpl_path}")
            gfields = [str(f) for f in json.loads(tpl_path.read_text(encoding="utf-8"))["fields"]]
            missing = [f for f in gfields if f not in bank_fields]
            if missing:
                raise SystemExit(f"[{ds}] 组 {gname} 字段不在 bank: {missing}")
            idx = [bank_fields.index(f) for f in gfields]
            spec_map[gname] = {"fields": gfields, "field_idx": idx,
                               "template": str(tpl_path)}

        manifest = {"bank_dir": str(bank_dir), "bank_fp": fp,
                    "n_fields": len(bank_fields), "groups": spec_map,
                    "arms": arm_specs()}
        out_dir = OUTPUT_ROOT / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "arm_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[prep] {ds}: bank_fp={fp} n_fields={len(bank_fields)} "
              f"groups={ {g: len(v['fields']) for g, v in spec_map.items()} } "
              f"arms={len(manifest['arms'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
