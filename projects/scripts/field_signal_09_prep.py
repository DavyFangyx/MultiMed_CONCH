#!/usr/bin/env python3
"""字段实验 09 输入准备:隔离诊断编码族 bank(只切片现有 t0 prompt bank,不重编码)。

候选名单锁死(字段实验_09_诊断编码冗余.md):
  TCGA-LUSC: diagnoses[].tissue_or_organ_of_origin、diagnoses[].icd_10_code
  TCGA-LAML: diagnoses[].primary_diagnosis、diagnoses[].morphology、diagnoses[].icd_10_code
F* 由 results/single_lm0/univariate/prompt/landmark_0/{dataset}/mlp_clinic_flatten/
field_cindex.csv 的 status=ok、5 折 c_index_mean 在候选内确定;同分按完整 field_path
字典序取第一个。执行前核对该表与参数指纹;不匹配即阻塞,不改用展示排名或重新搜索。

隔离 bank 行序 = 臂序:[F*] + 其余字段(完整 field_path 字典序):
  LUSC 行0=tissue_or_organ_of_origin, 行1=icd_10_code        (源行 17, 10)
  LAML 行0=primary_diagnosis, 行1=icd_10_code, 行2=morphology (源行 8, 6, 7)

产物只写 outputs/field_signal/09_diagnosis_codes/:
  {dataset}/field_bank/prompt/landmark_0/embeddings/pt/{patient}.pt   隔离 bank
  {dataset}/field_bank/prompt/landmark_0/field_index.json             bank 索引
  input_manifest.json                                                 来源/指纹/覆盖/字段统计
  patients.csv                                                        逐患者有效/缺失/提示词
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT.parent, PROJECT_ROOT / "src"):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import numpy as np
import pandas as pd
import torch

DATASETS = [
    {
        "dataset": "TCGA-LUSC",
        "study": "tcga_lusc",
        "candidates": [
            "diagnoses[].tissue_or_organ_of_origin",
            "diagnoses[].icd_10_code",
        ],
        "doc_fstar": ("diagnoses[].tissue_or_organ_of_origin", 0.578709),
    },
    {
        "dataset": "TCGA-LAML",
        "study": "tcga_laml",
        "candidates": [
            "diagnoses[].primary_diagnosis",
            "diagnoses[].morphology",
            "diagnoses[].icd_10_code",
        ],
        "doc_fstar": ("diagnoses[].primary_diagnosis", 0.582890),
    },
]
OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "09_diagnosis_codes"
SRC_TABLE_ROOT = PROJECT_ROOT / "results" / "single_lm0" / "univariate" / "prompt" / "landmark_0"
LABEL_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "metadata"
SPLIT_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_blob(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def template_col(field_path: str) -> str:
    return field_path.replace("[]", "").replace(".", "_") + "_template"


def fail(msg: str) -> int:
    print(f"[prep] 阻塞: {msg}")
    return 2


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = [sys.executable] + sys.argv
    per_dataset = {}

    for spec in DATASETS:
        dataset = spec["dataset"]
        study = spec["study"]
        bank_dir = PROJECT_ROOT / "outputs" / dataset / "field_bank" / "prompt" / "landmark_0"
        src_table_dir = SRC_TABLE_ROOT / dataset / "mlp_clinic_flatten"
        src_csv = src_table_dir / "field_cindex.csv"
        label_csv = LABEL_ROOT / f"{study}.csv"
        split_dir = SPLIT_ROOT / study
        print(f"[prep] === {dataset} ===")

        # ---- 1. 源表核验:候选行齐全、status=ok、5 折 ----
        if not src_csv.is_file():
            return fail(f"源表缺失: {src_csv}")
        table = pd.read_csv(src_csv)
        rows = {}
        for fld in spec["candidates"]:
            hit = table[table["field"] == fld]
            if len(hit) != 1:
                return fail(f"{dataset} 源表字段 {fld} 行数={len(hit)}(须为 1)")
            row = hit.iloc[0]
            if str(row["status"]) != "ok":
                return fail(f"{dataset} 源表 {fld} status={row['status']}(须 ok)")
            per_fold = json.loads(row["per_fold"])
            if len(per_fold) != 5:
                return fail(f"{dataset} 源表 {fld} 折数={len(per_fold)}(须 5)")
            rows[fld] = {
                "field_idx": int(row["field_idx"]),
                "n_fields": int(row["n_fields"]),
                "c_index_mean": float(row["c_index_mean"]),
                "c_index_std": float(row["c_index_std"]),
                "per_fold": [float(x) for x in per_fold],
                "status": str(row["status"]),
            }
        # F*:候选内 c_index_mean 最大;同分按完整 field_path 字典序取第一个
        ranked = sorted(
            spec["candidates"],
            key=lambda f: (-rows[f]["c_index_mean"], f),
        )
        fstar = ranked[0]
        doc_field, doc_value = spec["doc_fstar"]
        if fstar != doc_field:
            return fail(
                f"{dataset} F*={fstar} 与文档 {doc_field} 不符;"
                f" 候选均值={ {f: rows[f]['c_index_mean'] for f in spec['candidates']} }"
            )
        if abs(rows[fstar]["c_index_mean"] - doc_value) > 5e-7:
            return fail(
                f"{dataset} F*={fstar} 均值 {rows[fstar]['c_index_mean']!r} 与文档 "
                f"{doc_value!r} 差 {abs(rows[fstar]['c_index_mean'] - doc_value):.3e} > 5e-7"
            )
        # 其余字段按完整 field_path 字典序(文档:其余 2 个字段按字典序),不按均值
        rest = sorted([f for f in spec["candidates"] if f != fstar], key=lambda f: f)
        bank_order = [fstar] + rest
        print(f"[prep] {dataset} F*={fstar} c={rows[fstar]['c_index_mean']!r} 臂字段序={bank_order}")

        # ---- 2. 源 bank 索引与行位 ----
        index = json.loads((bank_dir / "field_index.json").read_text(encoding="utf-8"))
        if index.get("dataset") != dataset:
            return fail(f"{dataset} bank index dataset={index.get('dataset')}")
        if index.get("embed_dim") != 512:
            return fail(f"{dataset} bank embed_dim={index.get('embed_dim')}(须 512)")
        if index.get("encoder") != "CONCH":
            return fail(f"{dataset} bank encoder={index.get('encoder')}(须 CONCH)")
        fields = list(index["fields"])
        n_fields = len(fields)
        src_row_idx = {}
        for fld in bank_order:
            if fld not in fields:
                return fail(f"{dataset} bank 缺字段 {fld}")
            src_row_idx[fld] = fields.index(fld)
            if src_row_idx[fld] != rows[fld]["field_idx"]:
                return fail(
                    f"{dataset} {fld} bank 行位 {src_row_idx[fld]} != 源表 field_idx "
                    f"{rows[fld]['field_idx']}"
                )
        ckpt = index["ckpt"]
        print(f"[prep] {dataset} bank fields={n_fields} 源行位={src_row_idx}")

        # ---- 3. 读 bank pt:切片 + ID 唯一 + 形状 + 逐字段有效/缺失 ----
        pt_files = sorted((bank_dir / "embeddings" / "pt").glob("*.pt"))
        print(f"[prep] {dataset} bank pt files={len(pt_files)}")
        patients = []
        sliced: dict[str, np.ndarray] = {}
        masks: dict[str, np.ndarray] = {}
        valid_counts = {fld: 0 for fld in bank_order}
        dup = set()
        for path in pt_files:
            pid = path.stem
            if pid in sliced:
                dup.add(pid)
            payload = torch.load(path, map_location="cpu")
            matrix = payload["matrix"].detach().cpu().float()
            mask = payload.get("mask")
            if tuple(matrix.shape) != (n_fields, 512):
                return fail(f"{dataset} {pid} matrix 形状 {tuple(matrix.shape)}(须 {(n_fields, 512)})")
            if pid != payload.get("patient_id"):
                return fail(f"{dataset} {pid} payload patient_id={payload.get('patient_id')}")
            order = [src_row_idx[f] for f in bank_order]
            sliced[pid] = matrix[order].numpy()
            if mask is None:
                m = np.ones(len(bank_order), dtype=bool)
            else:
                m = mask[order].detach().cpu().numpy().astype(bool)
            masks[pid] = m
            for i, fld in enumerate(bank_order):
                if m[i]:
                    valid_counts[fld] += 1
            patients.append(pid)
        if dup:
            return fail(f"{dataset} bank 重复 ID: {sorted(dup)}")
        if len(set(patients)) != len(patients):
            return fail(f"{dataset} bank 患者 ID 不唯一")
        print(f"[prep] {dataset} 患者数={len(patients)} 有效/缺失={valid_counts}")

        # ---- 4. prompts.csv 逐患者提示词核对列存在 ----
        prompts = pd.read_csv(bank_dir / "prompts.csv")
        prompt_by_id: dict[str, dict] = {}
        for fld in bank_order:
            col = template_col(fld)
            if col not in prompts.columns:
                return fail(f"{dataset} prompts.csv 缺列 {col}")
            for pid, text in zip(prompts["patient_id"].astype(str), prompts[col].astype(str)):
                prompt_by_id.setdefault(pid, {})[fld] = text

        # ---- 5. 写隔离 bank ----
        iso_bank_dir = OUT_ROOT / dataset / "field_bank" / "prompt" / "landmark_0"
        iso_pt_dir = iso_bank_dir / "embeddings" / "pt"
        iso_pt_dir.mkdir(parents=True, exist_ok=True)
        for pid in patients:
            payload = {
                "matrix": torch.from_numpy(sliced[pid].astype(np.float32)),
                "mask": torch.from_numpy(masks[pid].astype(bool)),
                "patient_id": pid,
            }
            torch.save(payload, iso_pt_dir / f"{pid}.pt")
        bank_index = {
            "dataset": dataset,
            "fields": bank_order,
            "n_fields": len(bank_order),
            "embed_dim": 512,
            "encoder": "CONCH",
            "ckpt": ckpt,
            "missing_policy": "placeholder_sentence",
            "landmark_policy": "t_hi_le_landmark_time",
            "landmark_time": 0.0,
            "template_sha256": "n/a(隔离实验 bank,非正式模板)",
            "built_at": started,
            "n_patients": len(patients),
            "note": (
                "字段实验 09 隔离 bank:仅诊断编码族候选字段,自 "
                f"{bank_dir} 按原字段顺序切片,编码/模板/转换/缺失占位原样保留。"
                "仅供 outputs/field_signal/09_diagnosis_codes 内两臂使用,不写回正式字段表。"
            ),
            "source_bank": str(bank_dir),
            "source_row_idx": src_row_idx,
        }
        with open(iso_bank_dir / "field_index.json", "w", encoding="utf-8") as f:
            json.dump(bank_index, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"[prep] {dataset} 隔离 bank 已写 {iso_bank_dir}")

        # ---- 6. patients.csv ----
        patient_rows = []
        for pid in patients:
            row = {"patient_id": pid}
            for fld in bank_order:
                row[f"{fld}__valid"] = bool(masks[pid][bank_order.index(fld)])
                row[f"{fld}__prompt"] = prompt_by_id.get(pid, {}).get(fld)
            patient_rows.append(row)
        pd.DataFrame(patient_rows).to_csv(OUT_ROOT / f"patients__{dataset}.csv", index=False)

        # ---- 7. label / split 覆盖与每折人数、事件数 ----
        label = pd.read_csv(label_csv)
        event_by_id = dict(zip(label["case_id"].astype(str), label["censorship"].astype(int) == 0))
        label_ids = set(label["case_id"].astype(str))
        if label["case_id"].duplicated().any():
            return fail(f"{dataset} label case_id 有重复")
        split_ids: set[str] = set()
        fold_rows = []
        for fold in range(5):
            df = pd.read_csv(split_dir / f"splits_{fold}.csv")
            train = df["train"].dropna().astype(str).tolist()
            val = df["val"].dropna().astype(str).tolist()
            if len(train) != len(set(train)) or len(val) != len(set(val)):
                return fail(f"{dataset} fold {fold} split 列内有重复")
            if set(train) & set(val):
                return fail(f"{dataset} fold {fold} train/val 重叠")
            split_ids.update(train + val)
            fold_rows.append(
                {
                    "fold": fold,
                    "n_train": len(train),
                    "n_train_events": int(sum(event_by_id.get(p, False) for p in train)),
                    "n_val": len(val),
                    "n_val_events": int(sum(event_by_id.get(p, False) for p in val)),
                }
            )
        not_covered = sorted(label_ids - split_ids)
        extra = sorted(split_ids - label_ids)
        if not_covered or extra:
            return fail(
                f"{dataset} split/label 差集非空: label 未覆盖={not_covered[:10]} 多出={extra[:10]}"
            )
        if set(patients) != label_ids:
            return fail(
                f"{dataset} bank 患者集 != label 患者集: 差 "
                f"{sorted(set(patients) ^ label_ids)[:10]}"
            )
        print(f"[prep] {dataset} split 覆盖 label 全量={len(label_ids)}; folds={fold_rows}")

        # ---- 8. 指纹 ----
        sliced_blobs = {}
        for i, fld in enumerate(bank_order):
            blob = b"".join(
                hashlib.sha256(pid.encode()).digest() + sliced[pid][i].astype("<f4").tobytes()
                for pid in patients
            )
            sliced_blobs[fld] = sha256_blob(blob)
        iso_files = sorted(iso_pt_dir.glob("*.pt"))
        iso_blob = b"".join(sha256_file(p).encode() for p in iso_files)
        split_sha = {
            f"splits_{f}.csv": sha256_file(split_dir / f"splits_{f}.csv") for f in range(5)
        }
        per_dataset[dataset] = {
            "dataset": dataset,
            "study": study,
            "fstar": fstar,
            "fstar_source_row": rows[fstar],
            "source_table": {
                "field_cindex_csv": str(src_csv),
                "run_config_json": str(src_table_dir / "run_config.json"),
                "candidate_rows": rows,
                "sha256": {
                    "field_cindex_csv": sha256_file(src_csv),
                    "run_config_json": sha256_file(src_table_dir / "run_config.json"),
                },
            },
            "bank": {
                "source_bank": str(bank_dir),
                "fields": fields,
                "n_fields": n_fields,
                "embed_dim": 512,
                "encoder": "CONCH",
                "ckpt": ckpt,
                "isolated_bank": str(iso_bank_dir),
                "bank_order": bank_order,
                "src_row_idx": src_row_idx,
            },
            "arms": {
                "arm_A": {"fields": [fstar], "rows": [0]},
                "arm_B": {"fields": bank_order, "rows": list(range(len(bank_order)))},
            },
            "per_field_valid": {
                fld: {"n_valid": valid_counts[fld], "n_missing": len(patients) - valid_counts[fld]}
                for fld in bank_order
            },
            "fold_coverage": fold_rows,
            "split_coverage": {
                "n_label_patients": len(label_ids),
                "n_covered_by_splits": len(split_ids),
                "not_covered": not_covered,
                "extra": extra,
            },
            "label": {
                "csv": str(label_csv),
                "n_patients": len(label_ids),
                "n_events": int(sum(event_by_id.values())),
                "sha256": sha256_file(label_csv),
            },
            "sha256": {
                "source_bank_field_index": sha256_file(bank_dir / "field_index.json"),
                "source_prompts_csv": sha256_file(bank_dir / "prompts.csv"),
                "sliced_rows_blob": sliced_blobs,
                "isolated_bank_pt_manifest": sha256_blob(iso_blob),
                "split_files": split_sha,
            },
            "patients_csv": str(OUT_ROOT / f"patients__{dataset}.csv"),
        }
        print(f"[prep] {dataset} 核验与切片完成")

    manifest = {
        "experiment": "09_diagnosis_codes",
        "built_at": started,
        "prep_command": cmd,
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "datasets": per_dataset,
    }
    manifest_path = OUT_ROOT / "input_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    print(f"[prep] manifest -> {manifest_path}")
    print("[prep] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
