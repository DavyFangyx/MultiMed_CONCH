#!/usr/bin/env python3
"""字段实验 03 输入准备:隔离 bank [Z(TSS token), F(参考范围下限切片)]。

运行环境:conch env python(自带 torch+conch 可编辑安装),PYTHONPATH 需含
REPO_ROOT(CONCH-main,提供 conch 包)与 PROJECT_ROOT/src(common/discovery)。

产物只写 outputs/field_signal/03_reference_range/:
  TCGA_LIHC/field_bank/prompt/landmark_0/embeddings/pt/{patient}.pt  隔离 2 字段 bank
  TCGA_LIHC/field_bank/prompt/landmark_0/field_index.json            bank 索引
  input_manifest.json                                                来源/指纹/中心统计
  patients.csv                                                       逐患者核验表
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SRC = PROJECT_ROOT / "src"

for path in (REPO_ROOT, SRC):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import numpy as np
import pandas as pd
import torch

from common.clinical_io import load_clinical_cases
from common.fields import unique_join
from common.patient_set import restrict_cases_to_label_patients
from discovery.field_bank import _lazy_import_conch
from discovery.landmark import resolve_landmark, slot_passes_landmark

DATASET = "TCGA_LIHC"
STUDY = "tcga_lihc"
BANK_DIR = PROJECT_ROOT / "outputs" / DATASET / "field_bank" / "prompt" / "landmark_0"
F_FIELD = "follow_ups[].molecular_tests[].blood_test_normal_range_lower"
F_OUT_COL = "follow_ups_molecular_tests_blood_test_normal_range_lower_template"
Z_FIELD = "field_signal_03_tss_code"
Z_PROMPT = "The tissue source site code is {}."
OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "03_reference_range"
ISO_BANK_DIR = OUT_ROOT / DATASET / "field_bank" / "prompt" / "landmark_0"
ISO_PT_DIR = ISO_BANK_DIR / "embeddings" / "pt"
LABEL_CSV = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "datasets_csv" / "metadata" / f"{STUDY}.csv"
SPLIT_DIR = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv" / STUDY
RAW_JSON = PROJECT_ROOT / "ClinicDatasets" / "gdc_clinical" / "raw_json" / "TCGA-LIHC.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_blob(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def parse_tss(patient_id: str) -> str | None:
    parts = str(patient_id).split("-")
    if len(parts) != 3 or parts[0] != "TCGA" or len(parts[1]) != 2:
        return None
    return parts[1]


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = [sys.executable] + sys.argv

    # ---- 1. bank 索引核验:F 的位号与字段名 ----
    index = json.loads((BANK_DIR / "field_index.json").read_text(encoding="utf-8"))
    fields = list(index["fields"])
    assert index["dataset"] == DATASET, index["dataset"]
    assert index["embed_dim"] == 512, index["embed_dim"]
    assert index["encoder"] == "CONCH", index["encoder"]
    f_idx = fields.index(F_FIELD)
    print(f"[prep] bank fields={len(fields)} F field idx={f_idx} embed_dim={index['embed_dim']}")
    ckpt = index["ckpt"]

    # ---- 2. 读 bank pt:F 行切片 + ID 唯一性 ----
    pt_files = sorted((BANK_DIR / "embeddings" / "pt").glob("*.pt"))
    print(f"[prep] bank pt files={len(pt_files)}")
    patients = []
    f_rows: dict[str, np.ndarray] = {}
    f_valid: dict[str, bool] = {}
    dup = set()
    for path in pt_files:
        pid = path.stem
        if pid in f_rows:
            dup.add(pid)
        payload = torch.load(path, map_location="cpu")
        matrix = payload["matrix"].detach().cpu().float()
        mask = payload.get("mask")
        assert tuple(matrix.shape) == (len(fields), 512), (pid, tuple(matrix.shape))
        if pid != payload.get("patient_id"):
            raise ValueError(f"patient_id 不一致: 文件名 {pid} vs payload {payload.get('patient_id')}")
        f_rows[pid] = matrix[f_idx].numpy()
        if mask is None:
            f_valid[pid] = True
        else:
            f_valid[pid] = bool(mask[f_idx].item())
        patients.append(pid)
    if dup:
        print(f"[prep] 重复 ID: {sorted(dup)}")
        return 2
    print(f"[prep] 患者数={len(patients)} 唯一={len(set(patients))}")

    # ---- 3. TSS 解析:无法解析即数据问题,列出后停止 ----
    tss_map: dict[str, str] = {}
    bad_ids = []
    for pid in patients:
        tss = parse_tss(pid)
        if tss is None:
            bad_ids.append(pid)
        else:
            tss_map[pid] = tss
    if bad_ids:
        print(f"[prep] 无法解析 TSS 的 patient_id ({len(bad_ids)}): {sorted(bad_ids)}")
        print("[prep] 按协议:数据问题,列出后停止,不猜中心。")
        return 2
    n_codes = len(set(tss_map.values()))
    print(f"[prep] TSS 解析 OK,唯一中心代码数={n_codes}")
    if n_codes < 2:
        print("[prep] Z 没有变异,不能声称已检验中心代理命题。")
        return 2

    # ---- 4. 临床病例:label 患者集(与 bank 同一口径) + F 来源槽位记录 ----
    cases = load_clinical_cases([str(RAW_JSON)])
    cases, _ = restrict_cases_to_label_patients(cases, DATASET, analyzer_dir=PROJECT_ROOT / "Clinic_Analyzer")
    case_by_id = {str(c.get("submitter_id", "")).strip(): c for c in cases}
    missing_cases = [pid for pid in patients if pid not in case_by_id]
    if missing_cases:
        print(f"[prep] bank 患者无临床病例 ({len(missing_cases)}): {sorted(missing_cases)}")
        return 2

    prompts = pd.read_csv(BANK_DIR / "prompts.csv")
    prompt_by_id = dict(zip(prompts["patient_id"].astype(str), prompts[F_OUT_COL].astype(str)))

    provenance: dict[str, list[dict]] = {}
    prompt_mismatch = []
    for pid in patients:
        case = case_by_id[pid]
        landmark_state = resolve_landmark(case, True, landmark_time=0.0)
        slots = (landmark_state.get("slots") or {}).get("follow_ups_molecular_tests") or []
        rows = []
        for i, slot in enumerate(slots, start=1):
            if not slot_passes_landmark(slot, landmark_state):
                continue
            obj = slot.get("obj") or {}
            lower = obj.get("blood_test_normal_range_lower")
            rows.append(
                {
                    "slot": i,
                    "record_hi": slot.get("record_hi"),
                    "laboratory_test": obj.get("laboratory_test"),
                    "test_units": obj.get("test_units"),
                    "blood_test_normal_range_lower": lower,
                    "test_value": obj.get("test_value"),
                    "normal_range_upper": obj.get("blood_test_normal_range_upper"),
                }
            )
        provenance[pid] = rows
        expect = prompt_by_id.get(pid)
        if expect is None:
            prompt_mismatch.append((pid, "no prompt row"))
            continue
        recomputed = unique_join(
            [r["blood_test_normal_range_lower"] for r in rows if r["blood_test_normal_range_lower"] is not None],
            fallback="not reported",
        )
        expect_filled = "The lower limit of the normal blood test range is {}.".format(recomputed)
        if expect_filled != expect:
            prompt_mismatch.append((pid, expect, expect_filled))
    if prompt_mismatch:
        print(f"[prep] F 来源槽位复算与 prompts.csv 不一致 ({len(prompt_mismatch)}):")
        for row in prompt_mismatch[:10]:
            print("   ", row)
        return 2
    print("[prep] F 来源槽位复算与 prompts.csv 全量一致(372/372)")

    # ---- 5. Z token 编码:与 bank 相同 CONCH checkpoint/tokenizer/embed_cls=False/L2 ----
    torch_conch, create_model_from_pretrained, get_tokenizer = _lazy_import_conch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[prep] 编码设备={device} ckpt={ckpt}")
    model, _ = create_model_from_pretrained(model_cfg="conch_ViT-B-16", checkpoint_path=ckpt)
    model = model.to(device).eval()
    tokenizer = get_tokenizer()
    z_prompts = [Z_PROMPT.format(tss_map[pid]) for pid in patients]
    encoded = tokenizer(z_prompts, padding=True, truncation=True, return_tensors="pt")
    tokens = encoded["input_ids"]
    with torch.inference_mode():
        feats = model.encode_text(tokens.to(device), embed_cls=False)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    z_matrix = feats.cpu().float().numpy()
    assert z_matrix.shape == (len(patients), 512), z_matrix.shape
    print(f"[prep] Z token 编码完成 shape={z_matrix.shape}")

    # ---- 6. 写隔离 bank + 索引 + 逐患者表 ----
    ISO_PT_DIR.mkdir(parents=True, exist_ok=True)
    for pid, z_vec in zip(patients, z_matrix):
        payload = {
            "matrix": torch.from_numpy(np.stack([z_vec, f_rows[pid]], axis=0).astype(np.float32)),
            "mask": torch.tensor([True, f_valid[pid]], dtype=torch.bool),
            "patient_id": pid,
        }
        torch.save(payload, ISO_PT_DIR / f"{pid}.pt")

    bank_index = {
        "dataset": DATASET,
        "fields": [Z_FIELD, F_FIELD],
        "n_fields": 2,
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
            "字段实验 03 隔离 bank:行 0=Z(TSS 组织来源中心代理 token,提示词固定 "
            "'The tissue source site code is {}.',embed_cls=False,L2);"
            "行 1=F(blood_test_normal_range_lower,自 outputs/TCGA_LIHC/field_bank/prompt/"
            "landmark_0 行 23 切片,聚合/模板/转换/缺失占位原样保留)。"
            "仅供 outputs/field_signal/03_reference_range 内两臂使用,不写回正式字段表。"
        ),
        "source_bank": str(BANK_DIR),
        "source_f_field_idx": f_idx,
    }
    with open(ISO_BANK_DIR / "field_index.json", "w", encoding="utf-8") as f:
        json.dump(bank_index, f, ensure_ascii=False, indent=2)
        f.write("\n")

    patient_rows = []
    prov_rows = []
    for pid in patients:
        patient_rows.append(
            {
                "patient_id": pid,
                "tss": tss_map[pid],
                "f_valid": f_valid[pid],
                "f_prompt": prompt_by_id.get(pid),
                "f_n_slots": len(provenance[pid]),
            }
        )
        for row in provenance[pid]:
            prov_rows.append({"patient_id": pid, **row})
    pd.DataFrame(patient_rows).to_csv(OUT_ROOT / "patients.csv", index=False)
    pd.DataFrame(prov_rows).to_csv(OUT_ROOT / "f_provenance.csv", index=False)

    # ---- 7. 中心统计(患者数/事件数/F 有效缺失)+ split 覆盖 ----
    label = pd.read_csv(LABEL_CSV)
    event_by_id = dict(zip(label["case_id"].astype(str), label["censorship"].astype(int) == 0))
    center_stats = {}
    for pid in patients:
        tss = tss_map[pid]
        row = center_stats.setdefault(tss, {"n_patients": 0, "n_events": 0, "f_valid": 0, "f_missing": 0})
        row["n_patients"] += 1
        if event_by_id.get(pid, False):
            row["n_events"] += 1
        if f_valid[pid]:
            row["f_valid"] += 1
        else:
            row["f_missing"] += 1
    center_stats = OrderedDict(sorted(center_stats.items()))

    split_ids: set[str] = set()
    fold_rows = []
    for fold in range(5):
        df = pd.read_csv(SPLIT_DIR / f"splits_{fold}.csv")
        train = df["train"].dropna().astype(str).tolist()
        val = df["val"].dropna().astype(str).tolist()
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
    label_ids = set(label["case_id"].astype(str))
    not_covered = sorted(label_ids - split_ids)
    covered = sorted(label_ids & split_ids)
    print(f"[prep] split 覆盖: label={len(label_ids)} 覆盖={len(covered)} 未覆盖={len(not_covered)}")

    # ---- 8. 指纹 ----
    z_blob = b"".join(
        hashlib.sha256(pid.encode()).digest() + z_vec.astype("<f4").tobytes()
        for pid, z_vec in zip(patients, z_matrix)
    )
    f_blob = b"".join(
        hashlib.sha256(pid.encode()).digest() + f_rows[pid].astype("<f4").tobytes() for pid in patients
    )
    iso_files = sorted(ISO_PT_DIR.glob("*.pt"))
    iso_blob = b"".join(sha256_file(p).encode() for p in iso_files)
    manifest = {
        "dataset": DATASET,
        "study": STUDY,
        "built_at": started,
        "prep_command": cmd,
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "arms": {
            "A": {"label": "arm_A_Z", "fields": [Z_FIELD], "bank_rows": [0]},
            "B": {"label": "arm_B_ZF", "fields": [Z_FIELD, F_FIELD], "bank_rows": [0, 1]},
        },
        "z": {
            "prompt_template": Z_PROMPT,
            "source": "patient_id TCGA 条码第二段,保留原始两字符 TSS 代码",
            "n_unique_codes": n_codes,
            "codes": sorted(set(tss_map.values())),
            "encode": "CONCH conch_ViT-B-16, embed_cls=False, L2 归一化, 512 维, 每代码 token 固定且两臂共享",
            "ckpt": ckpt,
        },
        "f": {
            "field": F_FIELD,
            "source_bank": str(BANK_DIR),
            "source_row_idx": f_idx,
            "policy": "t0 bank 切片,保留原取值聚合(unique_join)/模板/转换(无)/缺失占位句;不重筛检验项目、不统一单位",
            "n_valid": int(sum(f_valid.values())),
            "n_missing": int(len(patients) - sum(f_valid.values())),
        },
        "center_stats": center_stats,
        "fold_coverage": fold_rows,
        "split_coverage": {
            "n_label_patients": len(label_ids),
            "n_covered_by_splits": len(covered),
            "not_covered": not_covered,
        },
        "sha256": {
            "source_bank_field_index": sha256_file(BANK_DIR / "field_index.json"),
            "source_prompts_csv": sha256_file(BANK_DIR / "prompts.csv"),
            "f_rows_blob": sha256_blob(f_blob),
            "z_rows_blob": sha256_blob(z_blob),
            "isolated_bank_pt_manifest": sha256_blob(iso_blob),
            "label_csv": sha256_file(LABEL_CSV),
        },
        "outputs": {
            "isolated_bank": str(ISO_BANK_DIR),
            "patients_csv": str(OUT_ROOT / "patients.csv"),
        },
    }
    manifest_path = OUT_ROOT / "input_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[prep] manifest -> {manifest_path}")
    print("[prep] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
