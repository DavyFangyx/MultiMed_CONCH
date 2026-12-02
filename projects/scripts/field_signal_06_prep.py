#!/usr/bin/env python3
"""字段实验 06 输入准备:隔离 bank [R(race), Z(TSS), H(hepatitis serology)]。

臂 A = [R, Z](bank 行 0,1);臂 B = [R, Z, H](bank 行 0,1,2)。
R/H 只切片现有 t0 bank(保留原类别、多值聚合与缺失占位);Z 复用第 03 项编码
(相同患者集、相同提示词、相同 CONCH checkpoint/tokenizer/embed_cls=False/L2,
输入指纹与 03 完全一致,复用其产物并逐字节校验 blob 指纹)。

运行环境:SurvPGC env python(本脚本不需要 CONCH 推理);PYTHONPATH 需含
REPO_ROOT(CONCH-main)与 PROJECT_ROOT/src(本脚本自行注入)。

产物只写 outputs/field_signal/06_hepatitis/:
  TCGA_LIHC/field_bank/prompt/landmark_0/embeddings/pt/{patient}.pt  隔离 3 字段 bank
  TCGA_LIHC/field_bank/prompt/landmark_0/field_index.json            bank 索引
  input_manifest.json                                                来源/指纹/中心与 R×Z 组统计
  patients.csv                                                       逐患者核验表
  h_provenance.csv                                                   H 取值槽位溯源
  rxz_groups.csv                                                     R×Z 组内 H 取值与有效/缺失
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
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
from common.missingness import classify_raw_value
from common.patient_set import restrict_cases_to_label_patients
from discovery.field_bank import extract_field_bank_raw_values
from discovery.landmark import resolve_landmark, slot_passes_landmark

DATASET = "TCGA_LIHC"
STUDY = "tcga_lihc"
BANK_DIR = PROJECT_ROOT / "outputs" / DATASET / "field_bank" / "prompt" / "landmark_0"
R_FIELD = "demographic.race"
R_OUT_COL = "demographic_race_template"
R_PROMPT_TMPL = "The patient race is {}."
H_FIELD = "follow_ups[].other_clinical_attributes[].viral_hepatitis_serology_tests"
H_OUT_COL = "follow_ups_other_clinical_attributes_viral_hepatitis_serology_tests_template"
H_PROMPT_TMPL = "The viral hepatitis serology tests are {}."
Z_FIELD = "field_signal_03_tss_code"
Z_PROMPT = "The tissue source site code is {}."
EXP03_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "03_reference_range"
EXP03_BANK_DIR = EXP03_ROOT / DATASET / "field_bank" / "prompt" / "landmark_0"
OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "06_hepatitis"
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


def load_bank_rows(pt_dir: Path, expect_fields: int, row_idx: int) -> tuple[list[str], dict[str, np.ndarray], dict[str, bool]]:
    """读 bank pt 目录,返回 (patients, {pid: row 向量}, {pid: row mask})。"""
    pt_files = sorted(pt_dir.glob("*.pt"))
    patients = []
    rows: dict[str, np.ndarray] = {}
    valid: dict[str, bool] = {}
    dup = set()
    for path in pt_files:
        pid = path.stem
        if pid in rows:
            dup.add(pid)
        payload = torch.load(path, map_location="cpu")
        matrix = payload["matrix"].detach().cpu().float()
        mask = payload.get("mask")
        assert tuple(matrix.shape) == (expect_fields, 512), (pid, tuple(matrix.shape))
        if pid != payload.get("patient_id"):
            raise ValueError(f"patient_id 不一致: 文件名 {pid} vs payload {payload.get('patient_id')}")
        rows[pid] = matrix[row_idx].numpy()
        if mask is None:
            valid[pid] = True
        else:
            valid[pid] = bool(mask[row_idx].item())
        patients.append(pid)
    if dup:
        print(f"[prep] 重复 ID: {sorted(dup)}")
        raise SystemExit(2)
    return patients, rows, valid


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cmd = [sys.executable] + sys.argv

    # ---- 1. 主 bank 索引核验:R/H 位号 ----
    index = json.loads((BANK_DIR / "field_index.json").read_text(encoding="utf-8"))
    fields = list(index["fields"])
    assert index["dataset"] == DATASET, index["dataset"]
    assert index["embed_dim"] == 512, index["embed_dim"]
    assert index["encoder"] == "CONCH", index["encoder"]
    r_idx = fields.index(R_FIELD)
    h_idx = fields.index(H_FIELD)
    ckpt = index["ckpt"]
    print(f"[prep] 主 bank fields={len(fields)} R idx={r_idx} H idx={h_idx} embed_dim=512")
    print(f"[prep] CONCH ckpt={ckpt}")

    # ---- 2. 主 bank 切片:R/H 行 + ID 唯一性 ----
    patients, r_rows, r_valid = load_bank_rows(BANK_DIR / "embeddings" / "pt", len(fields), r_idx)
    _, h_rows, h_valid = load_bank_rows(BANK_DIR / "embeddings" / "pt", len(fields), h_idx)
    patients_set = set(patients)
    assert len(patients_set) == len(patients)
    print(f"[prep] 主 bank 患者数={len(patients)}(唯一)")
    print(f"[prep] R 有效={sum(r_valid.values())} 缺失={len(patients) - sum(r_valid.values())}")
    print(f"[prep] H 有效={sum(h_valid.values())} 缺失={len(patients) - sum(h_valid.values())}")

    # ---- 3. Z 复用 03 编码:行 0 切片 + 患者集与指纹校验 ----
    idx03 = json.loads((EXP03_BANK_DIR / "field_index.json").read_text(encoding="utf-8"))
    assert idx03["fields"][0] == Z_FIELD, idx03["fields"]
    assert idx03["embed_dim"] == 512 and idx03["encoder"] == "CONCH"
    patients03, z_rows, z_valid = load_bank_rows(EXP03_BANK_DIR / "embeddings" / "pt", 2, 0)
    assert set(patients03) == patients_set, (
        f"03 bank 与主 bank 患者集不一致: 主 {len(patients_set)} vs 03 {len(set(patients03))} "
        f"交集 {len(patients_set & set(patients03))}"
    )
    assert all(z_valid.values()), "03 bank Z 行存在 mask=False"
    assert idx03["ckpt"] == ckpt, "03 bank 与主 bank CONCH checkpoint 不一致"
    manifest03 = json.loads((EXP03_ROOT / "input_manifest.json").read_text(encoding="utf-8"))
    z_blob_recomputed = b"".join(
        hashlib.sha256(pid.encode()).digest() + z_rows[pid].astype("<f4").tobytes()
        for pid in patients
    )
    z_blob03 = manifest03["sha256"]["z_rows_blob"]
    assert sha256_blob(z_blob_recomputed) == z_blob03, (
        f"03 Z 编码指纹不一致: 本实验重算 {sha256_blob(z_blob_recomputed)} vs 03 记录 {z_blob03}"
    )
    print(f"[prep] Z 复用 03 编码:{len(patients03)} 患者,blob SHA256 与 03 记录一致({z_blob03[:16]}...)")
    print(f"[prep] Z 提示词={Z_PROMPT!r},embed_cls=False,L2,每代码 token 固定且两臂共享")

    # ---- 4. TSS 解析:无法解析即数据问题,列出后停止 ----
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
    codes03 = sorted(manifest03["z"]["codes"])
    codes06 = sorted(set(tss_map.values()))
    assert codes06 == codes03, f"06 TSS 代码集与 03 记录不一致: {codes06} vs {codes03}"
    print(f"[prep] 06 TSS 代码集与 03 记录一致({n_codes} 个)")

    # ---- 5. 临床病例:label 患者集 + R/H 取值复算与 prompts.csv 核对 ----
    cases = load_clinical_cases([str(RAW_JSON)])
    cases, _ = restrict_cases_to_label_patients(cases, DATASET, analyzer_dir=PROJECT_ROOT / "Clinic_Analyzer")
    case_by_id = {str(c.get("submitter_id", "")).strip(): c for c in cases}
    missing_cases = [pid for pid in patients if pid not in case_by_id]
    if missing_cases:
        print(f"[prep] bank 患者无临床病例 ({len(missing_cases)}): {sorted(missing_cases)}")
        return 2

    prompts = pd.read_csv(BANK_DIR / "prompts.csv")
    prompt_r = dict(zip(prompts["patient_id"].astype(str), prompts[R_OUT_COL].astype(str)))
    prompt_h = dict(zip(prompts["patient_id"].astype(str), prompts[H_OUT_COL].astype(str)))

    # R 复算(untimed 字段,与 bank 提取同一口径)
    r_mismatch = []
    race_by_id: dict[str, str] = {}
    for pid in patients:
        raw_r = extract_field_bank_raw_values(case_by_id[pid], R_FIELD, landmark=True, landmark_time=0)
        joined = unique_join(raw_r, fallback="not reported")
        race_by_id[pid] = joined
        expect = prompt_r.get(pid)
        filled = R_PROMPT_TMPL.format(joined)
        if expect is None or filled != expect:
            r_mismatch.append((pid, expect, filled))
    if r_mismatch:
        print(f"[prep] R 取值复算与 prompts.csv 不一致 ({len(r_mismatch)}):")
        for row in r_mismatch[:10]:
            print("   ", row)
        return 2
    r_valid_recomputed = {pid: (race_by_id[pid] != "not reported") for pid in patients}
    assert r_valid_recomputed == r_valid, "R 有效/缺失与 bank mask 不一致"
    print(f"[prep] R 取值复算与 prompts.csv 全量一致({len(patients)}/{len(patients)}),mask 一致")

    # H 复算:t0 门控槽位溯源 + prompts 核对
    h_provenance: dict[str, list[dict]] = {}
    h_joined_by_id: dict[str, str] = {}
    h_mismatch = []
    for pid in patients:
        case = case_by_id[pid]
        landmark_state = resolve_landmark(case, True, landmark_time=0.0)
        slots = (landmark_state.get("slots") or {}).get("follow_ups_other_clinical_attributes") or []
        rows = []
        for i, slot in enumerate(slots, start=1):
            if not slot_passes_landmark(slot, landmark_state):
                continue
            obj = slot.get("obj") or {}
            value = obj.get("viral_hepatitis_serology_tests")
            rows.append(
                {
                    "slot": i,
                    "record_hi": slot.get("record_hi"),
                    "record_status": slot.get("record_status"),
                    "value": value,
                }
            )
        h_provenance[pid] = rows
        expect = prompt_h.get(pid)
        if expect is None:
            h_mismatch.append((pid, "no prompt row", ""))
            continue
        recomputed = unique_join(
            [r["value"] for r in rows if classify_raw_value(r["value"]) == "valid"],
            fallback="not reported",
        )
        h_joined_by_id[pid] = recomputed
        filled = H_PROMPT_TMPL.format(recomputed)
        if filled != expect:
            h_mismatch.append((pid, expect, filled))
    if h_mismatch:
        print(f"[prep] H 取值复算与 prompts.csv 不一致 ({len(h_mismatch)}):")
        for row in h_mismatch[:10]:
            print("   ", row)
        return 2
    print(f"[prep] H 取值复算与 prompts.csv 全量一致({len(patients)}/{len(patients)})")
    print("[prep] H t0 门控依据:follow_ups[].other_clinical_attributes[] 槽位,"
          "record_hi 有限且 <= landmark_time(0),record_status 非 unlocated/non_informative;"
          "不重筛检验项目、不推断 HBV/HCV、缺失保持占位句、不归为阴性")

    # ---- 6. R×Z 组统计:H 取值与有效/缺失 ----
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    label = pd.read_csv(LABEL_CSV)
    event_by_id = dict(zip(label["case_id"].astype(str), label["censorship"].astype(int) == 0))
    rxz: dict[tuple[str, str], dict] = {}
    for pid in patients:
        key = (race_by_id[pid], tss_map[pid])
        row = rxz.setdefault(
            key,
            {"race": race_by_id[pid], "tss": tss_map[pid], "n_patients": 0, "n_events": 0,
             "h_valid": 0, "h_missing": 0, "h_values": set()},
        )
        row["n_patients"] += 1
        if event_by_id.get(pid, False):
            row["n_events"] += 1
        if h_valid[pid]:
            row["h_valid"] += 1
            row["h_values"].add(h_joined_by_id[pid])
        else:
            row["h_missing"] += 1
    rxz_rows = []
    for key in sorted(rxz):
        row = rxz[key]
        rxz_rows.append(
            {
                "race": row["race"],
                "tss": row["tss"],
                "n_patients": row["n_patients"],
                "n_events": row["n_events"],
                "h_valid": row["h_valid"],
                "h_missing": row["h_missing"],
                "n_distinct_h_values": len(row["h_values"]),
                "h_values": " || ".join(sorted(row["h_values"])),
            }
        )
    pd.DataFrame(rxz_rows).to_csv(OUT_ROOT / "rxz_groups.csv", index=False)
    n_groups = len(rxz_rows)
    n_groups_with_data = sum(1 for r in rxz_rows if r["h_valid"] > 0)
    n_groups_h_varying = sum(1 for r in rxz_rows if r["n_distinct_h_values"] > 1)
    print(f"[prep] R×Z 组数={n_groups},有 H 数据的组={n_groups_with_data},组内 H 取值有变异的组={n_groups_h_varying}")
    h_variation_note = (
        "H 在所有有数据的 R×Z 组内均不变,此数据难以区分 H 与 R×Z 交互的解释"
        if n_groups_with_data > 0 and n_groups_h_varying == 0
        else f"H 在 {n_groups_h_varying}/{n_groups_with_data} 个有数据的 R×Z 组内存在取值变异"
    )

    # ---- 7. 中心统计(患者数/事件数/R、H 有效缺失) ----
    center_stats = {}
    for pid in patients:
        tss = tss_map[pid]
        row = center_stats.setdefault(
            tss,
            {"n_patients": 0, "n_events": 0, "r_valid": 0, "r_missing": 0, "h_valid": 0, "h_missing": 0},
        )
        row["n_patients"] += 1
        if event_by_id.get(pid, False):
            row["n_events"] += 1
        row["r_valid" if r_valid[pid] else "r_missing"] += 1
        row["h_valid" if h_valid[pid] else "h_missing"] += 1
    center_stats = OrderedDict(sorted(center_stats.items()))

    # ---- 8. split 覆盖与每折人数/事件数 ----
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
    if not_covered:
        print(f"[prep] 未覆盖患者({len(not_covered)}): {not_covered}")

    # ---- 9. 写隔离 bank [R, Z, H] + 索引 + 逐患者表 ----
    ISO_PT_DIR.mkdir(parents=True, exist_ok=True)
    for pid in patients:
        payload = {
            "matrix": torch.from_numpy(
                np.stack([r_rows[pid], z_rows[pid], h_rows[pid]], axis=0).astype(np.float32)
            ),
            "mask": torch.tensor([r_valid[pid], True, h_valid[pid]], dtype=torch.bool),
            "patient_id": pid,
        }
        torch.save(payload, ISO_PT_DIR / f"{pid}.pt")

    bank_index = {
        "dataset": DATASET,
        "fields": [R_FIELD, Z_FIELD, H_FIELD],
        "n_fields": 3,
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
            "字段实验 06 隔离 bank:行 0=R(demographic.race,自 outputs/TCGA_LIHC/field_bank/prompt/"
            "landmark_0 行 4 切片);行 1=Z(TSS 组织来源中心代理 token,复用第 03 项编码,提示词固定 "
            "'The tissue source site code is {}.',embed_cls=False,L2,blob 指纹与 03 记录一致);"
            "行 2=H(viral_hepatitis_serology_tests,自主 bank 行 31 切片,t0 槽位门控)。"
            "聚合/模板/转换/缺失占位原样保留,不推断 HBV/HCV、缺失不归为阴性。"
            "仅供 outputs/field_signal/06_hepatitis 内两臂使用,不写回正式字段表。"
        ),
        "source_bank": str(BANK_DIR),
        "source_r_field_idx": r_idx,
        "source_h_field_idx": h_idx,
        "z_source_bank": str(EXP03_BANK_DIR),
        "z_source_experiment": "field_signal/03_reference_range",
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
                "race": race_by_id[pid],
                "r_valid": r_valid[pid],
                "h_valid": h_valid[pid],
                "h_prompt": prompt_h.get(pid),
                "h_n_slots": len(h_provenance[pid]),
            }
        )
        for row in h_provenance[pid]:
            prov_rows.append(
                {
                    "patient_id": pid,
                    "slot": row["slot"],
                    "record_hi": row["record_hi"],
                    "record_status": row["record_status"],
                    "viral_hepatitis_serology_tests": str(row["value"]),
                }
            )
    pd.DataFrame(patient_rows).to_csv(OUT_ROOT / "patients.csv", index=False)
    pd.DataFrame(prov_rows).to_csv(OUT_ROOT / "h_provenance.csv", index=False)

    # ---- 10. 指纹 ----
    r_blob = b"".join(
        hashlib.sha256(pid.encode()).digest() + r_rows[pid].astype("<f4").tobytes() for pid in patients
    )
    h_blob = b"".join(
        hashlib.sha256(pid.encode()).digest() + h_rows[pid].astype("<f4").tobytes() for pid in patients
    )
    iso_files = sorted(ISO_PT_DIR.glob("*.pt"))
    iso_blob = b"".join(sha256_file(p).encode() for p in iso_files)
    manifest = {
        "dataset": DATASET,
        "study": STUDY,
        "comparison": "C(R+Z+H)-C(R+Z)",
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
            "A": {"label": "arm_A_RZ", "fields": [R_FIELD, Z_FIELD], "bank_rows": [0, 1]},
            "B": {"label": "arm_B_RZH", "fields": [R_FIELD, Z_FIELD, H_FIELD], "bank_rows": [0, 1, 2]},
        },
        "r": {
            "field": R_FIELD,
            "source_bank": str(BANK_DIR),
            "source_row_idx": r_idx,
            "policy": "t0 bank 切片,保留原始类别/聚合(unique_join)/模板/缺失占位句;不新造类别",
            "n_valid": int(sum(r_valid.values())),
            "n_missing": int(len(patients) - sum(r_valid.values())),
        },
        "z": {
            "prompt_template": Z_PROMPT,
            "source": "patient_id TCGA 条码第二段,保留原始两字符 TSS 代码",
            "n_unique_codes": n_codes,
            "codes": codes06,
            "encode": "CONCH conch_ViT-B-16, embed_cls=False, L2 归一化, 512 维, 每代码 token 固定且两臂共享",
            "ckpt": ckpt,
            "reuse": {
                "from_experiment": "field_signal/03_reference_range",
                "from_bank": str(EXP03_BANK_DIR),
                "z_rows_blob_03_recorded": z_blob03,
                "z_rows_blob_06_recomputed": sha256_blob(z_blob_recomputed),
                "match": True,
            },
        },
        "h": {
            "field": H_FIELD,
            "source_bank": str(BANK_DIR),
            "source_row_idx": h_idx,
            "policy": (
                "t0 bank 切片;槽位来自 follow_ups[].other_clinical_attributes[];"
                "t0 门控=record_hi 有限且 <= 0 且 record_status 非 unlocated/non_informative;"
                "保留原取值聚合(unique_join)/模板/缺失占位句;不推断 HBV/HCV、缺失不归为阴性"
            ),
            "n_valid": int(sum(h_valid.values())),
            "n_missing": int(len(patients) - sum(h_valid.values())),
        },
        "center_stats": center_stats,
        "rxz_groups": {
            "file": str(OUT_ROOT / "rxz_groups.csv"),
            "n_groups": n_groups,
            "n_groups_with_h_data": n_groups_with_data,
            "n_groups_h_varying": n_groups_h_varying,
            "note": h_variation_note,
        },
        "fold_coverage": fold_rows,
        "split_coverage": {
            "n_label_patients": len(label_ids),
            "n_covered_by_splits": len(covered),
            "not_covered": not_covered,
        },
        "sha256": {
            "source_bank_field_index": sha256_file(BANK_DIR / "field_index.json"),
            "source_prompts_csv": sha256_file(BANK_DIR / "prompts.csv"),
            "r_rows_blob": sha256_blob(r_blob),
            "h_rows_blob": sha256_blob(h_blob),
            "z_rows_blob": sha256_blob(z_blob_recomputed),
            "isolated_bank_pt_manifest": sha256_blob(iso_blob),
            "label_csv": sha256_file(LABEL_CSV),
            "exp03_input_manifest": sha256_file(EXP03_ROOT / "input_manifest.json"),
        },
        "outputs": {
            "isolated_bank": str(ISO_BANK_DIR),
            "patients_csv": str(OUT_ROOT / "patients.csv"),
            "h_provenance_csv": str(OUT_ROOT / "h_provenance.csv"),
            "rxz_groups_csv": str(OUT_ROOT / "rxz_groups.csv"),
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
