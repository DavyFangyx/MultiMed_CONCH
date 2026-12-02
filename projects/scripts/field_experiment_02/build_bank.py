"""字段实验 02（分期版本与诊断年份）:生成 Y token 并组装 [S, Y, V] 实验 bank。

工作目录:CONCH-main/projects。运行环境:conch env python。

产物(只写 outputs/field_signal/02_stage_edition/):
  {ds}/field_bank/prompt/landmark_0/          合并 bank(行序 S, Y, V)
    field_index.json  prompts.csv  embeddings/pt/{patient}.pt
  {ds}/y_manifest.csv                         逐患者 Y 取值与提示词
  {ds}/y_summary.json                         三字段有效/缺失/唯一取值数
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
SRC = PROJECT_ROOT / "src"

for path in (REPO_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
import torch

from common.clinical_io import load_clinical_cases
from common.datasets import (
    get_dataset_clinic_files,
    get_dataset_project_ids,
    load_dataset_configs,
)
from common.paths import DEFAULT_CKPT, DEFAULT_DATASETS_CONFIG
from common.patient_set import restrict_cases_to_label_patients
from discovery.field_bank import extract_field_bank_value, field_bank_output_col

FIELD_S = "diagnoses[].ajcc_pathologic_stage"
FIELD_Y = "diagnoses[].year_of_diagnosis"
FIELD_V = "diagnoses[].ajcc_staging_system_edition"
Y_PROMPT = "The year of diagnosis is {}."

DATASETS = ["TCGA-BRCA", "TCGA-KIRC", "TCGA-LUSC", "TCGA-SKCM", "TCGA-BLCA", "TCGA-LUAD"]

OUT_ROOT = PROJECT_ROOT / "outputs" / "field_signal" / "02_stage_edition"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_original_bank(dataset: str) -> dict:
    bank_dir = PROJECT_ROOT / "outputs" / dataset / "field_bank" / "prompt" / "landmark_0"
    index = json.loads((bank_dir / "field_index.json").read_text(encoding="utf-8"))
    fields = list(index["fields"])
    if FIELD_S not in fields or FIELD_V not in fields:
        raise ValueError(f"{dataset}: bank 缺 S/V 字段 {fields}")
    pt_dir = bank_dir / "embeddings" / "pt"
    prompts = pd.read_csv(bank_dir / "prompts.csv")
    return {
        "dir": bank_dir,
        "index": index,
        "fields": fields,
        "idx_s": fields.index(FIELD_S),
        "idx_v": fields.index(FIELD_V),
        "pt_dir": pt_dir,
        "prompts": prompts,
    }


def encode_year_tokens(prompts: list[str], device: str, batch_size: int = 64) -> np.ndarray:
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

    model, _ = create_model_from_pretrained(
        model_cfg="conch_ViT-B-16", checkpoint_path=str(DEFAULT_CKPT)
    )
    model = model.to(device).eval()
    tokenizer = get_tokenizer()
    encoded = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
    all_ids = encoded["input_ids"]
    embeddings = []
    with torch.inference_mode():
        for i in range(0, len(prompts), batch_size):
            tokens = all_ids[i : i + batch_size].to(device)
            feats = model.encode_text(tokens, embed_cls=False)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            embeddings.append(feats.cpu().float().numpy())
    return np.concatenate(embeddings, axis=0).reshape(len(prompts), -1)


def build_one(dataset: str, device: str) -> None:
    bank = load_original_bank(dataset)
    out_bank = OUT_ROOT / dataset / "field_bank" / "prompt" / "landmark_0"
    out_bank.mkdir(parents=True, exist_ok=True)

    src_pt_dir = bank["pt_dir"]
    src_files = sorted(src_pt_dir.glob("*.pt"))
    print(f"{dataset}: 原 bank {len(src_files)} 患者")

    datasets = load_dataset_configs(DEFAULT_DATASETS_CONFIG)
    cases = load_clinical_cases(
        get_dataset_clinic_files(dataset, datasets),
        project_ids=get_dataset_project_ids(dataset, datasets),
    )
    cases, _ = restrict_cases_to_label_patients(cases, dataset)
    case_by_pid = {str(c["submitter_id"]): c for c in cases}
    bank_pids = {p.stem for p in src_files}
    case_pids = set(case_by_pid)
    if bank_pids != case_pids:
        raise ValueError(
            f"{dataset}: bank 患者集与 label 患者集不一致 "
            f"(bank_only={len(bank_pids - case_pids)}, label_only={len(case_pids - bank_pids)})"
        )

    rows = []
    y_tokens = {}
    y_prompts = {}
    for path in src_files:
        pid = path.stem
        case = case_by_pid.get(pid)
        if case is None:
            raise ValueError(f"{dataset}: bank 患者 {pid} 不在临床病例中")
        value, valid = extract_field_bank_value(
            case, FIELD_Y, landmark=True, landmark_time=0
        )
        prompt = Y_PROMPT.format(value)
        rows.append({"patient_id": pid, "year": value, "valid": valid, "prompt": prompt})
        y_tokens[pid] = None
        y_prompts[pid] = prompt
    manifest = pd.DataFrame(rows)
    manifest.to_csv(OUT_ROOT / dataset / "y_manifest.csv", index=False)

    pids = manifest["patient_id"].tolist()
    prompts_list = [y_prompts[pid] for pid in pids]
    embs = encode_year_tokens(prompts_list, device)
    print(f"{dataset}: Y token 编码完成 {embs.shape}")

    pt_dir_out = out_bank / "embeddings" / "pt"
    pt_dir_out.mkdir(parents=True, exist_ok=True)
    idx_s, idx_v = bank["idx_s"], bank["idx_v"]
    for pid, y_vec in zip(pids, embs):
        payload = torch.load(src_pt_dir / f"{pid}.pt", map_location="cpu")
        matrix = payload["matrix"]
        mask = payload["mask"]
        s_row = matrix[idx_s : idx_s + 1].clone()
        v_row = matrix[idx_v : idx_v + 1].clone()
        y_row = torch.from_numpy(y_vec).float().unsqueeze(0)
        new_matrix = torch.cat([s_row, y_row, v_row], dim=0)
        new_mask = torch.tensor(
            [bool(mask[idx_s]), bool(manifest.loc[manifest["patient_id"] == pid, "valid"].iloc[0]), bool(mask[idx_v])],
            dtype=torch.bool,
        )
        torch.save(
            {"matrix": new_matrix, "mask": new_mask, "patient_id": pid},
            pt_dir_out / f"{pid}.pt",
        )

    s_col = field_bank_output_col(FIELD_S)
    v_col = field_bank_output_col(FIELD_V)
    y_col = field_bank_output_col(FIELD_Y)
    prompts_out = bank["prompts"][["patient_id", s_col, v_col]].merge(
        manifest[["patient_id", "prompt"]].rename(columns={"prompt": y_col}),
        on="patient_id",
        how="inner",
    )
    prompts_out = prompts_out[["patient_id", s_col, y_col, v_col]]
    prompts_out.to_csv(out_bank / "prompts.csv", index=False)

    src_index = bank["index"]
    index = {
        "dataset": dataset,
        "fields": [FIELD_S, FIELD_Y, FIELD_V],
        "n_fields": 3,
        "embed_dim": int(embs.shape[-1]),
        "encoder": "CONCH",
        "ckpt": str(src_index.get("ckpt")),
        "missing_policy": "placeholder_sentence",
        "landmark_policy": src_index.get("landmark_policy"),
        "landmark_time": src_index.get("landmark_time"),
        "template_sha256": src_index.get("template_sha256"),
        "source_bank": str(bank["dir"]),
        "source_bank_fields": bank["fields"],
        "source_indices": {"S": idx_s, "V": idx_v},
        "year_prompt": Y_PROMPT,
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_patients": len(pids),
    }
    (out_bank / "field_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # S/V 有效/缺失/唯一取值:来自原 bank 的 mask 与 prompts(与原 bank 口径一致)
    s_valid = 0
    v_valid = 0
    s_vals: set[str] = set()
    v_vals: set[str] = set()
    for path in src_files:
        pid = path.stem
        payload = torch.load(src_pt_dir / f"{pid}.pt", map_location="cpu")
        mask = payload["mask"]
        if bool(mask[idx_s]):
            s_valid += 1
            s_vals.add(str(bank["prompts"].loc[bank["prompts"]["patient_id"] == pid, s_col].iloc[0]))
        if bool(mask[idx_v]):
            v_valid += 1
            v_vals.add(str(bank["prompts"].loc[bank["prompts"]["patient_id"] == pid, v_col].iloc[0]))

    n_valid_y = int(manifest["valid"].sum())
    n_unique_y = int(manifest.loc[manifest["valid"], "year"].nunique())
    summary = {
        "dataset": dataset,
        "n_patients": len(pids),
        FIELD_S: {"n_valid": s_valid, "n_missing": len(pids) - s_valid, "n_unique": len(s_vals)},
        FIELD_Y: {"n_valid": n_valid_y, "n_missing": int((~manifest["valid"]).sum()), "n_unique": n_unique_y},
        FIELD_V: {"n_valid": v_valid, "n_missing": len(pids) - v_valid, "n_unique": len(v_vals)},
    }
    (OUT_ROOT / dataset / "y_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{dataset}: 完成。S 有效 {s_valid}/唯一 {len(s_vals)}; "
        f"Y 有效 {n_valid_y}/缺失 {summary[FIELD_Y]['n_missing']}/唯一 {n_unique_y}; "
        f"V 有效 {v_valid}/唯一 {len(v_vals)}"
    )


def main() -> None:
    device = "cpu"
    if "--gpu" in sys.argv:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} ckpt={DEFAULT_CKPT} exists={Path(DEFAULT_CKPT).exists()}")
    for dataset in DATASETS:
        build_one(dataset, device)


if __name__ == "__main__":
    main()
