#!/usr/bin/env python3
"""字段实验 12 准备+编码:缺失指示 bank(每字段两个固定提示词,按官方 mask 选 token)。

只读官方 t0 bank(outputs/{ds}/field_bank/prompt/landmark_0/)与 07 组文件,不改动任何官方产物。
产物(隔离目录) outputs/field_signal/12_missingness_multimodal/{ds}/field_bank/prompt/landmark_0/:
  field_index.json   字段表(行序=官方 bank)+ value_bank_fp + 两个固定提示词原文 + 每字段 token SHA256
  embeddings/pt/*.pt {matrix:[n_fields,512] float32, mask:官方布尔 mask, patient_id}
  prompts.csv        每患者每字段所选句子(列名与官方 prompts.csv 同规则)
另交付 encode_manifest.json(编码参数与核验原始输出)与 missingness_report.json(缺失率分布)。

编码口径(与官方 bank 同一管线):CONCH checkpoint = CONCH/pytorch_model.bin,
tokenizer = conch.open_clip_custom.get_tokenizer(), embed_cls=False, L2 归一化, 纯 CPU。
用 conch env python 运行:
  /data/fangyuxuan/miniconda3/envs/conch/bin/python scripts/field_signal_12_prep_encode.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "field_signal" / "12_missingness_multimodal"
GROUPS07_ROOT = ROOT / "outputs" / "field_signal" / "07_modality_background"
BANK_SUFFIX = Path("field_bank") / "prompt" / "landmark_0"
CKPT = "/data/fangyuxuan/projects/medical_dl/trident_project/CONCH/pytorch_model.bin"
CONCH_REPO_ROOT = ROOT.parent  # CONCH-main 仓库根,conch 包位于其下
SPLIT_DIR_BASE = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

# ds 目录名 = 官方 display name(与 07 组文件目录一致:LIHC 为下划线)
DATASETS = ["TCGA-KIRC", "TCGA_LIHC"]
STUDY_OF = {"TCGA-KIRC": "tcga_kirc", "TCGA_LIHC": "tcga_lihc"}

# 组定义与 07 完全一致(复用 07 组文件,只读)
GROUPS = {
    "TCGA-KIRC": ["stage", "grade", "age", "mol"],
    "TCGA_LIHC": ["stage", "grade", "age", "mol"],
}

# 两个固定提示词(措辞全程固定;{f} 填字段路径原文)
REPORTED_TMPL = "The value of {f} is reported."
MISSING_TMPL = "The value of {f} is not reported."

NORM_TOL = 1e-6


def bank_fingerprint(fields: list[str]) -> str:
    """与 Clinic_Analyzer/evaluate.py._bank_fingerprint 同语义。"""
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def output_col(field_path: str) -> str:
    """与 src/discovery/field_bank.py:field_bank_output_col 同规则。"""
    return str(field_path).replace(".", "_").replace("[]", "") + "_template"


def token_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


def load_encoder():
    if str(CONCH_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(CONCH_REPO_ROOT))
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

    model, _ = create_model_from_pretrained(model_cfg="conch_ViT-B-16", checkpoint_path=CKPT)
    model = model.to("cpu").eval()
    return model, get_tokenizer()


def encode_prompts(model, tokenizer, prompts: list[str]) -> tuple[np.ndarray, int]:
    """官方管线同款:一次 tokenize(padding 到批内最大宽度)+ embed_cls=False + L2。"""
    encoded = tokenizer(list(prompts), padding=True, truncation=True, return_tensors="pt")
    width = int(encoded["input_ids"].shape[1])
    with torch.inference_mode():
        feats = model.encode_text(encoded["input_ids"], embed_cls=False)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().float().numpy(), width


def cohort_ids(study: str) -> set:
    ids = set()
    for f in range(5):
        df = pd.read_csv(SPLIT_DIR_BASE / study / f"splits_{f}.csv")
        for col in ("train", "val"):
            ids |= set(str(x) for x in df[col].dropna().tolist())
    return ids


def missingness_stats(ds: str, fields: list[str], masks: dict, cohort: set) -> dict:
    """每字段有值/无值人数(官方 bank 全量 + 实验队列两个口径)与组模式变异。"""
    group_fields = {}
    for g in GROUPS[ds]:
        gjson = json.loads((GROUPS07_ROOT / ds / f"{g}.fields.json").read_text(encoding="utf-8"))
        group_fields[g] = [str(f) for f in gjson["fields"]]

    per_field = {}
    for i, f in enumerate(fields):
        full = [m[i] for m in masks.values()]
        cohort_full = [m[i] for pid, m in masks.items() if pid in cohort]
        per_field[f] = {
            "n_reported": int(sum(full)), "n_missing": int(len(full) - sum(full)),
            "n_patients": int(len(full)),
            "cohort_n_reported": int(sum(cohort_full)),
            "cohort_n_missing": int(len(cohort_full) - sum(cohort_full)),
            "cohort_n": int(len(cohort_full)),
        }

    groups_stat = {}
    for g, gfields in group_fields.items():
        idx = [fields.index(f) for f in gfields]
        patterns = {}
        cohort_patterns = {}
        for pid, m in masks.items():
            pat = tuple(bool(m[i]) for i in idx)
            patterns[pat] = patterns.get(pat, 0) + 1
            if pid in cohort:
                cohort_patterns[pat] = cohort_patterns.get(pat, 0) + 1
        all_reported = tuple([True] * len(gfields))
        all_missing = tuple([False] * len(gfields))
        groups_stat[g] = {
            "fields": gfields,
            "n_distinct_patterns_full": len(patterns),
            "n_distinct_patterns_cohort": len(cohort_patterns),
            "full": {str(k): v for k, v in sorted(patterns.items(), key=lambda kv: -kv[1])},
            "cohort": {str(k): v for k, v in sorted(cohort_patterns.items(), key=lambda kv: -kv[1])},
            "cohort_all_reported": int(cohort_patterns.get(all_reported, 0)),
            "cohort_all_missing": int(cohort_patterns.get(all_missing, 0)),
            "cohort_mixed": int(sum(v for k, v in cohort_patterns.items()
                                    if k != all_reported and k != all_missing)),
        }
    return {"per_field": per_field, "groups": groups_stat}


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_all = {}
    for ds in DATASETS:
        study = STUDY_OF[ds]
        official_dir = ROOT / "outputs" / ds / BANK_SUFFIX
        index_path = official_dir / "field_index.json"
        if not index_path.is_file():
            raise SystemExit(f"官方 bank field_index 缺失: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        fields = [str(f) for f in index["fields"]]
        n_fields = len(fields)
        value_bank_fp = bank_fingerprint(fields)
        official_pt_dir = official_dir / "embeddings" / "pt"

        out_dir = OUTPUT_ROOT / ds / BANK_SUFFIX
        pt_out = out_dir / "embeddings" / "pt"
        pt_out.mkdir(parents=True, exist_ok=True)

        # ---- 编码 2*n_fields 个固定提示词(纯 CPU)
        model, tokenizer = load_encoder()
        prompts = []
        for f in fields:
            prompts.append(REPORTED_TMPL.format(f=f))
            prompts.append(MISSING_TMPL.format(f=f))
        tokens, width = encode_prompts(model, tokenizer, prompts)
        assert tokens.shape == (2 * n_fields, 512), f"token 形状异常: {tokens.shape}"

        finite = bool(np.isfinite(tokens).all())
        norms = np.linalg.norm(tokens, axis=1)
        max_norm_dev = float(np.max(np.abs(norms - 1.0)))
        if not finite or max_norm_dev > NORM_TOL:
            raise SystemExit(f"[{ds}] 编码核验失败: finite={finite} max_norm_dev={max_norm_dev}")
        tok_reported = {f: tokens[2 * i] for i, f in enumerate(fields)}
        tok_missing = {f: tokens[2 * i + 1] for i, f in enumerate(fields)}
        sha = {f: {"reported": token_sha256(tok_reported[f]),
                   "not_reported": token_sha256(tok_missing[f])} for f in fields}

        # ---- 官方 bank mask 读取 + 缺失 bank 组装(行序=官方 bank 行序)
        official_pt_files = sorted(official_pt_dir.glob("*.pt"))
        masks = {}
        for path in official_pt_files:
            payload = torch.load(path, map_location="cpu")
            mask = payload["mask"].detach().cpu().numpy().astype(bool)
            if mask.shape != (n_fields,):
                raise SystemExit(f"[{ds}] {path.name} mask 形状异常: {mask.shape}")
            masks[path.stem] = mask

        n_written = 0
        prompt_rows = []
        for path in official_pt_files:
            pid = path.stem
            mask = masks[pid]
            matrix = np.stack(
                [tok_reported[f] if bool(m) else tok_missing[f] for f, m in zip(fields, mask)],
                axis=0,
            ).astype(np.float32)
            payload = {
                "matrix": torch.from_numpy(matrix),
                "mask": torch.tensor(mask, dtype=torch.bool),
                "patient_id": pid,
            }
            torch.save(payload, pt_out / f"{pid}.pt")
            row = {"patient_id": pid}
            for f, m in zip(fields, mask):
                row[output_col(f)] = REPORTED_TMPL.format(f=f) if bool(m) else MISSING_TMPL.format(f=f)
            prompt_rows.append(row)
            n_written += 1
        pd.DataFrame(prompt_rows).to_csv(out_dir / "prompts.csv", index=False)

        # ---- 核验产物:每患者向量行数=官方字段数、行序一致、token 有限、L2=1
        verify_report = {"n_patients": n_written, "n_fields": n_fields,
                         "finite": finite, "max_norm_dev": max_norm_dev,
                         "token_width": width, "row_order_ok": True, "checked": []}
        import random as _random
        rng = np.random.default_rng(0)
        sample_pids = sorted(_random.Random(0).sample([p.stem for p in official_pt_files],
                                                      min(5, len(official_pt_files))))
        for pid in sample_pids:
            payload = torch.load(pt_out / f"{pid}.pt", map_location="cpu")
            m = payload["matrix"].detach().cpu().float().numpy()
            assert m.shape == (n_fields, 512), f"{pid} 矩阵形状异常: {m.shape}"
            assert np.isfinite(m).all(), f"{pid} token 非有限"
            row_ok = True
            for i, f in enumerate(fields):
                ref = tok_reported[f] if bool(masks[pid][i]) else tok_missing[f]
                if not np.allclose(m[i], ref, atol=0, rtol=0):
                    row_ok = False
                    break
            verify_report["checked"].append(
                {"patient_id": pid,
                 "row_order_ok": row_ok,
                 "max_norm_dev": float(np.max(np.abs(np.linalg.norm(m, axis=1) - 1.0)))})
            if not row_ok:
                verify_report["row_order_ok"] = False

        # ---- field_index.json(对齐官方 bank 结构 + 本实验记录项)
        field_index = {
            "dataset": ds,
            "fields": fields,
            "n_fields": n_fields,
            "embed_dim": int(tokens.shape[-1]),
            "encoder": "CONCH",
            "ckpt": CKPT,
            "missing_policy": "missing_indicator_two_token",
            "landmark_policy": "t_hi_le_landmark_time",
            "landmark_time": 0.0,
            "value_bank_fp": value_bank_fp,
            "value_bank_dir": str(official_dir),
            "reported_prompt": REPORTED_TMPL,
            "missing_prompt": MISSING_TMPL,
            "embed_cls": False,
            "l2_normalized": True,
            "tokenizer": "conch_byte_level_bpe_uncased.json",
            "token_width": width,
            "token_sha256": sha,
            "built_at": started,
            "n_patients": n_written,
        }
        (out_dir / "field_index.json").write_text(
            json.dumps(field_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # ---- 缺失率分布(官方 bank 全量 + 实验队列口径)
        cohort = cohort_ids(study)
        stats = missingness_stats(ds, fields, masks, cohort)
        (OUTPUT_ROOT / ds / "missingness_report.json").write_text(
            json.dumps({"dataset": ds, "official_bank": str(official_dir),
                        "n_official_patients": len(masks), "n_cohort_patients": len(cohort),
                        "cohort_missing_in_bank": sorted(cohort - set(masks)),
                        "stats": stats}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        (OUTPUT_ROOT / ds / "bank_fingerprint.json").write_text(
            json.dumps({"bank_dir": str(out_dir), "bank_fp": bank_fingerprint(fields),
                        "value_bank_fp": value_bank_fp, "n_fields": n_fields},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        manifest_all[ds] = {
            "bank_dir": str(out_dir), "bank_fp": bank_fingerprint(fields),
            "value_bank_fp": value_bank_fp, "value_bank_dir": str(official_dir),
            "ckpt": CKPT, "model_cfg": "conch_ViT-B-16", "embed_cls": False,
            "l2_normalized": True, "token_width": width,
            "reported_prompt": REPORTED_TMPL, "missing_prompt": MISSING_TMPL,
            "encode_verification": verify_report,
        }
        print(f"[prep] {ds}: fields={n_fields} patients={n_written} "
              f"bank_fp={manifest_all[ds]['bank_fp']} (=value_bank_fp={value_bank_fp}) "
              f"token_width={width} finite={finite} max_norm_dev={max_norm_dev:.2e} "
              f"row_order_ok={verify_report['row_order_ok']}")
        print(f"[prep] {ds} 缺失率(队列口径, 有值/无值):")
        for f, s in stats["per_field"].items():
            print(f"    {s['cohort_n_reported']}/{s['cohort_n_missing']}  {f}")
        for g, gs in stats["groups"].items():
            print(f"[prep] {ds} 组 {g}: 队列模式数={gs['n_distinct_patterns_cohort']} "
                  f"全有值={gs['cohort_all_reported']} 全缺失={gs['cohort_all_missing']} "
                  f"混合={gs['cohort_mixed']}")

    (OUTPUT_ROOT / "encode_manifest.json").write_text(
        json.dumps({"started": started, "datasets": manifest_all}, ensure_ascii=False, indent=2)
        + "\n", encoding="utf-8")
    print(f"[prep] 交付 {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
