#!/usr/bin/env python3
"""Exp01-ext09 整段联合编码 bank 构建。

对每个主集:取贪婪搜索推荐子集(recommended_subset),从既有 prompt bank 的
prompts.csv 取同一批模板句,按 bank 字段顺序用分隔符拼成一段,一次性过
CONCH 编码器,落 outputs/{ds}/field_bank/joint_prompt/landmark_0/。

特征口径与逐字段 bank 完全一致:encode_text(embed_cls=False) 返回的是
latent(CLS)向量——逐字段 bank 每字段 = 1 个字段句 CLS 向量 [k, 512];
joint bank 每患者 = 1 个段落级 CLS 向量 [1, 512](CLS 对整段做注意力)。
两臂唯一差异 = 文本范围(单字段句 vs 整段),特征配方/模型/训练超参不变。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import Test_3_common as C  # noqa: E402
from common.paths import DEFAULT_CKPT  # noqa: E402
from common.datasets import load_dataset_configs, resolve_dataset_names  # noqa: E402
from discovery.field_bank import field_bank_output_col  # noqa: E402
from manual_pipeline.arm_names import joint_bank_dir  # noqa: E402

DEFAULT_SEP = ". "


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        help="数据集名(TCGA-*)或 all(全部 R13 主集)")
    parser.add_argument("--sep", default=DEFAULT_SEP,
                        help=f"字段句拼接分隔符(默认 {DEFAULT_SEP!r})")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true",
                        help="无视既有 joint bank 的溯源指纹强制重建")
    return parser


def load_joint_records(dataset: str, sep: str):
    """贪婪推荐子集 ∩ prompt bank 字段(bank 顺序)→ (段落, 患者, 溯源)。"""
    prompt_root = ROOT / "outputs" / dataset / "field_bank" / "prompt" / "landmark_0"
    index_path = prompt_root / "field_index.json"
    prompts_path = prompt_root / "prompts.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"prompt bank field_index 缺失: {index_path}(先构建 prompt bank)")
    if not prompts_path.exists():
        raise FileNotFoundError(f"prompt bank prompts.csv 缺失: {prompts_path}")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    bank_fields = [str(f) for f in index["fields"]]
    result_json = C.search_result_json(dataset)
    if not result_json.exists():
        raise FileNotFoundError(f"贪婪搜索 result.json 缺失: {result_json}(先跑 Test_3 搜索)")
    payload = json.loads(result_json.read_text(encoding="utf-8"))
    recommended = [str(f) for f in (payload.get("recommended_subset") or [])]
    if not recommended:
        raise ValueError(f"{dataset} 搜索 result.json 无 recommended_subset")
    subset = [f for f in bank_fields if f in recommended]
    missing = [f for f in recommended if f not in bank_fields]
    if missing:
        raise ValueError(f"{dataset} 推荐子集字段不在 prompt bank 中: {missing}")

    df = pd.read_csv(prompts_path)
    cols = [field_bank_output_col(f) for f in subset]
    absent = [c for c in cols if c not in df.columns]
    if absent:
        raise ValueError(f"{dataset} prompts.csv 缺列: {absent}")
    patient_ids = [str(pid) for pid in df["patient_id"]]
    paragraphs = [
        sep.join(_strip_sentence(value) for value in row)
        for row in df[cols].itertuples(index=False)
    ]
    empty = [pid for pid, para in zip(patient_ids, paragraphs) if not para.strip()]
    if empty:
        raise ValueError(f"{dataset} 空段落患者: {empty[:5]}")
    provenance = {
        "template_sha256": index.get("template_sha256", ""),
        "bank_fields": bank_fields,
        "subset": subset,
        "result_json": str(result_json),
        "result_json_sha256": _sha256(result_json.read_text(encoding="utf-8")),
        "prompt_bank_index": str(index_path),
        "sep": sep,
        "ckpt": DEFAULT_CKPT,
    }
    return paragraphs, patient_ids, provenance, index


def _sha256(blob: str) -> str:
    import hashlib

    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _strip_sentence(value) -> str:
    """模板句自带句号时先剥离,再以分隔符拼接(避免 'Stage II.. The')。"""
    sentence = str(value).strip()
    if sentence.endswith("."):
        sentence = sentence[:-1]
    return sentence


def _lazy_import_conch():
    repo_root = str(ROOT.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import torch
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

    return torch, create_model_from_pretrained, get_tokenizer


def encode_one(dataset: str, args) -> None:
    sep = args.sep
    paragraphs, patient_ids, provenance, prompt_index = load_joint_records(dataset, sep)
    out_root = joint_bank_dir(dataset)
    out_index = out_root / "field_index.json"

    key_fields = ("template_sha256", "sep", "ckpt", "result_json_sha256")
    if out_index.exists() and not args.overwrite:
        try:
            old = json.loads(out_index.read_text(encoding="utf-8"))
            if all(old.get(k) == provenance[k] for k in key_fields) \
                    and list(old.get("fields") or []) == provenance["subset"]:
                print(f"  [skip] joint bank 已存在且溯源一致: {out_root}")
                return
            print(f"  [stale] joint bank 溯源已变化,重建: {out_root}")
        except (json.JSONDecodeError, OSError):
            pass

    torch, create_model_from_pretrained, get_tokenizer = _lazy_import_conch()
    from tqdm import tqdm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = create_model_from_pretrained(model_cfg="conch_ViT-B-16", checkpoint_path=DEFAULT_CKPT)
    model = model.to(device).eval()
    tokenizer = get_tokenizer()

    # 截断警戒:模型上下文 128(末位留给 CLS),原始 token 长度 ≥128 会被截断
    raw_ids = tokenizer(paragraphs, truncation=False, add_special_tokens=True)["input_ids"]
    raw_max = max(len(ids) for ids in raw_ids)
    if raw_max >= 128:
        raise SystemExit(
            f"[joint] {dataset} 段落超长: raw_max={raw_max} >= 128;"
            f" 会被截断,请缩短模板或检查拼接分隔符"
        )
    print(f"  [joint] {dataset}: n_patients={len(patient_ids)} raw_max_tokens={raw_max}")

    # 与逐字段 bank 同配方:encode_text(embed_cls=False) → 段落级 CLS 向量 [1, 512]
    encoded = tokenizer(paragraphs, padding=True, truncation=True, return_tensors="pt")
    all_tokens = encoded["input_ids"]

    all_embeddings = []
    with torch.inference_mode():
        for i in tqdm(range(0, len(paragraphs), args.batch_size), desc=f"Encoding {dataset}"):
            tokens = all_tokens[i : i + args.batch_size].to(device)
            feats = model.encode_text(tokens, embed_cls=False)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embeddings.append(feats.cpu().float().numpy())
    embeddings = np.concatenate(all_embeddings, axis=0)
    if embeddings.shape != (len(patient_ids), int(prompt_index["embed_dim"])):
        raise ValueError(
            f"{dataset} 编码输出形状异常: {embeddings.shape} vs "
            f"({len(patient_ids)}, {prompt_index['embed_dim']})"
        )
    n_rows = 1

    out_root.mkdir(parents=True, exist_ok=True)
    pt_dir = out_root / "embeddings" / "pt"
    if pt_dir.exists():
        for stale in pt_dir.glob("*.pt"):
            stale.unlink()
    pt_dir.mkdir(parents=True, exist_ok=True)
    for pid, emb in zip(patient_ids, embeddings):
        matrix = torch.from_numpy(emb).reshape(n_rows, -1).contiguous()
        torch.save(matrix, pt_dir / f"{pid}.pt")

    joint_prompts = pd.DataFrame(
        {"patient_id": patient_ids, "joint_prompt": paragraphs}
    )
    joint_prompts.to_csv(out_root / "prompts_joint.csv", index=False)

    joint_index = {
        "dataset": dataset,
        "fields": provenance["subset"],
        "n_fields": len(provenance["subset"]),
        "n_rows": n_rows,
        "encoding_unit": "paragraph_cls",
        "embed_dim": int(prompt_index["embed_dim"]),
        "encoder": "CONCH",
        "ckpt": provenance["ckpt"],
        "missing_policy": "placeholder_sentence",
        "landmark_policy": prompt_index.get("landmark_policy"),
        "landmark_time": prompt_index.get("landmark_time"),
        "template_sha256": provenance["template_sha256"],
        "sep": sep,
        "subset_source": f"{provenance['result_json']}#recommended_subset",
        "result_json_sha256": provenance["result_json_sha256"],
        "source_prompt_bank": provenance["prompt_bank_index"],
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_patients": len(patient_ids),
    }
    out_index.write_text(json.dumps(joint_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"✅ joint bank: {out_root}  (n_patients={len(patient_ids)} n_rows={n_rows})")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    datasets = load_dataset_configs(ROOT / "datasets.json")
    names = resolve_dataset_names(args.dataset, datasets)
    if not names:
        raise SystemExit(f"[joint] 无匹配数据集: {args.dataset}")
    if args.dataset.strip().lower() == "all":
        names = [n for n in names if n in set(C.main_datasets())]
    print(f"[joint] datasets: {names}")
    for name in names:
        encode_one(name, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
