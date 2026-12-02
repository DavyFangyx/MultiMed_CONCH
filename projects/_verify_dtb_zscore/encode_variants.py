"""Check 2 编码步: 把 GBM days_to_birth 的提示词数值做变体，用 CONCH 重编码。

变体(除数值外句子模板与银行完全一致,只动数字):
  - zscore: 数值做 z-score 标准化(均值/标准差在 592 名银行患者上计算)
  - years : 数值换算成年(days / 365.25), 与 age_at_index 同量级
输出: _verify_dtb_zscore/TCGA-GBM/greedy/prompt/landmark_0/subsets/G1_{variant}_dtb/embeddings/pt/{patient}.pt
      每文件 = (1, 512) float32, 与现有 subset pt 同格式(银行编码做了 L2 归一化,此处同样处理)。
运行环境: conda env conch (CUDA_VISIBLE_DEVICES="" → CPU)
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))  # REPO_ROOT = CONCH-main, conch 包在其下
PROMPTS = ROOT / "outputs" / "TCGA-GBM" / "field_bank" / "prompt" / "landmark_0" / "prompts.csv"
CKPT = ROOT.parent.parent / "CONCH" / "pytorch_model.bin"
OUT_BASE = Path(__file__).resolve().parent / "TCGA-GBM" / "greedy" / "prompt" / "landmark_0" / "subsets"

NUM_RE = re.compile(r"The patient was born (\d+) days before the index date\.")

VARIANTS = {
    "zscore": lambda x, mean, std: f"The patient was born {(x - mean) / std:.4f} days before the index date.",
    "years": lambda x, mean, std: f"The patient was born {x / 365.25:.4f} years before the index date.",
}


def main():
    rows = []
    with open(PROMPTS, encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            m = NUM_RE.search(rec["demographic_days_to_birth_template"])
            if not m:
                raise SystemExit(f"无法解析提示词数值: {rec['demographic_days_to_birth_template']}")
            rows.append((rec["patient_id"], float(m.group(1))))

    days = [d for _, d in rows]
    mean = sum(days) / len(days)
    std = math.sqrt(sum((d - mean) ** 2 for d in days) / len(days))
    print(f"n={len(rows)}  days mean={mean:.2f} std={std:.2f}")

    import torch
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"encode device: {device}")
    model, _ = create_model_from_pretrained(model_cfg="conch_ViT-B-16", checkpoint_path=str(CKPT))
    model = model.to(device).eval()
    tokenizer = get_tokenizer()

    manifest = {"n_patients": len(rows), "days_mean": mean, "days_std": std}
    for variant, build in VARIANTS.items():
        prompts = [build(d, mean, std) for _, d in rows]
        encoded = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
        tokens = encoded["input_ids"]
        all_feats = []
        with torch.inference_mode():
            for i in range(0, len(prompts), 64):
                feats = model.encode_text(tokens[i : i + 64].to(device), embed_cls=False)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                all_feats.append(feats.cpu().float())
        embs = torch.cat(all_feats, dim=0)  # (n, 512)

        pt_dir = OUT_BASE / f"G1_{variant}_dtb" / "embeddings" / "pt"
        pt_dir.mkdir(parents=True, exist_ok=True)
        for (pid, _), emb in zip(rows, embs):
            torch.save(emb.unsqueeze(0), pt_dir / f"{pid}.pt")  # (1,512) 同 subset 格式
        manifest[variant] = {"n_files": len(rows), "pt_dir": str(pt_dir), "sample": prompts[0]}
        print(f"[{variant}] {len(rows)} prompts encoded -> {pt_dir}  样例: {prompts[0]}")

    out_json = Path(__file__).resolve().parent / "encode_manifest.json"
    out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest -> {out_json}")


if __name__ == "__main__":
    main()
