#!/usr/bin/env python3
"""实验三(单字段画像) MLP 线：派生癌种名单 + 生成 os/queue confs（幂等）。

- 名单派生：src/common/patient_set.py::main_datasets_by_label_events(100)（OS 主集，
  不硬编码；BRCA/LGG 等已转 PFI 的癌种自动排除）。
- 臂（每癌种，共用同一标签/split/bank）：
    full      FIELD_FULL=1（全字段，prompt bank）
    solo_f{i} 只含字段 i（prompt bank；FIELD_GREEDY 指向 arms/*.json，
              evaluate.py 现场解析名单∩bank → --field_idx，不物化切片）
    del_f{i}  全字段去掉字段 i（prompt bank，同上机制）
    solo_oh_f{i} 只含字段 i（onehot bank，稳健性臂）
- conf 命名：fp__{study}__{arm}_{DS}__landmark_0__mlp_clinic_flatten.conf（mlp 线
  专属前缀，避免与 SNN/Cox 线 conf 文件名冲突）；RUN_NAME 跨模型线同名是预期
  （结果由 modality 子目录区分）。
- 幂等：conf 文件名已存在于 os/{queue,running,done,failed} 任一桶则跳过。

运行（projects/ 根目录，SurvPGC env）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_profile_enqueue.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "Clinic_Analyzer"))

from common.patient_set import main_datasets_by_label_events  # noqa: E402
from dataset_deployment.registry import get_dataset_config  # noqa: E402

RESULTS_BASE = PROJECT_ROOT / "results" / "field_profile_lm0"
NESTED_LABELS = PROJECT_ROOT / "results" / "nested_lm0" / "labels"
SPLIT_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
OUTPUTS = PROJECT_ROOT / "outputs"
ARMS_DIR = RESULTS_BASE / "arms"
MLP_DIR = RESULTS_BASE / "mlp"
OS_BUCKETS = PROJECT_ROOT / "Clinic_Analyzer" / "configs" / "os"
QUEUE_DIR = OS_BUCKETS / "queue"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bank_fingerprint(fields: list) -> str:
    """与 Clinic_Analyzer/evaluate.py::_bank_fingerprint 同语义。"""
    blob = json.dumps(list(fields), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def conf_exists(name: str) -> bool:
    for bucket in ("queue", "running", "done", "failed"):
        if (OS_BUCKETS / bucket / name).exists():
            return True
    return False


def write_conf(name: str, body: str) -> bool:
    if conf_exists(name):
        return False
    (QUEUE_DIR / name).write_text(body, encoding="utf-8")
    return True


def main() -> int:
    datasets = main_datasets_by_label_events(100)
    print(f"[enqueue] 派生 OS 主集 ({len(datasets)}): {datasets}")

    ARMS_DIR.mkdir(parents=True, exist_ok=True)
    MLP_DIR.mkdir(parents=True, exist_ok=True)
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)

    report = {"datasets": [], "counts": {"written": 0, "existing": 0, "total": 0}}
    label_sha = {}
    split_sha = {}
    bank_sha = {}

    for ds in datasets:
        study = ds.lower().replace("-", "_")
        display = get_dataset_config(study).display_name
        prompt_idx = OUTPUTS / display / "field_bank" / "prompt" / "landmark_0" / "field_index.json"
        onehot_idx = OUTPUTS / display / "field_bank" / "onehot" / "landmark_0" / "field_index.json"
        label_file = NESTED_LABELS / f"{study}__landmark_0.csv"
        split_dir = SPLIT_ROOT / study

        if not prompt_idx.exists():
            raise SystemExit(f"[enqueue] prompt bank 缺失: {prompt_idx}")
        fields = [str(f) for f in json.loads(prompt_idx.read_text(encoding="utf-8"))["fields"]]
        n = len(fields)
        fp = bank_fingerprint(fields)
        if fp.startswith("?"):
            raise RuntimeError("unreachable")

        oh_ok = False
        oh_fields = None
        if onehot_idx.exists():
            oh_fields = [str(f) for f in json.loads(onehot_idx.read_text(encoding="utf-8"))["fields"]]
            oh_ok = oh_fields == fields
        if not oh_ok:
            print(f"[enqueue] WARN {ds}: onehot bank 缺失或字段名单与 prompt 不一致 -> 跳过 onehot 臂")

        for need in (label_file, split_dir):
            if not need.exists():
                raise SystemExit(f"[enqueue] 缺失: {need}")
        for f in range(5):
            if not (split_dir / f"splits_{f}.csv").exists():
                raise SystemExit(f"[enqueue] 缺失: {split_dir / f'splits_{f}.csv'}")

        # ---- hashes（标签/split/bank）----
        label_sha[study] = sha256_file(label_file)
        split_sha[study] = [sha256_file(split_dir / f"splits_{f}.csv") for f in range(5)]
        bank_sha[f"{study}__prompt"] = {
            "field_index_sha256": sha256_file(prompt_idx),
            "bank_fp": fp,
            "n_fields": n,
        }
        bank_sha[f"{study}__onehot"] = (
            {"field_index_sha256": sha256_file(onehot_idx), "bank_fp": bank_fingerprint(oh_fields), "n_fields": len(oh_fields)}
            if oh_ok else None
        )

        prompt_pt = OUTPUTS / display / "field_bank" / "prompt" / "landmark_0" / "embeddings" / "pt"
        onehot_pt = OUTPUTS / display / "field_bank" / "onehot" / "landmark_0" / "embeddings" / "pt"

        common = [
            "KIND=cindex",
            "EXP_GROUP='paper_lm0/runs'",
            f"RESULTS_BASE='{RESULTS_BASE}'",
            "PRESET='mlp_clinic_flatten'",
            f"STUDY='{study}'",
            "WANDB_MODE=disabled",
            "SEED=0",
            f"LABEL_FILE_PATH='{label_file}'",
            f"SPLIT_DIR_PATH='{split_dir}'",
        ]

        oh_fp = bank_fingerprint(oh_fields) if oh_ok else ""

        def conf_text(run_name: str, clinic_pt: Path, field_full: bool,
                      arm_json: Path | None, bank_fp_value: str) -> str:
            lines = [f"RUN_NAME='{run_name}__id_{bank_fp_value}'", f"BANK_FP='{bank_fp_value}'"]
            if field_full:
                lines.append("FIELD_FULL=1")
            if arm_json is not None:
                lines.append(f"FIELD_GREEDY='{arm_json}'")
            lines.append(f"CLINIC_DIR_PATH='{clinic_pt}'")
            return "\n".join(common + lines) + "\n"

        written = existing = 0

        # full
        name = f"fp__{study}__full_{display}__landmark_0__mlp_clinic_flatten__id_{fp}.conf"
        body = conf_text(f"tcga_{study}__fp_full_{display}__landmark_0", prompt_pt, True, None, fp)
        if write_conf(name, body):
            written += 1
        else:
            existing += 1

        for i, field in enumerate(fields):
            # solo / del arm json（同一 solo json 供 onehot 臂复用）
            solo_json = ARMS_DIR / f"{study}__solo_f{i}.json"
            del_json = ARMS_DIR / f"{study}__del_f{i}.json"
            solo_json.write_text(json.dumps({"recommended_subset": [field]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            del_json.write_text(
                json.dumps({"recommended_subset": [f for j, f in enumerate(fields) if j != i]}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            for arm, arm_json, run_arm, clinic_pt in (
                ("solo_f", solo_json, f"solo_f{i}", prompt_pt),
                ("del_f", del_json, f"del_f{i}", prompt_pt),
            ):
                name = f"fp__{study}__{arm}{i}_{display}__landmark_0__mlp_clinic_flatten__id_{fp}.conf"
                body = conf_text(f"tcga_{study}__fp_{run_arm}_{display}__landmark_0", clinic_pt, False, arm_json, fp)
                if write_conf(name, body):
                    written += 1
                else:
                    existing += 1

            if oh_ok:
                name = f"fp__{study}__solo_oh_f{i}_{display}__landmark_0__mlp_clinic_flatten__id_{oh_fp}.conf"
                body = conf_text(f"tcga_{study}__fp_solo_oh_f{i}_{display}__landmark_0", onehot_pt, False, solo_json, oh_fp)
                if write_conf(name, body):
                    written += 1
                else:
                    existing += 1

        report["datasets"].append({
            "dataset": ds, "study": study, "display": display, "n_fields": n,
            "bank_fp": fp, "onehot_ok": oh_ok,
            "arms": {"full": 1, "solo": n, "del": n, "solo_oh": n if oh_ok else 0},
        })
        report["counts"]["written"] += written
        report["counts"]["existing"] += existing
        report["counts"]["total"] += written + existing
        print(f"[enqueue] {ds}: n_fields={n} onehot={oh_ok} written={written} existing={existing}")

    payload = {
        "derivation": "main_datasets_by_label_events(100)（src/common/patient_set.py；OS endpoint 默认，PFI 癌种自动排除）",
        "datasets": [d["dataset"] for d in report["datasets"]],
        "arms_per_dataset": {d["dataset"]: d["arms"] for d in report["datasets"]},
        "counts": report["counts"],
        "label_sha256": label_sha,
        "split_sha256": split_sha,
        "bank_sha256": bank_sha,
        "queue_dir": str(QUEUE_DIR),
        "conf_template": (
            "KIND=cindex / EXP_GROUP='paper_lm0/runs' / RESULTS_BASE=<field_profile_lm0> / "
            "PRESET='mlp_clinic_flatten' / STUDY / WANDB_MODE=disabled / SEED=0 / "
            "LABEL_FILE_PATH=<nested_lm0/labels> / SPLIT_DIR_PATH=<5foldcv> / BANK_FP=<bank 指纹> / "
            "FIELD_FULL=1 (full 臂) 或 FIELD_GREEDY=<arms json> (solo/del 臂) / CLINIC_DIR_PATH=<bank embeddings/pt>"
        ),
        "note": "solo/del 臂经 FIELD_GREEDY 机制由 evaluate.py 现场解析名单∩bank→--field_idx（不物化切片文件），"
                "并自动写 field_resolution.json + 校验 BANK_FP。one-hot solo 臂复用同字段名单 json。"
                "RUN_NAME 按任务模板字面展开为 'tcga_{study}__fp_{arm}_{DS}__landmark_0'（study 已含 tcga_ 前缀"
                "→ 双 tcga_ 前缀）；与 SNN/Cox 线同名（三线一致，modality 子目录区分），结果落 "
                "results/field_profile_lm0/paper_lm0/runs/tcga_tcga_{study}__fp_{arm}_{DS}__landmark_0/。",
    }
    (MLP_DIR / "run_config.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[enqueue] 汇总: {report['counts']} -> {MLP_DIR / 'run_config.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
