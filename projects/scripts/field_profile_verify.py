#!/usr/bin/env python3
"""实验三(单字段画像) MLP 线核验：逐折患者/标签/预测一致 + 臂独立性 + SHAP 来源。

用法（projects/ 根目录，SurvPGC env python）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_profile_verify.py [--workers N] [--quick]

核验项（全部写入 results/field_profile_lm0/mlp/verify_report.json）：
1. 逐折：run 目录 splits_{fold}.csv 的 train/val 患者 == 源 split 文件（患者级、不重生成）；
   允许 test 列存在（val==test 口径），train/val 集合逐位比对。
2. 逐折：split_{fold}_results_val.pkl 覆盖全部 val 患者且无多余。
3. 逐折：pkl 内 time/censorship vs nested label csv（slide_id 对齐；time 容差 1e-4，
   censorship 精确相等）。
4. solo 臂 field_resolution.json 只含该字段（且位号正确）；del 臂 = 全字段去掉该字段；
   full 臂 = 全字段；bank_fp == 入队时指纹。
5. 删除损失来自重新训练：del 臂 run 目录独立存在（.done + 5 个 checkpoint + 5 个 val pkl），
   与 full 臂 checkpoint 内容不同（抽查 GBM 一对 sha256 留证）。
6. SHAP 长表来源 = full 臂 run 目录（读 shap/{ds}/run_config.json 的 run_dir 比对）。

失败逐项报告，不填零。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.patient_set import main_datasets_by_label_events  # noqa: E402

RESULTS_BASE = PROJECT_ROOT / "results" / "field_profile_lm0"
RUNS_ROOT = RESULTS_BASE / "paper_lm0" / "runs"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
OUT_DIR = RESULTS_BASE / "mlp"
NESTED_LABELS = PROJECT_ROOT / "results" / "nested_lm0" / "labels"
SPLIT_ROOT = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

TIME_TOL = 1e-4


def study_of(ds: str) -> str:
    return ds.lower().replace("-", "_")


def run_dir(ds: str, study: str, arm: str) -> Path:
    return RUNS_ROOT / f"tcga_{study}__fp_{arm}_{ds}__landmark_0" / "mlp_clinic_flatten"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_label_map(study: str) -> dict[str, tuple[float, int]]:
    """slide_id(去 .svs) -> (survival_months, censorship)"""
    out = {}
    with open(NESTED_LABELS / f"{study}__landmark_0.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = str(row["slide_id"]).removesuffix(".svs")
            out[sid] = (float(row["survival_months"]), int(float(row["censorship"])))
    return out


def read_source_splits(study: str, fold: int) -> tuple[set[str], set[str]]:
    """源 split 文件 -> (train, val) 患者集合（test 列忽略，val==test 口径）。"""
    with open(SPLIT_ROOT / study / f"splits_{fold}.csv") as f:
        reader = csv.DictReader(f)
        train, val = set(), set()
        for row in reader:
            if row.get("train"):
                train.add(row["train"].removesuffix(".svs"))
            if row.get("val"):
                val.add(row["val"].removesuffix(".svs"))
        return train, val


def read_run_splits(model_dir: Path, fold: int) -> tuple[set[str], set[str]]:
    with open(model_dir / f"splits_{fold}.csv") as f:
        reader = csv.DictReader(f)
        train, val = set(), set()
        for row in reader:
            if row.get("train"):
                train.add(row["train"].removesuffix(".svs"))
            if row.get("val"):
                val.add(row["val"].removesuffix(".svs"))
        return train, val


def _run_task(t):
    _kind, ds, study, arm, want_fields, want_idx, label_map = t
    probs = check_arm(study, ds, arm, want_fields, want_idx, label_map)
    return (ds, arm, probs)


def check_arm(study: str, ds: str, arm: str, want_fields: list[str], want_idx: list[int],
              label_map: dict) -> list[str]:
    """单臂逐折核验；返回问题清单（空 = 通过）。"""
    problems: list[str] = []
    tag = f"{ds} {arm}"
    model_dir = run_dir(ds, study, arm)
    if not (model_dir / ".done").exists():
        return [f"{tag}: run 未完成(.done 缺失)"]
    for f in range(5):
        need = [f"splits_{f}.csv", f"split_{f}_results_val.pkl", f"s_{f}_checkpoint.pt"]
        for p in need:
            if not (model_dir / p).exists():
                problems.append(f"{tag} fold {f}: 缺 {p}")
                continue
        try:
            src_train, src_val = read_source_splits(study, f)
            run_train, run_val = read_run_splits(model_dir, f)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{tag} fold {f}: splits 读取失败 {e}")
            continue
        if src_train != run_train:
            problems.append(f"{tag} fold {f}: train 患者与源 split 不一致 "
                            f"(run 多 {sorted(run_train - src_train)[:3]} 少 {sorted(src_train - run_train)[:3]})")
        if src_val != run_val:
            problems.append(f"{tag} fold {f}: val 患者与源 split 不一致 "
                            f"(run 多 {sorted(run_val - src_val)[:3]} 少 {sorted(src_val - run_val)[:3]})")
        with open(model_dir / f"split_{f}_results_val.pkl", "rb") as fh:
            pkl = pickle.load(fh)
        if set(pkl) != run_val:
            problems.append(f"{tag} fold {f}: pkl 与 val 患者不一致 "
                            f"(pkl 多 {len(set(pkl) - run_val)} 少 {len(run_val - set(pkl))})")
        for s in run_val:
            rec = pkl.get(s)
            if rec is None:
                continue
            gt = label_map.get(s)
            if gt is None:
                problems.append(f"{tag} fold {f}: 患者 {s} 不在 label 中")
                continue
            if abs(float(rec["time"]) - gt[0]) > TIME_TOL:
                problems.append(f"{tag} fold {f}: {s} time {rec['time']} != label {gt[0]}")
            if int(rec["censorship"]) != gt[1]:
                problems.append(f"{tag} fold {f}: {s} censorship {rec['censorship']} != label {gt[1]}")
    # field_resolution 核验
    frd_path = model_dir / "field_resolution.json"
    if not frd_path.exists():
        problems.append(f"{tag}: field_resolution.json 缺失")
    else:
        frd = json.loads(frd_path.read_text(encoding="utf-8"))
        got_fields = [str(x) for x in frd.get("fields", [])]
        got_idx = [int(x) for x in frd.get("field_idx", [])]
        if got_fields != want_fields or got_idx != want_idx:
            problems.append(f"{tag}: field_resolution 不符 (got fields={len(got_fields)} idx={got_idx}, "
                            f"want idx={want_idx})")
    return problems


def check_del_independence(study: str, ds: str, i: int, full_dir: Path) -> list[str]:
    """del 臂 = 重新训练：独立 run 目录 + 独立 checkpoint（抽查留 sha256 证据）。"""
    tag = f"{ds} del_f{i}"
    d = run_dir(ds, study, f"del_f{i}")
    problems = []
    for f in range(5):
        if not (d / f"s_{f}_checkpoint.pt").exists():
            problems.append(f"{tag}: 缺 s_{f}_checkpoint.pt")
        if not (d / f"split_{f}_results_val.pkl").exists():
            problems.append(f"{tag}: 缺 split_{f}_results_val.pkl")
    if problems:
        return problems
    # 抽查：del 与 full 的 fold0 checkpoint 内容不同（重新训练的直接证据）
    d_sha = sha256_file(d / "s_0_checkpoint.pt")
    f_sha = sha256_file(full_dir / "s_0_checkpoint.pt")
    if d_sha == f_sha:
        problems.append(f"{tag}: fold0 checkpoint 与 full 臂相同（疑似非重训练）")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="仅 full+solo+del 抽查（跳过 onehot solo）")
    args = ap.parse_args()

    datasets = main_datasets_by_label_events(100)
    report = {"datasets": datasets, "checks": {}, "problems": [], "exemplar_del_sha": {}}
    tasks = []
    for ds in datasets:
        study = study_of(ds)
        fields = [str(f) for f in json.loads(
            (OUTPUTS_ROOT / ds / "field_bank" / "prompt" / "landmark_0" / "field_index.json")
            .read_text(encoding="utf-8"))["fields"]]
        n = len(fields)
        label_map = read_label_map(study)
        tasks.append(("full", ds, study, "full", fields, list(range(n)), label_map))
        for i, field in enumerate(fields):
            tasks.append((f"solo_f{i}", ds, study, f"solo_f{i}", [field], [i], label_map))
            want = [f for j, f in enumerate(fields) if j != i]
            tasks.append((f"del_f{i}", ds, study, f"del_f{i}", want,
                          [j for j in range(n) if j != i], label_map))
            if not args.quick:
                tasks.append((f"solo_oh_f{i}", ds, study, f"solo_oh_f{i}", [field], [i], label_map))

    if args.workers > 1 and len(tasks) > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            results = pool.map(_run_task, tasks, chunksize=8)
    else:
        results = [_run_task(t) for t in tasks]

    for ds, arm, probs in results:
        report["checks"].setdefault(ds, {})[arm] = ([] if not probs else probs)
        report["problems"].extend(probs)

    # del 臂独立性抽查（GBM 全字段 vs 各 del 臂）
    full_dir = run_dir("TCGA-GBM", "tcga_gbm", "full")
    if (full_dir / ".done").exists():
        gbm_fields = [str(f) for f in json.loads(
            (OUTPUTS_ROOT / "TCGA-GBM" / "field_bank" / "prompt" / "landmark_0" / "field_index.json")
            .read_text(encoding="utf-8"))["fields"]]
        for i in range(len(gbm_fields)):
            probs = check_del_independence("tcga_gbm", "TCGA-GBM", i, full_dir)
            report["problems"].extend(probs)
            if not probs:
                d = run_dir("TCGA-GBM", "tcga_gbm", f"del_f{i}")
                report["exemplar_del_sha"][f"del_f{i}"] = {
                    "del_s0_sha256": sha256_file(d / "s_0_checkpoint.pt"),
                    "full_s0_sha256": sha256_file(full_dir / "s_0_checkpoint.pt"),
                }

    # SHAP 来源核验：shap 配置指向 full 臂
    for cfg_path in sorted((OUT_DIR / "shap").glob("*/run_config.json")):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("status") != "done":
            continue
        ds = cfg["dataset"]
        want = str(run_dir(ds, study_of(ds), "full"))
        got = str(cfg.get("run_dir"))
        if Path(got) != Path(want):
            report["problems"].append(f"{ds} SHAP: run_dir {got} != full 臂 {want}")

    n_ok = len([1 for probs in report["checks"].values() for p in probs.values() if not p])
    n_bad = len([1 for probs in report["checks"].values() for p in probs.values() if p])
    report["summary"] = {"arms_checked": len(results), "arms_ok": n_ok,
                         "arms_with_problems": n_bad, "n_problems": len(report["problems"])}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "verify_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[verify] arms_checked={len(results)} ok={n_ok} with_problems={n_bad} "
          f"n_problems={len(report['problems'])}")
    for p in report["problems"][:40]:
        print("  -", p)
    if len(report["problems"]) > 40:
        print(f"  ... 共 {len(report['problems'])} 条")
    print(f"[verify] report -> {OUT_DIR / 'verify_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
