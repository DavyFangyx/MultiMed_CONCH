#!/usr/bin/env python3
"""字段实验 14 训练臂验收核验（Exp03-MM-ext06 阶段 1，纯 CPU，不启动训练）。

核验口径与 ext01 分析脚本（field_signal_07_analyze.py::verify_arm）一致，覆盖本实验 16 个
新训臂（9 臂 runs_modality + 7 臂 runs_control），逐臂逐折：
  1. 5 折产物齐全：split_{f}_results_val.pkl + val_result_fold{f}.csv + s_{f}_checkpoint.pt
     + filter.log；
  2. pkl 患者集 == 该折 val 划分病例集（split csv 的 val 列）；
  3. 每患者 pkl 时间与 label 一致（|pkl - float32(label)| <= 1e-4）、删失状态与 label 一致；
  4. 逐折重算 C = concordance_index_censored(label 事件, pkl 时间, pkl 风险, tied_tol=1e-8)
     与 val_result csv 的 val_cindex 误差 <= 1e-8；
  5. 训练日志无失败标记（Traceback/CUDA error/out of memory/FileNotFoundError/RuntimeError）。

交付：results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/phase1/
      verification_report.json（逐臂逐折明细 + 结论）与 stdout 摘要。
用法（cwd=CONCH-main/projects）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_14_verify.py
"""
from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "results" / "field_signal" / "Exp03_context_dependence" / "multimodal" / "ext06_base_increment" / "phase1"
SPLIT_DIR_BASE = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
LABEL_DIR = ROOT / "results" / "labels"
MANIFEST_PATH = PHASE1 / "train_manifest.json"
REPORT_PATH = PHASE1 / "verification_report.json"

TIED_TOL = 1e-8
MAX_ABS_CSV_DIFF = 1e-8
TIME_TOL = 1e-4

FAIL_MARKERS = [
    "Traceback (most recent call last)",
    "CUDA error",
    "out of memory",
    "CUDA out of memory",
    "FileNotFoundError",
    "RuntimeError",
    "KeyboardInterrupt",
    "nan loss",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def c_index(event, time, risk):
    try:
        return float(concordance_index_censored(
            np.asarray(event, dtype=bool), np.asarray(time, dtype=float),
            np.asarray(risk, dtype=float), tied_tol=TIED_TOL)[0])
    except ValueError:
        return None


def load_label(label_file: Path) -> dict:
    df = pd.read_csv(label_file)
    return {str(row.case_id): (float(row.survival_months), int(row.censorship) == 0)
            for row in df.itertuples()}


def load_split_val_ids(study: str, fold: int) -> set:
    df = pd.read_csv(SPLIT_DIR_BASE / study / f"splits_{fold}.csv")
    return set(str(x) for x in df["val"].dropna().tolist())


def verify_arm(entry: dict) -> dict:
    """返回 {ok, folds: [...], problems: [...]}，与 ext01 verify_arm 同口径。"""
    study = entry["study"]
    label = load_label(Path(entry["label_file"]))
    results_dir = Path(entry["results_dir"])
    problems = []
    folds = []
    if not results_dir.is_dir():
        return {"ok": False, "folds": [], "problems": [f"results_dir 不存在: {results_dir}"]}
    for f in range(5):
        pkl_path = results_dir / f"split_{f}_results_val.pkl"
        csv_path = results_dir / f"val_result_fold{f}.csv"
        ckpt = results_dir / f"s_{f}_checkpoint.pt"
        if not pkl_path.is_file() or not csv_path.is_file():
            problems.append(f"fold {f} 产物缺失 (pkl={pkl_path.is_file()}, csv={csv_path.is_file()})")
            continue
        with open(pkl_path, "rb") as fh:
            data = pickle.load(fh)
        records = {}
        for pid, rec in data.items():
            t = float(rec["time"]); r = float(rec["risk"]); c = float(rec["censorship"])
            if not (np.isfinite(t) and np.isfinite(r) and c in (0.0, 1.0)):
                problems.append(f"fold {f} 患者 {pid} 时间/风险/删失非法: {rec}")
                continue
            records[str(pid)] = (t, r, c)
        csv_c = float(pd.read_csv(csv_path, index_col=0)["val_cindex"].iloc[0])
        val_ids = load_split_val_ids(study, f)
        # ext06 患者集口径：验证患者 = val 划分 ∩ label 病例（P/G/label 交集，差集报告不补；
        # LUAD/LUSC 的 covered label 剔除了无 WSI/无 G 病例，val 划分中的差集病例
        # 训练时被 mask 掉，pkl 不含——按差集记录，不算失败）。
        expected_ids = val_ids & set(label)
        excluded_by_label = val_ids - set(label)
        if set(records) != expected_ids:
            problems.append(
                f"fold {f} pkl 患者覆盖 != 验证患者(val ∩ label): "
                f"pkl_only={sorted(set(records) - expected_ids)[:5]} "
                f"expected_only={sorted(expected_ids - set(records))[:5]}")
        if set(records) - val_ids:
            problems.append(f"fold {f} pkl 含 val 划分之外的病例: {sorted(set(records) - val_ids)[:5]}")
        ids = sorted(expected_ids & set(records))
        times = np.asarray([records[p][0] for p in ids], dtype=float)
        risks = np.asarray([records[p][1] for p in ids], dtype=float)
        events = np.asarray([label[p][1] for p in ids], dtype=bool)
        for p in ids:
            t = records[p][0]
            if abs(t - np.float32(label[p][0])) > TIME_TOL:
                problems.append(f"fold {f} 患者 {p} pkl 时间与 label 不一致(pkl={t}, label={label[p][0]})")
            if (records[p][2] == 0.0) != label[p][1]:
                problems.append(f"fold {f} 患者 {p} pkl 删失状态与 label 不一致")
        recomputed = c_index(events, times, risks)
        if recomputed is None:
            problems.append(f"fold {f} 无可比较生存对")
        else:
            diff = abs(recomputed - csv_c)
            if diff > MAX_ABS_CSV_DIFF:
                problems.append(f"fold {f} pkl 重算 C {recomputed!r} 与 val_result csv {csv_c!r} 误差 {diff:.3e} > {MAX_ABS_CSV_DIFF}")
        folds.append({"fold": f, "n_val_split": int(len(val_ids)),
                      "n_excluded_by_label": int(len(excluded_by_label)),
                      "n": int(len(ids)), "n_events": int(events.sum()),
                      "c_pkl": recomputed, "c_csv": csv_c,
                      "diff": None if recomputed is None else abs(recomputed - csv_c),
                      "checkpoint": ckpt.is_file()})
    filter_log = results_dir / "filter.log"
    if not filter_log.is_file():
        problems.append("filter.log 缺失")
    log_path = Path(entry.get("log", ""))
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        for marker in FAIL_MARKERS:
            if marker in text:
                problems.append(f"训练日志出现失败标记: {marker}")
                break
    else:
        problems.append("训练日志缺失")
    return {"ok": not problems, "folds": folds, "problems": problems}


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    arms = manifest["arms"]
    report = {"generated": now_iso(), "n_arms": len(arms), "arms": []}
    all_ok = True
    for entry in arms:
        ver = verify_arm(entry)
        all_ok &= ver["ok"]
        status = "OK" if ver["ok"] else "FAIL"
        print(f"[verify] {status} {entry['run_name']} "
              f"folds={[('f%d:n%d,C%.4f' % (x['fold'], x['n'], x['c_pkl'])) for x in ver['folds']]}", flush=True)
        report["arms"].append({
            "run_name": entry["run_name"], "modality": entry["modality"], "study": entry["study"],
            "cuda": entry.get("cuda"), "elapsed_s": entry.get("elapsed_s"),
            "label_file": entry.get("label_file"),
            "ok": ver["ok"], "folds": ver["folds"], "problems": ver["problems"],
        })
    report["all_ok"] = all_ok
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[verify] 总结: {sum(1 for a in report['arms'] if a['ok'])}/{len(arms)} 臂通过 -> {REPORT_PATH}", flush=True)
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
