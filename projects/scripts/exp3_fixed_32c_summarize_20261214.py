#!/usr/bin/env python3
"""Experiment 3 Stage 1: fixed-scheme + FULL 5-fold summary (2026-12-14).

Reads ``results/experiment3_fixed_32c_20261214/runs/<run_name>/<model>/
split_{0..4}_results.pkl`` for every ready plan row, computes the Harrell-style
test C-index with the project's dependency-free ``_concordance`` (ties get half
credit; higher risk means earlier event), and writes:

  summary/per_task_summary.csv   one row per (dataset, scheme, arm, model, fold)
  summary/per_arm_summary.csv    equal-weight 5-fold mean and fold count
  summary/README.md              protocol, blocked arms, excluded columns, GPU use

No scoring/export/bootstrap is started here; this stage only reports the
five-fold test C-index of the trained arms.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from field_graph.summary import _concordance  # noqa: E402

PLAN = ROOT / "results/experiment3_fixed_32c_20261214/job_plan_fixed_32c.csv"
OUT = ROOT / "results/experiment3_fixed_32c_20261214"
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"
TASK_ENCODING = "type_wise"
SCHEMES = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN", "FULL")
MODELS = ("mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox")


def load_plan(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["onehot_fields"] = (json.loads(row["onehot_fields"])
                                if row.get("onehot_fields") else [])
        row["excluded_columns"] = (json.loads(row["excluded_columns"])
                                   if row.get("excluded_columns") else [])
    return rows


def _task_meta(model_dir: Path) -> tuple[str | None, bool]:
    path = model_dir / "exp2_task.json"
    if not path.is_file():
        return None, False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, False
    return (str(payload.get("protocol") or "") or None,
            bool(payload.get("validate_only", False)))


def fold_cindex(pkl_path: Path) -> dict:
    try:
        with pkl_path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception as exc:  # defensive: a corrupt pkl is a failure, not a zero
        return {"n_test": 0, "n_events": 0, "test_cindex": float("nan"),
                "status": f"unreadable: {type(exc).__name__}: {exc}"}
    if not isinstance(payload, dict) or not payload:
        return {"n_test": 0, "n_events": 0, "test_cindex": float("nan"),
                "status": "empty_pkl"}
    times, events, risks = [], [], []
    for record in payload.values():
        if not isinstance(record, dict):
            continue
        times.append(record.get("time"))
        censorship = record.get("censorship")
        events.append(1 - int(float(censorship)) if censorship is not None else None)
        risks.append(record.get("risk"))
    value = _concordance(times, events, risks)
    status = "complete" if math.isfinite(value) else "not_estimable"
    return {"n_test": len(times), "n_events": sum(1 for event in events if event == 1),
            "test_cindex": value, "status": status}


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    return str(value)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def std(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / len(values))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--out", type=Path, default=None,
                        help="new type-wise result root; required (the historical "
                             "three-state root is read-only)")
    parser.add_argument("--only-dataset", default=None)
    args = parser.parse_args(argv)
    if args.out is None:
        raise SystemExit(
            "--out is required: pass a new type-wise result root; the historical "
            "three-state root is not writable by default")
    out_root: Path = args.out
    legacy_root = (ROOT / "results/experiment3_fixed_32c_20261214").resolve()
    if out_root.resolve() == legacy_root:
        raise SystemExit(
            "refusing to summarize the historical three-state experiment3 root; "
            "pass --out <new type-wise root>")

    rows = load_plan(args.plan)
    if args.only_dataset:
        rows = [row for row in rows if row["dataset"] == args.only_dataset]

    # Refuse to mix old three-state task metadata into a new summary.
    old_protocol = []
    for row in rows:
        model_dir = out_root / "runs" / row["run_name"] / row["model"]
        protocol, _validate_only = _task_meta(model_dir)
        if protocol not in (None, TASK_PROTOCOL):
            old_protocol.append((row["run_name"], row["model"], protocol))
    if old_protocol:
        raise SystemExit(
            "existing results use a different protocol than "
            f"{TASK_PROTOCOL!r}: {old_protocol[:3]} (and {len(old_protocol)} total); "
            "preserve the old root and use a new type-wise output directory")
    summary_dir = out_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    task_rows: list[dict] = []
    arm_rows: list[dict] = []
    blocked_rows: list[dict] = []
    for row in rows:
        model_dir = out_root / "runs" / row["run_name"] / row["model"]
        protocol, validate_only = _task_meta(model_dir)
        n_pkl = sum(1 for fold in range(5)
                    if (model_dir / f"split_{fold}_results.pkl").is_file())
        base = {
            "dataset": row["dataset"], "scheme": row["scheme"],
            "arm": row["arm"], "model": row["model"], "view": row["view"],
            "encoding": (TASK_ENCODING if protocol == TASK_PROTOCOL
                         else row["encoding"]), "endpoint": row["endpoint"],
            "vocab_scope": str(row.get("vocab_scope") or ""),
            "n_fields": int(row["n_fields"]),
            "n_excluded": len(row["excluded_columns"]),
        }
        fold_values: list[float] = []
        fold_statuses: list[str] = []
        for fold in range(5):
            pkl_path = model_dir / f"split_{fold}_results.pkl"
            if row["status"] != "ready":
                task_rows.append({**base, "fold": fold, "n_test": 0, "n_events": 0,
                                  "test_cindex": "", "protocol": "",
                                  "pkl_path": str(pkl_path),
                                  "status": "blocked" if row["status"].startswith("blocked")
                                            else "not_run"})
                fold_statuses.append("blocked")
                continue
            if not pkl_path.is_file():
                task_rows.append({**base, "fold": fold, "n_test": 0, "n_events": 0,
                                  "test_cindex": "", "protocol": protocol or "",
                                  "pkl_path": str(pkl_path), "status": "missing"})
                fold_statuses.append("missing")
                continue
            result = fold_cindex(pkl_path)
            fold_values.append(result["test_cindex"])
            fold_statuses.append(result["status"])
            task_rows.append({
                **base, "fold": fold, "n_test": result["n_test"],
                "n_events": result["n_events"],
                "test_cindex": fmt(result["test_cindex"]) if math.isfinite(result["test_cindex"]) else "nan",
                "protocol": protocol or "", "pkl_path": str(pkl_path),
                "status": result["status"],
            })
        finite = [value for value in fold_values if math.isfinite(value)]
        if row["status"] != "ready":
            arm_status = "blocked" if row["status"].startswith("blocked") else "not_run"
            arm_reason = row.get("reason", "")
        elif protocol != TASK_PROTOCOL or validate_only:
            if finite:
                arm_status = "partial"
                arm_reason = (f"exp2_task.json protocol={protocol!r} "
                              f"validate_only={validate_only}; folds=" + ",".join(
                                  f"{index}:{status}" for index, status in enumerate(fold_statuses)))
            elif n_pkl:
                arm_status = "failed"
                arm_reason = (f"exp2_task.json protocol={protocol!r} "
                              f"validate_only={validate_only}; n_pkl={n_pkl}")
            else:
                arm_status = "not_run"
                arm_reason = (f"exp2_task.json protocol={protocol!r} "
                              f"validate_only={validate_only}")
        elif all(status == "complete" for status in fold_statuses) and len(finite) == 5:
            arm_status = "complete"
            arm_reason = ""
        elif finite:
            arm_status = "partial"
            arm_reason = ("folds=" + ",".join(
                f"{index}:{status}" for index, status in enumerate(fold_statuses)))
        else:
            arm_status = "failed"
            arm_reason = ("folds=" + ",".join(
                f"{index}:{status}" for index, status in enumerate(fold_statuses)))
        arm_rows.append({
            **base,
            "n_folds_expected": 5,
            "n_folds_present": sum(1 for status in fold_statuses if status != "missing"
                                   and status != "blocked"),
            "n_folds_scored": len(finite),
            "mean_test_cindex": fmt(round(mean(finite), 6)) if finite else "",
            "std_test_cindex": fmt(round(std(finite), 6)) if finite else "",
            "min_test_cindex": fmt(round(min(finite), 6)) if finite else "",
            "max_test_cindex": fmt(round(max(finite), 6)) if finite else "",
            "status": arm_status,
            "reason": arm_reason,
        })
        if row["status"] != "ready":
            blocked_rows.append({
                "dataset": row["dataset"], "scheme": row["scheme"],
                "arm": row["arm"], "status": row["status"],
                "reason": row.get("reason", ""),
                "excluded_columns": json.dumps(row["excluded_columns"],
                                               ensure_ascii=False),
            })

    def write_csv(path: Path, records: list[dict]) -> None:
        columns: list[str] = []
        for record in records:
            for key in record:
                if key not in columns:
                    columns.append(key)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n",
                                    extrasaction="ignore")
            writer.writeheader()
            for record in records:
                writer.writerow(record)
        tmp.replace(path)
        print(f"[write] {path} ({len(records)} rows)", flush=True)

    write_csv(summary_dir / "per_task_summary.csv", task_rows)
    write_csv(summary_dir / "per_arm_summary.csv", arm_rows)
    write_csv(summary_dir / "blocked_arms.csv", blocked_rows)

    # Aggregates for the README result table (equal weight over arms).
    scheme_model: dict[tuple[str, str], list[dict]] = {}
    for row in arm_rows:
        scheme_model.setdefault((row["scheme"], row["model"]), []).append(row)
    aggregate_rows = []
    for scheme in SCHEMES:
        for model in MODELS:
            items = scheme_model.get((scheme, model), [])
            values = [float(item["mean_test_cindex"]) for item in items
                      if item["status"] == "complete"]
            aggregate_rows.append({
                "scheme": scheme, "model": model, "n_arms": len(items),
                "n_complete": sum(1 for item in items if item["status"] == "complete"),
                "n_partial": sum(1 for item in items if item["status"] == "partial"),
                "n_blocked": sum(1 for item in items if item["status"] == "blocked"),
                "mean_C_over_arms": round(mean(values), 6) if values else "",
            })
    write_csv(summary_dir / "per_scheme_model_summary.csv", aggregate_rows)

    # GPU usage from run_status.json.
    gpu_usage: dict[str, dict] = {}
    started_at = ""
    updated_at = ""
    status_path = out_root / "run_status.json"
    job_status_counts: dict[str, int] = {}
    if status_path.is_file():
        payload = json.loads(status_path.read_text(encoding="utf-8"))
        started_at = str(payload.get("started_at") or "")
        updated_at = str(payload.get("updated_at") or "")
        for info in (payload.get("jobs") or {}).values():
            job_status_counts[info.get("status", "")] = (
                job_status_counts.get(info.get("status", ""), 0) + 1)
            if info.get("status") == "complete" and info.get("elapsed_sec"):
                label = f"gpu{info.get('gpu')}" if str(info.get("gpu")) != "cpu" else "cpu"
                record = gpu_usage.setdefault(label, {"tasks": 0, "elapsed_sec": 0.0})
                record["tasks"] += 1
                record["elapsed_sec"] += float(info["elapsed_sec"])

    complete_arms = sum(1 for row in arm_rows if row["status"] == "complete")
    partial_arms = sum(1 for row in arm_rows if row["status"] == "partial")
    failed_arms = sum(1 for row in arm_rows if row["status"] == "failed")
    blocked_arms = sum(1 for row in arm_rows if row["status"] == "blocked")
    ready_arms = sum(1 for row in arm_rows if row["status"] != "blocked")
    excluded_by_arm: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        if row["status"] != "ready" or not row["excluded_columns"]:
            continue
        excluded_by_arm.setdefault((row["dataset"], row["scheme"]), row["excluded_columns"])
    n_excluded_arms = len(excluded_by_arm)
    n_excluded_columns = sum(len(values) for values in excluded_by_arm.values())

    lines = [
        "# 实验三 Stage 1：固定方案 + FULL（32 癌种，旧临床协议）",
        "",
        "## 结论式摘要",
        "",
        "- 数据集：32 个 TCGA 癌种（排除 PCPG）；24 OS + 8 PFI；固定 outer split，10,494 患者。",
        "- 对象：5 类固定配置臂（MULTISURV / SURVPGC / MMSURV / INTEGRATIVE_DNN / FULL）"
        " × 3 模型（MLP / SNN / Cox）× full 视图 × 5 折。",
        "- 口径：type-wise encoding（模型 R 一维二态）full-cohort catalogue；"
        "schema/vocab/rare 用全量固定患者，数值 mean/std 仅训练折；不按五折 bank 交集删列；"
        "训练走 `Clinic_Analyzer/evaluate.py::run_one` 默认旧临床协议（max_epochs=12、seed=0、"
        "全标签 qcut、legacy train+val+test 删失参考、best-val save_best_from_epoch=10、epoch Cox）。",
        f"- 结果：计划臂 {len(arm_rows)} 个（ready {ready_arms}、blocked {blocked_arms}）；"
        f"五折完整 {complete_arms}、partial {partial_arms}、failed {failed_arms}；"
        f"fold-common 丢列臂 {n_excluded_arms} 个、excluded 列 {n_excluded_columns} 个；"
        f"指标为逐折 test Harrell C 的 5 折等权均值。",
        "",
        "## 结果表（按方案×模型对臂等权汇总）",
        "",
        "| scheme | model | n_arms | complete | partial | blocked | mean_C_over_arms |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['scheme']} | {row['model']} | {row['n_arms']} | "
            f"{row['n_complete']} | {row['n_partial']} | {row['n_blocked']} | "
            f"{row['mean_C_over_arms']} |")
    lines += [
        "",
        "逐臂结果见 `summary/per_arm_summary.csv`，逐折结果见 `summary/per_task_summary.csv`。",
        "",
        "## 口径与字段支持",
        "",
        "- 论文方案字段来自 `results/exp3_paper_projection_20261212/projected_templates/"
        "<dataset>/<WORK>_fields.json` 的 `fields`；FULL 取 `full_columns.csv` 中 "
        "`in_formal_dp_pool=True` 的 `column_id`。",
        "- fold-common：逐折读取 `foldK/field_index.json`（标量 `fields`）与 "
        "`semantic_readout.index` 指向的 `readout_index.json`（`columns[].id`），"
        "取期望集合与五折可用列集合的交集训练；缺失列记入计划的 `excluded_columns`，"
        "不静默恢复。",
        f"- blocked 臂：{blocked_arms} 个（详见 `summary/blocked_arms.csv` 与 "
        "`preflight/job_classification.csv`）。",
        "",
        "## excluded 列（fold-common 不可编码列）",
        "",
    ]
    if excluded_by_arm:
        lines.append("| dataset | scheme | n_excluded | excluded_columns |")
        lines.append("|---|---|---|---|")
        for (dataset, scheme), excluded in sorted(excluded_by_arm.items()):
            lines.append(f"| {dataset} | {scheme} | {len(excluded)} | "
                         f"{'; '.join(excluded)} |")
    else:
        lines.append("无（所有方案字段五折可用）。")
    lines += [
        "",
        "## 协议与运行",
        "",
        f"- 任务协议：`{TASK_PROTOCOL}`（exp2_eval_one_20261212.py 写入）；"
        "未使用 `--fixed_final_epoch`，未修改任何训练语义。",
        f"- 计划：`{args.plan}`；运行状态：`{out_root / 'run_status.json'}`；"
        f"训练日志：`{out_root / 'logs/train'}`。",
        f"- 运行窗口：{started_at} → {updated_at or '未结束'}；"
        f"任务状态计数：{json.dumps(job_status_counts, ensure_ascii=False)}。",
        "- GPU 约束：仅使用 GPU 5/6/7，每卡 1 worker；Cox 走 2 个 CPU worker；"
        "启动时低于 1.5 GiB 空闲的卡被跳过并记录在 run_status.json。",
    ]
    if gpu_usage:
        lines.append("- 每卡累计任务耗时（仅 completed 任务）：")
        for label, record in sorted(gpu_usage.items()):
            lines.append(f"  - {label}: tasks={record['tasks']}, "
                         f"elapsed={record['elapsed_sec']/3600:.2f} h")
    lines += [
        "",
        "## 说明",
        "",
        "- `per_arm_summary.csv` 的 `mean_test_cindex` 为 5 折 test C 的等权均值；"
        "`n_folds_scored` 为可估计折数（Cox 非常量风险、pkl 可读且风险有限）。",
        "- blocked 臂没有训练，C 列为空；failed/partial 的原因写在 `reason` 列。",
    ]
    (summary_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {summary_dir / 'README.md'}", flush=True)
    summary_meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "plan": str(args.plan),
        "n_arms": len(arm_rows),
        "n_ready_arms": ready_arms,
        "n_complete_arms": complete_arms,
        "n_partial_arms": partial_arms,
        "n_failed_arms": failed_arms,
        "n_blocked_arms": blocked_arms,
        "n_arms_with_excluded_columns": n_excluded_arms,
        "n_excluded_columns": n_excluded_columns,
        "n_tasks_planned": len(rows),
        "vocab_scopes": sorted({str(row.get("vocab_scope") or "")
                                for row in rows}),
        "gpu_usage": gpu_usage,
        "job_status_counts": job_status_counts,
    }
    (summary_dir / "summary_meta.json").write_text(
        json.dumps(summary_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return 0 if failed_arms == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
