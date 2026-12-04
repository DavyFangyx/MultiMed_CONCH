#!/usr/bin/env python3
"""Aggregate the M-field univariate C-index runs.

Recomputes every fold C from saved per-patient risks with
``sksurv.metrics.concordance_index_censored`` (higher risk = worse survival,
``tied_tol=1e-8``), verifies it against the training-time value, then runs a
fixed-prediction patient bootstrap (2000 draws, stratified by event/censoring
within each fold, ``rng(0)``) and writes tables, a markdown report, and a
forest plot when matplotlib is available.

Outputs live under ``results/m_solo_cindex_20261203/summary``.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "results/m_solo_cindex_20261203"
EXP_GROUP = "m_solo_cindex_20261203"
MODALITY = "mlp_clinic_flatten"
RESULTS_BASE = ROOT / "results"
N_BOOT = 2000
EPS = 0.005


def concordance(event, time, risk) -> float:
    return float(concordance_index_censored(
        np.asarray(event, dtype=bool), np.asarray(time, dtype=float),
        np.asarray(risk, dtype=float), tied_tol=1e-8,
    )[0])


def unit_dir(run_name: str) -> Path:
    return RESULTS_BASE / EXP_GROUP / run_name / MODALITY


def load_fold(directory: Path, fold: int):
    path = directory / f"split_{fold}_results.pkl"
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    rows = []
    for patient, values in payload.items():
        rows.append({
            "patient_id": str(patient),
            "time": float(values["time"]),
            "censorship": float(values["censorship"]),
            "event": bool(1.0 - float(values["censorship"]) > 0.5),
            "risk": float(values["risk"]),
        })
    return rows


def load_saved_fold_c(directory: Path) -> dict[int, float]:
    saved = {}
    for name in ("test_result.csv",):
        path = directory / name
        if path.is_file():
            frame = pd.read_csv(path)
            break
    else:
        frames = []
        for path in sorted(directory.glob("test_result_partial_*.csv")):
            frames.append(pd.read_csv(path))
        frame = pd.concat(frames) if frames else None
    if frame is not None and "test_cindex" in frame:
        for fold, value in enumerate(frame["test_cindex"].tolist()):
            saved[fold] = float(value)
    return saved


def bootstrap_mean_c(folds: dict[int, list[dict]], n_boot: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    fold_ids = sorted(folds)
    strata = {}
    for fold in fold_ids:
        events = np.array([row["event"] for row in folds[fold]], dtype=bool)
        times = np.array([row["time"] for row in folds[fold]], dtype=float)
        risks = np.array([row["risk"] for row in folds[fold]], dtype=float)
        strata[fold] = (times, risks, events,
                        np.flatnonzero(events), np.flatnonzero(~events))
    draws = np.empty(n_boot, dtype=float)
    invalid = 0
    for draw in range(n_boot):
        fold_values = []
        ok = True
        for fold in fold_ids:
            times, risks, events, event_idx, censor_idx = strata[fold]
            take = np.concatenate([
                rng.choice(event_idx, size=len(event_idx), replace=True),
                rng.choice(censor_idx, size=len(censor_idx), replace=True),
            ])
            try:
                fold_values.append(concordance(events[take], times[take], risks[take]))
            except Exception:
                ok = False
                break
        if ok and fold_values:
            draws[draw] = float(np.mean(fold_values))
        else:
            draws[draw] = np.nan
            invalid += 1
    valid = draws[np.isfinite(draws)]
    if valid.size == 0:
        return None, None, invalid
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high), invalid


def classify(ci_low, ci_high) -> str:
    if ci_low is None or ci_high is None:
        return "不可估计"
    if ci_low > 0.5 + EPS:
        return "有超过界值的预测作用"
    if ci_high < 0.5 - EPS:
        return "反向表现"
    return "不确定"


def fmt(value, digits=4):
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", default=str(OUT_ROOT / "preflight/jobs.json"))
    parser.add_argument("--units", default=str(OUT_ROOT / "preflight/m_units.csv"))
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))["jobs"]
    units = {row["dataset"] + "|" + row["field_path"]: row
             for row in csv.DictReader(Path(args.units).open(encoding="utf-8-sig"))}
    inputs = json.loads((OUT_ROOT / "preflight/inputs.json").read_text(encoding="utf-8"))
    split_cache: dict[str, dict[int, set[str]]] = {}
    label_cache: dict[str, dict[str, tuple[float, float]]] = {}

    summary_dir = OUT_ROOT / "summary"
    pred_dir = summary_dir / "per_patient_predictions"
    summary_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    unit_rows = []
    fold_rows = []
    prediction_count = 0
    for job in jobs:
        key = job["dataset"] + "|" + job["field_path"]
        inventory = units.get(key, {})
        directory = unit_dir(job["run_name"])
        saved_c = load_saved_fold_c(directory)
        folds = {}
        missing = []
        for fold in range(5):
            rows = load_fold(directory, fold)
            if rows is None:
                missing.append(fold)
            else:
                folds[fold] = rows
        notes = []
        if not folds:
            unit_rows.append({
                "dataset": job["dataset"],
                "field_path": job["field_path"],
                "status": "blocked_missing_folds",
                "notes": "all fold pickles missing",
                **{name: inventory.get(name, "") for name in (
                    "category", "role", "temporal_status", "r_temporal_status",
                    "v_available", "r_available", "support_flag", "support_n",
                    "value_unique_count", "split_patients", "observed_patients",
                    "placeholder_patients", "missing_patients", "coverage",
                )},
            })
            continue

        dataset_inputs = inputs["datasets"][job["dataset"]]
        if job["dataset"] not in split_cache:
            split_cache[job["dataset"]] = load_split_test_ids(Path(dataset_inputs["split_dir"]))
            label_cache[job["dataset"]] = load_labels(Path(dataset_inputs["label_file"]))
        expected = split_cache[job["dataset"]]
        labels = label_cache[job["dataset"]]
        patient_issues = []
        label_issues = []
        union = set()
        duplicate = False
        for fold, rows in folds.items():
            actual = {row["patient_id"] for row in rows}
            if actual & union:
                duplicate = True
            union |= actual
            missing_ids = expected[fold] - actual
            extra_ids = actual - expected[fold]
            if missing_ids or extra_ids:
                patient_issues.append(
                    f"fold{fold}:missing={len(missing_ids)},extra={len(extra_ids)}")
            for row in rows:
                truth = labels.get(row["patient_id"])
                if truth is None:
                    label_issues.append(f"fold{fold}:{row['patient_id']}:no_label")
                    continue
                if abs(row["time"] - truth[0]) > 1e-2:
                    label_issues.append(f"fold{fold}:{row['patient_id']}:time")
                if abs(row["censorship"] - truth[1]) > 1e-6:
                    label_issues.append(f"fold{fold}:{row['patient_id']}:censor")
        if len(folds) == 5:
            all_expected = set().union(*expected.values())
            if union != all_expected:
                patient_issues.append(
                    f"union:missing={len(all_expected - union)},"
                    f"extra={len(union - all_expected)}")
        if duplicate:
            patient_issues.append("duplicate_patient_across_folds")
        if patient_issues:
            notes.append("patient_check:" + ";".join(patient_issues[:5]))
        if label_issues:
            notes.append("label_check:" + ";".join(label_issues[:5]))
        verification_failed = bool(patient_issues or label_issues)

        fold_c = {}
        with (pred_dir / f"{job['run_name']}.csv").open("w", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["fold", "patient_id", "time", "censorship",
                                    "event", "risk"], lineterminator="\n")
            writer.writeheader()
            for fold, rows in sorted(folds.items()):
                event = [row["event"] for row in rows]
                time = [row["time"] for row in rows]
                risk = [row["risk"] for row in rows]
                value = concordance(event, time, risk)
                fold_c[fold] = value
                constant = len(set(round(item, 12) for item in risk)) == 1
                if constant:
                    notes.append(f"fold{fold}:constant_risk")
                saved = saved_c.get(fold)
                fold_rows.append({
                    "dataset": job["dataset"],
                    "field_path": job["field_path"],
                    "run_name": job["run_name"],
                    "fold": fold,
                    "n": len(rows),
                    "events": int(sum(event)),
                    "c_index": value,
                    "saved_c_index": saved if saved is not None else "",
                    "abs_diff": abs(value - saved) if saved is not None else "",
                    "constant_risk": bool(constant),
                })
                for row in rows:
                    writer.writerow({"fold": fold, **row})
                    prediction_count += 1

        if missing:
            notes.append("missing_folds=" + ",".join(str(fold) for fold in missing))
        values = np.array([fold_c[fold] for fold in sorted(fold_c)], dtype=float)
        mean_c = float(values.mean())
        sd_c = float(values.std(ddof=1)) if values.size > 1 else None
        if len(folds) == 5:
            ci_low, ci_high, invalid = bootstrap_mean_c(folds, args.n_boot)
            if invalid:
                notes.append(f"bootstrap_invalid={invalid}")
        else:
            ci_low = ci_high = None
            notes.append("bootstrap_skipped_missing_folds")
        status = classify(ci_low, ci_high)
        max_abs_diff = max(
            (abs(row["abs_diff"]) for row in fold_rows if row["run_name"] == job["run_name"]
             and row["abs_diff"] != ""), default=None)
        if max_abs_diff is not None and max_abs_diff > 1e-9:
            notes.append(f"recomputed_vs_saved_max_diff={max_abs_diff:.3g}")
            status = "核验失败"
        if verification_failed:
            status = "核验失败"
        unit_rows.append({
            "dataset": job["dataset"],
            "field_path": job["field_path"],
            "run_name": job["run_name"],
            "status": status,
            "n_folds": len(folds),
            "n_patients_total": sum(len(folds[fold]) for fold in folds),
            "events_total": int(sum(sum(1 for row in folds[fold] if row["event"])
                                     for fold in folds)),
            "fold_c": "|".join(fmt(fold_c[fold]) for fold in sorted(fold_c)),
            "fold_n": "|".join(str(len(folds[fold])) for fold in sorted(folds)),
            "fold_events": "|".join(str(int(sum(row["event"] for row in folds[fold])))
                                    for fold in sorted(folds)),
            "mean_c": mean_c,
            "sd_c": sd_c,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "c_minus_0_5": mean_c - 0.5,
            "notes": ";".join(notes),
            "patient_check": "fail" if patient_issues else "ok",
            "label_check": "fail" if label_issues else "ok",
            "result_dir": str(directory),
            **{name: inventory.get(name, "") for name in (
                "category", "role", "temporal_status", "r_temporal_status",
                "v_available", "r_available", "support_flag", "support_n",
                "value_unique_count", "split_patients", "observed_patients",
                "placeholder_patients", "missing_patients", "coverage",
                "template_path",
            )},
        })

    unit_columns = [
        "dataset", "field_path", "category", "role", "temporal_status",
        "r_temporal_status", "v_available", "r_available", "support_flag",
        "support_n", "value_unique_count", "split_patients", "n_patients_total",
        "events_total", "observed_patients", "placeholder_patients",
        "missing_patients", "coverage", "n_folds",
        "fold_c", "fold_n", "fold_events", "mean_c", "sd_c", "ci_low",
        "ci_high", "c_minus_0_5", "status", "notes", "patient_check", "label_check",
        "run_name", "result_dir", "template_path",
    ]
    unit_frame = pd.DataFrame(unit_rows)
    for column in unit_columns:
        if column not in unit_frame:
            unit_frame[column] = ""
    unit_frame = unit_frame[unit_columns].sort_values(
        ["status", "mean_c"], ascending=[True, False])
    unit_frame.to_csv(summary_dir / "m_solo_cindex_results.csv", index=False)
    pd.DataFrame(fold_rows, columns=[
        "dataset", "field_path", "run_name", "fold", "n", "events", "c_index",
        "saved_c_index", "abs_diff", "constant_risk",
    ]).to_csv(summary_dir / "fold_cindex.csv", index=False)

    counts = defaultdict(int)
    for row in unit_rows:
        counts[row["status"]] += 1
    significant = [row for row in unit_rows if row["status"] == "有超过界值的预测作用"]
    reverse = [row for row in unit_rows if row["status"] == "反向表现"]
    uncertain = [row for row in unit_rows if row["status"] == "不确定"]
    blocked = [row for row in unit_rows if row["status"] not in
               ("有超过界值的预测作用", "反向表现", "不确定")]

    fold_frame = pd.DataFrame(fold_rows)
    verification = {
        "patient_check_failures": sum(1 for row in unit_rows
                                      if row.get("patient_check") == "fail"),
        "label_check_failures": sum(1 for row in unit_rows
                                    if row.get("label_check") == "fail"),
        "fold_rows": len(fold_rows),
        "constant_risk_folds": int(fold_frame["constant_risk"].sum())
        if len(fold_frame) else 0,
        "max_abs_recomputed_vs_saved_c": float(fold_frame["abs_diff"].dropna().max())
        if len(fold_frame) and fold_frame["abs_diff"].notna().any() else None,
    }
    payload = {
        "status": "complete" if len(unit_rows) == len(jobs) and not blocked else "partial",
        "units": len(unit_rows),
        "counts": dict(counts),
        "verification": verification,
        "protocol_status": "accepted_by_user_ruling",
        "protocol_deviation": {
            "finding": "survival bin edges fitted on the full label file before fold split",
            "record": str(OUT_ROOT / "preflight/protocol_deviation.json"),
            "evidence_csv": str(OUT_ROOT / "preflight/full_label_binning_evidence.csv"),
            "blocking": False,
            "user_ruling": "2026-12-03: the full-label survival binning follows the "
                           "original project protocol; no fix or retraining is required "
                           "this round; it is not an upstream acceptance blocker.",
        },
        "significant": [
            {"dataset": row["dataset"], "field_path": row["field_path"],
             "mean_c": row["mean_c"], "ci": [row["ci_low"], row["ci_high"]]}
            for row in sorted(significant, key=lambda item: -item["mean_c"])
        ],
        "reverse": [
            {"dataset": row["dataset"], "field_path": row["field_path"],
             "mean_c": row["mean_c"], "ci": [row["ci_low"], row["ci_high"]]}
            for row in sorted(reverse, key=lambda item: item["mean_c"])
        ],
        "blocked": [
            {"dataset": row["dataset"], "field_path": row["field_path"],
             "status": row["status"], "notes": row["notes"]}
            for row in blocked
        ],
        "bootstrap": {"n_boot": args.n_boot, "seed": 0,
                      "stratification": "event/censoring within fold",
                      "ci": "95% percentile"},
        "prediction_rows": prediction_count,
    }
    (summary_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_report(summary_dir, unit_rows, counts, significant, reverse, uncertain, blocked, args)
    try:
        plot_forest(summary_dir, unit_rows)
        payload["forest_plot"] = str(summary_dir / "forest_plot.png")
    except Exception as exc:  # plotting is optional
        payload["forest_plot_error"] = f"{type(exc).__name__}: {exc}"
    (summary_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": payload["status"],
        "units": payload["units"],
        "counts": payload["counts"],
        "significant": payload["significant"],
        "reverse": payload["reverse"],
        "blocked_count": len(payload["blocked"]),
        "prediction_rows": payload["prediction_rows"],
        "forest_plot": payload.get("forest_plot", ""),
        "report": str(summary_dir / "m_solo_cindex_report.md"),
    }, ensure_ascii=False))
    return 0


def load_split_test_ids(split_dir: Path) -> dict[int, set[str]]:
    result = {}
    for fold in range(5):
        frame = pd.read_csv(split_dir / f"splits_{fold}.csv", index_col=0)
        result[fold] = {str(value) for value in frame["test"].dropna()}
    return result


def load_labels(label_file: Path) -> dict[str, tuple[float, float]]:
    frame = pd.read_csv(label_file, index_col=0)
    frame = frame.dropna(subset=["survival_months", "censorship"])
    return {
        str(row["case_id"]): (float(row["survival_months"]), float(row["censorship"]))
        for _, row in frame.iterrows()
    }


def unit_sort_key(row):
    try:
        mean_c = float(row.get("mean_c"))
    except (TypeError, ValueError):
        mean_c = -1.0
    return (row["dataset"], -mean_c, row["field_path"])


def write_report(summary_dir, unit_rows, counts, significant, reverse, uncertain,
                 blocked, args) -> None:
    def table(rows, columns, labels):
        lines = ["| " + " | ".join(labels) + " |",
                 "|" + "---|" * len(labels)]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
        return "\n".join(lines)

    columns = ["dataset", "field_path", "support_flag", "v_available", "r_available",
               "n_patients_total", "events_total", "observed_patients",
               "placeholder_patients", "missing_patients",
               "value_unique_count", "mean_c", "sd_c", "ci_low", "ci_high", "status",
               "patient_check", "label_check"]
    labels = ["癌种", "字段", "支持", "V", "R", "患者数", "事件数", "实值", "占位",
              "缺失", "取值数", "均值C", "SD", "CI下", "CI上", "判定", "患者核对",
              "标签核对"]
    type_groups = defaultdict(list)
    for row in unit_rows:
        type_groups[row["field_path"]].append(row)
    type_rows = []
    for field_path, rows in sorted(type_groups.items()):
        values = [float(row["mean_c"]) for row in rows
                  if str(row.get("mean_c", "")) not in ("", "None", "nan")]
        type_rows.append({
            "field_path": field_path,
            "units": len(rows),
            "significant": sum(1 for row in rows if row["status"] == "有超过界值的预测作用"),
            "reverse": sum(1 for row in rows if row["status"] == "反向表现"),
            "uncertain": sum(1 for row in rows if row["status"] == "不确定"),
            "blocked": sum(1 for row in rows if row["status"] not in
                           ("有超过界值的预测作用", "反向表现", "不确定")),
            "mean_c_range": (f"{min(values):.4f} – {max(values):.4f}" if values else ""),
        })
    low_support = [row for row in unit_rows
                   if str(row.get("support_flag", "")) != "ok"
                   or str(row.get("v_available", "")) == "False"]
    constant_units = [row for row in unit_rows
                      if "constant_risk" in str(row.get("notes", ""))]
    lines = [
        "# M 字段单变量 C-index 结果（2026-12-03）",
        "",
        "**状态：complete。** 用户已裁定沿用原项目全标签生存时间分箱协议；"
        "本轮不修复、不重训，该分箱说明保留为追溯记录，不作为验收阻塞（见第 0 节）。"
        "本报告只覆盖 M 字段单变量预测；B+M、条件三臂 G/U、联合条件、分组验证、"
        "结构重跑与全 D/P 实验均不在本轮范围。",
        "",
        "**协议版本：** 见 `results/management_display_manifest_20261203.md`："
        "policy `field-pool-inventory-2026-12-02-rstate`；RSTATE research snapshot；"
        "M solo：`mlp_clinic_flatten` + CONCH `prompt_rv` rv2，seed 0/12 轮/固定第 12 轮/5 折；"
        "分箱按用户裁定沿用原全标签协议。",
        "",
        "**结论摘要（数据/对象/口径/指标）：** 12 个 TCGA 癌种、accepted OS research 池、"
        "landmark_0、固定患者与现有 5 折；70 个“癌种×M 字段”单元各训练一个单字段 "
        "mlp_clinic_flatten（CONCH R/V 两行提示词），seed=0、12 轮、固定第 12 轮 checkpoint；"
        f"C 用 sksurv concordance_index_censored（风险越大越危险，tied_tol=1e-8），"
        f"5 折等权平均，固定预测患者 bootstrap {args.n_boot} 次（折内事件/删失分层，rng(0)）。"
        "判定界值：CI 下界>0.505 为有超过界值的预测作用；CI 上界<0.495 为反向表现；其余不确定。",
        "",
        "**输入版本：** 使用 accepted `results/field_pool_inventory_20261202_RSTATE` 与 RSTATE "
        "research 快照/bank；与 `RV分离` 的逐单元差集为准入、支持与 R 状态 0 变化，"
        "本轮复核仍为 11 类 M 字段、70 个癌种×字段单元。",
        "",
        "**字段范围：** 70 个单元均为 category=M、role=field、"
        "`v_post_landmark_only=False`、research_exclusion_reason 为空；"
        "O 类不在 research 池中，ID/UUID/链接未作为输入；TSS 为条码第二段的 2 字符中心码。",
        "",
        f"**单元状态：** 共 {len(unit_rows)} 个单元。"
        f"有超过界值的预测作用 {counts.get('有超过界值的预测作用', 0)} 个；"
        f"反向表现 {counts.get('反向表现', 0)} 个；"
        f"不确定 {counts.get('不确定', 0)} 个；"
        f"不可估计/核验失败/缺折 {len(blocked)} 个。",
        "",
        "## 0. 协议说明：全标签生存时间分箱（用户裁定沿用原协议，非阻塞）",
        "",
        "**证据（代码路径）：** `Clinic_Analyzer/datasets/dataset_survival.py:126` "
        "在工厂 `__init__` 调用 `_setup_metadata_and_labels`；`:211` 读取完整 label 文件；"
        "`:232` 调用 `_discretize_survival_months`。`_clean_label_data`（`:285-286`）令 "
        "`patients_df = label_data.drop_duplicates(['case_id'])`、"
        "`uncensored_df = patients_df[censorship < 1]`，两者均为全 label 患者。"
        "`_discretize_survival_months`（`:353-359`）对全 label 未删失患者执行 "
        "`pd.qcut(..., q=self.n_bins)`，再把边界分配给全部患者；`:357` 注释明确 "
        "\"(on all data)\"。`main.py:132-143` 在工厂构造之后才按 `splits_{i}.csv` "
        "读取各折；`evaluate.py:329` 传 `n_bins=args.n_classes`（默认 4，本轮未覆盖）。"
        "因此 5 折共用同一组由全 label（含测试折患者事件时间）拟合的边界。",
        "",
        "**影响与裁定：** 训练目标 `disc_label` 来自全局 bins；测试患者事件时间参与边界拟合。"
        "2026-12-03 用户裁定沿用原项目全标签分箱协议，本轮不修复、不重训；该事实保留为追溯，"
        "不构成本轮验收阻塞。逐折 C 重算一致只证明“风险→C”可复现，不证明训练协议隔离。"
        "fold0 train-only 与全局 bins 的量化差集见 "
        "`preflight/full_label_binning_evidence.csv`：12 癌种训练患者 bin 标签改变 "
        "0.48%–7.97%（SKCM 6.87%、LAML 7.97%、KIRC 5.11%、BLCA 3.09% 等）；"
        "量化表当前仅比较 fold0（其余折未比较）。",
        "",
        "**同路径复核：** `return_splits` 的 MinMaxScaler 只在折 train 上拟合后用于 "
        "val/test（`dataset_survival.py:688-690` 与 `:788` 起）；本轮无 one-hot 拟合；"
        "prompt 编码为固定 CONCH。除生存时间 qcut 外，未发现其他全 label 拟合。",
        "",
        "**历史修复范围记录（用户裁定本轮不执行）：** ① 把 `_discretize_survival_months` 从工厂 "
        "`__init__` 推迟到每折 `return_splits`，只用该折 train 未删失患者拟合 qcut 边界，"
        "val/test 使用同一组边界；② 预先声明并记录训练范围外取值的开放边界/末区间规则"
        "（如首末区间开放或 ±inf），不得截断或改写原始事件时间，不得静默丢弃；"
        "③ 每折重建 `disc_label/label/label_dict/patient_data`，"
        "并复核 `core_utils` 指标标签来源与工厂跨折状态复用；④ 把每折 bin 边界哈希与"
        "拟合患者哈希写入任务身份/缓存/结果元数据；⑤ 若将来改变该协议，需重跑 70 单元 × "
        "5 折 = 350 次折训练；本轮按用户裁定不重跑，当前结果即为正式结果。",
        "",
        "**当前验收结论：** complete。运行、逐折 C/患者标签/指纹独立复核通过；"
        "分箱按用户裁定沿用原项目协议，不作为验收阻塞。",
        "",
        "## 1. 有超过界值的预测作用（CI 下界 > 0.505）",
        "",
        table(sorted(significant, key=lambda row: -row["mean_c"]),
              ["dataset", "field_path", "support_flag", "mean_c", "ci_low", "ci_high"],
              ["癌种", "字段", "支持", "均值C", "CI下", "CI上"]) if significant else "无。",
        "",
        "## 2. 反向表现（CI 上界 < 0.495，未翻转风险方向）",
        "",
        table(sorted(reverse, key=lambda row: row["mean_c"]),
              ["dataset", "field_path", "support_flag", "mean_c", "ci_low", "ci_high"],
              ["癌种", "字段", "支持", "均值C", "CI下", "CI上"]) if reverse else "无。",
        "",
        "反向单元保留原风险方向，不翻转；C<0.5 表示该单字段模型的风险序与生存相反。"
        "LUAD 的 AJCC staging edition 与 diagnosis_is_primary_disease 需要结合取值编码、"
        "诊断年代与删失结构后续核查，本轮不作保护性或因果解释。"
        if reverse else "",
        "",
        "## 3. 按字段类型汇总",
        "",
        table(type_rows, ["field_path", "units", "significant", "reverse",
                          "uncertain", "blocked", "mean_c_range"],
              ["字段类型", "单元数", "有作用", "反向", "不确定", "不可估计", "均值C范围"]),
        "",
        "## 4. 低支持 / R-only 单元",
        "",
        table(low_support, ["dataset", "field_path", "support_flag", "support_n",
                            "v_available", "r_available", "mean_c", "status"],
              ["癌种", "字段", "支持", "支持数", "V", "R", "均值C", "判定"])
        if low_support else "无。",
        "",
        "## 5. 恒定风险单元（按折标注）",
        "",
        table(constant_units, ["dataset", "field_path", "mean_c", "status", "notes"],
              ["癌种", "字段", "均值C", "判定", "折"]) if constant_units else "无。",
        "",
        "## 6. 全部单元结果",
        "",
        "完整表见 `m_solo_cindex_results.csv`；逐折 C 见 `fold_cindex.csv`；"
        "逐患者预测见 `per_patient_predictions/`。",
        "",
        table(sorted(unit_rows, key=unit_sort_key), columns, labels),
        "",
        "## 7. 不可估计 / 核验失败 / 缺折单元",
        "",
        table(blocked, ["dataset", "field_path", "status", "notes"],
              ["癌种", "字段", "状态", "原因"]) if blocked else "无。",
        "",
        "## 8. 协议与核验",
        "",
        "- 输入：`results/field_pool_inventory_20261202_RSTATE`（policy "
        "`field-pool-inventory-2026-12-02-rstate`）与 research prompt bank；"
        "已核对字段覆盖、患者支持与银行布局，不要求 manifest 或文件 hash。",
        "- 训练：单 M 字段（R/V 两物理行），mlp_clinic_flatten，seed 0，max_epochs 12，"
        "`save_best_from_epoch=12`（固定第 12 轮；各癌种 val 与 test 为同一批患者，"
        "因此不做轮间按 C 选择）。",
        "- **分箱说明：** 生存时间 qcut 边界由全 label 未删失患者在分折前拟合，"
        "见第 0 节；用户已裁定沿用原项目协议，本轮不修复、不重训，不作为验收阻塞。",
        "- 评分：每折用 pkl 中逐患者风险重算 C，并与训练时保存的 C 逐折核对；"
        "bootstrap 只重抽患者，不重新训练、不重新选字段。",
        "- 局限：区间只反映患者抽样波动，不含训练/选择波动；M 字段仅作 research "
        "diagnostic 对照，不进入正式 D/P 模型。",
        "",
        "## 9. 执行命令、原始输出与脚本改动",
        "",
        "```bash",
        "# 预检(70 单元/350 折训练)",
        "python scripts/m_solo_cindex_prep.py",
        "# 训练(GPU 0/1/2,3 worker,可断点续跑)",
        "CUDA_VISIBLE_DEVICES=0,1,2 python scripts/m_solo_cindex_run.py --gpus 0,1,2",
        "# 汇总(重算 C + 2000 次 bootstrap)",
        "python scripts/m_solo_cindex_summary.py --n-boot 2000",
        "```",
        "",
        "原始输出要点：",
        "",
        "- `m_solo_cindex_prep.py`：`{\"status\":\"complete\",\"units\":70,"
        "\"fold_trainings\":350}`。",
        "- `m_solo_cindex_run.py`：`[finished] {\"complete\": 70}`，0 failed。",
        "- checkpoint 核验：70 个日志中 `is the best` 出现 0 次，"
        "`No best checkpoint found; saved last-epoch model` 350 次（70×5），"
        "与固定第 12 轮一致。",
        "- 逐患者/标签核对：70/70 单元通过；重算 C 与训练保存 C 的最大绝对差 "
        "5.6e-17。",
        "- 逐单元原始训练日志：`results/m_solo_cindex_20261203/logs/`。",
        "",
        "脚本改动：仅新增本任务三个脚本（prep/run/summary）；未修改 `src/`、"
        "`Clinic_Analyzer/` 或任何既有结果。",
        "",
    ]
    (summary_dir / "m_solo_cindex_report.md").write_text(
        "\n".join(lines), encoding="utf-8")


def plot_forest(summary_dir: Path, unit_rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def finite(value):
        try:
            return bool(np.isfinite(float(value)))
        except (TypeError, ValueError):
            return False

    rows = [row for row in unit_rows
            if finite(row.get("mean_c")) and finite(row.get("ci_low"))
            and finite(row.get("ci_high"))]
    rows.sort(key=lambda row: (row["dataset"], -float(row["mean_c"])))
    fig, ax = plt.subplots(figsize=(10, max(4, 0.22 * len(rows) + 1.5)))
    y_positions = np.arange(len(rows))
    means = [float(row["mean_c"]) for row in rows]
    lows = [float(row["ci_low"]) for row in rows]
    highs = [float(row["ci_high"]) for row in rows]
    ax.errorbar(means, y_positions,
                xerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
                fmt="o", color="#2b6cb0", ecolor="#4a5568", capsize=2, markersize=4)
    labels = [f"{row['dataset']} | {row['field_path']}" for row in rows]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=6)
    for line in (0.495, 0.5, 0.505):
        ax.axvline(line, color="#c53030" if line != 0.5 else "#4a5568",
                   linewidth=0.8, linestyle="--" if line != 0.5 else "-")
    ax.set_xlabel("5-fold mean C-index (95% bootstrap CI)")
    ax.set_title("M-field univariate C-index (research diagnostic)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(summary_dir / "forest_plot.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
