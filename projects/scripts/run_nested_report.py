"""嵌套 CV 三臂同划分对照报表(Exp02-method02)。

口径:
  * 搜索臂(无偏) = run_nested.py 产出的 nested_result.json(外层 5 折测试 c-index 均值)
  * 论文/FULL 臂(无偏) = 固定子集在新统一划分上的 5 折 CV per-fold(固定子集无选择,
    普通 5 折 CV 即无偏;结果在 results/nested_lm0/paper_lm0/runs/)
  * 旧有偏口径 = results/greedy_lm0/two_arm.csv(C=搜索轨迹分,B=论文臂)与
    Test_6 A0_full(旧划分)——只用于量化选择偏差,不再作为结论口径

输出:
  * results_display/Exp02_field_selection/nested/nested_compare.csv  按 work 对照
  * results_display/Exp02_field_selection/nested/nested_full.csv     FULL 对照
  * results_display/Exp02_field_selection/nested/{dataset}.json      逐折子集与稳定性
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.patient_set import display_to_study  # noqa: E402
from common.patient_set import validate_endpoint_for_dataset  # noqa: E402
from greedy.clinic import DEFAULT_ANALYZER_DIR, read_cindex, results_dir  # noqa: E402

RESULTS_BASE = ROOT / "results" / "nested_lm0"
DISPLAY_ROOT = ROOT / "results_display" / "Exp02_field_selection" / "nested"
OLD_TWO_ARM = ROOT / "results" / "greedy_lm0" / "two_arm.csv"
OLD_FULL_RESULT = ROOT / "results" / "Test_6_search" / "prompt" / "landmark_0" / "cap_400"
WORKS = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")
MODALITY = "mlp_clinic_flatten"
PILOT_DATASETS = ("TCGA-GBM", "TCGA-LGG", "TCGA-PAAD")


def _main_datasets() -> list[str]:
    from common.patient_set import main_datasets_by_label_events

    return main_datasets_by_label_events(threshold=100)


def nested_result(dataset: str) -> dict | None:
    path = RESULTS_BASE / "search" / dataset / "nested_result.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def arm_run_dir(dataset: str, scheme: str) -> Path:
    study = display_to_study(dataset)
    run_name = f"{study}__{scheme}__landmark_0"
    return results_dir(DEFAULT_ANALYZER_DIR, "paper_lm0/runs", run_name, MODALITY,
                       results_dir_base=RESULTS_BASE)


def arm_5fold(dataset: str, scheme: str) -> dict | None:
    """固定子集在新划分上的 5 折 CV(无选择 → 无偏)。"""
    path = arm_run_dir(dataset, scheme)
    if not path.exists() or not list(path.glob("val_result_fold*.csv")):
        return None
    payload = read_cindex(path, prefer_val=True)
    return {"mean": payload["c_index_mean"], "std": payload["c_index_std"],
            "per_fold": payload["per_fold"]}


def old_full_biased(dataset: str) -> dict | None:
    path = OLD_FULL_RESULT / dataset / "A0_full" / MODALITY / "seed_0" / "result.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {"mean": payload.get("best_cv_c_mean"), "folds": payload.get("recommended_cv_folds")}


def old_two_arm_rows(dataset: str) -> dict[str, dict]:
    if not OLD_TWO_ARM.exists():
        return {}
    out = {}
    with OLD_TWO_ARM.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("dataset") == dataset:
                out[row["work"]] = row
    return out


def build_compare(dataset: str) -> dict:
    nested = nested_result(dataset)
    old_rows = old_two_arm_rows(dataset)
    rows = []
    for work in WORKS:
        new_arm = arm_5fold(dataset, f"work_lm0_{work}_{dataset}")
        old = old_rows.get(work, {})
        rows.append({
            "dataset": dataset, "work": work,
            "nested_search_mean": nested["outer_test_c_index_mean"] if nested else None,
            "nested_search_std": nested["outer_test_c_index_std"] if nested else None,
            "paper_new_mean": new_arm["mean"] if new_arm else None,
            "paper_new_std": new_arm["std"] if new_arm else None,
            "delta_nested": ((nested["outer_test_c_index_mean"] - new_arm["mean"])
                             if nested and new_arm else None),
            "search_old_biased": float(old["C_c"]) if old.get("C_c") not in (None, "") else None,
            "paper_old_biased": float(old["B_c"]) if old.get("B_c") not in (None, "") else None,
            "delta_old": (float(old["delta_C_minus_B"]) if old.get("delta_C_minus_B") not in (None, "") else None),
        })
    return {"dataset": dataset, "nested": nested, "rows": rows}


def build_full(dataset: str) -> dict:
    nested = nested_result(dataset)
    new_full = arm_5fold(dataset, f"full_lm0_{dataset}")
    old_full = old_full_biased(dataset)
    return {
        "dataset": dataset,
        "nested_search_mean": nested["outer_test_c_index_mean"] if nested else None,
        "nested_search_std": nested["outer_test_c_index_std"] if nested else None,
        "full_new_mean": new_full["mean"] if new_full else None,
        "full_new_std": new_full["std"] if new_full else None,
        "full_old_biased": old_full["mean"] if old_full else None,
        "delta_nested_full": ((nested["outer_test_c_index_mean"] - new_full["mean"])
                              if nested and new_full else None),
        "bias_gap_search": ((old_full["mean"] - nested["outer_test_c_index_mean"])
                            if nested and old_full else None),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="嵌套 CV 三臂对照报表")
    parser.add_argument("--datasets", default=None, help="逗号分隔；默认当前 OS 主集")
    args = parser.parse_args(argv)
    datasets = ([x.strip() for x in args.datasets.split(",") if x.strip()]
                if args.datasets else _main_datasets())
    for dataset in datasets:
        validate_endpoint_for_dataset(dataset, "OS")

    compare_rows, full_rows = [], []
    DISPLAY_ROOT.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        compare = build_compare(dataset)
        full = build_full(dataset)
        compare_rows.extend(compare["rows"])
        full_rows.append(full)
        status = []
        if compare["nested"] is None:
            status.append("缺 nested_result.json(先跑 nested_search 臂)")
        if all(row["paper_new_mean"] is None for row in compare["rows"]):
            status.append("缺论文臂新划分结果(先跑 nested_arms deleak)")
        print(f"[nested_report] {dataset}: nested_mean="
              f"{compare['nested']['outer_test_c_index_mean'] if compare['nested'] else 'NA'} "
              + ("; ".join(status) if status else "OK"))
        (DISPLAY_ROOT / f"{dataset}.json").write_text(
            json.dumps(compare["nested"] or {}, ensure_ascii=False, indent=2, default=list) + "\n",
            encoding="utf-8",
        )
    write_csv(DISPLAY_ROOT / "nested_compare.csv", compare_rows)
    write_csv(DISPLAY_ROOT / "nested_full.csv", full_rows)
    print(f"[nested_report] wrote {DISPLAY_ROOT}/nested_compare.csv "
          f"({len(compare_rows)} rows) and nested_full.csv ({len(full_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
