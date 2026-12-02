#!/usr/bin/env python3
"""实验三(单字段画像) MLP 线：汇总 solo/full/deletion_loss/onehot solo 的 5 折 C。

用法（projects/ 根目录，SurvPGC env python）：
  /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_profile_summarize.py

口径：
- cv_c = 5 折 val c-index 等权均值（prefer_val=True：读各 run 目录 val_result_fold{f}.csv
  最后一行 val_cindex，与 src/greedy/clinic.py::read_cindex 同口径）。
- 删除损失 = 逐折配对差值：d_fold_f = C_full(fold f) − C_del(fold f)；
  dC = 5 折配对差值均值（非 C_full − C_del 的均值差，两者数值相同，但折级配对口径一致）。
- 缺失/失败臂逐项记录到 problems 清单，不填零。

产物只写 results/field_profile_lm0/mlp/：
  solo_c.csv（dataset, field, field_idx, cv_c, fold_0..4）
  full_c.csv（dataset, cv_c, fold_0..4）
  deletion_loss.csv（dataset, field, C_full, C_del, dC, d_fold_0..4）
  solo_c_onehot.csv（同 solo_c 结构）
  summary_manifest.json（含 problems 清单与读入路径）
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.patient_set import main_datasets_by_label_events  # noqa: E402

RESULTS_BASE = PROJECT_ROOT / "results" / "field_profile_lm0"
RUNS_ROOT = RESULTS_BASE / "paper_lm0" / "runs"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
OUT_DIR = RESULTS_BASE / "mlp"


def study_of(ds: str) -> str:
    return ds.lower().replace("-", "_")


def run_dir(ds: str, study: str, arm: str) -> Path:
    return RUNS_ROOT / f"tcga_{study}__fp_{arm}_{ds}__landmark_0" / "mlp_clinic_flatten"


def fold_cindices(model_dir: Path) -> list[float] | None:
    """5 折 val c-index（prefer_val=True 口径）；run 未完成则 None。"""
    if not (model_dir / ".done").exists():
        return None
    out = []
    for fold in range(5):
        p = model_dir / f"val_result_fold{fold}.csv"
        if not p.exists():
            return None
        rows = list(csv.DictReader(open(p)))
        if not rows or "val_cindex" not in rows[-1]:
            return None
        out.append(float(rows[-1]["val_cindex"]))
    return out


def bank_fields(ds: str) -> list[str]:
    p = OUTPUTS_ROOT / ds / "field_bank" / "prompt" / "landmark_0" / "field_index.json"
    return [str(f) for f in json.loads(p.read_text(encoding="utf-8"))["fields"]]


def check_resolution(model_dir: Path, want_fields: list[str], want_idx: list[int]) -> str | None:
    """核对 field_resolution.json 与期望字段/位号一致；不一致返回问题描述。"""
    frd_path = model_dir / "field_resolution.json"
    if not frd_path.exists():
        return "field_resolution.json 缺失"
    frd = json.loads(frd_path.read_text(encoding="utf-8"))
    got_fields = [str(f) for f in frd.get("fields", [])]
    got_idx = [int(i) for i in frd.get("field_idx", [])]
    if got_fields != want_fields or got_idx != want_idx:
        return (f"field_resolution 不符: fields={got_fields} idx={got_idx} "
                f"(期望 fields={want_fields} idx={want_idx})")
    return None


def main() -> int:
    datasets = main_datasets_by_label_events(100)
    problems: list[str] = []
    full_rows, solo_rows, del_rows, oh_rows = [], [], [], []

    for ds in datasets:
        study = study_of(ds)
        fields = bank_fields(ds)
        n = len(fields)

        # ---- full ----
        full_dir = run_dir(ds, study, "full")
        full_folds = fold_cindices(full_dir)
        if full_folds is None:
            problems.append(f"{ds}: full 臂缺失/未完成 ({full_dir})")
        else:
            prob = check_resolution(full_dir, fields, list(range(n)))
            if prob:
                problems.append(f"{ds} full: {prob}")
            full_rows.append({"dataset": ds, "cv_c": sum(full_folds) / 5,
                              **{f"fold_{f}": c for f, c in enumerate(full_folds)}})

        # ---- solo / del ----
        for i, field in enumerate(fields):
            solo_dir = run_dir(ds, study, f"solo_f{i}")
            solo_folds = fold_cindices(solo_dir)
            if solo_folds is None:
                problems.append(f"{ds} {field}: solo_f{i} 缺失/未完成")
            else:
                prob = check_resolution(solo_dir, [field], [i])
                if prob:
                    problems.append(f"{ds} solo_f{i}: {prob}")
                solo_rows.append({"dataset": ds, "field": field, "field_idx": i,
                                  "cv_c": sum(solo_folds) / 5,
                                  **{f"fold_{f}": c for f, c in enumerate(solo_folds)}})

            del_dir = run_dir(ds, study, f"del_f{i}")
            del_folds = fold_cindices(del_dir)
            if del_folds is None:
                problems.append(f"{ds} {field}: del_f{i} 缺失/未完成")
            elif full_folds is None:
                problems.append(f"{ds} {field}: full 臂缺失,del_f{i} 无法配对")
            else:
                want = [f for j, f in enumerate(fields) if j != i]
                prob = check_resolution(del_dir, want, [j for j in range(n) if j != i])
                if prob:
                    problems.append(f"{ds} del_f{i}: {prob}")
                d_folds = [full_folds[f] - del_folds[f] for f in range(5)]
                del_rows.append({
                    "dataset": ds, "field": field,
                    "C_full": sum(full_folds) / 5, "C_del": sum(del_folds) / 5,
                    "dC": sum(d_folds) / 5,
                    **{f"d_fold_{f}": d for f, d in enumerate(d_folds)},
                })

            oh_dir = run_dir(ds, study, f"solo_oh_f{i}")
            oh_folds = fold_cindices(oh_dir)
            if oh_folds is None:
                problems.append(f"{ds} {field}: solo_oh_f{i} 缺失/未完成")
            else:
                prob = check_resolution(oh_dir, [field], [i])
                if prob:
                    problems.append(f"{ds} solo_oh_f{i}: {prob}")
                oh_rows.append({"dataset": ds, "field": field, "field_idx": i,
                                "cv_c": sum(oh_folds) / 5,
                                **{f"fold_{f}": c for f, c in enumerate(oh_folds)}})

    def write(name: str, rows: list[dict]):
        if not rows:
            print(f"[summarize] {name}: 0 行")
            return
        with open(OUT_DIR / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[summarize] {name}: {len(rows)} 行 -> {OUT_DIR / name}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write("full_c.csv", full_rows)
    write("solo_c.csv", solo_rows)
    write("deletion_loss.csv", del_rows)
    write("solo_c_onehot.csv", oh_rows)

    manifest = {
        "datasets": datasets,
        "counts": {"full": len(full_rows), "solo": len(solo_rows),
                   "deletion": len(del_rows), "solo_onehot": len(oh_rows)},
        "problems": problems,
        "note": "删除损失 = 逐折配对差值均值；缺失臂不填零，逐项见 problems。",
    }
    (OUT_DIR / "summary_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[summarize] problems={len(problems)} -> {OUT_DIR / 'summary_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
