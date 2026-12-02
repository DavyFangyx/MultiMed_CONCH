#!/usr/bin/env python
"""实验三(单字段画像) SNN 线结果汇总与核验。

summarize: 读 field_profile_lm0/paper_lm0/runs 下各臂 snn_clinic_flatten 的
  val_result_fold*.csv(5 折 val_cindex,与 greedy.clinic.read_cindex 同口径:末行 val_cindex)
  -> results/field_profile_lm0/snn/{solo_c.csv,full_c.csv,deletion_loss.csv,solo_c_onehot.csv}
verify:   逐折核对 run splits 与规范 splits 一致、val pkl 覆盖全部验证患者、
  时间/事件与 label 一致(容差 1e-4)、solo/del 臂 field_resolution.json 字段正确、
  del 臂与 full 臂 run 目录独立(重新训练)。
  测量失败逐项报告,不填零;负删除损失原样保留。

产物只写 results/field_profile_lm0/snn/。
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.patient_set import main_datasets_by_label_events  # noqa: E402

RESULTS_BASE = ROOT / "results" / "field_profile_lm0"
RUNS_ROOT = RESULTS_BASE / "paper_lm0" / "runs"
SPLITS_ROOT = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"
NESTED_LABELS = ROOT / "results" / "nested_lm0" / "labels"
OUT_DIR = RESULTS_BASE / "snn"
BANK_INDEX = ROOT / "outputs" / "{ds}" / "field_bank" / "{enc}" / "landmark_0" / "field_index.json"
MODALITY = "snn_clinic_flatten"
TOL = 1e-4


def study_of(ds: str) -> str:
    return ds.replace("-", "_").lower()


def run_dir_of(ds: str, arm: str) -> Path:
    study = study_of(ds)
    return RUNS_ROOT / f"tcga_{study}__fp_{arm}_{ds}__landmark_0" / MODALITY


def _bank_fields(ds: str, enc: str) -> list[str]:
    path = Path(str(BANK_INDEX).format(ds=ds, enc=enc))
    return [str(f) for f in json.loads(path.read_text(encoding="utf-8"))["fields"]]


def fold_cindexes(run_dir: Path) -> list[float]:
    out = []
    for fold in range(5):
        path = run_dir / f"val_result_fold{fold}.csv"
        if not path.exists():
            return []
        rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
        if not rows or "val_cindex" not in rows[-1]:
            return []
        out.append(float(rows[-1]["val_cindex"]))
    return out


def summarize() -> dict:
    datasets = main_datasets_by_label_events(100)
    solo_rows, full_rows, del_rows, oh_rows = [], [], [], []
    problems = []
    for ds in datasets:
        fields = _bank_fields(ds, "prompt")
        n = len(fields)
        # full
        full_dir = run_dir_of(ds, "full")
        full_folds = fold_cindexes(full_dir)
        if len(full_folds) != 5:
            problems.append(f"{ds} full: 折数 {len(full_folds)}/5")
            full_rows.append({"dataset": ds, "cv_c": "", "fold_0": "", "fold_1": "",
                              "fold_2": "", "fold_3": "", "fold_4": ""})
            c_full = None
        else:
            c_full = sum(full_folds) / 5
            full_rows.append({"dataset": ds, "cv_c": f"{c_full:.6f}", **{
                f"fold_{f}": f"{full_folds[f]:.6f}" for f in range(5)}})
        # solo + del
        for idx, field in enumerate(fields):
            solo_dir = run_dir_of(ds, f"solo_f{idx}")
            sf = fold_cindexes(solo_dir)
            solo_rows.append({
                "dataset": ds, "field": field, "field_idx": idx,
                "cv_c": f"{sum(sf) / 5:.6f}" if len(sf) == 5 else "",
                **{f"fold_{f}": f"{sf[f]:.6f}" if len(sf) == 5 else "" for f in range(5)},
            })
            if len(sf) != 5:
                problems.append(f"{ds} solo_f{idx} ({field}): 折数 {len(sf)}/5")
            del_dir = run_dir_of(ds, f"del_f{idx}")
            df_ = fold_cindexes(del_dir)
            if len(df_) == 5 and c_full is not None:
                c_del = sum(df_) / 5
                del_rows.append({
                    "dataset": ds, "field": field,
                    "C_full": f"{c_full:.6f}", "C_del": f"{c_del:.6f}",
                    "dC": f"{c_full - c_del:.6f}",
                    **{f"d_fold_{f}": f"{full_folds[f] - df_[f]:.6f}" for f in range(5)},
                })
            else:
                del_rows.append({
                    "dataset": ds, "field": field,
                    "C_full": f"{c_full:.6f}" if c_full is not None else "",
                    "C_del": "", "dC": "",
                    **{f"d_fold_{f}": "" for f in range(5)},
                })
                problems.append(f"{ds} del_f{idx} ({field}): 折数 {len(df_)}/5")
        # onehot solo
        for idx, field in enumerate(fields):
            oh_dir = run_dir_of(ds, f"solo_oh_f{idx}")
            of_ = fold_cindexes(oh_dir)
            oh_rows.append({
                "dataset": ds, "field": field, "field_idx": idx,
                "cv_c": f"{sum(of_) / 5:.6f}" if len(of_) == 5 else "",
                **{f"fold_{f}": f"{of_[f]:.6f}" if len(of_) == 5 else "" for f in range(5)},
            })
            if len(of_) != 5:
                problems.append(f"{ds} solo_oh_f{idx} ({field}): 折数 {len(of_)}/5")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def write(name: str, rows: list[dict], fieldnames: list[str]):
        with open(OUT_DIR / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"[summarize] {name}: {len(rows)} rows -> {OUT_DIR / name}")

    write("solo_c.csv", solo_rows,
          ["dataset", "field", "field_idx", "cv_c", "fold_0", "fold_1", "fold_2", "fold_3", "fold_4"])
    write("full_c.csv", full_rows,
          ["dataset", "cv_c", "fold_0", "fold_1", "fold_2", "fold_3", "fold_4"])
    write("deletion_loss.csv", del_rows,
          ["dataset", "field", "C_full", "C_del", "dC",
           "d_fold_0", "d_fold_1", "d_fold_2", "d_fold_3", "d_fold_4"])
    write("solo_c_onehot.csv", oh_rows,
          ["dataset", "field", "field_idx", "cv_c", "fold_0", "fold_1", "fold_2", "fold_3", "fold_4"])

    n_neg = sum(1 for r in del_rows if r["dC"] and float(r["dC"]) < 0)
    print(f"[summarize] 负删除损失(原样保留): {n_neg}")
    if problems:
        print(f"[summarize] 问题 {len(problems)} 项(逐项报告,不填零):")
        for p in problems:
            print("   -", p)
    return {"problems": problems}


def _load_label(study: str) -> dict:
    path = NESTED_LABELS / f"{study}__landmark_0.csv"
    rows = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    return {r["case_id"]: r for r in rows}


def verify() -> int:
    datasets = main_datasets_by_label_events(100)
    problems = []
    checked = 0
    for ds in datasets:
        study = study_of(ds)
        fields = _bank_fields(ds, "prompt")
        label = _load_label(study)
        canonical = {}
        for fold in range(5):
            rows = list(csv.DictReader(
                (SPLITS_ROOT / study / f"splits_{fold}.csv").read_text(encoding="utf-8").splitlines()))
            canonical[fold] = (set(r["train"] for r in rows if r["train"]),
                               set(r["val"] for r in rows if r["val"]))
        arms = (["full"]
                + [f"solo_f{i}" for i in range(len(fields))]
                + [f"del_f{i}" for i in range(len(fields))]
                + [f"solo_oh_f{i}" for i in range(len(fields))])
        for arm in arms:
            run_dir = run_dir_of(ds, arm)
            if not run_dir.is_dir():
                problems.append(f"{ds} {arm}: run 目录缺失 {run_dir}")
                continue
            frd_path = run_dir / "field_resolution.json"
            if not frd_path.exists():
                problems.append(f"{ds} {arm}: field_resolution.json 缺失")
                continue
            frd = json.loads(frd_path.read_text(encoding="utf-8"))
            frd_fields = [str(f) for f in frd.get("fields", [])]
            idx = frd.get("field_idx")
            if arm == "full":
                if frd_fields != fields:
                    problems.append(f"{ds} full: field_resolution 字段 != bank 全字段")
            elif arm.startswith("solo_f") and not arm.startswith("solo_oh"):
                i = int(arm.split("f")[1])
                if frd_fields != [fields[i]] or idx != [i]:
                    problems.append(f"{ds} {arm}: field_resolution={frd_fields} 应=[{fields[i]}]")
            elif arm.startswith("solo_oh"):
                i = int(arm.split("f")[1])
                if frd_fields != [fields[i]] or idx != [i]:
                    problems.append(f"{ds} {arm}: field_resolution={frd_fields} 应=[{fields[i]}]")
            elif arm.startswith("del_f"):
                i = int(arm.split("f")[1])
                expected = [f for j, f in enumerate(fields) if j != i]
                if frd_fields != expected:
                    problems.append(f"{ds} {arm}: field_resolution 字段 != 全字段去掉该字段")
            # 逐折核对患者 / pkl / 标签
            for fold in range(5):
                sp = run_dir / f"splits_{fold}.csv"
                if not sp.exists():
                    problems.append(f"{ds} {arm} fold{fold}: splits csv 缺失")
                    continue
                rows = list(csv.DictReader(sp.read_text(encoding="utf-8").splitlines()))
                train = {r["train"].removesuffix(".svs") for r in rows if r["train"]}
                val = {r["val"].removesuffix(".svs") for r in rows if r["val"]}
                ctrain, cval = canonical[fold]
                if train != ctrain:
                    problems.append(f"{ds} {arm} fold{fold}: train 患者与规范 splits 不一致")
                if val != cval:
                    problems.append(f"{ds} {arm} fold{fold}: val 患者与规范 splits 不一致")
                pkl_path = run_dir / f"split_{fold}_results_val.pkl"
                if not pkl_path.exists():
                    problems.append(f"{ds} {arm} fold{fold}: val pkl 缺失")
                    continue
                pkl = pickle.loads(pkl_path.read_bytes())
                if set(pkl.keys()) != val:
                    missing = val - set(pkl.keys())
                    extra = set(pkl.keys()) - val
                    problems.append(f"{ds} {arm} fold{fold}: pkl 患者 != val "
                                    f"(缺 {len(missing)} 多 {len(extra)})")
                for s in val:
                    if s not in pkl or s not in label:
                        continue
                    rec, lab = pkl[s], label[s]
                    dt = abs(float(rec.get("time", float("nan"))) - float(lab["survival_months"]))
                    dc = abs(float(rec.get("censorship", float("nan"))) - float(lab["censorship"]))
                    if dt > TOL or dc > TOL:
                        problems.append(f"{ds} {arm} fold{fold} {s}: 时间/事件与 label 不一致 "
                                        f"(dt={dt:.2e} dc={dc:.2e})")
                if not pkl_path.with_name(f"s_{fold}_checkpoint.pt").exists():
                    problems.append(f"{ds} {arm} fold{fold}: checkpoint 缺失")
            # del 臂独立重训:run 目录独立存在 + field_resolution 与 full 不同 + 有自己的 pkl
            if arm.startswith("del_f"):
                full_dir = run_dir_of(ds, "full")
                if run_dir.resolve() == full_dir.resolve():
                    problems.append(f"{ds} {arm}: del run 目录 == full run 目录(未重训)")
                if run_dir / "field_resolution.json" == full_dir / "field_resolution.json":
                    problems.append(f"{ds} {arm}: field_resolution 与 full 同文件")
            checked += 1

    report = {"checked_runs": checked, "problems": problems}
    (OUT_DIR / "verify_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[verify] checked={checked} problems={len(problems)}")
    for p in problems:
        print("   -", p)
    print(f"[verify] report -> {OUT_DIR / 'verify_report.json'}")
    return 1 if problems else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["summarize", "verify", "all"])
    args = ap.parse_args()
    if args.mode in ("summarize", "all"):
        summarize()
    if args.mode in ("verify", "all"):
        return verify()
    return 0


if __name__ == "__main__":
    sys.exit(main())
