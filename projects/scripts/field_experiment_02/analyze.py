"""字段实验 02:逐折核对 + 2000 次患者级配对 bootstrap + summary/folds 交付。

只读 results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/ 下的训练产物;不重训。
运行环境:SurvPGC env python(需要 sksurv)。
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
SRC = PROJECT_ROOT / "src"

for path in (REPO_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

from greedy.embeddings import subset_scheme_name

DATASETS = ["TCGA-BRCA", "TCGA-KIRC", "TCGA-LUSC", "TCGA-SKCM", "TCGA-BLCA", "TCGA-LUAD"]
STUDY = {
    "TCGA-BRCA": "tcga_brca",
    "TCGA-KIRC": "tcga_kirc",
    "TCGA-LUSC": "tcga_lusc",
    "TCGA-SKCM": "tcga_skcm",
    "TCGA-BLCA": "tcga_blca",
    "TCGA-LUAD": "tcga_luad",
}
ARMS = {"A": [0, 1], "B": [0, 1, 2]}
N_BOOTSTRAP = 2000
EPSILON = 0.005
TIED_TOL = 1e-8

RESULT_ROOT = PROJECT_ROOT / "results" / "field_signal" / 'Exp01_field_effects/extensions/ext01_stage_edition'


def run_dir(dataset: str, arm: str) -> Path:
    scheme = subset_scheme_name(ARMS[arm])
    return (
        RESULT_ROOT / "greedy" / "prompt" / "landmark_0" / dataset
        / "runs" / scheme / "mlp_clinic_flatten"
    )


def load_val_pkl(path: Path) -> dict[str, dict]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for pid, rec in data.items():
        out[str(pid)] = {
            "time": float(rec["time"]),
            "risk": float(rec["risk"]),
            "censorship": float(rec["censorship"]),
        }
    return out


def cindex(event: np.ndarray, time: np.ndarray, risk: np.ndarray) -> float:
    risk = np.asarray(risk, dtype=np.float64)
    nan_mask = np.isnan(risk)
    if nan_mask.any():
        event = event[~nan_mask]
        time = time[~nan_mask]
        risk = risk[~nan_mask]
    if len(risk) == 0:
        raise ValueError("no patients after NaN-risk removal")
    return float(concordance_index_censored(event.astype(bool), time, risk, tied_tol=TIED_TOL)[0])


def expected_val_patients(dataset: str, fold: int) -> tuple[list[str], int]:
    split_dir = PROJECT_ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv" / STUDY[dataset]
    df = pd.read_csv(split_dir / f"splits_{fold}.csv")
    val = [str(x) for x in df["val"].dropna().tolist()]
    label = pd.read_csv(
        PROJECT_ROOT / "results" / "labels" / f"{STUDY[dataset]}__landmark_0.csv",
        low_memory=False,
    )
    label_ids = set(label["case_id"].astype(str))
    events = {
        str(row["case_id"]): int(row["censorship"]) == 0
        for _, row in label.drop_duplicates("case_id").iterrows()
    }
    val_lab = [pid for pid in val if pid in label_ids]
    return val_lab, sum(1 for pid in val_lab if events.get(pid, False))


def verify_comparison(dataset: str, fold: int, a: dict, b: dict) -> dict:
    issues = []
    if set(a) != set(b):
        only_a = sorted(set(a) - set(b))
        only_b = sorted(set(b) - set(a))
        issues.append(f"val 患者集不一致 A_only={len(only_a)} B_only={len(only_b)}: {only_a[:5]} {only_b[:5]}")
    common = sorted(set(a) & set(b))
    for pid in common:
        if a[pid]["time"] != b[pid]["time"]:
            issues.append(f"{pid} 时间不一致 A={a[pid]['time']} B={b[pid]['time']}")
        if a[pid]["censorship"] != b[pid]["censorship"]:
            issues.append(f"{pid} 事件状态不一致 A={a[pid]['censorship']} B={b[pid]['censorship']}")
    expected, n_event = expected_val_patients(dataset, fold)
    if set(a) != set(expected):
        issues.append(
            f"pkl 患者集与 val∩label 不一致 pkl={len(a)} expected={len(expected)}"
        )
    c_a = cindex(
        np.array([1 - a[p]["censorship"] for p in a]),
        np.array([a[p]["time"] for p in a]),
        np.array([a[p]["risk"] for p in a]),
    )
    c_b = cindex(
        np.array([1 - b[p]["censorship"] for p in b]),
        np.array([b[p]["time"] for p in b]),
        np.array([b[p]["risk"] for p in b]),
    )
    csv_a = pd.read_csv(run_dir(dataset, "A") / f"val_result_fold{fold}.csv")
    csv_b = pd.read_csv(run_dir(dataset, "B") / f"val_result_fold{fold}.csv")
    rec_a = float(csv_a["val_cindex"].iloc[-1])
    rec_b = float(csv_b["val_cindex"].iloc[-1])
    diff_a = abs(c_a - rec_a)
    diff_b = abs(c_b - rec_b)
    if diff_a > 1e-8:
        issues.append(f"fold{fold} A 重算 C 与 val_result 差 {diff_a:.3e} > 1e-8")
    if diff_b > 1e-8:
        issues.append(f"fold{fold} B 重算 C 与 val_result 差 {diff_b:.3e} > 1e-8")
    return {
        "fold": fold,
        "c_a": c_a,
        "c_b": c_b,
        "d": c_b - c_a,
        "n_val": len(a),
        "n_event": n_event,
        "issues": issues,
    }


def bootstrap_comparison(folds: list[dict]) -> dict:
    rng = np.random.default_rng(0)
    # 每折按 (事件状态, patient_id) 排序后分组采样
    groups = []
    for fold in folds:
        events = sorted(
            [p for p in fold["patients"] if fold["patients"][p]["censorship"] == 0]
        )
        censored = sorted(
            [p for p in fold["patients"] if fold["patients"][p]["censorship"] == 1]
        )
        groups.append({"events": events, "censored": censored})

    deltas = []
    failures = []
    for it in range(N_BOOTSTRAP):
        fold_c = {"A": [], "B": []}
        ok = True
        reason = ""
        for fold, group in zip(folds, groups):
            sampled = {
                "A": {"event": [], "time": [], "risk": []},
                "B": {"event": [], "time": [], "risk": []},
            }
            for pid in rng.choice(group["events"], size=len(group["events"]), replace=True):
                rec = fold["patients"][str(pid)]
                for arm in ("A", "B"):
                    sampled[arm]["event"].append(1 - rec["censorship"])
                    sampled[arm]["time"].append(rec["time"])
                    sampled[arm]["risk"].append(rec["risk"][arm])
            for pid in rng.choice(group["censored"], size=len(group["censored"]), replace=True):
                rec = fold["patients"][str(pid)]
                for arm in ("A", "B"):
                    sampled[arm]["event"].append(1 - rec["censorship"])
                    sampled[arm]["time"].append(rec["time"])
                    sampled[arm]["risk"].append(rec["risk"][arm])
            for arm in ("A", "B"):
                try:
                    fold_c[arm].append(
                        cindex(
                            np.array(sampled[arm]["event"]),
                            np.array(sampled[arm]["time"]),
                            np.array(sampled[arm]["risk"]),
                        )
                    )
                except ValueError as exc:
                    ok = False
                    reason = f"iter={it} fold={fold['fold']} arm={arm}: {exc}"
                    break
            if not ok:
                break
        if not ok:
            failures.append(reason)
            continue
        deltas.append(float(np.mean(fold_c["B"]) - np.mean(fold_c["A"])))

    if failures:
        return {"status": "rejected", "failures": failures[:5], "n_failures": len(failures)}
    deltas_arr = np.array(deltas)
    lo, hi = np.quantile(deltas_arr, [0.025, 0.975], method="linear")
    return {
        "status": "ok",
        "deltas": [float(x) for x in deltas_arr],
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_bootstrap": len(deltas),
    }


def conclude(ci_low: float, ci_high: float) -> str:
    if ci_low >= -EPSILON and ci_high <= EPSILON:
        return "当前评估下未见实质增益"
    if ci_low > EPSILON:
        return "有超过预设界值的增益"
    if ci_high < -EPSILON:
        return "性能下降"
    return "证据不足/不确定"


def mean_std(values: list[float]) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=None)
    args = parser.parse_args()
    datasets = args.datasets.split(",") if args.datasets else DATASETS

    summary_rows = []
    fold_rows = []
    verify_report = {}
    for dataset in datasets:
        fold_infos = []
        for fold in range(5):
            a = load_val_pkl(run_dir(dataset, "A") / f"split_{fold}_results_val.pkl")
            b = load_val_pkl(run_dir(dataset, "B") / f"split_{fold}_results_val.pkl")
            result = verify_comparison(dataset, fold, a, b)
            fold_infos.append(result)
            fold_rows.append(
                {
                    "dataset": dataset,
                    "fold": fold,
                    "c_A": result["c_a"],
                    "c_B": result["c_b"],
                    "d": result["d"],
                    "n_val": result["n_val"],
                    "n_event": result["n_event"],
                    "n_censored": result["n_val"] - result["n_event"],
                    "issues": "; ".join(result["issues"]),
                }
            )
            print(f"[{dataset} fold{fold}] c_A={result['c_a']:.10f} c_B={result['c_b']:.10f} "
                  f"d={result['d']:+.10f} n={result['n_val']} event={result['n_event']} "
                  f"issues={result['issues'] or '无'}", flush=True)

        # 患者级配对数据(供 bootstrap):同 fold 同患者的时间/事件/A、B 风险
        patients_by_fold = []
        for fold in range(5):
            a = load_val_pkl(run_dir(dataset, "A") / f"split_{fold}_results_val.pkl")
            b = load_val_pkl(run_dir(dataset, "B") / f"split_{fold}_results_val.pkl")
            patients_by_fold.append(
                {
                    "fold": fold,
                    "patients": {
                        pid: {
                            "time": a[pid]["time"],
                            "censorship": a[pid]["censorship"],
                            "risk": {"A": a[pid]["risk"], "B": b[pid]["risk"]},
                        }
                        for pid in sorted(set(a) & set(b))
                    },
                }
            )

        c_a_values = [r["c_a"] for r in fold_infos]
        c_b_values = [r["c_b"] for r in fold_infos]
        d_values = [r["d"] for r in fold_infos]
        mean_a, std_a = mean_std(c_a_values)
        mean_b, std_b = mean_std(c_b_values)
        delta_c = float(np.mean(d_values))

        boot = bootstrap_comparison(patients_by_fold)
        if boot["status"] == "ok":
            conclusion = conclude(boot["ci_low"], boot["ci_high"])
            row = {
                "dataset": dataset,
                "arm_A": "S+Y",
                "arm_B": "S+Y+V",
                "cA_mean": mean_a,
                "cA_std": std_a,
                "cB_mean": mean_b,
                "cB_std": std_b,
                "delta_c": delta_c,
                "ci_low": boot["ci_low"],
                "ci_high": boot["ci_high"],
                "epsilon": EPSILON,
                "conclusion": conclusion,
                "n_bootstrap": boot["n_bootstrap"],
                "status": "ok",
            }
        else:
            row = {
                "dataset": dataset,
                "arm_A": "S+Y",
                "arm_B": "S+Y+V",
                "cA_mean": mean_a,
                "cA_std": std_a,
                "cB_mean": mean_b,
                "cB_std": std_b,
                "delta_c": delta_c,
                "ci_low": "",
                "ci_high": "",
                "epsilon": EPSILON,
                "conclusion": "区间不验收",
                "n_bootstrap": 0,
                "status": "rejected",
            }
        summary_rows.append(row)
        verify_report[dataset] = {
            "bootstrap": boot,
            "bootstrap_failures": boot.get("failures", []),
        }
        print(
            f"[{dataset}] cA={mean_a:.6f}±{std_a:.6f} cB={mean_b:.6f}±{std_b:.6f} "
            f"ΔC={delta_c:+.6f} CI=[{row['ci_low']}, {row['ci_high']}] → {row['conclusion']}",
            flush=True,
        )

    summary = pd.DataFrame(summary_rows)
    folds = pd.DataFrame(fold_rows)
    summary.to_csv(RESULT_ROOT / "summary.csv", index=False)
    folds.to_csv(RESULT_ROOT / "folds.csv", index=False)
    (RESULT_ROOT / "verify_report.json").write_text(
        json.dumps(verify_report, ensure_ascii=False, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    print(f"\nsummary.csv → {RESULT_ROOT / 'summary.csv'}")
    print(f"folds.csv → {RESULT_ROOT / 'folds.csv'}")
    print(f"verify_report.json → {RESULT_ROOT / 'verify_report.json'}")


if __name__ == "__main__":
    main()
