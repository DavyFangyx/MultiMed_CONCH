#!/usr/bin/env python3
"""实验三定点比较:每个(癌种,模型)取显著单字段池的最佳双字段,与 FULL 配对。

Delta = C(最佳双字段) − C(FULL),同一外层折、同一患者配对;折内按事件与删失
分层 bootstrap 2000 次(rng(0)),95% 分位数 CI,ε=0.005。
配对前逐折验证患者集相同、time/event 按容差一致;5 折等权均值,不跨折混池。
区间条件于"取最大平均 C"这一选择,图/表标注探索筛选后比较,不当作新独立验证。
无组合的(癌种,模型)记 not_applicable,不造排名。

数据:
  Cox 组合  results/cox_significant_pairs_converged_20261204/{pairs/cox_pairs_all.csv, runs/}
  NN 组合   results/mlp_snn_significant_pairs_20261204/{pairs/{mlp,snn}/*.csv, runs/}
  FULL      results/exp3_fixed_lm0/runs/{study}__exp3_full_lm0_{ds}[__coxconv]/{model}/
输出:
  results/exp3_fixed_vs_pairs_20261205/full_vs_best_pair.csv
  results/exp3_fixed_vs_pairs_20261205/figures/forest_best_pair_vs_full.png
  results/exp3_fixed_vs_pairs_20261205/acceptance_checks.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.patient_set import display_to_study, main_datasets_by_label_events  # noqa: E402
from common.run_record import run_record  # noqa: E402
from exp3_compare import (  # noqa: E402
    MODELS, MODEL_COLORS, EPS, _cindex, _point_and_ci, _paired_delta,
    _load_run_patients, _stratified_picks,
)

COX_PAIRS_ROOT = ROOT / "results" / "cox_significant_pairs_converged_20261204"
NN_PAIRS_ROOT = ROOT / "results" / "mlp_snn_significant_pairs_20261204"
FULL_ROOT = ROOT / "results" / "exp3_fixed_lm0"
DEFAULT_OUT = ROOT / "results" / "exp3_fixed_vs_pairs_20261205"
TIME_TOL = 1e-4


def pair_run_dirs(pairs_root: Path, dataset: str, model: str) -> dict[frozenset, Path]:
    """{frozenset(field_a, field_b): run_dir(modality dir)} from run dirs."""
    mapping: dict[frozenset, Path] = {}
    for run_dir in sorted((pairs_root / "runs").glob(f"{dataset}__pair_*__{model}__full")):
        resolution = run_dir / model / "field_resolution.json"
        if not resolution.is_file():
            continue
        fields = json.loads(resolution.read_text(encoding="utf-8")).get("fields") or []
        if len(fields) != 2:
            continue
        mapping[frozenset(fields)] = run_dir / model
    return mapping


def best_pair_rows(pairs_root: Path, dataset: str, model: str) -> dict | None:
    """从组合 CSV 取(癌种,模型)内最大平均 C 的合法双字段。"""
    import csv as _csv
    if model == "clinic_cox":
        path = pairs_root / "pairs" / "cox_pairs_all.csv"
        if not path.is_file():
            return None
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in _csv.DictReader(handle)
                    if row.get("dataset") == dataset
                    and str(row.get("status", "")).startswith("positive_ci_lower")]
        if not rows:
            return None
        best = max(rows, key=lambda r: float(r["mean_c"]))
        return {"field_a": best["field_a"], "field_b": best["field_b"],
                "c": float(best["mean_c"]),
                "folds": [float(best[f"fold_{f}_c"]) for f in range(5)]}
    path = pairs_root / "pairs" / ("mlp" if model == "mlp_clinic_flatten" else "snn") / f"{dataset}.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in _csv.DictReader(handle)
                if row.get("analysis_status") == "ok"
                and row.get("C_AB") not in (None, "")]
    if not rows:
        return None
    best = max(rows, key=lambda r: float(r["C_AB"]))
    return {"field_a": best["field_a"], "field_b": best["field_b"],
            "c": float(best["C_AB"]),
            "folds": [float(best[f"fold_{f}_c"]) for f in range(5)]}


def full_run_dir(dataset: str, model: str) -> Path:
    study = display_to_study(dataset)
    scheme = f"exp3_full_lm0_{dataset}"
    if model == "clinic_cox":
        scheme = f"{scheme}__coxconv"
    return FULL_ROOT / "runs" / f"{study}__{scheme}" / model


def compare_one(dataset: str, model: str, best: dict, pair_dir: Path,
                n_bootstrap: int, seed: int) -> dict:
    """配对核验 + Delta bootstrap。"""
    pair_folds = _load_run_patients(pair_dir, [0, 1, 2, 3, 4])
    full_folds = _load_run_patients(full_run_dir(dataset, model), [0, 1, 2, 3, 4])
    checks: list[str] = []
    pair_c = _point_and_ci(pair_folds, n_bootstrap, seed)
    full_c = _point_and_ci(full_folds, n_bootstrap, seed)
    # 逐折核验:患者集相同、time/event 容差一致、重算 C 与组合 CSV 一致
    for fold in range(5):
        pair_ids = set(pair_folds[fold])
        full_ids = set(full_folds[fold])
        if pair_ids != full_ids:
            checks.append(
                f"fold{fold} patient set differs: pair-only={sorted(pair_ids - full_ids)[:5]} "
                f"full-only={sorted(full_ids - pair_ids)[:5]}")
            continue
        for pid in pair_ids:
            a, b = pair_folds[fold][pid], full_folds[fold][pid]
            if a["event"] != b["event"]:
                checks.append(f"fold{fold} {pid} event mismatch")
            if not math.isclose(a["time"], b["time"], rel_tol=0.0, abs_tol=TIME_TOL):
                checks.append(f"fold{fold} {pid} time mismatch {a['time']} vs {b['time']}")
    csv_c = pair_c["per_fold"]
    stored = best["folds"]
    max_diff = max((abs(float(csv_c[f]) - float(stored[f])) for f in range(5)), default=0.0)
    if max_diff > 1e-6:
        checks.append(f"pair recomputed-vs-csv C max diff {max_diff:.2e} > 1e-6")
    delta = _paired_delta(pair_folds, full_folds, n_bootstrap, seed)
    if checks:
        raise ValueError(f"{dataset} {model}: {len(checks)} pairing checks failed: {checks[:5]}")
    return {
        "dataset": dataset, "model": model,
        "field_a": best["field_a"], "field_b": best["field_b"],
        "pair_c": pair_c["mean"], "pair_c_ci": pair_c["ci"],
        "pair_c_csv_mean": best["c"],
        "pair_recomputed_vs_csv_max_diff": max_diff,
        "full_c": full_c["mean"], "full_c_ci": full_c["ci"],
        "delta": delta["point"], "delta_ci": delta["ci"],
        "verdict": delta["verdict"],
        "pair_per_fold_c": pair_c["per_fold"],
        "full_per_fold_c": full_c["per_fold"],
        "n_patients_per_fold": {str(f): len(pair_folds[f]) for f in range(5)},
        "pair_run_dir": str(pair_dir),
        "full_run_dir": str(full_run_dir(dataset, model)),
    }


def make_forest(rows: list[dict], out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [r for r in rows if r.get("delta") is not None]
    if not valid:
        return ""
    valid.sort(key=lambda r: (r["model"], r["dataset"]))
    fig, ax = plt.subplots(figsize=(10, max(4, 0.34 * len(valid))))
    ax.set_facecolor("#fcfcfb")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c3c2b7")
    ax.tick_params(colors="#898781")
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    ys = list(range(len(valid)))[::-1]
    for y, row in zip(ys, valid):
        color = MODEL_COLORS[row["model"]]
        lower, upper = row["delta_ci"]
        ax.plot([lower, upper], [y, y], color=color, linewidth=2, zorder=3)
        ax.plot([row["delta"]], [y], "o", ms=6, color=color, zorder=4)
    max_abs = max((max(abs(r["delta_ci"][0]), abs(r["delta_ci"][1])) for r in valid), default=0.05)
    ax.axvline(0, color="#c3c2b7", linewidth=0.9)
    ax.axvline(EPS, color="#898781", linewidth=0.8, linestyle="--")
    ax.axvline(-EPS, color="#898781", linewidth=0.8, linestyle="--")
    ax.set_xlim(-max_abs * 1.15, max_abs * 1.15)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{r['model'].split('_')[0].upper()} {r['dataset']} {r['field_a']}+{r['field_b']}"
         for r in valid], fontsize=6.5, color="#0b0b0b")
    ax.set_xlabel("ΔC = C(最佳双字段) − C(FULL)（95% CI，±ε=0.005；探索筛选后比较，非独立验证）",
                  color="#0b0b0b")
    ax.set_title("最佳双字段 vs FULL（同折同患者配对 bootstrap 2000）", color="#0b0b0b", fontsize=11)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ms=6, linestyle="", color=c, label=m)
                       for m, c in MODEL_COLORS.items()], frameon=False, fontsize=8)
    path = out / "figures" / "forest_best_pair_vs_full.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args(argv)

    datasets = main_datasets_by_label_events(100)
    with run_record(args.out, stage="exp3.fixed_vs_best_pair", config={
        "datasets": datasets, "models": list(MODELS),
        "cox_pairs_root": str(COX_PAIRS_ROOT), "nn_pairs_root": str(NN_PAIRS_ROOT),
        "full_root": str(FULL_ROOT), "n_bootstrap": args.n_bootstrap,
        "bootstrap_seed": args.bootstrap_seed, "eps": EPS,
        "note": "区间条件于取最大平均 C 的选择;探索筛选后比较,非独立验证",
    }) as record:
        rows: list[dict] = []
        for dataset in datasets:
            for model in MODELS:
                pairs_root = COX_PAIRS_ROOT if model == "clinic_cox" else NN_PAIRS_ROOT
                best = best_pair_rows(pairs_root, dataset, model)
                if best is None:
                    rows.append({"dataset": dataset, "model": model,
                                 "field_a": None, "field_b": None,
                                 "status": "not_applicable",
                                 "reason": "no_pair_combinations"})
                    print(f"[vs_pairs] {dataset} {model}: not_applicable (无组合)")
                    continue
                mapping = pair_run_dirs(pairs_root, dataset, model)
                pair_dir = mapping.get(frozenset((best["field_a"], best["field_b"])))
                if pair_dir is None:
                    raise FileNotFoundError(
                        f"{dataset} {model}: run dir missing for best pair "
                        f"{best['field_a']}+{best['field_b']}")
                row = compare_one(dataset, model, best, pair_dir,
                                  args.n_bootstrap, args.bootstrap_seed)
                row["status"] = "complete"
                rows.append(row)
                print(f"[vs_pairs] {dataset} {model}: best={best['field_a']}+{best['field_b']} "
                      f"pair_c={row['pair_c']:.4f} full_c={row['full_c']:.4f} "
                      f"delta={row['delta']:+.4f} [{row['delta_ci'][0]:+.4f},{row['delta_ci'][1]:+.4f}] "
                      f"{row['verdict']}")
        args.out.mkdir(parents=True, exist_ok=True)
        _write_csv(args.out / "full_vs_best_pair.csv", rows)
        checks = {
            "n_rows": len(rows),
            "n_complete": sum(1 for r in rows if r.get("status") == "complete"),
            "n_not_applicable": sum(1 for r in rows if r.get("status") == "not_applicable"),
            "pairing_violations": 0,
            "pair_recomputed_vs_csv_max_diff": max(
                (r.get("pair_recomputed_vs_csv_max_diff") or 0.0 for r in rows
                 if r.get("pair_recomputed_vs_csv_max_diff") is not None), default=0.0),
            "n_bootstrap": args.n_bootstrap,
            "bootstrap_seed": args.bootstrap_seed,
            "eps": EPS,
            "not_applicable": [{"dataset": r["dataset"], "model": r["model"]}
                               for r in rows if r.get("status") == "not_applicable"],
        }
        (args.out / "acceptance_checks.json").write_text(
            json.dumps(checks, ensure_ascii=False, indent=2, default=list) + "\n",
            encoding="utf-8")
        figure = make_forest(rows, args.out)
        summary = {
            "n_rows": checks["n_rows"], "n_complete": checks["n_complete"],
            "n_not_applicable": checks["n_not_applicable"],
            "pairing_violations": checks["pairing_violations"],
            "pair_recomputed_vs_csv_max_diff": checks["pair_recomputed_vs_csv_max_diff"],
            "forest_figure": figure,
            "note": "探索筛选后比较(区间条件于最佳双字段选择),非独立验证",
        }
        (args.out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=list) + "\n",
            encoding="utf-8")
        record["summary"] = summary
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=list))
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (list, dict)) else ("" if value is None else value)
                for key, value in row.items()
            })


if __name__ == "__main__":
    sys.exit(main())
