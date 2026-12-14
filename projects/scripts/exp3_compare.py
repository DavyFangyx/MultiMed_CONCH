#!/usr/bin/env python3
"""实验三比较与报表:C_固定 / C_表观 / C_验证 / O / Δ_k + 配对 bootstrap + 图。

口径(实验三文档):
  * C_固定(k)  固定配置 k 的 5 折 C(等权均值)
  * C_表观     全数据搜索推荐集的 cv 分(选择时同一套 5 折,不另重训)
  * C_验证     嵌套:外层 5 折,每折外层训练集内搜索、外层测试患者评估
  * O          C_表观 − C_验证
  * Δ_k        C_验证 − C_固定(k),同一外层测试折配对
  * bootstrap  同一测试折、同一患者配对 2000 次(rng(0)),折内按事件与删失分层
  * 判定       CI 下界 > +ε 有增益;上界 < −ε 性能下降;其余不确定;ε = 0.005

输入:
  --fixed-plan  当前 job_plan CSV(新 run 名;直接从 test pkl 建 fixed 索引,
                不走旧 exp3_enqueue_arms、不读 val CSV)
  --fixed-root  固定臂结果根(默认 results/exp3_fixed_lm0)
  --nested-root 嵌套结果根(默认 results/exp3_nested_lm0,每癌种一个目录)
  --search-root 表观搜索结果根(默认 results/exp3_search_lm0)
  --out         报表输出目录
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.patient_set import main_datasets_by_label_events  # noqa: E402
from common.run_record import run_record  # noqa: E402
from field_graph.summary import _concordance  # noqa: E402

EPS = 0.005
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
TASK_PROTOCOL = "legacy_clinical_v1_type_wise_r2_full_vocab"
TASK_ENCODING = "type_wise"
WORKS = ("MULTISURV", "SURVPGC", "MMSURV", "INTEGRATIVE_DNN")
MODELS = ("mlp_clinic_flatten", "snn_clinic_flatten", "clinic_cox")
MODEL_COLORS = {
    "mlp_clinic_flatten": "#2a78d6",
    "snn_clinic_flatten": "#eb6834",
    "clinic_cox": "#1baf7a",
}
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BASELINE = "#c3c2b7"

_FULL_RE = re.compile(r"^exp3_full_lm0_(?P<ds>[A-Za-z0-9_\-]+)(?P<cx>__coxconv)?$")
_WORK_RE = re.compile(r"^exp3_work_lm0_(?P<work>MULTISURV|SURVPGC|MMSURV|INTEGRATIVE_DNN)_(?P<ds>[A-Za-z0-9_\-]+)(?P<cx>__coxconv)?$")


def _arm_from_scheme(scheme: str) -> str:
    match = _FULL_RE.match(str(scheme))
    if match:
        return "FULL"
    match = _WORK_RE.match(str(scheme))
    if match:
        return match.group("work")
    raise ValueError(f"unexpected exp3 scheme: {scheme!r}")


def _cindex(patients: list[dict]) -> float:
    times = [p["time"] for p in patients]
    events = [p["event"] for p in patients]
    risks = [p["risk"] for p in patients]
    value = float(_concordance(times, events, risks))
    if not math.isfinite(value):
        raise ValueError("c-index not estimable")
    return value


def _load_run_patients(run_dir: Path, folds: list[int]) -> dict[int, dict[str, dict]]:
    """{fold: {pid: {time, event, risk}}} from split_{f}_results.pkl."""
    import pickle

    out: dict[int, dict[str, dict]] = {}
    for fold in folds:
        pkl_path = Path(run_dir) / f"split_{fold}_results.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"prediction pkl missing: {pkl_path}")
        with pkl_path.open("rb") as handle:
            results = pickle.load(handle)
        rows = {}
        for pid in sorted(str(pid) for pid in results):
            item = results[pid]
            censorship = float(item["censorship"])
            if censorship not in (0.0, 1.0):
                raise ValueError(f"censorship not 0/1 for {pid}: {run_dir}")
            rows[pid] = {
                "patient_id": pid,
                "time": float(item["time"]),
                "event": 1 - int(censorship),
                "risk": float(item["risk"]),
            }
        out[fold] = rows
    return out


def _stratified_picks(rng: np.random.Generator, patients: list[dict]) -> list[str]:
    events = [p for p in patients if p["event"] == 1]
    censored = [p for p in patients if p["event"] == 0]
    picks: list[str] = []
    for group in (events, censored):
        if not group:
            continue
        indices = rng.integers(0, len(group), size=len(group))
        picks.extend(group[int(i)]["patient_id"] for i in indices)
    return picks


def _point_and_ci(patients_by_fold: dict[int, dict[str, dict]], n_bootstrap: int,
                  seed: int) -> dict:
    """Per-fold C point + mean + stratified within-fold patient bootstrap CI."""
    folds = sorted(patients_by_fold)
    per_fold: dict[int, float] = {}
    for fold in folds:
        patients = list(patients_by_fold[fold].values())
        per_fold[fold] = _cindex(patients)
    mean = float(np.mean([per_fold[fold] for fold in folds]))
    rng = np.random.default_rng(int(seed))
    replicates = []
    for _ in range(n_bootstrap):
        sampled = []
        for fold in folds:
            picks = _stratified_picks(rng, list(patients_by_fold[fold].values()))
            sampled.append(_cindex([patients_by_fold[fold][pid] for pid in picks]))
        replicates.append(float(np.mean(sampled)))
    q = np.quantile(replicates, [0.025, 0.975])
    return {"mean": mean, "per_fold": per_fold,
            "ci": [float(q[0]), float(q[1])]}


def _paired_delta(nested_by_fold: dict[int, dict[str, dict]],
                  fixed_by_fold: dict[int, dict[str, dict]],
                  n_bootstrap: int, seed: int) -> dict:
    """Δ = C_验证 − C_固定,同一折同一患者配对,折内按事件/删失分层重抽。"""
    folds = sorted(nested_by_fold)
    if sorted(fixed_by_fold) != folds:
        raise ValueError("nested/fixed fold sets differ")
    per_fold = {}
    for fold in folds:
        nested_ids = set(nested_by_fold[fold])
        fixed_ids = set(fixed_by_fold[fold])
        if nested_ids != fixed_ids:
            raise ValueError(
                f"fold {fold} patient sets differ: nested-only={sorted(nested_ids - fixed_ids)[:5]} "
                f"fixed-only={sorted(fixed_ids - nested_ids)[:5]}")
        for pid in nested_ids:
            a, b = nested_by_fold[fold][pid], fixed_by_fold[fold][pid]
            if a["time"] != b["time"] or a["event"] != b["event"]:
                raise ValueError(f"fold {fold} outcome mismatch for {pid}")
        per_fold[fold] = _cindex(list(nested_by_fold[fold].values())) - \
            _cindex(list(fixed_by_fold[fold].values()))
    point = float(np.mean([per_fold[fold] for fold in folds]))
    rng = np.random.default_rng(int(seed))
    replicates = []
    for _ in range(n_bootstrap):
        sampled = []
        for fold in folds:
            picks = _stratified_picks(rng, list(nested_by_fold[fold].values()))
            nested_c = _cindex([nested_by_fold[fold][pid] for pid in picks])
            fixed_c = _cindex([fixed_by_fold[fold][pid] for pid in picks])
            sampled.append(nested_c - fixed_c)
        replicates.append(float(np.mean(sampled)))
    q = np.quantile(replicates, [0.025, 0.975])
    lower, upper = float(q[0]), float(q[1])
    if lower > EPS:
        verdict = "gain"
    elif upper < -EPS:
        verdict = "loss"
    else:
        verdict = "uncertain"
    return {"point": point, "ci": [lower, upper], "verdict": verdict,
            "per_fold": per_fold}


def load_fixed_from_plan(fixed_root: Path, plan_path: Path,
                         models: list[str]) -> dict:
    """Build the fixed-arm index directly from a current job_plan CSV.

    This is the new-plan/root/run-name path: it reads only test pkls, never the
    training-time val CSV.  Missing/incomplete arms are omitted and therefore
    appear as ``missing_fixed`` in the comparison table; no C is fabricated.
    """
    import csv
    fixed: dict = {}
    with Path(plan_path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row.get("status") != "ready":
            continue
        model = str(row.get("model") or "")
        scheme = str(row.get("scheme") or "")
        if model not in models or scheme not in {*WORKS, "FULL"}:
            continue
        run_name = str(row.get("run_name") or "")
        if not run_name:
            continue
        run_dir = Path(fixed_root) / "runs" / run_name / model
        task_path = run_dir / "exp2_task.json"
        if not task_path.is_file():
            continue
        task = json.loads(task_path.read_text(encoding="utf-8"))
        if (str(task.get("protocol") or "") != TASK_PROTOCOL
                or str(task.get("encoding") or "") != TASK_ENCODING
                or str(task.get("vocab_scope") or "") != "full_cohort"):
            raise ValueError(
                f"{task_path}: protocol={task.get('protocol')!r}, "
                f"encoding={task.get('encoding')!r}, "
                f"vocab_scope={task.get('vocab_scope')!r}; expected "
                f"{TASK_PROTOCOL!r}/{TASK_ENCODING!r}/full_cohort. Do not reuse "
                "a three-state/train-vocab/unknown fixed arm.")
        try:
            folds = _load_run_patients(run_dir, [0, 1, 2, 3, 4])
        except FileNotFoundError:
            continue
        fixed[(str(row["dataset"]), model, scheme)] = {
            "folds": folds,
            "stored": {},
        }
    return fixed


def load_fixed(fixed_root: Path, jobs: list[dict], models: list[str]) -> dict:
    """{(dataset, model, arm): {"folds": {fold: {pid: ...}}, "stored": {fold: c}}}"""
    import csv
    fixed: dict = {}
    for job in jobs:
        if job.get("status") != "ready":
            continue
        modality = job["modality"]
        if modality not in models:
            continue
        run_dir = fixed_root / "runs" / job["run_name"] / modality
        arm = job["arm"].split(":", 1)[-1] if ":" in str(job["arm"]) else job["arm"]
        arm = "FULL" if arm == "full" else arm
        if not run_dir.is_dir():
            continue
        stored = {}
        for fold in range(5):
            csv_path = run_dir / f"val_result_fold{fold}.csv"
            if not csv_path.is_file():
                continue
            with csv_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    value = row.get("val_cindex")
                    if value not in (None, ""):
                        stored[fold] = float(value)
        try:
            folds = _load_run_patients(run_dir, [0, 1, 2, 3, 4])
        except FileNotFoundError:
            # 训练尚未完成全部 5 折;本轮先跳过,完整后再汇总
            continue
        fixed[(job["dataset"], modality, arm)] = {
            "folds": folds,
            "stored": stored,
        }
    return fixed


def load_nested(nested_root: Path, datasets: list[str], models: list[str]) -> dict:
    """{(dataset, model): {"folds": {...patients}, "chosen": {fold: [fields]}, "records": [...]}}"""
    nested: dict = {}
    for dataset in datasets:
        base = Path(nested_root) / dataset
        result_path = base / "nested_result.json"
        if not result_path.is_file():
            continue
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        for model in models:
            folds: dict[int, dict[str, dict]] = {}
            for record in payload.get("per_fold", []):
                fold = int(record["outer_fold"])
                matches = sorted((base / f"outer_{fold}" / "test").glob(
                    f"**/{model}/split_0_results.pkl"))
                if len(matches) != 1:
                    raise FileNotFoundError(
                        f"{dataset} outer {fold} {model}: expected 1 prediction pkl, "
                        f"found {len(matches)}: {matches}")
                folds[fold] = _load_run_patients(matches[0].parent, [0])[0]
            nested[(dataset, model)] = {
                "folds": folds,
                "chosen": {int(r["outer_fold"]): list(r.get("chosen_subset", []))
                           for r in payload.get("per_fold", [])},
                "records": payload.get("per_fold", []),
                "c_per_fold": {int(r["outer_fold"]): r.get("outer_test_c_index")
                               for r in payload.get("per_fold", [])},
            }
    return nested


def load_apparent(search_root: Path, datasets: list[str], models: list[str]) -> dict:
    """{(dataset, model): {"c": float, "folds": [...], "p": int, "fields": [...]}}"""
    apparent: dict = {}
    for dataset in datasets:
        for model in models:
            base = Path(search_root) / dataset / model
            result_path = base / "seed_0" / "result.json"
            if not result_path.is_file():
                continue
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            config = json.loads((base / "seed_0" / "run_config.json").read_text(encoding="utf-8"))
            apparent[(dataset, model)] = {
                "c": float(payload["recommended_cv_c_mean"]),
                "folds": [float(x) for x in payload.get("recommended_cv_folds", [])],
                "p": len(config.get("fields", [])),
                "fields": list(config.get("fields", [])),
                "recommended_subset": list(payload.get("recommended_subset", [])),
            }
    return apparent


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    def _rank(values):
        order = np.argsort(values)
        ranks = np.empty(len(values), dtype=float)
        ranks[order] = np.arange(1, len(values) + 1)
        return ranks
    rx, ry = _rank(x), _rank(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _regression(x: np.ndarray, y: np.ndarray) -> dict:
    if len(x) < 2 or np.std(x) == 0:
        return {"slope": None, "intercept": None, "r": None, "spearman": None, "n": int(len(x))}
    slope, intercept = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return {"slope": float(slope), "intercept": float(intercept), "r": r,
            "spearman": _spearman(x, y), "n": int(len(x))}


def _setup_axes(ax):
    ax.set_facecolor(SURFACE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_panel_figures(rows: list[dict], out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = sorted({row["dataset"] for row in rows})
    produced = {}
    for dataset in datasets:
        fig, ax = plt.subplots(figsize=(9, 5))
        _setup_axes(ax)
        configs = list(WORKS) + ["FULL"]
        positions = list(range(len(configs)))
        offsets = {"mlp_clinic_flatten": -0.12, "snn_clinic_flatten": 0.0, "clinic_cox": 0.12}
        for model in MODELS:
            color = MODEL_COLORS[model]
            by_arm = {r["arm"]: r for r in rows
                      if r["dataset"] == dataset and r["model"] == model}
            xs, ys, yerrs = [], [], []
            for config in configs:
                row = by_arm.get(config)
                if row is None or row.get("c_fixed") is None:
                    continue
                xs.append(positions[configs.index(config)] + offsets[model])
                ys.append(row["c_fixed"])
                ci = row.get("c_fixed_ci")
                yerrs.append((row["c_fixed"] - ci[0], ci[1] - row["c_fixed"]) if ci else 0)
            if xs:
                ax.errorbar(xs, ys, yerr=np.array(yerrs).T, fmt="o", ms=6,
                            color=color, ecolor=color, elinewidth=1.2, capsize=0,
                            label=f"{model} C_固定", zorder=3)
            # C_验证(嵌套)同色菱形 + CI
            row = rows[0]
            nested_rows = [r for r in rows if r["dataset"] == dataset and r["model"] == model]
            if nested_rows:
                r = nested_rows[0]
                if r.get("c_nested") is not None:
                    x = positions[-1] + 0.26
                    ci = r.get("c_nested_ci")
                    yerr = ((r["c_nested"] - ci[0], ci[1] - r["c_nested"])
                            if ci else np.zeros(2))
                    ax.errorbar([x], [r["c_nested"]], yerr=[[yerr[0]], [yerr[1]]],
                                fmt="D", ms=6, color=color, elinewidth=1.2, capsize=0,
                                zorder=3)
            # C_表观空心点(每模型在 FULL 右侧)
            r = next((r for r in rows if r["dataset"] == dataset and r["model"] == model), None)
            if r is not None and r.get("c_apparent") is not None:
                ax.plot([positions[-1] + 0.26 + 0.14], [r["c_apparent"]], "o", ms=8,
                        mfc="none", mec=color, mew=1.4, zorder=3)
        ax.set_xticks(positions + [positions[-1] + 0.26])
        ax.set_xticklabels(configs + ["C_验证"], rotation=0)
        ax.axvline(positions[-1] + 0.08, color=BASELINE, linewidth=0.8)
        ax.set_ylabel("C-index", color=INK)
        ax.set_title(f"{dataset}: 固定配置 / 表观 / 嵌套验证", color=INK, fontsize=11)
        from matplotlib.lines import Line2D
        handles = [
            Line2D([], [], marker="o", ms=6, linestyle="", color=INK, mfc="none",
                   mec=INK, label="C_表观"),
        ]
        handles += [Line2D([], [], marker="o", ms=6, linestyle="", color=c,
                           label=f"{m}") for m, c in MODEL_COLORS.items()]
        ax.legend(handles=handles, frameon=False, fontsize=8)
        path = out / "figures" / f"panel_{dataset}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        produced[dataset] = str(path)
    return produced


def make_o_vs_p_figure(rows: list[dict], out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    _setup_axes(ax)
    for model in MODELS:
        points = [(r["p"], r["O"]) for r in rows
                  if r["model"] == model and r.get("p") is not None and r.get("O") is not None]
        if not points:
            continue
        x = np.array([p[0] for p in points], dtype=float)
        y = np.array([p[1] for p in points], dtype=float)
        ax.scatter(x, y, s=28, color=MODEL_COLORS[model], label=model, zorder=3)
        if len(points) >= 2 and np.std(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, slope * xs + intercept, color=MODEL_COLORS[model],
                    linewidth=1.4, alpha=0.7)
    ax.axhline(0, color=BASELINE, linewidth=0.8)
    ax.set_xlabel("字段库规模 p", color=INK)
    ax.set_ylabel("O = C_表观 − C_验证", color=INK)
    ax.set_title("表观高估与字段库规模", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    path = out / "figures" / "o_vs_p.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def make_forest_figures(rows: list[dict], out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    produced = {}
    for model in MODELS:
        model_rows = [r for r in rows if r["model"] == model and r.get("delta") is not None]
        if not model_rows:
            continue
        model_rows.sort(key=lambda r: (r["dataset"], r["arm"]))
        fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(model_rows))))
        _setup_axes(ax)
        ys = list(range(len(model_rows)))[::-1]
        color = MODEL_COLORS[model]
        for y, row in zip(ys, model_rows):
            lower, upper = row["delta_ci"]
            ax.plot([lower, upper], [y, y], color=color, linewidth=2, zorder=3)
            ax.plot([row["delta"]], [y], "o", ms=6, color=color, zorder=4)
        max_abs = max((max(abs(r["delta_ci"][0]), abs(r["delta_ci"][1]))
                       for r in model_rows), default=0.05)
        xmax = max_abs * 1.15
        ax.axvline(0, color=BASELINE, linewidth=0.9)
        ax.axvline(EPS, color=MUTED, linewidth=0.8, linestyle="--")
        ax.axvline(-EPS, color=MUTED, linewidth=0.8, linestyle="--")
        ax.set_xlim(-xmax, xmax)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{r['dataset']} vs {r['arm']}" for r in model_rows],
                           fontsize=7, color=INK)
        ax.set_xlabel("ΔC = C_验证 − C_固定 (95% CI, ±ε=0.005)", color=INK)
        ax.set_title(f"{model}: 嵌套搜索 vs 固定配置", color=INK, fontsize=11)
        path = out / "figures" / f"forest_{model}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        produced[model] = str(path)
    return produced


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "results" / "field_pool_inventory_20261202_RSTATE")
    parser.add_argument("--projection-root", type=Path,
                        default=ROOT / "results" / "exp3_paper_projection_20261204")
    parser.add_argument("--fixed-root", type=Path, default=ROOT / "results" / "exp3_fixed_lm0")
    parser.add_argument("--fixed-plan", type=Path, default=None,
                        help="current job_plan CSV (new run names); reads test pkls "
                             "and does not use val CSVs or the old enqueue builder")
    parser.add_argument("--nested-root", type=Path, default=ROOT / "results" / "exp3_nested_lm0")
    parser.add_argument("--search-root", type=Path, default=ROOT / "results" / "exp3_search_lm0")
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "exp3_compare_20261204")
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    requested_datasets = ([x.strip() for x in args.datasets.split(",") if x.strip()]
                          if args.datasets else None)
    if args.fixed_plan:
        import csv
        with Path(args.fixed_plan).open(encoding="utf-8-sig", newline="") as handle:
            plan_rows = list(csv.DictReader(handle))
        plan_datasets = sorted({str(row["dataset"]) for row in plan_rows
                                if str(row.get("status") or "") == "ready"})
        datasets = ([d for d in requested_datasets if d in plan_datasets]
                    if requested_datasets else plan_datasets)
        fixed = load_fixed_from_plan(args.fixed_root, args.fixed_plan, list(MODELS))
    else:
        datasets = (requested_datasets
                    if requested_datasets else main_datasets_by_label_events(100))
        import exp3_enqueue_arms
        jobs = exp3_enqueue_arms.build_jobs(
            datasets, args.inventory, list(MODELS), args.projection_root,
            args.fixed_root, max_epochs=12,
        )
        fixed = load_fixed(args.fixed_root, jobs, list(MODELS))
    nested = load_nested(args.nested_root, datasets, list(MODELS))
    apparent = load_apparent(args.search_root, datasets, list(MODELS))

    with run_record(args.out, stage="exp3.compare", config={
        "inventory": args.inventory, "fixed_root": args.fixed_root,
        "fixed_plan": str(args.fixed_plan) if args.fixed_plan else None,
        "nested_root": args.nested_root, "search_root": args.search_root,
        "datasets": datasets, "models": list(MODELS),
        "n_bootstrap": args.n_bootstrap, "bootstrap_seed": args.bootstrap_seed,
        "eps": EPS,
        "strategy": "B (无新裁定维持 B:formal 池原样,无 R3/R4/R5 删除)",
    }) as record:
        rows: list[dict] = []
        fold_selection_rows: list[dict] = []
        for dataset in datasets:
            for model in MODELS:
                nested_entry = nested.get((dataset, model))
                nested_c = None
                if nested_entry is not None:
                    nested_c = _point_and_ci(nested_entry["folds"], args.n_bootstrap,
                                             args.bootstrap_seed)
                    # 嵌套逐折 C 与记录值核对
                    for fold, stored in nested_entry["c_per_fold"].items():
                        recomputed = nested_c["per_fold"].get(fold)
                        if recomputed is None or stored is None:
                            continue
                        if abs(float(recomputed) - float(stored)) > 1e-6:
                            raise ValueError(
                                f"{dataset} {model} outer {fold}: recomputed C "
                                f"{recomputed:.8f} != stored {stored:.8f}")
                    for fold, chosen in nested_entry["chosen"].items():
                        fold_selection_rows.append({
                            "dataset": dataset, "model": model, "outer_fold": fold,
                            "chosen_subset": chosen, "k": len(chosen),
                        })
                ap = apparent.get((dataset, model))
                for arm in [*WORKS, "FULL"]:
                    fixed_entry = fixed.get((dataset, model, arm))
                    if fixed_entry is None:
                        rows.append({"dataset": dataset, "model": model, "arm": arm,
                                     "c_fixed": None, "c_fixed_ci": None,
                                     "c_nested": nested_c["mean"] if nested_c else None,
                                     "c_nested_ci": nested_c["ci"] if nested_c else None,
                                     "c_apparent": ap["c"] if ap else None,
                                     "p": ap["p"] if ap else None,
                                     "O": (ap["c"] - nested_c["mean"]) if ap and nested_c else None,
                                     "delta": None, "delta_ci": None, "verdict": "missing_fixed"})
                        continue
                    fixed_c = _point_and_ci(fixed_entry["folds"], args.n_bootstrap,
                                            args.bootstrap_seed)
                    # 核验:逐折重算 C 与训练时保存的 val_result_fold*.csv 一致
                    stored_mismatch = {}
                    for fold, stored_value in fixed_entry["stored"].items():
                        recomputed = fixed_c["per_fold"].get(fold)
                        if recomputed is None:
                            continue
                        if abs(float(recomputed) - float(stored_value)) > 1e-6:
                            stored_mismatch[str(fold)] = {
                                "recomputed": recomputed, "stored": stored_value}
                    if nested_entry is not None:
                        delta = _paired_delta(nested_entry["folds"], fixed_entry["folds"],
                                              args.n_bootstrap, args.bootstrap_seed)
                    else:
                        delta = {"point": None, "ci": None, "verdict": "nested_pending",
                                 "per_fold": {}}
                    o_value = (ap["c"] - nested_c["mean"]) if ap and nested_c else None
                    rows.append({
                        "dataset": dataset, "model": model, "arm": arm,
                        "c_fixed": fixed_c["mean"], "c_fixed_ci": fixed_c["ci"],
                        "c_fixed_per_fold": fixed_c["per_fold"],
                        "stored_c_mismatch": stored_mismatch,
                        "c_nested": nested_c["mean"] if nested_c else None,
                        "c_nested_ci": nested_c["ci"] if nested_c else None,
                        "c_apparent": ap["c"] if ap else None,
                        "p": ap["p"] if ap else None,
                        "O": o_value,
                        "delta": delta["point"], "delta_ci": delta["ci"],
                        "verdict": delta["verdict"],
                        "delta_per_fold": delta["per_fold"],
                    })

        args.out.mkdir(parents=True, exist_ok=True)
        comparison_path = args.out / "comparison_rows.csv"
        fold_selection_path = args.out / "fold_selected_fields.csv"
        _write_csv(comparison_path, rows)
        _write_csv(fold_selection_path, fold_selection_rows)

        o_regressions = {}
        o_rows = []
        seen_o = set()
        for model in MODELS:
            points = [(r["dataset"], r["p"], r["O"]) for r in rows
                      if r["model"] == model and r.get("p") is not None and r.get("O") is not None]
            values = [(r["p"], r["O"]) for r in rows
                      if r["model"] == model and r.get("p") is not None and r.get("O") is not None]
            if len(values) >= 2:
                x = np.array([v[0] for v in values], dtype=float)
                y = np.array([v[1] for v in values], dtype=float)
                o_regressions[model] = _regression(x, y)
            for dataset, p, o in points:
                key = (model, dataset)
                if key in seen_o:
                    continue
                seen_o.add(key)
                o_rows.append({"dataset": dataset, "model": model, "p": p, "O": o})

        verdict_counts = {}
        for row in rows:
            key = (row["model"], row["verdict"])
            verdict_counts[str(key)] = verdict_counts.get(str(key), 0) + 1

        figures = {}
        figures.update(make_panel_figures(rows, args.out))
        figures["o_vs_p"] = make_o_vs_p_figure(rows, args.out)
        figures.update(make_forest_figures(rows, args.out))

        summary = {
            "n_rows": len(rows),
            "n_datasets_with_nested": len({r["dataset"] for r in rows
                                           if r.get("c_nested") is not None}),
            "n_stored_c_mismatch": sum(
                1 for r in rows if r.get("stored_c_mismatch")),
            "verdict_counts": verdict_counts,
            "o_vs_p_regression": o_regressions,
            "o_rows": o_rows,
            "figures": figures,
            "n_bootstrap": args.n_bootstrap,
            "bootstrap_seed": args.bootstrap_seed,
            "eps": EPS,
            "strategy": "B (无新裁定维持 B:formal 池原样,无 R3/R4/R5 删除)",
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
