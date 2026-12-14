#!/usr/bin/env python3
"""实验三全链冒烟(CPU,单折,小预算):固定臂/FULL/Cox 收敛 + 表观搜索 + 嵌套。

只验证管线正确性,不是正式结果:
  * MLP/SNN 单折 1 epoch(--max_epochs 1 仅冒烟;正式任务固定 12 轮);
  * clinic_cox 走正式收敛协议(L-BFGS 训练折拟合,与正式同口径);
  * 表观搜索 A2_greedy gain_only 小预算;嵌套单外层折小预算。

用法(projects/ 根目录,SurvPGC env):
  CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:Clinic_Analyzer \
    /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/exp3_smoke.py \
    --dataset TCGA-GBM --out results/exp3_smoke_20261204
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.paths import dataset_inventory_field_bank_dir  # noqa: E402
from common.run_record import run_record  # noqa: E402

POLICY = "field-pool-inventory-2026-12-02-rstate"


def _bank_dir(dataset: str, encoding: str) -> Path:
    fit_tag = "nofit" if encoding == "prompt" else "fold0"
    return dataset_inventory_field_bank_dir(
        dataset, encoding, POLICY, "formal", "landmark_0",
        bank_version="rv2", fit_tag=fit_tag,
    )


def run_evaluate(*, dataset: str, study: str, scheme: str, modality: str,
                 clinic_dir: Path, out: Path, extra: list[str],
                 field_template: Path | None = None, field_full: bool = False) -> Path:
    argv = [
        str(ROOT / "Clinic_Analyzer" / "evaluate.py"),
        "--clinic_dir", str(clinic_dir),
        "--modality", modality,
        "--exp_group", "exp3_smoke",
        "--run_name", f"{study}__{scheme}",
    ]
    if field_template is not None:
        argv += ["--field_template", str(field_template)]
    if field_full:
        argv += ["--field_full"]
    argv += extra
    proc = subprocess.run(
        [sys.executable, *argv],
        cwd=str(ROOT / "Clinic_Analyzer"),
        check=False, capture_output=True, text=True,
        env={**__import__("os").environ,
             "PYTHONPATH": str(ROOT / "src") + ":" + __import__("os").pathsep.join(
                 p for p in __import__("os").environ.get("PYTHONPATH", "").split(__import__("os").pathsep) if p)},
    )
    (out / f"{modality}.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (out / f"{modality}.stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"evaluate.py failed ({modality}, exit {proc.returncode}): "
            f"{proc.stderr[-2000:]}")
    return out


def smoke_fixed(args) -> dict:
    dataset = args.dataset
    study = dataset.replace("-", "_").lower()
    if dataset == "TCGA_LIHC":
        study = "tcga_lihc"
    projection = (ROOT / "results" / "exp3_paper_projection_20261204"
                  / "projected_templates" / dataset / "MULTISURV_fields.json")
    snapshot = (ROOT / "results" / "field_pool_snapshots_20261202_RSTATE"
                / "formal" / dataset / "snapshot.json")
    results: dict = {}
    from common.patient_set import endpoint_label_path, endpoint_split_root
    label_file = endpoint_label_path(dataset, "OS")
    split_dir = endpoint_split_root("OS") / study
    common = [
        "--label_file", str(label_file),
        "--split_dir", str(split_dir),
        "--results_dir", str(args.out / "runs"),
        "--k", "1", "--k_start", "0", "--k_end", "1",
        "--seed", "0", "--fixed_final_epoch",
    ]
    prompt_bank = _bank_dir(dataset, "prompt")
    onehot_bank = _bank_dir(dataset, "onehot")
    # MLP paper arm (prompt R/V, 1 epoch smoke)
    run_evaluate(
        dataset=dataset, study=study, scheme="exp3_smoke_mlp_paper", modality="mlp_clinic_flatten",
        clinic_dir=prompt_bank / "embeddings" / "pt",
        out=args.out / "mlp_paper",
        extra=[*common, "--max_epochs", "1"],
        field_template=projection,
    )
    # MLP FULL arm
    run_evaluate(
        dataset=dataset, study=study, scheme="exp3_smoke_mlp_full", modality="mlp_clinic_flatten",
        clinic_dir=prompt_bank / "embeddings" / "pt",
        out=args.out / "mlp_full",
        extra=[*common, "--max_epochs", "1"],
        field_full=True,
    )
    # SNN paper arm (1 epoch smoke)
    run_evaluate(
        dataset=dataset, study=study, scheme="exp3_smoke_snn_paper", modality="snn_clinic_flatten",
        clinic_dir=prompt_bank / "embeddings" / "pt",
        out=args.out / "snn_paper",
        extra=[*common, "--max_epochs", "1"],
        field_template=projection,
    )
    # Cox paper arm (onehot, 收敛协议,正式口径)
    kept = json.loads(projection.read_text(encoding="utf-8"))["fields"]
    run_evaluate(
        dataset=dataset, study=study, scheme="exp3_smoke_cox_paper", modality="clinic_cox",
        clinic_dir=onehot_bank / "embeddings" / "pt",
        out=args.out / "cox_paper",
        extra=[*common, "--max_epochs", "12",
               "--onehot_snapshot", str(snapshot),
               "--onehot_fields", json.dumps(kept, ensure_ascii=False)],
    )
    # Cox FULL arm (onehot, 收敛协议)
    index = json.loads((onehot_bank / "field_index.json").read_text(encoding="utf-8"))
    run_evaluate(
        dataset=dataset, study=study, scheme="exp3_smoke_cox_full", modality="clinic_cox",
        clinic_dir=onehot_bank / "embeddings" / "pt",
        out=args.out / "cox_full",
        extra=[*common, "--max_epochs", "12",
               "--onehot_snapshot", str(snapshot),
               "--onehot_fields", json.dumps(index["fields"], ensure_ascii=False)],
    )
    for name in ("mlp_paper", "mlp_full", "snn_paper", "cox_paper", "cox_full"):
        run_dir = args.out / "runs" / "exp3_smoke" / f"{study}__exp3_smoke_{name}"
        pkl = list(run_dir.glob("*/split_0_results.pkl"))
        results[name] = {"run_dir": str(run_dir), "pkl": str(pkl[0]) if pkl else None,
                         "n_pkl": len(pkl)}
    return results


def smoke_search(args) -> dict:
    dataset = args.dataset
    prompt_bank = _bank_dir(dataset, "prompt")
    out = args.out / "search_mlp"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_selection.py"),
         "--dataset", dataset, "--landmark_time", "0",
         "--algo", "A2_greedy", "--stop_mode", "gain_only",
         "--budget_cap", str(args.search_budget),
         "--field_bank_dir", str(prompt_bank),
         "--inventory", str(ROOT / "results" / "field_pool_inventory_20261202_RSTATE"),
         "--pool", "formal",
         "--max_epochs", "1",
         "--out", str(out), "--seed", "0"],
        cwd=str(ROOT), check=False, capture_output=True, text=True,
        env={**__import__("os").environ,
             "PYTHONPATH": str(ROOT / "src") + ":" + __import__("os").pathsep.join(
                 p for p in __import__("os").environ.get("PYTHONPATH", "").split(__import__("os").pathsep) if p)},
    )
    (args.out / "search_mlp.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (args.out / "search_mlp.stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"search smoke failed (exit {proc.returncode}): {proc.stderr[-2000:]}")
    result = json.loads((out / "mlp_clinic_flatten" / "seed_0" / "result.json")
                        .read_text(encoding="utf-8"))
    return {"recommended_subset": result.get("recommended_subset"),
            "recommended_cv_c_mean": result.get("recommended_cv_c_mean"),
            "logical_evals": result.get("logical_evals")}


def smoke_nested(args) -> dict:
    dataset = args.dataset
    prompt_bank = _bank_dir(dataset, "prompt")
    out = args.out / "nested_mlp"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_nested.py"),
         "--dataset", dataset, "--landmark_time", "0",
         "--budget_cap", str(args.search_budget),
         "--field_bank_dir", str(prompt_bank),
         "--inventory", str(ROOT / "results" / "field_pool_inventory_20261202_RSTATE"),
         "--pool", "formal",
         "--max_epochs", "1",
         "--outer_folds", "0",
         "--out", str(out), "--seed", "0"],
        cwd=str(ROOT), check=False, capture_output=True, text=True,
        env={**__import__("os").environ,
             "PYTHONPATH": str(ROOT / "src") + ":" + __import__("os").pathsep.join(
                 p for p in __import__("os").environ.get("PYTHONPATH", "").split(__import__("os").pathsep) if p)},
    )
    (args.out / "nested_mlp.stdout.log").write_text(proc.stdout, encoding="utf-8")
    (args.out / "nested_mlp.stderr.log").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"nested smoke failed (exit {proc.returncode}): {proc.stderr[-2000:]}")
    payload = json.loads((out / "nested_result.json").read_text(encoding="utf-8"))
    return {"outer_test_c_index_mean": payload.get("outer_test_c_index_mean"),
            "per_fold": [{k: r.get(k) for k in ("outer_fold", "chosen_subset",
                                                "outer_test_c_index")}
                         for r in payload.get("per_fold", [])]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="TCGA-GBM")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "exp3_smoke_20261204")
    parser.add_argument("--search-budget", type=int, default=12)
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--skip-nested", action="store_true")
    args = parser.parse_args(argv)
    with run_record(args.out, stage="exp3.smoke", config={
        "dataset": args.dataset, "search_budget": args.search_budget,
        "note": "MLP/SNN max_epochs=1 仅冒烟;正式任务固定 12 轮",
    }) as record:
        summary = {}
        summary["fixed"] = smoke_fixed(args)
        if not args.skip_search:
            summary["search"] = smoke_search(args)
        if not args.skip_nested:
            summary["nested"] = smoke_nested(args)
        record["summary"] = summary
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
