"""Explicit stage entry points for the field-information experiment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="实验一扩展：字段信息结构与信号可靠性")
    result.add_argument("--graph-stage", required=True, choices=(
        "inventory", "preflight", "structure", "predict", "summarize", "meta", "smoke", "encode", "migrate",
    ))
    result.add_argument("--snapshot", type=Path)
    result.add_argument("--snapshots-dir", type=Path, help="已验收快照目录；纯两两结构阶段批量读取 */snapshot.json")
    result.add_argument("--structure-mode", choices=("pairwise", "legacy"), default="pairwise",
                        help="pairwise 为当前纯结构主干；legacy 显式调用旧高阶/折内结构流程")
    result.add_argument("--dataset", help="真实数据集；all 为当前 OS 主集")
    result.add_argument("--inventory", type=Path, help="已验收字段池目录（research_pool.csv / formal_dp_pool.csv / fingerprints.json）")
    result.add_argument("--pool", choices=("formal", "research"), default="research", help="快照字段池：formal=441 D/P，research=511 D/P/M")
    result.add_argument("--structure", type=Path)
    result.add_argument("--predictions", type=Path)
    result.add_argument("--summary", type=Path)
    result.add_argument("--config", type=Path, help="该阶段显式配置的 JSON 文件")
    result.add_argument("--out", type=Path, required=True, help="隔离输出目录；不覆盖已有不同结果")
    result.add_argument("--target", help="目标节点，格式 field_id:R 或 field_id:V")
    result.add_argument("--condition-set", choices=("M", "Sstar", "combined"), default=None)
    result.add_argument("--n-bootstrap", type=int, default=2000)
    result.add_argument("--structure-bootstrap", type=int, default=None,
                        help="结构边 patient bootstrap 重复数；不传则用 config 的 bootstrap_repeats（默认 0）")
    result.add_argument("--knn-neighbors", type=int, default=None,
                        help="高基数/连续条件 KNN 回退邻居数；默认 20")
    result.add_argument("--diagnostic-policy", type=Path,
                        help="预先冻结的条件模型可靠性准入 JSON；不传则标 pending_policy，不进入推断")
    result.add_argument("--with-training", action="store_true", help="smoke 阶段运行真实 CPU MLP")
    result.add_argument("--diagnostic-management", action="store_true",
                        help="研究诊断显式允许 M 类管理参考字段；正式池快照仍拒绝 M/O")
    result.add_argument("--pool-mode", choices=("auto", "formal", "research_diagnostic"), default=None,
                        help="模型实际字段用途；formal 强制 D/P，research_diagnostic 允许声明后的 M，仍拒绝 O")
    result.add_argument("--rscript", help="显式 Rscript 可执行文件路径")
    result.add_argument("--estimand", choices=("g", "u", "migration"), default="g")
    result.add_argument("--metric", choices=("cindex", "v"), default="cindex")
    return result


def _read_json(path: Path | None, description: str) -> Any:
    if path is None:
        raise ValueError(f"{description} requires an input path")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path: Path, payload: Any) -> None:
    if isinstance(payload, dict) and payload.get("status") in {"partial", "blocked"}:
        payload = _undefined_as_null(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _undefined_as_null(value: Any) -> Any:
    """Represent unavailable reported estimates as JSON null, retaining errors."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _undefined_as_null(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_undefined_as_null(item) for item in value]
    return value


def _config(args: argparse.Namespace) -> dict[str, Any]:
    value = _read_json(args.config, "config") if args.config else {}
    if not isinstance(value, dict):
        raise ValueError("config must be a JSON object")
    return value


def expand_estimands(predictions: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose the same patient predictions to each paired estimand."""
    if predictions.get("status") not in (None, "complete"):
        raise ValueError("prediction stage is incomplete; its output cannot enter inference")
    raw_rows = predictions.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("predictions must contain a non-empty rows list")
    expanded = []
    for index, raw in enumerate(raw_rows):
        if not isinstance(raw, dict) or not isinstance(raw.get("patients"), list):
            raise ValueError(f"prediction row {index} lacks patient predictions")
        row_score = str(raw.get("score", "")).lower()
        row_estimand = str(raw.get("estimand", raw.get("effect", ""))).lower()
        if raw.get("three_arm") is False or row_score in {"migration", "migration_decline"} or row_estimand in {"migration", "migration_decline"}:
            row = dict(raw)
            row.setdefault("row_id", f"migration:{index}")
            expanded.append(row)
            continue
        for score in ("cindex", "v"):
            for effect in ("g", "u", "delta_v"):
                row = dict(raw)
                row.update(score=score, estimand=effect, three_arm=True)
                row["row_id"] = ":".join(str(row.get(key, "")) for key in (
                    "dataset", "field", "node_kind", "condition_set",
                )) + f":{index}:{score}:{effect}"
                expanded.append(row)
    return expanded


def synthetic_snapshot(n: int = 100) -> dict[str, Any]:
    """A separate, explicitly synthetic XOR fixture; never a TCGA replacement."""
    if n < 20 or n % 20:
        raise ValueError("synthetic smoke size must be a multiple of 20 and >=20")
    a = "demographic.sex_at_birth"
    b = "demographic.race"
    target = "diagnoses[].ajcc_pathologic_stage"
    copy = "demographic.days_to_birth"
    fields = {name: {"category": "D"} for name in (a, b, target, copy)}
    patients = [f"SYNTHETIC-{i:04d}" for i in range(n)]
    nodes = {name: {"R": {}, "V": {}} for name in fields}
    labels = {}
    features: dict[str, dict[str, list[float]]] = {}
    for i, patient in enumerate(patients):
        av, bv = i % 2, (i // 2) % 2
        values = {a: str(av), b: str(bv), target: str(av ^ bv), copy: str(av)}
        labels[patient] = {"time": float(1 + ((i * 7) % n)), "event": int(i % 3 != 0)}
        for field, value in values.items():
            nodes[field]["R"][patient] = "observed"
            nodes[field]["V"][patient] = value
            features.setdefault(f"{field}:R", {})[patient] = [1.0, 0.0, 0.0]
            features.setdefault(f"{field}:V", {})[patient] = [float(value == "0"), float(value == "1")]
    folds = [{
        "fold": fold,
        "train": [patient for i, patient in enumerate(patients) if (i // 4) % 5 != fold],
        "test": [patient for i, patient in enumerate(patients) if (i // 4) % 5 == fold],
    } for fold in range(5)]
    return {
        "dataset": "SYNTHETIC-FIELD-GRAPH", "synthetic": True,
        "patients": patients, "labels": labels, "fields": fields,
        "nodes": nodes, "folds": folds, "features": features,
        "feature_provenance": {"encoder": "synthetic_one_hot_fixture", "real_conch": False},
        "smoke_target": f"{target}:V",
    }


def _snapshot(args: argparse.Namespace) -> dict[str, Any]:
    from .data import load_snapshot

    if args.snapshot and args.dataset:
        raise ValueError("choose --snapshot or --dataset, not both")
    if args.snapshot:
        return load_snapshot(args.snapshot)
    if args.dataset and args.dataset != "all":
        from .data import build_project_snapshot

        if args.inventory is None:
            raise ValueError("building a real snapshot requires --inventory; the old field_index bank is not a fallback")
        return build_project_snapshot(args.dataset, inventory_dir=args.inventory, pool=args.pool)
    raise ValueError("this stage requires --snapshot or one --dataset")


def run(args: argparse.Namespace) -> dict[str, Any]:
    from .data import preflight

    config = _config(args)
    if args.graph_stage == "inventory":
        from .inventory import run_inventory

        if args.dataset in (None, "", "all"):
            from common.patient_set import main_datasets_by_label_events

            datasets = main_datasets_by_label_events(int(config.get("label_event_threshold", 100)))
        else:
            datasets = [args.dataset]
        result = run_inventory(datasets, args.out, config)
    elif args.graph_stage == "preflight":
        if args.dataset == "all":
            from common.patient_set import main_datasets_by_label_events
            from .data import build_project_snapshot

            if args.inventory is None:
                raise ValueError("building real snapshots requires --inventory; the old field_index bank is not a fallback")
            snapshots = [
                build_project_snapshot(dataset, inventory_dir=args.inventory, pool=args.pool)
                for dataset in main_datasets_by_label_events(100)
            ]
            reports = [preflight(snapshot) for snapshot in snapshots]
            result = {"status": "complete" if all(r["ok"] for r in reports) else "partial", "reports": reports}
            for snapshot in snapshots:
                _write_json(args.out / snapshot["dataset"] / "snapshot.json", snapshot)
        else:
            snapshot = _snapshot(args)
            report = preflight(snapshot)
            result = {"status": "complete" if report["ok"] else "partial", **report}
            _write_json(args.out / "snapshot.json", snapshot)
    elif args.graph_stage == "encode":
        from .prediction import encode_snapshot_features

        snapshot = encode_snapshot_features(_snapshot(args), **config)
        _write_json(args.out / "snapshot.json", snapshot)
        result = {"status": "complete", "encoder": "CONCH", "patients": len(snapshot["patients"])}
    elif args.graph_stage == "structure":
        if args.structure_mode == "pairwise":
            from .pairwise import run_pairwise

            if args.structure_bootstrap is not None:
                raise ValueError("pairwise backbone does not run legacy structure bootstrap")
            if args.snapshots_dir:
                if args.snapshot or args.dataset:
                    raise ValueError("choose --snapshots-dir or --snapshot for pairwise structure")
                paths = sorted(args.snapshots_dir.glob("*/snapshot.json"))
            elif args.snapshot:
                if args.dataset:
                    raise ValueError("pairwise structure uses an existing --snapshot, not --dataset")
                paths = [args.snapshot]
            else:
                raise ValueError("pairwise structure requires --snapshot or --snapshots-dir; no outcome-based cohort construction")
            result = run_pairwise([(_read_json(path, "snapshot"), path) for path in paths], args.out, config)
        else:
            from .structure import build_structure

            if args.structure_bootstrap is not None:
                config["bootstrap_repeats"] = int(args.structure_bootstrap)
            result = build_structure(_snapshot(args), config)
    elif args.graph_stage == "predict":
        from .prediction import fit_three_arm

        config.update(
            target=args.target or config.get("target"),
            condition_set=args.condition_set or config.get("condition_set", "M"),
            diagnostic_management=bool(args.diagnostic_management or config.get("diagnostic_management", False)),
            pool_mode=args.pool_mode or config.get("pool_mode", "auto"),
        )
        if args.knn_neighbors is not None:
            config["knn_neighbors"] = int(args.knn_neighbors)
        if args.diagnostic_policy is not None:
            config["diagnostic_admission_policy"] = _read_json(args.diagnostic_policy, "diagnostic policy")
        structures = _read_json(args.structure, "predict")
        result = fit_three_arm(_snapshot(args), structures, config)
    elif args.graph_stage == "migrate":
        from .migration import run_migration

        snapshot = _snapshot(args)
        target = args.target or config.get("target")
        if not target:
            raise ValueError("migrate requires --target")
        structure_config = dict(config.get("structure") or {})
        predict_config = dict(config.get("predict") or {})
        if args.structure_bootstrap is not None:
            structure_config["bootstrap_repeats"] = int(args.structure_bootstrap)
        if args.knn_neighbors is not None:
            predict_config["knn_neighbors"] = int(args.knn_neighbors)
        if args.diagnostic_policy is not None:
            predict_config["diagnostic_admission_policy"] = _read_json(args.diagnostic_policy, "diagnostic policy")
        predict_config.update({
            "target": target,
            "condition_set": args.condition_set or config.get("condition_set", "Sstar"),
            "diagnostic_management": bool(args.diagnostic_management or predict_config.get("diagnostic_management", False)),
            "pool_mode": args.pool_mode or predict_config.get("pool_mode", "auto"),
        })
        result = run_migration(
            snapshot,
            target=target,
            condition_set=predict_config["condition_set"],
            structure_config=structure_config,
            predict_config=predict_config,
            fold_kwargs=dict(config.get("fold_kwargs") or {}),
        )
    elif args.graph_stage == "summarize":
        from .summary import summarize_shared_bootstrap

        rows = expand_estimands(_read_json(args.predictions, "summarize"))
        result = summarize_shared_bootstrap(rows, n_bootstrap=args.n_bootstrap, seed=0)
    elif args.graph_stage == "meta":
        from .summary import rma_mv

        summary = _read_json(args.summary, "meta")
        rows = summary["rows"]
        indices = [i for i, row in enumerate(rows)
                   if row.get("estimand") == args.estimand and row.get("score") == args.metric]
        if not indices:
            raise ValueError("no summary rows match the requested estimand and metric")
        covariance = [[summary["covariance"][i][j] for j in indices] for i in indices]
        result = rma_mv([rows[i] for i in indices], covariance, rscript=args.rscript)
    else:
        result = smoke(args.out, config, with_training=args.with_training)
    _write_json(args.out / f"{args.graph_stage}.json", result)
    if args.graph_stage == "structure" and args.structure_mode == "pairwise":
        from .pairwise import write_artifact_hashes

        write_artifact_hashes(args.out)
    return result


def smoke(out: Path, config: dict[str, Any], *, with_training: bool = False) -> dict[str, Any]:
    from .data import require_preflight
    from .structure import build_structure

    snapshot = synthetic_snapshot()
    report = require_preflight(snapshot)
    structure_config = {"max_set_size": 3, "permutation_repeats": 16, "seed": 0, **config}
    structure = build_structure(snapshot, structure_config)
    verification = verify_smoke_structure(snapshot, structure)
    _write_json(out / "snapshot.json", snapshot)
    _write_json(out / "structure.json", structure)
    result = {"status": "complete", "synthetic": True, "preflight": report,
              "structure_status": structure.get("status"), "verification": verification,
              "training_exercised": False}
    if with_training:
        from .prediction import fit_three_arm
        from .summary import summarize_shared_bootstrap

        predictions = fit_three_arm(snapshot, structure, {
            "target": snapshot["smoke_target"], "condition_set": "Sstar",
            "surrogate_repeats": 2, "max_epochs": 12, "seed": 0,
            "batch_size": 0,
        })
        _write_json(out / "predictions.json", predictions)
        summary = summarize_shared_bootstrap(expand_estimands(predictions), n_bootstrap=100, seed=0)
        _write_json(out / "summary.json", summary)
        result.update(training_exercised=True, prediction_status=predictions.get("status"),
                      summary_status=summary.get("status"), smoke_surrogate_repeats=2,
                      smoke_n_bootstrap=100, max_epochs=12)
        if predictions.get("status") != "complete" or summary.get("status") != "complete":
            result["status"] = "partial"
    return result


def verify_smoke_structure(snapshot: dict[str, Any], structure: dict[str, Any]) -> dict[str, bool]:
    """Check known relations, including a signal invisible to pairwise screening."""
    target = snapshot["smoke_target"]
    a, b = "demographic.sex_at_birth:V", "demographic.race:V"
    edges = [edge for edge in structure["edges"]
             if edge["target"] == target and str(edge.get("fold")) == "all"]

    def fraction(sources: set[str]) -> float:
        matches = [edge for edge in edges if set(edge["sources"]) == sources]
        if len(matches) != 1 or matches[0].get("raw_fraction") is None:
            raise ValueError(f"smoke relation is missing or ambiguous: {sources} -> {target}")
        return float(matches[0]["raw_fraction"])

    if abs(fraction({a})) > 1e-12 or abs(fraction({b})) > 1e-12:
        raise ValueError("XOR smoke: a single source must carry zero information")
    if abs(fraction({a, b}) - 1.0) > 1e-12:
        raise ValueError("XOR smoke: the joint sources must determine the target")
    deciding = structure.get("deciding_sets", {}).get(target, {})
    folds = {str(fold["fold"]) for fold in snapshot["folds"]}
    if not folds <= set(deciding):
        raise ValueError("smoke: outer-training deciding sets are missing")
    if any(target.rsplit(":", 1)[0] == source.rsplit(":", 1)[0]
           for fold in folds for source in deciding[fold]):
        raise ValueError("smoke: a target field occurs in its own deciding set")
    return {"xor_single_sources_independent": True, "xor_joint_relation_recovered": True,
            "outer_training_deciding_sets": True, "target_self_excluded": True}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (ValueError, TypeError, KeyError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, ensure_ascii=False))
        return 2
    status = result.get("status", "complete")
    print(json.dumps({"status": status, "stage": args.graph_stage, "output": str(args.out)}, ensure_ascii=False))
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
