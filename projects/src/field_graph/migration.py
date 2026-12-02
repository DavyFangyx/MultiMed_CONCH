"""TSS group folds and regular-vs-grouped migration comparison."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from .prediction import fit_three_arm
from .structure import build_structure


TSS_FIELD = "field_signal_03_tss_code"


def _patient_tss(snapshot: Mapping[str, Any]) -> dict[str, str]:
    node = snapshot.get("nodes", {}).get(TSS_FIELD, {})
    values = node.get("V", {}) if isinstance(node, Mapping) else {}
    result = {}
    for pid in snapshot.get("patients", []):
        pid = str(pid)
        tss = values.get(pid)
        if tss is None:
            parts = pid.split("-")
            if len(parts) < 2 or parts[0] != "TCGA" or len(parts[1]) != 2:
                raise ValueError(f"cannot derive TSS from patient barcode: {pid}")
            tss = parts[1]
        result[pid] = str(tss)
    return result


def build_tss_group_folds(snapshot: Mapping[str, Any], *, n_folds: int = 5,
                          large_center_share: float = 0.25,
                          large_center_min_patients: int = 100,
                          min_events_per_group: int = 1) -> dict[str, Any]:
    """Construct center-exclusive test groups; all train patients are the complement."""
    if n_folds < 2:
        raise ValueError("n_folds must be >=2")
    patients = [str(pid) for pid in snapshot.get("patients", [])]
    labels = snapshot.get("labels", {})
    tss_map = _patient_tss(snapshot)
    centers: dict[str, list[str]] = defaultdict(list)
    for pid in patients:
        centers[tss_map[pid]].append(pid)
    center_events = {
        center: sum(_strict_event(labels.get(pid, {}), "snapshot", pid) for pid in pids)
        for center, pids in centers.items()
    }
    total = len(patients)
    if len(centers) < n_folds:
        return {
            "status": "not_applicable",
            "reason": f"only {len(centers)} TSS centers for {n_folds} groups",
            "n_folds": n_folds,
            "centers": len(centers),
            "folds": [],
            "center_counts": dict(sorted((k, len(v)) for k, v in centers.items())),
        }
    large = sorted(
        [center for center, pids in centers.items()
         if len(pids) >= large_center_min_patients or len(pids) / total >= large_center_share],
        key=lambda center: (-len(centers[center]), center),
    )
    if len(large) > n_folds:
        return {
            "status": "not_applicable",
            "reason": f"{len(large)} large centers exceed {n_folds} center-exclusive groups",
            "n_folds": n_folds,
            "centers": len(centers),
            "large_centers": large,
            "folds": [],
        }
    small = sorted(
        [center for center in centers if center not in large],
        key=lambda center: (-len(centers[center]), center),
    )
    slots = n_folds - len(large)
    if slots <= 0 and small:
        return {
            "status": "not_applicable",
            "reason": "all groups are reserved for large centers; small centers cannot join without sharing",
            "n_folds": n_folds,
            "centers": len(centers),
            "large_centers": large,
            "folds": [],
        }
    groups: list[dict[str, Any]] = [
        {"centers": [center], "patients": list(centers[center]), "events": center_events[center]}
        for center in large
    ]
    empty_slots = [{"centers": [], "patients": [], "events": 0} for _ in range(slots)]
    groups.extend(empty_slots)
    for center in small:
        target = min(groups[len(large):], key=lambda group: (len(group["patients"]), group["events"]))
        target["centers"].append(center)
        target["patients"].extend(centers[center])
        target["events"] += center_events[center]
    if any(not group["patients"] for group in groups):
        return {
            "status": "not_applicable",
            "reason": "one or more center groups are empty",
            "n_folds": n_folds,
            "centers": len(centers),
            "folds": [],
        }
    if any(group["events"] < min_events_per_group for group in groups):
        return {
            "status": "not_applicable",
            "reason": "one or more center groups have too few events",
            "n_folds": n_folds,
            "centers": len(centers),
            "group_events": [group["events"] for group in groups],
            "folds": [],
        }
    fold_rows = []
    test_union: set[str] = set()
    for index, group in enumerate(groups):
        test = sorted(group["patients"])
        if test_union & set(test):
            raise ValueError("center groups overlap")
        test_union.update(test)
        train = sorted(set(patients) - set(test))
        if not train:
            return {
                "status": "not_applicable",
                "reason": "a center group leaves no training patients",
                "n_folds": n_folds,
                "folds": [],
            }
        fold_rows.append({
            "fold": index,
            "fold_name": f"tss_group_{index}",
            "train": train,
            "test": test,
            "test_centers": list(group["centers"]),
            "test_events": group["events"],
            "train_events": sum(_strict_event(labels.get(pid, {}), "snapshot", pid) for pid in train),
        })
    if test_union != set(patients):
        return {
            "status": "not_applicable",
            "reason": "center groups do not cover every patient",
            "n_folds": n_folds,
            "folds": [],
        }
    return {
        "status": "complete",
        "n_folds": n_folds,
        "centers": len(centers),
        "large_centers": large,
        "folds": fold_rows,
        "group_summary": [
            {"fold": row["fold_name"], "centers": row["test_centers"],
             "test_n": len(row["test"]), "test_events": row["test_events"],
             "train_n": len(row["train"]), "train_events": row["train_events"]}
            for row in fold_rows
        ],
        "center_counts": dict(sorted((k, len(v)) for k, v in centers.items())),
    }


def _strict_event(row: Mapping[str, Any], label: str, pid: str) -> int:
    if "event" not in row:
        raise ValueError(f"{label} event is missing for {pid}")
    value = row["event"]
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    raise ValueError(f"{label} event must be exactly 0/1 for {pid}, got {value!r}")


def _unique_patient_map(rows: list[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    duplicates: list[str] = []
    for row in rows:
        pid = str(row.get("patient_id", "")).strip()
        if not pid:
            raise ValueError(f"{label} prediction row lacks patient_id")
        if pid in output:
            duplicates.append(pid)
        output[pid] = row
    if duplicates:
        raise ValueError(f"{label} prediction has duplicate patients: {sorted(set(duplicates))[:20]}")
    return output


def build_migration_rows(snapshot: Mapping[str, Any], regular_predictions: Mapping[str, Any],
                         grouped_predictions: Mapping[str, Any], *, target: str,
                         condition_set: str) -> list[dict[str, Any]]:
    regular = _unique_patient_map(list(regular_predictions.get("patients", [])), "regular")
    grouped = _unique_patient_map(list(grouped_predictions.get("patients", [])), "grouped")
    snapshot_ids = {str(pid) for pid in snapshot.get("patients", [])}
    if set(regular) != snapshot_ids:
        raise ValueError(
            "regular predictions do not cover the snapshot patient set: "
            f"missing={sorted(snapshot_ids - set(regular))[:20]} extra={sorted(set(regular) - snapshot_ids)[:20]}"
        )
    if set(grouped) != snapshot_ids:
        raise ValueError(
            "grouped predictions do not cover the snapshot patient set: "
            f"missing={sorted(snapshot_ids - set(grouped))[:20]} extra={sorted(set(grouped) - snapshot_ids)[:20]}"
        )
    labels = snapshot.get("labels", {})
    patients = []
    for pid in sorted(snapshot_ids):
        r = regular[pid]
        g = grouped[pid]
        label = labels.get(pid)
        if not isinstance(label, Mapping):
            raise ValueError(f"snapshot label missing for migration patient: {pid}")
        label_event = _strict_event(label, "snapshot", pid)
        regular_event = _strict_event(r, "regular", pid)
        grouped_event = _strict_event(g, "grouped", pid)
        for name, row in (("regular", r), ("grouped", g)):
            if float(row.get("time", "nan")) != float(label["time"]):
                raise ValueError(f"{name} time disagrees with snapshot for {pid}")
        if regular_event != label_event:
            raise ValueError(f"regular event disagrees with snapshot for {pid}")
        if grouped_event != label_event:
            raise ValueError(f"grouped event disagrees with snapshot for {pid}")
        if float(r.get("time", "nan")) != float(g.get("time", "nan")) or regular_event != grouped_event:
            raise ValueError(f"regular and grouped outcomes disagree for {pid}")
        patients.append({
            "patient_id": pid,
            "time": r["time"],
            "event": r["event"],
            "fold_regular": r["fold"],
            "fold_grouped": g["fold"],
            "risk_regular": r["risk_true"],
            "risk_grouped": g["risk_true"],
            "nll_regular": r["nll_true"],
            "nll_grouped": g["nll_true"],
            "nll_null_regular": r["nll_null"],
            "nll_null_grouped": g["nll_null"],
        })
    base = {
        "dataset": snapshot.get("dataset"),
        "field": target.rsplit(":", 1)[0] if ":" in target else target,
        "node_kind": target.rsplit(":", 1)[-1] if ":" in target else "V",
        "condition_set": condition_set,
        "score": "migration",
        "estimand": "migration",
        "three_arm": False,
        "patients": patients,
    }
    return [
        {**base, "row_id": f"{base['dataset']}:{base['field']}:{condition_set}:migration:cindex", "migration_score": "cindex"},
        {**base, "row_id": f"{base['dataset']}:{base['field']}:{condition_set}:migration:v", "migration_score": "v"},
    ]


def run_migration(snapshot: Mapping[str, Any], *, target: str, condition_set: str = "Sstar",
                  structure_config: Mapping[str, Any] | None = None,
                  predict_config: Mapping[str, Any] | None = None,
                  regular_structure: Mapping[str, Any] | None = None,
                  grouped_structure: Mapping[str, Any] | None = None,
                  fold_kwargs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    grouped_folds = build_tss_group_folds(snapshot, **(dict(fold_kwargs or {})))
    if grouped_folds.get("status") != "complete":
        return {"status": "not_applicable", "reason": grouped_folds.get("reason"), "grouped_folds": grouped_folds}
    grouped_snapshot = copy.deepcopy(dict(snapshot))
    grouped_snapshot["folds"] = grouped_folds["folds"]
    grouped_snapshot.setdefault("provenance", {})["fold_policy"] = "tss_grouped"
    structure_config = dict(structure_config or {})
    predict_config = dict(predict_config or {})
    predict_config.update({"target": target, "condition_set": condition_set})
    if regular_structure is None:
        regular_structure = build_structure(dict(snapshot), structure_config)
    if grouped_structure is None:
        grouped_structure = build_structure(grouped_snapshot, structure_config)
    regular = fit_three_arm(dict(snapshot), regular_structure, predict_config)
    grouped = fit_three_arm(grouped_snapshot, grouped_structure, predict_config)
    rows = build_migration_rows(snapshot, regular, grouped, target=target, condition_set=condition_set)
    return {
        "status": "complete" if regular.get("status") == "complete" and grouped.get("status") == "complete" else "partial",
        "grouped_folds": grouped_folds,
        "regular_status": regular.get("status"),
        "grouped_status": grouped.get("status"),
        "regular_metadata": regular.get("metadata", {}),
        "grouped_metadata": grouped.get("metadata", {}),
        "rows": rows,
    }


__all__ = ["build_migration_rows", "build_tss_group_folds", "run_migration"]
