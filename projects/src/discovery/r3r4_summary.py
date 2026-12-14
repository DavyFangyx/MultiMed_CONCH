"""Patient-level summaries and synthetic-testable figures for R3/R4.

The input is a JSON-shaped prediction table produced by a future run.  This
module never trains or queues; it verifies paired full/R-only predictions,
computes fold-level C and v(R→O), and uses within-fold event/censor stratified
shared patient bootstrap resamples.  Figures are emitted only when the required
statistics columns are present.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 0


def _write_text(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv
    import io

    columns = list(dict.fromkeys(key for row in rows for key in row))
    if not columns:
        _write_text(path, "")
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: json.dumps(value, ensure_ascii=False, sort_keys=True)
            if isinstance(value, (list, dict)) else ("" if value is None else value)
            for key, value in row.items()
        })
    _write_text(path, buffer.getvalue())


def _cindex(patients: Sequence[Mapping[str, Any]]) -> float | None:
    if len(patients) < 2:
        return None
    times = [float(patient["time"]) for patient in patients]
    events = [bool(patient["event"]) for patient in patients]
    risk = [float(patient["risk"]) for patient in patients]
    try:
        from field_graph.summary import _concordance
        value = float(_concordance(times, events, risk))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return value if np.isfinite(value) else None


def _fold_map(rows: Sequence[Mapping[str, Any]]) -> dict[int, list[Mapping[str, Any]]]:
    folds: dict[int, list[Mapping[str, Any]]] = {}
    for row in rows:
        fold = int(row["fold"])
        for patient in row.get("patients", []):
            item = dict(patient)
            item["fold"] = fold
            folds.setdefault(fold, []).append(item)
    return folds


def _v_from_patients(patients: Sequence[Mapping[str, Any]]) -> float | None:
    values = [(float(row["nll"]), float(row["baseline_nll"])) for row in patients
              if row.get("nll") is not None and row.get("baseline_nll") is not None]
    if not values:
        return None
    model = float(np.mean([value[0] for value in values]))
    baseline = float(np.mean([value[1] for value in values]))
    if not np.isfinite(model) or not np.isfinite(baseline) or baseline == 0.0:
        return None
    return 1.0 - model / baseline


def _percentile_ci(values: Sequence[float], alpha: float = 0.05) -> list[float] | None:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if len(finite) != len(values) or finite.size == 0:
        return None
    return [float(np.quantile(finite, alpha / 2)), float(np.quantile(finite, 1 - alpha / 2))]


def _validate_patient(patient: Mapping[str, Any], label: str) -> dict[str, Any]:
    try:
        pid = str(patient["patient_id"])
        time = float(patient["time"])
        event = patient["event"]
        risk = float(patient["risk"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label}: invalid patient prediction: {exc}") from exc
    if not pid:
        raise ValueError(f"{label}: empty patient_id")
    if not np.isfinite(time) or time <= 0:
        raise ValueError(f"{label}: time must be finite and >0 for {pid}")
    if event not in (0, 1, False, True):
        raise ValueError(f"{label}: event must be exactly 0/1 for {pid}")
    if not np.isfinite(risk):
        raise ValueError(f"{label}: risk must be finite for {pid}")
    item = dict(patient)
    item.update({"patient_id": pid, "time": time, "event": int(event), "risk": risk})
    return item


def _view_folds(rows: Sequence[Mapping[str, Any]], label: str) -> dict[int, dict[str, dict[str, Any]]]:
    output: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        fold = int(row["fold"])
        if fold in output:
            raise ValueError(f"{label}: duplicate prediction row for fold {fold}")
        patients = row.get("patients")
        if not isinstance(patients, list) or not patients:
            raise ValueError(f"{label}: fold {fold} has no patients")
        by_id = {}
        for raw in patients:
            patient = _validate_patient(raw, f"{label} fold {fold}")
            pid = patient["patient_id"]
            if pid in by_id:
                raise ValueError(f"{label} fold {fold}: duplicate patient {pid}")
            by_id[pid] = patient
        output[fold] = by_id
    return output


def _expected_folds(expected: Any, dataset: str) -> tuple[Mapping[str, Any], list[str] | None]:
    value = expected.get(dataset) if isinstance(expected, Mapping) else None
    if not isinstance(value, Mapping):
        raise ValueError(f"{dataset}: no expected support for dataset")
    if "folds" in value:
        folds = value["folds"]
        fields = [str(field) for field in value.get("fields", [])] if value.get("fields") is not None else None
    else:
        folds = value
        fields = None
    if not isinstance(folds, Mapping):
        raise ValueError(f"{dataset}: expected folds must be a mapping")
    return folds, fields


def _check_expected_support(
    dataset: str,
    view: str,
    folds: Mapping[int, Mapping[str, Any]],
    expected_support: Mapping[str, Any] | None,
) -> None:
    if expected_support is None:
        raise ValueError("expected_support is required for public summary")
    expected, _ = _expected_folds(expected_support, dataset)
    for fold, patients in folds.items():
        key = str(fold)
        if key not in expected and fold not in expected:
            raise ValueError(f"{dataset}/{view}: unexpected fold {fold}")
        ids = expected.get(key, expected.get(fold))
        if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
            raise ValueError(f"{dataset}/{view}: expected support fold {fold} is not a list")
        expected_ids = [str(pid) for pid in ids]
        if len(set(expected_ids)) != len(expected_ids):
            raise ValueError(f"{dataset}/{view}: expected support fold {fold} has duplicates")
        if set(patients) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(patients))
            extra = sorted(set(patients) - set(expected_ids))
            raise ValueError(
                f"{dataset}/{view}: fold {fold} support mismatch; missing={missing[:10]} extra={extra[:10]}"
            )


def _mean_if_complete(values: Sequence[float | None], expected_n: int) -> float | None:
    if expected_n <= 0 or len(values) != expected_n or any(value is None for value in values):
        return None
    finite = [float(value) for value in values if value is not None]
    return float(np.mean(finite)) if all(np.isfinite(finite)) else None


def _label_time_matches(observed: float, expected: float) -> bool:
    """Compare prediction time to its source label at source precision.

    Neural datasets store label time as float32 while the source label CSV is
    float64.  A float32-rounded source value is therefore an exact match, not a
    semantic difference.  No general tolerance is widened beyond that.
    """
    if math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-5):
        return True
    expected32 = float(np.float32(expected))
    return math.isclose(observed, expected32, rel_tol=0.0, abs_tol=1e-6)


def _validate_label(label: Mapping[str, Any], dataset: str, pid: str) -> tuple[float, int]:
    try:
        time = float(label["time"])
        event = label["event"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{dataset}: invalid expected label for {pid}: {exc}") from exc
    if not np.isfinite(time) or time <= 0:
        raise ValueError(f"{dataset}: expected label time must be finite and >0 for {pid}")
    if event not in (0, 1, False, True):
        raise ValueError(f"{dataset}: expected label event must be exactly 0/1 for {pid}")
    return time, int(event)


def _v_for_patients(patients: Mapping[str, Mapping[str, Any]]) -> tuple[float | None, str]:
    """v is defined only when every patient has both NLL fields."""
    if not patients:
        return None, "not_estimable_no_patients"
    complete = []
    for patient in patients.values():
        if patient.get("nll") is None or patient.get("baseline_nll") is None:
            return None, "not_estimable_missing_nll"
        nll = float(patient["nll"])
        baseline = float(patient["baseline_nll"])
        if not np.isfinite(nll) or not np.isfinite(baseline):
            return None, "not_estimable_nonfinite_nll"
        complete.append((nll, baseline))
    model = float(np.mean([value[0] for value in complete]))
    baseline = float(np.mean([value[1] for value in complete]))
    if baseline == 0.0 or not np.isfinite(model) or not np.isfinite(baseline):
        return None, "not_estimable_zero_baseline"
    return 1.0 - model / baseline, "ok"


def summarize_predictions(
    predictions: Sequence[Mapping[str, Any]],
    *,
    stats_rows: Sequence[Mapping[str, Any]] | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    expected_labels: Mapping[str, Any] | None = None,
    expected_support: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize paired full/R-only predictions without training.

    Point estimates and bootstrap use exactly the same frozen fold aggregation:
    a per-fold C/v is computed, then the fold values are averaged.  Folds are
    never concatenated across risk scales.  Bootstrap resamples are drawn
    within each fold, stratified by event/censor status, and the same patient
    index vector is shared by every field/model/view.  Full-only fields are
    retained; a missing R-only view is an explicit status, not a dropped row.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    groups: dict[tuple[str, str, str], dict[str, list[Mapping[str, Any]]]] = {}
    for row in predictions:
        key = (str(row["dataset"]), str(row["field"]), str(row["model"]))
        view = str(row["view"])
        if view not in {"full", "r_only"}:
            raise ValueError(f"unsupported view: {view!r}")
        groups.setdefault(key, {}).setdefault(view, []).append(row)
    stats = {(str(row["dataset"]), str(row["field"])): row for row in (stats_rows or [])}
    fields_by_dataset: dict[str, set[str]] = {}
    for dataset, field, _model in groups:
        fields_by_dataset.setdefault(dataset, set()).add(field)
    if expected_support is not None:
        for dataset, present_fields in fields_by_dataset.items():
            _, expected_fields = _expected_folds(expected_support, dataset)
            if expected_fields is not None and set(expected_fields) != present_fields:
                missing = sorted(set(expected_fields) - present_fields)
                extra = sorted(present_fields - set(expected_fields))
                raise ValueError(f"{dataset}: field support mismatch; missing={missing[:10]} extra={extra[:10]}")
    # Canonical patient order per dataset x fold for the shared bootstrap.
    # Expected support is authoritative; otherwise use the sorted union of the
    # prediction supports.  The bootstrap plan is built before the field loop,
    # so adding/removing/ordering fields cannot change the sampled patients.
    canonical_folds: dict[str, dict[int, list[str]]] = {}
    if expected_support is not None:
        for dataset in fields_by_dataset:
            folds_map, _ = _expected_folds(expected_support, dataset)
            canonical_folds[dataset] = {
                int(key): [str(pid) for pid in ids]
                for key, ids in folds_map.items()
            }
    else:
        fold_patients: dict[str, dict[int, set[str]]] = {}
        for row in predictions:
            dataset = str(row["dataset"])
            fold = int(row["fold"])
            fold_patients.setdefault(dataset, {}).setdefault(fold, set()).update(
                str(patient["patient_id"]) for patient in row.get("patients", [])
            )
        canonical_folds = {
            dataset: {fold: sorted(ids) for fold, ids in folds.items()}
            for dataset, folds in fold_patients.items()
        }
    if expected_support is not None:
        predicted_folds: dict[str, set[int]] = {}
        for row in predictions:
            predicted_folds.setdefault(str(row["dataset"]), set()).add(int(row["fold"]))
        for dataset, folds in canonical_folds.items():
            expected_set = {int(fold) for fold in folds}
            present_set = predicted_folds.get(dataset, set())
            if expected_set != present_set:
                raise ValueError(
                    f"{dataset}: fold support differs from expected; "
                    f"present={sorted(present_set)} expected={sorted(expected_set)}"
                )
    # Bootstrap is paired within dataset x fold and stratified by event status.
    # Build one event lookup from the validated prediction rows before the
    # field loop; every canonical patient must have a consistent 0/1 event.
    event_by_patient: dict[str, dict[str, int]] = {}
    for row in predictions:
        dataset = str(row["dataset"])
        for patient in row.get("patients", []):
            try:
                pid = str(patient["patient_id"])
                event = int(patient["event"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{dataset}: invalid patient event status: {exc}") from exc
            if event not in (0, 1):
                raise ValueError(f"{dataset}: event must be exactly 0/1 for {pid}")
            previous = event_by_patient.setdefault(dataset, {}).setdefault(pid, event)
            if previous != event:
                raise ValueError(f"{dataset}: inconsistent event status across rows for {pid}")

    bootstrap_plans: dict[str, dict[int, list[np.ndarray]]] = {}
    for dataset, folds in canonical_folds.items():
        # Per-cancer block: a stable dataset-specific seed keeps draws
        # independent across cancers and unchanged by field ordering.
        dataset_seed = int(seed) ^ int.from_bytes(
            hashlib.sha256(dataset.encode("utf-8")).digest()[:8], "little")
        dataset_rng = np.random.default_rng(dataset_seed)
        events = event_by_patient.get(dataset, {})
        bootstrap_plans[dataset] = {}
        for fold in sorted(folds):
            ids = folds[fold]
            missing = [pid for pid in ids if pid not in events]
            if missing:
                raise ValueError(
                    f"{dataset} fold {fold}: missing event status for bootstrap support; "
                    f"patients={missing[:10]}"
                )
            # Each stratum is resampled with replacement to its own original
            # patient count; the two parts are recombined into one canonical
            # index vector shared by every field/model/view in this fold.
            event_positions = np.asarray(
                [index for index, pid in enumerate(ids) if events[pid] == 1],
                dtype=np.int64,
            )
            censor_positions = np.asarray(
                [index for index, pid in enumerate(ids) if events[pid] == 0],
                dtype=np.int64,
            )
            plans: list[np.ndarray] = []
            for _ in range(int(n_bootstrap)):
                parts: list[np.ndarray] = []
                if event_positions.size:
                    parts.append(event_positions[
                        dataset_rng.integers(0, event_positions.size,
                                             size=event_positions.size)])
                if censor_positions.size:
                    parts.append(censor_positions[
                        dataset_rng.integers(0, censor_positions.size,
                                             size=censor_positions.size)])
                picks = (np.sort(np.concatenate(parts), kind="stable")
                         if parts else np.zeros(0, dtype=np.int64))
                plans.append(picks)
            bootstrap_plans[dataset][fold] = plans
    output_rows: list[dict[str, Any]] = []
    for (dataset, field, model), views in sorted(groups.items()):
        full_folds = _view_folds(views.get("full", []), f"{dataset}/{field}/{model}/full")
        r_folds = _view_folds(views.get("r_only", []), f"{dataset}/{field}/{model}/r_only")
        if not full_folds and not r_folds:
            continue
        if expected_support is not None:
            _check_expected_support(dataset, "full", full_folds, expected_support)
            _check_expected_support(dataset, "r_only", r_folds, expected_support)
        if expected_labels is not None:
            labels = expected_labels.get(dataset)
            if not isinstance(labels, Mapping):
                raise ValueError(f"{dataset}: expected labels missing")
            for view_map in (full_folds, r_folds):
                for fold, patients in view_map.items():
                    for pid, patient in patients.items():
                        if pid not in labels:
                            raise ValueError(f"{dataset}: expected labels lack {pid}")
                        expected_time, expected_event = _validate_label(labels[pid], dataset, pid)
                        if not _label_time_matches(patient["time"], expected_time) \
                                or expected_event != patient["event"]:
                            raise ValueError(f"{dataset}: outcome mismatch versus expected labels for {pid}")
        if full_folds and r_folds:
            full_keys, r_keys = set(full_folds), set(r_folds)
            if full_keys != r_keys:
                raise ValueError(f"{dataset}/{field}/{model}: full/R-only fold sets differ")
            for fold in sorted(full_keys):
                full_ids, r_ids = set(full_folds[fold]), set(r_folds[fold])
                if full_ids != r_ids:
                    missing = sorted(full_ids - r_ids)
                    extra = sorted(r_ids - full_ids)
                    raise ValueError(
                        f"{dataset}/{field}/{model} fold {fold}: full/R patient support differs; "
                        f"missing={missing[:10]} extra={extra[:10]}"
                    )
                for pid in full_ids:
                    a, b = full_folds[fold][pid], r_folds[fold][pid]
                    if a["time"] != b["time"] or a["event"] != b["event"]:
                        raise ValueError(f"{dataset}/{field}/{model} fold {fold}: outcome mismatch for {pid}")
        fold_ids = sorted(set(full_folds) | set(r_folds))
        if expected_support is not None:
            expected_folds_map, _ = _expected_folds(expected_support, dataset)
            expected_fold_set = {int(key) for key in expected_folds_map}
            if expected_fold_set != set(fold_ids):
                raise ValueError(
                    f"{dataset}/{field}/{model}: fold support differs from expected; "
                    f"present={fold_ids} expected={sorted(expected_fold_set)}"
                )
            # The expected fold count is the denominator; never use the number
            # of surviving folds as if it were the protocol fold count.
            n_expected = len(expected_folds_map)
        else:
            n_expected = len(fold_ids)
        fold_records = []
        for fold in fold_ids:
            full_map = full_folds.get(fold, {})
            r_map = r_folds.get(fold, {})
            c_full = _cindex(list(full_map.values())) if full_map else None
            c_r = _cindex(list(r_map.values())) if r_map else None
            v_r, v_status = _v_for_patients(r_map) if r_map else (None, "not_available")
            fold_records.append({
                "fold": fold, "full": full_map, "r_only": r_map,
                "c_full": c_full, "c_r_only": c_r, "v_r_only": v_r, "v_status": v_status,
            })
        c_full_point = _mean_if_complete([record["c_full"] for record in fold_records], n_expected)
        c_r_point = _mean_if_complete([record["c_r_only"] for record in fold_records], n_expected)
        v_point = _mean_if_complete([record["v_r_only"] for record in fold_records], n_expected)
        c_full_missing = [record["fold"] for record in fold_records if record["c_full"] is None]
        c_r_missing = [record["fold"] for record in fold_records if record["c_r_only"] is None]
        v_missing = [record["fold"] for record in fold_records if record["v_r_only"] is None]
        # Same patient indices within each fold are used for both views.  Each
        # replicate computes per-fold C/v and then averages the same number of
        # folds as the point estimate; no cross-fold risk pooling.
        boot_full, boot_r, boot_v = [], [], []
        for replicate in range(int(n_bootstrap)):
            sampled_full_folds, sampled_r_folds, sampled_v_folds = [], [], []
            for record in fold_records:
                fold = record["fold"]
                canonical = canonical_folds.get(dataset, {}).get(fold)
                if canonical is None:
                    raise ValueError(
                        f"{dataset} fold {fold}: no canonical bootstrap support")
                if not canonical:
                    sampled_full_folds.append(None)
                    sampled_r_folds.append(None)
                    sampled_v_folds.append(None)
                    continue
                plan = bootstrap_plans.get(dataset, {}).get(fold)
                if plan is None or replicate >= len(plan):
                    raise ValueError(
                        f"{dataset} fold {fold}: bootstrap plan missing replicate {replicate}")
                picks = plan[replicate]
                ids = [canonical[i] for i in picks]
                full_sampled = [record["full"][pid] for pid in ids if pid in record["full"]]
                r_sampled = [record["r_only"][pid] for pid in ids if pid in record["r_only"]]
                sampled_full_folds.append(_cindex(full_sampled) if full_sampled else None)
                sampled_r_folds.append(_cindex(r_sampled) if r_sampled else None)
                if r_sampled and all(patient.get("nll") is not None and patient.get("baseline_nll") is not None
                                     for patient in r_sampled):
                    sampled_v_folds.append(_v_from_patients(r_sampled))
                else:
                    sampled_v_folds.append(None)
            boot_full.append(_mean_if_complete(sampled_full_folds, n_expected))
            boot_r.append(_mean_if_complete(sampled_r_folds, n_expected))
            boot_v.append(_mean_if_complete(sampled_v_folds, n_expected))
        def ci(values):
            if any(value is None for value in values):
                return None
            finite = [float(value) for value in values]
            if not all(np.isfinite(finite)):
                return None
            q = np.quantile(finite, [0.025, 0.975])
            return [float(q[0]), float(q[1])]

        stat = stats.get((dataset, field), {})
        output_rows.append({
            "dataset": dataset,
            "field": field,
            "model": model,
            "n_folds": n_expected,
            "coverage": stat.get("coverage"),
            "v_mode_ratio": stat.get("v_mode_ratio"),
            "v_observed": stat.get("v_observed"),
            "minority_support": stat.get("minority_support"),
            "minority_events": stat.get("minority_events"),
            "v_constant": stat.get("v_constant"),
            "category": stat.get("category"),
            "c_full": c_full_point,
            "c_r_only": c_r_point,
            "c_full_ci": ci(boot_full),
            "c_r_only_ci": ci(boot_r),
            "v_r_only": v_point,
            "v_r_only_ci": ci(boot_v),
            "c_full_folds": [record["c_full"] for record in fold_records],
            "c_r_only_folds": [record["c_r_only"] for record in fold_records],
            "v_r_only_folds": [record["v_r_only"] for record in fold_records],
            "c_full_missing_folds": c_full_missing,
            "c_r_only_missing_folds": c_r_missing,
            "v_r_only_missing_folds": v_missing,
            "c_status": "complete" if c_full_point is not None and c_r_point is not None else "partial",
            "r_only_status": (
                "not_estimable_constant"
                if not r_folds and stat.get("r_only_eligible") is False
                else "not_available" if not r_folds
                else "complete" if c_r_point is not None else "partial"
            ),
            "v_status": "ok" if v_point is not None else "not_estimable",
            "n_bootstrap": int(n_bootstrap),
            "bootstrap_seed": int(seed),
            "n_bootstrap_valid_c": int(sum(value is not None for value in boot_full)),
            "n_bootstrap_valid_c_full": int(sum(value is not None for value in boot_full)),
            "n_bootstrap_valid_c_r_only": int(sum(value is not None for value in boot_r)),
            "n_bootstrap_valid_v": int(sum(value is not None for value in boot_v)),
        })
    status = "complete" if output_rows and all(
        row["c_status"] == "complete" and row["v_status"] in {"ok", "not_estimable"} for row in output_rows
    ) else "partial"
    return {
        "status": status,
        "rows": output_rows,
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_seed": int(seed),
        "bootstrap_scheme": "within_fold_event_censor_stratified_paired",
        "support_contract": ("expected_support_v1" if expected_support is not None
                             else "legacy_optional_support"),
        "training": False,
        "queue": False,
    }


def _safe(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)


def _write_bytes(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() == data:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def make_figures(rows: Sequence[Mapping[str, Any]], out: Path) -> dict[str, Any]:
    """Per-dataset/model/category R3/R4 figures; never mix categories."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        _write_json(out / "figure_status.json", {"status": "not_applicable", "reason": f"matplotlib unavailable: {exc}"})
        return {"status": "not_applicable", "reason": str(exc)}
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        dataset = str(row.get("dataset", ""))
        model = str(row.get("model", ""))
        category = str(row.get("category", "")).upper()
        group = "M" if category == "M" else "DP"
        groups.setdefault((dataset, model, group), []).append(row)
    written = []
    for (dataset, model, group), group_rows in sorted(groups.items()):
        usable = [row for row in group_rows if row.get("coverage") is not None]
        if not usable:
            continue
        label = f"{dataset} | {model} | {group}"
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, key, ci_key, title in (
            (axes[0], "c_full", "c_full_ci", "Full field"),
            (axes[1], "c_r_only", "c_r_only_ci", "R-only"),
        ):
            points = [row for row in usable if row.get(key) is not None]
            if points:
                xs = [float(row["coverage"]) for row in points]
                ys = [float(row[key]) for row in points]
                ax.plot(xs, ys, "o", markersize=4)
                # Percentile intervals need not bracket the point estimate.
                # Draw each interval as its own segment; never use yerr or
                # alter/clip the reported interval.
                for row in points:
                    ci = row.get(ci_key)
                    if ci and row.get("coverage") is not None:
                        lo, hi = float(ci[0]), float(ci[1])
                        if np.isfinite(lo) and np.isfinite(hi):
                            ax.vlines(float(row["coverage"]), lo, hi, color="tab:blue", linewidth=0.9)
            else:
                ax.text(0.5, 0.5, "not available", ha="center", va="center", transform=ax.transAxes)
            ax.axvline(0.30, color="grey", linestyle="--", linewidth=0.8)
            ax.set_xlabel("V coverage")
            ax.set_ylabel("C (fold mean)")
            ax.set_title(f"{label} | {title}")
        fig.tight_layout()
        import io
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150)
        plt.close(fig)
        filename = f"R3_{_safe(dataset)}__{_safe(model)}__{group}.png"
        _write_bytes(out / filename, buffer.getvalue())
        written.append(filename)

        r4 = [row for row in usable
              if row.get("v_mode_ratio") is not None and row.get("c_full") is not None]
        if r4:
            fig, ax = plt.subplots(figsize=(5, 4))
            xs = [float(row["v_mode_ratio"]) for row in r4]
            ys = [float(row["c_full"]) for row in r4]
            ax.scatter(xs, ys, s=14)
            for row in r4:
                if float(row["v_mode_ratio"]) >= 0.95:
                    support = row.get("minority_support")
                    ax.annotate(f"minor={support}", (float(row["v_mode_ratio"]), float(row["c_full"])),
                                fontsize=6, xytext=(3, 3), textcoords="offset points")
            ax.axvline(0.95, color="grey", linestyle="--", linewidth=0.8)
            ax.set_xlabel("V mode ratio")
            ax.set_ylabel("Full-field C (fold mean)")
            ax.set_title(f"{label} | R4 concentration")
            fig.tight_layout()
            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=150)
            plt.close(fig)
            filename = f"R4_{_safe(dataset)}__{_safe(model)}__{group}.png"
            _write_bytes(out / filename, buffer.getvalue())
            written.append(filename)
    status = "complete" if written else "not_applicable"
    _write_json(out / "figure_status.json", {
        "status": status,
        "n_rows": len(rows),
        "n_groups": len(groups),
        "files": written,
        "grouping": "dataset/model/category(D/P vs M); full and R-only panels separated",
        "historical_lines": {"R3_coverage": 0.30, "R4_mode_ratio": 0.95},
        "not_available_views": sorted({row["field"] for row in rows if row.get("c_r_only") is None}),
    })
    return {"status": status, "files": written, "n_groups": len(groups)}


def write_summary_bundle(
    predictions: Sequence[Mapping[str, Any]],
    out: Path,
    *,
    expected_support: Mapping[str, Any] | None = None,
    expected_labels: Mapping[str, Any] | None = None,
    source: Mapping[str, Any] | None = None,
    stats_rows: Sequence[Mapping[str, Any]] | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize_predictions(predictions, stats_rows=stats_rows,
                                    n_bootstrap=n_bootstrap, seed=seed,
                                    expected_support=expected_support,
                                    expected_labels=expected_labels)
    if source is not None:
        summary["source"] = dict(source)
    summary["status_reason"] = "" if summary.get("status") == "complete" else "summary has missing estimable rows"
    _write_csv(out / "prediction_summary.csv", summary["rows"])
    figures = make_figures(summary["rows"], out)
    summary["figures"] = figures
    _write_json(out / "summary.json", summary)
    return summary


def _logsumexp(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return float("-inf")
    maximum = float(np.max(array))
    if not np.isfinite(maximum):
        return maximum
    return maximum + float(np.log(np.sum(np.exp(array - maximum))))


def _log1mexp_exp(exponent: float) -> float:
    """log(1-exp(-exp(exponent))), stable for very negative exponent.

    ``exp(exponent)`` can underflow for a legal risk like -1000; the true
    event mass is then still positive and its log is ``exponent``.
    """
    if not math.isfinite(exponent):
        return float(exponent) if exponent == float("-inf") else 0.0
    if exponent > 700.0:
        return 0.0
    x = -math.exp(exponent)
    if x == 0.0:
        # log(1-exp(-exp(t))) = t + O(exp(t)) for very negative t.
        return float(exponent)
    term = math.expm1(x)
    if term >= 0.0:
        return float("nan")
    return float(math.log(-term))


def _log_h0_increment(prev_log_h0: float, current_log_h0: float) -> float:
    """log(H0(current)-H0(prev)); -inf means a genuinely empty increment."""
    if math.isinf(current_log_h0) and current_log_h0 < 0.0:
        return float("-inf")
    if math.isinf(prev_log_h0) and prev_log_h0 < 0.0:
        return float(current_log_h0)
    if current_log_h0 <= prev_log_h0:
        return float("-inf")
    delta = math.expm1(prev_log_h0 - current_log_h0)
    if delta >= 0.0:
        return float("-inf")
    return float(current_log_h0 + math.log(-delta))


def cox_breslow_nll(
    train_times: Sequence[float],
    train_events: Sequence[bool],
    train_risk: Sequence[float],
    test_times: Sequence[float],
    test_events: Sequence[bool],
    test_risk: Sequence[float],
    *,
    edges: Sequence[float] | None = None,
    n_bins: int = 4,
) -> list[float]:
    """Patient NLL from Cox risk with a training-fold Breslow baseline.

    The baseline is converted to the *same frozen evaluation grid* used by the
    neural heads: for bin k, the event mass is ``S(k-1)-S(k)`` and the censored
    survival is ``S(k)``, where ``S(t)=exp(-H0(t)*exp(risk))``.  A test event
    is never assigned the jump of an earlier event time.  ``edges`` must be a
    frozen evaluation grid with finite nonterminal edges; the terminal edge may
    be ``inf`` or the current protocol's finite global max+eps.  If omitted,
    it is built from training times only.
    """
    t_train = np.asarray(train_times, dtype=float)
    e_train_raw = list(train_events)
    r_train = np.asarray(train_risk, dtype=float)
    t_test = np.asarray(test_times, dtype=float)
    e_test_raw = list(test_events)
    r_test = np.asarray(test_risk, dtype=float)
    if not (len(t_train) == len(e_train_raw) == len(r_train)):
        raise ValueError("training arrays must have equal lengths")
    if not (len(t_test) == len(e_test_raw) == len(r_test)):
        raise ValueError("test arrays must have equal lengths")
    if any(value not in (0, 1, False, True) for value in e_train_raw + e_test_raw):
        raise ValueError("events must be exactly 0/1")
    e_train = np.asarray(e_train_raw, dtype=bool)
    e_test = np.asarray(e_test_raw, dtype=bool)
    if not np.all(np.isfinite(t_train)) or not np.all(np.isfinite(r_train)):
        raise ValueError("training times/risks must be finite")
    if not np.all(np.isfinite(t_test)) or not np.all(np.isfinite(r_test)):
        raise ValueError("test times/risks must be finite")
    if edges is None:
        from field_graph.prediction import _time_grid
        edges = _time_grid(t_train, int(n_bins))
    edge_array = np.asarray(edges, dtype=float)
    if edge_array.ndim != 1 or edge_array.size < 2 or not np.all(np.isfinite(edge_array[:-1])):
        raise ValueError("edges must be a 1-D grid with finite nonterminal edges")
    if np.any(np.diff(edge_array) < 0):
        raise ValueError("edges must be nondecreasing")
    if not np.any(e_train):
        raise ValueError("no training events for Cox baseline")
    event_times = np.unique(t_train[e_train])
    log_steps = []
    for time in event_times:
        at_risk = t_train >= time
        log_denominator = _logsumexp(r_train[at_risk])
        events = float(np.sum((t_train == time) & e_train))
        if events <= 0.0 or not np.isfinite(log_denominator):
            log_steps.append(float("-inf"))
        else:
            log_steps.append(float(math.log(events) - log_denominator))
    finite_edges = edge_array[:-1]
    log_h0_at_edges = []
    for edge in finite_edges:
        # The neural scoring uses searchsorted(..., side='right'): an event at
        # exactly the edge belongs to the next bin.  Therefore the cumulative
        # baseline at a finite edge must use event_times < edge, not <=.
        eligible = np.where(event_times < edge)[0]
        log_h0_at_edges.append(
            _logsumexp(np.asarray(log_steps, dtype=float)[eligible])
            if eligible.size else float("-inf")
        )
    log_h0_by_edge = np.asarray(
        log_h0_at_edges + [_logsumexp(np.asarray(log_steps, dtype=float))],
        dtype=float,
    )

    def _log_survival(log_h0: float, risk: float) -> float:
        if math.isinf(log_h0) and log_h0 < 0.0:
            return 0.0
        exponent = log_h0 + float(risk)
        if math.isinf(exponent) and exponent < 0.0:
            return 0.0
        try:
            return -math.exp(exponent)
        except OverflowError:
            return float("-inf")

    bins = np.minimum(np.searchsorted(edge_array, t_test, side="right"), len(edge_array) - 1)
    nll = []
    for time, event, risk, bin_index in zip(t_test, e_test, r_test, bins):
        prev_log_h0 = (float(log_h0_by_edge[bin_index - 1])
                       if bin_index > 0 else float("-inf"))
        current_log_h0 = float(log_h0_by_edge[bin_index])
        if event:
            # Event mass = S(prev) * (1 - exp(-deltaH*exp(risk))).  Keep both
            # factors in log space: deltaH*exp(risk) can underflow even when
            # its log is a legal finite NLL (e.g. test risk=-1000).
            delta_log_h0 = _log_h0_increment(prev_log_h0, current_log_h0)
            log_s_prev = _log_survival(prev_log_h0, float(risk))
            log_term = (_log1mexp_exp(delta_log_h0 + float(risk))
                        if math.isfinite(delta_log_h0) else float("-inf"))
            if not (math.isfinite(delta_log_h0)
                    and math.isfinite(log_s_prev)
                    and math.isfinite(log_term)):
                # A genuinely empty event bin (deltaH=0) or an underflowed
                # mass is not estimable; never fabricate a finite value.
                nll.append(float("nan"))
            else:
                log_mass = log_s_prev + log_term
                nll.append(float(-log_mass) if math.isfinite(log_mass) else float("nan"))
        else:
            log_s_cur = _log_survival(current_log_h0, float(risk))
            nll.append(float(-log_s_cur) if math.isfinite(log_s_cur) else float("nan"))
    return nll


__all__ = ["DEFAULT_BOOTSTRAP", "DEFAULT_SEED", "cox_breslow_nll", "make_figures",
           "summarize_predictions", "write_summary_bundle"]
