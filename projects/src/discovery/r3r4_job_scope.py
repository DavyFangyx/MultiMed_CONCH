"""Job-scope identity checks for R3/R4 prediction summaries.

A prediction is not accepted merely because a row has the same field name.  The
dry-run task table supplies the expected dataset/field/model/view/fold scope,
bank/encoding identity, patient/split/label/checkpoint hashes and protocol; the
prediction export must carry the same identity.  Missing or conflicting tasks
remain explicit missing/invalid entries instead of being inferred from the
predictions that happen to exist.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

REQUIRED_TASK_IDENTITY = (
    "dataset", "field", "model", "view", "encoding", "pool",
    "patients_sha256", "banks", "protocol", "split_sha256",
    "label_sha256", "folds", "checkpoint_rule",
)
REQUIRED_PREDICTION_IDENTITY = (
    "task_id", "dataset", "field", "model", "view", "fold",
    "patients_sha256", "bank_index_sha256", "split_sha256",
    "label_sha256", "checkpoint_sha256", "protocol",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def task_fingerprint(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()[:16]


def _sha_ids(values: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted({str(value) for value in values})).encode("utf-8")).hexdigest()


def build_task_identity(
    *, dataset: str, field: str, model: str, view: str, encoding: str,
    pool: str, split_file: str | Path, label_file: str | Path,
    bank_root: str | Path, folds: Sequence[int] = (0, 1, 2, 3, 4),
    epochs: int = 12, seed: int = 0, split_files: Mapping[int, str | Path] | None = None,
) -> tuple[dict[str, Any], str, dict[int, list[str]]]:
    """Build a pre-training task identity from real per-fold split files.

    A single ``split_file`` is accepted only for a one-fold subrange.  For
    multi-fold plans, pass ``split_files={fold: path}`` or use files named
    ``splits_<fold>.csv`` next to ``split_file``; the same file is never copied
    across fold identities.
    """
    label_path = Path(label_file)
    bank = Path(bank_root)
    if not label_path.is_file() or not (bank / "field_index.json").is_file():
        raise FileNotFoundError("label/bank inputs missing")
    fold_specs = []
    test_ids: set[str] = set()
    split_hashes = []
    for fold in folds:
        if split_files is not None:
            if int(fold) not in split_files:
                raise ValueError(f"missing split file for fold {fold}")
            split_path = Path(split_files[int(fold)])
        else:
            candidate = Path(split_file).parent / f"splits_{int(fold)}.csv"
            split_path = candidate if candidate.is_file() else Path(split_file)
            if len(folds) > 1 and not candidate.is_file():
                raise ValueError(f"multi-fold identity requires distinct split files; missing {candidate}")
        if not split_path.is_file():
            raise FileNotFoundError(f"split file missing: {split_path}")
        frame = list(csv.DictReader(split_path.open("r", encoding="utf-8-sig", newline="")))
        train = [str(row["train"]).strip() for row in frame if str(row.get("train", "")).strip()]
        test = [str(row["test"]).strip() for row in frame if str(row.get("test", "")).strip()]
        if not train or not test:
            raise ValueError(f"split fold {fold} lacks train/test")
        if set(train) & set(test):
            raise ValueError(f"split fold {fold} has overlapping train/test")
        if len(set(train)) != len(train) or len(set(test)) != len(test):
            raise ValueError(f"split fold {fold} has duplicate patient IDs")
        fold_specs.append({
            "fold": int(fold), "train_ids": train, "test_ids": test,
            "train_sha256": _sha_ids(train), "test_sha256": _sha_ids(test),
            "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        })
        test_ids.update(test)
        split_hashes.append(hashlib.sha256(split_path.read_bytes()).hexdigest())
    index_sha = hashlib.sha256((bank / "field_index.json").read_bytes()).hexdigest()
    banks = [{"fold": int(fold), "path": str(bank), "field_index_sha256": index_sha}
             for fold in folds]
    identity = {
        "dataset": dataset, "field": field, "model": model, "view": view,
        "encoding": encoding, "pool": pool, "fields": [field],
        "patients_sha256": _sha_ids(test_ids), "folds": fold_specs,
        "banks": banks, "split_sha256": hashlib.sha256("\n".join(split_hashes).encode()).hexdigest(),
        "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
        "protocol": f"5foldcv/seed{int(seed)}/landmark_0/epochs{int(epochs)}",
        "checkpoint_rule": f"fixed_final_epoch_{int(epochs)}",
    }
    return identity, task_fingerprint(identity), {int(spec["fold"]): spec["test_ids"] for spec in fold_specs}


def load_tasks(plan_path: str | Path) -> list[dict[str, Any]]:
    path = Path(plan_path)
    if not path.is_file():
        raise FileNotFoundError(f"job plan missing: {path}")
    tasks = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            try:
                identity = json.loads(raw["task_identity"])
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid task_identity at task row: {raw!r}") from exc
            missing = [key for key in REQUIRED_TASK_IDENTITY if not identity.get(key)]
            if missing:
                raise ValueError(f"task identity missing {missing}: {raw.get('task_id')}")
            expected_id = task_fingerprint(identity)
            if str(raw.get("task_id")) != expected_id:
                raise ValueError(f"task_id does not match task identity: {raw.get('task_id')} != {expected_id}")
            tasks.append({
                "task_id": expected_id,
                "identity": identity,
                "status": str(raw.get("status", "")),
                "dataset": str(identity["dataset"]),
                "field": str(identity["field"]),
                "model": str(identity["model"]),
                "view": str(identity["view"]),
                "encoding": str(identity["encoding"]),
                "n_folds": int(raw.get("n_folds", 5)),
            })
    if not tasks:
        raise ValueError("job plan contains no tasks")
    return tasks


def _normalise_support(expected_support: Mapping[str, Any], dataset: str) -> tuple[Mapping[str, Any], list[str] | None]:
    value = expected_support.get(dataset)
    if not isinstance(value, Mapping):
        raise ValueError(f"{dataset}: expected support missing")
    if "folds" in value:
        return value["folds"], [str(field) for field in value.get("fields", [])] if value.get("fields") is not None else None
    return value, None


def _prediction_identity(row: Mapping[str, Any]) -> Mapping[str, Any]:
    identity = row.get("prediction_identity")
    if not isinstance(identity, Mapping):
        raise ValueError("prediction lacks prediction_identity")
    return identity


def verify_job_scope(
    predictions: Sequence[Mapping[str, Any]],
    *,
    plan_path: str | Path,
    expected_support: Mapping[str, Any],
    expected_labels: Mapping[str, Any],
    receipts: Mapping[str, Mapping[str, Any]] | None = None,
    scoring_receipts: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Verify a plan's ready tasks against exported prediction identities.

    ``not_estimable`` plan rows are allowed without predictions.  Any other
    plan row (ready/pending/invalid) is an expected trainable/execution item;
    a missing prediction or incomplete identity prevents scope verification.
    """
    tasks = load_tasks(plan_path)
    task_by_id = {task["task_id"]: task for task in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("job plan contains duplicate task_id")
    predictions_by_task: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in predictions:
        identity = _prediction_identity(row)
        if int(row.get("fold", -1)) != int(identity.get("fold", -2)):
            raise ValueError("outer prediction fold differs from prediction_identity fold")
        for key in ("dataset", "field", "model", "view"):
            if str(row.get(key, "")) != str(identity.get(key, "")):
                raise ValueError(f"outer prediction {key} differs from prediction_identity")
        missing = [key for key in REQUIRED_PREDICTION_IDENTITY if identity.get(key) in (None, "")]
        if missing:
            raise ValueError(f"prediction identity missing {missing}")
        task_id = str(identity["task_id"])
        if task_id not in task_by_id:
            raise ValueError(f"prediction task_id absent from plan: {task_id}")
        task = task_by_id[task_id]
        if task["status"] == "not_estimable":
            raise ValueError(f"prediction provided for not_estimable task {task_id}")
        if str(identity["dataset"]) != task["dataset"] or str(identity["field"]) != task["field"]:
            raise ValueError(f"prediction identity dataset/field conflict: {task_id}")
        if str(identity["model"]) != task["model"] or str(identity["view"]) != task["view"]:
            raise ValueError(f"prediction identity model/view conflict: {task_id}")
        if str(identity["protocol"]) != task["identity"]["protocol"]:
            raise ValueError(f"prediction protocol conflict: {task_id}")
        fold_for_task = int(identity["fold"])
        fold_spec_for_task = next(
            (item for item in task["identity"].get("folds", [])
             if int(item.get("fold", -1)) == fold_for_task), None)
        if fold_spec_for_task is None:
            raise ValueError(f"prediction fold absent from task folds: {task_id}")
        for key in ("patients_sha256", "split_sha256", "label_sha256"):
            if key == "patients_sha256":
                expected_value = fold_spec_for_task.get("test_sha256")
            elif key == "split_sha256":
                expected_value = fold_spec_for_task.get("split_sha256")
            else:
                expected_value = task["identity"][key]
            if str(identity[key]) != str(expected_value):
                raise ValueError(f"prediction {key} conflict: {task_id}")
        if not str(identity.get("checkpoint_sha256") or ""):
            raise ValueError(f"prediction checkpoint credential missing: {task_id}")
        labels = expected_labels.get(str(identity["dataset"]))
        if not isinstance(labels, Mapping):
            raise ValueError("expected labels missing for prediction dataset")
        for patient in row.get("patients", []):
            pid = str(patient.get("patient_id", ""))
            if pid not in labels:
                raise ValueError(f"expected labels lack predicted patient {pid}")
            label = labels[pid]
            event = label.get("event")
            if event not in (0, 1, False, True):
                raise ValueError(f"expected label event is not 0/1 for {pid}")
            if abs(float(label["time"]) - float(patient["time"])) > 1e-5 \
                    or int(event) != int(patient["event"]):
                raise ValueError(f"predicted outcome differs from expected label for {pid}")
        if receipts is not None:
            task_receipts = receipts.get(task_id)
            if not isinstance(task_receipts, Mapping):
                raise ValueError(f"receipt missing for task {task_id}")
            receipt = task_receipts.get(str(identity["fold"]), task_receipts.get(int(identity["fold"])))
            if not isinstance(receipt, Mapping):
                raise ValueError(f"receipt missing for task {task_id} fold {identity['fold']}")
            if str(receipt.get("task_id")) != task_id:
                raise ValueError(f"receipt task_id conflict: {task_id}")
            if int(receipt.get("fold", -1)) != int(identity["fold"]):
                raise ValueError(f"receipt fold conflict: {task_id}")
            if str(receipt.get("checkpoint_sha256")) != str(identity["checkpoint_sha256"]):
                raise ValueError(f"receipt checkpoint conflict: {task_id}")
            original = validate_receipt_artifacts(task, receipt)
            for patient in row.get("patients", []):
                pid = str(patient.get("patient_id", ""))
                if pid not in original:
                    raise ValueError(f"prediction patient absent from original pkl: {pid}")
                source = original[pid]
                source_event = int(1 - float(source["censorship"]))
                if abs(float(patient["time"]) - float(source["time"])) > 1e-5 \
                        or int(patient["event"]) != source_event \
                        or abs(float(patient["risk"]) - float(source["risk"])) > 1e-6:
                    raise ValueError(f"prediction values differ from verified original pkl: {pid}")
                if patient.get("nll") is not None or patient.get("baseline_nll") is not None:
                    if scoring_receipts is None:
                        raise ValueError(f"unverified NLL values supplied for {pid}")
                    artifact = scoring_receipts.get(task_id, {}).get(str(identity["fold"]))
                    if not isinstance(artifact, Mapping):
                        raise ValueError(f"scoring artifact missing for {task_id} fold {identity['fold']}")
                    validate_scoring_artifact(task, receipt, artifact)
                    score = artifact["scores"][pid]
                    if patient.get("nll") is None or patient.get("baseline_nll") is None:
                        raise ValueError(f"incomplete NLL values supplied for {pid}")
                    if abs(float(patient["nll"]) - float(score["nll"])) > 1e-8 \
                            or abs(float(patient["baseline_nll"]) - float(score["baseline_nll"])) > 1e-8:
                        raise ValueError(f"supplied NLL differs from verified scoring artifact for {pid}")
        fold = int(identity["fold"])
        task_banks = {int(item["fold"]): str(item.get("field_index_sha256", ""))
                      for item in task["identity"]["banks"]}
        if fold not in task_banks:
            raise ValueError(f"prediction fold absent from task bank identity: {task_id}")
        pred_bank = identity["bank_index_sha256"]
        pred_banks = [str(pred_bank)] if isinstance(pred_bank, str) else [str(x) for x in pred_bank]
        if task_banks[fold] not in pred_banks:
            raise ValueError(f"prediction bank identity conflict: {task_id}")
        if fold in predictions_by_task.setdefault(task_id, {}):
            raise ValueError(f"duplicate prediction for {task_id} fold {fold}")
        predictions_by_task[task_id][fold] = row

    ready = [task for task in tasks if task["status"] == "ready"]
    not_estimable = [task for task in tasks if task["status"] == "not_estimable"]
    missing = [task["task_id"] for task in tasks if task["status"] not in {"ready", "not_estimable"}]
    if receipts is None:
        missing.extend(task["task_id"] for task in ready)
    for task in ready:
        folds, fields = _normalise_support(expected_support, task["dataset"])
        if fields is not None and task["field"] not in fields:
            raise ValueError(f"plan field absent from expected support: {task['field']}")
        expected_folds = {int(key) for key in folds}
        if task["n_folds"] != len(expected_folds):
            raise ValueError(f"plan n_folds disagrees with expected support: {task['task_id']}")
        if task["identity"]["patients_sha256"] != _sha_ids(
            [pid for ids in folds.values() for pid in ids]
        ):
            raise ValueError(f"plan patients_sha256 disagrees with expected support: {task['task_id']}")
        if task["task_id"] not in predictions_by_task:
            missing.append(task["task_id"])
            continue
        present = set(predictions_by_task[task["task_id"]])
        if present != expected_folds:
            missing.append(task["task_id"])
    if missing:
        return {
            "job_scope_verified": False,
            "status": "partial",
            "reason": "missing or non-ready plan tasks",
            "missing_tasks": sorted(set(missing)),
            "ready_tasks": len(ready),
            "not_estimable_tasks": len(not_estimable),
            "predicted_tasks": len(predictions_by_task),
        }
    return {
        "job_scope_verified": bool(ready),
        "status": "complete" if ready else "partial",
        "reason": "" if ready else "no trainable plan tasks",
        "missing_tasks": [],
        "ready_tasks": len(ready),
        "not_estimable_tasks": len(not_estimable),
        "predicted_tasks": len(predictions_by_task),
    }


def validate_scoring_artifact(task: Mapping[str, Any], receipt: Mapping[str, Any],
                              artifact: Mapping[str, Any]) -> None:
    """Validate by recomputing from actual run inputs via the shared scorer."""
    from discovery.r3r4_scoring import validate_scoring_artifact as _validate
    _validate(task, receipt, artifact, run_dir=receipt.get("run_dir"))


def validate_receipt_artifacts(task: Mapping[str, Any], receipt: Mapping[str, Any], *,
                                   run_dir: str | Path | None = None) -> dict[str, Any]:
    """Validate a receipt against the actual run files and return original pkl rows."""
    import pickle
    required = ("task_id", "fold", "checkpoint_path", "checkpoint_sha256",
                "bank_index_path", "bank_index_sha256", "field_resolution_path",
                "field_resolution_sha256", "split_path", "split_sha256",
                "label_path", "label_sha256", "predictions_path", "predictions_sha256",
                "patients_sha256", "checkpoint_rule")
    missing = [key for key in required if receipt.get(key) in (None, "")]
    if missing:
        raise ValueError(f"receipt lacks actual artifact fields: {missing}")
    if str(receipt.get("task_id")) != str(task["task_id"]):
        raise ValueError("receipt task_id differs from plan")
    if receipt.get("task_identity") != task["identity"]:
        raise ValueError("receipt identity differs from plan")
    fold = int(receipt["fold"])
    fold_spec = next((item for item in task["identity"].get("folds", []) if int(item["fold"]) == fold), None)
    if fold_spec is None:
        raise ValueError("receipt fold absent from plan")
    root = Path(run_dir) if run_dir is not None else Path(receipt.get("run_dir", ""))
    root = root.resolve()
    for path_key, hash_key in (("field_resolution_path", "field_resolution_sha256"),
                               ("checkpoint_path", "checkpoint_sha256"),
                               ("bank_index_path", "bank_index_sha256"),
                               ("split_path", "split_sha256"),
                               ("label_path", "label_sha256"),
                               ("predictions_path", "predictions_sha256")):
        path = Path(receipt[path_key]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"receipt artifact missing: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != str(receipt[hash_key]):
            raise ValueError(f"receipt artifact changed: {path_key}")
        if path_key in {"field_resolution_path", "checkpoint_path", "predictions_path"}:
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"receipt {path_key} is outside run dir") from exc
    resolution = json.loads(Path(receipt["field_resolution_path"]).read_text(encoding="utf-8"))
    if [str(field) for field in resolution.get("fields", [])] != [str(task["identity"]["field"])]:
        raise ValueError("field_resolution fields differ from plan")
    task_bank = next((item for item in task["identity"]["banks"] if int(item["fold"]) == fold), None)
    if task_bank is None or receipt["bank_index_sha256"] != task_bank["field_index_sha256"]:
        raise ValueError("receipt bank differs from plan fold")
    if receipt["split_sha256"] != fold_spec.get("split_sha256"):
        raise ValueError("receipt split differs from plan fold")
    if receipt["label_sha256"] != task["identity"]["label_sha256"]:
        raise ValueError("receipt label differs from plan")
    if str(receipt.get("checkpoint_rule")) != str(task["identity"]["checkpoint_rule"]):
        raise ValueError("receipt checkpoint rule differs from plan")
    if str(task["identity"]["checkpoint_rule"]).startswith("fixed_final_epoch") and not receipt.get("fixed_final_epoch"):
        raise ValueError("receipt is not fixed-final-epoch")
    with Path(receipt["predictions_path"]).open("rb") as handle:
        original = pickle.load(handle)
    if not isinstance(original, dict) or not original:
        raise ValueError("original prediction pkl is empty")
    if _sha_ids([str(pid) for pid in original]) != str(fold_spec.get("test_sha256")):
        raise ValueError("original pkl patients differ from plan fold test support")
    return original


def write_run_receipt(
    *,
    task_id: str,
    plan_path: str | Path,
    run_dir: str | Path,
    field_resolution_path: str | Path,
    split_file: str | Path,
    label_file: str | Path,
    checkpoint_path: str | Path,
    predictions_path: str | Path,
    bank_dir: str | Path | None = None,
    dataset: str,
    model: str,
    view: str,
    epochs: int,
    seed: int,
    fixed_final_epoch: bool = False,
    fold: int = 0,
) -> dict[str, Any]:
    """Write a post-run credential from actual training artifacts.

    The task identity remains the pre-run plan identity (no checkpoint hash);
    this receipt adds the actual field/model/config and checkpoint/prediction
    hashes.  It is written by the training entry, never synthesized by the
    exporter from claimed CLI labels.
    """
    tasks = load_tasks(plan_path)
    matches = [task for task in tasks if task["task_id"] == str(task_id)]
    if len(matches) != 1:
        raise ValueError(f"task_id absent/ambiguous in plan: {task_id}")
    task = matches[0]
    fold_specs = {int(item["fold"]): item for item in task["identity"].get("folds", [])}
    if int(fold) not in fold_specs:
        raise ValueError(f"receipt fold {fold} absent from plan")
    fold_spec = fold_specs[int(fold)]
    if str(task["identity"]["dataset"]).lower().replace("_", "-") != str(dataset).lower().replace("_", "-"):
        raise ValueError("receipt dataset disagrees with plan")
    if task["identity"]["model"] != model or task["identity"]["view"] != view:
        raise ValueError("receipt model/view disagrees with plan")
    field_resolution = json.loads(Path(field_resolution_path).read_text(encoding="utf-8"))
    actual_fields = [str(field) for field in field_resolution.get("fields", [])]
    if actual_fields != [str(task["identity"]["field"])]:
        raise ValueError(f"field_resolution fields disagree with task: {actual_fields}")
    protocol_epochs = int(task["identity"]["protocol"].rsplit("epochs", 1)[-1])
    if int(epochs) != protocol_epochs:
        raise ValueError("receipt epochs disagree with pre-run protocol")
    protocol_parts = str(task["identity"]["protocol"]).split("/")
    if len(protocol_parts) > 1 and protocol_parts[0].startswith("5") and protocol_parts[1].startswith("seed"):
        expected_seed = int(protocol_parts[1].replace("seed", ""))
        if int(seed) != expected_seed:
            raise ValueError("receipt seed disagrees with pre-run protocol")
    split_path = Path(split_file)
    label_path = Path(label_file)
    if bank_dir is None:
        bank_dir = next((item["path"] for item in task["identity"]["banks"]
                         if int(item.get("fold", -1)) == int(fold)), task["identity"]["banks"][0]["path"])
    index_path = Path(str(bank_dir))
    if index_path.name == "pt":
        index_path = index_path.parent.parent
    index_path = index_path / "field_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"bank index missing: {index_path}")
    with Path(predictions_path).open("rb") as handle:
        import pickle
        predictions = pickle.load(handle)
    patients = sorted(str(pid) for pid in predictions)
    expected_fold_patients = str(fold_spec.get("test_sha256") or "")
    if expected_fold_patients and _sha_ids(patients) != expected_fold_patients:
        raise ValueError("actual prediction patients disagree with plan fold test support")
    receipt = {
        "task_id": str(task_id),
        "task_identity": task["identity"],
        "identity_sha256": task_fingerprint(task["identity"]),
        "fold": int(fold),
        "dataset": dataset,
        "field": str(task["identity"]["field"]),
        "model": model,
        "view": view,
        "encoding": str(task["identity"]["encoding"]),
        "epochs": int(epochs),
        "seed": int(seed),
        "last_epoch_index": int(epochs) - 1,
        "checkpoint_rule": str(task["identity"]["checkpoint_rule"]),
        "fixed_final_epoch": bool(fixed_final_epoch),
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
        "field_resolution_path": str(Path(field_resolution_path).resolve()),
        "field_resolution_sha256": hashlib.sha256(Path(field_resolution_path).read_bytes()).hexdigest(),
        "bank_index_path": str(index_path.resolve()),
        "bank_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "split_path": str(split_path.resolve()),
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "label_path": str(label_path.resolve()),
        "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
        "patients_sha256": _sha_ids(patients),
        "patients": patients,
        "predictions_path": str(Path(predictions_path).resolve()),
        "predictions_sha256": hashlib.sha256(Path(predictions_path).read_bytes()).hexdigest(),
        "run_dir": str(run_dir),
    }
    if str(task["identity"]["checkpoint_rule"]).startswith("fixed_final_epoch") and not fixed_final_epoch:
        raise ValueError("actual run did not use fixed_final_epoch as planned")
    # The actual field resolution and bank must agree with the pre-run plan.
    expected_split = str(fold_spec.get("split_sha256") or task["identity"]["split_sha256"])
    if receipt["split_sha256"] != expected_split:
        raise ValueError("actual split disagrees with pre-run plan")
    if receipt["label_sha256"] != task["identity"]["label_sha256"]:
        raise ValueError("actual label disagrees with pre-run plan")
    if receipt["bank_index_sha256"] != str(fold_spec.get("bank_index_sha256") or
                                             next((item["field_index_sha256"] for item in task["identity"]["banks"]
                                                   if int(item.get("fold", -1)) == int(fold)), "")):
        raise ValueError("actual bank disagrees with pre-run plan")
    path = Path(run_dir) / "r3r4_receipt.json"
    text = json.dumps(receipt, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"refusing to overwrite different receipt: {path}")
    path.write_text(text, encoding="utf-8")
    return receipt


__all__ = ["REQUIRED_PREDICTION_IDENTITY", "REQUIRED_TASK_IDENTITY", "build_task_identity",
           "load_tasks", "task_fingerprint", "verify_job_scope", "write_run_receipt"]
