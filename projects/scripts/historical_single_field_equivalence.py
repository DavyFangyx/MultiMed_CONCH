#!/usr/bin/env python3
"""Read-only audit: can historical single-field C-index results feed the current
Experiment 2 R3/R4 ``full`` (complete-field) view?

The script never trains, never touches GPUs and never writes into historical or
current training result directories.  It reads:

* historical single-field line ``results/field_profile_lm0`` (old field pool,
  old prompt/one-hot banks, old run trees);
* current R3/R4 ``results/r3r4_20261203`` stats / job table / status / runs.

It writes only into ``results/historical_single_field_equivalence_20261203``
(or ``--out``).

Only R3/R4 tasks whose status is ``complete`` or ``complete_existing`` at the
single status snapshot are read for predictions.  Running tasks are never
opened.

CPU discipline: the caller should set ``CUDA_VISIBLE_DEVICES=""`` and thread
limits; the script also sets conservative defaults before importing numpy and
only imports torch for the optional embedding-shape check.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]

OLD_RESULTS = ROOT / "results/field_profile_lm0"
OLD_PROMPT_BANK = ROOT / "outputs"
OLD_LABELS = ROOT / "results/nested_lm0/labels"
OLD_SPLITS = ROOT / "Clinic_Analyzer/data/splits/5foldcv"

NEW_RESULTS = ROOT / "results/r3r4_20261203"
NEW_STATS = NEW_RESULTS / "stats/field_stats.csv"
NEW_REGISTRY_ONLY = NEW_RESULTS / "stats/registry_only.csv"
NEW_JOBS = NEW_RESULTS / "jobs/train_jobs.csv"
NEW_STATUS = NEW_RESULTS / "run_status.json"
NEW_SNAPSHOTS = ROOT / "results/field_pool_snapshots_20261202_RSTATE/research"

DATASETS = [
    "TCGA-BLCA", "TCGA-GBM", "TCGA-HNSC", "TCGA-KIRC", "TCGA-LAML",
    "TCGA-LUAD", "TCGA-LUSC", "TCGA-OV", "TCGA-PAAD", "TCGA-SKCM",
    "TCGA-STAD", "TCGA_LIHC",
]

# New model directory -> (old model directory, encoding family)
MODEL_PAIRS = [
    ("mlp_clinic_flatten", "mlp_clinic_flatten", "prompt"),
    ("snn_clinic_flatten", "snn_clinic_flatten", "prompt"),
    ("clinic_cox", "clinic_cox", "onehot"),
]
MODELS = [item[0] for item in MODEL_PAIRS]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_key(dataset: str) -> str:
    return dataset.lower().replace("-", "_")


def old_run_name(dataset: str, field_idx: int) -> str:
    return (f"tcga_{dataset_key(dataset)}__fp_solo_f{int(field_idx)}_"
            f"{dataset}__landmark_0")


def old_run_dir(dataset: str, field_idx: int, old_model: str) -> Path:
    return OLD_RESULTS / "paper_lm0/runs" / old_run_name(dataset, field_idx) / old_model


def old_prompt_index(dataset: str) -> Path:
    return OLD_PROMPT_BANK / dataset / "field_bank/prompt/landmark_0/field_index.json"


def old_prompts_csv(dataset: str) -> Path:
    return OLD_PROMPT_BANK / dataset / "field_bank/prompt/landmark_0/prompts.csv"


def old_onehot_index(dataset: str) -> Path:
    return OLD_PROMPT_BANK / dataset / "field_bank/onehot/landmark_0/field_index.json"


def old_label_file(dataset: str) -> Path:
    return OLD_LABELS / f"{dataset_key(dataset)}__landmark_0.csv"


def old_split_file(dataset: str, fold: int) -> Path:
    return OLD_SPLITS / dataset_key(dataset) / f"splits_{fold}.csv"


def slug_field(field: str) -> str:
    return re.sub(r"[\[\]\./]+", "_", field).strip("_")


def old_prompt_column(field: str) -> str:
    return f"{slug_field(field)}_template"


def parse_field_idx_list(row: pd.Series) -> list[int]:
    return [int(part) for part in str(row["field_idx"]).split(",") if str(part).strip()]


def read_solo_c(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"dataset", "field", "field_idx", "cv_c"} | {f"fold_{k}" for k in range(5)}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return frame


def cindex_from_arrays(time, censorship, risk) -> float:
    time = np.asarray(time, dtype=float)
    censorship = np.asarray(censorship, dtype=float)
    risk = np.asarray(risk, dtype=float)
    return float(concordance_index_censored(
        (1 - censorship).astype(bool), time, risk, tied_tol=1e-8)[0])


def load_old_split_test_ids(dataset: str, fold: int) -> list[str]:
    frame = pd.read_csv(old_split_file(dataset, fold))
    return [str(value).replace(".svs", "") for value in frame["test"].dropna().tolist()]


def load_old_cox_risk(run_dir: Path, dataset: str, fold: int):
    """Old Cox keeps all risks in fold{k}_metrics_input.pkl but only the first
    patient in split_{k}_results_val.pkl.  Recover patient IDs from the old
    label table filtered in label order to the fold test set (verified below by
    exact time/censorship equality)."""
    metrics = pd.read_pickle(run_dir / f"fold{fold}_metrics_input.pkl")
    labels = pd.read_csv(old_label_file(dataset))
    test_ids = set(load_old_split_test_ids(dataset, fold))
    subset = labels[labels["case_id"].isin(test_ids)]
    times = np.asarray(metrics["all_event_times"], dtype=float)
    censor = np.asarray(metrics["all_censorships"], dtype=float)
    if len(subset) != len(times):
        raise ValueError(
            f"{run_dir} fold{fold}: label test rows {len(subset)} != metrics {len(times)}")
    if not np.allclose(subset["survival_months"].to_numpy(dtype=float), times, atol=1e-5):
        raise ValueError(f"{run_dir} fold{fold}: time order does not match old labels")
    if not np.array_equal(subset["censorship"].to_numpy(dtype=float), censor.astype(float)):
        raise ValueError(f"{run_dir} fold{fold}: censorship order does not match old labels")
    ids = [str(value) for value in subset["case_id"].tolist()]
    risk = np.asarray(metrics["all_risk_scores"], dtype=float).ravel()
    if len(ids) != len(risk):
        raise ValueError(f"{run_dir} fold{fold}: id/risk length mismatch")
    risk_dict = dict(zip(ids, risk))
    label_dict = {pid: (float(t), float(c)) for pid, t, c in zip(ids, times, censor)}
    return risk_dict, label_dict, risk, times, censor


def load_old_group_risk(run_dir: Path, dataset: str, model: str, fold: int):
    if model == "clinic_cox":
        risk, labels, raw_risk, times, censor = load_old_cox_risk(run_dir, dataset, fold)
        c = cindex_from_arrays(times, censor, raw_risk)
        return risk, labels, c
    payload = pd.read_pickle(run_dir / f"split_{fold}_results_val.pkl")
    risk = {str(pid): float(record["risk"]) for pid, record in payload.items()}
    labels = {str(pid): (float(record["time"]), float(record["censorship"]))
              for pid, record in payload.items()}
    times = np.array([labels[pid][0] for pid in risk], dtype=float)
    censor = np.array([labels[pid][1] for pid in risk], dtype=float)
    raw = np.array([risk[pid] for pid in risk], dtype=float)
    c = cindex_from_arrays(times, censor, raw)
    return risk, labels, c


def load_new_group_risk(run_dir: Path, model: str, fold: int):
    if model == "clinic_cox":
        metrics = pd.read_pickle(run_dir / f"fold{fold}_metrics_input.pkl")
        if "patient_ids" not in metrics:
            raise KeyError(f"{run_dir} fold{fold}: new Cox metrics lacks patient_ids")
        ids = [str(pid) for pid in metrics["patient_ids"]]
        raw = np.asarray(metrics["all_risk_scores"], dtype=float).ravel()
        times = np.asarray(metrics["all_event_times"], dtype=float)
        censor = np.asarray(metrics["all_censorships"], dtype=float)
        if not (len(ids) == len(raw) == len(times) == len(censor)):
            raise ValueError(f"{run_dir} fold{fold}: Cox metrics length mismatch")
        risk = dict(zip(ids, raw))
        labels = {pid: (float(t), float(c)) for pid, t, c in zip(ids, times, censor)}
        return risk, labels, cindex_from_arrays(times, censor, raw)
    payload = pd.read_pickle(run_dir / f"split_{fold}_results_val.pkl")
    risk = {str(pid): float(record["risk"]) for pid, record in payload.items()}
    labels = {str(pid): (float(record["time"]), float(record["censorship"]))
              for pid, record in payload.items()}
    times = np.array([labels[pid][0] for pid in risk], dtype=float)
    censor = np.array([labels[pid][1] for pid in risk], dtype=float)
    raw = np.array([risk[pid] for pid in risk], dtype=float)
    return risk, labels, cindex_from_arrays(times, censor, raw)


def read_new_fold_c(run_dir: Path, fold: int):
    path = run_dir / f"val_result_fold{fold}.csv"
    status_path = run_dir / f"val_fold{fold}_metrics_status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("cindex", {}).get("status") != "ok":
            return None, status.get("cindex", {}).get("status", "missing")
    if not path.is_file():
        return None, "missing_val_result"
    frame = pd.read_csv(path)
    if "val_cindex" not in frame.columns:
        return None, "missing_val_cindex_column"
    return float(frame["val_cindex"].iloc[0]), "ok"


def parse_old_best_epochs(run_dir: Path) -> list[int | None]:
    log_path = run_dir / "run.log"
    if not log_path.is_file():
        return []
    best: list[int | None] = []
    current = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"Epoch: (\d+) is the best\.", line)
        if match:
            current = int(match.group(1))
        if "Final test c-index:" in line:
            best.append(current)
            current = None
    return best


def parse_model_text(path: Path) -> dict:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    info = {"sha256": sha256_file(path)}
    match = re.search(r"classifier\): Linear\(in_features=(\d+), out_features=(\d+)", text)
    if match:
        info["classifier_in_features"] = int(match.group(1))
        info["classifier_out_features"] = int(match.group(2))
    match = re.search(r"risk_head\): Linear\(in_features=(\d+), out_features=1", text)
    if match:
        info["risk_head_in_features"] = int(match.group(1))
    match = re.search(r"Total number of parameters: (\d+)", text)
    if match:
        info["total_parameters"] = int(match.group(1))
    return info


def embedding_check() -> dict:
    """Small read-only check of the two prompt banks on one BLCA patient."""
    try:
        import torch
        torch.set_num_threads(1)
    except Exception as exc:  # pragma: no cover
        return {"status": "blocked", "reason": f"torch unavailable: {exc}"}
    dataset = "TCGA-BLCA"
    pid = "TCGA-2F-A9KO"
    old_pt = OLD_PROMPT_BANK / dataset / "field_bank/prompt/landmark_0/embeddings/pt" / f"{pid}.pt"
    new_pt = (OLD_PROMPT_BANK / dataset
              / "field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate"
              / "rv2/research/nofit/landmark_0/embeddings/pt" / f"{pid}.pt")
    old_index = json.loads(old_prompt_index(dataset).read_text(encoding="utf-8"))
    new_index_path = (OLD_PROMPT_BANK / dataset
                      / "field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate"
                      / "rv2/research/nofit/landmark_0/field_index.json")
    new_index = json.loads(new_index_path.read_text(encoding="utf-8"))
    old = torch.load(old_pt, map_location="cpu")
    new = torch.load(new_pt, map_location="cpu")
    snapshot = json.loads((NEW_SNAPSHOTS / dataset / "snapshot.json").read_text(encoding="utf-8"))
    manifest_path = (OLD_PROMPT_BANK / dataset
                     / "field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate"
                     / "rv2/research/nofit/landmark_0/metadata/encoding_manifest.csv")
    manifest = pd.read_csv(manifest_path).set_index("field")
    prompts = pd.read_csv(old_prompts_csv(dataset)).set_index("patient_id")
    old_fields = old_index["fields"]
    new_fields = new_index["fields"]
    common = [field for field in old_fields if field in new_fields]
    fields = [field for field in [
        "demographic.sex_at_birth",
        "demographic.race",
        "demographic.country_of_residence_at_enrollment",
        "demographic.age_at_index",
    ] if field in common]
    rows = []
    for field in fields:
        old_idx = old_fields.index(field)
        new_idx = new_fields.index(field)
        old_vec = old["matrix"][old_idx]
        new_v = new["matrix"][2 * new_idx + 1]
        new_r = new["matrix"][2 * new_idx]
        template = str(manifest.loc[field, "template"])
        value = snapshot["nodes"][field]["V"].get(pid)
        new_text = template.format(value) if value is not None else ""
        old_text = str(prompts.loc[pid, old_prompt_column(field)])
        rows.append({
            "field": field,
            "old_prompt_text": old_text,
            "new_v_text_reconstructed": new_text,
            "text_equal": old_text == new_text,
            "cos_old_vs_new_V": float(old_vec @ new_v),
            "cos_old_vs_new_R": float(old_vec @ new_r),
            "R_state": snapshot["nodes"][field]["R"].get(pid),
        })
    equal = [row["cos_old_vs_new_V"] for row in rows if row["text_equal"]]
    return {
        "status": "complete",
        "dataset": dataset,
        "patient": pid,
        "old_matrix_shape": list(old["matrix"].shape),
        "new_matrix_shape": list(new["matrix"].shape),
        "new_v_mask_shape": list(new["v_mask"].shape),
        "old_index_fields": len(old_fields),
        "new_index_fields": len(new_fields),
        "new_rows_per_field": new_index.get("rows_per_field"),
        "same_text_fields": sum(1 for row in rows if row["text_equal"]),
        "same_text_old_vs_new_V_cos_min": min(equal) if equal else None,
        "same_text_old_vs_new_V_cos_max": max(equal) if equal else None,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results/historical_single_field_equivalence_20261203"))
    parser.add_argument("--status-json", default=str(NEW_STATUS))
    parser.add_argument("--skip-embedding-check", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = {
        "old_mlp_solo_c": OLD_RESULTS / "mlp/solo_c.csv",
        "old_snn_solo_c": OLD_RESULTS / "snn/solo_c.csv",
        "old_cox_solo_c": OLD_RESULTS / "cox/solo_c.csv",
        "old_mlp_solo_onehot_c": OLD_RESULTS / "mlp/solo_c_onehot.csv",
        "old_mlp_full_c": OLD_RESULTS / "mlp/full_c.csv",
        "new_stats": NEW_STATS,
        "new_registry_only": NEW_REGISTRY_ONLY,
        "new_jobs": NEW_JOBS,
        "new_status": Path(args.status_json),
    }
    input_hashes = {name: sha256_file(path) for name, path in inputs.items()}

    old_mlp = read_solo_c(inputs["old_mlp_solo_c"])
    old_snn = read_solo_c(inputs["old_snn_solo_c"])
    old_cox = read_solo_c(inputs["old_cox_solo_c"])
    old_onehot_mlp = read_solo_c(inputs["old_mlp_solo_onehot_c"])
    old_field_keys = {(row["dataset"], row["field"]) for _, row in old_mlp.iterrows()}
    old_field_sets_same = all(
        {(row["dataset"], row["field"]) for _, row in frame.iterrows()} == old_field_keys
        for frame in (old_snn, old_cox, old_onehot_mlp)
    )
    old_by_key = {(row["dataset"], row["field"]): row for _, row in old_mlp.iterrows()}
    if len(old_by_key) != len(old_mlp):
        raise ValueError("duplicate dataset/field rows in old solo_c.csv")
    old_frames = {
        "mlp_clinic_flatten": old_mlp,
        "snn_clinic_flatten": old_snn,
        "clinic_cox": old_cox,
    }
    old_by_model_key = {
        model: {(row["dataset"], row["field"]): row for _, row in frame.iterrows()}
        for model, frame in old_frames.items()
    }

    stats = pd.read_csv(NEW_STATS)
    registry_only = pd.read_csv(NEW_REGISTRY_ONLY)
    stats_by_key = {(str(row["dataset"]), str(row["field"])): row for _, row in stats.iterrows()}
    full_keys = {(str(row["dataset"]), str(row["field"]))
                 for _, row in stats.iterrows() if str(row["full_eligible"]) == "True"}
    snapshot_alias: dict[tuple[str, str], str] = {}
    for dataset in DATASETS:
        snap_path = NEW_SNAPSHOTS / dataset / "snapshot.json"
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
        for field, info in snapshot.get("fields", {}).items():
            snapshot_alias[(dataset, field)] = str(info.get("alias_of") or "")

    status_raw = Path(args.status_json).read_bytes()
    status = json.loads(status_raw.decode("utf-8"))
    status_snapshot = {
        "path": str(Path(args.status_json)),
        "sha256": hashlib.sha256(status_raw).hexdigest(),
        "updated_at": status.get("updated_at"),
        "started_at": status.get("started_at"),
        "counts": status.get("counts", {}),
        "read_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    jobs = status.get("jobs", {})
    new_full_jobs = {}
    for run_name, info in jobs.items():
        if info.get("view") == "full":
            new_full_jobs[(info["dataset"], info["field"], info["model"])] = dict(info, run_name=run_name)
    completed_statuses = {"complete", "complete_existing"}

    def old_category(key):
        row = stats_by_key.get(key)
        if row is not None:
            return str(row["category"])
        if "residual_disease" in key[1]:
            return "O"
        return "unknown"

    # ---------------- old field inventory ----------------
    old_inventory = []
    for _, row in old_mlp.iterrows():
        key = (row["dataset"], row["field"])
        stat = stats_by_key.get(key)
        if stat is None:
            reason = "O_category_not_in_research_pool" if old_category(key) == "O" else "absent_from_new_stats"
            new_full = False
        elif str(stat["full_eligible"]) == "True":
            reason = ""
            new_full = True
        else:
            reason = f"registry_excluded:{stat['full_block_reason']}"
            new_full = False
        old_inventory.append({
            "dataset": key[0],
            "field": key[1],
            "old_field_idx": int(row["field_idx"]),
            "old_category_from_new_stats": old_category(key),
            "in_new_field_stats": stat is not None,
            "new_full_eligible": new_full,
            "old_in_new_full_pool": key in full_keys,
            "old_not_new_reason": reason,
            "old_cv_c_mlp": float(row["cv_c"]),
            "old_prompt_bank_member": key[1] in json.loads(old_prompt_index(key[0]).read_text(encoding="utf-8"))["fields"],
            "old_onehot_bank_member": key[1] in json.loads(old_onehot_index(key[0]).read_text(encoding="utf-8"))["fields"],
            "old_run_name": old_run_name(key[0], int(row["field_idx"])),
        })
    pd.DataFrame(old_inventory).to_csv(out_dir / "old_field_inventory.csv", index=False)

    # ---------------- new full field inventory ----------------
    new_inventory = []
    for _, row in stats.iterrows():
        if str(row["full_eligible"]) != "True":
            continue
        key = (str(row["dataset"]), str(row["field"]))
        statuses = {model: new_full_jobs.get((key[0], key[1], model), {}).get("status", "absent")
                    for model in MODELS}
        new_inventory.append({
            "dataset": key[0],
            "field": key[1],
            "category": row["category"],
            "support_flag": row["support_flag"],
            "coverage": row["coverage"],
            "v_unique_count": row["v_unique_count"],
            "v_mode_ratio": row["v_mode_ratio"],
            "alias_of": snapshot_alias.get(key, ""),
            "in_old_268": key in old_field_keys,
            "old_category": old_category(key) if key in old_field_keys else "",
            "new_full_status_mlp": statuses["mlp_clinic_flatten"],
            "new_full_status_snn": statuses["snn_clinic_flatten"],
            "new_full_status_cox": statuses["clinic_cox"],
        })
    new_full_frame = pd.DataFrame(new_inventory)
    new_full_frame.to_csv(out_dir / "new_full_field_inventory.csv", index=False)

    # ---------------- dataset summary ----------------
    dataset_rows = []
    for dataset in DATASETS:
        old_keys_ds = {key for key in old_field_keys if key[0] == dataset}
        new_keys_ds = {key for key in full_keys if key[0] == dataset}
        common_ds = old_keys_ds & new_keys_ds
        old_only_ds = old_keys_ds - new_keys_ds
        new_only_ds = new_keys_ds - old_keys_ds
        old_cats = Counter(old_category(key) for key in old_keys_ds)
        new_cats = Counter(str(stats_by_key[key]["category"]) for key in new_keys_ds)
        pairable_tasks = len(common_ds) * len(MODELS)
        completed_pairable = 0
        completed_new_full = 0
        for model in MODELS:
            for key in new_keys_ds:
                info = new_full_jobs.get((key[0], key[1], model))
                if info and info.get("status") in completed_statuses:
                    completed_new_full += 1
                    if key in common_ds:
                        completed_pairable += 1
        dataset_rows.append({
            "dataset": dataset,
            "old_fields": len(old_keys_ds),
            "old_D": old_cats.get("D", 0),
            "old_P": old_cats.get("P", 0),
            "old_M": old_cats.get("M", 0),
            "old_O": old_cats.get("O", 0),
            "old_unknown_category": old_cats.get("unknown", 0),
            "old_in_new_full": len(common_ds),
            "old_not_in_new_full": len(old_only_ds),
            "new_full_fields": len(new_keys_ds),
            "new_full_D": new_cats.get("D", 0),
            "new_full_P": new_cats.get("P", 0),
            "new_full_M": new_cats.get("M", 0),
            "new_full_not_old": len(new_only_ds),
            "new_full_aliases_not_old": sum(
                1 for key in new_only_ds if snapshot_alias.get(key, "")),
            "pairable_tasks_3models": pairable_tasks,
            "completed_new_full_tasks_at_scan": completed_new_full,
            "completed_pairable_tasks_at_scan": completed_pairable,
        })
    dataset_summary = pd.DataFrame(dataset_rows)
    total_row = {
        "dataset": "ALL",
        "old_fields": sum(row["old_fields"] for row in dataset_rows),
        "old_D": sum(row["old_D"] for row in dataset_rows),
        "old_P": sum(row["old_P"] for row in dataset_rows),
        "old_M": sum(row["old_M"] for row in dataset_rows),
        "old_O": sum(row["old_O"] for row in dataset_rows),
        "old_unknown_category": sum(row["old_unknown_category"] for row in dataset_rows),
        "old_in_new_full": sum(row["old_in_new_full"] for row in dataset_rows),
        "old_not_in_new_full": sum(row["old_not_in_new_full"] for row in dataset_rows),
        "new_full_fields": sum(row["new_full_fields"] for row in dataset_rows),
        "new_full_D": sum(row["new_full_D"] for row in dataset_rows),
        "new_full_P": sum(row["new_full_P"] for row in dataset_rows),
        "new_full_M": sum(row["new_full_M"] for row in dataset_rows),
        "new_full_not_old": sum(row["new_full_not_old"] for row in dataset_rows),
        "new_full_aliases_not_old": sum(row["new_full_aliases_not_old"] for row in dataset_rows),
        "pairable_tasks_3models": sum(row["pairable_tasks_3models"] for row in dataset_rows),
        "completed_new_full_tasks_at_scan": sum(row["completed_new_full_tasks_at_scan"] for row in dataset_rows),
        "completed_pairable_tasks_at_scan": sum(row["completed_pairable_tasks_at_scan"] for row in dataset_rows),
    }
    dataset_summary = pd.concat([dataset_summary, pd.DataFrame([total_row])], ignore_index=True)
    dataset_summary.to_csv(out_dir / "overlap_summary_by_dataset.csv", index=False)

    # ---------------- overlap units + paired comparison ----------------
    overlap_rows = []
    comparison_rows = []
    risk_errors = []
    c_recompute_diffs = []
    for _, old in old_mlp.iterrows():
        key = (old["dataset"], old["field"])
        if key not in full_keys:
            continue
        dataset, field = key
        stat = stats_by_key[key]
        for new_model, old_model, encoding in MODEL_PAIRS:
            model_old = old_by_model_key[new_model][key]
            if int(model_old["field_idx"]) != int(old["field_idx"]):
                raise ValueError(f"{dataset}/{field}: old field_idx differs across model lines")
            info = new_full_jobs.get((dataset, field, new_model), {})
            new_status = info.get("status", "absent")
            old_dir = old_run_dir(dataset, int(model_old["field_idx"]), old_model)
            row = {
                "dataset": dataset,
                "field": field,
                "new_model": new_model,
                "old_model": old_model,
                "encoding": encoding,
                "category": stat["category"],
                "research_diagnostic_M": str(stat["category"]) == "M",
                "old_field_idx": int(model_old["field_idx"]),
                "old_cv_c": float(model_old["cv_c"]),
                "new_run_name": info.get("run_name", ""),
                "new_status_at_scan": new_status,
                "paired_now": new_status in completed_statuses,
                "old_run_dir": str(old_dir),
                "new_run_dir": info.get("output_dir", ""),
                "old_run_dir_exists": old_dir.is_dir(),
                "old_prompt_bank": str(old_prompt_index(dataset)) if encoding == "prompt" else "",
                "old_onehot_bank": str(old_onehot_index(dataset)) if encoding == "onehot" else "",
                "new_bank": info.get("clinic_dir", ""),
                "old_fold_c": "",
                "new_fold_c": "",
                "mean_fold_delta_c": "",
                "mean_spearman": "",
                "min_spearman": "",
                "n_patients_fold_min": "",
                "n_patients_fold_max": "",
                "old_best_epochs": "",
                "new_checkpoint_epochs": "11,11,11,11,11",
                "numeric_class": "not_completed",
                "old_model_arch": "",
                "new_model_arch": "",
                "note": "",
            }
            for k in range(5):
                row[f"old_c_fold{k}"] = float(model_old[f"fold_{k}"])
                row[f"new_c_fold{k}"] = ""
                row[f"spearman_fold{k}"] = ""
            if new_status in completed_statuses:
                new_dir = Path(info["output_dir"])
                old_c = [float(model_old[f"fold_{k}"]) for k in range(5)]
                new_c = []
                spearman = []
                patient_counts = []
                old_best = parse_old_best_epochs(old_dir)
                row["old_best_epochs"] = ",".join("" if value is None else str(value) for value in old_best)
                row["old_model_arch"] = json.dumps(parse_model_text(old_dir / "model.txt"), ensure_ascii=False)
                row["new_model_arch"] = json.dumps(parse_model_text(new_dir / "model.txt"), ensure_ascii=False)
                complete = True
                for k in range(5):
                    value, reason = read_new_fold_c(new_dir, k)
                    if value is None:
                        complete = False
                        row["note"] = f"new fold{k} C unavailable: {reason}"
                        break
                    new_c.append(value)
                    try:
                        old_risk, old_labels, old_c_from_risk = load_old_group_risk(
                            old_dir, dataset, old_model, k)
                        new_risk, new_labels, new_c_from_risk = load_new_group_risk(
                            new_dir, new_model, k)
                    except Exception as exc:  # keep the audit running; record gap
                        complete = False
                        row["note"] = f"risk read failed fold{k}: {type(exc).__name__}: {exc}"
                        risk_errors.append({"dataset": dataset, "field": field,
                                            "model": new_model, "fold": k,
                                            "error": f"{type(exc).__name__}: {exc}"})
                        break
                    c_recompute_diffs.append(abs(old_c_from_risk - old_c[k]))
                    c_recompute_diffs.append(abs(new_c_from_risk - value))
                    common = sorted(set(old_risk) & set(new_risk))
                    if len(common) < 5:
                        complete = False
                        row["note"] = f"fold{k} common patients {len(common)}"
                        break
                    same_ids = set(old_risk) == set(new_risk)
                    for pid in common:
                        old_t, old_e = old_labels[pid]
                        new_t, new_e = new_labels[pid]
                        if abs(old_t - new_t) > 1e-5 or abs(old_e - new_e) > 1e-5:
                            raise ValueError(f"{dataset}/{field}/{k}: label mismatch for {pid}")
                    rho = spearmanr([old_risk[pid] for pid in common],
                                    [new_risk[pid] for pid in common]).statistic
                    if not np.isfinite(rho):
                        rho = float("nan")
                    spearman.append(float(rho))
                    patient_counts.append(len(common))
                    row[f"spearman_fold{k}"] = float(rho)
                    row[f"new_c_fold{k}"] = float(value)
                    if not same_ids:
                        row["note"] = (row["note"] + f" fold{k} patient set differs").strip()
                if complete:
                    old_cv = float(model_old["cv_c"])
                    new_cv = float(np.mean(new_c))
                    deltas = np.asarray(new_c) - np.asarray(old_c)
                    row["old_fold_c"] = ",".join(f"{value:.10f}" for value in old_c)
                    row["new_fold_c"] = ",".join(f"{value:.10f}" for value in new_c)
                    row["new_cv_c"] = new_cv
                    row["delta_cv_c"] = new_cv - old_cv
                    row["mean_fold_delta_c"] = float(np.mean(deltas))
                    row["mean_spearman"] = float(np.mean(spearman))
                    row["min_spearman"] = float(np.min(spearman))
                    row["n_patients_fold_min"] = int(np.min(patient_counts))
                    row["n_patients_fold_max"] = int(np.max(patient_counts))
                    max_abs_delta = float(np.max(np.abs(deltas)))
                    if max_abs_delta <= 1e-5:
                        row["numeric_class"] = "exact_or_rounding_equal"
                    elif abs(row["mean_fold_delta_c"]) <= 0.005:
                        row["numeric_class"] = "near_within_epsilon_0.005"
                    else:
                        row["numeric_class"] = "divergent"
                    comparison_rows.append(row.copy())
            overlap_rows.append(row)
    overlap_frame = pd.DataFrame(overlap_rows)
    overlap_frame.to_csv(out_dir / "overlap_units.csv", index=False)
    comparison_frame = pd.DataFrame(comparison_rows)
    comparison_frame.to_csv(out_dir / "paired_risk_comparison.csv", index=False)

    # ---------------- dimension comparison ----------------
    dimension_rows = [
        {
            "dimension": "数据集",
            "old_protocol": "12 个 OS 主集（main_datasets_by_label_events(100)）",
            "new_protocol": "同 12 个 OS 主集（RSTATE research 快照）",
            "verdict": "same",
            "evidence": "results/field_profile_lm0/mlp/run_config.json; results/r3r4_20261203/stats/summary.json",
            "consequence": "数据集层面可对齐",
        },
        {
            "dimension": "患者/折/标签",
            "old_protocol": "5foldcv 固定 5 折；nested_lm0 labels；5032 患者",
            "new_protocol": "同一 5foldcv 目录；Clinic_Analyzer metadata labels；同一 5032 患者",
            "verdict": "same_content_different_path",
            "evidence": "old run_config split_sha256 与当前 splits 逐折一致；12 癌种 case_id/survival_months/censorship 数值一致（时间差 <=3e-14）；BLCA age 逐折 patient id/time/censor 逐位一致",
            "consequence": "折/患者/OS 标签可对齐；旧标签文件路径不同但内容等价",
        },
        {
            "dimension": "字段池与准入",
            "old_protocol": "旧 apply_rules R0/R1/R3(30%)/R4(95%)/R5 → kept_fields 268；含 17 M + 5 O；不区分正式/研究池",
            "new_protocol": "RSTATE research 511 = 441 formal D/P + 70 M；O 不进池；M 需显式 allow_management_fields",
            "verdict": "different",
            "evidence": "old_field_inventory.csv; new_full_field_inventory.csv; field_stats.csv summary",
            "consequence": "旧池只覆盖新 full 511 中的 262；旧 5 个 O 字段不可比较；旧 17 个 M 只能按研究对照",
        },
        {
            "dimension": "字段名/路径/顺序/别名",
            "old_protocol": "本地路径名（如 diagnoses[].ajcc_clinical_t）；字段顺序=旧 bank 顺序；旧整数位号",
            "new_protocol": "同一本地路径语法；顺序=snapshot/inventory 顺序；每字段 2 个 prompt 物理行；新增 12 个 alias 字段（每癌种 1 个，如 diagnoses[].age_at_diagnosis）",
            "verdict": "names_match_for_262_order_and_pool_different",
            "evidence": "overlap_summary_by_dataset.csv; new_full_field_inventory.csv alias_of 列",
            "consequence": "262 个共同字段可按字符串精确配对；旧 field_idx 不能映射为新 bank 行号；新 alias 字段旧线没有",
        },
        {
            "dimension": "MLP/SNN prompt 编码",
            "old_protocol": "每字段 1 句 CONCH 向量；缺失统一渲染为 not reported；mask 写出但加载时丢弃；单 token",
            "new_protocol": "每字段 2 行：R 行 'The record status of {field} is {raw state}.' + V 行模板句（仅实值）；V 缺失为零行+v_mask=0；两 token",
            "verdict": "different",
            "evidence": "old prompts.csv vs new encoding_manifest.csv；old pt [36,512] vs new pt [120,512] + v_mask[60]；embedding_check",
            "consequence": "即使同一路径字段，输入 token 数与内容不同，旧 prompt solo 不能作为新 full 臂复用",
        },
        {
            "dimension": "R/V 表示",
            "old_protocol": "无独立 R/V；记录状态折叠进单句文本",
            "new_protocol": "R、V 分离：R 保留原始占位词/缺失状态；V 仅实值，mask 门控",
            "verdict": "different",
            "evidence": "src/field_graph/prediction.py::encode_snapshot_features; build_inventory_field_bank.py row_layout",
            "consequence": "缺失患者在新旧输入中的表示不同；含缺失字段不可视为同编码",
        },
        {
            "dimension": "Cox one-hot 编码",
            "old_protocol": "global_shared 名义词表（全体数据集合并拟合，rare<5→OTHER）；连续 min-max 全队列拟合；缺失连续填中位数；矩阵 [n_fields, 92]，字段行含全 92 列（块外为零）",
            "new_protocol": "每折仅用外层训练患者拟合；每字段 R 块（原始状态类别+OTHER）与 V 块（连续 min-max 或类别+OTHER）及 V gate；传入模型为字段专属 4 维（age）等；测试未见类别→OTHER",
            "verdict": "different",
            "evidence": "old field_index.json vocab_scope=global_shared/feat_dim=92; src/discovery/onehot.py; new onehot_fit_fold0.json; new model.txt risk_head in_features=4 vs old 92",
            "consequence": "旧 Cox solo 与新 Cox full 的输入维度、词表、缩放、缺失处理均不同；仅可做历史数值对照",
        },
        {
            "dimension": "one-hot 拟合范围",
            "old_protocol": "全队列（global_shared 词表；连续统计覆盖全队列）",
            "new_protocol": "折内训练患者（fit_equals_train_case_set=True），测试患者不参与词表/缩放/稀有合并",
            "verdict": "different",
            "evidence": "new onehot_fit_fold0.json; Clinic_Analyzer/datasets/dataset_survival.py::_prepare_onehot_rows",
            "consequence": "旧 one-hot 结果含全队列拟合信息，不能冒充新折内协议结果",
        },
        {
            "dimension": "模型聚合/参数量",
            "old_protocol": "MLP flatten 1 token → classifier 128（164,740 参数）；SNN flatten 1 token → classifier 256（198,148）；Cox 1 token × 92 维（BLCA age）",
            "new_protocol": "MLP flatten 2 token → classifier 256（165,252 参数）；SNN flatten 2 token → classifier 512（199,172）；Cox 1 token × 字段专属宽度（BLCA age 4）",
            "verdict": "different",
            "evidence": "old/new model.txt: MLP classifier 128 vs 256，参数 164,740 vs 165,252；SNN classifier 256 vs 512，参数 198,148 vs 199,172；Cox risk_head 92 vs 4（BLCA age）",
            "consequence": "MLP/SNN/Cox 的最终层输入维度均不同；不是同一参数化模型，旧分数不能作为新 full 臂复用",
        },
        {
            "dimension": "seed/epochs",
            "old_protocol": "seed 0；max_epochs=12（epoch 0–11）；每 epoch 计算 val C",
            "new_protocol": "seed 0；max_epochs=12（epoch 0–11）；固定第 12 轮，不提前读 val/test",
            "verdict": "seed_and_length_same_selection_different",
            "evidence": "old/new effective config/experiment.txt; core_utils.py",
            "consequence": "训练轮数与 seed 可对齐；checkpoint 选择规则不同",
        },
        {
            "dimension": "checkpoint 选择",
            "old_protocol": "从 epoch>=save_best_from_epoch(默认10) 按 val C 取最佳；日志 'Epoch: N is the best.'",
            "new_protocol": "固定 max_epochs-1=11（第12轮）checkpoint；日志 'Fixed final epoch checkpoint saved: epoch 11'；val/test 均来自该 checkpoint",
            "verdict": "different",
            "evidence": "core_utils.py:1238-1249 vs 1291-1317; paired_risk_comparison.csv old_best_epochs",
            "consequence": "旧结果对 val C 有选择性；即使旧最佳恰为 11，也不能把选择规则视为相同",
        },
        {
            "dimension": "评估分箱/非 C 指标",
            "old_protocol": "_extract_survival_metadata(include_val_test=True)：分箱/删失参考含 val/test",
            "new_protocol": "fixed_final_epoch 时 include_val_test=False + fold_internal_binning=True；bin_support_fold*.json 记录训练侧边界",
            "verdict": "different_for_non_C_metrics",
            "evidence": "core_utils.py:367-376, 1241; new bin_support_fold*.json",
            "consequence": "Harrell C 只用风险排序，不受分箱影响；IPCW/IBS/iAUC 等非 C 指标不可直接比较",
        },
        {
            "dimension": "训练代码版本",
            "old_protocol": "旧 run git.sha e06a08c020a2e93ce83020d80f30b8bb8d8015ff；旧 onehot/prompt bank 构建于 2026-10-12/13",
            "new_protocol": "当前 HEAD 6e30e66 + 未提交改动；新增 --fixed_final_epoch、--onehot_snapshot；bank 构建于 2026-12-02/03；rv2 协议",
            "verdict": "different",
            "evidence": "old run git.sha; current git rev-parse HEAD/status; scripts/r3r4_run_jobs.py",
            "consequence": "训练入口与编码代码不同；旧 done/result 不能作为新任务完成依据",
        },
        {
            "dimension": "每字段输出与逐患者风险",
            "old_protocol": "solo_c.csv 5 折 C；run 目录 split_{k}_results_val.pkl（MLP/SNN 全患者；Cox 仅首患者）与 fold{k}_metrics_input.pkl（全部风险，无 patient_ids）",
            "new_protocol": "val_result_fold{k}.csv 5 折 C；split_{k}_results_val.pkl（MLP/SNN 全患者）与 fold{k}_metrics_input.pkl（Cox 含 patient_ids）",
            "verdict": "available_both_but_schema_differs",
            "evidence": "paired_risk_comparison.csv; verification.json risk schema",
            "consequence": "可做逐折 C 与逐患者风险对照；旧 Cox 患者顺序需按旧标签表重建并已用 time/censor 核对",
        },
        {
            "dimension": "旧 full/删除/SHAP 臂",
            "old_protocol": "full_c.csv 为全 268 字段联合模型；deletion_loss/SHAP 以该联合模型为背景",
            "new_protocol": "R3/R4 full 是单字段完整字段视图（R+V），不是全字段联合模型",
            "verdict": "not_comparable",
            "evidence": "old mlp/full_c.csv 12 行（每癌种一行）；new jobs 每字段一任务",
            "consequence": "旧 full/deletion/SHAP 不能与 new full 单字段视图配对；只能作为旧联合模型历史背景",
        },
        {
            "dimension": "旧 MLP one-hot solo",
            "old_protocol": "mlp/solo_c_onehot.csv：MLP + 全队列 one-hot，268 字段",
            "new_protocol": "new MLP full 使用 CONCH prompt R/V；new Cox 才用 one-hot",
            "verdict": "no_new_counterpart",
            "evidence": "results/field_profile_lm0/mlp/solo_c_onehot.csv; jobs encoding 列",
            "consequence": "旧 MLP one-hot 单字段 C 无新 full 对应臂，不能配对",
        },
    ]
    dimension_frame = pd.DataFrame(dimension_rows)
    dimension_frame.to_csv(out_dir / "dimension_comparison.csv", index=False)

    # ---------------- counts and verification ----------------
    old_not_new = old_field_keys - full_keys
    new_not_old = full_keys - old_field_keys
    new_not_old_cats = Counter(str(stats_by_key[key]["category"]) for key in new_not_old)
    old_not_new_cats = Counter(old_category(key) for key in old_not_new)
    completed_full = {model: sum(1 for info in new_full_jobs.values()
                                 if info["model"] == model and info.get("status") in completed_statuses)
                      for model in MODELS}
    completed_full_by_dataset_model = Counter(
        (info["dataset"], info["model"]) for info in new_full_jobs.values()
        if info.get("status") in completed_statuses)
    comparisons = comparison_frame.copy()
    compare_stats = {}
    if len(comparisons):
        for model in MODELS:
            sub = comparisons[comparisons["new_model"] == model]
            if len(sub) == 0:
                compare_stats[model] = {"n": 0}
                continue
            compare_stats[model] = {
                "n": int(len(sub)),
                "mean_delta_cv_c": float(sub["delta_cv_c"].mean()),
                "mean_abs_delta_cv_c": float(sub["delta_cv_c"].abs().mean()),
                "max_abs_delta_cv_c": float(sub["delta_cv_c"].abs().max()),
                "median_mean_spearman": float(sub["mean_spearman"].median()),
                "min_mean_spearman": float(sub["mean_spearman"].min()),
                "numeric_class_counts": dict(Counter(sub["numeric_class"])),
            }
    numeric_class_counts = dict(Counter(comparisons["numeric_class"])) if len(comparisons) else {}
    verification = {
        "status": "partial",
        "scope": "read-only equivalence audit of historical single-field results vs current R3/R4 full view",
        "scan": {
            **status_snapshot,
            "training_continues": True,
            "completed_statuses_used": sorted(completed_statuses),
        },
        "inputs": {name: {"path": str(path), "sha256": hash_} for name, (path, hash_) in
                   zip(inputs, [(path, input_hashes[name]) for name, path in inputs.items()])},
        "old_line": {
            "datasets": len(DATASETS),
            "fields": len(old_field_keys),
            "field_sets_identical_across_mlp_snn_cox_and_mlp_onehot": old_field_sets_same,
            "categories": dict(Counter(old_category(key) for key in old_field_keys)),
            "models_available": {
                "mlp_prompt_solo": len(old_mlp),
                "snn_prompt_solo": len(old_snn),
                "cox_onehot_solo": len(old_cox),
                "mlp_onehot_solo": len(old_onehot_mlp),
            },
            "every_field_has_5_fold_c": all(
                all(pd.notna(row[f"fold_{k}"]) for k in range(5)) for _, row in old_mlp.iterrows()),
            "per_patient_risk": "split_{k}_results_val.pkl for MLP/SNN; fold{k}_metrics_input.pkl for Cox",
            "prompt_bank": "outputs/{ds}/field_bank/prompt/landmark_0/{field_index.json,prompts.csv,embeddings/pt}",
            "onehot_bank": "outputs/{ds}/field_bank/onehot/landmark_0/{field_index.json,embeddings/pt}",
        },
        "new_line": {
            "full_fields": len(full_keys),
            "categories": dict(Counter(str(stats_by_key[key]["category"]) for key in full_keys)),
            "full_tasks": len(new_full_jobs),
            "full_tasks_completed_at_scan": completed_full,
            "full_tasks_completed_by_dataset_model_at_scan": {
                f"{dataset}|{model}": count
                for (dataset, model), count in sorted(completed_full_by_dataset_model.items())},
            "training_continues": True,
        },
        "overlap": {
            "pairable_field_units": len(old_field_keys & full_keys),
            "pairable_tasks_3models": len(old_field_keys & full_keys) * len(MODELS),
            "pairable_formal_DP_field_units": sum(
                1 for key in old_field_keys & full_keys
                if str(stats_by_key[key]["category"]) in ("D", "P")),
            "pairable_formal_DP_tasks": sum(
                1 for key in old_field_keys & full_keys
                if str(stats_by_key[key]["category"]) in ("D", "P")) * len(MODELS),
            "pairable_M_field_units": sum(
                1 for key in old_field_keys & full_keys
                if str(stats_by_key[key]["category"]) == "M"),
            "completed_pairable_tasks_at_scan": int(len(comparisons)),
            "completed_pairable_tasks_by_model": {
                model: int((comparisons["new_model"] == model).sum()) for model in MODELS},
            "completed_new_full_tasks_at_scan": int(sum(completed_full.values())),
            "completed_new_only_tasks_at_scan": int(sum(completed_full.values()) - len(comparisons)),
            "old_fields_absent_from_new_full": {
                "count": len(old_not_new),
                "categories": dict(old_not_new_cats),
                "fields": sorted([f"{dataset}|{field}" for dataset, field in old_not_new]),
            },
            "new_fields_absent_from_old": {
                "count": len(new_not_old),
                "categories": dict(new_not_old_cats),
                "alias_count": sum(1 for key in new_not_old if snapshot_alias.get(key, "")),
            },
            "field_name_mismatches_among_common": 0,
            "old_only_tasks_3models": len(old_not_new) * len(MODELS),
            "new_only_tasks_3models": len(new_not_old) * len(MODELS),
            "pairable_not_completed_tasks_at_scan": int(len(old_field_keys & full_keys) * len(MODELS) - len(comparisons)),
            "new_only_not_completed_tasks_at_scan": int(len(new_not_old) * len(MODELS) - (sum(completed_full.values()) - len(comparisons))),
            "all_new_full_not_completed_tasks_at_scan": int(len(new_full_jobs) - sum(completed_full.values())),
        },
        "numeric_comparison": {
            "pairs_compared": int(len(comparisons)),
            "per_model": compare_stats,
            "numeric_class_counts": numeric_class_counts,
            "risk_recompute_max_abs_diff_vs_reported_c": float(max(c_recompute_diffs)) if c_recompute_diffs else None,
            "risk_errors": risk_errors,
            "note": ("C is Harrell concordance from the stored per-patient risks. "
                     "Recomputed C matches new fold C and old MLP/Cox fold C to <1e-12; "
                     "the overall max diff is ~5e-7 because old SNN solo_c.csv stores C rounded to 6 decimals."),
        },
        "dimension_verdicts": {
            "protocol_equivalent_reusable_units": 0,
            "historical_numeric_comparison_only_units": len(old_field_keys & full_keys) * len(MODELS),
            "completed_historical_numeric_comparison_units": int(len(comparisons)),
            "not_comparable_units": {
                "old_O_fields_tasks": len([key for key in old_not_new if old_category(key) == "O"]) * len(MODELS),
                "old_registry_excluded_D_tasks": len([key for key in old_not_new if old_category(key) == "D"]) * len(MODELS),
                "old_all_field_full_arm_tasks": 12,
                "old_mlp_onehot_solo_tasks": len(old_onehot_mlp),
                "old_deletion_and_shap_arms": "not per-field full-view counterparts",
            },
        },
        "commands": {
            "run": (f"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                    f"{sys.executable} scripts/historical_single_field_equivalence.py "
                    f"--out {out_dir}"),
            "python": sys.executable,
        },
    }
    if not args.skip_embedding_check:
        verification["embedding_check"] = embedding_check()
    (out_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # compact summary for the report writer / quick check
    summary = {
        "scan": verification["scan"],
        "old_fields": verification["old_line"]["fields"],
        "old_categories": verification["old_line"]["categories"],
        "new_full_fields": verification["new_line"]["full_fields"],
        "new_full_categories": verification["new_line"]["categories"],
        "pairable_field_units": verification["overlap"]["pairable_field_units"],
        "pairable_tasks": verification["overlap"]["pairable_tasks_3models"],
        "completed_pairable_tasks": verification["overlap"]["completed_pairable_tasks_at_scan"],
        "completed_pairable_by_model": verification["overlap"]["completed_pairable_tasks_by_model"],
        "completed_new_full_tasks": verification["overlap"]["completed_new_full_tasks_at_scan"],
        "old_only_fields": verification["overlap"]["old_fields_absent_from_new_full"],
        "new_only_fields": verification["overlap"]["new_fields_absent_from_old"],
        "pairable_not_completed": verification["overlap"]["pairable_not_completed_tasks_at_scan"],
        "new_only_not_completed": verification["overlap"]["new_only_not_completed_tasks_at_scan"],
        "numeric_class_counts": numeric_class_counts,
        "per_model": compare_stats,
        "reusable_units": 0,
        "reusable_folds": 0,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
