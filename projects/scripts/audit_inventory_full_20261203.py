#!/usr/bin/env python3
"""Read-only per-fold audit of the inventory FULL formal queue (36 tasks / 180 folds)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
RUNS = ROOT / "results/inventory_formal/inventory_formal/runs"
OUT = ROOT / "results/audit_inventory_full_20261203"
OUT.mkdir(parents=True, exist_ok=True)

BEST_RE = re.compile(r"Epoch: (\d+) is the best\.")
VAL_C_RE = re.compile(r"val_c_index: ([0-9.eE+\-]+)")
FINAL_RE = re.compile(r"Final test c-index: ([0-9.]+)")
FOLD_RE = re.compile(r"Created train/val/test datasets for fold (\d+)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def parse_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if text in ("", "nan", "NaN", "None"):
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return None


def all_zero_array(value) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return True
    numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    return bool(numbers) and all(abs(float(item)) < 1e-15 for item in numbers)


def parse_conf_like(path: Path) -> dict[str, str]:
    out = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip("'").strip('"')
    return out


def fold_segments(log: str):
    matches = list(FOLD_RE.finditer(log))
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(log)
        yield int(match.group(1)), log[start:end]


def classify_ipcw_errors(segment: str):
    needle = "An error occured while computing c-index ipcw"
    before, _, after = segment.partition("Start testing")
    counts = {"val": before.count(needle),
              "ambiguous_after_train_risk": 0,
              "test_after_start": 0}
    if "Collecting train risks" in after:
        pre, _, post = after.partition("Collecting train risks")
        counts["test_after_start"] = pre.count(needle)
        # Cox error lines after "Collecting train risks" could be either the
        # train-risk _summary(survival_train=None) call or a later test metric;
        # the log does not uniquely identify the call site.
        counts["ambiguous_after_train_risk"] = post.count(needle)
    else:
        counts["test_after_start"] = after.count(needle)
    return counts


def recompute_c(payload):
    risk = np.asarray(payload.get("all_risk_scores"), dtype=float)
    censor = np.asarray(payload.get("all_censorships"), dtype=float)
    times = np.asarray(payload.get("all_event_times"), dtype=float)
    if not (len(risk) == len(censor) == len(times)):
        return None, (f"length mismatch risk={len(risk)} censor={len(censor)} "
                      f"time={len(times)}")
    ids = payload.get("slide_ids")
    if ids is not None and len(ids) != len(risk):
        return None, f"slide_ids length {len(ids)} != risk length {len(risk)}"
    if not np.isfinite(risk).all():
        return None, f"non-finite risk scores: {int((~np.isfinite(risk)).sum())}"
    if not np.isfinite(times).all():
        return None, f"non-finite event times: {int((~np.isfinite(times)).sum())}"
    if (times < 0).any():
        return None, f"negative event times: {int((times < 0).sum())}"
    if not np.isfinite(censor).all() or not np.isin(censor, (0.0, 1.0)).all():
        return None, "censorship is not finite 0/1"
    try:
        value = concordance_index_censored((1 - censor).astype(bool), times, risk, tied_tol=1e-8)[0]
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)
    return float(value), ""


rows = []
for run_dir in sorted(RUNS.iterdir()):
    if not run_dir.is_dir():
        continue
    parts = run_dir.name.split("__")
    study = parts[0]
    match = re.search(r"(TCGA[-_][A-Za-z0-9]+)", run_dir.name)
    dataset = match.group(1) if match else ""
    log_path = None
    for modality_dir in sorted(run_dir.iterdir()):
        if not modality_dir.is_dir():
            continue
        log_path = modality_dir / "run.log"
        if not log_path.is_file():
            continue
        log = log_path.read_text(encoding="utf-8", errors="replace")
        command = next((line for line in log.splitlines() if line.startswith("[CMD]")), "")
        onehot_snapshot = "--onehot_snapshot" in command
        onehot_fields = "--onehot_fields" in command
        clinic_dir = ""
        match = re.search(r"--clinic_dir\s+(\S+)", command)
        if match:
            clinic_dir = match.group(1)
        bank_index = None
        if clinic_dir:
            candidate = Path(clinic_dir).parent.parent / "field_index.json"
            if candidate.is_file():
                bank_index = json.loads(candidate.read_text(encoding="utf-8"))
        bank_fp = ""
        config_snapshot = modality_dir / "config.snapshot"
        if config_snapshot.is_file():
            conf = parse_conf_like(config_snapshot)
            bank_fp = conf.get("BANK_FP", "")
        fields = []
        if bank_index:
            fields = [str(x) for x in bank_index.get("fields", [])]
        fit_context = bank_index.get("fit_context", {}) if bank_index else {}
        field_resolution = modality_dir / "field_resolution.json"
        if field_resolution.is_file():
            resolution = json.loads(field_resolution.read_text(encoding="utf-8"))
            field_idx = resolution.get("field_idx")
        else:
            field_idx = None

        for fold, segment in fold_segments(log):
            before_test, _, after_test = segment.partition("Start testing")
            best_epochs = [int(x) for x in BEST_RE.findall(before_test)]
            checkpoint_epoch = best_epochs[-1] if best_epochs else None
            checkpoint_fallback = not best_epochs
            val_cs = [float(x) for x in VAL_C_RE.findall(before_test)]
            last_val_c = val_cs[-1] if val_cs else None
            final_match = FINAL_RE.search(segment)
            log_test_c = float(final_match.group(1)) if final_match else None

            val_path = modality_dir / f"val_result_fold{fold}.csv"
            test_path = modality_dir / "test_result.csv"
            val_row = {}
            test_row = {}
            if val_path.is_file():
                val_df = pd.read_csv(val_path)
                if len(val_df):
                    val_row = val_df.iloc[0].to_dict()
            if test_path.is_file():
                test_df = pd.read_csv(test_path)
                if fold < len(test_df):
                    test_row = test_df.iloc[fold].to_dict()

            pkl_path = modality_dir / f"fold{fold}_metrics_input.pkl"
            pkl_c = None
            pkl_reason = ""
            pkl_metrics = {}
            risk_sha = ""
            pkl_n = None
            if pkl_path.is_file():
                with pkl_path.open("rb") as fh:
                    payload = pickle.load(fh)
                pkl_c, pkl_reason = recompute_c(payload)
                pkl_metrics = payload.get("metrics") or {}
                risk = np.asarray(payload.get("all_risk_scores"), dtype=float)
                risk_sha = sha256_bytes(risk.tobytes())
                pkl_n = int(len(risk))

            split_path = modality_dir / f"splits_{fold}.csv"
            n_train = n_val = n_test = None
            val_test_overlap = None
            split_sha = ""
            if split_path.is_file():
                split_df = pd.read_csv(split_path)
                train_ids = set(split_df["train"].dropna().astype(str))
                val_ids = set(split_df["val"].dropna().astype(str))
                test_ids = set(split_df["test"].dropna().astype(str))
                n_train, n_val, n_test = len(train_ids), len(val_ids), len(test_ids)
                val_test_overlap = len(val_ids & test_ids)
                canonical = "\n".join(sorted(train_ids)) + "\n--\n" + "\n".join(sorted(val_ids)) + "\n--\n" + "\n".join(sorted(test_ids))
                split_sha = sha256_bytes(canonical.encode())

            ckpt_path = modality_dir / f"s_{fold}_checkpoint.pt"
            ckpt_sha = sha256_file(ckpt_path) if ckpt_path.is_file() else ""
            ipcw_counts = classify_ipcw_errors(segment)
            ipcw_lines = sum(ipcw_counts.values())

            val_cindex = parse_float(val_row.get("val_cindex"))
            test_cindex = parse_float(test_row.get("test_cindex"))
            test_ipcw = parse_float(test_row.get("test_cindex_ipcw"))
            test_ibs = parse_float(test_row.get("test_IBS"))
            test_iauc = parse_float(test_row.get("test_iauc"))
            val_ipcw = parse_float(val_row.get("val_cindex_ipcw"))
            val_ibs = parse_float(val_row.get("val_IBS"))
            val_iauc = parse_float(val_row.get("val_iauc"))
            test_bs_zero = all_zero_array(test_row.get("test_BS"))
            val_bs_zero = all_zero_array(val_row.get("val_BS"))
            invalid_parts = []
            if test_ipcw == 0:
                invalid_parts.append("ipcw_zero")
            if isinstance(test_ibs, float) and math.isnan(test_ibs):
                invalid_parts.append("ibs_nan")
            if isinstance(test_iauc, float) and math.isnan(test_iauc):
                invalid_parts.append("iauc_nan")
            if test_bs_zero:
                invalid_parts.append("bs_zero")
            metrics_invalid_reason = ";".join(invalid_parts)
            protocol_ok = checkpoint_epoch == 11
            val_mixed = (
                val_cindex is not None and last_val_c is not None
                and abs(val_cindex - last_val_c) > 1e-9
            )
            cindex_match = (
                test_cindex is not None and log_test_c is not None
                and abs(test_cindex - log_test_c) <= 5e-4
            )
            pkl_match = (
                test_cindex is not None and pkl_c is not None
                and abs(test_cindex - pkl_c) <= 1e-8
            )
            rows.append({
                "dataset": dataset,
                "study": study,
                "modality": modality_dir.name,
                "fold": fold,
                "checkpoint_epoch": checkpoint_epoch,
                "checkpoint_epoch_1based": None if checkpoint_epoch is None else checkpoint_epoch + 1,
                "protocol_epoch12": protocol_ok,
                "checkpoint_fallback_last": checkpoint_fallback,
                "n_best_events": len(best_epochs),
                "last_val_cindex_log": last_val_c,
                "val_result_cindex": val_cindex,
                "val_metrics_mixed": val_mixed,
                "test_cindex_log": log_test_c,
                "test_cindex_csv": test_cindex,
                "test_cindex_pkl_recomputed": pkl_c,
                "test_cindex_match_log": cindex_match,
                "test_cindex_match_pkl": pkl_match,
                "pkl_reason": pkl_reason,
                "pkl_metrics_cindex": pkl_metrics.get("cindex"),
                "pkl_metrics_cindex_ipcw": pkl_metrics.get("cindex_ipcw"),
                "test_cindex_ipcw": test_ipcw,
                "test_IBS": test_ibs,
                "test_iauc": test_iauc,
                "val_cindex_ipcw": val_ipcw,
                "val_IBS": val_ibs,
                "val_iauc": val_iauc,
                "ipcw_error_lines": ipcw_lines,
                "ipcw_errors_val": ipcw_counts["val"],
                "ipcw_errors_ambiguous_after_train_risk":
                    ipcw_counts["ambiguous_after_train_risk"],
                "ipcw_errors_test_after_start": ipcw_counts["test_after_start"],
                "test_BS_all_zero": test_bs_zero,
                "val_BS_all_zero": val_bs_zero,
                "metrics_invalid_reason": metrics_invalid_reason,
                "n_train": n_train,
                "n_val": n_val,
                "n_test": n_test,
                "val_test_overlap": val_test_overlap,
                "split_sha256": split_sha,
                "risk_sha256": risk_sha,
                "pkl_n": pkl_n,
                "checkpoint_sha256": ckpt_sha,
                "bank_fp": bank_fp,
                "n_fields": len(fields),
                "field_idx_n": len(field_idx) if isinstance(field_idx, list) else None,
                "onehot_snapshot_arg": onehot_snapshot,
                "onehot_fields_arg": onehot_fields,
                "onehot_fit_kind": fit_context.get("kind", ""),
                "onehot_fit_fold": fit_context.get("fold", ""),
                "onehot_fit_patients_sha256": fit_context.get("fit_patients_sha256", ""),
                "clinic_dir": clinic_dir,
                "run_dir": str(modality_dir.relative_to(ROOT)),
            })

columns = list(rows[0].keys()) if rows else []
with (OUT / "fold_audit.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "n_folds": len(rows),
    "n_tasks": len({(r["dataset"], r["modality"]) for r in rows}),
    "checkpoint_epoch_counts": {},
    "protocol_epoch12_ok": sum(1 for r in rows if r["protocol_epoch12"]),
    "checkpoint_fallback_last": sum(1 for r in rows if r["checkpoint_fallback_last"]),
    "val_metrics_mixed_folds": sum(1 for r in rows if r["val_metrics_mixed"]),
    "val_test_identical_folds": sum(1 for r in rows if r["val_test_overlap"] == r["n_val"] == r["n_test"]),
    "val_test_overlap_folds": sum(1 for r in rows if (r["val_test_overlap"] or 0) > 0),
    "test_cindex_log_mismatch": sum(1 for r in rows if not r["test_cindex_match_log"]),
    "test_cindex_pkl_mismatch": sum(1 for r in rows if not r["test_cindex_match_pkl"]),
    "ipcw_affected_tasks": {},
    "ipcw_fold_contexts": {"val_only": 0, "ambiguous_after_train_risk": 0,
                           "test_after_start": 0},
    "onehot_affected_cox_tasks": [],
}
epoch_counts = {}
for r in rows:
    key = str(r["checkpoint_epoch"])
    epoch_counts[key] = epoch_counts.get(key, 0) + 1
summary["checkpoint_epoch_counts"] = epoch_counts

ipcw_tasks = {}
for r in rows:
    if r["ipcw_error_lines"]:
        key = (r["dataset"], r["modality"])
        ipcw_tasks.setdefault(key, {"folds": [], "val_errors": 0,
                                    "ambiguous_after_train_risk": 0,
                                    "test_after_start": 0, "bad_metrics_folds": []})
        ipcw_tasks[key]["folds"].append(r["fold"])
        ipcw_tasks[key]["val_errors"] += r["ipcw_errors_val"]
        ipcw_tasks[key]["ambiguous_after_train_risk"] += r["ipcw_errors_ambiguous_after_train_risk"]
        ipcw_tasks[key]["test_after_start"] += r["ipcw_errors_test_after_start"]
        bad = (
            (r["test_cindex_ipcw"] == 0) or (isinstance(r["test_IBS"], float) and math.isnan(r["test_IBS"]))
            or (isinstance(r["test_iauc"], float) and math.isnan(r["test_iauc"]))
        )
        if bad:
            ipcw_tasks[key]["bad_metrics_folds"].append(r["fold"])
summary["ipcw_affected_tasks"] = {f"{k[0]}/{k[1]}": v for k, v in ipcw_tasks.items()}
summary["n_ipcw_affected_tasks"] = len(ipcw_tasks)

for r in rows:
    contexts = []
    if r["ipcw_errors_val"]:
        contexts.append("val_only")
    if r["ipcw_errors_ambiguous_after_train_risk"]:
        contexts.append("ambiguous_after_train_risk")
    if r["ipcw_errors_test_after_start"]:
        contexts.append("test_after_start")
    for c in contexts:
        summary["ipcw_fold_contexts"][c] += 1

cox_runs = sorted({(r["dataset"], r["modality"]) for r in rows
                   if r["modality"] == "clinic_cox"})
summary["onehot_affected_cox_tasks"] = [
    {"dataset": d, "modality": m,
     "onehot_snapshot_arg": any(r["onehot_snapshot_arg"] for r in rows if r["dataset"] == d and r["modality"] == m)}
    for d, m in cox_runs
]

(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"wrote {OUT/'fold_audit.csv'}")
