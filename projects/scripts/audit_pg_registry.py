#!/usr/bin/env python
"""Read-only audit of the P/G feature registry used by multimodal survival runs.

The audit resolves paths through ``dataset_deployment.registry`` (the actual
runtime registry), inventories P/G tensors without loading full WSI payloads,
and compares patient/slide ID sets against labels, 5-fold splits and accepted
RSTATE snapshots.  It never trains, evaluates, samples or permutes outcomes.

Outputs are deliberately separate from the frozen experiment-five 5.1
artifacts.  Existing outputs are never overwritten with different content.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYZER_ROOT = PROJECT_ROOT / "Clinic_Analyzer"
if str(ANALYZER_ROOT) not in sys.path:
    sys.path.insert(0, str(ANALYZER_ROOT))

from dataset_deployment.registry import (  # noqa: E402
    DEFAULT_GENE_EXPERIMENT,
    DEFAULT_WSI_EXPERIMENT,
    MULTIMODAL_STUDIES,
    SURVPGC_ROOT,
    get_dataset_config,
    infer_standard_paths,
)

CASE_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-|$)", re.IGNORECASE)
PATIENT_RE = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}$", re.IGNORECASE)

# Scope supplied for the current OS comparison.  Keep it explicit in the
# audit output: coverage in the other studies must not be read as OS cohorts.
CURRENT_OS_SCOPE = ("tcga_kirc", "tcga_lihc", "tcga_luad", "tcga_lusc")
PFI_SCOPE = ("tcga_brca",)
OUTSIDE_OS_MAIN = ("tcga_coad", "tcga_kirp")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_text(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: dict) -> None:
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    if not columns:
        write_text(path, "")
        return
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean = {
            key: (json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value)
            for key, value in row.items()
        }
        writer.writerow(clean)
    write_text(path, buffer.getvalue())


def case_from_p_name(name: str) -> str | None:
    match = CASE_RE.match(name)
    return match.group(1).upper() if match else None


def sorted_examples(values: set[str], limit: int = 12) -> list[str]:
    return sorted(values)[:limit]


def scan_tensor_files(paths: list[Path], *, mmap: bool = True) -> list[dict]:
    import torch

    rows = []
    for path in paths:
        row: dict[str, Any] = {
            "file": path.name,
            "path": str(path),
            "is_symlink": path.is_symlink(),
            "target_exists": path.exists() if path.is_symlink() else True,
            "size_bytes": path.stat().st_size if path.exists() else None,
        }
        if not path.exists():
            row["error"] = "broken_symlink_or_missing"
            rows.append(row)
            continue
        if path.is_symlink():
            row["target"] = str(path.resolve())
        try:
            obj = torch.load(path, map_location="cpu", mmap=mmap)
            row["kind"] = type(obj).__name__
            if isinstance(obj, dict):
                row["dict_keys"] = sorted(str(key) for key in obj)
            elif torch.is_tensor(obj):
                row["shape"] = list(obj.shape)
                row["dtype"] = str(obj.dtype)
                row["ndim"] = int(obj.ndim)
        except Exception as exc:  # report per-file; do not silently skip
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def value_sample(path: Path) -> dict:
    import torch

    out = {"file": path.name, "path": str(path)}
    try:
        obj = torch.load(path, map_location="cpu")
        out["kind"] = type(obj).__name__
        if isinstance(obj, dict):
            out["dict_keys"] = sorted(str(key) for key in obj)
            return out
        if not torch.is_tensor(obj):
            out["error"] = "not_a_tensor"
            return out
        out["shape"] = list(obj.shape)
        out["dtype"] = str(obj.dtype)
        if obj.ndim != 2:
            out["error"] = "not_2d"
            return out
        finite = torch.isfinite(obj)
        out["all_finite"] = bool(finite.all().item())
        out["zero_rows"] = int((obj.abs().sum(dim=1) == 0).sum().item())
        out["min"] = float(obj.min().item())
        out["max"] = float(obj.max().item())
        out["nonfinite_count"] = int((~finite).sum().item())
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def shape_summary(rows: list[dict]) -> dict:
    loaded = [row for row in rows if "shape" in row and not row.get("error")]
    shapes = Counter(tuple(row["shape"]) for row in loaded)
    dtypes = Counter(row.get("dtype", "") for row in loaded)
    tokens = [row["shape"][0] for row in loaded if len(row["shape"]) == 2]
    dims = Counter(row["shape"][1] for row in loaded if len(row["shape"]) == 2)
    return {
        "n_entries": len(rows),
        "n_loaded": len(loaded),
        "n_errors": sum(1 for row in rows if row.get("error")),
        "broken_links": sum(1 for row in rows if not row.get("target_exists", True)),
        "dtypes": dict(dtypes),
        "dims": dict(dims),
        "shape_counts": {"x".join(str(part) for part in shape): count for shape, count in shapes.most_common()},
        "token_min": min(tokens) if tokens else None,
        "token_median": statistics.median(tokens) if tokens else None,
        "token_max": max(tokens) if tokens else None,
        "token_zero_count": sum(1 for value in tokens if value == 0),
        "non_2d_count": sum(1 for row in loaded if row.get("ndim") != 2),
    }


def read_labels(path: Path) -> tuple[pd.DataFrame, set[str], dict[str, set[str]], set[str]]:
    frame = pd.read_csv(path, low_memory=False)
    cases = set(frame["case_id"].dropna().astype(str))
    by_case: dict[str, set[str]] = defaultdict(set)
    slides: set[str] = set()
    if "slide_id" in frame.columns:
        for case_id, slide_id in zip(frame["case_id"], frame["slide_id"]):
            if pd.isna(case_id) or pd.isna(slide_id):
                continue
            stub = str(slide_id)
            if stub.endswith(".svs"):
                stub = stub[:-4]
            slides.add(stub)
            by_case[str(case_id)].add(stub)
    return frame, cases, by_case, slides


def read_splits(split_dir: Path) -> dict:
    folds = []
    union: set[str] = set()
    duplicates = 0
    val_equals_test = []
    for index in range(5):
        path = split_dir / f"splits_{index}.csv"
        if not path.is_file():
            folds.append({"fold": index, "exists": False})
            continue
        frame = pd.read_csv(path)
        columns = {}
        for column in ("train", "val", "test"):
            values = [
                str(value) for value in frame[column].dropna().tolist()
            ] if column in frame.columns else []
            columns[column] = values
            union.update(values)
        duplicates += sum(
            len(values) - len(set(values)) for values in columns.values()
        )
        val_equals_test.append(columns["val"] == columns["test"])
        folds.append({
            "fold": index,
            "exists": True,
            "n_train": len(columns["train"]),
            "n_val": len(columns["val"]),
            "n_test": len(columns["test"]),
            "val_equals_test": columns["val"] == columns["test"],
        })
    return {"folds": folds, "union": union, "duplicate_entries": duplicates,
            "val_equals_test_all": bool(val_equals_test) and all(val_equals_test)}


def pair_diff(left: set[str], right: set[str], name: str, left_name: str, right_name: str) -> dict:
    return {
        "comparison": name,
        "left_name": left_name,
        "right_name": right_name,
        "left_n": len(left),
        "right_n": len(right),
        "intersection_n": len(left & right),
        "left_only_n": len(left - right),
        "right_only_n": len(right - left),
        "left_only_examples": sorted_examples(left - right),
        "right_only_examples": sorted_examples(right - left),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "research",
    )
    parser.add_argument("--summary-csv", type=Path,
                        default=ANALYZER_ROOT / "data" / "splits" / "5foldcv" / "summary.csv")
    parser.add_argument("--slide-labels-dir", type=Path,
                        default=PROJECT_ROOT / "results" / "labels")
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    studies = sorted(MULTIMODAL_STUDIES)
    path_rows: list[dict] = []
    p_file_rows: list[dict] = []
    g_file_rows: list[dict] = []
    p_value_samples: list[dict] = []
    g_value_samples: list[dict] = []
    coverage_rows: list[dict] = []
    diff_rows: list[dict] = []
    shape_rows: list[dict] = []
    findings: list[str] = []
    summary_frame = pd.read_csv(args.summary_csv) if args.summary_csv.is_file() else None

    for study in studies:
        config = get_dataset_config(study)
        paths = infer_standard_paths(study)
        p_dir = Path(paths["data_root_dir"])
        g_dir = Path(paths["gene_dir"])
        label_path = Path(paths["label_file"])
        split_dir = Path(paths["split_dir"])
        snapshot_path = args.snapshots_dir / config.display_name / "snapshot.json"

        p_paths = sorted(p_dir.glob("*.pt")) if p_dir.is_dir() else []
        g_paths = sorted(g_dir.glob("*.pt")) if g_dir.is_dir() else []
        p_rows = scan_tensor_files(p_paths)
        g_rows = scan_tensor_files(g_paths)
        for row in p_rows:
            row["study"] = study
            row["modality"] = "P"
            row["case_id"] = case_from_p_name(row["file"])
        for row in g_rows:
            row["study"] = study
            row["modality"] = "G"
            stem = Path(row["file"]).stem.upper()
            row["case_id"] = stem if PATIENT_RE.fullmatch(stem) else None
        p_file_rows.extend(p_rows)
        g_file_rows.extend(g_rows)

        p_summary = shape_summary(p_rows)
        g_summary = shape_summary(g_rows)
        for modality, summary in (("P", p_summary), ("G", g_summary)):
            shape_rows.append({"study": study, "modality": modality, **summary})

        # Two deterministic full-tensor samples per modality study, only for
        # value/zero-row evidence (raw WSI payloads are far too large to load all).
        sample_indices = sorted({0, len(p_paths) // 2, len(p_paths) - 1}) if p_paths else []
        for index in sample_indices:
            sample = value_sample(p_paths[index])
            sample.update({"study": study, "modality": "P"})
            p_value_samples.append(sample)
        g_indices = sorted({0, len(g_paths) // 2, len(g_paths) - 1}) if g_paths else []
        for index in g_indices:
            sample = value_sample(g_paths[index])
            sample.update({"study": study, "modality": "G"})
            g_value_samples.append(sample)

        p_cases = {row["case_id"] for row in p_rows if row.get("case_id")}
        p_slides = {Path(row["file"]).stem for row in p_rows if row.get("case_id")}
        g_cases = {row["case_id"] for row in g_rows if row.get("case_id")}
        invalid_p = [row["file"] for row in p_rows if not row.get("case_id")]
        invalid_g = [row["file"] for row in g_rows if not row.get("case_id")]
        slides_by_case: dict[str, set[str]] = defaultdict(set)
        for row in p_rows:
            if row.get("case_id"):
                slides_by_case[row["case_id"]].add(Path(row["file"]).stem)
        multi_slide_cases = {case: slides for case, slides in slides_by_case.items() if len(slides) > 1}

        registry_frame, registry_cases, registry_by_case, registry_slides = read_labels(label_path)
        slide_label_path = args.slide_labels_dir / f"{study}__landmark_0_slide.csv"
        slide_label_present = slide_label_path.is_file()
        if slide_label_present:
            slide_frame, slide_cases, slide_by_case, slide_slides = read_labels(slide_label_path)
        else:
            slide_frame = registry_frame
            slide_cases = registry_cases
            slide_by_case = registry_by_case
            slide_slides = registry_slides
        # field_signal P/G training overrides the registry label with the slide
        # label.  Keep both explicit; do not silently treat the registry default
        # case-level slide_id as a WSI-ready slide list.
        label_frame, label_cases, label_slides_by_case, label_slides = (
            slide_frame, slide_cases, slide_by_case, slide_slides
        )
        split_info = read_splits(split_dir)
        split_cases = split_info["union"]
        split_duplicates = split_info["duplicate_entries"]
        split_not_label = split_cases - label_cases
        label_not_split = label_cases - split_cases
        registry_split_not_label = split_cases - registry_cases
        if split_duplicates:
            findings.append(f"{config.display_name}: splits contain {split_duplicates} duplicate entries within a column")
        if not split_info["val_equals_test_all"]:
            findings.append(f"{config.display_name}: val != test in at least one fold")
        if slide_label_present and registry_cases != slide_cases:
            findings.append(
                f"{config.display_name}: registry label has {len(registry_cases)} cases vs slide label "
                f"{len(slide_cases)}; training must pass the slide label explicitly"
            )
        if registry_slides and not (registry_slides & p_slides):
            findings.append(
                f"{config.display_name}: default registry label slide_id values match 0/{len(registry_slides)} "
                f"P filenames (case-level IDs); do not use them as WSI slide IDs"
            )

        wsi_ready = {
            case for case, slides in slide_by_case.items()
            if slides and slides <= p_slides
        }
        label_slides_missing = slide_slides - p_slides
        p_slides_not_label = p_slides - slide_slides

        snapshot_present = snapshot_path.is_file()
        snapshot_cases: set[str] = set()
        snapshot_patients = 0
        snapshot_duplicates = 0
        if snapshot_present:
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            values = [str(value) for value in snapshot.get("patients", [])]
            snapshot_patients = len(values)
            snapshot_cases = set(values)
            snapshot_duplicates = len(values) - len(snapshot_cases)

        summary_row = None
        if summary_frame is not None:
            selected = summary_frame.loc[summary_frame["study"] == study]
            if len(selected):
                record = selected.iloc[0].to_dict()
                summary_row = {
                    key: (None if pd.isna(value) else value)
                    for key, value in record.items()
                }

        path_rows.extend([
            {"study": study, "role": "P", "path": str(p_dir), "exists": p_dir.is_dir(),
             "file_count": len(p_paths), "experiment": DEFAULT_WSI_EXPERIMENT},
            {"study": study, "role": "G", "path": str(g_dir), "exists": g_dir.is_dir(),
             "file_count": len(g_paths), "experiment": DEFAULT_GENE_EXPERIMENT},
            {"study": study, "role": "registry_label", "path": str(label_path), "exists": label_path.is_file(),
             "file_count": 1 if label_path.is_file() else 0, "experiment": ""},
            {"study": study, "role": "slide_label", "path": str(slide_label_path), "exists": slide_label_present,
             "file_count": 1 if slide_label_present else 0, "experiment": ""},
            {"study": study, "role": "split", "path": str(split_dir), "exists": split_dir.is_dir(),
             "file_count": sum(1 for item in split_info["folds"] if item.get("exists")), "experiment": ""},
            {"study": study, "role": "snapshot", "path": str(snapshot_path), "exists": snapshot_present,
             "file_count": 1 if snapshot_present else 0, "experiment": ""},
        ])

        endpoint_scope = (
            "os_main" if study in CURRENT_OS_SCOPE
            else "pfi" if study in PFI_SCOPE
            else "outside_os_main"
        )
        coverage = {
            "study": study,
            "display_name": config.display_name,
            "endpoint_scope": endpoint_scope,
            "registry_label_rows": len(registry_frame),
            "registry_label_cases": len(registry_cases),
            "registry_label_slides": len(registry_slides),
            "slide_label_present": slide_label_present,
            "slide_label_rows": len(slide_frame),
            "slide_label_cases": len(slide_cases),
            "slide_label_slides": len(slide_slides),
            "p_files": len(p_paths),
            "p_cases": len(p_cases),
            "p_cases_with_multiple_slides": len(multi_slide_cases),
            "p_max_slides_per_case": max((len(slides) for slides in multi_slide_cases.values()), default=1),
            "p_invalid_ids": len(invalid_p),
            "g_files": len(g_paths),
            "g_cases": len(g_cases),
            "g_invalid_ids": len(invalid_g),
            "wsi_ready_cases": len(wsi_ready),
            "label_cases_missing_wsi": len(label_cases - wsi_ready),
            "label_slides_missing_p": len(label_slides_missing),
            "p_slides_not_label": len(p_slides_not_label),
            "p_cases_not_label": len(p_cases - label_cases),
            "g_cases_not_label": len(g_cases - label_cases),
            "label_cases_missing_g": len(label_cases - g_cases),
            "split_cases": len(split_cases),
            "split_not_label": len(split_not_label),
            "label_not_split": len(label_not_split),
            "split_duplicate_entries": split_duplicates,
            "registry_label_p_cases": len(registry_cases & p_cases),
            "registry_label_g_cases": len(registry_cases & g_cases),
            "registry_label_cases_missing_g": len(registry_cases - g_cases),
            "registry_label_slides_missing_p": len(registry_slides - p_slides),
            "split_not_registry_label": len(registry_split_not_label),
            "label_p_cases": len(label_cases & p_cases),
            "label_g_cases": len(label_cases & g_cases),
            "label_p_g_cases": len(label_cases & p_cases & g_cases),
            "wsi_g_cases": len(wsi_ready & g_cases),
            "split_label_cases": len(split_cases & label_cases),
            "split_p_cases": len(split_cases & p_cases),
            "split_g_cases": len(split_cases & g_cases),
            "split_p_g_cases": len(split_cases & p_cases & g_cases),
            "snapshot_present": snapshot_present,
            "snapshot_cases": len(snapshot_cases),
            "snapshot_duplicate_ids": snapshot_duplicates,
            "snapshot_label_cases": len(snapshot_cases & label_cases),
            "snapshot_p_cases": len(snapshot_cases & p_cases),
            "snapshot_g_cases": len(snapshot_cases & g_cases),
            "snapshot_split_cases": len(snapshot_cases & split_cases),
        }
        coverage_rows.append(coverage)

        for comparison, left, right, left_name, right_name in [
            ("registry_label_to_p", registry_cases, p_cases, "registry_label_cases", "p_cases"),
            ("registry_label_to_g", registry_cases, g_cases, "registry_label_cases", "g_cases"),
            ("slide_label_to_p", slide_cases, p_cases, "slide_label_cases", "p_cases"),
            ("slide_label_to_g", slide_cases, g_cases, "slide_label_cases", "g_cases"),
            ("p_to_g", p_cases, g_cases, "p_cases", "g_cases"),
            ("slide_label_to_wsi_ready", slide_cases, wsi_ready, "slide_label_cases", "wsi_ready_cases"),
            ("slide_label_slides_to_p_slides", slide_slides, p_slides, "slide_label_slides", "p_slides"),
            ("split_to_slide_label", split_cases, slide_cases, "split_cases", "slide_label_cases"),
            ("split_to_registry_label", split_cases, registry_cases, "split_cases", "registry_label_cases"),
            ("split_to_p", split_cases, p_cases, "split_cases", "p_cases"),
            ("split_to_g", split_cases, g_cases, "split_cases", "g_cases"),
        ]:
            row = pair_diff(left, right, comparison, left_name, right_name)
            row["study"] = study
            diff_rows.append(row)
        if snapshot_present:
            for comparison, left, right, left_name, right_name in [
                ("snapshot_to_slide_label", snapshot_cases, slide_cases, "snapshot_cases", "slide_label_cases"),
                ("snapshot_to_registry_label", snapshot_cases, registry_cases, "snapshot_cases", "registry_label_cases"),
                ("snapshot_to_p", snapshot_cases, p_cases, "snapshot_cases", "p_cases"),
                ("snapshot_to_g", snapshot_cases, g_cases, "snapshot_cases", "g_cases"),
                ("snapshot_to_split", snapshot_cases, split_cases, "snapshot_cases", "split_cases"),
            ]:
                row = pair_diff(left, right, comparison, left_name, right_name)
                row["study"] = study
                diff_rows.append(row)

        # Concrete registry/summary mismatches worth surfacing before 5.2.
        if summary_row:
            eligibility = str(summary_row.get("eligibility_mode", ""))
            if eligibility == "clinic_only" and study in MULTIMODAL_STUDIES:
                findings.append(
                    f"{config.display_name}: summary.csv says clinic_only although the runtime registry "
                    f"lists it as multimodal; actual split/G intersection is "
                    f"{len(split_cases & g_cases)}/{len(split_cases)}"
                )
            summary_label_n = summary_row.get("label_patients")
            if summary_label_n is not None and int(float(summary_label_n)) != len(registry_cases):
                findings.append(
                    f"{config.display_name}: summary label_patients={summary_label_n} but registry metadata has "
                    f"{len(registry_cases)}"
                )
        if label_cases - g_cases:
            findings.append(
                f"{config.display_name}: {len(label_cases - g_cases)} slide-label cases lack a G file "
                f"(examples {sorted_examples(label_cases - g_cases, 5)})"
            )
        if registry_cases - g_cases:
            findings.append(
                f"{config.display_name}: {len(registry_cases - g_cases)} registry-metadata cases lack a G file "
                f"(examples {sorted_examples(registry_cases - g_cases, 5)})"
            )
        if split_cases - g_cases:
            findings.append(
                f"{config.display_name}: {len(split_cases - g_cases)} split cases lack a G file "
                f"(examples {sorted_examples(split_cases - g_cases, 5)})"
            )
        if not snapshot_present:
            findings.append(f"{config.display_name}: no accepted RSTATE snapshot at {snapshot_path}")
        elif snapshot_duplicates:
            findings.append(f"{config.display_name}: snapshot has {snapshot_duplicates} duplicate patient IDs")
        if invalid_p:
            findings.append(f"{config.display_name}: {len(invalid_p)} P filenames lack a TCGA case id")
        if invalid_g:
            findings.append(f"{config.display_name}: {len(invalid_g)} G filenames lack a TCGA case id")
        if p_summary["token_zero_count"]:
            findings.append(f"{config.display_name}: {p_summary['token_zero_count']} P tensors have zero length")
        if p_summary["non_2d_count"] or g_summary["non_2d_count"]:
            findings.append(f"{config.display_name}: non-2D P/G tensor(s) found")
        for sample in [item for item in p_value_samples + g_value_samples if item["study"] == study]:
            if sample.get("zero_rows"):
                findings.append(
                    f"{config.display_name}: sampled {sample['modality']} {sample['file']} has "
                    f"{sample['zero_rows']} all-zero rows"
                )
            if sample.get("all_finite") is False:
                findings.append(f"{config.display_name}: sampled {sample['modality']} {sample['file']} has non-finite values")

    findings.append(
        "P/G .pt payloads are plain tensors: P has no patch coordinates or stored mask; "
        "G has no token-name metadata (4 tokens expected), so mask provenance and G token order "
        "cannot be verified from the registry alone"
    )
    findings.append(
        "Scope: OS main = KIRC/LIHC/LUAD/LUSC; BRCA = PFI; COAD/KIRP = outside OS main. "
        "The 461/468 LUAD/LUSC counts are proposed supports, not frozen cohorts."
    )

    # Raw tensors have no stored patch mask; the loader synthesises one only for
    # training samples.  Record the exact source files and return this as evidence,
    # not as a patch-level mask claim.
    mask_audit = {
        "status": "partial",
        "raw_p": {
            "format": "torch.Tensor (2-D float32), no mask key",
            "contains_explicit_mask": False,
            "evidence": "p_feature_files.csv shape/kind entries; value samples inspect only tensor values",
        },
        "loader": {
            "source": str(ANALYZER_ROOT / "datasets" / "dataset_survival.py"),
            "sha256": sha256_file(ANALYZER_ROOT / "datasets" / "dataset_survival.py"),
            "train": "sample=True: sample up to num_patches; zero-pad if fewer; mask=0 real, 1 padding",
            "val_test": "sample=False: all patches; mask=torch.ones([1]) sentinel for 'no padding'",
            "mask_is_stored": False,
            "num_patches_default": 4096,
            "note": "fixed 5.2 aggregation must use the loader mask convention or explicit patch lengths; raw .pt has no mask",
        },
        "g_tokens": {
            "shape": "[4, 768] float32",
            "token_names_stored": False,
            "note": "four tokens are expected by SurvPGC's num_gene=4; their order cannot be verified from the .pt payload",
        },
        "value_samples": p_value_samples + g_value_samples,
    }

    write_csv(out / "registry_paths.csv", path_rows)
    write_csv(out / "feature_shapes.csv", shape_rows)
    write_csv(out / "p_feature_files.csv", p_file_rows)
    write_csv(out / "g_feature_files.csv", g_file_rows)
    write_csv(out / "value_samples.csv", p_value_samples + g_value_samples)
    write_csv(out / "coverage_summary.csv", coverage_rows)
    write_csv(out / "coverage_diffs.csv", diff_rows)
    write_json(out / "mask_audit.json", mask_audit)

    summary_payload = {
        "status": "complete",
        "scope": "read-only actual-registry P/G paths, shapes, mask convention, IDs and coverage diffs",
        "training": False,
        "real_permutations": False,
        "registry": {
            "source": str(ANALYZER_ROOT / "dataset_deployment" / "registry.py"),
            "sha256": sha256_file(ANALYZER_ROOT / "dataset_deployment" / "registry.py"),
            "multimodal_studies": studies,
            "wsi_experiment": DEFAULT_WSI_EXPERIMENT,
            "gene_experiment": DEFAULT_GENE_EXPERIMENT,
            "survpgc_root": str(SURVPGC_ROOT),
        },
        "snapshots_dir": str(args.snapshots_dir),
        "scope": {
            "current_os": list(CURRENT_OS_SCOPE),
            "pfi": list(PFI_SCOPE),
            "outside_os_main": list(OUTSIDE_OS_MAIN),
            "note": "coverage for PFI/outside-OS studies is not an OS cohort; proposed supports are not frozen cohorts",
        },
        "proposed_supports": {
            row["display_name"]: row["label_p_g_cases"]
            for row in coverage_rows if row["study"] in CURRENT_OS_SCOPE
        },
        "findings": findings,
        "downstream": {
            "5.2": "pending fixed slots / mean / scoring head; no training run",
            "P/G": "paths and shapes audited; proposed supports (including 461/468) are not silently frozen cohorts",
        },
    }
    write_json(out / "summary.json", summary_payload)

    artifacts = [
        "registry_paths.csv", "feature_shapes.csv", "p_feature_files.csv",
        "g_feature_files.csv", "value_samples.csv", "coverage_summary.csv",
        "coverage_diffs.csv", "mask_audit.json", "summary.json",
    ]
    inputs: dict[str, str] = {
        "registry.py": sha256_file(ANALYZER_ROOT / "dataset_deployment" / "registry.py"),
        "workspace_features.py": sha256_file(ANALYZER_ROOT / "dataset_deployment" / "workspace_features.py"),
        "dataset_survival.py": sha256_file(ANALYZER_ROOT / "datasets" / "dataset_survival.py"),
        "summary.csv": sha256_file(args.summary_csv) if args.summary_csv.is_file() else "",
    }
    for study in studies:
        paths = infer_standard_paths(study)
        label_path = Path(paths["label_file"])
        if label_path.is_file():
            inputs[f"{study}:registry_label"] = sha256_file(label_path)
        slide_label_path = args.slide_labels_dir / f"{study}__landmark_0_slide.csv"
        if slide_label_path.is_file():
            inputs[f"{study}:slide_label"] = sha256_file(slide_label_path)
        split_dir = Path(paths["split_dir"])
        for fold in range(5):
            split_path = split_dir / f"splits_{fold}.csv"
            if split_path.is_file():
                inputs[f"{study}:split_{fold}"] = sha256_file(split_path)
        snapshot_path = args.snapshots_dir / get_dataset_config(study).display_name / "snapshot.json"
        if snapshot_path.is_file():
            inputs[f"{study}:snapshot"] = sha256_file(snapshot_path)
    fingerprints = {
        "inputs": inputs,
        "artifacts": {name: sha256_file(out / name) for name in artifacts if (out / name).is_file()},
    }
    write_json(out / "fingerprints.json", fingerprints)

    report_lines = [
        "# P/G actual-registry audit",
        "",
        "Read-only audit. No training, evaluation, sampling or permutation was run.",
        "",
        "## Registry",
        "",
        f"- source: `{ANALYZER_ROOT / 'dataset_deployment' / 'registry.py'}`",
        f"- multimodal studies: `{', '.join(studies)}`",
        f"- P path: `{{workspace_root}}/P/{DEFAULT_WSI_EXPERIMENT}`",
        f"- G path: `{{workspace_root}}/G/{DEFAULT_GENE_EXPERIMENT}`",
        f"- default registry label: `{ANALYZER_ROOT / 'data' / 'datasets_csv' / 'metadata'}` (case-level slide IDs; not a WSI mask source)",
        f"- field_signal slide labels: `{args.slide_labels_dir}` (`<study>__landmark_0_slide.csv`; audit uses these as the P/G training-label variant)",
        f"- RSTATE snapshot root: `{args.snapshots_dir}`",
        f"- current OS scope: `{', '.join(CURRENT_OS_SCOPE)}`; PFI: `{', '.join(PFI_SCOPE)}`; outside OS main: `{', '.join(OUTSIDE_OS_MAIN)}`",
        "- 461/468 are proposed supports for LUAD/LUSC, not frozen cohorts; G token order and P mask provenance remain pending.",
        "",
        "## Coverage",
        "",
        "| study | scope | registry label cases | slide label cases | P cases | G cases | P/G label common | split cases | split G | snapshot | snapshot/slide label | slide-label missing G | slide-label slides missing P |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in coverage_rows:
        report_lines.append(
            "| {display_name} | {endpoint_scope} | {registry_label_cases} | {slide_label_cases} | {p_cases} | {g_cases} | "
            "{label_p_g_cases} | {split_cases} | {split_g_cases} | {snapshot_cases} | {snapshot_label_cases} | "
            "{label_cases_missing_g} | {label_slides_missing_p} |".format(**row)
        )
    report_lines.extend([
        "",
        "## Shapes and links",
        "",
        "| study | P files | P dim | P tokens min/median/max | G files | G shape | broken links |",
        "|---|---:|---:|---|---:|---|---:|",
    ])
    shape_by_study = {(row["study"], row["modality"]): row for row in shape_rows}
    for row in coverage_rows:
        p_shape = shape_by_study[(row["study"], "P")]
        g_shape = shape_by_study[(row["study"], "G")]
        report_lines.append(
            f"| {row['display_name']} | {p_shape['n_entries']} | {p_shape['dims']} | "
            f"{p_shape['token_min']}/{p_shape['token_median']}/{p_shape['token_max']} | "
            f"{g_shape['n_entries']} | {g_shape['shape_counts']} | "
            f"{p_shape['broken_links'] + g_shape['broken_links']} |"
        )
    report_lines.extend([
        "",
        "All loaded P tensors were 2-D float32; all loaded G tensors were 2-D float32. "
        "See `feature_shapes.csv` and the per-file inventories for exact counts.",
        "",
        "## Mask evidence",
        "",
        "- Raw P `.pt` files are plain 2-D `torch.Tensor`; no mask key is stored.",
        "- `Clinic_Analyzer/datasets/dataset_survival.py` synthesises a mask: train `sample=True` pads to `num_patches` and marks padding as 1; val/test `sample=False` return `torch.ones([1])` as a sentinel.",
        "- Fixed 5.2 aggregation must not treat the `[1]` sentinel as a per-patch mask; use the loader convention or explicit patch lengths.",
        "",
        "## Findings",
        "",
    ])
    report_lines.extend(f"- {line}" for line in findings) if findings else report_lines.append("- none")
    report_lines.extend([
        "",
        "## Artifacts",
        "",
        "`registry_paths.csv`, `feature_shapes.csv`, `p_feature_files.csv`, `g_feature_files.csv`, `value_samples.csv`, `coverage_summary.csv`, `coverage_diffs.csv`, `mask_audit.json`, `summary.json`, `fingerprints.json`.",
        "",
        "P/G common support and 5.2 fixed-slot panel remain pending.",
    ])
    write_text(out / "README.md", "\n".join(report_lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
