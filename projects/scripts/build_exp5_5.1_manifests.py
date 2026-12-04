#!/usr/bin/env python
"""Build reproducible experiment-five 5.1 manifests (single-field V vs P/G/PG).

The script is intentionally separate from the frozen ``src/multimodal`` code.
It fixes, per dataset, one patient support and one manifest:

* patients = formal RSTATE snapshot patients ∩ P case set ∩ G case set;
* field source support = V-observed patients ∩ that patient set;
* P = patient-level mean of all patches over all valid slides of the case
  (streamed file by file, float64 accumulation);
* G = the stored ``[4, 768]`` tensor flattened in token order to 3072;
* field V row = prompt-bank matrix row ``2*i+1`` for field ``i``;
* pairs = field vs P / G / PG, pair support = the field V support.

No labels, folds, outcomes, survival times or risk values are read into the
manifest.  The snapshot file *contains* such sections; they are stripped
before use and the manifest records only an explicit outcome-boundary flag.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYZER_ROOT = PROJECT_ROOT / "Clinic_Analyzer"
SRC_ROOT = PROJECT_ROOT / "src"
for path in (str(ANALYZER_ROOT), str(SRC_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from dataset_deployment.registry import get_dataset_config, infer_standard_paths  # noqa: E402
from multimodal.cli import _reject_outcomes  # noqa: E402

CASE_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-|$)", re.IGNORECASE)
STUDIES = ("tcga_kirc", "tcga_lihc", "tcga_luad", "tcga_lusc")
FORMAL_POOL_CSV = PROJECT_ROOT / "results" / "field_pool_inventory_20261202_RSTATE" / "formal_dp_pool.csv"
PROMPT_RELATIVE = Path(
    "field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate/rv2/formal/nofit/landmark_0"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_ids(values: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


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


def load_snapshot(path: Path) -> tuple[dict, dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    boundary = {
        "source_snapshot_contains_outcome_sections": any(key in raw for key in ("labels", "folds")),
        "outcome_sections_stripped_before_manifest": True,
        "outcome_values_used": False,
    }
    view = {key: value for key, value in raw.items() if key not in {"labels", "folds"}}
    return view, boundary


def scan_p_cases(p_dir: Path) -> tuple[dict[str, list[Path]], list[str]]:
    mapping: dict[str, list[Path]] = {}
    invalid: list[str] = []
    for path in sorted(p_dir.glob("*.pt")):
        match = CASE_RE.match(path.name)
        if not match:
            invalid.append(path.name)
            continue
        mapping.setdefault(match.group(1).upper(), []).append(path)
    return mapping, invalid


def scan_g_cases(g_dir: Path) -> tuple[dict[str, Path], list[str]]:
    mapping: dict[str, Path] = {}
    invalid: list[str] = []
    for path in sorted(g_dir.glob("*.pt")):
        stem = path.stem.upper()
        if not re.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", stem):
            invalid.append(path.name)
            continue
        mapping[stem] = path
    return mapping, invalid


def aggregate_p(case: str, paths: list[Path]) -> tuple[list[float], int, list[str]]:
    total: torch.Tensor | None = None
    patches = 0
    slides: list[str] = []
    for path in paths:
        tensor = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        if not torch.is_tensor(tensor):
            raise ValueError(f"P {path}: not a tensor ({type(tensor).__name__})")
        if tensor.ndim != 2 or tensor.shape[1] != 1024:
            raise ValueError(f"P {path}: expected [n,1024], got {tuple(tensor.shape)}")
        if tensor.shape[0] == 0:
            raise ValueError(f"P {path}: zero patches")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"P {path}: non-finite values")
        chunk = torch.sum(tensor, dim=0, dtype=torch.float64)
        total = chunk if total is None else total + chunk
        patches += int(tensor.shape[0])
        slides.append(path.stem)
        del tensor
    if total is None or patches == 0:
        raise ValueError(f"P case {case}: no slide payloads")
    mean = (total / patches).numpy()
    if not np.all(np.isfinite(mean)):
        raise ValueError(f"P case {case}: non-finite aggregated mean")
    return [float(value) for value in mean], patches, slides


def load_g(case: str, path: Path) -> list[float]:
    tensor = torch.load(path, map_location="cpu", weights_only=False)
    if not torch.is_tensor(tensor):
        raise ValueError(f"G {path}: not a tensor ({type(tensor).__name__})")
    if tuple(tensor.shape) != (4, 768):
        raise ValueError(f"G {path}: expected [4,768], got {tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"G {path}: non-finite values")
    flat = tensor.reshape(-1).to(torch.float64).tolist()
    if len(flat) != 3072:
        raise ValueError(f"G {path}: flattened dimension {len(flat)} != 3072")
    return [float(value) for value in flat]


def load_prompt_bank(
    bank_dir: Path,
    fields: list[str],
    snapshot_patients: set[str],
    manifest_patients: set[str],
) -> tuple[list[dict[str, list[float]]], np.ndarray, np.ndarray, dict]:
    index = json.loads((bank_dir / "field_index.json").read_text(encoding="utf-8"))
    if list(index.get("fields") or []) != fields:
        raise ValueError(f"{bank_dir}: field_index fields differ from snapshot field order")
    if int(index.get("embed_dim", -1)) != 512:
        raise ValueError(f"{bank_dir}: expected embed_dim 512, got {index.get('embed_dim')}")
    if index.get("row_layout", {}).get("rows_per_field") != 2:
        raise ValueError(f"{bank_dir}: expected rows_per_field=2")
    n_fields = len(fields)
    raw_support_all = np.zeros(n_fields, dtype=np.int64)
    raw_support_snapshot = np.zeros(n_fields, dtype=np.int64)
    vectors: list[dict[str, list[float]]] = [dict() for _ in range(n_fields)]
    pt_dir = bank_dir / "embeddings" / "pt"
    files = sorted(pt_dir.glob("*.pt"))
    seen: set[str] = set()
    for path in files:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"prompt {path}: expected dict, got {type(payload).__name__}")
        patient = str(payload.get("patient_id", ""))
        if not patient or patient != path.stem:
            raise ValueError(f"prompt {path}: patient_id {patient!r} does not match filename")
        seen.add(patient)
        matrix = payload["matrix"]
        mask = payload["mask"]
        v_mask = payload["v_mask"]
        if tuple(matrix.shape) != (2 * n_fields, 512):
            raise ValueError(f"prompt {path}: matrix shape {tuple(matrix.shape)}")
        if tuple(mask.shape) != (2 * n_fields,):
            raise ValueError(f"prompt {path}: mask shape {tuple(mask.shape)}")
        if tuple(v_mask.shape) != (n_fields,):
            raise ValueError(f"prompt {path}: v_mask shape {tuple(v_mask.shape)}")
        for i in range(n_fields):
            present = bool(v_mask[i])
            if bool(mask[2 * i + 1]) != present:
                raise ValueError(f"prompt {path}: mask/v_mask disagree for field {i}")
            row = matrix[2 * i + 1]
            if not present:
                if not bool((row == 0).all()):
                    raise ValueError(f"prompt {path}: missing V field {i} has a non-zero row")
                continue
            raw_support_all[i] += 1
            if patient in snapshot_patients:
                raw_support_snapshot[i] += 1
            if patient in manifest_patients:
                vectors[i][patient] = [float(value) for value in row]
    if not seen:
        raise ValueError(f"{bank_dir}: no prompt embedding files")
    info = {
        "path": str(bank_dir),
        "field_index_sha256": sha256_file(bank_dir / "field_index.json"),
        "prompt_files": len(files),
        "prompt_patients": len(seen),
        "embed_dim": int(index["embed_dim"]),
        "encoder": index.get("encoder", ""),
        "ckpt": index.get("ckpt", ""),
        "v_mask_rule": index.get("v_mask_rule", ""),
    }
    return vectors, raw_support_all, raw_support_snapshot, info


def validate_field_pool(display_name: str, fields: list[str]) -> dict:
    import pandas as pd

    frame = pd.read_csv(FORMAL_POOL_CSV)
    subset = frame[
        (frame["dataset"] == display_name)
        & (frame["in_formal_dp_pool"] == True)  # noqa: E712
        & (frame["category"].isin(["D", "P"]))
    ]
    pool_fields = [str(value) for value in subset["field_path"]]
    if set(pool_fields) != set(fields):
        missing = sorted(set(pool_fields) - set(fields))
        extra = sorted(set(fields) - set(pool_fields))
        raise ValueError(
            f"{display_name}: formal D/P pool mismatch; missing={missing[:10]} extra={extra[:10]}"
        )
    alias = {
        str(row["field_path"]): str(row["alias_of"])
        for _, row in subset.iterrows()
        if isinstance(row["alias_of"], str) and row["alias_of"]
    }
    return {
        "formal_pool_csv": str(FORMAL_POOL_CSV),
        "formal_pool_sha256": sha256_file(FORMAL_POOL_CSV),
        "formal_pool_fields": len(pool_fields),
        "alias_fields": alias,
    }


def build_manifest(study: str, out_root: Path, permutations: int, seed: int) -> dict:
    config = get_dataset_config(study)
    display = config.display_name
    paths = infer_standard_paths(study)
    p_dir = Path(paths["data_root_dir"])
    g_dir = Path(paths["gene_dir"])
    snapshot_path = (
        PROJECT_ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "formal" / display / "snapshot.json"
    )
    bank_dir = PROJECT_ROOT / "outputs" / display / PROMPT_RELATIVE

    snapshot, boundary = load_snapshot(snapshot_path)
    snapshot_patients = {str(value) for value in snapshot.get("patients") or []}
    fields = [str(value) for value in snapshot.get("fields") or {}]
    categories = {
        field: str(meta.get("category", ""))
        for field, meta in (snapshot.get("fields") or {}).items()
    }
    if not fields:
        raise ValueError(f"{display}: snapshot has no fields")
    if any(category not in {"D", "P"} for category in categories.values()):
        raise ValueError(f"{display}: formal snapshot contains non-D/P categories")
    pool_info = validate_field_pool(display, fields)

    p_map, p_invalid = scan_p_cases(p_dir)
    g_map, g_invalid = scan_g_cases(g_dir)
    if p_invalid or g_invalid:
        raise ValueError(f"{display}: invalid P/G filenames: {p_invalid[:5]} {g_invalid[:5]}")
    p_cases = set(p_map)
    g_cases = set(g_map)
    patients = sorted(snapshot_patients & p_cases & g_cases)
    if not patients:
        raise ValueError(f"{display}: empty frozen patient support")
    patient_set = set(patients)

    p_vectors: dict[str, list[float]] = {}
    p_rows: list[dict] = []
    for patient in patients:
        mean, patches, slides = aggregate_p(patient, p_map[patient])
        p_vectors[patient] = mean
        p_rows.append({
            "dataset": display,
            "case_id": patient,
            "n_slides": len(slides),
            "n_patches": patches,
            "slides": slides,
        })
    g_vectors: dict[str, list[float]] = {}
    for patient in patients:
        g_vectors[patient] = load_g(patient, g_map[patient])

    field_vectors, raw_all, raw_snapshot, bank_info = load_prompt_bank(
        bank_dir, fields, snapshot_patients, patient_set
    )

    sources: dict[str, dict] = {
        "P": {"vectors": p_vectors, "support": patients},
        "G": {"vectors": g_vectors, "support": patients},
    }
    support_rows: list[dict] = [
        {"dataset": display, "role": "P", "name": "P", "category": "", "alias_of": "",
         "n": len(patients), "support_sha256": sha256_ids(patients), "support_ids": patients,
         "raw_v_support_all_bank": "", "raw_v_support_snapshot": ""},
        {"dataset": display, "role": "G", "name": "G", "category": "", "alias_of": "",
         "n": len(patients), "support_sha256": sha256_ids(patients), "support_ids": patients,
         "raw_v_support_all_bank": "", "raw_v_support_snapshot": ""},
        {"dataset": display, "role": "PG", "name": "PG", "category": "", "alias_of": "",
         "n": len(patients), "support_sha256": sha256_ids(patients), "support_ids": patients,
         "raw_v_support_all_bank": "", "raw_v_support_snapshot": ""},
    ]
    family_id = f"{display}:V"
    pairs: list[dict] = []
    for index, field in enumerate(fields):
        support = sorted(field_vectors[index])
        sources[field] = {
            "vectors": {patient: field_vectors[index][patient] for patient in support},
            "support": support,
        }
        support_rows.append({
            "dataset": display,
            "role": "field_V",
            "name": field,
            "category": categories[field],
            "alias_of": pool_info["alias_fields"].get(field, ""),
            "n": len(support),
            "support_sha256": sha256_ids(support),
            "support_ids": support,
            "raw_v_support_all_bank": int(raw_all[index]),
            "raw_v_support_snapshot": int(raw_snapshot[index]),
        })
        for modality in ("P", "G", "PG"):
            pairs.append({
                "target": field,
                "source": modality,
                "support": support,
                "family_id": family_id,
                "target_channel": "V",
                "source_channel": modality,
                "target_members": [field],
                "source_members": ["P", "G"] if modality == "PG" else [modality],
            })

    metadata = {
        "schema": "exp5_5.1.manifest.v1",
        "dataset": display,
        "study": study,
        "channel": "V",
        "family_id": family_id,
        "support_rule": (
            "field support = V-observed patients (v_mask true) ∩ formal snapshot patients ∩ "
            "P case set ∩ G case set; pair support = field support; P/G/PG support = all manifest patients"
        ),
        "p_aggregation_rule": (
            "per case: equal-weight mean over all patches of all valid slides (sum in float64, "
            "streamed file by file); slides are registry P *.pt files whose TCGA case prefix matches"
        ),
        "g_flatten_rule": "stored [4,768] float32 tensor flattened with reshape(-1) in token order -> 3072",
        "v_row_rule": (
            "field i V vector = prompt matrix row 2*i+1; v_mask[i] (length n_fields) is true only "
            "when a real V value exists; missing V rows are zero and excluded"
        ),
        "outcome_boundary": boundary,
        "inputs": {
            "snapshot": {"path": str(snapshot_path), "sha256": sha256_file(snapshot_path),
                         "patients": len(snapshot_patients), "fields": len(fields)},
            "prompt_bank": bank_info,
            "formal_pool": {
                "path": str(FORMAL_POOL_CSV),
                "sha256": pool_info["formal_pool_sha256"],
                "formal_fields": pool_info["formal_pool_fields"],
            },
            "P": {"path": str(p_dir), "files": len(p_map), "cases": len(p_cases)},
            "G": {"path": str(g_dir), "files": len(g_map), "cases": len(g_cases)},
        },
        "counts": {
            "snapshot_patients": len(snapshot_patients),
            "p_cases": len(p_cases),
            "g_cases": len(g_cases),
            "manifest_patients": len(patients),
            "snapshot_without_p": len(snapshot_patients - p_cases),
            "snapshot_without_g": len(snapshot_patients - g_cases),
            "fields": len(fields),
            "pairs": len(pairs),
        },
        "snapshot_without_p_examples": sorted(snapshot_patients - p_cases)[:10],
        "snapshot_without_g_examples": sorted(snapshot_patients - g_cases)[:10],
        "field_categories": categories,
        "alias_fields": pool_info["alias_fields"],
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }
    payload: dict[str, Any] = {
        "patients": patients,
        "sources": sources,
        "joints": {"PG": {"members": ["P", "G"], "support": patients}},
        "pairs": pairs,
        "permutations": int(permutations),
        "seed": int(seed),
        "metadata": metadata,
    }
    _reject_outcomes(payload)
    dataset_dir = out_root / display
    manifest_path = dataset_dir / "manifest.json"
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    write_text(manifest_path, serialized)

    support_csv = dataset_dir / "build" / "support_summary.csv"
    write_csv(support_csv, support_rows)
    p_csv = dataset_dir / "build" / "p_aggregation.csv"
    write_csv(p_csv, p_rows)
    build_meta = {
        "dataset": display,
        "study": study,
        "channel": "V",
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_bytes": manifest_path.stat().st_size,
        "support_rule": metadata["support_rule"],
        "p_aggregation_rule": metadata["p_aggregation_rule"],
        "g_flatten_rule": metadata["g_flatten_rule"],
        "v_row_rule": metadata["v_row_rule"],
        "outcome_boundary": boundary,
        "inputs": metadata["inputs"],
        "counts": metadata["counts"],
        "dims": {"P": 1024, "G": 3072, "PG": 4096, "V": 512},
        "permutations": int(permutations),
        "seed": int(seed),
        "field_categories": categories,
        "alias_fields": pool_info["alias_fields"],
        "p_aggregation_ranges": {
            "n_slides_min": min(row["n_slides"] for row in p_rows),
            "n_slides_max": max(row["n_slides"] for row in p_rows),
            "n_patches_min": min(row["n_patches"] for row in p_rows),
            "n_patches_max": max(row["n_patches"] for row in p_rows),
        },
        "zero_support_fields": [
            row["name"] for row in support_rows if row["role"] == "field_V" and row["n"] == 0
        ],
        "software": metadata["software"],
    }
    write_json(dataset_dir / "build" / "build_meta.json", build_meta)
    fingerprints = {
        "inputs": {
            "snapshot": sha256_file(snapshot_path),
            "formal_pool_csv": sha256_file(FORMAL_POOL_CSV),
            "prompt_field_index": sha256_file(bank_dir / "field_index.json"),
        },
        "artifacts": {
            "manifest.json": sha256_file(manifest_path),
            "build/support_summary.csv": sha256_file(support_csv),
            "build/p_aggregation.csv": sha256_file(p_csv),
            "build/build_meta.json": sha256_file(dataset_dir / "build" / "build_meta.json"),
        },
    }
    write_json(dataset_dir / "build" / "fingerprints.json", fingerprints)
    return {
        "dataset": display,
        "patients": len(patients),
        "fields": len(fields),
        "pairs": len(pairs),
        "zero_support_fields": build_meta["zero_support_fields"],
        "manifest": str(manifest_path),
        "manifest_sha256": fingerprints["artifacts"]["manifest.json"],
        "manifest_bytes": manifest_path.stat().st_size,
    }


def build_validation_manifest(study: str, out_root: Path, permutations: int = 50,
                              seed: int = 0) -> dict:
    """Small real-data manifest with one full, one small, one empty field and a constant source."""
    config = get_dataset_config(study)
    display = config.display_name
    manifest_path = out_root / display / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    patients = list(payload["patients"])
    fields = [field for field in payload["metadata"]["field_categories"]]
    support_sizes = {
        field: len(payload["sources"][field]["support"]) for field in fields
    }
    full = max(fields, key=lambda field: support_sizes[field])
    positive = [field for field in fields if 0 < support_sizes[field] < support_sizes[full]]
    small = min(positive, key=lambda field: support_sizes[field]) if positive else full
    empty = next((field for field in fields if support_sizes[field] == 0), None)
    selected = [full] + ([small] if small != full else []) + ([empty] if empty else [])
    sources = {
        "P": payload["sources"]["P"],
        "G": payload["sources"]["G"],
        "CONST_VALIDATION": {"vectors": {patient: [1.0, 1.0] for patient in patients},
                             "support": patients},
    }
    for field in selected:
        sources[field] = payload["sources"][field]
    pairs = []
    for field in selected:
        support = list(payload["sources"][field]["support"])
        for modality in ("P", "G", "PG"):
            pairs.append({"target": field, "source": modality, "support": support,
                          "family_id": f"{display}:V:validation",
                          "target_channel": "V", "source_channel": modality,
                          "target_members": [field],
                          "source_members": ["P", "G"] if modality == "PG" else [modality]})
    pairs.append({"target": "CONST_VALIDATION", "source": "P", "support": patients,
                  "family_id": f"{display}:V:validation", "target_channel": "V",
                  "source_channel": "P", "target_members": ["CONST_VALIDATION"],
                  "source_members": ["P"]})
    validation = {
        "patients": patients,
        "sources": sources,
        "joints": {"PG": {"members": ["P", "G"], "support": patients}},
        "pairs": pairs,
        "permutations": int(permutations),
        "seed": int(seed),
        "metadata": {
            "schema": "exp5_5.1.validation.v1",
            "dataset": display,
            "channel": "V",
            "purpose": "shape, support-hash, outcome-key and constant/empty-support validation",
            "selected_fields": {
                "full_support": full,
                "small_positive_support": small if small != full else None,
                "empty_support": empty,
            },
            "support_sizes": {field: support_sizes[field] for field in selected},
            "outcome_boundary": payload["metadata"]["outcome_boundary"],
        },
    }
    _reject_outcomes(validation)
    path = out_root / display / "validation" / "manifest.json"
    write_text(path, json.dumps(validation, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return {"path": str(path), "selected_fields": validation["metadata"]["selected_fields"],
            "pairs": len(pairs), "support_sizes": validation["metadata"]["support_sizes"],
            "sha256": sha256_file(path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(STUDIES), choices=list(STUDIES))
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "results" / "experiment5_5.1_real_20261203")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-study", default="tcga_kirc", choices=list(STUDIES))
    args = parser.parse_args(argv)
    if args.permutations < 1:
        raise ValueError("--permutations must be positive")
    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    for study in args.datasets:
        result = build_manifest(study, out_root, args.permutations, args.seed)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))
    if args.validation_study in args.datasets:
        validation = build_validation_manifest(args.validation_study, out_root)
        write_json(out_root / get_dataset_config(args.validation_study).display_name
                   / "validation" / "validation_manifest_meta.json", validation)
        print(json.dumps({"validation": validation}, ensure_ascii=False))
    # Per-dataset build_meta.json is the canonical build record.  A combined
    # pipeline summary is produced by the post-processing step after all
    # dataset runs, so this builder does not write a shared root file (which
    # would make separate per-dataset invocations non-idempotent).
    print(json.dumps({"status": "complete", "out": str(out_root),
                      "permutations": args.permutations, "seed": args.seed,
                      "datasets": results}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
