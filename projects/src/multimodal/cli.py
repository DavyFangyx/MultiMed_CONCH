"""Staged CLI for experiment five 5.1: fixed representations and kernel stats."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .relations import (
    NotEstimable,
    Source,
    joint_kernel,
    rbf_kernel,
    relation_row,
)

OUTCOME_KEYS = {"label", "labels", "fold", "folds", "risk", "risks",
                "event", "events", "time", "times", "survival",
                "survival_time", "survival_months", "censorship", "censor",
                "censor_status", "vital_status"}
def _reject_outcomes(value: Any, path: str = "manifest") -> None:
    if isinstance(value, dict):
        patient_keys = path.endswith(".vectors")
        for key, item in value.items():
            name = str(key).lower()
            if name in OUTCOME_KEYS and not patient_keys:
                raise ValueError(f"{path}: outcome key {key!r} is not allowed in 5.1 input")
            _reject_outcomes(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_outcomes(item, f"{path}[{index}]")


def _write_text(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: dict) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2,
                                 allow_nan=False, default=list) + "\n")


def _write_bytes(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() == data:
            return
        raise FileExistsError(f"refusing to overwrite different existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        _write_text(path, "")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean = {key: (json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value)
                 for key, value in row.items()}
        writer.writerow(clean)
    _write_text(path, buffer.getvalue())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_from(name: str, payload: dict, patients: list[str]) -> Source:
    vectors = payload.get("vectors")
    if not isinstance(vectors, dict):
        raise ValueError(f"source {name}: vectors must be a patient mapping")
    if "support" not in payload:
        raise ValueError(f"source {name}: support must be declared explicitly")
    return Source.from_mapping(name, patients, vectors, support=payload["support"])


def _kernel_or_reason(sources: dict[str, Source], name: str):
    try:
        return rbf_kernel(sources[name]), None
    except NotEstimable as exc:
        return None, str(exc)


def run_relations(manifest_path: Path, out: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _reject_outcomes(manifest)
    patients = [str(pid) for pid in manifest.get("patients") or []]
    if not patients:
        raise ValueError("manifest.patients is required")
    patient_set = set(patients)

    def checked_support(values: Any, label: str) -> list[str]:
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{label}: support must be a list of patient IDs")
        ids = [str(value) for value in values]
        if any(not value for value in ids):
            raise ValueError(f"{label}: support contains an empty patient ID")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{label}: support contains duplicate patient IDs")
        unknown = sorted(set(ids) - patient_set)
        if unknown:
            raise ValueError(f"{label}: support contains unknown patients: {unknown[:20]}")
        return ids

    sources_payload = manifest.get("sources") or {}
    if not sources_payload:
        raise ValueError("manifest.sources is required")
    pairs = manifest.get("pairs") or []
    if not pairs:
        raise ValueError("manifest.pairs is required")
    sources = {name: _source_from(name, payload, patients) for name, payload in sources_payload.items()}
    kernels: dict[str, Any] = {}
    kernel_errors: dict[str, str] = {}
    for name in sources:
        kernel, reason = _kernel_or_reason(sources, name)
        if kernel is None:
            kernel_errors[name] = reason or "not estimable"
        else:
            kernels[name] = kernel
    joints = manifest.get("joints") or {}
    for name, spec in joints.items():
        members = [str(member) for member in (spec.get("members") or [])]
        support = spec.get("support")
        if support is not None:
            support = checked_support(support, f"joint {name}")
        if not members:
            raise ValueError(f"joint {name}: members list is empty")
        unknown = [member for member in members if member not in sources]
        if unknown:
            raise ValueError(f"joint {name}: unknown members {unknown}")
        missing = [member for member in members if member not in kernels]
        if missing:
            kernel_errors[name] = f"joint members not estimable: {missing}"
            continue
        try:
            kernels[name] = joint_kernel([kernels[member] for member in members], name, support=support)
        except NotEstimable as exc:
            kernel_errors[name] = str(exc)

    known = set(sources) | set(joints)
    for pair in pairs:
        for key in ("target", "source"):
            value = str(pair.get(key, ""))
            if value not in known:
                raise ValueError(f"pair references unknown kernel {key}={value!r}")

    permutations = int(manifest.get("permutations", 200))
    seed = int(manifest.get("seed", 0))
    if permutations < 1:
        raise ValueError("manifest.permutations must be positive")
    rows = []
    for pair in pairs:
        target = str(pair["target"])
        source_name = str(pair["source"])
        support = pair.get("support")
        if support is not None:
            support = checked_support(support, f"pair {target}-{source_name}")
        if target not in kernels or source_name not in kernels:
            reason = kernel_errors.get(target) or kernel_errors.get(source_name) or "kernel not estimable"
            skipped_support = sorted(support) if support is not None else []
            rows.append({
                "target": target, "source": source_name, "status": "not_estimable",
                "reason": reason, "n": len(skipped_support),
                "support_ids": skipped_support,
                "support_sha256": (hashlib.sha256("\n".join(skipped_support).encode()).hexdigest()
                                   if skipped_support else ""),
                "target_members": [str(x) for x in pair.get("target_members") or
                                   (kernels[target].members if target in kernels else [target])],
                "source_members": [str(x) for x in pair.get("source_members") or
                                   (kernels[source_name].members if source_name in kernels else [source_name])],
                "target_channel": str(pair.get("target_channel", "")),
                "source_channel": str(pair.get("source_channel", "")),
                "hsic": None, "cka": None, "p_value": None,
                "family_id": str(pair.get("family_id", "")),
            })
            continue
        row = relation_row(
            kernels[target], kernels[source_name],
            permutations=permutations, seed=seed,
            family_id=str(pair.get("family_id", "")),
            target_members=[str(x) for x in pair.get("target_members") or kernels[target].members],
            source_members=[str(x) for x in pair.get("source_members") or kernels[source_name].members],
            target_channel=str(pair.get("target_channel", "")),
            source_channel=str(pair.get("source_channel", "")),
            support=support,
        )
        rows.append(row)

    supports = {
        "patients": {"n": len(patients), "sha256": hashlib.sha256("\n".join(patients).encode()).hexdigest()},
        "sources": {},
        "joints": {},
    }
    for name, source in sources.items():
        kernel = kernels.get(name)
        entry = {
            "support_ids": sorted(source.support),
            "support_n": len(source.support),
            "support_sha256": hashlib.sha256("\n".join(sorted(source.support)).encode()).hexdigest(),
            "dim": source.dim,
            "status": "ok" if kernel else "not_estimable",
            "bandwidth": list(kernel.bandwidth) if kernel else [],
            "bandwidth_fit_support_sha256": kernel.bandwidth_fit_support_sha256 if kernel else "",
            "bandwidth_rule": kernel.bandwidth_rule if kernel else "",
        }
        if kernel is None:
            entry["reason"] = kernel_errors.get(name, "")
        supports["sources"][name] = entry
    for name in joints:
        if name in kernels:
            supports["joints"][name] = {
                "support_ids": sorted(kernels[name].support),
                "support_n": len(kernels[name].support),
                "support_sha256": hashlib.sha256("\n".join(sorted(kernels[name].support)).encode()).hexdigest(),
                "members": list(kernels[name].members),
                "dims": list(kernels[name].dims),
                "bandwidth": list(kernels[name].bandwidth),
                "bandwidth_fit_support_sha256": kernels[name].bandwidth_fit_support_sha256,
                "bandwidth_rule": kernels[name].bandwidth_rule,
            }
        else:
            supports["joints"][name] = {"status": "not_estimable", "reason": kernel_errors.get(name, "")}

    status = "complete" if all(row.get("status") == "ok" for row in rows) else "partial"
    payload = {
        "status": status,
        "seed": seed,
        "permutations": permutations,
        "n_patients": len(patients),
        "memory_estimate_bytes_per_kernel": len(patients) ** 2 * 8,
        "sources": {name: {"n": len(source.support), "dim": source.dim} for name, source in sources.items()},
        "joints": {name: {"n": len(kernels[name].support), "members": list(kernels[name].members)}
                   for name in joints if name in kernels},
        "kernel_errors": kernel_errors,
        "rows": rows,
        "manifest_sha256": _sha256(manifest_path),
    }
    _write_csv(out / "relations.csv", rows)
    _write_json(out / "relations.json", payload)
    _write_json(out / "supports.json", supports)
    heatmap_path = _write_heatmap(out, rows)

    code_root = Path(__file__).resolve().parent
    artifacts = {}
    for name in ("relations.json", "relations.csv", "supports.json",
                 heatmap_path.name, "heatmap_status.json"):
        path = out / name
        if path.is_file():
            artifacts[name] = _sha256(path)
    fingerprints = {
        "manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path)},
        "code": {
            "relations.py": _sha256(code_root / "relations.py"),
            "cli.py": _sha256(code_root / "cli.py"),
        },
        "artifacts": artifacts,
    }
    _write_json(out / "fingerprints.json", fingerprints)
    return {"status": status, "rows": len(rows), "out": str(out),
            "not_estimable": sum(1 for row in rows if row.get("status") != "ok")}


def _write_heatmap(out: Path, rows: list[dict]) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        path = out / "heatmap_status.json"
        _write_json(path, {"status": "not_applicable", "reason": f"matplotlib unavailable: {exc}"})
        return path

    ok = [row for row in rows if row.get("status") == "ok"]
    if not ok:
        path = out / "heatmap_status.json"
        _write_json(path, {"status": "not_applicable", "reason": "no estimable rows"})
        return path

    def label(role: str, row: dict) -> str:
        channel = str(row.get(f"{role}_channel", "")) or "-"
        support = str(row.get("support_sha256", ""))[:8]
        return f"{row[role]}[{channel}]@{support}"

    targets = list(dict.fromkeys(label("target", row) for row in ok))
    sources = list(dict.fromkeys(label("source", row) for row in ok))
    matrix = np.full((len(targets), len(sources)), np.nan)
    cells: dict[tuple[int, int], int] = {}
    duplicate_cells = 0
    for row in ok:
        key = (targets.index(label("target", row)), sources.index(label("source", row)))
        if key in cells:
            duplicate_cells += 1
        cells[key] = cells.get(key, 0) + 1
        matrix[key] = float(row["hsic"])
    fig, ax = plt.subplots(figsize=(max(4, len(sources) * 0.9), max(3, len(targets) * 0.7)))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(sources)))
    ax.set_xticklabels(sources, rotation=45, ha="right")
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels(targets)
    ax.set_title("HSIC (biased); label includes channel and frozen-support hash")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    import io

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    path = out / "relations_heatmap.png"
    _write_bytes(path, buffer.getvalue())
    _write_json(out / "heatmap_status.json", {
        "status": "complete",
        "path": path.name,
        "targets": targets,
        "sources": sources,
        "cells": len(ok),
        "duplicate_cells": duplicate_cells,
        "label_rule": "name[channel]@support_sha256[:8]",
    })
    return path


def synthetic_smoke(out: Path, n: int = 60, permutations: int = 100) -> dict:
    ids = [f"S{i:03d}" for i in range(n)]
    a = (np.arange(n) % 2).astype(float)
    b = ((np.arange(n) // 2) % 2).astype(float)
    x = np.logical_xor(a, b).astype(float)
    manifest = {
        "patients": ids,
        "sources": {
            "A": {"vectors": {pid: [float(a[i])] for i, pid in enumerate(ids)}, "support": ids},
            "B": {"vectors": {pid: [float(b[i])] for i, pid in enumerate(ids)}, "support": ids},
            "X": {"vectors": {pid: [float(x[i])] for i, pid in enumerate(ids)}, "support": ids},
        },
        "joints": {"AB": {"members": ["A", "B"], "support": ids}},
        "pairs": [
            {"target": "X", "source": "A", "family_id": "smoke", "target_channel": "X", "source_channel": "A"},
            {"target": "X", "source": "B", "family_id": "smoke", "target_channel": "X", "source_channel": "B"},
            {"target": "X", "source": "AB", "family_id": "smoke", "target_channel": "X", "source_channel": "AB"},
        ],
        "permutations": permutations,
        "seed": 0,
    }
    manifest_path = out / "smoke_manifest.json"
    _write_json(manifest_path, manifest)
    result = run_relations(manifest_path, out)
    relations = json.loads((out / "relations.json").read_text(encoding="utf-8"))
    rows = relations["rows"]
    payload = {
        "status": result["status"],
        "n": n,
        "single_source_hsic": {row["source"]: row.get("hsic") for row in rows[:2]},
        "joint_hsic": rows[2].get("hsic") if len(rows) > 2 else None,
        "rows": rows,
        "relations_status": relations["status"],
        "relations_command": "python -m multimodal.cli --stage relations --manifest smoke_manifest.json --out .",
    }
    _write_json(out / "smoke.json", payload)
    hashes = {name: _sha256(out / name) for name in (
        "smoke_manifest.json", "relations.json", "relations.csv", "supports.json",
        "relations_heatmap.png", "heatmap_status.json", "smoke.json")
        if (out / name).is_file()}
    code_root = Path(__file__).resolve().parent
    _write_json(out / "smoke_fingerprints.json", {
        "manifest": {"path": manifest_path.name, "sha256": hashes["smoke_manifest.json"]},
        "code": {"relations.py": _sha256(code_root / "relations.py"),
                 "cli.py": _sha256(code_root / "cli.py")},
        "artifacts": hashes,
    })
    return payload


def inventory(snapshots_dir: Path, out: Path) -> dict:
    rows = []
    for path in sorted(snapshots_dir.glob("*/snapshot.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        # The file contains outcomes; strip them before any 5.1 computation.
        view = {key: value for key, value in raw.items() if key not in {"labels", "folds"}}
        patients = [str(pid) for pid in view.get("patients") or []]
        fields = [str(field) for field in view.get("fields") or {}]
        nodes = view.get("nodes") or {}
        for field in fields:
            node = nodes.get(field) or {}
            r_states = node.get("R") or {}
            v_values = node.get("V") or {}
            r_unique = sorted({str(state) for state in r_states.values()})
            rows.append({
                "dataset": view.get("dataset", path.parent.name),
                "field": field,
                "patients": len(patients),
                "r_support": len(r_states),
                "r_states": len(r_unique),
                "v_support": len(v_values),
                "r_only": len(v_values) == 0,
                "v_only": len(r_states) == 0,
                "category": (view.get("fields") or {}).get(field, {}).get("category", ""),
                "outcome_used": False,
            })
    if not rows:
        raise FileNotFoundError(f"no */snapshot.json under {snapshots_dir}")
    _write_csv(out / "encoding_coverage.csv", rows)
    project = Path(__file__).resolve().parents[2]
    source_candidates = {
        "rna_raw": project / "Clinic_Analyzer" / "datasets_csv" / "raw_rna_data",
        "rna_combined": project / "Clinic_Analyzer" / "datasets_csv" / "raw_rna_data" / "combine",
        "feature_manifests": project / "Clinic_Analyzer" / "datasets_csv" / "feature_manifests",
        "pathway_compositions": project / "Clinic_Analyzer" / "datasets_csv" / "pathway_compositions",
        "wsi_flat": project.parent.parent / "wsis_flat",
        "wsi_flat_lung": project.parent.parent / "wsis_flat_lung",
        "field_signal_07": project / "outputs" / "field_signal" / "07_modality_background",
    }
    source_scan = {}
    for name, path in source_candidates.items():
        if path.exists():
            files = sorted(p for p in path.rglob("*") if p.is_file())
            source_scan[name] = {"path": str(path), "exists": True,
                                 "files": len(files), "examples": [str(p) for p in files[:5]]}
        else:
            source_scan[name] = {"path": str(path), "exists": False, "files": 0, "examples": []}
    payload = {
        "status": "partial",
        "snapshots_dir": str(snapshots_dir),
        "datasets": len({row["dataset"] for row in rows}),
        "field_rows": len(rows),
        "r_only_rows": sum(1 for row in rows if row["r_only"]),
        "outcome_boundary": {
            "labels_folds_present_in_source_file": True,
            "labels_folds_stripped_before_processing": True,
            "outcome_used": False,
        },
        "clinic_note": "511 clinic R/V units are not CONCH encodings; P/G feature coverage is not verified",
        "source_scan": source_scan,
        "note": "read-only coverage; P/G shapes, patch masks, IDs and support diffs still need explicit views",
    }
    _write_json(out / "coverage_summary.json", payload)
    _write_json(out / "source_scan.json", source_scan)
    code_root = Path(__file__).resolve().parent
    snapshot_hashes = {str(path): _sha256(path) for path in sorted(snapshots_dir.glob("*/snapshot.json"))}
    _write_json(out / "fingerprints.json", {
        "inputs": {"snapshots": snapshot_hashes},
        "code": {"relations.py": _sha256(code_root / "relations.py"),
                 "cli.py": _sha256(code_root / "cli.py")},
        "artifacts": {name: _sha256(out / name) for name in
                      ("encoding_coverage.csv", "coverage_summary.json", "source_scan.json")
                      if (out / name).is_file()},
    })
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("relations", "smoke", "inventory"), required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--snapshots-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == "relations":
        result = run_relations(args.manifest, args.out)
    elif args.stage == "smoke":
        result = synthetic_smoke(args.out)
    else:
        result = inventory(args.snapshots_dir, args.out)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("status") == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
