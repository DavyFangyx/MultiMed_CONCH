#!/usr/bin/env python
"""Run experiment-five quantized structure (route two), CPU only.

One manifest + one research snapshot per dataset.  Each dataset runs in its
own subprocess (``--one`` mode) so a failure in one cancer cannot stop the
others.  No labels, folds, outcomes, survival models or GPU are used.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
DISPLAY = {
    "tcga_kirc": "TCGA-KIRC",
    "tcga_lihc": "TCGA_LIHC",
    "tcga_luad": "TCGA-LUAD",
    "tcga_lusc": "TCGA-LUSC",
}
DEFAULT_MANIFEST_ROOT = PROJECT_ROOT / "results" / "experiment5_5.1_real_20261203"
DEFAULT_SNAPSHOT_ROOT = PROJECT_ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "research"
KS = (5, 3, 10)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload) -> None:
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        write_text(path, "")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: (json.dumps(row[key], ensure_ascii=False)
                               if isinstance(row.get(key), (list, dict)) else row.get(key))
                         for key in columns})
    write_text(path, buffer.getvalue())


def run_dataset(study: str, out_root: Path, threads: int, ks=KS) -> dict:
    display = DISPLAY[study]
    manifest_path = DEFAULT_MANIFEST_ROOT / display / "manifest.json"
    snapshot_path = DEFAULT_SNAPSHOT_ROOT / display / "snapshot.json"
    dataset_dir = out_root / display
    log_path = dataset_dir / "logs" / "run.log"
    started = utc_now()
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"started_utc={started}\n")
        handle.write(f"manifest={manifest_path}\n")
        handle.write(f"snapshot={snapshot_path}\n")
        handle.write(f"ks={list(ks)}\n")
        handle.flush()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["OPENBLAS_NUM_THREADS"] = str(threads)
        command = [sys.executable, str(Path(__file__)), "--one", study,
                   "--out-root", str(out_root), "--threads", str(threads),
                   "--ks", *[str(k) for k in ks]]
        proc = subprocess.run(command, cwd=str(PROJECT_ROOT), env=env,
                              stdout=handle, stderr=subprocess.STDOUT, text=True)
    duration = time.time() - t0
    finished = utc_now()
    stdout = log_path.read_text(encoding="utf-8")
    try:
        message = json.loads(stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        message = {}
    status = "completed" if proc.returncode == 0 else "failed"
    record = {
        "dataset": display, "study": study, "status": status,
        "returncode": proc.returncode,
        "cli_status": message.get("status", ""),
        "edges": message.get("edges", ""),
        "started_utc": started, "finished_utc": finished,
        "duration_seconds": round(duration, 3), "threads": threads,
        "command": " ".join(command), "log": str(log_path), "out": str(dataset_dir),
    }
    write_json(dataset_dir / "run_status.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DISPLAY), choices=list(DISPLAY))
    parser.add_argument("--out-root", type=Path,
                        default=PROJECT_ROOT / "results" / "experiment5_quantized_structure_20261207")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--ks", nargs="+", type=int, default=list(KS))
    parser.add_argument("--one", default=None, choices=list(DISPLAY))
    args = parser.parse_args(argv)
    if args.one:
        return run_one(args.one, args.out_root, args.threads, tuple(args.ks))
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_dataset, study, args.out_root, args.threads, tuple(args.ks)): study
                   for study in args.datasets}
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    records.sort(key=lambda item: item["dataset"])
    summary = {
        "status": "complete" if all(item["status"] == "completed" for item in records) else "failed",
        "started_utc": min(item["started_utc"] for item in records),
        "finished_utc": max(item["finished_utc"] for item in records),
        "wall_seconds_max": max(item["duration_seconds"] for item in records),
        "workers": args.workers,
        "threads_per_worker": args.threads,
        "ks": list(args.ks),
        "datasets": records,
    }
    write_json(args.out_root / "run_status.json", summary)
    print(json.dumps({"status": summary["status"], "out": str(args.out_root / "run_status.json"),
                      "wall_seconds_max": summary["wall_seconds_max"]}, ensure_ascii=False))
    return 0 if summary["status"] == "complete" else 1


def run_one(study: str, out_root: Path, threads: int, ks: tuple[int, ...]) -> int:
    import numpy as np
    sys.path.insert(0, str(SRC))
    from field_graph.quantized_multimodal import (
        build_quantized_structure,
        quantize_modality,
        restrict_snapshot_to_cohort,
    )

    display = DISPLAY[study]
    manifest_path = DEFAULT_MANIFEST_ROOT / display / "manifest.json"
    snapshot_path = DEFAULT_SNAPSHOT_ROOT / display / "snapshot.json"
    dataset_dir = out_root / display
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    manifest_patients = [str(pid) for pid in manifest["patients"]]
    cohort_rule = {
        "cohort": "frozen experiment-five 5.1 manifest patients (formal snapshot ∩ P case set ∩ G case set)",
        "manifest": str(manifest_path),
        "manifest_patients": len(manifest_patients),
        "snapshot": str(snapshot_path),
        "snapshot_patients": len(snapshot.get("patients") or []),
    }
    restricted = restrict_snapshot_to_cohort(snapshot, manifest_patients, cohort_rule)
    patients = [str(pid) for pid in restricted["patients"]]
    if set(patients) != set(manifest_patients):
        raise ValueError(f"{display}: restricted cohort disagrees with manifest patients")
    manifest_meta = manifest.get("metadata") or {}
    quantizers = {}
    for modality in ("P", "G"):
        vectors = manifest["sources"][modality]["vectors"]
        missing = sorted(set(patients) - set(vectors))
        if missing:
            raise ValueError(f"{display}: {modality} vectors missing for {missing[:10]}")
        matrix = np.asarray([vectors[pid] for pid in patients], dtype=float)
        quantizers[modality] = quantize_modality(patients, matrix, ks)
    result = build_quantized_structure(restricted, quantizers)

    summary_without_labels = {
        modality: {
            "pca": quantizers[modality]["pca"],
            "kmeans": {k: {key: value for key, value in kmeans.items() if key != "labels"}
                       for k, kmeans in quantizers[modality]["kmeans"].items()},
        } for modality in ("P", "G")
    }
    write_json(dataset_dir / "build" / "pca_kmeans.json", summary_without_labels)

    category_rows = []
    for pid in patients:
        row = {"patient": pid}
        for modality in ("P", "G"):
            for k_str, kmeans in quantizers[modality]["kmeans"].items():
                row[f"{modality}_k{k_str}"] = int(kmeans["labels"][pid])
        category_rows.append(row)
    write_csv(dataset_dir / "build" / "categories.csv", category_rows)

    anomalies = []
    for modality in ("P", "G"):
        for k_str, kmeans in quantizers[modality]["kmeans"].items():
            if not kmeans["converged"]:
                anomalies.append(f"{modality}_k{k_str}: k-means did not converge in "
                                 f"{kmeans['n_iter']} iterations")
            if kmeans["n_clusters_actual"] < kmeans["k"]:
                anomalies.append(f"{modality}_k{k_str}: actual clusters "
                                 f"{kmeans['n_clusters_actual']} < k={kmeans['k']}")
            if kmeans["cluster_sizes"] and min(kmeans["cluster_sizes"]) < 5:
                anomalies.append(f"{modality}_k{k_str}: minimum cluster size "
                                 f"{min(kmeans['cluster_sizes'])} < 5")
    build_meta = {
        "dataset": display, "study": study,
        "manifest": str(manifest_path),
        "snapshot": str(snapshot_path),
        "cohort": cohort_rule,
        "snapshot_patients": len(snapshot.get("patients") or []),
        "cohort_patients": len(patients),
        "dropped_snapshot_patients": sorted(set(map(str, snapshot.get("patients") or [])) - set(patients)),
        "patients_order_rule": "research snapshot order restricted to the manifest cohort; set equality with manifest patients verified",
        "fields": len(restricted.get("fields") or {}),
        "ks": list(ks),
        "dims": {"P": quantizers["P"]["pca"]["dim"], "G": quantizers["G"]["pca"]["dim"]},
        "pca_variance_floor": 0.95,
        "anomalies": anomalies,
        "manifest_metadata_counts": manifest_meta.get("counts", {}),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
    }
    write_json(dataset_dir / "build" / "build_meta.json", build_meta)

    edge_total = 0
    for k_str, structure in result["per_k"].items():
        target = dataset_dir / f"k{k_str}"
        for key in ("nodes", "edges", "equivalence_classes", "derivation_edges",
                    "missing_pairs", "missing_blocks", "center_fingerprints"):
            rows = structure[key]
            defaults = {"nodes": ["node"], "edges": ["source", "target"],
                        "equivalence_classes": ["class_id", "nodes", "support_id"],
                        "derivation_edges": ["source", "target", "source_class", "target_class"],
                        "missing_pairs": ["left", "right"], "missing_blocks": ["block_id", "fields"],
                        "center_fingerprints": ["source", "target", "s", "s_tss_to_field"]}
            if rows:
                write_csv(target / (key + ".csv"), rows)
            else:
                write_text(target / (key + ".csv"), ",".join(defaults[key]) + "\n")
        write_json(target / "supports.json", structure["supports"])
        write_json(target / "structure.json", {key: structure[key] for key in structure
                                               if key not in {"supports", "nodes", "edges"}})
        edge_total += len(structure["edges"])
    clinical = result["clinical"]
    clinical_dir = dataset_dir / "clinical"
    for key in ("nodes", "edges", "equivalence_classes", "derivation_edges",
                "missing_pairs", "missing_blocks", "center_fingerprints"):
        rows = clinical[key]
        defaults = {"nodes": ["node"], "edges": ["source", "target"],
                    "equivalence_classes": ["class_id", "nodes", "support_id"],
                    "derivation_edges": ["source", "target", "source_class", "target_class"],
                    "missing_pairs": ["left", "right"], "missing_blocks": ["block_id", "fields"],
                    "center_fingerprints": ["source", "target", "s", "s_tss_to_field"]}
        if rows:
            write_csv(clinical_dir / (key + ".csv"), rows)
        else:
            write_text(clinical_dir / (key + ".csv"), ",".join(defaults[key]) + "\n")
    write_json(clinical_dir / "supports.json", clinical["supports"])
    write_json(clinical_dir / "structure.json",
               {key: clinical[key] for key in clinical
                if key not in {"supports", "nodes", "edges", "patients"}})
    status = {"status": "complete", "dataset": display, "patients": len(patients),
              "edges": edge_total, "anomalies": anomalies,
              "clinical_edges": len(clinical["edges"]),
              "pca_components": {"P": quantizers["P"]["pca"]["n_components"],
                                 "G": quantizers["G"]["pca"]["n_components"]},
              "out": str(dataset_dir)}
    write_json(dataset_dir / "summary.json", status)
    print(json.dumps(status, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
