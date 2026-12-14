#!/usr/bin/env python3
"""Build the 32-cancer x 5-fold CONCH prompt banks for MLP/SNN/Cox.

The ordinary ``banks_no_parent`` fold banks are the source of truth for the
per-fold scalar field list, readout column list, patients and inventory
provenance.  This script:

1. builds one patient x column state cache per dataset (the expensive
   object-row aggregation runs once, not once per fold/view);
2. collects every unique R/V sentence across all banks and encodes them once
   with the official fixed-128 CONCH layout on one physical GPU (5/6/7 only);
3. invokes the standard ``build_inventory_field_bank.py prompt`` entry per bank
   with the state/sentence caches, so every bank follows the approved builder
   and every new bank uses the fixed-128 layout.

It does not train, does not modify the ordinary banks, and writes only under
``results/conch_banks_20261213`` plus a temporary cache directory.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402

from field_graph.conch_readout import (  # noqa: E402
    build_column_prompt_view_from_states,
    build_scalar_prompt_view,
    collect_view_sentences,
    load_conch_readout_templates,
)
from field_graph.data import load_snapshot  # noqa: E402
from field_graph.patient_readout import patient_readout_content  # noqa: E402
from field_graph.prediction import (  # noqa: E402
    _resolve_field_template,
    encode_prompt_sentences,
)
from discovery.field_bank import load_field_bank_template  # noqa: E402
from discovery.field_bank_spec import field_label  # noqa: E402

BANK_ROOT = ROOT / "results" / "main_pipeline_reconnect_20261212" / "banks_no_parent"
SNAPSHOT_ROOT = ROOT / "results" / "main_pipeline_32cancers_20261211" / "snapshots" / "research_content_fix2"
OUT_ROOT = ROOT / "results" / "conch_banks_20261213"
TEMPLATE_PATH = ROOT / "templates" / "conch" / "conch_readout_templates.json"
BUILDER = ROOT / "scripts" / "build_inventory_field_bank.py"


def _scalar_resolver(snapshot: dict[str, Any]):
    cfg = load_field_bank_template(snapshot["dataset"], landmark_tag="landmark_0")

    def resolve(field: str):
        template, convert, source, _spec = _resolve_field_template(field, cfg)
        if "{value}" in template:
            v_template = template
        elif "{}" in template:
            v_template = template.replace("{}", "{value}", 1)
        else:
            raise ValueError(f"scalar template for {field!r} has no value placeholder: {template!r}")
        return {
            "speech": field_label(field),
            "r_template": "The record status of the {speech} is {state}.",
            "v_template": v_template,
            "convert": convert,
            "template_source": source,
        }

    return resolve


def _collect_specs(datasets: list[str], folds: list[int], views: list[str],
                   out_root: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for dataset in datasets:
        for fold in folds:
            for view in views:
                folder = f"fold{fold}" + ("_r3" if view == "r_only" else "")
                bank_dir = BANK_ROOT / dataset / folder
                bank_index = bank_dir / "field_index.json"
                readout_index = bank_dir / "groups_readout" / "readout_index.json"
                if not bank_index.is_file() or not readout_index.is_file():
                    specs.append({
                        "dataset": dataset, "fold": fold, "view": view,
                        "bank_index": str(bank_index), "readout_index": str(readout_index),
                        "error": "bank index or readout index missing",
                    })
                    continue
                bank = json.loads(bank_index.read_text(encoding="utf-8"))
                readout = json.loads(readout_index.read_text(encoding="utf-8"))
                scalar_fields = [str(field) for field in
                                 (bank.get("formal_view_fields") or bank.get("fields") or [])]
                columns = [column for column in (readout.get("columns") or [])
                           if str(column.get("component_category")) in {"D", "P"}]
                if not scalar_fields and not columns:
                    specs.append({"dataset": dataset, "fold": fold, "view": view,
                                  "error": "bank has no formal scalar fields or D/P columns"})
                    continue
                specs.append({
                    "dataset": dataset, "fold": fold, "view": view,
                    "bank_index": str(bank_index), "readout_index": str(readout_index),
                    "scalar_fields": scalar_fields,
                    "columns": columns,
                    "column_ids": [str(column["id"]) for column in columns],
                    "patients": [str(pid) for pid in (bank.get("patients") or [])],
                    "out_dir": str(out_root / dataset / folder),
                    "error": "",
                })
    return specs


def _build_state_cache(dataset: str, specs: list[dict[str, Any]], snapshot: dict[str, Any],
                       cache_dir: Path) -> tuple[str, dict[str, Any]]:
    """One patient x union-column state cache per dataset."""
    union: dict[str, dict[str, Any]] = {}
    patients: list[str] = []
    for spec in specs:
        if spec.get("error"):
            continue
        for column in spec.get("columns") or []:
            union.setdefault(str(column["id"]), column)
        for pid in spec.get("patients") or []:
            if pid not in patients:
                patients.append(pid)
    # A column only needs its descriptor metadata; nodes are not required.
    encoder = {"columns": list(union.values()), "dataset": dataset}
    states: dict[str, dict[str, Any]] = {}
    for index, pid in enumerate(patients, start=1):
        content = patient_readout_content(encoder, snapshot, pid)
        states[pid] = {str(row["id"]): row for row in content}
        if index % 200 == 0:
            print(f"[state] {dataset}: {index}/{len(patients)} patients", flush=True)
    cache_path = cache_dir / f"{dataset}.pkl"
    with cache_path.open("wb") as handle:
        pickle.dump(states, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return str(cache_path), states


def _collect_bank_sentences(spec: dict[str, Any], snapshot: dict[str, Any],
                            states: dict[str, Any], templates: dict[str, Any],
                            resolver) -> set[str]:
    scalar_view = (build_scalar_prompt_view(
        snapshot, spec["patients"], templates, fields=spec["scalar_fields"],
        template_resolver=resolver) if spec["scalar_fields"] else None)
    column_view = (build_column_prompt_view_from_states(
        states, spec["columns"], spec["patients"], templates,
        dataset=spec["dataset"]) if spec["columns"] else None)
    return collect_view_sentences([scalar_view, column_view], r_only=False)


def _write_sentence_cache(sentences: set[str], by_sentence: dict[str, list[float]],
                          lengths: dict[str, int], checkpoint: str, device: str,
                          cache_dir: Path) -> Path:
    sentence_list = sorted(sentences)
    out = cache_dir / "sentence_cache"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sentences.json").write_text(
        json.dumps(sentence_list, ensure_ascii=False) + "\n", encoding="utf-8")
    np.save(out / "vectors.npy",
            np.asarray([by_sentence[sentence] for sentence in sentence_list], dtype=np.float32))
    (out / "lengths.json").write_text(
        json.dumps({sentence: int(lengths.get(sentence, 0)) for sentence in sentence_list},
                   ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "checkpoint": checkpoint, "device": device, "token_limit": 127,
        "n_sentences": len(sentence_list),
        "max_tokens": max(lengths.values()) if lengths else 0,
        "encoding_layout": "fixed-128 (127 tokens + CLS, embed_cls=True)",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _run_builder(spec: dict[str, Any], cache_path: str, sentence_cache: Path,
                 overwrite: bool) -> dict[str, Any]:
    command = [
        sys.executable, str(BUILDER), "prompt",
        "--dataset", spec["dataset"],
        "--snapshot", str(SNAPSHOT_ROOT / spec["dataset"] / "snapshot.json"),
        "--readout-index", spec["readout_index"],
        "--bank-index", spec["bank_index"],
        "--out", spec["out_dir"],
        "--scalar-pool", "formal",
        "--readout-categories", "D,P",
        "--readout-columns", ",".join(spec["column_ids"]),
        "--state-cache", cache_path,
        "--sentence-cache", str(sentence_cache),
        "--device", "cpu",
    ]
    if spec["view"] == "r_only":
        command.append("--r-only")
    if overwrite:
        command.append("--overwrite")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(ROOT / "src")
    started = time.time()
    proc = subprocess.run(command, cwd=str(ROOT), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"status": "error", "returncode": proc.returncode,
                "stderr": proc.stderr[-2000:], "stdout": proc.stdout[-1000:],
                "elapsed_sec": round(time.time() - started, 1)}
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        payload = {}
    return {"status": "encoded", "returncode": 0, "payload": payload,
            "stderr": proc.stderr[-500:], "elapsed_sec": round(time.time() - started, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=None,
                        help="comma-separated dataset subset; default all TCGA banks")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--views", default="full,r_only")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/conch_banks_20261213_cache"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reuse-sentence-cache", action="store_true")
    args = parser.parse_args(argv)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    datasets = ([value.strip() for value in args.datasets.split(",") if value.strip()]
                if args.datasets else sorted(
                    path.name for path in BANK_ROOT.iterdir()
                    if path.is_dir() and path.name.startswith("TCGA")))
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    views = [value.strip() for value in args.views.split(",") if value.strip()]
    specs = _collect_specs(datasets, folds, views, out_root)
    valid_specs = [spec for spec in specs if not spec.get("error")]
    print(json.dumps({"datasets": len(datasets), "specs": len(specs),
                      "valid_specs": len(valid_specs)}, ensure_ascii=False), flush=True)

    templates = load_conch_readout_templates(TEMPLATE_PATH)
    all_sentences: set[str] = set()
    cache_paths: dict[str, str] = {}
    for dataset in datasets:
        dataset_specs = [spec for spec in valid_specs if spec["dataset"] == dataset]
        if not dataset_specs:
            continue
        snapshot = load_snapshot(SNAPSHOT_ROOT / dataset / "snapshot.json")
        cache_path, states = _build_state_cache(dataset, dataset_specs, snapshot, args.cache_dir)
        cache_paths[dataset] = cache_path
        resolver = _scalar_resolver(snapshot)
        for spec in dataset_specs:
            all_sentences.update(_collect_bank_sentences(
                spec, snapshot, states, templates, resolver))
        print(f"[sentences] {dataset}: total unique so far {len(all_sentences)}", flush=True)

    sentence_cache = args.cache_dir / "sentence_cache"
    if args.reuse_sentence_cache and (sentence_cache / "meta.json").is_file():
        meta = json.loads((sentence_cache / "meta.json").read_text(encoding="utf-8"))
        print(f"[cache] reuse sentence cache: {meta.get('n_sentences')} sentences", flush=True)
    else:
        by_sentence, lengths, checkpoint, device = encode_prompt_sentences(
            all_sentences, checkpoint=None, batch_size=args.batch_size, device=args.device)
        sentence_cache = _write_sentence_cache(
            all_sentences, by_sentence, lengths, checkpoint, device, args.cache_dir)
        print(json.dumps({
            "encoded_sentences": len(by_sentence),
            "max_tokens": max(lengths.values()) if lengths else 0,
            "over_127": sum(1 for value in lengths.values() if value > 127),
            "checkpoint": checkpoint, "device": device,
        }, ensure_ascii=False), flush=True)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as executor:
        future_map = {}
        for spec in valid_specs:
            if spec["dataset"] not in cache_paths:
                continue
            future = executor.submit(
                _run_builder, spec, cache_paths[spec["dataset"]], sentence_cache, args.overwrite)
            future_map[future] = spec
        for future in as_completed(future_map):
            spec = future_map[future]
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - diagnostic
                result = {"status": "error", "stderr": repr(exc)}
            results.append({**{key: spec[key] for key in (
                "dataset", "fold", "view", "bank_index", "readout_index", "out_dir")},
                "n_scalar_fields": len(spec.get("scalar_fields") or []),
                "n_readout_columns": len(spec.get("column_ids") or []),
                "n_patients": len(spec.get("patients") or []),
                "encoding_status": result.get("status", "error"),
                "error": result.get("stderr", "") if result.get("status") != "encoded" else "",
                "elapsed_sec": result.get("elapsed_sec", ""),
            })
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)

    # Include specs that could not be built at all.
    for spec in specs:
        if spec.get("error"):
            results.append({
                "dataset": spec["dataset"], "fold": spec["fold"], "view": spec["view"],
                "bank_index": spec.get("bank_index", ""), "readout_index": spec.get("readout_index", ""),
                "out_dir": "", "n_scalar_fields": 0, "n_readout_columns": 0, "n_patients": 0,
                "encoding_status": "error", "error": spec["error"], "elapsed_sec": "",
            })
    results.sort(key=lambda row: (row["dataset"], row["fold"], row["view"]))
    table = out_root / "Main_CONCH编码准备与五折接通.csv"
    import csv
    with table.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "dataset", "fold", "view", "n_patients", "n_scalar_fields",
            "n_readout_columns", "encoding_status", "load_status", "train_status",
            "bank_index", "readout_index", "out_dir", "error", "elapsed_sec",
        ], lineterminator="\n")
        writer.writeheader()
        for row in results:
            writer.writerow({**row, "load_status": "pending", "train_status": "not_run"})
    (out_root / "build_summary.json").write_text(json.dumps({
        "schema": "field_graph.conch_banks_build.v1",
        "datasets": len(datasets), "specs": len(specs), "valid_specs": len(valid_specs),
        "n_results": len(results),
        "encoded": sum(1 for row in results if row["encoding_status"] == "encoded"),
        "errors": sum(1 for row in results if row["encoding_status"] != "encoded"),
        "sentence_cache": str(sentence_cache),
        "table": str(table),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"table": str(table), "n_results": len(results)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
