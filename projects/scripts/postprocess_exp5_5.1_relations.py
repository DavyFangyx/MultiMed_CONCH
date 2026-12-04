#!/usr/bin/env python
"""Post-process experiment-five 5.1 relations: combine, BH-FDR q, summaries.

Reads the per-dataset ``relations/relations.json`` produced by
``python -m multimodal.cli --stage relations`` and writes display-ready tables
into ``results/experiment5_5.1_real_20261203/postprocess/``.

q values are Benjamini-Hochberg within the frozen manifest ``family_id``
(dataset + channel).  Not-estimable rows keep p/q empty and are excluded from
the family size.  No statistic is recomputed or imputed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DISPLAY = ("TCGA-KIRC", "TCGA_LIHC", "TCGA-LUAD", "TCGA-LUSC")
MODALITIES = ("P", "G", "PG")
REQUIRED_COLUMNS = ["dataset", "field", "channel", "modality", "n", "hsic", "cka", "p", "q", "status"]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        clean = {
            key: (json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value)
            for key, value in row.items()
        }
        writer.writerow(clean)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8")


def bh_qvalues(pvalues: list[float]) -> list[float]:
    if not pvalues:
        return []
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    output = np.empty_like(ranked)
    output[order] = ranked
    return [float(value) for value in output]


def fmt(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=PROJECT_ROOT / "results" / "experiment5_5.1_real_20261203")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args(argv)
    root = args.root
    out = args.out or root / "postprocess"
    out.mkdir(parents=True, exist_ok=True)

    combined: list[dict] = []
    build_meta: dict[str, dict] = {}
    run_status: dict[str, dict] = {}
    raw_rows_by_dataset: dict[str, list[dict]] = {}
    for display in DISPLAY:
        dataset_dir = root / display
        relations_path = dataset_dir / "relations" / "relations.json"
        if not relations_path.is_file():
            raise FileNotFoundError(relations_path)
        payload = read_json(relations_path)
        meta = read_json(dataset_dir / "build" / "build_meta.json")
        build_meta[display] = meta
        status_path = dataset_dir / "run_status.json"
        run_status[display] = read_json(status_path) if status_path.is_file() else {}
        support_rows = read_csv(dataset_dir / "build" / "support_summary.csv")
        support_by_field = {
            row["name"]: row for row in support_rows if row.get("role") == "field_V"
        }
        rows = []
        for row in payload["rows"]:
            support = support_by_field.get(row["target"], {})
            record = {
                "dataset": display,
                "field": row["target"],
                "channel": row.get("target_channel", ""),
                "modality": row.get("source_channel", row["source"]),
                "n": row.get("n", ""),
                "hsic": row.get("hsic"),
                "cka": row.get("cka"),
                "p": row.get("p_value"),
                "q": None,
                "status": row.get("status", ""),
                "reason": row.get("reason", ""),
                "support_sha256": row.get("support_sha256", ""),
                "family_id": row.get("family_id", ""),
                "q_family_size": None,
                "permutations": row.get("permutations", ""),
                "null_mean": row.get("null_mean"),
                "target_dim": row.get("target_dim", ""),
                "source_dim": row.get("source_dim", ""),
                "category": support.get("category", ""),
                "alias_of": support.get("alias_of", ""),
                "v_support_all_bank": support.get("raw_v_support_all_bank", ""),
                "v_support_snapshot": support.get("raw_v_support_snapshot", ""),
            }
            rows.append(record)
        # BH-FDR within each frozen family (dataset + channel).
        by_family: dict[str, list[dict]] = {}
        for row in rows:
            if row["status"] == "ok" and isinstance(row["p"], (int, float)):
                by_family.setdefault(str(row["family_id"]), []).append(row)
        for family, family_rows in by_family.items():
            qvalues = bh_qvalues([float(row["p"]) for row in family_rows])
            for row, qvalue in zip(family_rows, qvalues):
                row["q"] = qvalue
                row["q_family_size"] = len(family_rows)
        raw_rows_by_dataset[display] = rows
        combined.extend(rows)

    # ------------------------------------------------------------------ tables
    combined_rows = []
    for row in combined:
        combined_rows.append({
            key: fmt(row[key]) for key in REQUIRED_COLUMNS
        } | {
            "reason": row["reason"],
            "support_sha256": row["support_sha256"],
            "family_id": row["family_id"],
            "q_family_size": row["q_family_size"],
            "permutations": row["permutations"],
            "null_mean": fmt(row["null_mean"]),
            "target_dim": row["target_dim"],
            "source_dim": row["source_dim"],
            "category": row["category"],
            "alias_of": row["alias_of"],
            "v_support_all_bank": row["v_support_all_bank"],
            "v_support_snapshot": row["v_support_snapshot"],
        })
    write_csv(out / "relations_combined.csv", combined_rows,
              REQUIRED_COLUMNS + ["reason", "support_sha256", "family_id", "q_family_size",
                                  "permutations", "null_mean", "target_dim", "source_dim",
                                  "category", "alias_of", "v_support_all_bank", "v_support_snapshot"])

    # dataset summary
    dataset_rows = []
    for display in DISPLAY:
        rows = raw_rows_by_dataset[display]
        estimable = [row for row in rows if row["status"] == "ok"]
        meta = build_meta[display]
        best_cka = max(estimable, key=lambda row: row["cka"]) if estimable else None
        dataset_rows.append({
            "dataset": display,
            "manifest_patients": meta["counts"]["manifest_patients"],
            "fields_total": meta["counts"]["fields"],
            "pairs_total": len(rows),
            "pairs_estimable": len(estimable),
            "pairs_not_estimable": len(rows) - len(estimable),
            "fields_with_any_estimable": len({row["field"] for row in estimable}),
            "p_lt_0.05": sum(1 for row in estimable if row["p"] is not None and row["p"] < 0.05),
            "q_lt_0.05": sum(1 for row in estimable if row["q"] is not None and row["q"] < 0.05),
            "min_q": fmt(min((row["q"] for row in estimable if row["q"] is not None), default=None)),
            "max_hsic": fmt(max((row["hsic"] for row in estimable), default=None)),
            "max_cka": fmt(max((row["cka"] for row in estimable), default=None)),
            "max_cka_field": best_cka["field"] if best_cka else "",
            "max_cka_modality": best_cka["modality"] if best_cka else "",
            "permutations": meta["permutations"],
            "seed": meta["seed"],
            "runtime_seconds": run_status[display].get("duration_seconds", ""),
            "manifest_sha256": meta["manifest_sha256"],
        })
    write_csv(out / "summary_dataset.csv", dataset_rows)

    # modality summary
    modality_rows = []
    for display in DISPLAY:
        rows = raw_rows_by_dataset[display]
        for modality in MODALITIES:
            subset = [row for row in rows if row["modality"] == modality]
            estimable = [row for row in subset if row["status"] == "ok"]
            hsic = np.asarray([row["hsic"] for row in estimable], dtype=float)
            cka = np.asarray([row["cka"] for row in estimable], dtype=float)
            modality_rows.append({
                "dataset": display,
                "modality": modality,
                "pairs": len(subset),
                "estimable": len(estimable),
                "not_estimable": len(subset) - len(estimable),
                "p_lt_0.05": sum(1 for row in estimable if row["p"] is not None and row["p"] < 0.05),
                "q_lt_0.05": sum(1 for row in estimable if row["q"] is not None and row["q"] < 0.05),
                "min_q": fmt(min((row["q"] for row in estimable if row["q"] is not None), default=None)),
                "median_hsic": fmt(float(np.median(hsic)) if hsic.size else None),
                "max_hsic": fmt(float(np.max(hsic)) if hsic.size else None),
                "median_cka": fmt(float(np.median(cka)) if cka.size else None),
                "max_cka": fmt(float(np.max(cka)) if cka.size else None),
            })
    write_csv(out / "summary_modality.csv", modality_rows)

    # field x modality wide table
    field_rows = []
    for display in DISPLAY:
        rows = raw_rows_by_dataset[display]
        fields = list(dict.fromkeys(row["field"] for row in rows))
        for field in fields:
            subset = [row for row in rows if row["field"] == field]
            first = subset[0]
            record = {
                "dataset": display,
                "field": field,
                "category": first["category"],
                "alias_of": first["alias_of"],
                "v_support_all_bank": first["v_support_all_bank"],
                "v_support_snapshot": first["v_support_snapshot"],
                "n_frozen": first["n"],
                "best_modality_by_cka": "",
                "min_q": "",
            }
            estimable = [row for row in subset if row["status"] == "ok"]
            if estimable:
                best = max(estimable, key=lambda row: row["cka"])
                record["best_modality_by_cka"] = best["modality"]
                record["min_q"] = fmt(min(row["q"] for row in estimable if row["q"] is not None))
            for modality in MODALITIES:
                item = next(row for row in subset if row["modality"] == modality)
                record[f"n_{modality}"] = item["n"]
                record[f"hsic_{modality}"] = fmt(item["hsic"])
                record[f"cka_{modality}"] = fmt(item["cka"])
                record[f"p_{modality}"] = fmt(item["p"])
                record[f"q_{modality}"] = fmt(item["q"])
                record[f"status_{modality}"] = item["status"]
            field_rows.append(record)
    field_columns = ["dataset", "field", "category", "alias_of", "v_support_all_bank",
                     "v_support_snapshot", "n_frozen", "best_modality_by_cka", "min_q"]
    for modality in MODALITIES:
        field_columns += [f"n_{modality}", f"hsic_{modality}", f"cka_{modality}",
                          f"p_{modality}", f"q_{modality}", f"status_{modality}"]
    write_csv(out / "summary_field.csv", field_rows, field_columns)

    # family summary
    family_rows = []
    families = sorted({row["family_id"] for row in combined})
    for family in families:
        subset = [row for row in combined if row["family_id"] == family]
        estimable = [row for row in subset if row["status"] == "ok"]
        family_rows.append({
            "family_id": family,
            "dataset": subset[0]["dataset"],
            "channel": subset[0]["channel"],
            "pairs": len(subset),
            "estimable": len(estimable),
            "not_estimable": len(subset) - len(estimable),
            "min_p": fmt(min((row["p"] for row in estimable), default=None)),
            "min_q": fmt(min((row["q"] for row in estimable), default=None)),
            "p_lt_0.05": sum(1 for row in estimable if row["p"] < 0.05),
            "q_lt_0.05": sum(1 for row in estimable if row["q"] < 0.05),
            "q_method": "Benjamini-Hochberg within family_id",
        })
    write_csv(out / "summary_family.csv", family_rows)

    # status / reason counts
    status_rows = []
    for display in DISPLAY:
        rows = raw_rows_by_dataset[display]
        for modality in MODALITIES:
            subset = [row for row in rows if row["modality"] == modality]
            counts: dict[str, int] = {}
            for row in subset:
                key = row["status"] if row["status"] == "ok" else f"not_estimable: {row['reason']}"
                counts[key] = counts.get(key, 0) + 1
            for key, count in sorted(counts.items()):
                status_rows.append({"dataset": display, "modality": modality,
                                    "status_or_reason": key, "pairs": count})
    write_csv(out / "status_counts.csv", status_rows)

    # top associations
    estimable_all = [row for row in combined if row["status"] == "ok"]
    ranked = sorted(estimable_all, key=lambda row: (row["q"], -row["hsic"]))
    top_rows = []
    for rank, row in enumerate(ranked[: args.top], start=1):
        top_rows.append({
            "rank": rank,
            "dataset": row["dataset"],
            "field": row["field"],
            "modality": row["modality"],
            "n": row["n"],
            "hsic": fmt(row["hsic"]),
            "cka": fmt(row["cka"]),
            "p": fmt(row["p"]),
            "q": fmt(row["q"]),
            "neg_log10_q": fmt(-np.log10(max(row["q"], 1e-300))),
            "category": row["category"],
            "support_sha256": row["support_sha256"],
        })
    write_csv(out / "top_associations.csv", top_rows)
    ranked_hsic = sorted(estimable_all, key=lambda row: (-row["hsic"], row["q"]))
    write_csv(out / "top_hsic.csv", [{
        "rank": rank, "dataset": row["dataset"], "field": row["field"],
        "modality": row["modality"], "n": row["n"], "hsic": fmt(row["hsic"]),
        "cka": fmt(row["cka"]), "p": fmt(row["p"]), "q": fmt(row["q"]),
    } for rank, row in enumerate(ranked_hsic[: args.top], start=1)])

    # pipeline summary
    summary = {
        "status": "complete",
        "root": str(root),
        "datasets": [
            {
                "dataset": display,
                "manifest_patients": build_meta[display]["counts"]["manifest_patients"],
                "fields": build_meta[display]["counts"]["fields"],
                "pairs": build_meta[display]["counts"]["pairs"],
                "estimable": sum(1 for row in raw_rows_by_dataset[display] if row["status"] == "ok"),
                "not_estimable": sum(1 for row in raw_rows_by_dataset[display] if row["status"] != "ok"),
                "permutations": build_meta[display]["permutations"],
                "seed": build_meta[display]["seed"],
                "runtime_seconds": run_status[display].get("duration_seconds", ""),
                "manifest_sha256": build_meta[display]["manifest_sha256"],
            }
            for display in DISPLAY
        ],
        "totals": {
            "datasets": len(DISPLAY),
            "fields": sum(build_meta[d]["counts"]["fields"] for d in DISPLAY),
            "pairs": sum(build_meta[d]["counts"]["pairs"] for d in DISPLAY),
            "pairs_estimable": len(estimable_all),
            "pairs_not_estimable": sum(1 for row in combined if row["status"] != "ok"),
            "p_lt_0.05": sum(1 for row in estimable_all if row["p"] < 0.05),
            "q_lt_0.05": sum(1 for row in estimable_all if row["q"] < 0.05),
        },
        "q_method": "Benjamini-Hochberg within family_id (dataset + channel)",
        "permutation_seed": 0,
        "commands": {
            "build": "python scripts/build_exp5_5.1_manifests.py --out results/experiment5_5.1_real_20261203",
            "run": "python scripts/run_exp5_5.1_relations.py --workers 4 --threads 2",
            "postprocess": "python scripts/postprocess_exp5_5.1_relations.py",
        },
    }
    (out / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
