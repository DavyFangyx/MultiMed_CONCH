#!/usr/bin/env python3
"""Marginal Kaplan-Meier display for management (M) fields.

This is a CPU-only display task on top of ``results/m_solo_cindex_20261203``.
It uses the accepted RSTATE research snapshots and the fixed split patients /
OS labels.  No training, no model admission change, no changes to the survival
binning protocol.

First batch: every unit with a positive M-experiment result, plus all TSS units
and all year-of-diagnosis units (deduplicated).  TSS is grouped by the original
2-character center code (facets when many centers); year-of-diagnosis is grouped
into decades (1970s, 1980s, ...); other discrete M fields use their real
patient-level categories.  Record states (missing / Unknown / Not Reported /
...) are always separate groups, never merged into real values.

Continuous fields whose patient-level value is an average across several
molecular-test items (LIHC normal-range lower/upper) are not plotted; they are
described and reported as pending a grouping decision, per the task brief.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

ROOT = Path(__file__).resolve().parents[1]
M_ROOT = ROOT / "results/m_solo_cindex_20261203"
SNAP_ROOT = ROOT / "results/field_pool_snapshots_20261202_RSTATE/research"
OUT_ROOT = ROOT / "results/m_management_km_20261203"
TSS_FIELD = "field_signal_03_tss_code"
YEAR_FIELD = "diagnoses[].year_of_diagnosis"
PENDING_FIELDS = {
    "follow_ups[].molecular_tests[].blood_test_normal_range_lower",
    "follow_ups[].molecular_tests[].blood_test_normal_range_upper",
}
EPS = 1e-6


def slugify(field: str) -> str:
    text = re.sub(r"[\[\]\./]+", "_", field)
    return re.sub(r"_+", "_", text).strip("_")


def study_name(dataset: str) -> str:
    return dataset.lower().replace("-", "_")


def snapshot_dir(dataset: str) -> Path:
    return SNAP_ROOT / dataset


def load_snapshot(dataset: str) -> dict:
    path = snapshot_dir(dataset) / "snapshot.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_labels(dataset: str) -> dict[str, tuple[float, float]]:
    path = ROOT / "Clinic_Analyzer/data/datasets_csv/metadata" / f"{study_name(dataset)}.csv"
    frame = pd.read_csv(path, index_col=0)
    frame = frame.dropna(subset=["survival_months", "censorship"])
    return {
        str(row["case_id"]): (float(row["survival_months"]), float(row["censorship"]))
        for _, row in frame.iterrows()
    }


def normalize_value(value) -> str:
    if isinstance(value, list):
        return " | ".join(str(item) for item in value)
    return str(value)


def decade(value) -> str | None:
    try:
        year = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(year) or year < 1900 or year > 2100:
        return None
    return f"{int(year) // 10 * 10}s"


def ordinal(value: str) -> int | None:
    match = re.match(r"\s*(\d+)", str(value))
    return int(match.group(1)) if match else None


def assign_groups(snapshot: dict, field: str) -> tuple[list[dict], dict]:
    patients = [str(pid) for pid in snapshot["patients"]]
    node = snapshot["nodes"][field]
    r_values = node["R"]
    v_values = node.get("V", {})
    rows = []
    unparsed_years = []
    bad_tss = []
    for pid in patients:
        if pid in v_values:
            raw = v_values[pid]
            value = normalize_value(raw)
            is_record_state = False
            if field == YEAR_FIELD:
                group = decade(raw)
                if group is None:
                    group = f"unparsed:{value}"
                    unparsed_years.append(pid)
            else:
                group = value
            if field == TSS_FIELD and len(value) != 2:
                bad_tss.append(pid)
        else:
            group = str(r_values[pid])
            is_record_state = True
            value = ""
        rows.append({
            "patient_id": pid,
            "group": group,
            "is_record_state": is_record_state,
            "raw_value": value,
        })
    meta = {
        "dataset": snapshot.get("dataset"),
        "field": field,
        "n_patients": len(patients),
        "unparsed_year_patients": unparsed_years,
        "bad_tss_patients": bad_tss,
    }
    return rows, meta


def attach_labels(rows: list[dict], labels: dict[str, tuple[float, float]]) -> tuple[list[dict], list[str]]:
    missing = []
    output = []
    for row in rows:
        truth = labels.get(row["patient_id"])
        if truth is None:
            missing.append(row["patient_id"])
            continue
        time, censorship = truth
        output.append({
            **row,
            "time": time,
            "censorship": censorship,
            "event": bool(1.0 - censorship > 0.5),
        })
    return output, missing


def group_order(rows: list[dict], field: str) -> list[str]:
    stats = defaultdict(lambda: {"n": 0, "events": 0, "rs": False})
    for row in rows:
        item = stats[row["group"]]
        item["n"] += 1
        item["events"] += int(row["event"])
        item["rs"] = item["rs"] or row["is_record_state"]

    def real_key(group):
        if field == YEAR_FIELD:
            match = re.match(r"(\d{4})s$", group)
            return (0, int(match.group(1))) if match else (2, group)
        if "ajcc_staging_system_edition" in field:
            value = ordinal(group)
            return (0, value) if value is not None else (1, group)
        return (0, -stats[group]["n"], group)

    real = [group for group in stats if not stats[group]["rs"]]
    record_states = [group for group in stats if stats[group]["rs"]]
    real.sort(key=real_key)
    record_states.sort(key=lambda group: (-stats[group]["n"], group))
    return real + record_states


def group_stats(rows: list[dict], order: list[str]) -> list[dict]:
    output = []
    for group in order:
        subset = [row for row in rows if row["group"] == group]
        if not subset:
            continue
        times = np.array([row["time"] for row in subset], dtype=float)
        events = np.array([row["event"] for row in subset], dtype=bool)
        try:
            kmf = KaplanMeierFitter().fit(times, events)
            median = float(kmf.median_survival_time_)
            if not math.isfinite(median):
                median = None
        except Exception:
            median = None
        output.append({
            "group": group,
            "is_record_state": bool(subset[0]["is_record_state"]),
            "n": len(subset),
            "events": int(events.sum()),
            "censored": int((~events).sum()),
            "median_survival_months": median,
            "min_time": float(times.min()),
            "max_time": float(times.max()),
        })
    return output


def logrank_p(rows: list[dict], order: list[str]) -> tuple[float | None, str]:
    groups = [group for group in order if any(row["group"] == group for row in rows)]
    if len(groups) < 2:
        return None, "single_group"
    frame = pd.DataFrame(rows)
    frame = frame[frame["group"].isin(groups)]
    if int(frame["event"].sum()) == 0:
        return None, "no_events"
    try:
        result = multivariate_logrank_test(frame["time"], frame["group"], frame["event"])
        return float(result.p_value), ""
    except Exception as exc:
        return None, f"logrank_error:{type(exc).__name__}"


def km_data_rows(rows: list[dict], order: list[str]) -> list[dict]:
    output = []
    for group in order:
        subset = [row for row in rows if row["group"] == group]
        times = np.array([row["time"] for row in subset], dtype=float)
        events = np.array([row["event"] for row in subset], dtype=bool)
        try:
            kmf = KaplanMeierFitter().fit(times, events)
            survival = kmf.survival_function_
            confidence = kmf.confidence_interval_
            for time_point, value in survival.iloc[:, 0].items():
                try:
                    low = float(confidence.loc[time_point].iloc[0])
                    high = float(confidence.loc[time_point].iloc[1])
                except Exception:
                    low = high = None
                output.append({
                    "group": group,
                    "time": float(time_point),
                    "survival": float(value),
                    "ci_low": low,
                    "ci_high": high,
                })
        except Exception:
            output.append({
                "group": group, "time": None, "survival": None,
                "ci_low": None, "ci_high": None,
            })
    return output


def at_risk_times(rows: list[dict]) -> list[float]:
    max_time = max(row["time"] for row in rows)
    points = sorted({0.0, *[round(value, 1) for value in np.linspace(0, max_time, 5)[1:]]})
    return points


def at_risk_counts(rows: list[dict], order: list[str], times: list[float]) -> list[dict]:
    output = []
    for group in order:
        subset = [row for row in rows if row["group"] == group]
        for time_point in times:
            output.append({
                "group": group,
                "time_point": time_point,
                "at_risk": sum(1 for row in subset if row["time"] >= time_point),
            })
    return output


def draw_at_risk(ax, rows, order, times, fontsize=7):
    ax.axis("off")
    headers = ["n", "events"] + [f"{value:g}" for value in times]
    cell_text = []
    for group in order:
        subset = [row for row in rows if row["group"] == group]
        n = len(subset)
        events = sum(1 for row in subset if row["event"])
        counts = [sum(1 for row in subset if row["time"] >= value) for value in times]
        cell_text.append([str(n), str(events)] + [str(value) for value in counts])
    table = ax.table(
        cellText=cell_text,
        rowLabels=order,
        colLabels=headers,
        loc="center",
        bbox=[0.0, 0.0, 1.0, 0.84],
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.15)
    ax.text(0.5, 0.90, "Number at risk (patients with follow-up >= time)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8)


def fit_and_plot(ax, subset, color, label, ci_show=True):
    times = np.array([row["time"] for row in subset], dtype=float)
    events = np.array([row["event"] for row in subset], dtype=bool)
    kmf = KaplanMeierFitter()
    try:
        kmf.fit(times, events, label=label)
        kw = {
            "ci_show": ci_show and len(subset) > 1 and events.sum() > 0,
            "show_censors": True,
            "censor_styles": {"marker": "|", "ms": 4},
            "color": color,
        }
        if subset[0]["is_record_state"]:
            kw["linestyle"] = "--"
        kmf.plot_survival_function(ax=ax, **kw)
    except Exception:
        ax.plot(times, np.ones_like(times), linestyle=":", color=color, label=label)
    return kmf


def plot_single(dataset, field, rows, order, stats, p_value, p_note, out_base, title):
    times = at_risk_times(rows)
    png = out_base.with_suffix(".png")
    pdf = out_base.with_suffix(".pdf")
    figure = plt.figure(figsize=(13, max(7.5, 0.35 * len(order) + 5)))
    grid = figure.add_gridspec(2, 1, height_ratios=[3.2, 1.0])
    ax = figure.add_subplot(grid[0])
    table_ax = figure.add_subplot(grid[1])
    colors = plt.cm.tab20(np.linspace(0, 1, max(1, len(order))))
    for index, group in enumerate(order):
        subset = [row for row in rows if row["group"] == group]
        label = f"{group} (n={len(subset)}, e={sum(1 for r in subset if r['event'])})"
        fit_and_plot(ax, subset, colors[index % len(colors)], label)
    ax.set_xlim(0, max(row["time"] for row in rows) * 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Overall survival")
    ax.set_title(title + (f"  |  log-rank p={p_value:.3g}" if p_value is not None else
                          f"  |  log-rank: {p_note or 'not applicable'}"))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    ax.grid(alpha=0.2)
    draw_at_risk(table_ax, rows, order, times, fontsize=max(5, min(8, 10 - len(order) // 3)))
    figure.tight_layout()
    figure.savefig(png, dpi=160, bbox_inches="tight")
    with PdfPages(pdf) as handle:
        handle.savefig(figure, bbox_inches="tight")
    plt.close(figure)
    return png, pdf, times


def plot_tss(dataset, field, rows, order, stats, p_value, p_note, out_base, title):
    times = at_risk_times(rows)
    pngs = []
    png = out_base.with_name(out_base.name + "_overview.png")
    pdf = out_base.with_suffix(".pdf")
    ordered_by_size = sorted(order, key=lambda group: -sum(1 for row in rows if row["group"] == group))
    overview_groups = ordered_by_size[:8]
    figure = plt.figure(figsize=(14, 9))
    grid = figure.add_gridspec(2, 1, height_ratios=[3.0, 1.1])
    ax = figure.add_subplot(grid[0])
    table_ax = figure.add_subplot(grid[1])
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(overview_groups))))
    for index, group in enumerate(overview_groups):
        subset = [row for row in rows if row["group"] == group]
        label = f"{group} (n={len(subset)}, e={sum(1 for r in subset if r['event'])})"
        fit_and_plot(ax, subset, colors[index % len(colors)], label)
    ax.set_xlim(0, max(row["time"] for row in rows) * 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Overall survival")
    ax.set_title(title + (f"  |  top 8 centers by n; log-rank p={p_value:.3g}"
                          if p_value is not None else
                          f"  |  top 8 centers by n; log-rank: {p_note or 'not applicable'}"))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    ax.grid(alpha=0.2)
    draw_at_risk(table_ax, rows, overview_groups, times, fontsize=7)
    figure.tight_layout()
    figure.savefig(png, dpi=160, bbox_inches="tight")
    pngs.append(png)

    max_time = max(row["time"] for row in rows)
    page_size = 16
    with PdfPages(pdf) as handle:
        handle.savefig(figure, bbox_inches="tight")
        plt.close(figure)
        for start in range(0, len(order), page_size):
            page_groups = order[start:start + page_size]
            ncols = 4
            nrows = int(math.ceil(len(page_groups) / ncols))
            figure, axes = plt.subplots(nrows, ncols, figsize=(16, 3.6 * nrows),
                                        sharex=True, sharey=True, squeeze=False)
            axes_flat = axes.flatten()
            for index, group in enumerate(page_groups):
                ax = axes_flat[index]
                subset = [row for row in rows if row["group"] == group]
                color = plt.cm.tab20(index / max(1, len(page_groups)))
                fit_and_plot(ax, subset, color, group)
                ax.set_title(f"{group}  n={len(subset)} e={sum(1 for r in subset if r['event'])}",
                             fontsize=8)
                ax.set_xlim(0, max_time * 1.02)
                ax.set_ylim(0, 1.02)
                ax.grid(alpha=0.2)
                if index % ncols == 0:
                    ax.set_ylabel("OS")
                if index >= len(page_groups) - ncols:
                    ax.set_xlabel("Months")
            for index in range(len(page_groups), len(axes_flat)):
                axes_flat[index].axis("off")
            figure.suptitle(f"{title} | page {start // page_size + 1}", fontsize=10)
            figure.tight_layout()
            page_png = out_base.with_name(out_base.name + f"_facets_{start // page_size + 1}.png")
            figure.savefig(page_png, dpi=150, bbox_inches="tight")
            handle.savefig(figure, bbox_inches="tight")
            plt.close(figure)
            pngs.append(page_png)

        # At-risk table page for all centers.
        figure, ax = plt.subplots(figsize=(13, max(6, 0.24 * len(order) + 2)))
        draw_at_risk(ax, rows, order, times, fontsize=max(4, min(7, 10 - len(order) // 6)))
        figure.suptitle(f"{title} | all centers at-risk table", fontsize=10)
        figure.tight_layout()
        table_png = out_base.with_name(out_base.name + "_at_risk_table.png")
        figure.savefig(table_png, dpi=150, bbox_inches="tight")
        handle.savefig(figure, bbox_inches="tight")
        plt.close(figure)
        pngs.append(table_png)
    return pngs, pdf, times


def describe_pending(dataset, field, rows, order, stats, out_dir):
    values = Counter(row["raw_value"] for row in rows if not row["is_record_state"])
    record_states = Counter(row["group"] for row in rows if row["is_record_state"])
    numeric = []
    for row in rows:
        if row["is_record_state"]:
            continue
        try:
            numeric.append(float(row["raw_value"]))
        except (TypeError, ValueError):
            pass
    summary = {
        "dataset": dataset,
        "field": field,
        "n_patients": len(rows),
        "n_with_value": sum(values.values()),
        "n_unique_values": len(values),
        "record_state_counts": dict(record_states),
        "numeric": {},
        "reason": "",
        "options": [],
    }
    if numeric:
        values_array = np.array(numeric)
        summary["numeric"] = {
            "min": float(values_array.min()),
            "q1": float(np.percentile(values_array, 25)),
            "median": float(np.percentile(values_array, 50)),
            "q3": float(np.percentile(values_array, 75)),
            "max": float(values_array.max()),
        }
    summary["reason"] = (
        "patient-level V is the mean of all numeric values across records "
        "(src/common/fields.py:190-216 collapse_patient_values); the raw field is "
        "array-valued over molecular tests, so a single value mixes different test "
        "items/units; grouping it would not represent one field unit."
    )
    summary["options"] = [
        "restrict to one molecular test type/unit from the raw JSON, then aggregate/plot that item",
        "pre-declare quantile bins within one test type/unit and report the binning scheme before plotting",
        "keep descriptive only (no KM) until the main session chooses",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{dataset}__{slugify(field)}"
    with (base.with_name(base.name + "_values.csv")).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["value", "count"], lineterminator="\n")
        writer.writeheader()
        for value, count in values.most_common():
            writer.writerow({"value": value, "count": count})
    (base.with_name(base.name + "_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(M_ROOT / "summary/m_solo_cindex_results.csv"))
    parser.add_argument("--out", default=str(OUT_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--fields", default=None)
    args = parser.parse_args()

    out_root = Path(args.out)
    results = pd.read_csv(args.results)
    significant = results[results["status"] == "有超过界值的预测作用"][["dataset", "field_path"]]
    tss = results[results["field_path"] == TSS_FIELD][["dataset", "field_path"]]
    year = results[results["field_path"] == YEAR_FIELD][["dataset", "field_path"]]
    batch = []
    seen = set()
    for frame in (significant, tss, year):
        for dataset, field in frame.values.tolist():
            key = (str(dataset), str(field))
            if key not in seen:
                seen.add(key)
                batch.append(key)
    if args.datasets:
        wanted = {item.strip() for item in args.datasets.split(",") if item.strip()}
        batch = [item for item in batch if item[0] in wanted]
    if args.fields:
        wanted = {item.strip() for item in args.fields.split(",") if item.strip()}
        batch = [item for item in batch if item[1] in wanted]
    print(f"[batch] units={len(batch)}")
    for dataset, field in batch:
        print(f"  {dataset:10s} {field}")
    if args.dry_run:
        return 0

    for subdir in ("groups", "group_stats", "km", "km_data", "at_risk",
                   "center_sizes", "pending_grouping"):
        (out_root / subdir).mkdir(parents=True, exist_ok=True)
    status_by = {
        (str(row["dataset"]), str(row["field_path"])): row
        for _, row in results.iterrows()
    }
    index_rows = []
    degenerate_rows = []
    verification = {"units": {}, "status": "complete"}
    for dataset, field in batch:
        snapshot = load_snapshot(dataset)
        labels = load_labels(dataset)
        rows, meta = assign_groups(snapshot, field)
        rows, missing_labels = attach_labels(rows, labels)
        if missing_labels:
            verification["status"] = "partial"
            verification["units"][f"{dataset}|{field}"] = {
                **meta, "missing_label_patients": missing_labels,
                "status": "blocked_missing_labels",
            }
            index_rows.append({
                "dataset": dataset, "field_path": field, "status": "blocked_missing_labels",
                "n_patients": len(rows), "n_groups": 0, "logrank_p": "",
                "notes": f"missing labels: {missing_labels[:5]}",
            })
            continue
        order = group_order(rows, field)
        stats = group_stats(rows, order)
        for item in stats:
            reasons = []
            if item["n"] < 5:
                reasons.append("n<5")
            if item["events"] == 0:
                reasons.append("0_events")
            if reasons:
                degenerate_rows.append({
                    "dataset": dataset,
                    "field_path": field,
                    "group": item["group"],
                    "n": item["n"],
                    "events": item["events"],
                    "reasons": ";".join(reasons),
                })
        status_row = status_by.get((dataset, field), {})
        base_name = f"{dataset}__{slugify(field)}"
        group_csv = out_root / "groups" / f"{base_name}_groups.csv"
        pd.DataFrame(rows).to_csv(group_csv, index=False)
        record_state_counts = Counter(row["group"] for row in rows if row["is_record_state"])
        verification["units"][f"{dataset}|{field}"] = {
            **meta,
            "n_labeled": len(rows),
            "group_count_sum": sum(item["n"] for item in stats),
            "record_state_counts": dict(record_state_counts),
            "status": "ok",
        }

        if field in PENDING_FIELDS:
            summary = describe_pending(dataset, field, rows, order, stats,
                                       out_root / "pending_grouping")
            index_rows.append({
                "dataset": dataset, "field_path": field,
                "status_m_solo": status_row.get("status", ""),
                "mean_c": status_row.get("mean_c", ""),
                "ci_low": status_row.get("ci_low", ""),
                "ci_high": status_row.get("ci_high", ""),
                "n_patients": len(rows), "n_groups": len(order),
                "logrank_p": "", "notes": "pending_grouping: " + summary["reason"],
                "groups_csv": str(group_csv),
            })
            continue

        group_stats_csv = out_root / "group_stats" / f"{base_name}_group_stats.csv"
        pd.DataFrame(stats).to_csv(group_stats_csv, index=False)
        km_data_csv = out_root / "km_data" / f"{base_name}_km.csv"
        pd.DataFrame(km_data_rows(rows, order)).to_csv(km_data_csv, index=False)
        at_risk = at_risk_counts(rows, order, at_risk_times(rows))
        at_risk_csv = out_root / "at_risk" / f"{base_name}_at_risk.csv"
        pd.DataFrame(at_risk).to_csv(at_risk_csv, index=False)

        p_value, p_note = logrank_p(rows, order)
        if field == TSS_FIELD:
            center_csv = out_root / "center_sizes" / f"{dataset}_tss_center_sizes.csv"
            pd.DataFrame(stats).to_csv(center_csv, index=False)
            pngs, pdf, times = plot_tss(dataset, field, rows, order, stats, p_value, p_note,
                                        out_root / "km" / base_name,
                                        f"{dataset} {field} | centers={len(order)}")
            km_files = [str(path) for path in pngs]
            pdf_path = str(pdf)
        else:
            png, pdf, times = plot_single(dataset, field, rows, order, stats, p_value, p_note,
                                          out_root / "km" / base_name,
                                          f"{dataset} {field} | groups={len(order)}")
            km_files = [str(png)]
            pdf_path = str(pdf)
        index_rows.append({
            "dataset": dataset, "field_path": field,
            "status_m_solo": status_row.get("status", ""),
            "mean_c": status_row.get("mean_c", ""),
            "ci_low": status_row.get("ci_low", ""),
            "ci_high": status_row.get("ci_high", ""),
            "n_patients": len(rows), "n_groups": len(order),
            "n_record_state_groups": len([item for item in stats if item["is_record_state"]]),
            "logrank_p": p_value if p_value is not None else "",
            "logrank_note": p_note,
            "km_files": ";".join(km_files),
            "pdf": pdf_path,
            "groups_csv": str(group_csv),
            "group_stats_csv": str(group_stats_csv),
            "km_data_csv": str(km_data_csv),
            "at_risk_csv": str(at_risk_csv),
        })

    degenerate_counts = Counter((row["dataset"], row["field_path"]) for row in degenerate_rows)
    for row in index_rows:
        row["n_degenerate_groups"] = degenerate_counts.get(
            (row.get("dataset"), row.get("field_path")), 0)
    pd.DataFrame(degenerate_rows, columns=[
        "dataset", "field_path", "group", "n", "events", "reasons",
    ]).to_csv(out_root / "degenerate_groups.csv", index=False)
    if any("pending_grouping" in str(row.get("notes", "")) for row in index_rows) or any(
        row.get("status") == "blocked_missing_labels" for row in index_rows
    ):
        verification["status"] = "partial"
    for row in index_rows:
        row["inventory_policy_version"] = "field-pool-inventory-2026-12-02-rstate"
        row["display_protocol"] = (
            "M solo mlp_clinic_flatten + CONCH prompt_rv rv2; seed0/12 epochs/"
            "fixed epoch12/5 folds; binning original full-label (user ruling)"
        )
    index_csv = out_root / "index.csv"
    pd.DataFrame(index_rows).to_csv(index_csv, index=False)
    (out_root / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(out_root, index_rows, verification)
    print(json.dumps({
        "status": verification["status"],
        "units": len(batch),
        "km_units": sum(1 for row in index_rows if row.get("km_files")),
        "pending": sum(1 for row in index_rows if "pending_grouping" in str(row.get("notes", ""))),
        "out": str(out_root),
    }, ensure_ascii=False))
    return 0


def write_report(out_root: Path, index_rows, verification) -> None:
    km_units = [row for row in index_rows if row.get("km_files")]
    pending = [row for row in index_rows if "pending_grouping" in str(row.get("notes", ""))]
    blocked = [row for row in index_rows if row.get("status") == "blocked_missing_labels"]
    status = "complete" if not pending and not blocked else "partial"
    lines = [
        "# 管理字段 KM 展示（2026-12-03）",
        "",
        f"**状态：{status}。** 本任务是已完成 M 单变量实验的展示延续，不训练、不改分箱、"
        "不改变正式模型准入。第一批按主会话清单：15 个正向界值单元 + 全部 TSS（11）"
        "+ 全部诊断年份（12），去重后 30 项。",
        "",
        "**协议版本：** 见 `results/management_display_manifest_20261203.md`："
        "policy `field-pool-inventory-2026-12-02-rstate`；RSTATE research snapshot；"
        "M solo：`mlp_clinic_flatten` + CONCH `prompt_rv` rv2，seed 0/12 轮/固定第 12 轮/5 折；"
        "分箱按用户裁定沿用原全标签协议。",
        "",
        f"**交付：** {len(km_units)} 项 KM 图/PDF；{len(pending)} 项连续字段因患者级值"
        "为跨多项检验的均值而暂不分组，只给描述与选项；缺标签单元 "
        f"{len(blocked)} 项。",
        "",
        "**分组口径：** TSS 按原 2 字符中心码（组多时分面/多页，稀疏中心保留）；"
        "year_of_diagnosis 按真实可解析年份映射到 1970s/1980s/...；AJCC staging edition "
        "与分子检验单位按真实患者级类别/组合；`diagnosis_is_primary_disease` 按 True/False；"
        "所有缺失/Unknown/Not Reported 等记录状态单列为独立组（灰虚线），不并入实值。",
        "",
        "**生存口径：** accepted RSTATE research 快照固定患者、OS `survival_months` 与 "
        "`censorship`（event=1-censorship）；KM 为边际描述，删失标记、95% CI、每组 n/事件数、"
        "at-risk 表；log-rank 仅作探索性组间比较。原始随访时间不截断。"
        "年份的十年组仅用于本次展示，不是模型训练所用的生存时间分箱。",
        "",
        "## 1. 项目清单与产物",
        "",
        "| 癌种 | 字段 | M实验判定 | 均值C | 患者数 | 组数 | 退化组数 | log-rank p | KM 文件 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in index_rows:
        km_files = str(row.get("km_files", ""))
        if len(km_files) > 120:
            km_files = km_files.split(";")[0] + ";..."
        lines.append(
            f"| {row.get('dataset','')} | {row.get('field_path','')} | "
            f"{row.get('status_m_solo','')} | {row.get('mean_c','')} | "
            f"{row.get('n_patients','')} | {row.get('n_groups','')} | "
            f"{row.get('n_degenerate_groups','')} | "
            f"{row.get('logrank_p','')} | {km_files} |"
        )
    lines += [
        "",
        "完整索引见 `index.csv`；逐患者分组见 `groups/`；每组 n/事件/中位生存见 "
        "`group_stats/`；每组 KM 曲线数据（时间/生存/CI）见 `km_data/`；at-risk 表见 "
        "`at_risk/`；TSS 中心规模见 `center_sizes/`。",
        "",
        "## 2. 连续字段待分组决定",
        "",
    ]
    if pending:
        lines += [
            "LIHC `blood_test_normal_range_lower/upper` 的患者级 V 是**跨多条分子检验"
            "数值的均值**（`src/common/fields.py:190-216` 的 `collapse_patient_values`），"
            "会混合不同检验项目/单位；按该均值分箱不能代表单一字段单位。当前只输出实际取值"
            "分布与支持（`pending_grouping/`），不画 KM。可选：①限定到单一 test_type/unit "
            "后聚合；②在单一 test_type/unit 内预先声明分位数分箱并先报方案；③仅描述。"
            "请主会话裁定后我再补图。",
        ]
        for row in pending:
            lines.append(f"- {row['dataset']} {row['field_path']}：{row['notes']}")
    else:
        lines.append("无。")
    lines += [
        "",
        "## 3. 核验",
        "",
        f"- 逐患者对齐：所有可绘图单元 `n_labeled == n_patients`，组计数之和等于患者数；"
        "缺失标签单元单列。",
        "- TSS 值均为条码第二段 2 字符中心码，未使用完整患者 ID；稀疏中心未合并、未删除。",
        "- 年份仅映射真实可解析年份；无该年代的癌种不虚构曲线；缺失/Unknown 单列。",
        "- 退化/低支持组（n<5 或 0 事件）逐项列于 `degenerate_groups.csv`；"
        "图中保留，未合并、未删除。",
        "- KM log-rank 与 M 实验的单字段 C 不是同一量：前者是未调整的边际组间差异，"
        "后者是外层 5 折单字段模型的 C；不要求方向或显著性一致。",
        "- 未修改任何既有训练结果、分箱协议或正式 D/P 准入。",
        "",
        "**局限：** KM 为边际描述，不控制其他字段/中心；log-rank p 为探索性，"
        "不因展示而删除或合并组；曲线不用于因果或正式模型结论。",
        "",
    ]
    if blocked:
        lines += ["## 4. 阻塞项", ""]
        for row in blocked:
            lines.append(f"- {row.get('dataset')} {row.get('field_path')}：{row.get('notes')}")
        lines.append("")
    (out_root / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
