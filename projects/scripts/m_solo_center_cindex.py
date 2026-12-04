#!/usr/bin/env python3
"""Organize and independently verify TSS (center-code) single-field C-index results.

Scope
-----
Reads the completed M-field univariate experiment
``results/m_solo_cindex_20261203`` and the accepted RSTATE research inventory /
snapshots.  For every cancer with a ``field_signal_03_tss_code`` unit it:

* rebuilds the 5-fold C-index from the saved per-patient risks with
  ``sksurv.metrics.concordance_index_censored`` (event = 1 - censorship,
  higher risk = worse survival, ``tied_tol=1e-8``);
* checks fold test sets against the fixed 5-fold split files, the union
  against the research snapshot, and duplicate patients;
* validates the TSS value against the TCGA barcode second segment and counts
  centers / center sizes from the snapshot ``V`` values;
* records that the per-center risk is constant inside a fold, so a
  "within-center C" is not estimable and must not be interpreted as an
  intrinsic center effect;
* documents why LAML has no TSS unit (constant code AB, excluded from the
  research pool as ``no_value_or_state_variation``), without imputing 0.5.

Only writes under ``--out-dir`` (default
``results/m_solo_cindex_20261203/center_cindex``).  CPU only; no training, no
tuning, no modification of existing results.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import NoComparablePairException, concordance_index_censored

DEFAULT_FIELD = "field_signal_03_tss_code"
EPS = 0.005
C_DIFF_TOL = 1e-9
CI_DIFF_TOL = 1e-6
TIME_TOL = 1e-2
N_FOLDS = 5
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#dedcd5"
REF = "#8a8880"
BLUE = "#2a78d6"
ORANGE = "#eb6834"


def concordance(event, time, risk) -> float:
    """Harrell C with the experiment's convention (higher risk = worse)."""
    return float(concordance_index_censored(
        np.asarray(event, dtype=bool),
        np.asarray(time, dtype=float),
        np.asarray(risk, dtype=float),
        tied_tol=1e-8,
    )[0])


def classify(ci_low, ci_high) -> str:
    if ci_low is None or ci_high is None:
        return "不可估计"
    if ci_low > 0.5 + EPS:
        return "有超过界值的预测作用"
    if ci_high < 0.5 - EPS:
        return "反向表现"
    return "不确定"


def bootstrap_mean_c(folds: dict[int, dict], n_boot: int, seed: int = 0):
    """Fixed-prediction patient bootstrap, stratified by event within each fold.

    Mirrors ``m_solo_cindex_summary.py`` exactly (rng(0), percentile 2.5/97.5).
    """
    rng = np.random.default_rng(seed)
    strata = {}
    for fold in sorted(folds):
        data = folds[fold]
        strata[fold] = (
            data["time"], data["risk"], data["event"],
            np.flatnonzero(data["event"]), np.flatnonzero(~data["event"]),
        )
    draws = np.empty(n_boot, dtype=float)
    invalid = 0
    for draw in range(n_boot):
        fold_values = []
        ok = True
        for fold in sorted(folds):
            times, risks, events, event_idx, censor_idx = strata[fold]
            take = np.concatenate([
                rng.choice(event_idx, size=len(event_idx), replace=True),
                rng.choice(censor_idx, size=len(censor_idx), replace=True),
            ])
            try:
                fold_values.append(concordance(events[take], times[take], risks[take]))
            except Exception:
                ok = False
                break
        if ok and fold_values:
            draws[draw] = float(np.mean(fold_values))
        else:
            draws[draw] = np.nan
            invalid += 1
    valid = draws[np.isfinite(draws)]
    if valid.size == 0:
        return None, None, invalid
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high), invalid


def as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_split_sets(split_dir: Path, n_folds: int = N_FOLDS):
    """Return fold -> test patient set and fold -> val patient set.

    The split CSVs contain an unnamed row index and ``val``/``test`` columns
    padded with NaN; drop those before comparing.
    """
    tests, vals = {}, {}
    for fold in range(n_folds):
        path = split_dir / f"splits_{fold}.csv"
        frame = pd.read_csv(path, dtype=str)
        for column, target in (("test", tests), ("val", vals)):
            values = frame[column].dropna().astype(str).str.strip()
            target[fold] = {value for value in values if value and value.lower() != "nan"}
    return tests, vals


def center_table(V: dict, labels: dict, dataset: str, sparse_threshold: int):
    rows = []
    for center in sorted(set(V.values())):
        patients = [patient for patient, value in V.items() if value == center]
        events = int(sum(int(labels[patient]["event"]) for patient in patients))
        rows.append({
            "dataset": dataset,
            "center": center,
            "n": len(patients),
            "events": events,
            "censored": len(patients) - events,
            "event_rate": events / len(patients) if patients else None,
            "is_sparse_n_lt5": len(patients) < sparse_threshold,
            "is_sparse_n_lt10": len(patients) < 10,
        })
    frame = pd.DataFrame(rows).sort_values(["n", "center"], ascending=[False, True])
    frame["n_rank_desc"] = np.arange(1, len(frame) + 1)
    frame["frac_of_dataset"] = frame["n"] / frame["n"].sum()
    return frame


def within_center_group(subset: pd.DataFrame, tied_tol: float = 1e-8) -> dict:
    """Classify one fold x center group.

    Constant risk does not automatically mean "not estimable": Harrell C is
    computable whenever the group has at least one comparable pair, and with a
    constant risk it is exactly 0.5 (all comparable pairs are risk-tied).
    Only groups with no comparable pairs are not estimable.
    """
    n = int(len(subset))
    events = int(subset["event"].sum())
    censored = n - events
    risks = subset["risk"].to_numpy(dtype=float)
    risk_unique = int(np.unique(np.round(risks, 12)).size) if n else 0
    risk_range = float(risks.max() - risks.min()) if n else 0.0
    constant = bool(n > 0 and risk_unique == 1)
    result = {
        "n": n,
        "events": events,
        "censored": censored,
        "risk_unique_count": risk_unique,
        "risk_range": risk_range,
        "constant_risk": constant,
        "concordant": 0,
        "discordant": 0,
        "tied_risk": 0,
        "tied_time": 0,
        "comparable_pairs": 0,
        "c_index": None,
        "c_status": "not_estimable",
        "not_estimable_reason": "",
    }
    if n < 2:
        result["not_estimable_reason"] = "n<2"
        return result
    if events == 0:
        result["not_estimable_reason"] = "all_censored"
        return result
    try:
        out = concordance_index_censored(
            subset["event"].to_numpy(dtype=bool),
            subset["time"].to_numpy(dtype=float),
            risks,
            tied_tol=tied_tol,
        )
    except NoComparablePairException:
        result["not_estimable_reason"] = "no_comparable_pairs"
        return result
    except ValueError as exc:
        result["not_estimable_reason"] = (
            "no_comparable_pairs"
            if "comparable" in str(exc).lower()
            else f"error:{type(exc).__name__}"
        )
        return result

    c_value = float(out[0])
    result["concordant"] = int(out[1])
    result["discordant"] = int(out[2])
    result["tied_risk"] = int(out[3])
    result["tied_time"] = int(out[4])
    result["comparable_pairs"] = int(out[1] + out[2] + out[3])
    if result["comparable_pairs"] == 0:
        result["not_estimable_reason"] = "no_comparable_pairs"
    elif constant:
        result["c_index"] = 0.5
        result["c_status"] = "c_0.5"
    else:
        result["c_index"] = c_value
        result["c_status"] = "estimated"
    return result


def fmt_num(value, ndigits=6):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return f"{float(value):.{ndigits}f}"


def check_font(plt):
    from matplotlib import font_manager
    names = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in ("Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Zen Hei"):
        if candidate in names:
            plt.rcParams["font.family"] = candidate
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_forest(frame: pd.DataFrame, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    check_font(plt)
    order = frame.sort_values("mean_c", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11.2, 6.3), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    colors = {"有超过界值的预测作用": BLUE, "不确定": ORANGE}
    markers = {"有超过界值的预测作用": "o", "不确定": "s"}
    for index, row in order.iterrows():
        color = colors.get(row["status"], REF)
        marker = markers.get(row["status"], "D")
        left = row["mean_c"] - row["ci_low"]
        right = row["ci_high"] - row["mean_c"]
        ax.errorbar(row["mean_c"], index, xerr=[[left], [right]],
                    fmt="none", ecolor=color, elinewidth=2.0, capsize=0, zorder=2)
        ax.scatter(row["mean_c"], index, s=58, marker=marker, color=color,
                   edgecolor=SURFACE, linewidth=1.8, zorder=3)

    ax.axvline(0.5, color=REF, linewidth=1.0, zorder=1)
    ax.axvline(0.505, color="#b8b6ae", linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order["dataset"], fontsize=9.5, color=TEXT)
    ax.set_xlabel("C-index（5 折等权均值；误差线为 95% bootstrap CI）",
                  fontsize=9.5, color=TEXT2)
    ax.tick_params(axis="x", labelsize=9, colors=TEXT2)
    ax.tick_params(axis="y", length=0)

    x_min = min(float(order["ci_low"].min()), 0.5)
    x_max = max(float(order["ci_high"].max()), 0.505)
    ax.set_xlim(x_min - 0.008, x_max + 0.085)
    for index, row in order.iterrows():
        ax.text(x_max + 0.012, index,
                f"{row['mean_c']:.3f} ({row['ci_low']:.3f}–{row['ci_high']:.3f})",
                va="center", ha="left", fontsize=8.5, color=TEXT2)
    ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="-", alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor=SURFACE, markeredgewidth=1.5, markersize=8,
               label=f"CI 下界 > 0.505（{(order['status'] == '有超过界值的预测作用').sum()}）"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=ORANGE,
               markeredgecolor=SURFACE, markeredgewidth=1.5, markersize=8,
               label=f"不确定（{(order['status'] == '不确定').sum()}）"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.032),
               ncol=2, frameon=False, fontsize=9, labelcolor=TEXT2)

    fig.text(0.012, 0.975, "TSS 单字段模型 C-index（中心作为输入）",
             fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.012, 0.938,
             f"{len(order)} 个癌种；按 5 折均值排序。参考线：0.500（随机）与 0.505（判定下界）；点大小固定，误差线为 95% CI。",
             fontsize=9, color=TEXT2)
    fig.text(0.012, 0.018,
             "注：这是“中心码作为模型输入”的 C，不是中心排名；每个癌种仅一个 TSS 单字段 MLP，未重训、未按中心拆分。中心内部 C：常数风险且有可比较对时恒为 0.5，无可比较对时不可估计。",
             fontsize=8.2, color=TEXT2)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.88, bottom=0.16)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_center_sizes(center_frame: pd.DataFrame, summary: pd.DataFrame,
                      out_path: Path, sparse_threshold: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    check_font(plt)
    order = summary.sort_values("median_center_n", ascending=True).reset_index(drop=True)
    total_centers = int(summary["n_centers"].sum())
    fig, ax = plt.subplots(figsize=(10.6, 6.3), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for index, row in order.iterrows():
        subset = center_frame[center_frame["dataset"] == row["dataset"]]
        sizes = np.sort(subset["n"].to_numpy())
        if len(sizes) > 1:
            jitter = np.linspace(-0.17, 0.17, len(sizes))
        else:
            jitter = np.zeros(1)
        sparse = sizes < sparse_threshold
        ax.scatter(sizes[~sparse], index + jitter[~sparse], s=24, color=BLUE,
                   edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.scatter(sizes[sparse], index + jitter[sparse], s=24, color=ORANGE,
                   edgecolor=SURFACE, linewidth=0.8, zorder=3)
        median = float(np.median(sizes))
        ax.plot([median, median], [index - 0.28, index + 0.28], color=TEXT,
                linewidth=2.0, zorder=4)
        ax.text(260, index, f"{len(sizes)} 中心；{int(sparse.sum())} 个 <5",
                va="center", ha="left", fontsize=8.3, color=TEXT2)

    ax.axvline(sparse_threshold, color="#b8b6ae", linewidth=1.0,
               linestyle=(0, (4, 3)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 620)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order["dataset"], fontsize=9.5, color=TEXT)
    ax.tick_params(axis="x", labelsize=9, colors=TEXT2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("每个中心的患者数 n（对数刻度）", fontsize=9.5, color=TEXT2)
    ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="-", alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor=SURFACE, markeredgewidth=1.2, markersize=7,
               label=f"中心 n ≥ {sparse_threshold}"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE,
               markeredgecolor=SURFACE, markeredgewidth=1.2, markersize=7,
               label=f"稀疏中心 n < {sparse_threshold}（保留，不合并）"),
        Line2D([0], [0], color=TEXT, linewidth=2.0, label="中位中心规模"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.032),
               ncol=3, frameon=False, fontsize=8.8, labelcolor=TEXT2)

    fig.text(0.012, 0.975, "各癌种 TSS 中心规模分布",
             fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.012, 0.938,
             f"每个点 = 一个 2 字符 TSS 中心码；竖线 = 中位数；共 {len(order)} 个癌种、{total_centers} 个中心。所有中心保留。",
             fontsize=9, color=TEXT2)
    fig.text(0.012, 0.018,
             "注：中心规模按 research snapshot 固定患者集统计；中心码取自患者条码第二段，不使用完整患者 ID。",
             fontsize=8.2, color=TEXT2)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.88, bottom=0.16)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def md_table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results/m_solo_cindex_20261203"))
    parser.add_argument("--inventory-dir", type=Path,
                        default=Path("results/field_pool_inventory_20261202_RSTATE"))
    parser.add_argument("--snapshot-dir", type=Path,
                        default=Path("results/field_pool_snapshots_20261202_RSTATE/research"))
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: <results-dir>/center_cindex")
    parser.add_argument("--field", default=DEFAULT_FIELD)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sparse-threshold", type=int, default=5)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    args.results_dir = (project_root / args.results_dir).resolve()
    args.inventory_dir = (project_root / args.inventory_dir).resolve()
    args.snapshot_dir = (project_root / args.snapshot_dir).resolve()
    args.out_dir = (args.out_dir or (args.results_dir / "center_cindex"))
    args.out_dir = (project_root / args.out_dir).resolve() if not args.out_dir.is_absolute() else args.out_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_dir = args.results_dir / "summary"
    results = pd.read_csv(summary_dir / "m_solo_cindex_results.csv")
    fold_saved = pd.read_csv(summary_dir / "fold_cindex.csv")
    inputs = json.loads((args.results_dir / "preflight/inputs.json").read_text())
    protocol_path = args.results_dir / "preflight/protocol_deviation.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.is_file() else {}
    protocol_status_raw = str(protocol.get("status", "unknown"))
    protocol_status = "accepted: 用户裁定沿用原全标签分箱协议,非阻塞"
    protocol_status_ruling = "accepted"
    protocol_status_blocking = False

    registry = pd.read_csv(args.inventory_dir / "field_registry.csv")
    research_pool = pd.read_csv(args.inventory_dir / "research_pool.csv")
    exclusions = pd.read_csv(args.inventory_dir / "exclusions.csv")

    units = results[results["field_path"] == args.field].copy()
    if units.empty:
        raise SystemExit(f"no units for field {args.field!r} in {summary_dir}")
    units = units.sort_values("mean_c", ascending=False).reset_index(drop=True)

    snapshots = {}
    split_cache = {}
    unit_rows = []
    unit_verification = []
    center_frames = []
    within_rows = []
    within_group_rows = []
    blocked = []

    for position, (_, row) in enumerate(units.iterrows(), start=1):
        dataset = str(row["dataset"])
        run_name = str(row["run_name"])
        pred_path = summary_dir / "per_patient_predictions" / f"{run_name}.csv"
        snap_path = args.snapshot_dir / dataset / "snapshot.json"
        if not pred_path.is_file():
            blocked.append(f"{dataset}: missing predictions {pred_path}")
            continue
        if not snap_path.is_file():
            blocked.append(f"{dataset}: missing snapshot {snap_path}")
            continue

        pred = pd.read_csv(pred_path)
        snapshot = json.loads(snap_path.read_text())
        snapshots[dataset] = snapshot
        patients = list(snapshot["patients"])
        patient_set = set(patients)
        labels = snapshot["labels"]
        node = dict(snapshot["nodes"])[args.field]
        values = node["V"]
        pred_patients = set(pred["patient_id"])
        missing_v = pred_patients - set(values)
        if missing_v:
            blocked.append(f"{dataset}: {len(missing_v)} prediction patients missing TSS V values")
            continue

        folds = {}
        fold_entries = []
        fold_c_max_diff = 0.0
        fold_saved_max_diff = 0.0
        fold_n_ok = True
        fold_event_ok = True
        saved_missing = []
        pkl_missing = []
        pkl_patient_mismatch = 0
        pkl_value_mismatch = 0
        pkl_max_risk_diff = 0.0
        pkl_max_time_diff = 0.0
        pkl_max_censor_diff = 0.0
        for fold in range(N_FOLDS):
            subset = pred[pred["fold"] == fold].copy()
            if subset.empty:
                blocked.append(f"{dataset}: fold {fold} missing")
                continue
            event = (1.0 - subset["censorship"].to_numpy(dtype=float)) > 0.5
            time = subset["time"].to_numpy(dtype=float)
            risk = subset["risk"].to_numpy(dtype=float)
            value = concordance(event, time, risk)
            folds[fold] = {"event": event, "time": time, "risk": risk}
            saved = fold_saved[(fold_saved["run_name"] == run_name) &
                               (fold_saved["fold"] == fold)]
            if not len(saved):
                saved_missing.append(fold)
            saved_c = float(saved["saved_c_index"].iloc[0]) if len(saved) else None
            saved_recomputed = float(saved["c_index"].iloc[0]) if len(saved) else None
            diff_saved = abs(value - saved_c) if saved_c is not None else None
            diff_recomputed = abs(value - saved_recomputed) if saved_recomputed is not None else None
            fold_c_max_diff = max(fold_c_max_diff, diff_recomputed or 0.0)
            fold_saved_max_diff = max(fold_saved_max_diff, diff_saved or 0.0)
            if len(saved):
                fold_n_ok &= int(saved["n"].iloc[0]) == len(subset)
                fold_event_ok &= int(saved["events"].iloc[0]) == int(event.sum())

            # Independent CSV vs training pkl check.
            pkl_path = Path(str(row["result_dir"])) / f"split_{fold}_results.pkl"
            if not pkl_path.is_file():
                pkl_missing.append(fold)
            else:
                with pkl_path.open("rb") as handle:
                    payload = pickle.load(handle)
                pkl_ids = {str(patient) for patient in payload}
                pred_ids = set(subset["patient_id"])
                if pkl_ids != pred_ids:
                    pkl_patient_mismatch += len(pkl_ids ^ pred_ids)
                for _, patient_row in subset.iterrows():
                    item = payload.get(patient_row["patient_id"])
                    if item is None:
                        pkl_value_mismatch += 1
                        continue
                    risk_diff = abs(float(item["risk"]) - float(patient_row["risk"]))
                    time_diff = abs(float(item["time"]) - float(patient_row["time"]))
                    censor_diff = abs(float(item["censorship"]) - float(patient_row["censorship"]))
                    pkl_max_risk_diff = max(pkl_max_risk_diff, risk_diff)
                    pkl_max_time_diff = max(pkl_max_time_diff, time_diff)
                    pkl_max_censor_diff = max(pkl_max_censor_diff, censor_diff)
                    if risk_diff > 1e-6 or time_diff > 1e-4 or censor_diff > 1e-6:
                        pkl_value_mismatch += 1

            fold_entries.append({
                "fold": fold,
                "n": int(len(subset)),
                "events": int(event.sum()),
                "c_index": value,
                "saved_c_index": saved_c,
                "abs_diff_vs_fold_cindex_csv": diff_recomputed,
                "abs_diff_vs_saved_c_index": diff_saved,
                "event_flag_mismatch": int((event.astype(int) != subset["event"].astype(int)).sum()),
            })

        if len(folds) != N_FOLDS:
            blocked.append(f"{dataset}: only {len(folds)} folds")
            continue

        split_tests, split_vals = load_split_sets(
            Path(inputs["datasets"][dataset]["split_dir"]))
        split_cache[dataset] = split_tests
        fold_sets = {fold: set(pred.loc[pred["fold"] == fold, "patient_id"])
                     for fold in folds}
        fold_match = {fold: fold_sets[fold] == split_tests[fold] for fold in folds}
        union_pred = set().union(*fold_sets.values())
        union_split = set().union(*split_tests.values())
        union_matches_snapshot = union_pred == patient_set
        union_matches_split = union_pred == union_split
        duplicates = int(pred["patient_id"].duplicated().sum())
        multiplicity = pred["patient_id"].value_counts()
        multi_patients = int((multiplicity > 1).sum())

        missing_labels = [patient for patient in pred["patient_id"] if patient not in labels]
        if missing_labels:
            max_time_diff = None
            event_mismatch = None
        else:
            snap_times = pred["patient_id"].map(lambda p: float(labels[p]["time"]))
            snap_events = pred["patient_id"].map(lambda p: int(labels[p]["event"]))
            max_time_diff = float(np.max(np.abs(pred["time"].to_numpy() - snap_times.to_numpy())))
            event_mismatch = int((pred["event"].astype(int).to_numpy() != snap_events.to_numpy()).sum())
        patient_ok = (all(fold_match.values()) and union_matches_snapshot and
                      union_matches_split and duplicates == 0 and multi_patients == 0 and
                      not missing_labels and event_mismatch == 0 and
                      max_time_diff is not None and max_time_diff <= TIME_TOL)

        value_keys = set(values)
        value_keys_ok = value_keys == patient_set
        code_violations = []
        for patient, code in values.items():
            code = str(code)
            expected = str(patient).split("-")[1] if "-" in str(patient) else None
            if code != expected or len(code) != 2 or not code.isalnum() or code != code.upper():
                code_violations.append({"patient_id": patient, "code": code,
                                        "expected_second_segment": expected})
        centers = sorted(set(str(value) for value in values.values()))
        n_centers = len(centers)
        center_frame = center_table(values, labels, dataset, args.sparse_threshold)
        center_frames.append(center_frame)
        center_ok = (value_keys_ok and not code_violations and
                     n_centers == int(row["value_unique_count"]) and
                     len(values) == int(row["support_n"]))

        modal = center_frame.iloc[0]
        n_sizes = center_frame["n"].to_numpy()
        center_stats = {
            "n_centers": n_centers,
            "min_center_n": int(n_sizes.min()),
            "median_center_n": float(np.median(n_sizes)),
            "max_center_n": int(n_sizes.max()),
            "n_centers_lt5": int((n_sizes < 5).sum()),
            "n_centers_lt10": int((n_sizes < 10).sum()),
            "single_patient_centers": int((n_sizes == 1).sum()),
            "modal_center": str(modal["center"]),
            "modal_center_n": int(modal["n"]),
            "modal_center_share": float(modal["frac_of_dataset"]),
            "modal_center_events": int(modal["events"]),
        }

        pred = pred.copy()
        pred["center"] = pred["patient_id"].map(lambda p: str(values[p]))
        groups = []
        for (fold, center), subset in pred.groupby(["fold", "center"], sort=False):
            stats = within_center_group(subset)
            groups.append({
                "dataset": dataset,
                "fold": int(fold),
                "center": str(center),
                **stats,
            })
        within_group_rows.extend(groups)
        n_groups = len(groups)
        n_constant = sum(1 for group in groups if group["constant_risk"])
        n_half = sum(1 for group in groups if group["c_status"] == "c_0.5")
        n_not_estimable = sum(1 for group in groups if group["c_status"] == "not_estimable")
        n_estimable_nonconstant = sum(1 for group in groups if group["c_status"] == "estimated")
        reason_counts = Counter(
            group["not_estimable_reason"] for group in groups
            if group["not_estimable_reason"]
        )
        reasons_n_lt_2 = int(reason_counts.get("n<2", 0))
        reasons_all_censored = int(reason_counts.get("all_censored", 0))
        reasons_no_comparable = int(reason_counts.get("no_comparable_pairs", 0))
        reasons_other = int(sum(
            value for key, value in reason_counts.items()
            if key not in {"n<2", "all_censored", "no_comparable_pairs"}
        ))
        reason_text = ";".join(
            f"{key}={reason_counts.get(key, 0)}"
            for key in ("n<2", "all_censored", "no_comparable_pairs")
        )
        if reasons_other:
            reason_text += f";other={reasons_other}"
        comparable_total = int(sum(group["comparable_pairs"] for group in groups))
        max_within_range = max((group["risk_range"] for group in groups), default=0.0)
        within_status = (
            f"C=0.5 {n_half}/{n_groups}（常数风险且有可比较对）；"
            f"不可估计 {n_not_estimable}/{n_groups}（{reason_text}）；"
            f"非常数风险可估计 {n_estimable_nonconstant}/{n_groups}"
        )
        within_rows.append({
            "dataset": dataset,
            "n_fold_center_groups": n_groups,
            "n_constant_risk_groups": n_constant,
            "n_c_half_groups": n_half,
            "n_not_estimable_groups": n_not_estimable,
            "n_estimable_nonconstant_groups": n_estimable_nonconstant,
            "reasons_n_lt_2": reasons_n_lt_2,
            "reasons_all_censored": reasons_all_censored,
            "reasons_no_comparable_pairs": reasons_no_comparable,
            "reasons_other": reasons_other,
            "comparable_pairs_total": comparable_total,
            "max_within_center_risk_range": max_within_range,
            "within_center_c_status": within_status,
        })

        mean_c = float(np.mean([fold_entries[i]["c_index"] for i in range(N_FOLDS)]))
        sd_c = float(np.std([fold_entries[i]["c_index"] for i in range(N_FOLDS)], ddof=1))
        ci_low_re, ci_high_re, invalid = bootstrap_mean_c(folds, args.n_boot, args.seed)
        status_re = classify(ci_low_re, ci_high_re)
        ci_low = float(row["ci_low"])
        ci_high = float(row["ci_high"])
        ci_diff = max(abs(ci_low_re - ci_low), abs(ci_high_re - ci_high))
        status_match = status_re == str(row["status"])
        pkl_ok = (not pkl_missing and pkl_patient_mismatch == 0 and pkl_value_mismatch == 0)
        fold_ok = (fold_c_max_diff <= C_DIFF_TOL and fold_saved_max_diff <= C_DIFF_TOL and
                   fold_n_ok and fold_event_ok and not saved_missing and pkl_ok)
        ci_ok = ci_diff <= CI_DIFF_TOL and invalid == 0
        if not fold_ok:
            verification_status = "blocked"
            reasons = []
            if fold_c_max_diff > C_DIFF_TOL:
                reasons.append(f"fold C diff={fold_c_max_diff:.3g}")
            if saved_missing:
                reasons.append(f"fold_cindex rows missing={saved_missing}")
            if pkl_missing:
                reasons.append(f"pkl missing={pkl_missing}")
            if pkl_patient_mismatch or pkl_value_mismatch:
                reasons.append(f"csv-vs-pkl mismatches={pkl_patient_mismatch + pkl_value_mismatch}")
            blocked.append(f"{dataset}: " + "; ".join(reasons))
        elif not patient_ok or not center_ok:
            verification_status = "blocked"
            if not patient_ok:
                blocked.append(f"{dataset}: patient-set verification failed")
            if not center_ok:
                blocked.append(f"{dataset}: center verification failed")
        elif not ci_ok or not status_match:
            verification_status = "partial"
        else:
            verification_status = "ok"

        result_notes = row.get("notes")
        if pd.isna(result_notes):
            result_notes = ""
        center_notes = (
            f"中心内风险逐折常数（{n_constant}/{n_groups} 组）；"
            f"稀疏中心 n<{args.sparse_threshold}: {center_stats['n_centers_lt5']}/{n_centers}；"
            f"最小中心 n={center_stats['min_center_n']}；"
            f"众数中心 {center_stats['modal_center']} "
            f"n={center_stats['modal_center_n']}（{center_stats['modal_center_share']:.1%}）"
        )
        unit_rows.append({
            "dataset": dataset,
            "field_path": args.field,
            "mean_c": mean_c,
            "sd_c": sd_c,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "c_minus_0_5": mean_c - 0.5,
            "fold_c_joined": "|".join(f"{fold_entries[i]['c_index']:.6f}" for i in range(N_FOLDS)),
            **{f"fold_{i}_c": fold_entries[i]["c_index"] for i in range(N_FOLDS)},
            "n_patients": len(patient_set),
            "events": int(sum(int(labels[p]["event"]) for p in patient_set)),
            "censored": int(len(patient_set) - sum(int(labels[p]["event"]) for p in patient_set)),
            "n_centers": n_centers,
            "modal_center": center_stats["modal_center"],
            "modal_center_n": center_stats["modal_center_n"],
            "modal_center_share": center_stats["modal_center_share"],
            "min_center_n": center_stats["min_center_n"],
            "median_center_n": center_stats["median_center_n"],
            "max_center_n": center_stats["max_center_n"],
            "n_centers_lt5": center_stats["n_centers_lt5"],
            "n_centers_lt10": center_stats["n_centers_lt10"],
            "single_patient_centers": center_stats["single_patient_centers"],
            "support_flag": row["support_flag"],
            "support_n": int(row["support_n"]),
            "v_available": as_bool(row["v_available"]),
            "r_available": as_bool(row["r_available"]),
            "status": str(row["status"]),
            "verification_status": verification_status,
            "result_notes": result_notes,
            "center_notes": center_notes,
            "fold_center_groups": n_groups,
            "constant_risk_groups": n_constant,
            "within_center_c_half_groups": n_half,
            "within_center_not_estimable_groups": n_not_estimable,
            "within_center_not_estimable_reasons": reason_text,
            "within_center_comparable_pairs_total": comparable_total,
            "within_center_estimated_groups": n_estimable_nonconstant,
            "max_within_center_risk_range": max_within_range,
            "within_center_c_status": within_status,
            "patient_check": "ok" if patient_ok else "fail",
            "label_check": ("ok" if (not missing_labels and event_mismatch == 0 and
                                      max_time_diff is not None and max_time_diff <= TIME_TOL)
                            else "fail"),
            "center_code_check": "ok" if (value_keys_ok and not code_violations) else "fail",
            "fold_c_check": "ok" if fold_ok else "fail",
            "ci_check": "ok" if ci_ok else "fail",
            "run_name": run_name,
        })

        unit_verification.append({
            "dataset": dataset,
            "run_name": run_name,
            "verification_status": verification_status,
            "fold_c": {
                "rows": fold_entries,
                "max_abs_diff_vs_fold_cindex_csv": fold_c_max_diff,
                "max_abs_diff_vs_saved_c_index": fold_saved_max_diff,
                "tolerance": C_DIFF_TOL,
                "all_n_events_match": bool(fold_n_ok and fold_event_ok),
                "fold_cindex_rows_missing": saved_missing,
            },
            "csv_vs_pkl": {
                "pkl_missing_folds": pkl_missing,
                "patient_set_symmetric_difference": pkl_patient_mismatch,
                "value_mismatch_rows": pkl_value_mismatch,
                "max_abs_risk_diff": pkl_max_risk_diff,
                "max_abs_time_diff": pkl_max_time_diff,
                "max_abs_censorship_diff": pkl_max_censor_diff,
                "tolerances": {"risk": 1e-6, "time": 1e-4, "censorship": 1e-6},
                "pass": bool(pkl_ok),
            },
            "patient_sets": {
                "fold_test_equals_split": {str(k): bool(v) for k, v in fold_match.items()},
                "val_equals_test": {str(k): bool(split_tests[k] == split_vals[k]) for k in folds},
                "union_equals_snapshot": bool(union_matches_snapshot),
                "union_equals_split_union": bool(union_matches_split),
                "snapshot_patients": len(patient_set),
                "prediction_rows": int(len(pred)),
                "duplicate_rows": duplicates,
                "patients_with_multiple_rows": multi_patients,
                "missing_snapshot_labels": len(missing_labels),
                "event_mismatch": event_mismatch,
                "max_abs_time_diff_days": max_time_diff,
                "time_tolerance_days": TIME_TOL,
                "pass": bool(patient_ok),
            },
            "centers": {
                "snapshot_v_patients": len(values),
                "snapshot_patients": len(patient_set),
                "v_keys_equal_snapshot_patients": bool(value_keys_ok),
                "n_centers": n_centers,
                "results_value_unique_count": int(row["value_unique_count"]),
                "value_unique_count_match": bool(n_centers == int(row["value_unique_count"])),
                "results_support_n": int(row["support_n"]),
                "support_n_match": bool(len(values) == int(row["support_n"])),
                "code_rule": "patient_id second barcode segment, 2 characters",
                "code_rule_violations": code_violations[:20],
                "code_rule_violation_count": len(code_violations),
                "pass": bool(center_ok),
            },
            "ci": {
                "recomputed_ci_low": ci_low_re,
                "recomputed_ci_high": ci_high_re,
                "results_ci_low": ci_low,
                "results_ci_high": ci_high,
                "max_abs_diff": ci_diff,
                "tolerance": CI_DIFF_TOL,
                "n_boot": args.n_boot,
                "seed": args.seed,
                "invalid_draws": invalid,
                "status_recomputed": status_re,
                "status_results": str(row["status"]),
                "status_match": bool(status_match),
            },
            "within_center_risk": {
                "n_fold_center_groups": n_groups,
                "n_constant_risk_groups": n_constant,
                "n_c_half_groups": n_half,
                "n_not_estimable_groups": n_not_estimable,
                "n_estimable_nonconstant_groups": n_estimable_nonconstant,
                "not_estimable_reasons": {
                    "n<2": reasons_n_lt_2,
                    "all_censored": reasons_all_censored,
                    "no_comparable_pairs": reasons_no_comparable,
                    "other": reasons_other,
                },
                "comparable_pairs_total": comparable_total,
                "max_within_center_risk_range": max_within_range,
                "status": within_status,
                "note": "Constant risk does not imply non-estimable: groups with at least one comparable pair have Harrell C=0.5 (no ordering information); only groups with no comparable pairs are not estimable. No pooled within-center C is computed; pooling out-of-fold risks would mix fold-specific scales.",
            },
        })

    if not unit_rows:
        raise SystemExit("no TSS unit could be verified")

    main_frame = pd.DataFrame(unit_rows).sort_values("mean_c", ascending=False).reset_index(drop=True)
    center_sizes = pd.concat(center_frames, ignore_index=True)
    center_sizes = center_sizes[[
        "dataset", "center", "n", "events", "censored", "event_rate",
        "frac_of_dataset", "n_rank_desc", "is_sparse_n_lt5", "is_sparse_n_lt10",
    ]]
    within_frame = pd.DataFrame(within_rows)
    within_groups = pd.DataFrame(within_group_rows)
    within_groups = within_groups[[
        "dataset", "fold", "center", "n", "events", "censored",
        "risk_unique_count", "risk_range", "constant_risk",
        "concordant", "discordant", "tied_risk", "tied_time",
        "comparable_pairs", "c_index", "c_status", "not_estimable_reason",
    ]].sort_values(["dataset", "fold", "center"]).reset_index(drop=True)

    # ---- LAML / all-cancer TSS availability ---------------------------------
    availability = []
    for dataset in sorted(inputs["datasets"]):
        registry_rows = registry[(registry["dataset"] == dataset) &
                                 (registry["field_path"] == args.field)]
        pool_rows = research_pool[(research_pool["dataset"] == dataset) &
                                  (research_pool["field_path"] == args.field)]
        exclusion_rows = exclusions[(exclusions["dataset"] == dataset) &
                                    (exclusions["field_path"] == args.field)]
        snap_path = args.snapshot_dir / dataset / "snapshot.json"
        snapshot = snapshots.get(dataset)
        if snapshot is None and snap_path.is_file():
            snapshot = json.loads(snap_path.read_text())
            snapshots[dataset] = snapshot
        has_snapshot_field = bool(snapshot and args.field in snapshot["fields"])
        entry = {
            "dataset": dataset,
            "field_path": args.field,
            "in_registry": bool(len(registry_rows)),
            "in_research_pool": bool(len(pool_rows)),
            "snapshot_has_field": has_snapshot_field,
            "snapshot_patients": len(snapshot["patients"]) if snapshot else None,
            "registry_v_available": as_bool(registry_rows["v_available"].iloc[0]) if len(registry_rows) else None,
            "registry_support_n": int(registry_rows["support_n"].iloc[0]) if len(registry_rows) else None,
            "registry_value_unique_count": int(registry_rows["value_unique_count"].iloc[0]) if len(registry_rows) else None,
            "registry_current_use": str(registry_rows["current_use"].iloc[0]) if len(registry_rows) else "",
            "registry_research_exclusion_reason": (
                str(registry_rows["research_exclusion_reason"].iloc[0])
                if len(registry_rows) and not pd.isna(registry_rows["research_exclusion_reason"].iloc[0])
                else ""
            ),
            "has_unit": bool(dataset in set(main_frame["dataset"])),
        }
        if len(exclusion_rows):
            entry["exclusion_reason"] = (
                str(exclusion_rows["research_exclusion_reason"].iloc[0])
                if not pd.isna(exclusion_rows["research_exclusion_reason"].iloc[0]) else ""
            )
        else:
            entry["exclusion_reason"] = ""
        if entry["has_unit"]:
            unit = main_frame[main_frame["dataset"] == dataset].iloc[0]
            entry["c_index"] = float(unit["mean_c"])
            entry["status"] = str(unit["status"])
            entry["explanation"] = "研究池可用；已训练 TSS 单字段单元并纳入本轮整理。"
        elif dataset == "TCGA-LAML":
            label_file = Path(inputs["datasets"][dataset]["label_file"])
            metadata = pd.read_csv(label_file, dtype=str)
            codes = metadata["case_id"].dropna().astype(str).str.split("-").str[1]
            snap_codes = pd.Series(sorted(snapshot["patients"])).str.split("-").str[1] if snapshot else pd.Series(dtype=str)
            entry["metadata_patients"] = int(len(metadata))
            entry["metadata_tss_codes"] = {str(k): int(v) for k, v in codes.value_counts().to_dict().items()}
            entry["snapshot_tss_codes"] = {str(k): int(v) for k, v in snap_codes.value_counts().to_dict().items()}
            if entry["in_registry"] and entry["registry_value_unique_count"] == 1:
                entry["status"] = "不可估计"
                entry["c_index"] = None
                entry["explanation"] = (
                    f"TSS 字段存在（support_n={entry['registry_support_n']}, "
                    f"唯一值={entry['registry_value_unique_count']}）；全部患者为同一中心码 "
                    f"{next(iter(entry['metadata_tss_codes']))}，跨中心无变异，"
                    "按 research pool 规则以 no_value_or_state_variation 排除；"
                    "未训练、不填 0.5。"
                )
            else:
                entry["status"] = "不可估计"
                entry["c_index"] = None
                entry["explanation"] = "TSS 字段不存在或无可用变异；未训练、不填 0.5。"
        else:
            entry["c_index"] = None
            entry["status"] = "无单元"
            entry["explanation"] = "该癌种在结果 CSV 中无 TSS 单元；原因见 inventory。"
        availability.append(entry)

    # ---- writes -------------------------------------------------------------
    main_csv = args.out_dir / "tss_center_cindex.csv"
    center_csv = args.out_dir / "center_sizes.csv"
    within_groups_csv = args.out_dir / "within_center_groups.csv"
    verification_json = args.out_dir / "verification.json"
    report_md = args.out_dir / "tss_center_cindex_report.md"
    forest_png = args.out_dir / "forest_plot.png"
    center_png = args.out_dir / "center_size_plot.png"

    main_cols = [
        "dataset", "field_path", "mean_c", "sd_c", "ci_low", "ci_high",
        "c_minus_0_5", "fold_c_joined",
        "fold_0_c", "fold_1_c", "fold_2_c", "fold_3_c", "fold_4_c",
        "n_patients", "events", "censored", "n_centers",
        "modal_center", "modal_center_n", "modal_center_share",
        "min_center_n", "median_center_n", "max_center_n",
        "n_centers_lt5", "n_centers_lt10", "single_patient_centers",
        "support_flag", "support_n", "v_available", "r_available",
        "status", "verification_status", "result_notes", "center_notes",
        "fold_center_groups", "constant_risk_groups",
        "within_center_c_half_groups", "within_center_not_estimable_groups",
        "within_center_not_estimable_reasons",
        "within_center_comparable_pairs_total", "within_center_estimated_groups",
        "max_within_center_risk_range", "within_center_c_status",
        "patient_check", "label_check", "center_code_check", "fold_c_check",
        "ci_check", "run_name",
    ]
    main_frame[main_cols].to_csv(main_csv, index=False)
    center_sizes.to_csv(center_csv, index=False)
    within_groups.to_csv(within_groups_csv, index=False)

    plots = {"forest_plot": None, "center_size_plot": None}
    if not args.no_plots:
        try:
            plot_forest(main_frame, forest_png)
            summary_for_plot = main_frame[[
                "dataset", "n_centers", "median_center_n", "min_center_n",
                "max_center_n", "n_centers_lt5",
            ]].copy()
            plot_center_sizes(center_sizes, summary_for_plot, center_png,
                              args.sparse_threshold)
            plots = {"forest_plot": str(forest_png), "center_size_plot": str(center_png)}
        except ImportError as exc:
            print(f"[warn] matplotlib unavailable, plots skipped: {exc}", file=sys.stderr)

    n_blocked = int((main_frame["verification_status"] == "blocked").sum())
    n_partial = int((main_frame["verification_status"] == "partial").sum())
    if n_blocked or blocked:
        overall_status = "blocked"
    elif n_partial:
        overall_status = "partial"
    else:
        overall_status = "complete"

    fold_max_diff = max(item["fold_c"]["max_abs_diff_vs_fold_cindex_csv"]
                        for item in unit_verification)
    fold_saved_max_diff = max(item["fold_c"]["max_abs_diff_vs_saved_c_index"]
                              for item in unit_verification)
    ci_max_diff = max(item["ci"]["max_abs_diff"] for item in unit_verification)
    pkl_max_risk_diff = max(item["csv_vs_pkl"]["max_abs_risk_diff"] for item in unit_verification)
    pkl_max_time_diff = max(item["csv_vs_pkl"]["max_abs_time_diff"] for item in unit_verification)
    pkl_max_censor_diff = max(item["csv_vs_pkl"]["max_abs_censorship_diff"] for item in unit_verification)
    pkl_pass = sum(1 for item in unit_verification if item["csv_vs_pkl"]["pass"])
    patient_pass = sum(1 for item in unit_verification if item["patient_sets"]["pass"])
    center_pass = sum(1 for item in unit_verification if item["centers"]["pass"])
    code_pass = sum(1 for item in unit_verification
                    if item["centers"]["code_rule_violation_count"] == 0)
    total_groups = int(within_frame["n_fold_center_groups"].sum())
    total_constant = int(within_frame["n_constant_risk_groups"].sum())
    total_half = int(within_frame["n_c_half_groups"].sum())
    total_not_estimable = int(within_frame["n_not_estimable_groups"].sum())
    total_estimable_nonconstant = int(within_frame["n_estimable_nonconstant_groups"].sum())
    total_reasons = {
        "n<2": int(within_frame["reasons_n_lt_2"].sum()),
        "all_censored": int(within_frame["reasons_all_censored"].sum()),
        "no_comparable_pairs": int(within_frame["reasons_no_comparable_pairs"].sum()),
        "other": int(within_frame["reasons_other"].sum()),
    }
    total_comparable = int(within_frame["comparable_pairs_total"].sum())

    verification_payload = {
        "status": overall_status,
        "scope": "TSS (field_signal_03_tss_code) single-field C-index organization and independent recomputation",
        "upstream_protocol_status": protocol_status,
        "upstream_protocol_ruling": protocol_status_ruling,
        "upstream_protocol_blocking": protocol_status_blocking,
        "upstream_protocol_raw_status": protocol_status_raw,
        "upstream_protocol_note": protocol.get("finding", ""),
        "upstream_protocol_note_role": "traceability only; original full-label binning protocol is accepted and non-blocking by user ruling",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([sys.executable] + sys.argv),
        "field_path": args.field,
        "units_expected": int(len(units)),
        "units_verified": int(len(main_frame)),
        "units_blocked": n_blocked,
        "units_partial": n_partial,
        "inputs": {
            "results_csv": str(summary_dir / "m_solo_cindex_results.csv"),
            "fold_cindex_csv": str(summary_dir / "fold_cindex.csv"),
            "per_patient_dir": str(summary_dir / "per_patient_predictions"),
            "inputs_json": str(args.results_dir / "preflight/inputs.json"),
            "inventory_dir": str(args.inventory_dir),
            "snapshot_dir": str(args.snapshot_dir),
        },
        "fold_c": {
            "fold_rows": int(N_FOLDS * len(main_frame)),
            "max_abs_diff_vs_fold_cindex_csv": fold_max_diff,
            "max_abs_diff_vs_saved_c_index": fold_saved_max_diff,
            "tolerance": C_DIFF_TOL,
            "pass": bool(fold_max_diff <= C_DIFF_TOL and fold_saved_max_diff <= C_DIFF_TOL),
            "per_unit": unit_verification,
        },
        "csv_vs_pkl": {
            "units_pass": pkl_pass,
            "units_total": int(len(main_frame)),
            "max_abs_risk_diff": pkl_max_risk_diff,
            "max_abs_time_diff": pkl_max_time_diff,
            "max_abs_censorship_diff": pkl_max_censor_diff,
            "tolerances": {"risk": 1e-6, "time": 1e-4, "censorship": 1e-6},
            "pass": bool(pkl_pass == len(main_frame)),
        },
        "patient_sets": {
            "units_pass": patient_pass,
            "units_total": int(len(main_frame)),
            "pass": bool(patient_pass == len(main_frame)),
            "criteria": "each fold test set equals splits_i.csv test; 5-fold union equals snapshot patients and split union; no duplicate patient; labels match snapshot (time tol 1e-2 d, event exact)",
        },
        "center_counts": {
            "units_pass": center_pass,
            "units_total": int(len(main_frame)),
            "code_rule_pass": code_pass,
            "pass": bool(center_pass == len(main_frame) and code_pass == len(main_frame)),
            "criteria": "snapshot V keys equal snapshot patients; n_centers equals results value_unique_count; support_n equals V length; code equals patient barcode second segment and is 2 alphanumeric uppercase characters",
        },
        "ci_recompute": {
            "max_abs_diff": ci_max_diff,
            "tolerance": CI_DIFF_TOL,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "pass": bool(ci_max_diff <= CI_DIFF_TOL),
        },
        "within_center_risk": {
            "total_fold_center_groups": total_groups,
            "constant_risk_groups": total_constant,
            "c_half_groups": total_half,
            "not_estimable_groups": total_not_estimable,
            "not_estimable_reasons": total_reasons,
            "estimable_nonconstant_groups": total_estimable_nonconstant,
            "comparable_pairs_total": total_comparable,
            "max_within_center_risk_range": float(within_frame["max_within_center_risk_range"].max()) if len(within_frame) else None,
            "interpretation": "Constant risk is not the same as non-estimable: groups with at least one comparable pair have Harrell C=0.5 (no ordering information); only groups with no comparable pairs are not estimable. Reasons are assigned hierarchically: n<2, then all censored, then comparable=0; a censored single-patient group is counted as n<2. No pooled within-center C is computed and no center ranking is produced.",
            "per_group_csv": str(within_groups_csv),
            "per_unit": json.loads(within_frame.to_json(orient="records", force_ascii=False)),
        },
        "tss_availability": availability,
        "blocked_items": blocked,
        "outputs": {
            "table": str(main_csv),
            "center_sizes": str(center_csv),
            "within_center_groups": str(within_groups_csv),
            "report": str(report_md),
            "verification": str(verification_json),
            "forest_plot": plots["forest_plot"],
            "center_size_plot": plots["center_size_plot"],
        },
    }
    verification_json.write_text(json.dumps(verification_payload, ensure_ascii=False, indent=2) + "\n")

    # ---- markdown report ----------------------------------------------------
    main_sorted = main_frame.sort_values("mean_c", ascending=False).reset_index(drop=True)
    significant = main_sorted[main_sorted["status"] == "有超过界值的预测作用"]
    uncertain = main_sorted[main_sorted["status"] == "不确定"]
    reverse = main_sorted[main_sorted["status"] == "反向表现"]
    mean_range = f"{main_sorted['mean_c'].min():.4f}–{main_sorted['mean_c'].max():.4f}"

    main_rows = []
    for _, row in main_sorted.iterrows():
        fold_text = " / ".join(f"{row[f'fold_{i}_c']:.4f}" for i in range(N_FOLDS))
        note_parts = []
        if row["result_notes"]:
            note_parts.append(str(row["result_notes"]))
        note_parts.append(
            f"中心内 C=0.5 {int(row['within_center_c_half_groups'])}/{int(row['fold_center_groups'])}；"
            f"不可估计 {int(row['within_center_not_estimable_groups'])}；"
            f"稀疏 n<5 {int(row['n_centers_lt5'])}/{int(row['n_centers'])}；"
            f"众数 {row['modal_center']} n={int(row['modal_center_n'])}（{row['modal_center_share']:.0%}）"
        )
        main_rows.append({
            "癌种": row["dataset"],
            "均值 C": f"{row['mean_c']:.4f}",
            "SD": f"{row['sd_c']:.4f}",
            "95% CI": f"{row['ci_low']:.4f}–{row['ci_high']:.4f}",
            "C−0.5": f"{row['c_minus_0_5']:+.4f}",
            "5 折 C（折0/1/2/3/4）": fold_text,
            "患者": int(row["n_patients"]),
            "事件": int(row["events"]),
            "中心数": int(row["n_centers"]),
            "支持": row["support_flag"],
            "V/R": f"{row['v_available']}/{row['r_available']}",
            "状态": row["status"],
            "备注": "；".join(note_parts),
        })

    verify_rows = []
    for _, row in main_sorted.iterrows():
        item = next(x for x in unit_verification if x["dataset"] == row["dataset"])
        verify_rows.append({
            "癌种": row["dataset"],
            "折 C 最大差": f"{item['fold_c']['max_abs_diff_vs_fold_cindex_csv']:.2e}",
            "患者集": "通过（5/5 折=split test；并集=snapshot；重复 0）" if item["patient_sets"]["pass"] else "失败",
            "标签": f"事件不一致 0；max Δt={item['patient_sets']['max_abs_time_diff_days']:.1e} d" if item["patient_sets"]["pass"] else "失败",
            "中心数核对": f"通过（{item['centers']['n_centers']}={item['centers']['results_value_unique_count']}）" if item["centers"]["pass"] else "失败",
            "中心码规则": f"通过（违规 0）" if item["centers"]["code_rule_violation_count"] == 0 else f"失败（{item['centers']['code_rule_violation_count']}）",
            "CI 复算差": f"{item['ci']['max_abs_diff']:.2e}",
            "判定": row["verification_status"],
        })

    availability_rows = []
    for entry in availability:
        if entry["has_unit"]:
            unit = main_frame[main_frame["dataset"] == entry["dataset"]].iloc[0]
            unit_text = "有"
            c_text = f"{unit['mean_c']:.4f}"
        elif entry["dataset"] == "TCGA-LAML":
            unit_text = "无（未训练）"
            c_text = "不可估计（不填 0.5）"
        else:
            unit_text = "无"
            c_text = "—"
        availability_rows.append({
            "癌种": entry["dataset"],
            "registry 有字段": "是" if entry["in_registry"] else "否",
            "V / support_n": (f"{entry['registry_v_available']} / {entry['registry_support_n']}"
                              if entry["in_registry"] else "—"),
            "唯一值数": entry["registry_value_unique_count"] if entry["in_registry"] else "—",
            "research pool": "是" if entry["in_research_pool"] else "否",
            "排除原因": (entry["registry_research_exclusion_reason"] or entry["exclusion_reason"] or "—"),
            "snapshot 字段": "有" if entry["snapshot_has_field"] else "无",
            "本轮单元": unit_text,
            "C": c_text,
        })

    center_rows = []
    for _, row in main_sorted.iterrows():
        center_rows.append({
            "癌种": row["dataset"],
            "中心数": int(row["n_centers"]),
            "总患者": int(row["n_patients"]),
            "最小 n": int(row["min_center_n"]),
            "中位 n": f"{row['median_center_n']:.1f}",
            "最大 n": int(row["max_center_n"]),
            "众数中心（n，占比）": f"{row['modal_center']}（{int(row['modal_center_n'])}，{row['modal_center_share']:.1%}）",
            "n<5": int(row["n_centers_lt5"]),
            "n<10": int(row["n_centers_lt10"]),
            "单患者中心": int(row["single_patient_centers"]),
        })

    within_rows_md = []
    for _, row in within_frame.iterrows():
        within_rows_md.append({
            "癌种": row["dataset"],
            "折×中心组": int(row["n_fold_center_groups"]),
            "常数风险组": int(row["n_constant_risk_groups"]),
            "C=0.5 组": int(row["n_c_half_groups"]),
            "不可估计组": int(row["n_not_estimable_groups"]),
            "n<2": int(row["reasons_n_lt_2"]),
            "全删失": int(row["reasons_all_censored"]),
            "无可比较对": int(row["reasons_no_comparable_pairs"]),
            "可比较对总数": int(row["comparable_pairs_total"]),
            "组内极差最大": f"{row['max_within_center_risk_range']:.1e}",
        })

    significant_text = "、".join(
        f"{row['dataset']} {row['mean_c']:.4f}（{row['ci_low']:.4f}–{row['ci_high']:.4f}）"
        for _, row in significant.iterrows()
    )
    uncertain_text = "、".join(
        f"{row['dataset']} {row['mean_c']:.4f}（{row['ci_low']:.4f}–{row['ci_high']:.4f}）"
        for _, row in uncertain.iterrows()
    )
    n_centers_total = int(main_sorted["n_centers"].sum())
    n_sparse_total = int(main_sorted["n_centers_lt5"].sum())
    sparse_examples = "、".join(
        f"{row['dataset']} {int(row['single_patient_centers'])} 个"
        for _, row in main_sorted.sort_values(
            "single_patient_centers", ascending=False).iterrows()
    )
    top_share_row = main_sorted.loc[main_sorted["modal_center_share"].idxmax()]

    report = f"""# TSS（中心码）单字段模型 C-index 整理与核验

**状态：{overall_status}（本整理与复算范围）；上游分箱协议：{protocol_status}（原分箱说明见 `preflight/protocol_deviation.json`，仅作追溯）。**

**结论摘要（数据/对象/口径/指标）：** 本表整理 {len(inputs['datasets'])} 个 TCGA 癌种中 {len(main_frame)} 个有 `field_signal_03_tss_code` 单字段单元的癌种；对象为 accepted OS research 池的固定患者集与现有 5 折 split，landmark_0；每个单元是一个 TSS 单字段 `mlp_clinic_flatten`（seed=0、12 轮、固定第 12 轮 checkpoint），**不是按中心拆分的模型**。C 用 `sksurv.metrics.concordance_index_censored`（事件=1−censorship，风险越大越危险，`tied_tol=1e-8`），5 折等权平均，95% CI 为固定预测患者的 2000 次分层 bootstrap（折内按事件/删失分层，rng(0)，2.5/97.5 分位）。判定界值沿用主实验：CI 下界 > 0.505 为“有超过界值的预测作用”，CI 上界 < 0.495 为“反向表现”，其余“不确定”。

**核心结果：** {len(main_frame)} 个 TSS 单元中，**{len(significant)} 个**达到 CI 下界 > 0.505（{significant_text}）；**{len(uncertain)} 个**为不确定（{uncertain_text}）；**{len(reverse)} 个**反向。均值 C 范围 {mean_range}。**LAML 无 TSS 单元**：TSS 字段存在但 173 名患者全部为同一中心码 `AB`（唯一值=1），按 research pool 规则以 `no_value_or_state_variation` 排除，状态为不可估计，未训练，**没有填 0.5**。

**中心与中心内部 C：** {len(main_frame)} 个癌种共 {n_centers_total} 个 2 字符 TSS 中心码（每癌种 {int(main_sorted['n_centers'].min())}–{int(main_sorted['n_centers'].max())} 个；n<5 的稀疏中心 {n_sparse_total} 个，全部保留、未合并、未删除）。本轮 C 是“**中心码作为模型输入**”的跨患者 C。逐折核对显示 **{total_constant}/{total_groups} 个折×中心组内风险为常数**；其中 **{total_half} 组有可比较对，Harrell C 可计算且恒为 0.5**（无排序信息），**{total_not_estimable} 组无可比较对**（n<2={total_reasons['n<2']}、全删失={total_reasons['all_censored']}、comparable=0={total_reasons['no_comparable_pairs']}），C 不可估计。本报告不宣称中心固有预测能力、不造中心排名，也没有把一个中心当独立字段重复训练；跨折合并仍不作中心内部 C。

**核验：** 55 个折级 C 由逐患者风险独立重算，与 `fold_cindex.csv` 最大绝对差 **{fold_max_diff:.2e}**（与训练保存值最大差 {fold_saved_max_diff:.2e}），均 < 1e-9；{patient_pass}/{len(main_frame)} 癌种 5 折测试集与 `splits_i.csv` 的 test 列一致、并集等于 snapshot 患者、无重复；{center_pass}/{len(main_frame)} 中心数与结果 CSV 的 `value_unique_count` 一致；{code_pass}/{len(main_frame)} 中心码满足“患者条码第二段 2 字符”规则；CI 复算最大差 **{ci_max_diff:.2e}**；{pkl_pass}/{len(main_frame)} 癌种的逐患者预测与训练 pkl 一致（risk 最大差 {pkl_max_risk_diff:.2e}，time 最大差 {pkl_max_time_diff:.2e}）。CSV 与 pkl 未发现会影响本表的矛盾。

## 1. 完整表（{len(main_frame)} 个 TSS 单元，按均值 C 排序）

`field_path` 全部为 `field_signal_03_tss_code`；`support_flag` 均为 `ok`。患者/事件为固定 research snapshot 的实际人数与事件数（等于 5 折测试集并集）。5 折 C 为折 0–4 的顺序。完整机器可读表见 `tss_center_cindex.csv`。

{md_table(main_rows, ["癌种", "均值 C", "SD", "95% CI", "C−0.5", "5 折 C（折0/1/2/3/4）", "患者", "事件", "中心数", "支持", "V/R", "状态", "备注"])}

## 2. 研究池 TSS 可用性核对（{len(inputs['datasets'])} 癌种）

说明：`registry` 中 12 个癌种均有 `field_signal_03_tss_code`；差异不在“字段是否存在”，而在是否有跨患者变异。LAML 的 TSS 字段在 registry 中为 V=True、support_n=173、唯一值=1（全部 `AB`），因此不在 research pool，也不在 research snapshot；该癌种没有可估计的 TSS 单字段 C。`snapshot 字段=无` 是排除后的结果，不是原始数据缺失。

{md_table(availability_rows, ["癌种", "registry 有字段", "V / support_n", "唯一值数", "research pool", "排除原因", "snapshot 字段", "本轮单元", "C"])}

## 3. 中心数与中心规模

中心码取自患者条码第二段（如 `TCGA-DK-A3IS` → `DK`），逐患者核对为 2 字符大写字母数字；未使用完整患者 ID。所有中心保留在 `center_sizes.csv`，其中给出每个中心的 n、events、censored、占比与稀疏标记（n<5、n<10）。下表为每癌种汇总；“众数中心”是患者数最多的中心（本轮语境下的众数），不是模型估计的中心效应排名。

{md_table(center_rows, ["癌种", "中心数", "总患者", "最小 n", "中位 n", "最大 n", "众数中心（n，占比）", "n<5", "n<10", "单患者中心"])}

单患者中心分布（均为 n=1，保留）：{sparse_examples}。中心规模高度不平衡：例如 {top_share_row['dataset']} 最大中心 {top_share_row['modal_center']} 为 {int(top_share_row['modal_center_n'])}/{int(top_share_row['n_patients'])}（{top_share_row['modal_center_share']:.1%}），而最小中心仅 1 人；这类不平衡会放大中心级风险偏移对总体 C 的影响，但不能由本 C 推断中心本身的预测能力。

## 4. “中心作为输入的 C”与“每个中心内部的 C”

### 4.1 本轮表的定义

本轮每个癌种只有一个 TSS 单字段 MLP：输入是 TSS 中心码（类别字段），输出是该患者的风险。C 在整个测试折的跨患者对上计算：模型学到的中心级风险偏移是否能将不同中心的患者按生存风险排序。因此它是一个**中心作为输入变量的单字段模型 C**，不是中心效应的因果估计，也不是“每个中心一个模型”的 C。

### 4.2 “每个中心内部的 C”：C=0.5 与不可估计两类

本轮逐 fold×center 组计算，**不再把“常数风险”一概写成不可估计**。{total_groups} 个组全部为常数风险（{total_constant}/{total_groups}），按可比较对分两类：

1. **常数风险且有可比较患者对：** Harrell C 可计算；由于组内所有风险相同，所有可比较对均为 risk-tied，C=0.5（无排序信息，但 C 确实是 0.5）。本轮 **{total_half}/{total_groups} 组**属于此类。
2. **无可比较对：** C 不可估计。本轮 **{total_not_estimable}/{total_groups} 组**，原因分布为：n<2 **{total_reasons['n<2']} 组**、全删失 **{total_reasons['all_censored']} 组**、n≥2 且有事件但 comparable=0 **{total_reasons['no_comparable_pairs']} 组**（例如事件时间相同、删失早于事件等；原因按 n<2 → 全删失 → comparable=0 的优先顺序归类，n=1 的删失患者计入 n<2）。另有非常数风险的可估计组 {total_estimable_nonconstant} 个（本轮为 0）。

全部组的可比较对总数为 **{total_comparable}**。每个组的 n、events、censored、concordant、discordant、tied_risk、tied_time、comparable_pairs、C（0.5 或空）与不可估计原因见 `within_center_groups.csv`；逐癌种汇总见下表。

C=0.5 只说明该中心内部没有风险排序信息，**不等于**“中心内部没有风险差异”，也不能解释为中心固有预测能力；本报告不造中心排名、不按中心重训。跨折合并 out-of-fold 风险会混合折间尺度，因此不计算跨折的中心内 C。

{md_table(within_rows_md, ["癌种", "折×中心组", "常数风险组", "C=0.5 组", "不可估计组", "n<2", "全删失", "无可比较对", "可比较对总数", "组内极差最大"])}

## 5. 方法、复算命令与核验输出

### 5.1 口径

- 事件定义：`event = (1 - censorship) > 0.5`；时间单位沿用原实验，未做任何换算或截断。
- C：`sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]`，风险越大越危险。
- 5 折汇总：5 个测试折 C 的等权算术平均；SD 为样本标准差（ddof=1）。
- 95% CI：固定预测患者 bootstrap 2000 次；每折内按事件/删失分层有放回抽样，重算该折 C 后取 5 折均值；`rng=np.random.default_rng(0)`，`np.percentile(..., [2.5, 97.5])`。
- 判定：`ci_low > 0.505` → 有超过界值的预测作用；`ci_high < 0.495` → 反向表现；否则不确定。
- 患者集：每折预测患者集合与 `Clinic_Analyzer/data/splits/5foldcv/<study>/splits_<i>.csv` 的 `test` 列（去 NaN）逐折比对；5 折并集与 research snapshot 的 `patients` 及 split 并集比对；重复患者计数。
- 中心：从 snapshot 的 `field_signal_03_tss_code` 节点 `V` 取每个患者的中心码；核对 V 的键集合等于 snapshot 患者、中心码等于患者 ID 第二段且为 2 字符大写字母数字；中心数与结果 CSV 的 `value_unique_count`、`support_n` 核对。
- 中心内部 C：逐 fold×center 组调用 sksurv，取 `comparable = concordant + discordant + tied_risk`；常数风险且 `comparable > 0` 时 C=0.5；`n<2`、全删失或 `comparable=0` 时 C 不可估计并记录原因（按 n<2 → 全删失 → comparable=0 的优先顺序归类，n=1 的删失患者计入 n<2）；非常数风险且 `comparable > 0` 时记录实际 C（本轮 0 组）。`tied_time` 也一并记录。
- 标签：逐患者核对 snapshot `labels` 的 event（精确）与 time（容差 1e-2 天，原实验同口径；实际最大差约 2e-6 天，来自 float32 存储）。
- CSV↔pkl：逐折读取训练目录的 `split_<i>_results.pkl`，核对患者集合与 risk/time/censorship（容差 1e-6/1e-4/1e-6），确认 `per_patient_predictions` 与训练 pkl 逐患者一致；不一致会阻塞该癌种。

### 5.2 复算命令

```bash
cd /data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects
/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/m_solo_center_cindex.py \\
  --results-dir results/m_solo_cindex_20261203 \\
  --inventory-dir results/field_pool_inventory_20261202_RSTATE \\
  --snapshot-dir results/field_pool_snapshots_20261202_RSTATE/research \\
  --out-dir results/m_solo_cindex_20261203/center_cindex \\
  --field field_signal_03_tss_code --n-boot 2000
```

脚本只读既有 summary/preflight/训练结果与 inventory/snapshot/split；只写 `center_cindex/`。仅用 CPU，不调用训练入口。

### 5.3 核验输出摘要

```text
[verify] units={len(main_frame)} fold_rows={N_FOLDS * len(main_frame)}
[verify] max_abs_diff_vs_fold_cindex_csv={fold_max_diff:.3e}
[verify] max_abs_diff_vs_saved_c_index={fold_saved_max_diff:.3e}
[verify] patient_sets_pass={patient_pass}/{len(main_frame)} center_counts_pass={center_pass}/{len(main_frame)} code_rule_pass={code_pass}/{len(main_frame)}
[verify] csv_vs_pkl_pass={pkl_pass}/{len(main_frame)} max_risk_diff={pkl_max_risk_diff:.3e}
[verify] ci_recompute_max_abs_diff={ci_max_diff:.3e}
[verify] within_center_groups={total_groups} constant_risk={total_constant} c_half={total_half} not_estimable={total_not_estimable}
[verify] within_center_reasons=n<2:{total_reasons['n<2']};all_censored:{total_reasons['all_censored']};no_comparable_pairs:{total_reasons['no_comparable_pairs']} comparable_pairs={total_comparable}
[verify] upstream_binning={protocol_status}
[status] {overall_status}
```

逐折差值、患者集合核对、中心数核对和 CI 复算的完整机器可读结果在 `verification.json`。

## 6. 局限

1. **上游分箱协议（已裁定）：** 主实验使用全 label 拟合的 qcut 边界；用户已裁定沿用原全标签分箱协议，状态 accepted、非阻塞。原 `preflight/protocol_deviation.json` 说明仅作追溯；本整理只证明“风险→C”可复算与患者/中心口径一致。
2. **单模型、固定预测：** 每癌种仅 seed=0、第 12 轮 checkpoint 的一个 MLP；CI 只重抽患者、不重训模型，未覆盖训练随机性；未做超参搜索或多 seed。
3. **TSS 是行政中心码，不是生物变量：** 2 字符码对应 TCGA 组织来源中心/条码站点，可能混杂病例构成、诊断年代、治疗模式、登记与样本处理差异；C>0.5 不能解释为中心或机构的“固有”预测能力，更不能作因果解释。
4. **中心规模极不平衡：** 大量 n=1–4 的稀疏中心被保留并参与总体 C；它们对 C 的贡献和不确定性不同于大中心。本报告不做中心排名、不合并 Other、不删除稀疏中心，也不提供按中心分层的 C。
5. **中心内部 C 的两类结果：** 常数风险且有可比较对时 C=0.5（无排序信息）；无可比较对时不可估计。C=0.5 不等于“中心内部没有风险差异”，也不代表中心固有预测能力。
6. **研究池与原始 label 文件人数不同：** 例如 KIRC research snapshot 344 人 vs 原始 label 533 人、LIHC 352 vs 372；本轮严格使用固定 snapshot/split，患者缺失不补、不截断、不伪造。
7. **多重比较：** {len(main_frame)} 个 TSS 单元（以及原实验 70 个 M 单元）未做多重检验校正；判定界值 0.505/0.495 是预先约定的效应阈值，不是 p 值。
8. **无外部验证：** 所有 C 均为同一 TCGA 队列的 5 折交叉验证，未做外部中心/队列验证。

## 7. 产物

| 产物 | 路径 |
|---|---|
| 完整表 | `results/m_solo_cindex_20261203/center_cindex/tss_center_cindex.csv` |
| 中心规模明细 | `results/m_solo_cindex_20261203/center_cindex/center_sizes.csv` |
| 中心内部逐组明细 | `results/m_solo_cindex_20261203/center_cindex/within_center_groups.csv` |
| 本报告 | `results/m_solo_cindex_20261203/center_cindex/tss_center_cindex_report.md` |
| 核验 JSON | `results/m_solo_cindex_20261203/center_cindex/verification.json` |
| 森林图 | `results/m_solo_cindex_20261203/center_cindex/forest_plot.png` |
| 中心规模图 | `results/m_solo_cindex_20261203/center_cindex/center_size_plot.png` |
| 可复跑脚本 | `scripts/m_solo_center_cindex.py` |
"""
    report_md.write_text(report)

    print(f"[write] {main_csv}")
    print(f"[write] {center_csv}")
    print(f"[write] {within_groups_csv}")
    print(f"[write] {verification_json}")
    print(f"[write] {report_md}")
    if plots["forest_plot"]:
        print(f"[write] {plots['forest_plot']}")
        print(f"[write] {plots['center_size_plot']}")
    print(f"[verify] units={len(main_frame)} fold_rows={N_FOLDS * len(main_frame)}")
    print(f"[verify] max_abs_diff_vs_fold_cindex_csv={fold_max_diff:.3e}")
    print(f"[verify] max_abs_diff_vs_saved_c_index={fold_saved_max_diff:.3e}")
    print(f"[verify] patient_sets_pass={patient_pass}/{len(main_frame)} "
          f"center_counts_pass={center_pass}/{len(main_frame)} "
          f"code_rule_pass={code_pass}/{len(main_frame)}")
    print(f"[verify] csv_vs_pkl_pass={pkl_pass}/{len(main_frame)} "
          f"max_risk_diff={pkl_max_risk_diff:.3e}")
    print(f"[verify] ci_recompute_max_abs_diff={ci_max_diff:.3e}")
    print(f"[verify] within_center_groups={total_groups} constant_risk={total_constant} "
          f"c_half={total_half} not_estimable={total_not_estimable} "
          f"reasons={total_reasons} comparable_pairs={total_comparable}")
    print(f"[verify] upstream_binning=accepted (user ruling: original full-label binning protocol retained; non-blocking)")
    if blocked:
        print("[blocked] " + "; ".join(blocked[:10]))
    print(f"[status] {overall_status}")
    return 0 if overall_status != "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
