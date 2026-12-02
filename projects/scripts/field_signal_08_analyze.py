#!/usr/bin/env python3
"""字段实验 08 汇总:验收 + 配对核验(PG↔PGC_full/PGC_k) + bootstrap + 交付物。

口径(08 文档,继承 07 同款):
  - 5 折 val C 等权均值、ddof=1;每折配对差 d_k,ΔC=mean(d_0..d_4)
  - 2000 次患者级配对 bootstrap,rng(0) 每比较重置;逐折对事件/删失分别有放回抽原人数;
    同一患者的时间/事件/风险一起抽;ΔC 在重采样内重算 5 折等权平均差
  - sksurv tied_tol=1e-8;逐折重算 C 与 val_result csv 误差 <= 1e-8
  - ε=0.005 三档语言仅用于 ΔC_PG 行
  - 上下文行: C(PG)、C(PG)-C(P)、C(PG)-C(G) 用 07 的 P/G 值(只读重算,不 bootstrap)
  - 患者覆盖与 07 核对:每折 val 患者集逐一对比,差集列入 run_config.json,不补不重分
交付: results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc/{summary.csv,folds.csv,run_config.json}
"""
from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext02_pgc'
INPUT_ROOT = ROOT / "outputs" / "field_signal" / "08_pgc_completion"
RESULT07_ROOT = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext01_background'
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR_BASE = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

STUDY_OF = {"TCGA-KIRC": "tcga_kirc", "TCGA_LIHC": "tcga_lihc"}
GROUPS = ("full", "stage", "grade", "age", "mol")
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 0
QUANTILES = [0.025, 0.975]
TIED_TOL = 1e-8
EPSILON = 0.005
MAX_ABS_CSV_DIFF = 1e-8
TIME_TOL = 1e-4


def c_index(event, time, risk):
    try:
        return float(concordance_index_censored(
            np.asarray(event, dtype=bool), np.asarray(time, dtype=float),
            np.asarray(risk, dtype=float), tied_tol=TIED_TOL)[0])
    except ValueError:
        return None


def load_label(study: str) -> dict:
    df = pd.read_csv(LABEL_DIR / f"{study}__landmark_0_slide.csv")
    return {row.case_id: (float(row.survival_months), int(row.censorship) == 0)
            for row in df.itertuples()}


def load_split_val_ids(study: str, fold: int) -> set:
    df = pd.read_csv(SPLIT_DIR_BASE / study / f"splits_{fold}.csv")
    return set(str(x) for x in df["val"].dropna().tolist())


def load_fold_records(results_dir: Path, fold: int) -> dict:
    path = results_dir / f"split_{fold}_results_val.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"缺验证风险 pkl: {path}")
    with open(path, "rb") as f:
        data = pickle.load(f)
    records = {}
    for pid, rec in data.items():
        t = float(rec["time"])
        r = float(rec["risk"])
        c = float(rec["censorship"])
        if not (np.isfinite(t) and np.isfinite(r) and c in (0.0, 1.0)):
            raise ValueError(f"{path} 患者 {pid} 时间/风险/删失非法: {rec}")
        records[str(pid)] = (t, r, c)
    return records


def load_val_csv_c(results_dir: Path, fold: int) -> float:
    df = pd.read_csv(results_dir / f"val_result_fold{fold}.csv", index_col=0)
    return float(df["val_cindex"].iloc[0])


def arm_dir(study: str, arm: str) -> Path:
    modality = "survpg_f" if arm == "PG" else "survpgc_f"
    return RESULT_ROOT / "runs" / f"{study}__fs08__{arm}" / modality


def verify_arm(study: str, arm: str, label: dict, report: dict) -> str | None:
    """返回失败原因或 None;report 记入逐折人数/事件数/重算 C。"""
    d = arm_dir(study, arm)
    fold_info = []
    for f in range(5):
        try:
            records = load_fold_records(d, f)
            csv_c = load_val_csv_c(d, f)
        except FileNotFoundError as exc:
            return str(exc)
        val_ids = load_split_val_ids(study, f)
        if set(records) != val_ids:
            return (f"fold {f} pkl 患者覆盖 != 验证患者: "
                    f"pkl_only={sorted(set(records) - val_ids)[:5]} "
                    f"val_only={sorted(val_ids - set(records))[:5]}")
        ids = sorted(val_ids)
        times = np.asarray([records[p][0] for p in ids], dtype=float)
        risks = np.asarray([records[p][1] for p in ids], dtype=float)
        cens = np.asarray([records[p][2] for p in ids], dtype=float)
        events = np.asarray([label[p][1] for p in ids], dtype=bool)
        for p in ids:
            t = records[p][0]
            if abs(t - np.float32(label[p][0])) > TIME_TOL:
                return f"fold {f} 患者 {p} pkl 时间与 label 不一致(pkl={t}, label={label[p][0]})"
            if (records[p][2] == 0.0) != label[p][1]:
                return f"fold {f} 患者 {p} pkl 删失状态与 label 不一致"
        recomputed = c_index(events, times, risks)
        if recomputed is None:
            return f"fold {f} 原始折无可比较生存对"
        if abs(recomputed - csv_c) > MAX_ABS_CSV_DIFF:
            return f"fold {f} pkl 重算 C {recomputed} 与 val_result csv {csv_c} 误差超 {MAX_ABS_CSV_DIFF}"
        fold_info.append({"fold": f, "n": int(len(ids)), "n_events": int(events.sum()),
                          "c_pkl": recomputed, "c_csv": csv_c})
    report[arm] = fold_info
    return None


def paired_check(study: str, arm_a: str, arm_b: str, label: dict) -> str | None:
    da, db = arm_dir(study, arm_a), arm_dir(study, arm_b)
    for f in range(5):
        ra, rb = load_fold_records(da, f), load_fold_records(db, f)
        if set(ra) != set(rb):
            return (f"fold {f} {arm_a}/{arm_b} 验证患者不一致: "
                    f"a_only={sorted(set(ra) - set(rb))[:5]} b_only={sorted(set(rb) - set(ra))[:5]}")
        for p in ra:
            ta, _, ca = ra[p]
            tb, _, cb = rb[p]
            if ta != tb or ca != cb:
                return f"fold {f} 患者 {p} {arm_a}/{arm_b} pkl 时间或删失不一致"
    return None


def fold_data_for(study: str, arms: list[str], label: dict) -> list[dict]:
    """多臂同序 fold_data;每臂 risk 以 risk_{arm} 键存。"""
    dsets = {a: arm_dir(study, a) for a in arms}
    out = []
    for f in range(5):
        recs = {a: load_fold_records(dsets[a], f) for a in arms}
        ids = sorted(load_split_val_ids(study, f))
        times = np.asarray([label[p][0] for p in ids], dtype=float)
        events = np.asarray([label[p][1] for p in ids], dtype=bool)
        order = np.lexsort((np.asarray(ids), 1 - events.astype(int)))
        ev_pos = np.flatnonzero(events[order])
        cen_pos = np.flatnonzero(~events[order])
        entry = {"fold": f, "time": times[order], "event": events[order],
                 "ev_pos": ev_pos, "cen_pos": cen_pos,
                 "n_ev": int(ev_pos.size), "n_cen": int(cen_pos.size)}
        for a in arms:
            entry[f"risk_{a}"] = np.asarray([recs[a][p][1] for p in ids], dtype=float)[order]
        out.append(entry)
    return out


def resample_positions(rng, fd: dict) -> np.ndarray:
    ev_idx = rng.integers(0, fd["n_ev"], size=fd["n_ev"])
    ce_idx = rng.integers(0, fd["n_cen"], size=fd["n_cen"])
    return np.concatenate([fd["ev_pos"][ev_idx], fd["cen_pos"][ce_idx]])


def bootstrap_two_risk(fold_data: list[dict], key_a: str, key_b: str):
    c_a_folds, c_b_folds = [], []
    for f in fold_data:
        ca = c_index(f["event"], f["time"], f[key_a])
        cb = c_index(f["event"], f["time"], f[key_b])
        if ca is None or cb is None:
            return None, None, None, None, f"fold {f['fold']} 原始折无可比较生存对"
        c_a_folds.append(ca)
        c_b_folds.append(cb)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dists = np.empty(N_BOOTSTRAP)
    for it in range(N_BOOTSTRAP):
        fold_sum = 0.0
        for f in fold_data:
            idx = resample_positions(rng, f)
            ca = c_index(f["event"][idx], f["time"][idx], f[key_a][idx])
            cb = c_index(f["event"][idx], f["time"][idx], f[key_b][idx])
            if ca is None or cb is None:
                return None, None, None, None, (
                    f"bootstrap 第 {it} 次重采样 fold {f['fold']} 无可比较生存对")
            fold_sum += cb - ca
        dists[it] = fold_sum / 5.0
    lo, hi = np.quantile(dists, QUANTILES, method="linear")
    return float(lo), float(hi), c_a_folds, c_b_folds, None


def verdict_delta(lo, hi):
    if lo > EPSILON:
        return "有超过预设界值的增益"
    if hi < -EPSILON:
        return "性能下降"
    if lo >= -EPSILON and hi <= EPSILON:
        return "当前评估下未见实质增益"
    return "证据不足/不确定"


def mean_std(vals):
    vals = [float(v) for v in vals]
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s


def load_07_fold_c(study: str, arm07: str, modality07: str) -> list[float]:
    """07 臂逐折 val C(只读重算)。arm07 如 'P'/'G'/'PC_stage'。"""
    d07 = RESULT07_ROOT / "runs" / f"{study}__fs07__{arm07}" / modality07
    label = load_label(study)
    out = []
    for f in range(5):
        records = load_fold_records(d07, f)
        ids = sorted(load_split_val_ids(study, f))
        times = np.asarray([records[p][0] for p in ids], dtype=float)
        risks = np.asarray([records[p][1] for p in ids], dtype=float)
        events = np.asarray([label[p][1] for p in ids], dtype=bool)
        v = c_index(events, times, risks)
        if v is None:
            raise ValueError(f"07 {arm07} fold {f} 无可比较生存对")
        out.append(v)
    return out


def load_07_val_ids(study: str, arm07: str, modality07: str) -> list[set]:
    d07 = RESULT07_ROOT / "runs" / f"{study}__fs07__{arm07}" / modality07
    out = []
    for f in range(5):
        out.append(set(load_fold_records(d07, f)))
    return out


def cross_check_07_folds_csv(study: str, ds: str, p_folds: list[float], g_folds: list[float]):
    """07 的 folds.csv 里 P/G 逐折 C 与只读重算一致(误差 <= 1e-8)。"""
    folds07 = pd.read_csv(RESULT07_ROOT / "folds.csv")
    sub = folds07[folds07["dataset"] == ds]
    p_csv = sub[sub["comparison"] == "ΔC_P(stage)"].sort_values("fold")["c_a"].tolist()
    g_csv = sub[sub["comparison"] == "ΔC_G(stage)"].sort_values("fold")["c_a"].tolist()
    for f in range(5):
        if abs(p_folds[f] - float(p_csv[f])) > MAX_ABS_CSV_DIFF:
            raise ValueError(f"07 P 逐折 C 与 07 folds.csv 不一致 fold {f}: {p_folds[f]} vs {p_csv[f]}")
        if abs(g_folds[f] - float(g_csv[f])) > MAX_ABS_CSV_DIFF:
            raise ValueError(f"07 G 逐折 C 与 07 folds.csv 不一致 fold {f}: {g_folds[f]} vs {g_csv[f]}")
    return p_csv, g_csv


def read_arm_command(study: str, arm: str) -> dict:
    log_path = RESULT_ROOT / "logs" / f"{study}__fs08__{arm}.log"
    if not log_path.is_file():
        return {"log": str(log_path), "note": "log 缺失"}
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    cmd = next((ln[6:] for ln in lines if ln.startswith("[cmd] ")), None)
    env = next((ln[6:] for ln in lines if ln.startswith("[env] ")), None)
    return {"command": cmd, "env": env, "log": str(log_path)}


def main() -> int:
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary_rows, fold_rows = [], []
    config = {"started": started, "studies": {}, "params": {
        "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
        "quantiles": QUANTILES, "tied_tol": TIED_TOL, "epsilon": EPSILON,
        "max_abs_csv_diff": MAX_ABS_CSV_DIFF, "time_tol": TIME_TOL}}
    n_complete = 0
    n_expected = 0

    for ds in ("TCGA-KIRC", "TCGA_LIHC"):
        study = STUDY_OF[ds]
        manifest = json.loads((INPUT_ROOT / ds / "arm_manifest.json").read_text(encoding="utf-8"))
        label = load_label(study)
        study_cfg = {"bank_fp": manifest["bank_fp"], "bank_dir": manifest["bank_dir"],
                     "groups": manifest["groups"], "arms": {}, "verification": {},
                     "paired": {}, "coverage_vs_07": {}, "commands": {}}
        config["studies"][ds] = study_cfg

        # ---- 臂验收
        verifications = {}
        arms_ok = []
        for spec in manifest["arms"]:
            arm = spec["arm"]
            report = {}
            reason = verify_arm(study, arm, label, report)
            verifications[arm] = {"ok": reason is None, "reason": reason,
                                  "results_dir": str(arm_dir(study, arm)),
                                  "folds": report.get(arm, [])}
            study_cfg["commands"][arm] = read_arm_command(study, arm)
            if reason is None:
                arms_ok.append(arm)
            else:
                print(f"[verify] {ds} {arm}: {reason}", flush=True)
        study_cfg["verification"] = verifications

        # ---- 配对核验(PG ↔ PGC_full/PGC_k)
        paired = {}
        for b in (f"PGC_{g}" for g in GROUPS):
            if "PG" in arms_ok and b in arms_ok:
                paired[f"PG_vs_{b}"] = paired_check(study, "PG", b, label)
            else:
                paired[f"PG_vs_{b}"] = f"臂未通过验收(PG ok={'PG' in arms_ok}, {b} ok={b in arms_ok})"
        study_cfg["paired"] = paired

        # ---- 患者覆盖与 07 核对(差集列出,不补不重分)
        coverage = {}
        try:
            ids07_p = load_07_val_ids(study, "P", "survp_f")
        except FileNotFoundError as exc:
            ids07_p = None
            coverage["07_P"] = {"error": str(exc)}
        for arm in ["PG"] + [f"PGC_{g}" for g in GROUPS]:
            if arm == "PG" or arm == "PGC_full":
                # 07 无 PC_full 臂;全行臂的患者覆盖与 07 的 P 臂对照
                ref_arm07, modality07 = "P", "survp_f"
            else:
                ref_arm07, modality07 = f"PC_{arm[4:]}", "survpc_f"
            try:
                ids08 = [set(load_fold_records(arm_dir(study, arm), f)) for f in range(5)]
                ids07 = load_07_val_ids(study, ref_arm07, modality07)
                diffs = {}
                for f in range(5):
                    only08 = sorted(ids08[f] - ids07[f])
                    only07 = sorted(ids07[f] - ids08[f])
                    if only08 or only07:
                        diffs[f] = {"only_08": only08, "only_07": only07}
                coverage[f"{arm}_vs_07_{ref_arm07}"] = {"ok": not diffs, "diffs": diffs}
            except FileNotFoundError as exc:
                coverage[f"{arm}_vs_07_{ref_arm07}"] = {"error": str(exc)}
        study_cfg["coverage_vs_07"] = coverage
        diff_report = {k: v for k, v in coverage.items() if v.get("diffs")}
        if diff_report:
            print(f"[coverage] {ds} 与 07 患者差集: {json.dumps(diff_report, ensure_ascii=False)}",
                  flush=True)

        # ---- 07 P/G 逐折 C(只读重算 + 与 07 folds.csv 核对)
        p_folds = load_07_fold_c(study, "P", "survp_f")
        g_folds = load_07_fold_c(study, "G", "survg_f")
        p_csv, g_csv = cross_check_07_folds_csv(study, ds, p_folds, g_folds)
        p_mean, p_std = mean_std(p_folds)
        g_mean, g_std = mean_std(g_folds)
        study_cfg["reference_07"] = {"P_folds": p_folds, "G_folds": g_folds,
                                     "P_mean": p_mean, "P_std": p_std,
                                     "G_mean": g_mean, "G_std": g_std}

        # ---- ΔC_PG 正式比较行
        for g in GROUPS:
            n_expected += 1
            arm_b = f"PGC_{g}"
            key = f"{ds}::ΔC_PG({g})"
            base_row = {"dataset": ds, "comparison": f"ΔC_PG({g})", "kind": "ΔC_PG",
                        "group": g, "arm_a": "PG", "arm_b": arm_b}
            if paired.get(f"PG_vs_{arm_b}"):
                reason = paired[f"PG_vs_{arm_b}"]
                summary_rows.append({**base_row, "status": "无法执行", "reason": reason,
                                     "c_a_mean": None, "c_a_std": None, "c_b_mean": None,
                                     "c_b_std": None, "delta_c": None, "ci_low": None,
                                     "ci_high": None, "verdict": "无法执行"})
                print(f"[{key}] 无法执行: {reason}", flush=True)
                continue
            fd = fold_data_for(study, ["PG", arm_b], label)
            lo, hi, c_a_folds, c_b_folds, fail = bootstrap_two_risk(
                fd, "risk_PG", f"risk_{arm_b}")
            csv_a = [v["c_csv"] for v in verifications["PG"]["folds"]]
            csv_b = [v["c_csv"] for v in verifications[arm_b]["folds"]]
            if fail is None:
                for k, (ca, cb) in enumerate(zip(c_a_folds, c_b_folds)):
                    if abs(ca - csv_a[k]) > MAX_ABS_CSV_DIFF or abs(cb - csv_b[k]) > MAX_ABS_CSV_DIFF:
                        fail = (f"fold {k} pkl 重算 C 与 val_result csv 不一致: "
                                f"A {ca} vs {csv_a[k]}, B {cb} vs {csv_b[k]}")
                        break
            if fail is not None:
                summary_rows.append({**base_row, "status": "区间不验收", "reason": fail,
                                     "c_a_mean": None, "c_a_std": None, "c_b_mean": None,
                                     "c_b_std": None, "delta_c": None, "ci_low": None,
                                     "ci_high": None, "verdict": "区间不验收"})
                print(f"[{key}] 区间不验收: {fail}", flush=True)
                continue
            ca_m, ca_s = mean_std(csv_a)
            cb_m, cb_s = mean_std(csv_b)
            d_folds = [b - a for a, b in zip(csv_a, csv_b)]
            delta = float(np.mean(d_folds))
            summary_rows.append({**base_row, "status": "complete", "reason": None,
                                 "c_a_mean": ca_m, "c_a_std": ca_s,
                                 "c_b_mean": cb_m, "c_b_std": cb_s,
                                 "delta_c": delta, "ci_low": lo, "ci_high": hi,
                                 "verdict": verdict_delta(lo, hi), "d_folds": d_folds})
            n_complete += 1
            for f in range(5):
                fold_rows.append({"dataset": ds, "comparison": f"ΔC_PG({g})", "fold": f,
                                  "n": verifications["PG"]["folds"][f]["n"],
                                  "n_events": verifications["PG"]["folds"][f]["n_events"],
                                  "c_a": csv_a[f], "c_b": csv_b[f], "d": d_folds[f]})
            print(f"[{key}] C(PG)={ca_m:.4f}±{ca_s:.4f} C({arm_b})={cb_m:.4f}±{cb_s:.4f} "
                  f"ΔC={delta:+.4f} 95%=[{lo:+.4f},{hi:+.4f}] → "
                  f"{summary_rows[-1]['verdict']}", flush=True)

        # ---- PG 上下文行(C(PG) 及与 07 P/G 的差,仅描述,不 bootstrap)
        pg_folds = [v["c_csv"] for v in verifications["PG"]["folds"]]
        pg_mean, pg_std = mean_std(pg_folds)
        summary_rows.append({"dataset": ds, "comparison": "C(PG)", "kind": "C_context",
                             "group": None, "arm_a": "PG", "arm_b": None,
                             "status": "complete", "reason": None,
                             "c_a_mean": pg_mean, "c_a_std": pg_std, "c_b_mean": None,
                             "c_b_std": None, "delta_c": None, "ci_low": None,
                             "ci_high": None, "verdict": "上下文描述", "d_folds": pg_folds})
        for name, ref_mean, ref_folds in (("C(PG)-C(P)", p_mean, p_folds),
                                          ("C(PG)-C(G)", g_mean, g_folds)):
            d = [a - b for a, b in zip(pg_folds, ref_folds)]
            summary_rows.append({"dataset": ds, "comparison": name, "kind": "C_context",
                                 "group": None, "arm_a": "PG", "arm_b": "P(07)" if "P)" in name else "G(07)",
                                 "status": "complete", "reason": None,
                                 "c_a_mean": pg_mean, "c_a_std": pg_std,
                                 "c_b_mean": ref_mean, "c_b_std": None,
                                 "delta_c": float(np.mean(d)), "ci_low": None,
                                 "ci_high": None, "verdict": "上下文描述", "d_folds": d})
            print(f"[{ds}::{name}] PG={pg_mean:.4f}±{pg_std:.4f} 07={ref_mean:.4f} "
                  f"差={float(np.mean(d)):+.4f}(仅描述)", flush=True)
        for f in range(5):
            fold_rows.append({"dataset": ds, "comparison": "C(PG)", "fold": f,
                              "n": verifications["PG"]["folds"][f]["n"],
                              "n_events": verifications["PG"]["folds"][f]["n_events"],
                              "c_a": pg_folds[f], "c_b": None, "d": None})

    # ---- 交付物
    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)
    summary_df.to_csv(RESULT_ROOT / "summary.csv", index=False)
    folds_df.to_csv(RESULT_ROOT / "folds.csv", index=False)
    config["label_files"] = {s: str(LABEL_DIR / f"{s}__landmark_0_slide.csv")
                             for s in STUDY_OF.values()}
    config["split_dir_base"] = str(SPLIT_DIR_BASE)
    config["result07_root"] = str(RESULT07_ROOT)
    (RESULT_ROOT / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    n_blocked = n_expected - n_complete
    print(f"\n[analyze] 完成: {n_complete}/{n_expected} 正式比较 complete, "
          f"{n_blocked} 无法执行/区间不验收;交付 {RESULT_ROOT}", flush=True)
    return 0 if n_complete == n_expected else 2


if __name__ == "__main__":
    sys.exit(main())
