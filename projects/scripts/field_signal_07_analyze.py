#!/usr/bin/env python3
"""字段实验 07 汇总:验收 + 配对比较 + bootstrap + 交付物。

口径(07 文档 / 03 同款):
  - 5 折 val C 等权均值、ddof=1;每折配对差 d_k,ΔC=mean(d_0..d_4)
  - 2000 次患者级配对 bootstrap,rng(0) 每比较重置;逐折对事件/删失分别有放回抽原人数;
    同一患者的时间/事件/风险一起抽;DD 与 ΔC 在同一次重采样内一起重算
  - sksurv tied_tol=1e-8;逐折重算 C 与 val_result csv 误差 <= 1e-8
  - ε=0.005 仅用于 ΔC 行;DD 行按符号区间判定
交付: results/field_signal/Exp03_context_dependence/multimodal/ext01_background/{summary.csv,folds.csv,run_config.json}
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
RESULT_ROOT = ROOT / "results" / "field_signal" / 'Exp03_context_dependence/multimodal/ext01_background'
INPUT_ROOT = ROOT / "outputs" / "field_signal" / "07_modality_background"
LABEL_DIR = ROOT / "results" / "labels"
SPLIT_DIR_BASE = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv"

STUDY_OF = {"TCGA-KIRC": "tcga_kirc", "TCGA_LIHC": "tcga_lihc"}
GROUPS = ("stage", "grade", "age", "mol")
MODALITY_OF_ARM = {
    "P": "survp_f", "G": "survg_f",
    **{f"C_{g}": "mlp_clinic_flatten" for g in GROUPS},
    **{f"PC_{g}": "survpc_f" for g in GROUPS},
    **{f"GC_{g}": "survgc_f" for g in GROUPS},
}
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
    return RESULT_ROOT / "runs" / f"{study}__fs07__{arm}" / MODALITY_OF_ARM[arm]


def verify_arm(study: str, arm: str, label: dict, report: dict) -> str | None:
    """返回失败原因或 None;report 记入逐折人数/事件数。"""
    try:
        d = arm_dir(study, arm)
    except Exception as exc:
        return str(exc)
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


def bootstrap_dd(fold_data: list[dict], keys: tuple[str, str, str, str]):
    """DD = (C_gck - C_pck) - (C_gcage - C_pcage),同一次重采样内一起重算。"""
    k_gck, k_pck, k_gcage, k_pcage = keys
    orig = []
    for f in fold_data:
        cs = [c_index(f["event"], f["time"], f[k]) for k in keys]
        if any(c is None for c in cs):
            return None, None, None, None, f"fold {f['fold']} 原始折无可比较生存对"
        orig.append((cs[0] - cs[1]) - (cs[2] - cs[3]))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dists = np.empty(N_BOOTSTRAP)
    for it in range(N_BOOTSTRAP):
        fold_sum = 0.0
        for f in fold_data:
            idx = resample_positions(rng, f)
            cs = [c_index(f["event"][idx], f["time"][idx], f[k][idx]) for k in keys]
            if any(c is None for c in cs):
                return None, None, None, None, (
                    f"bootstrap 第 {it} 次重采样 fold {f['fold']} 无可比较生存对")
            fold_sum += (cs[0] - cs[1]) - (cs[2] - cs[3])
        dists[it] = fold_sum / 5.0
    lo, hi = np.quantile(dists, QUANTILES, method="linear")
    return float(lo), float(hi), orig, [float(o) for o in orig], None


def verdict_delta(lo, hi):
    if lo > EPSILON:
        return "有超过预设界值的增益"
    if hi < -EPSILON:
        return "性能下降"
    if lo >= -EPSILON and hi <= EPSILON:
        return "当前评估下未见实质增益"
    return "证据不足/不确定"


def verdict_dd(lo, hi):
    if lo > 0:
        return "相对年龄参照，该组信息更多被病理侧吸收"
    if hi < 0:
        return "相对年龄参照，该组信息更多被基因组侧吸收"
    return "证据不足/不确定"


def mean_std(vals):
    vals = [float(v) for v in vals]
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s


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
                     "paired": {}}
        config["studies"][ds] = study_cfg

        # ---- 臂验收
        verifications = {}
        arms_ok = []
        for spec in manifest["arms"]:
            arm = spec["arm"]
            report = {}
            reason = verify_arm(study, arm, label, report)
            verifications[arm] = {"ok": reason is None, "reason": reason,
                                  "results_dir": str(arm_dir(study, arm)), "folds": report.get(arm, [])}
            if reason is None:
                arms_ok.append(arm)
            else:
                print(f"[verify] {ds} {arm}: {reason}", flush=True)
        study_cfg["verification"] = verifications

        # ---- 配对核验(P↔G 共享基线 + 每组的 PC↔P / GC↔G)
        paired = {}
        for a, b in ([("P", "G")] + [(f"PC_{g}", "P") for g in GROUPS]
                     + [(f"GC_{g}", "G") for g in GROUPS]):
            if a in arms_ok and b in arms_ok:
                paired[f"{a}_vs_{b}"] = paired_check(study, a, b, label)
            else:
                paired[f"{a}_vs_{b}"] = f"臂未通过验收({a} ok={a in arms_ok}, {b} ok={b in arms_ok})"
        study_cfg["paired"] = paired

        # ---- ΔC 行
        for g in GROUPS:
            n_expected += 2
            for comp, arm_a, arm_b in (("ΔC_P", "P", f"PC_{g}"), ("ΔC_G", "G", f"GC_{g}")):
                key = f"{ds}::{comp}({g})"
                base_row = {"dataset": ds, "comparison": f"{comp}({g})", "kind": comp,
                            "group": g, "arm_a": arm_a, "arm_b": arm_b}
                if paired.get(f"{arm_b}_vs_{arm_a}") or paired.get(f"{arm_a}_vs_{arm_b}"):
                    reason = paired.get(f"{arm_b}_vs_{arm_a}") or paired.get(f"{arm_a}_vs_{arm_b}")
                    summary_rows.append({**base_row, "status": "无法执行", "reason": reason,
                                         "c_a_mean": None, "c_a_std": None, "c_b_mean": None,
                                         "c_b_std": None, "delta_c": None, "ci_low": None,
                                         "ci_high": None, "verdict": "无法执行"})
                    print(f"[{key}] 无法执行: {reason}", flush=True)
                    continue
                fd = fold_data_for(study, [arm_a, arm_b], label)
                lo, hi, c_a_folds, c_b_folds, fail = bootstrap_two_risk(
                    fd, f"risk_{arm_a}", f"risk_{arm_b}")
                csv_a = [v["c_csv"] for v in verifications[arm_a]["folds"]]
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
                    fold_rows.append({"dataset": ds, "comparison": f"{comp}({g})", "fold": f,
                                      "n": verifications[arm_a]["folds"][f]["n"],
                                      "n_events": verifications[arm_a]["folds"][f]["n_events"],
                                      "c_a": csv_a[f], "c_b": csv_b[f], "d": d_folds[f]})
                print(f"[{key}] C(A)={ca_m:.4f}±{ca_s:.4f} C(B)={cb_m:.4f}±{cb_s:.4f} "
                      f"ΔC={delta:+.4f} 95%=[{lo:+.4f},{hi:+.4f}] → "
                      f"{summary_rows[-1]['verdict']}", flush=True)

        # ---- DD 行
        arms_dd = ["P", "G", f"PC_age", f"GC_age"]
        for g in ("stage", "grade", "mol"):
            n_expected += 1
            key = f"{ds}::DD({g},age)"
            base_row = {"dataset": ds, "comparison": f"DD({g},age)", "kind": "DD",
                        "group": g, "arm_a": f"GC_{g}", "arm_b": f"PC_{g}"}
            needed = [f"GC_{g}", f"PC_{g}", "GC_age", "PC_age"]
            missing = [a for a in needed if a not in arms_ok]
            if missing:
                summary_rows.append({**base_row, "status": "无法执行",
                                     "reason": f"臂未通过验收: {missing}",
                                     "c_a_mean": None, "c_a_std": None, "c_b_mean": None,
                                     "c_b_std": None, "delta_c": None, "ci_low": None,
                                     "ci_high": None, "verdict": "无法执行"})
                print(f"[{key}] 无法执行: {missing}", flush=True)
                continue
            fd = fold_data_for(study, needed, label)
            keys = (f"risk_GC_{g}", f"risk_PC_{g}", "risk_GC_age", "risk_PC_age")
            lo, hi, orig_folds, _, fail = bootstrap_dd(fd, keys)
            if fail is not None:
                summary_rows.append({**base_row, "status": "区间不验收", "reason": fail,
                                     "c_a_mean": None, "c_a_std": None, "c_b_mean": None,
                                     "c_b_std": None, "delta_c": None, "ci_low": None,
                                     "ci_high": None, "verdict": "区间不验收"})
                print(f"[{key}] 区间不验收: {fail}", flush=True)
                continue
            dd = float(np.mean(orig_folds))
            summary_rows.append({**base_row, "status": "complete", "reason": None,
                                 "c_a_mean": None, "c_a_std": None, "c_b_mean": None,
                                 "c_b_std": None, "delta_c": dd, "ci_low": lo, "ci_high": hi,
                                 "verdict": verdict_dd(lo, hi), "d_folds": orig_folds})
            n_complete += 1
            for f in range(5):
                fold_rows.append({"dataset": ds, "comparison": f"DD({g},age)", "fold": f,
                                  "n": verifications["P"]["folds"][f]["n"],
                                  "n_events": verifications["P"]["folds"][f]["n_events"],
                                  "c_a": None, "c_b": None, "d": orig_folds[f]})
            print(f"[{key}] DD={dd:+.4f} 95%=[{lo:+.4f},{hi:+.4f}] → "
                  f"{summary_rows[-1]['verdict']}", flush=True)

        # ---- C_k 上下文行
        for g in GROUPS:
            arm = f"C_{g}"
            if arm not in arms_ok:
                summary_rows.append({"dataset": ds, "comparison": f"C({g})", "kind": "C_context",
                                     "group": g, "arm_a": arm, "arm_b": None,
                                     "status": "无法执行",
                                     "reason": verifications[arm]["reason"],
                                     "c_a_mean": None, "c_a_std": None, "c_b_mean": None,
                                     "c_b_std": None, "delta_c": None, "ci_low": None,
                                     "ci_high": None, "verdict": "无法执行"})
                continue
            csv_cs = [v["c_csv"] for v in verifications[arm]["folds"]]
            m, s = mean_std(csv_cs)
            summary_rows.append({"dataset": ds, "comparison": f"C({g})", "kind": "C_context",
                                 "group": g, "arm_a": arm, "arm_b": None,
                                 "status": "complete", "reason": None,
                                 "c_a_mean": m, "c_a_std": s, "c_b_mean": None, "c_b_std": None,
                                 "delta_c": None, "ci_low": None, "ci_high": None,
                                 "verdict": "上下文描述"})

    # ---- 交付物
    summary_df = pd.DataFrame(summary_rows)
    folds_df = pd.DataFrame(fold_rows)
    summary_df.to_csv(RESULT_ROOT / "summary.csv", index=False)
    folds_df.to_csv(RESULT_ROOT / "folds.csv", index=False)
    config["arm_modalities"] = MODALITY_OF_ARM
    config["label_files"] = {s: str(LABEL_DIR / f"{s}__landmark_0_slide.csv")
                             for s in STUDY_OF.values()}
    (RESULT_ROOT / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    n_blocked = n_expected - n_complete
    print(f"\n[analyze] 完成: {n_complete}/{n_expected} 正式比较 complete, "
          f"{n_blocked} 无法执行/区间不验收;交付 {RESULT_ROOT}", flush=True)
    return 0 if n_complete == n_expected else 2


if __name__ == "__main__":
    sys.exit(main())
