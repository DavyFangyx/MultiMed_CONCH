#!/usr/bin/env python3
"""实验一:rare5 vs rare1 配对 bootstrap 对照(2026-12-07)。

rare5 臂复用既有收敛 Cox 的逐折逐患者 risk;rare1 臂读新跑产物。
每单元:5 折;每折在两臂共同的测试患者上算 sksurv Harrell C(tied_tol=1e-8);
2000 次同折同患者配对 bootstrap(折内按事件/删失分层,rng(0));
Delta=rare1−rare5;95% CI;epsilon=0.005 判定。辅助:训练 C(训练患者)、
目标 bins、参数量、低频类别验证支持(rare1 保留类别在验证折的出现人数)。
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
for extra in (str(ROOT / "src"), str(ROOT / "Clinic_Analyzer")):
    if extra not in sys.path:
        sys.path.insert(0, extra)
PILOT = ROOT / "results" / "encoding_rare_category_pilot_20261207"
RARE1 = PILOT / "exp1_rare1" / "runs"
RARE5 = ROOT / "results" / "cox_converged_recompute_20261203" / "runs"
SNAP = ROOT / "results" / "field_pool_snapshots_20261202_RSTATE" / "research"
UNITS = [
    ("TCGA-BLCA", "exposures[].occupation_type"),
    ("TCGA-GBM", "diagnoses[].method_of_diagnosis"),
    ("TCGA-HNSC", "diagnoses[].tissue_or_organ_of_origin"),
    ("TCGA-KIRC", "follow_ups[].molecular_tests[].laboratory_test"),
    ("TCGA-LAML", "follow_ups[].molecular_tests[].antigen"),
    ("TCGA-LUAD", "diagnoses[].morphology"),
    ("TCGA-LUSC", "diagnoses[].treatments[].treatment_anatomic_sites"),
    ("TCGA-OV", "diagnoses[].figo_stage"),
    ("TCGA-PAAD", "diagnoses[].morphology"),
    ("TCGA-SKCM", "diagnoses[].icd_10_code"),
    ("TCGA-STAD", "diagnoses[].ajcc_pathologic_stage"),
    ("TCGA_LIHC", "follow_ups[].molecular_tests[].laboratory_test"),
]


def slug(field: str) -> str:
    return (field.replace("[", "").replace("]", "_").replace(".", "_")
            .replace("/", "_").strip("_"))


def slug_orig(field: str) -> str:
    return (field.replace("[", "").replace("]", "").replace(".", "_")
            .replace("/", "_").strip("_"))


def arm_risk(base: Path, ds: str, field: str, fold: int, orig: bool = False):
    name = slug_orig(field) if orig else slug(field)
    pkl = base / f"{ds}__{name}__clinic_cox__full" / "clinic_cox" \
        / f"split_{fold}_results.pkl"
    with pkl.open("rb") as fh:
        payload = pickle.load(fh)
    return payload


def c_index(risks, times, events):
    risk = np.asarray(risks, dtype=float)
    time = np.asarray(times, dtype=float)
    event = np.asarray(events, dtype=bool)
    return float(concordance_index_censored(event, time, risk,
                                            tied_tol=1e-8)[0])


def main() -> None:
    out = PILOT / "Main_rare5_rare1_bootstrap.csv"
    rows = []
    for ds, field in UNITS:
        # 每比较独立 rng(0)(统一复算口径,2026-12-07 收尾拍板)
        rng = np.random.default_rng(0)
        snap = json.load(open(SNAP / ds / "snapshot.json", encoding="utf-8"))
        labels = snap["labels"]
        fold_c = []
        n_params = []
        val_support = []
        train_c = []
        all_fold_risks = {}
        for fold in snap["folds"]:
            fid = fold["fold"]
            p5 = arm_risk(RARE5, ds, field, fid, orig=True)
            p1 = arm_risk(RARE1, ds, field, fid)
            test = set(fold["test"]) if "test" in fold else \
                set(snap["patients"]) - set(fold["train"])
            # 精确患者集/标签一致断言:不得用交集静默省患者
            if set(p5) != set(p1):
                raise AssertionError(
                    f"{ds} {field} fold{fid}: arm patient sets differ "
                    f"(rare5 {len(p5)} vs rare1 {len(p1)})")
            missing = test - set(p5)
            if missing:
                raise AssertionError(
                    f"{ds} {field} fold{fid}: {len(missing)} test patients "
                    f"missing from both arms: {sorted(missing)[:5]}")
            common = sorted(test)
            for p in common:
                if labels.get(p) is None:
                    raise AssertionError(
                        f"{ds} {field} fold{fid}: patient {p} has no label")
            times = [float(labels[p]["time"]) for p in common]
            events = [bool(labels[p]["event"]) for p in common]
            r5 = [float(p5[p]["risk"]) for p in common]
            r1 = [float(p1[p]["risk"]) for p in common]
            c5 = c_index(r5, times, events)
            c1 = c_index(r1, times, events)
            fold_c.append((c5, c1, len(common)))
            all_fold_risks[fid] = (common, times, events, r5, r1)
            # 参数量 = 实际 checkpoint 模型权重 numel(每折)
            import torch
            ck = torch.load(
                RARE1 / f"{ds}__{slug(field)}__clinic_cox__full" / "clinic_cox"
                / f"s_{fid}_checkpoint.pt", map_location="cpu",
                weights_only=False)
            n_params.append(int(sum(p.numel() for p in ck.parameters())))
            # 训练折 C:rare1 checkpoint + 与训练同代码的内存行重构(fit_onehot_encoder
            # rare_threshold=1 + onehot_rows_from_encoder)。先逐位复现验证折风险,
            # 同法算训练折;无需新训练、不依赖物化银行。
            import torch
            from discovery.inventory_bank import (  # noqa: E402
                onehot_rows_from_encoder, onehot_rv_layout)
            from field_graph.prediction import (  # noqa: E402
                fit_onehot_encoder, transform_onehot)
            train_ids = sorted(str(p) for p in fold["train"])
            encoder = fit_onehot_encoder(
                snap, train_ids, fields=[field], rare_threshold=1)
            layout = onehot_rv_layout(encoder)
            all_patients = train_ids + common
            rows_all, _gates = onehot_rows_from_encoder(
                encoder, layout, snap, all_patients)
            x_all = torch.as_tensor(rows_all, dtype=torch.float32)
            model_ck = ck
            model_ck.eval()
            with torch.no_grad():
                risk_all = model_ck(x_clinic=x_all).squeeze().numpy()
            risk_map = {p: float(v) for p, v in
                        zip(all_patients, np.asarray(risk_all).reshape(-1))}
            val_repro = [risk_map[p] for p in common]
            if float(np.max(np.abs(
                    np.asarray(val_repro) - np.asarray(r1, dtype=float)))) > 1e-6:
                raise AssertionError(
                    f"{ds} {field} fold{fid}: checkpoint risk reproduction "
                    "does not match stored val risks; train C not computed")
            tr_risk = [risk_map[p] for p in train_ids]
            tr_times = [float(labels[p]["time"]) for p in train_ids]
            tr_events = [bool(labels[p]["event"]) for p in train_ids]
            train_c.append(c_index(tr_risk, tr_times, tr_events))
            # val_support:rare1 保留的低频类别(训练折计数<5)在验证折的出现人数
            node = snap["nodes"][field]
            v_map = node.get("V") or {}
            train_ids = [str(p) for p in fold["train"]]
            counts: dict[str, int] = {}
            for p in train_ids:
                if p in v_map:
                    value = v_map[p]
                    token = ("|".join(str(v) for v in value)
                             if isinstance(value, list) else str(value))
                    counts[token] = counts.get(token, 0) + 1
            rare_categories = {c for c, n in counts.items() if n < 5}
            val_support_n = 0
            for p in common:
                if p in v_map:
                    value = v_map[p]
                    token = ("|".join(str(v) for v in value)
                             if isinstance(value, list) else str(value))
                    if token in rare_categories:
                        val_support_n += 1
            val_support.append(val_support_n)
        # 配对 bootstrap:每折同患者重抽样,两臂同索引
        deltas = []
        c5_mean = np.mean([c[0] for c in fold_c])
        c1_mean = np.mean([c[1] for c in fold_c])
        for _ in range(2000):
            delta_folds = []
            for fid, (common, times, events, r5, r1) in all_fold_risks.items():
                ev_idx = [i for i, e in enumerate(events) if e]
                ce_idx = [i for i, e in enumerate(events) if not e]
                idx = sorted(rng.choice(ev_idx, size=len(ev_idx), replace=True)
                             .tolist()
                             + rng.choice(ce_idx, size=len(ce_idx), replace=True)
                             .tolist())
                delta_folds.append(
                    c_index([r1[i] for i in idx], [times[i] for i in idx],
                            [events[i] for i in idx])
                    - c_index([r5[i] for i in idx], [times[i] for i in idx],
                              [events[i] for i in idx]))
            deltas.append(float(np.mean(delta_folds)))
        deltas = np.asarray(deltas)
        delta = c1_mean - c5_mean
        lo, hi = np.quantile(deltas, [0.025, 0.975])
        verdict = "正向界值" if lo > 0.005 else ("反向" if hi < -0.005 else "不确定")
        rows.append({"dataset": ds, "field": field,
                     "rare5_C": f"{c5_mean:.6f}", "rare1_C": f"{c1_mean:.6f}",
                     "Delta": f"{delta:.6f}", "ci_low": f"{lo:.6f}",
                     "ci_high": f"{hi:.6f}", "verdict_eps0.005": verdict,
                     "fold_c5": "|".join(f"{c[0]:.6f}" for c in fold_c),
                     "fold_c1": "|".join(f"{c[1]:.6f}" for c in fold_c),
                     "fold_n": "|".join(str(c[2]) for c in fold_c),
                     "mean_train_c1": f"{np.mean(train_c):.6f}"
                     if train_c else "",
                     "mean_n_params": f"{np.mean(n_params):.1f}",
                     "val_support": "|".join(str(v) for v in val_support),
                     "note": ("mean_train_c1=rare1 checkpoint+折银行复现训练折"
                              "风险(验证折风险逐位复现通过后同法计算);"
                              "val_support=rare1 保留的低频类别(训练折计数<5)"
                              "在验证折的出现人数")})
        print(ds, field[:44], "C5", f"{c5_mean:.4f}", "C1", f"{c1_mean:.4f}",
              "Δ", f"{delta:+.4f}", f"[{lo:.4f},{hi:.4f}]", verdict, flush=True)
    import csv
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
