"""Exp01-ext08 汇总:FULL 全字段臂 cindex 表 + FULL vs GREEDY 对照表。

只读消费:FULL 臂 5 折结果(ext08 根 runs/)与贪婪臂既有结果(results/greedy_lm0/two_arm.csv);
写入 ext08 根的官方表(cindex.csv / run_config.json)与对照表 full_vs_greedy.csv。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402

import Test_3_common as C  # noqa: E402
from common.datasets import load_dataset_configs  # noqa: E402
from manual_pipeline.arm_names import full_scheme_name  # noqa: E402
from manual_pipeline.cindex import iter_cindex_jobs, summarize_dataset  # noqa: E402

EXT08 = ROOT / "results" / "field_signal" / "Exp01_field_effects" / "extensions" / "ext08_full_vs_greedy"
GREEDY_CSV = ROOT / "results" / "greedy_lm0" / "two_arm.csv"
BANK_GLOB = ROOT / "outputs"


def bank_p(dataset: str) -> int:
    for name in (dataset, dataset.replace("-", "_")):
        idx = BANK_GLOB / name / "field_bank" / "prompt" / "landmark_0" / "field_index.json"
        if idx.exists():
            return json.loads(idx.read_text(encoding="utf-8"))["n_fields"]
    raise FileNotFoundError(f"bank field_index 缺失: {dataset}")


def main() -> int:
    datasets = C.main_datasets()
    greedy = (
        pd.read_csv(GREEDY_CSV)
        .groupby("dataset")[["n_fields_greedy", "C_c"]]
        .first()
    )
    rows = []
    for ds in datasets:
        scheme = full_scheme_name(ds)
        jobs = iter_cindex_jobs(
            dataset_name=ds,
            schemes=[scheme],
            datasets=load_dataset_configs(ROOT / "datasets.json"),
            baseline_out=str(ROOT / "outputs"),
            encoding="text",
            modalities=[C.ANALYZER],
            conf_prefix="",
            results_root=EXT08,
            seed=C.SEED,
            landmark_tag=f"landmark_{C.LANDMARK_TIME}",
            landmark_time=int(C.LANDMARK_TIME),
        )
        merged = summarize_dataset(
            dataset_name=ds,
            jobs=jobs,
            results_root=EXT08,
            encoding="prompt",
            modality=C.ANALYZER,
            landmark_tag=f"landmark_{C.LANDMARK_TIME}",
        )
        row = next((r for r in merged if r["scheme"] == scheme), None)
        if row is None or row.get("val_c_index_mean") is None:
            print(f"[ext08] 缺 FULL 结果: {ds}")
            continue
        g = greedy.loc[ds]
        greedy_note = ""
        if ds == "TCGA-PAAD":
            # PAAD bank 2026-11-26 重建(移除泄露字段 cause_of_death_source);
            # two_arm.csv 的贪婪值来自旧 bank,贪婪搜索重跑进行中 → 不参与对照。
            greedy_note = "greedy_stale:old_bank_with_leak_field;search_rerunning"
        c_greedy = None if greedy_note else g["C_c"]
        delta = None if greedy_note else row["val_c_index_mean"] - g["C_c"]
        rows.append(
            {
                "dataset": ds,
                "bank_n_fields": bank_p(ds),
                "greedy_n_fields": int(g["n_fields_greedy"]),
                "c_full": row["val_c_index_mean"],
                "c_full_std": row["val_c_index_std"],
                "c_full_per_fold": ";".join(f"{v:.6f}" for v in row["val_per_fold"]),
                "c_greedy": c_greedy,
                "delta_full_minus_greedy": delta,
                "greedy_note": greedy_note,
                "full_scheme": scheme,
                "full_results_dir": row["results_dir"],
            }
        )
    out = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)
    out_path = EXT08 / "full_vs_greedy.csv"
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print(f"\n[ext08] 对照表 → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
