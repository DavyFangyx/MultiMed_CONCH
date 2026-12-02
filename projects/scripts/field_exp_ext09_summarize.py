"""Exp01-ext09 汇总:JOINT 整段臂 cindex 表 + JOINT vs PER-FIELD 对照表。

只读消费:JOINT 臂 5 折结果(ext09 根 runs/)与逐字段贪婪臂既有结果;
写入 ext09 根的官方表(cindex.csv / run_config.json)与对照表 joint_vs_perfield.csv。

PER-FIELD 参照口径(与 ext08 GREEDY 列同源):
  13 数据集 = two_arm.csv C_c(逐字段编码官方值);
  TCGA-PAAD = bank 重建(2026-11-26,移除泄露字段)后搜索重跑 recommended_cv_c_mean
  (来源在表中显式标注)。另附 run 目录逐字段值作交叉校验列。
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
from greedy.clinic import read_cindex  # noqa: E402
from manual_pipeline.arm_names import joint_scheme_name  # noqa: E402
from manual_pipeline.cindex import iter_cindex_jobs, summarize_dataset  # noqa: E402

EXT09 = ROOT / "results" / "field_signal" / "Exp01_field_effects" / "extensions" / "ext09_joint_vs_perfield"
GREEDY_CSV = ROOT / "results" / "greedy_lm0" / "two_arm.csv"
GREEDY_RUNS = ROOT / "results" / "paper_lm0" / "runs"
PAAD = "TCGA-PAAD"


def perfield_reference(ds: str) -> dict:
    """逐字段参照值 + 来源标注 + run 目录交叉校验。"""
    if ds == PAAD:
        run_dir = GREEDY_RUNS / f"tcga_paad__greedy_lm0_{ds}__landmark_0" / "mlp_clinic_flatten"
        rundir_c = read_cindex(run_dir)["val_c_index_mean"] if run_dir.is_dir() else None
        payload = json.loads(C.search_result_json(ds).read_text(encoding="utf-8"))
        return {
            "c_perfield": float(payload["recommended_cv_c_mean"]),
            "perfield_source": "official_run_2026-11-27(new bank;与搜索重跑值逐位一致)",
            "c_perfield_rundir": rundir_c,
            "n_fields_greedy": len(payload.get("recommended_subset") or []),
        }
    greedy = pd.read_csv(GREEDY_CSV).groupby("dataset")[["n_fields_greedy", "C_c"]].first()
    g = greedy.loc[ds]
    run_dir = GREEDY_RUNS / f"{ds.replace('-', '_').lower()}__greedy_lm0_{ds}__landmark_0" / "mlp_clinic_flatten"
    rundir_c = None
    if run_dir.is_dir():
        rundir_c = read_cindex(run_dir)["val_c_index_mean"]
    return {
        "c_perfield": float(g["C_c"]),
        "perfield_source": "two_arm.csv#C_c",
        "c_perfield_rundir": rundir_c,
        "n_fields_greedy": int(g["n_fields_greedy"]),
    }


def main() -> int:
    datasets = C.main_datasets()
    rows = []
    for ds in datasets:
        scheme = joint_scheme_name(ds)
        jobs = iter_cindex_jobs(
            dataset_name=ds,
            schemes=[scheme],
            datasets=load_dataset_configs(ROOT / "datasets.json"),
            baseline_out=str(ROOT / "outputs"),
            encoding="text",
            modalities=[C.ANALYZER],
            conf_prefix="",
            results_root=EXT09,
            seed=C.SEED,
            landmark_tag=f"landmark_{C.LANDMARK_TIME}",
            landmark_time=int(C.LANDMARK_TIME),
        )
        merged = summarize_dataset(
            dataset_name=ds,
            jobs=jobs,
            results_root=EXT09,
            encoding="prompt",
            modality=C.ANALYZER,
            landmark_tag=f"landmark_{C.LANDMARK_TIME}",
        )
        row = next((r for r in merged if r["scheme"] == scheme), None)
        if row is None or row.get("val_c_index_mean") is None:
            print(f"[ext09] 缺 JOINT 结果: {ds}")
            continue
        ref = perfield_reference(ds)
        delta = None if ref["c_perfield"] is None else row["val_c_index_mean"] - ref["c_perfield"]
        rows.append(
            {
                "dataset": ds,
                "greedy_n_fields": ref.get("n_fields_greedy"),
                "c_perfield": ref["c_perfield"],
                "perfield_source": ref["perfield_source"],
                "c_perfield_rundir": ref["c_perfield_rundir"],
                "c_joint": row["val_c_index_mean"],
                "c_joint_std": row["val_c_index_std"],
                "c_joint_per_fold": ";".join(f"{v:.6f}" for v in row["val_per_fold"]),
                "delta_joint_minus_perfield": delta,
                "joint_scheme": scheme,
                "joint_results_dir": row["results_dir"],
            }
        )
    out = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)
    out_path = EXT09 / "joint_vs_perfield.csv"
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print(f"\n[ext09] 对照表 → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
