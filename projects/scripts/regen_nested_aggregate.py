"""重新生成 root nested_result.json:合并该数据集全部 5 个外层折的 test_result.json。

用途:嵌套 CV 部分补跑后(--outer_folds 只含缺失折),root nested_result.json
只覆盖本次调用的折;本脚本在该数据集 5 折三件套齐备后重建完整 5 折聚合口径。
只写 root nested_result.json,不触碰任何 outer_* 目录内文件;折不齐备时跳过。

用法(projects/ 根目录):
  python3 scripts/regen_nested_aggregate.py TCGA-LAML TCGA-SKCM
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common.paths import test_results_dir  # noqa: E402
from selection.nested_splits import OUTER_FOLD_COUNT  # noqa: E402
from scripts.run_nested import aggregate  # noqa: E402


def regen(dataset: str) -> str:
    out = test_results_dir("nested_lm0") / "search" / dataset
    if not out.exists():
        return f"SKIP {dataset}: no results dir {out}"
    records = []
    for f in range(OUTER_FOLD_COUNT):
        p = out / f"outer_{f}" / "test" / "test_result.json"
        if not p.exists():
            return f"SKIP {dataset}: missing outer_{f}/test/test_result.json (not 5/5 complete)"
        records.append(json.loads(p.read_text(encoding="utf-8")))
    cfg_path = out / "outer_0" / "search" / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    payload = aggregate(
        dataset, cfg["landmark_tag"], cfg["modality"], int(cfg["seed"]),
        int(cfg["budget"]), int(cfg["max_epochs"]), records, out,
    )
    return (f"REGEN_OK {dataset}: n_folds={payload['n_outer_folds']} "
            f"mean={payload['outer_test_c_index_mean']}")


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: regen_nested_aggregate.py DS [DS ...]")
    for ds in sys.argv[1:]:
        print(regen(ds), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
