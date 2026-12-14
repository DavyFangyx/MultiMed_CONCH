#!/usr/bin/env python3
"""实验三:从训练运行目录导出患者级预测(split_{f}_results.pkl → JSON)。

固定臂/FULL/嵌套外层测试的运行目录结构相同(均为 Clinic_Analyzer 的
{modality}/split_{f}_results.pkl),统一转换;不做评分、不做比较。
导出内容:time / censorship(0/1 校验)/ risk;原临床三元组与 logits 一并保留。
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common.run_record import run_record  # noqa: E402


def export_run(run_dir: Path, folds: list[int]) -> dict:
    payload: dict = {}
    for fold in folds:
        pkl_path = Path(run_dir) / f"split_{fold}_results.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"prediction pkl missing: {pkl_path}")
        with pkl_path.open("rb") as handle:
            results = pickle.load(handle)
        if not isinstance(results, dict) or not results:
            raise ValueError(f"prediction pkl is empty: {pkl_path}")
        rows = {}
        for pid in sorted(str(pid) for pid in results):
            item = results[pid]
            censorship = float(item["censorship"])
            if censorship not in (0.0, 1.0):
                raise ValueError(f"censorship is not 0/1 for {pid}")
            rows[pid] = {
                "time": float(item["time"]),
                "censorship": int(censorship),
                "risk": float(item["risk"]),
                "clinical": item.get("clinical"),
                "logits": item.get("logits"),
            }
        payload[str(fold)] = rows
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="modality 运行目录(含 split_{f}_results.pkl)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--folds", default="0,1,2,3,4", help="逗号分隔折号")
    args = parser.parse_args(argv)
    folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    with run_record(args.out, stage="exp3.export_predictions", config={
        "run_dir": args.run_dir, "folds": folds,
    }) as record:
        predictions = export_run(args.run_dir, folds)
        (args.out / "predictions.json").write_text(
            json.dumps(predictions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        record["summary"] = {
            "folds": sorted(int(k) for k in predictions),
            "patients_per_fold": {k: len(v) for k, v in predictions.items()},
        }
        print(json.dumps(record["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
