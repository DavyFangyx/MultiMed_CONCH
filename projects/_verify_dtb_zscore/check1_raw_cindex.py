"""Check 1: 不经过模型，直接拿 age_at_index / days_to_birth 原始取值当风险分数算 c-index。

对照对象: results/single_lm0/univariate/prompt/landmark_0/TCGA-GBM/mlp_clinic_flatten/field_cindex.csv
  - demographic.age_at_index    MLP: 0.6194
  - demographic.days_to_birth   MLP: 0.5497

口径: label = results/labels/tcga_gbm__landmark_0.csv(censorship=1 删失, 0 事件);
      splits = Clinic_Analyzer/data/splits/5foldcv/tcga_gbm(与 MLP 训练同源, val 列);
      c-index = lifelines concordance_index(tie 0.5 口径)。
"""
import json
import re
from pathlib import Path

import pandas as pd
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parent.parent
LABEL = ROOT / "results" / "labels" / "tcga_gbm__landmark_0.csv"
RAW = ROOT / "ClinicDatasets" / "gdc_clinical" / "raw_json" / "TCGA-GBM.json"
SPLIT_DIR = ROOT / "Clinic_Analyzer" / "data" / "splits" / "5foldcv" / "tcga_gbm"
OUT = Path(__file__).resolve().parent / "check1_raw_cindex.csv"


def main():
    label = pd.read_csv(LABEL)
    label["event"] = (label["censorship"] == 0).astype(int)

    raw = json.loads(RAW.read_text(encoding="utf-8"))
    vals = {}
    for case in raw:
        demo = case.get("demographic") or {}
        sub = case.get("submitter_id")
        if sub is None:
            continue
        age = demo.get("age_at_index")
        dtb = demo.get("days_to_birth")
        if age is None or dtb is None:
            continue
        vals[str(sub)] = (float(age), float(dtb))
    print(f"raw_json cases with both fields: {len(vals)} / {len(raw)}")

    merged = label.merge(
        pd.DataFrame(
            [(k, v[0], v[1]) for k, v in vals.items()],
            columns=["case_id", "age_at_index", "days_to_birth"],
        ),
        on="case_id",
        how="inner",
    )
    print(f"label ∩ raw: {len(merged)} (label total {len(label)})")

    split_files = sorted(SPLIT_DIR.glob("splits_*.csv"))
    print(f"splits: {len(split_files)} files")

    def score_rows(rows: pd.DataFrame) -> dict:
        t = rows["survival_months"].to_numpy()
        e = rows["event"].to_numpy()
        return {
            "n": len(rows),
            "n_event": int(e.sum()),
            "age": concordance_index(t, rows["age_at_index"].to_numpy(), e),
            "days_abs": concordance_index(t, (-rows["days_to_birth"]).to_numpy(), e),
            "days_raw": concordance_index(t, rows["days_to_birth"].to_numpy(), e),
        }

    results = []
    for sf in split_files:
        sdf = pd.read_csv(sf, index_col=0)
        val_ids = {str(x).removesuffix(".svs") for x in sdf["val"].dropna()}
        fold = merged[merged["case_id"].isin(val_ids)]
        r = score_rows(fold)
        r["fold"] = sf.stem.replace("splits_", "")
        results.append(r)

    pooled = score_rows(merged)
    pooled["fold"] = "pooled"
    results.append(pooled)

    report = pd.DataFrame(results)
    print(report.round(4).to_string(index=False))
    report.round(6).to_csv(OUT, index=False)
    print(f"\nsaved -> {OUT}")

    age_mean = report.loc[report["fold"] != "pooled", "age"].mean()
    days_mean = report.loc[report["fold"] != "pooled", "days_abs"].mean()
    print(f"\n5 折均值: age={age_mean:.4f}  days_abs={days_mean:.4f}  "
          f"Δ={age_mean - days_mean:+.4f}  (MLP 对照: age=0.6194, days=0.5497)")


if __name__ == "__main__":
    main()
