"""CDR-PFI 标签与 split 重建(2026-11-26 收敛版方案 B)。

只动 8 个 PFI 癌种(BRCA/DLBC/LGG/PRAD/READ/TGCT/THCA/THYM):
  1. 生成 CDR 标签 -> results/labels_cdr_pfi/{study}__landmark_0.csv(+ no_mask 变体)
  2. 从 no_mask CDR 标签重生成 5 折 split -> Clinic_Analyzer/data/splits/cdr_pfi/{study}
旧标签(results/labels/*)、旧 split(data/splits/5foldcv/*)与旧结果一律不动。

用法:
  python scripts/run_cdr_labels.py --all
  python scripts/run_cdr_labels.py --study tcga_read --skip-splits
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SRC = PROJECT_ROOT / "src"
for path in (REPO_ROOT, SRC):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from manual_pipeline.cdr_labels import (
    CDR_LABEL_SUBDIR,
    CDR_PFI_STUDIES,
    build_all_cdr_labels,
    cdr_no_mask_label_path,
)
from common.paths import RESULTS_ROOT

ANALYZER_ROOT = PROJECT_ROOT / "Clinic_Analyzer"
SPLIT_OUT_ROOT = ANALYZER_ROOT / "data" / "splits" / "cdr_pfi"


def regenerate_splits(studies: list[str]) -> None:
    analyzer_root = str(ANALYZER_ROOT)
    if analyzer_root not in sys.path:
        sys.path.insert(0, analyzer_root)
    from dataset_deployment.scripts.generate_5fold_splits import generate_splits_from_label

    for study in studies:
        label_file = cdr_no_mask_label_path(study)
        out_dir = SPLIT_OUT_ROOT / study
        result = generate_splits_from_label(
            study,
            n_splits=5,
            seed=1,
            label_path=label_file,
            out_dir=out_dir,
            no_multimodal_filter=True,
        )
        print(f"{study}: split -> {result.get('output')} status={result.get('status')}")
        print(
            f"  label 患者 {result.get('label_patients')} "
            f"(事件 {result.get('label_event_cases')}), "
            f"eligibility={result.get('eligibility_mode')}"
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="CDR-PFI 标签与 split 重建(8 个 PFI 癌种)")
    parser.add_argument("--study", default=None, help="单个 study(如 tcga_read);缺省全部 8 个")
    parser.add_argument("--all", action="store_true", dest="run_all")
    parser.add_argument("--skip-splits", action="store_true", help="只生成标签,不重生成 split")
    args = parser.parse_args(argv)

    if args.study and args.run_all:
        raise ValueError("--study 与 --all 只能用一个")
    if args.study:
        if args.study not in CDR_PFI_STUDIES:
            raise ValueError(f"{args.study} 不在 8 个 PFI 癌种中: {sorted(CDR_PFI_STUDIES)}")
        studies = [args.study]
    else:
        studies = list(CDR_PFI_STUDIES)

    print(f"== CDR-PFI 标签生成({len(studies)} 个癌种)-> results/{CDR_LABEL_SUBDIR}/ ==")
    build_all_cdr_labels(studies)

    if not args.skip_splits:
        print(f"\n== split 重建 -> {SPLIT_OUT_ROOT.relative_to(PROJECT_ROOT)} ==")
        regenerate_splits(studies)


if __name__ == "__main__":
    main()
