#!/usr/bin/env python3
"""Regenerate the cox_pair_structure_analysis figures from saved CSVs."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/data/fangyuxuan/projects/medical_dl/trident_project/CONCH-main/projects")
sys.path.insert(0, str(ROOT / "scripts"))

import cox_pair_structure_analysis_20261204 as analysis  # noqa: E402

OUT = ROOT / "results/cox_pair_structure_analysis_20261204"


def main() -> int:
    metrics = pd.read_csv(OUT / "pair_structure_metrics.csv", encoding="utf-8-sig")
    rank_fold = pd.read_csv(OUT / "rank_decomposition_by_fold.csv", encoding="utf-8-sig")
    geom_fold = pd.read_csv(OUT / "geometry_by_fold.csv", encoding="utf-8-sig")
    figures = [
        analysis.figure_vv_s_vs_delta(metrics, OUT),
        analysis.figure_rr_s_vs_delta(metrics, OUT),
        analysis.figure_bidirectional_panels(metrics, OUT),
        analysis.figure_type_delta(metrics, OUT),
        analysis.figure_gain_loss_geometry(metrics, rank_fold, geom_fold, OUT),
        analysis.figure_theta(metrics, rank_fold, geom_fold, OUT),
    ]
    print("\n".join(name for name in figures if name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
