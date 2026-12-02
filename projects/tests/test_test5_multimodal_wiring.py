"""Test_5 多模态 5 集口径与 SurvPC 接线的回归测试(2026-10-15)。

用户拍板(2026-10-15):多模态对比固定 registry 5 集(BRCA/COAD/KIRC/KIRP/LIHC),
不按主集筛;survpc_f 加入 M 轴;多模态 conf 的 label = slide 级 metadata_slide 表
(landmark 派生同口径,WSI filter 才能匹配)。验证:
  1. with_multimodal_studies:主集 ∪ 5 集,按 study 去重(TCGA-LIHC/TCGA_LIHC 归一);
  2. _slide_landmark_label_file:raw 臂回 slide 原表;lm0 臂派生 slide landmark label;
  3. survpc_f 进入 M 轴模型集合。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import Test_5_common as C5  # noqa: E402
from manual_pipeline import cindex  # noqa: E402


def test_with_multimodal_studies_adds_coad_kirp_only():
    ds = C5.with_multimodal_studies(["TCGA-BRCA", "TCGA_LIHC", "TCGA-KIRC"])
    assert ds == ["TCGA_LIHC", "TCGA-KIRC", "TCGA-COAD", "TCGA-KIRP"]
    # 本轮 OS 主集 12 个，加 registry 的 OS 癌种 COAD/KIRP。
    full = C5.with_multimodal_studies(C5.main_datasets())
    assert len(full) == 14
    assert "TCGA-BRCA" not in full and "TCGA-LGG" not in full


def test_slide_label_raw_arm_returns_slide_source():
    label, stats = cindex._slide_landmark_label_file(
        study="tcga_brca", landmark_time=None)
    assert label is not None and label.name == "tcga_brca.csv"
    assert "metadata_slide" in str(label)
    assert stats is None


def test_slide_label_landmark_derivation(tmp_path):
    label, stats = cindex._slide_landmark_label_file(
        study="tcga_brca", landmark_time=0, results_root=tmp_path)
    assert label == tmp_path / "labels" / "tcga_brca__landmark_0_slide.csv"
    assert label.exists() and stats is not None
    assert stats["rows_after"] > 0  # slide 级行数 > 0（case 级口径曾 kept=0）


def test_slide_label_missing_study_returns_none():
    label, stats = cindex._slide_landmark_label_file(
        study="tcga_nope", landmark_time=0, results_root="/tmp")
    assert label is None and stats is None


def test_survpc_in_multimodal_sets():
    from greedy.clinic import MULTIMODAL_MODALITIES
    assert "survpc_f" in MULTIMODAL_MODALITIES
    mods = C5._multimodal_modalities("TCGA-BRCA")
    assert mods == ["snn_clinic_flatten", "survgc_f", "survpc_f", "survpgc_f"]
