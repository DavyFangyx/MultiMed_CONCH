# 字段存在性与记录比例统计报告（实验三 · 12 个 OS 主集 · landmark_0）

## 摘要（结论）

**对象与口径**：12 个 OS 主集（`src/common/patient_set.py::main_datasets_by_label_events(100)` 派生：BLCA/GBM/HNSC/KIRC/LAML/LUAD/LUSC/OV/PAAD/SKCM/STAD/LIHC）。coverage 沿用 `rawdata_stats/{DS}/landmark_0/field_stats.csv` 的 landmark-first 口径（valid/total，0~1）。bank 保留字段并集 79 个，原始统计中 coverage>0 的字段并集 200 个。

**公共字段**：出现在 ≥80% 数据集（≥10/12）bank 中的字段只有 4 个，全部是 demographic：`age_at_index`、`days_to_birth`、`race`、`sex_at_birth`（12/12 全保留）。coverage 高度一致：age/sex 0.956~1.0，race 0.784~0.988。频次分布有断层：12:4、9:7、8:1、7:2、6:2、5:4、4:6、3:9、2:8、1:36，**没有字段出现在 10/11 个数据集**。

**特有字段规模**：44 个字段为特有（<3 个数据集 bank 保留），其中 36 个仅 1 个数据集、8 个仅 2 个；每数据集清单见附录。GBM bank 仅 5 字段（4 公共 + method_of_diagnosis）、OV 仅 8 字段。

**字段族错位要点**：
- 分期/TNM：GBM、LAML 完全无分期/TNM 记录（LAML 用 calgb_risk_group/fab_morphology_code 替代）；OV 用 figo_stage（99.3%），TNM 近乎全缺（0.17%）；LUAD 残留 figo_stage 0.2%；HNSC 保留 ajcc_clinical 全套（~99%），多数癌种只有 pathologic；BLCA 有 clinical_t（42.9%）无 clinical_n/m；KIRC 只有 pathologic + clinical_m（5.8%）。
- 年龄：12 癌种统一三记录（age_at_index、days_to_birth、age_at_diagnosis，96~100%），year_of_birth 仅微量（0.2%）。
- 性别/种族：sex_at_birth 12/12=100%；race 12/12（0.784~0.988）；ethnicity 仅 HNSC/KIRC/LIHC bank 保留（0.601~0.983）。
- 生存结局：vital_status 全 100%；days_to_death 0.328~0.829；days_to_last_follow_up 1.0%（GBM）~85.9%（PAAD），差 84.9pp。

**极端差异（原始统计口径，≥80pp，共 33 条；Top 10 见下表）**：最典型是 ajcc_pathologic_m/n/t——TCGA-OV 仅 0.17% 有值，其余 9 个癌种 ~97~100%；figo_stage 在 OV 99.3%、LUAD 0.2%。bank 保留口径下无 ≥80pp 差异（低覆盖字段在 bank 阶段已被剔除），故该表基于原始统计。

### 极端差异 Top 10（同字段跨癌种 coverage 差 ≥80pp）

| 字段 | 有值数据集数 | min | max | 差(pp) |
|---|---|---|---|---|
| diagnoses[].ajcc_pathologic_m | 10 | 0.17% (OV) | 100% (LIHC) | 99.8 |
| diagnoses[].ajcc_pathologic_n | 10 | 0.17% (OV) | 100% (KIRC) | 99.8 |
| diagnoses[].ajcc_pathologic_t | 10 | 0.17% (OV) | 100% (KIRC) | 99.8 |
| diagnoses[].ajcc_staging_system_edition | 10 | 0.17% (OV) | 100% (HNSC) | 99.8 |
| diagnoses[].laterality | 10 | 0.22% (SKCM) | 99.8% (KIRC) | 99.6 |
| diagnoses[].figo_stage | 2 | 0.20% (LUAD) | 99.3% (OV) | 99.1 |
| diagnoses[].pathology_details[].consistent_pathology_review | 10 | 1.2% (OV) | 100% (LIHC) | 98.8 |
| diagnoses[].sites_of_involvement | 5 | 0.66% (SKCM) | 99.5% (PAAD) | 98.8 |
| demographic.country_of_residence_at_enrollment | 11 | 1.7% (OV) | 100% (LUSC) | 98.3 |
| diagnoses[].prior_malignancy / synchronous_malignancy | 12 | 2.1% (OV) | 100% (HNSC) | 97.9 |

另几条临床相关（差 <90pp 未入 Top10）：`ajcc_clinical_m`（KIRC 5.8% vs HNSC 99.0%，93.2pp）、`tobacco_smoking_status`（KIRC 15.9% vs LUSC 97.6%，81.6pp）、`pack_years_smoked`（KIRC 3.9% vs LUSC 84.9%，80.9pp）。

## 数据来源与口径

- 数据集名单：`src/common/patient_set.py::main_datasets_by_label_events(100)`（endpoint=OS，label 患者集有效事件 ≥100）。
- coverage（landmark-first 口径，valid/total）：`rawdata_stats/{DS}/landmark_0/field_stats.csv` 的 coverage 列；与 `rawdata_stats/{DS}/landmark_0/kept_fields.json` 的 per-field coverage 交叉核对一致。
- bank 保留字段名单：`outputs/{DS}/field_bank/prompt/landmark_0/field_index.json` 的 fields。
- **TCGA-PAAD 例外**：`rawdata_stats/TCGA-PAAD/landmark_0/field_stats.csv` 不存在（泄露字段修复时该目录移入备份）。改读 `rawdata_stats/_shared/landmark_0/field_stats.csv` 中 dataset=='TCGA-PAAD' 的 148 行；与 `z_notes/backup/paad_leak_fix_20261126/rawdata_stats_landmark_0/field_stats.csv` 核对 148 行 coverage **完全一致**（0 行差异）后选用。
- 矩阵口径：主矩阵值 = bank 保留时的 coverage，未保留为空（不填零）；二值存在性矩阵 = 原始统计中 coverage>0 记 1、=0 记 0、不在统计中为空。
- 极端差异表基于原始统计（coverage>0 且 ≥2 数据集，差 ≥80pp，排除无 "." 的容器节名行），因 bank 口径已滤除低覆盖字段、无法暴露该现象。

## 产物

| 文件 | 内容 |
|---|---|
| field_dataset_matrix.csv | 字段×12 数据集 coverage 矩阵（bank 保留口径，未保留为空） |
| field_dataset_matrix_binary_raw.csv | 二值存在性矩阵（原始统计 coverage>0） |
| field_commonality.csv | 每字段出现数据集数、公共/特有标注、coverage min/median/max、raw 口径 gap、逐数据集明细 |
| field_family_dataset.csv | 字段族×数据集长表（成员 + coverage + 是否入 bank） |
| field_family_dataset_wide.csv | 字段族×数据集宽表（单元格="成员(coverage);…"） |
| extreme_coverage_gap.csv | 跨癌种 coverage 差 ≥80pp 清单（33 条，含逐数据集值） |
| field_dataset_coverage_heatmap.png | 热图（行按出现频次排序，空值灰显） |
| common_field_coverage_distribution.png | 公共字段 coverage 跨数据集箱线+散点（12 数据集固定色） |

复现：`/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_existence_stats.py`

## 附录：每数据集特有字段清单（仅该数据集 bank 保留，n=1）

- BLCA（4）：extracapsular_extension_present、age_at_onset、occupation_type、relationship_type
- GBM：无（bank 仅 5 字段：4 公共字段 + method_of_diagnosis）
- HNSC（10）：ajcc_clinical_m/n/stage、extranodal_extension、lymph_node_dissection_method/site、margin_status、perineural_invasion_present、alcohol_days_per_week、alcohol_drinks_per_day
- KIRC：无
- LAML（8）：calgb_risk_group、fab_morphology_code、antigen、chromosome、gene_symbol、molecular_analysis_method、second_gene_symbol、variant_type
- LUAD / LUSC：无
- OV（1）：figo_stage
- PAAD（3）：tumor_largest_dimension_diameter、tumor_grade_category、alcohol_intensity
- SKCM（1）：melanoma_known_primary
- STAD（1）：consistent_pathology_review
- LIHC（8）：child_pugh_classification、ishak_fibrosis_score、vascular_invasion_type、blood_test_normal_range_lower/upper、test_units、risk_factors、viral_hepatitis_serology_tests

n=2 字段（8 个）：ajcc_clinical_t（BLCA/HNSC）、lymphatic_invasion_present（BLCA/HNSC）、synchronous_malignancy（BLCA/LAML）、alcohol_history（HNSC/PAAD）、relationship_primary_diagnosis（BLCA/PAAD）、laboratory_test（KIRC/LIHC）、test_result（KIRC/LAML）、test_value（LAML/LIHC）。
