# 字段准入与描述——规则2

## 当前规则（2026-12-02）

分类权威为[GDC 字段分类表](../../ClinicDatasets/field_classification/csv/gdc_portal_field_classification.csv)，先从筛选前原始记录建立注册，再派生用途池。所有入口使用同一版本，不能由旧 bank 或 kept_fields.json 重新决定候选资格。

| 内容 | 当前规则 |
|---|---|
| 正式预测输入 | 仅 D/P；O 排除，M 只进入明确声明的研究对照 |
| 结构研究 | 保留实际可用 D/P/M；O 不进图；标识符、链接仅对齐，时间锚只核验时间 |
| 时点 | 分类与 landmark 同时检查；D/P 的诊断后取值不得进入基线 |
| 覆盖率与近常数 | 作为实验一的统计和实验二的研究特征，不以旧 R3/R4 默认阈值硬删 |
| 完全无变异 | 实值和记录状态均无变化时，注册保留、标不可估计；实值恒定但记录状态变化仍保留 |
| 别名 | 旧 R5 只登记真实字段与映射，不提前删除；样本等价、R 等价或分箱等价不自动触发去重 |
| 异常与复用 | 未分类、缺文件或患者/长度不符均报告；新分类、池、编码或协议变化后逐项核验复用，不补齐、截断或伪造 |

研究边界与执行适配见[实现交接](../../experiments/Tests/实现交接_字段分类管线与实验执行.md)。当前已存在分类注册和两池快照，但全部旧训练/搜索入口的适配仍须逐项验收；本次文档更新不声明管线改造或重跑完成。

覆盖率、近常数、管理字段和重复表达的策略由[实验二](../../experiments/Tests/实验二_字段信息结构与预后作用.md)作对照研究，结果经裁定后形成版本化处理规则。实验三等待该策略冻结，再统一应用于候选池、FULL、论文投影、搜索及下游临床分支；当前不因新增研究设计自动恢复旧阈值或自动按等价类去重。

## 历史 R0–R6 说明

下文保留旧筛选实现、产物和决定依据，不能用其中“R3/R4 硬删除、R5 删除别名、R0/R1 名单”覆盖上面的当前规则。冻结 PGC 线沿用其独立契约，不在本次改动范围内。

总览：
字段准入与编码基座的规则本体。执行层流程一图流见 [`../tcga_pipeline/tcga_pipeline.md`](../tcga_pipeline/tcga_pipeline.md)
(阶段 ①–⑤,执行层文档;冲突时以本目录为准)。

| 内容 | 权威细节 |
|---|---|
| 字段筛选 R0–R6(R2 编号保留不复用;landmark-first 已扶正) | [`field_filter.md`](field_filter.md)(本目录) |
| 编码基座:先编码后实验、统一 field bank、bank 切片零重编码、臂 = {F 字段组合, T 时间口径} | [`../experiment_list/arm_registry.md`](../experiment_list/arm_registry.md)(臂注册表) |
| 方案 × 数据集绑定:泛癌种 4 方案 × 全部数据集;HGCN_* 6 方案各绑本癌种 | 执行层引用见 spec §2.4(绑定名单由各方案 fields.json 承载,不硬编码) |
| PGC 线冻结契约(L0–L5 / D0–D5,外部 SurvPGC 线,与时间轴无关) | [`frozen_schemes_contract.md`](frozen_schemes_contract.md)(本目录) |
| 探查附录:R4 豁免 / R5 别名的决策依据(2026-10-08;两篇探查记录已随 2026-11-22 历史清理删除,决策依据保留在 `templates/field_filter_rules.json` 的 `_changelog`) | — |
| 未决:365/730 landmark 统计缺失时 `run_field_filter` 回退 raw 统计 vs 直接报错 | 执行日志 **D14** 待拍板(执行状态,非规则) |


时间/槽位口径引用规则1[`../1_landmark/time_axis.md`](../1_landmark/time_axis.md) §4。
执行层流程(本规则在字段线第③步如何运行)见 `z_notes/tcga_pipeline/tcga_pipeline.md`——**冲突时以协议层(本目录 + `protocol_sum.md` 总纲)为准,不以执行层文档为准**。

## 一句话

在字段统计(第②步)之上,用 **R0-R6 规则**决定每个数据集"哪些字段准入"。
统计口径 = **landmark-first(已扶正 2026-10-05)**:coverage / n_unique / mode_share
在 `t_hi ≤ T` 的 masked 值上计算,**R3/R4 作用在 t0 口径上——landmark 先于 R3/R4**。

## 输入 → 输出

- 输入:`rawdata_stats/{ds}/landmark_0/field_stats.csv`(第②步 landmark-first 统计,
  Field Bank 同款 mask 提取)+ `templates/field_filter_rules.json`(R0/R1/R5 名单)
- 输出(现行目录):
  - `rawdata_stats/{ds}/landmark_0/kept_fields.json` → `{"n_patients": N, "fields": [...], "coverage": {field: cov}}`;
  - `rawdata_stats/{ds}/landmark_0/fliter_log/exclusion_log.csv`(每条排除:dataset / field / rule /
    trigger / coverage / n_unique / mode_share);
  - `rawdata_stats/{ds}/landmark_0/fliter_log/field_registry.csv`(逐字段 keep 判定 + 汇总列);
  - 共享合并:`rawdata_stats/_shared/landmark_0/kept_fields.json`。

## R0-R6 规则速查

| 规则 | 语义 | 落点 |
|---|---|---|
| R0 | 标签泄露**硬排除**(leaves / substrings / path_suffixes / leaf_startswith 名单;`except_leaves` 白名单)。**不因 landmark 开关删除 timed 层**(2026-10-08 口径对齐:原"无 landmark 时整层删除 diagnoses / follow_ups"条款已移除;no_mask = 全字段不裁剪,与 landmark_0 同字段集;取值裁剪只在 Field Bank 提取期 mask) | `templates/field_filter_rules.json` → R0_label_leak |
| R1 | 行政 / 标识字段(leaves 名单 + leaf_endswith 后缀;container_leaves) | R1_admin |
| R2 | ~~timepoint 结构标记(follow_up/baseline)~~ **已移除 2026-10-05**:无下游消费者,且"按字段所在层判时点"与 time_axis 的槽位 t_hi 语义不一致;该语义由 landmark-first R3(t0 coverage)承载。编号保留不复用,以免与历史产物规则名冲突 | — |
| R3 | **coverage < 0.30 删除**。landmark-first 下 coverage = t0 口径(masked 值上的有效占比) | `--R3_coverage`,默认 0.30 |
| R4 | **退化删除**:n_unique < 2 或 mode_share > 0.95。同样作用在 t0 值上;`R4_exempt` 清单内的论文方案字段豁免(登记"同一字段组合在不同数据集有效性不同"的实证) | `--R4_n_unique` 2 / `--R4_mode_share` 0.95 |
| R5 | **别名映射**(2026-10-08 由 R5_derivable 修订):同语义字段保留 canonical,别名剔除并记 `alias_of`;查找分两级——带点别名按完整路径、单段名按叶子(避免跨层撞名) | R5_alias |
| R6 | **仅标记不删**:portability = universal / common / local(按字段在多少数据集被保留:≥0.8 / ≥0.5)。用途:量化"通吃字段 vs 局部字段"(癌种特有字段合法),供方案组合参考 | `filter.py::_portability` |

## 口径顺序(核心)

| | ~~旧链(raw-first,已废弃)~~ | **现行链(landmark-first,已扶正 2026-10-05)** |
|---|---|---|
| 顺序 | ② raw 统计 → ③ R3/R4 筛 raw coverage → ④ Field Bank 取值时才 mask | ② masked 值统计(`--landmark_time 0`)→ ③ R3/R4 筛 t0 口径 |
| 缺陷 | t0 覆盖崩塌的字段仍准入 → Test_1a 旧头条(+0.034)被"字段整个消失"的伪效应驱动 | — |
| 影响面 | — | 15 主集 468 对中 **172 对被排除** = R3_coverage 124 + R4_degenerate 48;准入 296 |

- 扶正实现:`run_field_filter` 在 landmark 开启且 `rawdata_stats/_shared/{tag}/field_stats.csv`
  存在时**默认消费 landmark-first 统计**(`filter.py::resolve_filter_stats_path`);
  显式 `--stats_csv` 仍可覆盖 raw 口径(旧机制保留为显式能力)。
- 旧 raw-first 产物已移走 `z_notes/backup/landmark_first_promotion_20261005/`;
  清理登记见 `z_notes/Test_series_execution_log.md` D13 行。
- **未决**:365/730 的 landmark 统计尚未生成,当前跑 `--landmark_time 365` 会回退 raw
  统计(静默 raw-first);建议改为"统计缺失直接报错"——待用户拍板。


## 代码落点

- 规则与主循环:`src/discovery/filter.py`(`apply_rules` / `run_field_filter` /
  `_run_field_filter_one` / `resolve_filter_stats_path`)
- 统计口径:`src/discovery/stats.py`(`--landmark_time`,经 `extract_field_bank_raw_values`
  与 Field Bank 同源;none 行为不变)
- 路径:`src/common/paths.py`(`dataset_kept_fields_path` / `dataset_filter_log_dir` /
  `_tag_with_suffix` 后缀命名空间)
- CLI:`src/discovery/cli.py`(`build_filter_parser`:`--R3_coverage` / `--R4_n_unique` /
  `--R4_mode_share` / `--out_suffix`;`--stats_csv` 默认 None = 自动选择)
