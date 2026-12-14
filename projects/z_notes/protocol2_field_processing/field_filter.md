# 规则2：字段处理、用途池与编码

## 当前规则

本协议由主管线C（字段/对象定义）、E（取值、组合与冲突）、F/G（内容与用途池）、I（编码）按各自职责引用；D的记录可用性直接引用[规则1](../protocol1_landmark/time_axis.md)，B的研究支持直接引用[规则0](../protocol0_cohort_selection/cohort_rules.md)。

分类权威为[GDC 字段分类表](../../ClinicDatasets/field_classification/csv/gdc_portal_field_classification.csv)，先从筛选前原始记录建立注册，再派生用途池。所有入口使用同一版本，不能由旧 bank 或 kept_fields.json 重新决定候选资格。

| 内容 | 当前规则 |
|---|---|
| 正式预测输入 | 仅 D/P；O 排除，M 只进入明确声明的研究对照 |
| 结构研究 | 保留实际可用 D/P/M；O 不进图；标识符、链接仅对齐，时间锚只核验时间 |
| 时点 | 分类与 landmark 同时检查；D/P 的诊断后取值不得进入基线 |
| 覆盖率与近常数 | 作为实验一的统计和实验二的研究特征，不以旧 R3/R4 默认阈值硬删 |
| 无变异描述 | 区分原始R、模型R与V的变化，注册保留，原Full准入不重判；实值恒定但记录状态变化仍可研究。合法恒定预测的C=0.5照实记录，不因常数输入伪记失败或给不可估计结果补0.5 |
| 别名与映射 | 登记真实字段与映射，不提前删除；样本、R或分箱等价不自动触发删列；R5组合实验及后续去重按实验正文分别处理 |
| 重合与派生 | R5组只按组内任意两列均有已确认完全重合或派生关系构组，不加单列C或Δ门槛；组合效果实际测定。去重使用另按实验二／三裁定，不能由R等价或分箱等价自动删列 |
| 异常与复用 | 未分类、缺文件或患者/长度不符均报告；新分类、池、编码或协议变化后逐项核验复用，不补齐、截断或伪造 |

字段提取、分组、时间选择、读出与type-wise两态编码见[Main 管线说明](../../results/main_pipeline_reconnect_20261212/Main_管线改造与验收.md)。研究设计见[实验执行清单](../../experiments/实验执行清单.md)，训练和结果统计见[现行评估规格](../protocol3_evaluation/evaluation.md)；旧实现交接不再充当现行定义。实现状态以代码与审计记录为准，不由本文推定。

覆盖率、近常数、管理字段和重复表达的策略由[实验二](../../experiments/实验二_字段信息结构与预后作用.md)作对照研究，结果经裁定后形成版本化处理规则。该策略在实验三恢复时统一应用于候选池、FULL、论文投影、搜索及下游临床分支。当前不因新增研究设计自动恢复旧阈值或自动按等价类去重。

对象与取值（C/E）：[多记录对象定义](../tcga_pipeline/field_multirecord_objects.md)保留逐族对象键与真实依据，后续患者级读出及已裁定更新见[Main](../../results/main_pipeline_reconnect_20261212/Main_管线改造与验收.md)。C先定义同一对象及属性配对，E只在D合格记录中执行最近、同日及对象内组合规则；不跨对象平均、拼接或回填，未裁定冲突须报告。这里的对象分组不等于实验二的R5重合组。

编码（I）：当前名称为 **type-wise encoding with a double-state record-status channel**，简称 **type-wise encoding**。注：F 的内容与来源中注明 observed/placeholder/missing，用于标记与区分；模型 R 指送入模型的一维两态值：有效实值=1（本折训练未出现的合法类别仍R=1），占位与缺失=0。类别one-hot（rare=1）、集合multi-hot、连续值按训练折mean/std（ddof=0）缩放；按用户“全量词表”裁定：在每癌种固定snapshot的全部患者中扫描经C/D/E处理后的合法内容，列目录、类别/集合成员词表及稀有类别频次五折共用；rare=1保持不变。只有数值mean/std按当前训练折拟合，转换期不另扩词表。Full=[R|V]、R-only使用同一份一维R，无独立gate。合法实值（含No和数值0）R=1；占位与缺失合并为R=0且V全零；本折训练未出现但在全量词表中的合法类别仍按固定位置编码，不因此把V清零；固定词表之外的新值报告，不在转换时扩表。内容与结构仍保留 observed/placeholder/missing 来源，不能把来源状态误写为模型 R 的两态。旧raw R/raw V的Full准入不随模型合并或统计刷新自动改变。旧产物中的 `ordinary`、`ordinary_rv`、`r_width=3` 指旧三态编码，不是当前 type-wise 输入。

全量词表只收合法实值；全量范围含测试患者的类别存在性，但不读取生存结局。Unknown/Not Reported/TX/NX/MX/GX 等占位枚举不进入有效V词表；TSS 合法NA仍按字段例外。FULL/MULTISURV 不再按五折bank交集缩列。

编码不重新执行C/D/E的内容选择。用户已明确CONCH与type-wise只改变编码器：共享相同合法R/V内容及两态记录状态；CONCH把同一两态状态写为状态句，无有效V时不生成V句、V位置为零向量。SARC的5列/62个患者×列数值冲突沿用既有裁定：保留observed、模型R=1、V不可用并置零，声明numeric_conflict、保留原值，不平均或任取一值，不再列为待裁定。标量类别多值仍按既有规则R=missing并报告，不因本次修正改成集合。合法TSS中心码NA仅在TSS字段中识别为实值，不全局放开其他字段的NA缺失词；修复须在下一批两态实验前完成并验收。新两态结果与旧三态bank/权重/结果必须区分，不能由规则定稿推断代码或重跑已完成。

## 历史 R0–R6 说明

下文保留旧筛选实现、产物和决定依据，不能用其中“R3/R4 硬删除、R5 删除别名、R0/R1 名单”覆盖上面的当前规则。冻结 PGC 线沿用其独立契约，不在本次改动范围内。

以下是旧R0–R6实现说明，不是当前字段准入或编码基座的规则。执行层流程一图流见 [`../tcga_pipeline/tcga_pipeline.md`](../tcga_pipeline/tcga_pipeline.md)
(阶段 ①–⑤,执行层文档;冲突时以本目录为准)。

| 历史内容 | 当时的定义与落点 |
|---|---|
| 字段筛选 R0–R6(R2 编号保留不复用;landmark-first 已扶正) | [`field_filter.md`](field_filter.md)(本目录) |
| 编码基座:先编码后实验、统一 field bank、bank 切片零重编码、臂 = {F 字段组合, T 时间口径} | [`../backup/experiment_list/arm_registry.md`](../backup/experiment_list/arm_registry.md)(臂注册表) |
| 方案 × 数据集绑定:泛癌种 4 方案 × 全部数据集;HGCN_* 6 方案各绑本癌种 | 执行层引用见 spec §2.4(绑定名单由各方案 fields.json 承载,不硬编码) |
| PGC 线冻结契约(L0–L5 / D0–D5,外部 SurvPGC 线,与时间轴无关) | [`frozen_schemes_contract.md`](frozen_schemes_contract.md)(本目录) |
| 探查附录:R4 豁免 / R5 别名的决策依据(2026-10-08;两篇探查记录已随 2026-11-22 历史清理删除,决策依据保留在 `templates/field_filter_rules.json` 的 `_changelog`) | — |
| 历史执行未决:365/730 landmark 统计缺失时 `run_field_filter` 回退 raw 统计 vs 直接报错 | 执行日志 **D14**（历史执行状态，非当前规则） |


时间/槽位口径引用规则1[`../protocol1_landmark/time_axis.md`](../protocol1_landmark/time_axis.md) §4。
执行层流程(本规则在字段线第③步如何运行)见 `z_notes/tcga_pipeline/tcga_pipeline.md`——**冲突时以协议层(本目录 + `protocol_sum.md` 总纲)为准,不以执行层文档为准**。

## 历史筛选顺序

在字段统计(第②步)之上,用 **R0-R6 规则**决定每个数据集"哪些字段准入"。
统计口径 = **landmark-first(已扶正 2026-10-05)**:coverage / n_unique / mode_share
在 `t_hi ≤ T` 的 masked 值上计算,**R3/R4 作用在 t0 口径上——landmark 先于 R3/R4**。

## 历史筛选输入 → 输出

- 输入:`rawdata_stats/{ds}/landmark_0/field_stats.csv`(第②步 landmark-first 统计,
  Field Bank 同款 mask 提取)+ `templates/field_filter_rules.json`(R0/R1/R5 名单)
- 输出(现行目录):
  - `rawdata_stats/{ds}/landmark_0/kept_fields.json` → `{"n_patients": N, "fields": [...], "coverage": {field: cov}}`;
  - `rawdata_stats/{ds}/landmark_0/fliter_log/exclusion_log.csv`(每条排除:dataset / field / rule /
    trigger / coverage / n_unique / mode_share);
  - `rawdata_stats/{ds}/landmark_0/fliter_log/field_registry.csv`(逐字段 keep 判定 + 汇总列);
  - 共享合并:`rawdata_stats/_shared/landmark_0/kept_fields.json`。

## 历史R0–R6规则速查

| 规则 | 语义 | 落点 |
|---|---|---|
| R0 | 标签泄露**硬排除**(leaves / substrings / path_suffixes / leaf_startswith 名单;`except_leaves` 白名单)。**不因 landmark 开关删除 timed 层**(2026-10-08 口径对齐:原"无 landmark 时整层删除 diagnoses / follow_ups"条款已移除;no_mask = 全字段不裁剪,与 landmark_0 同字段集;取值裁剪只在 Field Bank 提取期 mask) | `templates/field_filter_rules.json` → R0_label_leak |
| R1 | 行政 / 标识字段(leaves 名单 + leaf_endswith 后缀;container_leaves) | R1_admin |
| R2 | ~~timepoint 结构标记(follow_up/baseline)~~ **已移除 2026-10-05**:无下游消费者,且"按字段所在层判时点"与 time_axis 的槽位 t_hi 语义不一致;该语义由 landmark-first R3(t0 coverage)承载。编号保留不复用,以免与历史产物规则名冲突 | — |
| R3 | **coverage < 0.30 删除**。landmark-first 下 coverage = t0 口径(masked 值上的有效占比) | `--R3_coverage`,默认 0.30 |
| R4 | **退化删除**:n_unique < 2 或 mode_share > 0.95。同样作用在 t0 值上;`R4_exempt` 清单内的论文方案字段豁免(登记"同一字段组合在不同数据集有效性不同"的实证) | `--R4_n_unique` 2 / `--R4_mode_share` 0.95 |
| R5 | **别名映射**(2026-10-08 由 R5_derivable 修订):同语义字段保留 canonical,别名剔除并记 `alias_of`;查找分两级——带点别名按完整路径、单段名按叶子(避免跨层撞名) | R5_alias |
| R6 | **仅标记不删**:portability = universal / common / local(按字段在多少数据集被保留:≥0.8 / ≥0.5)。用途:量化"通吃字段 vs 局部字段"(癌种特有字段合法),供方案组合参考 | `filter.py::_portability` |

## 历史landmark-first顺序与旧结果

| | ~~旧链(raw-first,已废弃)~~ | **现行链(landmark-first,已扶正 2026-10-05)** |
|---|---|---|
| 顺序 | ② raw 统计 → ③ R3/R4 筛 raw coverage → ④ Field Bank 取值时才 mask | ② masked 值统计(`--landmark_time 0`)→ ③ R3/R4 筛 t0 口径 |
| 缺陷 | t0 覆盖崩塌的字段仍准入 → Test_1a 旧头条(+0.034)被"字段整个消失"的伪效应驱动 | — |
| 影响面 | — | 15 主集 468 对中 **172 对被排除** = R3_coverage 124 + R4_degenerate 48;准入 296 |

- 扶正实现:`run_field_filter` 在 landmark 开启且 `rawdata_stats/_shared/{tag}/field_stats.csv`
  存在时**默认消费 landmark-first 统计**(`filter.py::resolve_filter_stats_path`);
  显式 `--stats_csv` 仍可覆盖 raw 口径(旧机制保留为显式能力)。
- 旧 raw-first 产物已移走 `z_notes/backup/landmark_first_promotion_20261005/`;
  以上为2026-10-05的旧迁移记录，不作为当前实验执行步骤。
- **未决**:365/730 的 landmark 统计尚未生成,当前跑 `--landmark_time 365` 会回退 raw
  统计(静默 raw-first);建议改为"统计缺失直接报错"——待用户拍板。


## 历史筛选代码落点

- 规则与主循环:`src/discovery/filter.py`(`apply_rules` / `run_field_filter` /
  `_run_field_filter_one` / `resolve_filter_stats_path`)
- 统计口径:`src/discovery/stats.py`(`--landmark_time`,经 `extract_field_bank_raw_values`
  与 Field Bank 同源;none 行为不变)
- 路径:`src/common/paths.py`(`dataset_kept_fields_path` / `dataset_filter_log_dir` /
  `_tag_with_suffix` 后缀命名空间)
- CLI:`src/discovery/cli.py`(`build_filter_parser`:`--R3_coverage` / `--R4_n_unique` /
  `--R4_mode_share` / `--out_suffix`;`--stats_csv` 默认 None = 自动选择)
