# 旧实验文档归档计划（2026-12-02）

**范围：** 仅整理 `experiments/` 下 2026-11-26 旧主线（Exp01–Exp04_time）的实验笔记/文档，以及 `z_notes/` 中明确属于旧实验体系、与当前 Tests 文档重复或口径冲突的笔记。不触碰 `experiments/Tests/`、`z_notes/protocol*` 协议层、任何代码、任何 `results/` / `outputs/` 目录。

**归档根：** `experiments/_archive_20261202/`，保持原相对路径结构。

**执行原则：** 只使用 `mv`，不使用 `rm` / `rm -rf`。移动前完成本清单，移动后写 `ARCHIVE_MANIFEST.json`。

---

## 1. 只读盘点方法与引用审计

### 1.1 引用扫描命令（只读）

```bash
rg -n "Exp0[1-4]|实验三_单字段画像|临床字段生存预测研究交流笔记|项目裁定文档" experiments/Tests/
rg -n "z_notes|protocol|runbook|Test_series|字段问题|experiment_list|field_filter|frozen_schemes" experiments/Tests/
rg -n "experiments/(Exp0[1-4]|实验三_单字段画像|临床字段生存预测研究交流笔记|项目裁定文档)" \
  --glob '!experiments/Exp0*/**' --glob '!experiments/实验三_单字段画像_结果/**' --glob '!z_notes/**' .
rg -o "\]\(([^)]+)\)" experiments/Tests/*.md
rg -n "Test_series_spec|Test_series_execution_log|字段问题|experiment_list" \
  src scripts tests results_display Clinic_Analyzer z_notes/protocol*
```

### 1.2 当前文档（`experiments/Tests/*.md`）的引用结论

- 当前 Tests 文档**没有**链接任何 `experiments/Exp01_*`、`Exp02_*`、`Exp03_*`、`Exp04_time/` 下的文件。
- 当前 Tests 文档仍链接的旧实验产物只有一个：
  - `experiments/Tests/实验一_字段与数据统计.md:44` → `../实验三_单字段画像_结果/报告.md`；
  - `experiments/Tests/实现交接_字段分类管线与实验执行.md:59` 明确写“历史目录 `experiments/实验三_单字段画像_结果/`……原目录保留”。
  - 因此该目录**整体保留，不移动**（同时其中含 PNG/CSV 结果，属于不得移动的 results 性质内容）。
- `z_notes/protocol*` 只引用 `experiments/Tests/*.md` 与 `z_notes/protocol2_field_processing/field_filter.md`，不引用旧 Exp 文档。

### 1.3 旧文档对当前体系的影响判断

旧 Exp01–Exp04_time 文档形成于 2026-11-26 的“Exp 主从结构”，其口径与 2026-12-02 的 Tests 五实验体系存在系统性冲突：

| 冲突点 | 旧 Exp 文档 | 当前 Tests 体系 |
|---|---|---|
| 实验编号/问题边界 | Exp01 字段效应、Exp02 字段选择、Exp03 条件依赖、Exp04_time | 实验一统计、实验二信息结构与规则、实验三配置、实验四稳定性、实验五多模态 |
| 字段池 | 旧 `kept_fields` / 旧 bank（268 单元，含 M/O） | formal D/P 441、research D/P/M 511（`results/field_pool_*_20261202*`） |
| 缺失表征 | 旧二态 mask | 三态 R（observed/占位词/missing）；R/V 分离 |
| 筛选规则 | 旧 R3/R4/R5 硬删作为默认 | 仅作实验二待检验策略，不得隐式删除 |
| 结局口径 | 14 主集统一 OS；部分文档仍用旧 OS 数字 | 当前 OS/PFI 按癌种配置；PFI 不得沿用旧 OS 数值 |
| 已知错误 | Exp01-ext08 “全字段全部更差”口径错误；Exp02 未扣选择偏差 | 项目裁定文档已登记上述错误 |

因此这些旧 Exp 文档属于“历史实验笔记”，不能作为当前 Tests 实验的执行/口径依据；归档保留可追溯性。

### 1.4 代码引用说明（不阻塞归档，但需登记）

部分旧脚本的 docstring/元数据仍以旧 Exp 文档为“规格”。这些脚本本身在当前 Tests 文档中已被标为旧线/待适配（如 `现状梳理` §3.5 明确 `field_signal_11/12` 等旧 Exp03 脚本无 inventory 池）。归档后这些 docstring 路径会指向旧位置，需在 manifest 中登记，但**不修改代码**。

| 旧文档 | 引用代码/文档 | 引用性质 |
|---|---|---|
| `Exp01-ext07_SHAP字段贡献归因.md` | `scripts/field_signal_10_shap.py` | 旧脚本 docstring“设计口径见…” |
| `Exp01-ext11_缺失代理信号全癌种扩展.md` | `scripts/field_signal_ext11_missing_signal.py` | 旧脚本 docstring“规格：…” |
| `Exp01-ext03_缺失指示变量.md` | `scripts/field_signal_04_missingness.py` | 引用 `z_notes/experiments/...` 旧路径，当前已不存在 |
| `Exp03-MM-ext03_晚期融合对照_相加与交互.md` | `scripts/field_signal_11_late_fusion.py` | 引用 `z_notes/experiments/...` 旧路径，当前已不存在 |
| `Exp03-MM-ext05_注意力旁证.md` | `scripts/field_signal_13_attention.py` | 引用 `z_notes/experiments/...` 旧路径，当前已不存在 |
| `Exp03-MM-ext06_多模态在临床基线之上的增量.md` | `field_signal_14_{phase0,inner_prep,inner_search,train,analyze}.py` | 旧脚本 docstring“规格：…” |
| `Exp03-MM-ext07_信息层与实现层拆解.md` | `field_signal_15_{4a1_quickcheck,4a2_inner_prep,4a2_train,4a2_analyze,info_impl}.py` | 旧脚本 docstring“规格：…” |

---

## 2. 移动候选清单（35 个 Markdown 文件，按旧目录整体移动）

> “当前文档引用”列只统计 `experiments/Tests/*.md` 与 `z_notes/protocol*`。以下候选均为“否”。

### 2.1 Exp01_临床字段效应与癌种差异（13 个文件，整体移动）

| # | 原路径 | 归属旧实验 | 为什么不可用/重复/口径冲突 | 当前文档引用 | 代码引用 | 动作 |
|---|---|---|---|---|---|---|
| 1 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext01_分期版本与诊断年份.md` | Exp01 机制补充 | 旧字段池/旧 bank 下的分期版本与年份对照；当前实验二用新 D/P/M/O 池与三态 R 重做规则研究，口径不可直接沿用 | 否 | 否 | 移动 |
| 2 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext02_参考范围与来源中心.md` | Exp01 机制补充 | 旧参考范围/中心共线研究；当前实验二将覆盖率、中心指纹与别名作为研究特征重做 | 否 | 否 | 移动 |
| 3 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext03_缺失指示变量.md` | Exp01 机制补充 | 使用旧二态缺失指示 M；与当前三态 R（占位词/缺失分离）冲突 | 否 | 是（旧路径已失效） | 移动 |
| 4 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext04_总分期与TNM.md` | Exp01 机制补充 | 旧总分期 vs TNM 冗余研究；当前实验二结构/条件分析统一重做 | 否 | 否 | 移动 |
| 5 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext05_肝炎与种族及来源中心.md` | Exp01 机制补充 | 旧 LIHC 中心/种族共线研究；旧字段池与旧训练口径 | 否 | 否 | 移动 |
| 6 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext06_诊断编码冗余.md` | Exp01 机制补充 | 旧诊断编码冗余研究；当前实验二以新结构等价/内容核验替代 | 否 | 否 | 移动 |
| 7 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext07_SHAP字段贡献归因.md` | Exp01 机制补充 | 旧池 SHAP 背景含非当前正式池字段；当前实验二要求新 B 背景核验后才可复用 | 否 | 是（`field_signal_10_shap.py`） | 移动 |
| 8 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext08_全字段与贪婪最优子集对照.md` | Exp01 机制补充 | 结论已被项目裁定文档判定为口径错误（FULL 与搜索轨迹最高分不可比） | 否 | 否 | 移动 |
| 9 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext09_整段与逐字段编码对照.md` | Exp01 机制补充 | 旧整段联合编码 vs 逐字段编码；当前编码协议改为 R/V 两行/折内 one-hot | 否 | 否 | 移动 |
| 10 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext10_字段选择偏差与嵌套交叉验证.md` | Exp01 机制补充 | 旧嵌套 CV 试点；当前实验三/四使用新冻结策略与嵌套流程 | 否 | 否 | 移动 |
| 11 | `experiments/Exp01_临床字段效应与癌种差异/Exp01-ext11_缺失代理信号全癌种扩展.md` | Exp01 机制补充 | 旧二态缺失代理全癌种扩展；当前实验二使用三态 R 与条件三臂 | 否 | 是（`field_signal_ext11_missing_signal.py`） | 移动 |
| 12 | `experiments/Exp01_临床字段效应与癌种差异/Exp01_临床字段预测效果与癌种差异.md` | Exp01 主报告 | 旧 Exp01 总结；问题边界已被拆分进当前实验一（统计）与实验二（信息结构/预后作用） | 否 | 否（仅被待归档 Exp02 文档引用） | 移动 |
| 13 | `experiments/Exp01_临床字段效应与癌种差异/_调研附表.md` | Exp01-ext11 支撑 | 基于旧 bank/旧 rawdata_stats 的缺失率调研，支撑已归档的 ext11 旧计划 | 否 | 否 | 移动 |

### 2.2 Exp02_临床字段组合选择（3 个文件，整体移动）

| # | 原路径 | 归属旧实验 | 为什么不可用/重复/口径冲突 | 当前文档引用 | 代码引用 | 动作 |
|---|---|---|---|---|---|---|
| 14 | `experiments/Exp02_临床字段组合选择/Exp02-method01_字段搜索算法比较.md` | Exp02 方法支撑 | 搜索算法比较已不属当前研究问题；当前实验三只做冻结策略下的配置/搜索表现 | 否 | 否（`Test_series_spec` 引用的是已不存在的 `z_notes/experiments/...` 路径） | 移动 |
| 15 | `experiments/Exp02_临床字段组合选择/Exp02-method02_嵌套交叉验证.md` | Exp02 方法支撑 | 旧嵌套 CV 试点；当前实验三/四的嵌套选择与稳定性使用新流程 | 否 | 否 | 移动 |
| 16 | `experiments/Exp02_临床字段组合选择/Exp02_临床字段组合选择与论文方案对照.md` | Exp02 主报告 | 旧“搜索组合全面优于论文组合”结论未扣选择偏差，已被项目裁定文档否定 | 否 | 否 | 移动 |

### 2.3 Exp03_编码模型与模态背景对照（13 个文件，整体移动）

| # | 原路径 | 归属旧实验 | 为什么不可用/重复/口径冲突 | 当前文档引用 | 代码引用 | 动作 |
|---|---|---|---|---|---|---|
| 17 | `experiments/Exp03_编码模型与模态背景对照/Exp03-E_CONCH与OneHot编码对照.md` | Exp03-E | 旧编码对照；当前实验二附录 A/实验三使用训练侧折内 one-hot 与 R/V 新协议 | 否 | 否 | 移动 |
| 18 | `experiments/Exp03_编码模型与模态背景对照/Exp03-EM_编码与预测器交叉格子.md` | Exp03-EM | 旧 Test_5 的 E×M 交叉格子；当前实验三按新池/新编码重做，旧结果只能作历史 | 否 | 否 | 移动 |
| 19 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext01_字段组与模态背景.md` | Exp03-MM | 旧字段组在 P/G 背景上的增益；当前实验五要求共同队列与折外风险来源 | 否 | 否 | 移动 |
| 20 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext02_三模态补全与临床剩余作用.md` | Exp03-MM | 旧三模态补全（partial）；当前实验五使用统一共同患者集与临床 D/P 投影 | 否 | 否 | 移动 |
| 21 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext03_晚期融合对照_相加与交互.md` | Exp03-MM | 旧晚期融合对照；旧 bank/旧组文件，未按新临床分支适配 | 否 | 是（旧路径已失效） | 移动 |
| 22 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext04_缺失指示表征与模态吸收.md` | Exp03-MM | 旧二态缺失表征与模态吸收（partial）；与新三态 R 冲突 | 否 | 否 | 移动 |
| 23 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext05_注意力旁证.md` | Exp03-MM | 旧注意力权重旁证；旧模型实现与旧字段组 | 否 | 是（旧路径已失效） | 移动 |
| 24 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext06_多模态在临床基线之上的增量.md` | Exp03-MM | 旧多模态增量（5 癌种）；当前实验五要求嵌套推荐集与严格交叉拟合 | 否 | 是（`field_signal_14_*`） | 移动 |
| 25 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM-ext07_信息层与实现层拆解.md` | Exp03-MM | 旧信息层/实现层拆解（4a 交叉拟合）；当前实验五需按新口径复核后才可并入 | 否 | 是（`field_signal_15_*`） | 移动 |
| 26 | `experiments/Exp03_编码模型与模态背景对照/Exp03-M_MLP_SNN_Cox及多模态模型对照.md` | Exp03-M | 旧预测器对照；当前实验三模型比较基于新正式池与统一训练协议 | 否 | 否 | 移动 |
| 27 | `experiments/Exp03_编码模型与模态背景对照/Exp03-MM_临床字段在多模态生存预测中的作用.md` | Exp03-MM 主报告 | 旧多模态主报告（含 partial 结论）；当前实验五重新定义问题边界 | 否 | 否 | 移动 |
| 28 | `experiments/Exp03_编码模型与模态背景对照/Exp03-Q_C-index_IBS与AUC评价指标对照.md` | Exp03-Q | 旧指标对照；当前 Tests 使用统一 C/CI/NLL 口径，旧指标结论不作当前依据 | 否 | 否 | 移动 |
| 29 | `experiments/Exp03_编码模型与模态背景对照/Exp03_编码模型与模态背景对临床字段效果的影响.md` | Exp03 主报告 | 旧 Exp03 总结；问题已被当前实验三/五拆分并重做 | 否 | 否（仅被待归档 Exp04 文档引用） | 移动 |

### 2.4 Exp04_time（4 个文件，整体移动）

| # | 原路径 | 归属旧实验 | 为什么不可用/重复/口径冲突 | 当前文档引用 | 代码引用 | 动作 |
|---|---|---|---|---|---|---|
| 30 | `experiments/Exp04_time/Exp04-Time01_时间泄露来源审计.md` | Exp04-Time01 | 旧时间泄露来源审计；当前时间口径以 `z_notes/protocol1_landmark/` 协议层为准 | 否 | 否 | 移动 |
| 31 | `experiments/Exp04_time/Exp04-Time02_单字段时间处理对照.md` | Exp04-Time02 | 旧单字段时间处理对照；当前实验一/二/三使用协议层 landmark 规则 | 否 | 否 | 移动 |
| 32 | `experiments/Exp04_time/Exp04-Time03_字段组合时间处理对照.md` | Exp04-Time03 | 旧组合时间处理对照；当前实验三在冻结策略下统一处理 | 否 | 否 | 移动 |
| 33 | `experiments/Exp04_time/Exp04_时间口径与结果核验.md` | Exp04 主报告 | 旧时间口径总结；当前 Tests 与协议层已重新定义 | 否 | 否 | 移动 |

### 2.5 experiments/ 根目录旧笔记（2 个文件，移动）

| # | 原路径 | 归属旧实验 | 为什么不可用/重复/口径冲突 | 当前文档引用 | 代码引用 | 动作 |
|---|---|---|---|---|---|---|
| 34 | `experiments/临床字段生存预测研究交流笔记.md` | 旧 14 主集 OS 体系 | 文档自标“历史结果标记（2026-11-30）”；14 主集/统一 OS 数字与当前 OS/PFI 配置冲突 | 否 | 否 | 移动 |
| 35 | `experiments/项目裁定文档_2026-11-29.md` | 旧 14 主集 OS 体系 | 文档自标“历史裁定材料（2026-11-30）”；旧 OS 结果不得作为 PFI 结果，且含已确认的 ext08 错误结论 | 否 | 否 | 移动 |

---

## 3. 保留候选清单（不移动）

| 路径 | 类型 | 保留理由 | 当前文档引用 |
|---|---|---|---|
| `experiments/实验三_单字段画像_结果/`（整个目录，42 个文件） | 旧结果目录 | 当前 `实验一_字段与数据统计.md:44` 直接链接 `报告.md`；`实现交接` 明确“原目录保留，报告注明新归属”；且含 PNG/CSV 结果，属于不得移动的 results 性质内容 | 是 |
| `z_notes/Test_series_spec.md` | 旧 Test 系列执行规格 | `z_notes/protocol_sum.md` 明确评估口径“暂留在 spec §2，尚未迁入协议层——迁入前该条仍以 spec §2 为权威”；`experiment_list/runbook.md` 仍列为口径权威；多个现役脚本 docstring 引用为“唯一来源” | 是（经 protocol_sum/runbook） |
| `z_notes/Test_series_execution_log.md` | 旧执行日志 | `Test_series_spec.md` 要求所有执行 agent 必读；`naming_convention.md` 规定其只追加不改历史；移动会使该阅读链断裂 | 是（经 spec/naming_convention） |
| `z_notes/experiment_list/runbook.md` | 当前执行手册 | 任务明确保护“当前 runbook 中仍被引用的部分”；runbook 顶部仍引用 spec、arm_registry、naming_convention、time_axis | 是（自身） |
| `z_notes/experiment_list/arm_registry.md` | 臂语义唯一来源 | 被 `scripts/Test_3_arms.py`、`Test_3_compare.py`、`Test_5_common.py`、`results_display/scripts/Test_2b_delta_report.py`、`Test_4_four_tiers.py` 引用为“唯一来源” | 是（代码） |
| `z_notes/experiment_list/naming_convention.md` | 命名公约 | 被 `src/common/paths.py` 与多个 results_display 脚本引用为命名公约 | 是（代码） |
| `z_notes/experiment_list/data_dependencies.md` | 外部数据依赖表 | 旧链路 P/G/C 数据依赖仍为运行前提；未与当前 Tests 文档冲突，非“完全不可用” | 否（但属运行前提） |
| `z_notes/字段问题.md` | 字段问题清单（2026-11-24） | 属于字段层面的研究线索（days_to_birth 量级、分期版本、缺失信号、TNM、肝炎、编码冗余等），当前实验二仍可参考；未与 Tests 文档重复或冲突，非“完全不可用” | 否 |
| `z_notes/protocol_sum.md`、`z_notes/protocol0_cohort_selection/`、`z_notes/protocol1_landmark/`、`z_notes/protocol2_field_processing/` | 协议层 | 任务明确禁止移动协议层规则；`field_filter.md` 为当前字段准入权威 | 是 |
| `z_notes/a_manual/`、`z_notes/tcga_pipeline/`、`z_notes/ext_datasets/`、`z_notes/temp/`、`z_notes/backup/` | 其他 | 不属于旧实验笔记/文档：分别为实现说明、管线地图、数据调研、临时材料、备份数据；`tcga_pipeline.md` 与 `temp/OS_PFI…` 仍被代码引用 | 部分（代码） |

**保留候选结论：** `z_notes` 下没有“完全不能用于当前 Tests 体系、且未被协议层/runbook/代码引用”的旧实验笔记；本次 `z_notes` 移动数为 0。

---

## 4. 执行方式与路径映射

按旧目录整体 `mv`，保持归档根下的原相对结构：

```text
experiments/Exp01_临床字段效应与癌种差异/        → experiments/_archive_20261202/Exp01_临床字段效应与癌种差异/
experiments/Exp02_临床字段组合选择/              → experiments/_archive_20261202/Exp02_临床字段组合选择/
experiments/Exp03_编码模型与模态背景对照/        → experiments/_archive_20261202/Exp03_编码模型与模态背景对照/
experiments/Exp04_time/                          → experiments/_archive_20261202/Exp04_time/
experiments/临床字段生存预测研究交流笔记.md      → experiments/_archive_20261202/临床字段生存预测研究交流笔记.md
experiments/项目裁定文档_2026-11-29.md           → experiments/_archive_20261202/项目裁定文档_2026-11-29.md
```

**不移动：** `experiments/Tests/`、`experiments/实验三_单字段画像_结果/`。

**归档后链接影响：**

1. 旧 Exp 目录内部的相互链接（如 Exp01-ext10 ↔ Exp02-method02、Exp03 主报告 ↔ Exp04 主报告）在归档根下仍保持同级相对关系，可继续解析。
2. 旧文档中指向 `../../results/...`、`../../实验总索引.md` 等路径的链接会因归档后深度增加一级而失效；这是归档移动的预期结果，不改写原文。
3. 1.4 节列出的旧脚本 docstring 路径会指向旧位置；按任务要求不修改代码，登记于 manifest。

## 5. 后置产物

- `ARCHIVE_MANIFEST.json`：逐文件记录 `original_path`、`archived_path`、`reason`、`referenced_by_current_docs`，另附 `referenced_by_code`、`old_experiment`、`action`。
- 最终报告：移动数量、保留数量、被当前文档引用而未移动清单、归档目录树。
