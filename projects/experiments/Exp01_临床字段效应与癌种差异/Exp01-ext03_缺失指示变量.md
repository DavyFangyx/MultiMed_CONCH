# Exp01-ext03：缺失指示变量

旧编号：字段实验 04。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp01_field_effects/extensions/ext03_missingness)；总导航：[实验总索引](../../实验总索引.md)。

## 结果摘要（2026-11-24 运行，complete）

在 TCGA_LIHC（33 字段）与 TCGA-KIRC（15 字段）上，对每个现有候选字段只用"是否缺失"的指示变量 M（M=1−t0 bank mask）检验预测信号：5 折、仅解析评分（不训练 MLP）、landmark_0、每折在训练集上固定方向 s_k、2000 次患者级 bootstrap（每字段 rng(0)）、ε=0.005，评估指标为验证集 `C(s_k·M)` 的 5 折等权均值。共 48 对 dataset/field、240 个验证折结果，全部可计算。

| 判定（ε=0.005） | 字段数 |
|---|---|
| 缺失有超过预设界值的预测信号 | **15** |
| 当前评估下未见实质缺失信号 | 16 |
| 不确定 | 17 |
| 训练与验证风险方向不一致 | 0 |

有缺失信号的 15 个字段（C 均值±标准差，95% 区间）：

| dataset | field | 缺失率 | 5 折 C | 95% 区间 |
|---|---|---|---|---|
| TCGA_LIHC | follow_ups[].molecular_tests[].laboratory_test | 0.134 | 0.6109 ± 0.0490 | [0.5711, 0.6520] |
| TCGA_LIHC | follow_ups[].molecular_tests[].test_value | 0.134 | 0.6109 ± 0.0490 | [0.5711, 0.6520] |
| TCGA_LIHC | follow_ups[].molecular_tests[].test_units | 0.136 | 0.6091 ± 0.0501 | [0.5690, 0.6509] |
| TCGA_LIHC | follow_ups[].molecular_tests[].blood_test_normal_range_lower | 0.153 | 0.5996 ± 0.0528 | [0.5577, 0.6418] |
| TCGA_LIHC | follow_ups[].molecular_tests[].blood_test_normal_range_upper | 0.153 | 0.5996 ± 0.0528 | [0.5577, 0.6418] |
| TCGA_LIHC | diagnoses[].child_pugh_classification | 0.347 | 0.5940 ± 0.0592 | [0.5471, 0.6439] |
| TCGA_LIHC | diagnoses[].ishak_fibrosis_score | 0.429 | 0.5871 ± 0.0745 | [0.5422, 0.6319] |
| TCGA_LIHC | diagnoses[].pathology_details[].vascular_invasion_present | 0.151 | 0.5724 ± 0.0160 | [0.5341, 0.6134] |
| TCGA_LIHC | diagnoses[].pathology_details[].vascular_invasion_type | 0.151 | 0.5724 ± 0.0160 | [0.5341, 0.6134] |
| TCGA_LIHC | follow_ups[].other_clinical_attributes[].risk_factors | 0.293 | 0.5670 ± 0.0377 | [0.5194, 0.6138] |
| TCGA_LIHC | demographic.country_of_residence_at_enrollment | 0.023 | 0.5318 ± 0.0494 | [0.5097, 0.5555] |
| TCGA-KIRC | diagnoses[].ajcc_staging_system_edition | 0.587 | 0.6033 ± 0.0680 | [0.5538, 0.6513] |
| TCGA-KIRC | demographic.ethnicity | 0.273 | 0.5532 ± 0.0395 | [0.5083, 0.5961] |
| TCGA-KIRC | follow_ups[].molecular_tests[].test_result | 0.128 | 0.5509 ± 0.0455 | [0.5263, 0.5745] |
| TCGA-KIRC | follow_ups[].molecular_tests[].laboratory_test | 0.122 | 0.5502 ± 0.0467 | [0.5259, 0.5741] |

其余 33 行（无信号/不确定）见 `summary.csv`；与单字段 MLP 的横向对照（原来的 C / 缺失指示 C / Δ）见同目录 `comparison_original_vs_missing.csv`。

关键输入核验：t0 bank 字段清单与现行准入清单一致（LIHC 33、KIRC 15）；mask 与源提取逐位核对全部一致（LIHC 11616 对、KIRC 5160 对患者×字段）；覆盖集 LIHC 352/372（20 名 label 患者未被 split 覆盖）、KIRC 344/533（189 名未覆盖），沿用覆盖集不补齐；61 折训练 M 为常数（方向不可识别，预设 +1）、78 折 s_k=−1、101 折验证 M 为常数（C 实际为 0.5），均按口径记录于 folds.csv。观察：KIRC 榜单头部的诊断字段（ajcc 分期/分级/T/M）缺失指示 C≈0.5，信号全在取值里；KIRC `ajcc_staging_system_edition`（缺失率 58.7%）与 LIHC 随访表分子检验字段族则相反，单字段信号几乎全部来自"填没填"。局限：只能称"缺失信号"，不能单凭本实验判定时间泄露或自动删字段；区间条件于固定划分与训练方向；指示变量 C 与取值 MLP 的 C 模型容量不同，Δ 为描述性对照。

## 命题与范围

命题：不看字段取值，只看该患者该字段是否缺失，能否区分生存风险。

**执行范围（2026-11-24 用户拍板：第 2 档）**：TCGA_LIHC（33 个字段）与 TCGA-KIRC（15 个字段）各自现有 t0 bank 的全部候选字段，共 48 对 dataset/field、240 个验证折结果。字段仅取各自现有 t0 bank 的字段清单（`outputs/{dataset}/field_bank/prompt/landmark_0/field_index.json`），已与现行准入清单（`rawdata_stats/{dataset}/landmark_0/kept_fields.json`）核对一致；不从原始 JSON 扩充字段。dataset/field 清单、源文件 SHA256 与 split 覆盖差集见 `results/field_signal/Exp01_field_effects/extensions/ext03_missingness/run_config.json`。

## 唯一分析及缺失定义

每个锁定的 dataset/field 只算两项主结果：**缺失率、仅用缺失指示变量的 5 折验证 C-index**。这是一个解析风险评分实验，不训练 MLP，不增加“值本身”“值＋指示变量”等模型。

- 对每个患者 i、字段 f，`M_if=1` 表示现行 t0 提取没有任何有效值，`M_if=0` 表示至少有一个有效值。
- 真值来源为原 t0 bank 中该字段的布尔 `mask`：`M=1-mask`。逐患者与 `src/discovery/field_bank.py::extract_field_bank_raw_values(..., landmark=True, landmark_time=0)` 的“返回有效值是否为空”交叉核对。
- 沿用 `src/common/missingness.py` 当前规则，不另建缺失词表，不根据提示词是否含某个单词猜缺失。现有规则将 `not applicable` 等归入无效值，本实验保持该定义，不增加结构性缺失拆分。
- 多条记录中只要有一条通过现有 t0 门控且取值有效，就按有效处理；不改时间门控，不用 t0 后值补缺失。
- 本实验测量的是 **t0 模型输入中的缺失状态**，包含原始缺失及 t0 门控后不可用；不另起 no_mask 或不同 landmark 的对照。

## 风险方向：只在训练折确定

对既有第 k 折：

1. 在训练患者上，以 `M` 当风险分数计算 `C_train(M)`。
2. 若 `C_train(M)<0.5`，取 `s_k=-1`；否则取 `s_k=+1`。同分固定为 +1。
3. 在该折验证患者上用 `risk=s_k*M` 算 C。只能由训练折决定方向，不能用验证结果取 `max(C,1-C)`。
4. 训练 M 为常数但存在可比较生存对时，训练 C 实际为 0.5，按预设取 +1，并记录“训练方向不可识别”。验证 M 为常数且有可比较对时，C 实际为 0.5；这与异常时伪填 0.5 不同。
5. 训练或验证没有可比较生存对时，该字段报告无法计算，不删掉该折后凑均值。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。

| 项目 | 固定值 |
|---|---|
| 协议 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；未能按已有用户指令解决的冲突须停止询问 |
| 终点 | 本地 `Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv` 的 OS；`survival_months` 为月，`event=1-censorship`，不改结局、不截断随访 |
| 时间 | 仅 `landmark_0`，沿用现有 t0 label、风险集和取值门控 |
| 患者 | 有效 label 与既有 split 的固定覆盖集，包含有值和缺失的患者，不取完整病例；编码须覆盖此集合，缺文件不能靠取交集掩盖 |
| 划分 | 原样使用 `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv`，5 折全算；不重生成、不重分层、不新增训练 seed |
| seed/epoch | 无神经网络训练，训练 seed 和 max_epochs 不适用；风险方向只按上节确定；bootstrap seed=0 |
| 指标 | `concordance_index_censored(event,time,risk,tied_tol=1e-8)[0]`，风险越大越危险；只报 val，不回退 test |
| 汇总 | 5 折验证 C 等权平均及样本标准差（ddof=1）；不跨折合并风险计算另一种 C |
| 缺失率 | 固定有效患者覆盖集中 `sum(M)/N`，分母包含有值和缺失患者，不能用全部原始 JSON 人数或只用有值患者 |
| 对照 | 无预测信息的固定参考 C=0.5；不另训练空模型 |
| 工作量 | 若锁定 dataset/field 对共 P 个，则恰有 P 组评分、5P 个验证折结果；不新增任何训练臂 |

现有 split 覆盖不足必须报告：写说明时 LIHC、KIRC 分别有 20、189 名 label 患者未被既有 split 覆盖（若范围包含 BRCA，其对应数为 45）。执行时核验并列出实际差集；保持划分原样，不补齐或重分。每折训练/验证 ID 必须互斥，5 个验证集互不重叠，患者 ID 唯一。

## 区间与判定

- 方向固定后，在每折验证集中按事件/删失分别有放回抽取原组人数，共 **2000 次患者级 bootstrap**，每个字段单独重置 `numpy.random.default_rng(0)`；先按 dataset、fold、事件状态、patient_id 排序。
- 每次按已固定的 s_k 重新计算各折 C 和 5 折等权均值；不重新根据验证结果选方向。取均值 C 分布的 2.5%、97.5% 分位数，`numpy.quantile(method="linear")`。
- 只描述固定划分和训练方向下的验证预测不确定性，不覆盖方向重估波动；逐字段区间不是全字段同时显著性保证。不用 5 折独立样本 t 检验。
- 与增量实验一致，操作性界值 `ε=0.005`：区间下界 >0.505，标为“缺失有超过预设界值的预测信号”；区间完整处于 [0.495,0.505]，标为“当前评估下未见实质缺失信号”；其余为“不确定”。若区间整体低于 0.495，报告训练与验证风险方向不一致，保留原分数，不在验证集翻转。
- 任一 bootstrap 重采样无可比较对时，报告具体原因，该字段区间不验收；不填 0.5、不删失败抽样或失败折。
- 即使 C 明显 >0.5，也只能称“缺失信号”，不能单凭这一结果判定时间泄露或自动删字段；本实验不修改准入规则、不更新正式排名。

## 实现与验收

1. 先 `rg` 扫描拟改路径的全部读写方并适配；只实现本实验必需入口。只读现有 mask、源病例、label、split，核对后直接在 CPU 评分，不重复 CONCH 编码。
2. 发现 ID 重复、病例/编码缺失、mask 与源提取不一致、时间非法或标签非法，逐项报告并修复核验代码或阻塞；不能补齐、截断、替换缺失定义或静默跳过字段。
3. 输出只写 `results/field_signal/Exp01_field_effects/extensions/ext03_missingness/`：`summary.csv` 每个锁定字段一行，包含 N、缺失数、缺失率、C 均值/标准差、95% 区间和判定；`folds.csv` 保存每折方向、人数、事件数和验证 C；`run_config.json` 保存完整范围、输入 SHA256、差集、参数和实际可复跑命令。患者 mask/风险可保留在实验目录供复算，不写回正式字段表。
4. 验收锁定 P 对、恰好 5P 个验证结果；源提取 mask 逐位相同；缺失率可从原始计数复算；每折 C 可从验证风险复算，误差 ≤1e-8。每个原定字段都有结果或明确失败原因，不能缩小范围后称完成。
5. 最终用 `complete / partial / blocked` 汇报，并附真实运行、验收命令原始输出。

