# Exp01-ext06：诊断编码冗余

旧编号：字段实验 09。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp01_field_effects/extensions/ext06_diagnosis_codes)；总导航：[实验总索引](../../实验总索引.md)。

## 问题： 9. ICD-10 / 形态学编码 / 主要诊断名 — 编码冗余（记录；噪声范围待确认）

同一个"诊断/亚型"信息的不同编码；预测力来自队列内部异质性，且各癌种含义不同：
- LUSC：ICD-10 和原发部位编码的其实都是肺叶位置；
ICD-10 / 形态学编码 / 主要诊断名 — 编码冗余
贪婪前 5 与单字段前 5 完全重合 → 怀疑"后几步的增益很可能落在噪声范围内"（即贪婪算法报告的那些增量本身是噪声）

'''
TCGA-LUSC（肺鳞癌）
1. 诊断.AJCC 病理总分期 0.580
2. 诊断.原发组织/器官 0.579
3. 诊断.ICD-10 编码 0.
4. 诊断.AJCC 病理 T 分期 0.560
5. 人口学.出生至索引天
TCGA-LUSC（单前5：总分期/原发组织/ICD-10/T/出生天数）
1. 总分期 → 2. +分期版本（单#8）→ 3. +原发组织（单#2）→ 4. +出生天数（单#5）→ 5. +性别（不在前5）
'''

- LAML：形态学区分 AML 亚型（如 APL 预后好）。
LAML 贪婪前 5 与单字段前 5 完全重合，正是因为这些字段本质相同——后几步的"增益"很可能落在噪声范围内。
'''
TCGA-LAML（急性髓系白血病）
1. 诊断.主要诊断名称 0.583
2. 诊断.形态学编码 0.569
3. 随访.分子检测.变异
4. 诊断.ICD-10 编码 0.567
5. 随访.分子检测.检测

TCGA-LAML（单前5：主要诊断/形态学/变异类型/ICD-10/检测值）
1. 主要诊断 → 2. +ICD-10（单#4）→ 3. +CALGB危险分组（不在前5）→ 4. +变异类型（单#3）→ 5. +形态学（单#2）
'''

## 结果摘要（2026-11-24 运行，complete）

在 TCGA-LUSC 与 TCGA-LAML 数据集上，检验在各自诊断编码族内最强单字段 F* 之上加入其余既有诊断编码后是否有额外预测信号：5 折配对、`mlp_clinic_flatten`、landmark_0、2000 次患者级配对 bootstrap（每比较单独 rng(0)）、ε=0.005，评估指标为 ΔC = C(全族) − C(F*)。（2026-11-26 仓库重组后产物在新结果路径逐字节一致。）

臂定义：LUSC A=[`tissue_or_organ_of_origin`(F*)]，B=[F*, `icd_10_code`]；LAML A=[`primary_diagnosis`(F*)]，B=[F*, `icd_10_code`, `morphology`（字典序）]。

| 癌种 | 臂 | 5 折 C 均值±标准差 | 逐折验证 C |
|---|---|---|---|
| TCGA-LUSC | A = F* | 0.5758 ± 0.0259 | 0.5779 / 0.6008 / 0.5899 / 0.5779 / 0.5327 |
| TCGA-LUSC | B = F*、icd_10_code | 0.5718 ± 0.0227 | 0.5774 / 0.5774 / 0.5913 / 0.5806 / 0.5325 |
| TCGA-LAML | A = F* | 0.5709 ± 0.0632 | 0.6151 / 0.6212 / 0.4966 / 0.5073 / 0.6146 |
| TCGA-LAML | B = F*、icd_10_code、morphology | 0.5857 ± 0.0509 | 0.6301 / 0.6161 / 0.5529 / 0.5121 / 0.6171 |

| 癌种 | ΔC = mean(d_0,…,d_4) | 2000 次配对 bootstrap 95% 区间 | 判定（ε=0.005） |
|---|---|---|---|
| TCGA-LUSC | **-0.0040**（逐折配对差:-0.0004 / -0.0234 / +0.0014 / +0.0027 / -0.0002） | **[-0.0142, +0.0039]** | 证据不足/不确定 |
| TCGA-LAML | **+0.0147**（+0.0151 / -0.0051 / +0.0563 / +0.0049 / +0.0025） | **[-0.0229, +0.0526]** | 证据不足/不确定（点估计超 ε，但区间宽且跨 0） |

关键输入核验：F* 由同口径单变量源表确定（LUSC tissue_or_organ_of_origin 0.5787085、LAML primary_diagnosis 0.5828899，均 status=ok、5 折）；LUSC 两字段各 476/496 有效（19 名共同缺失、各 1 名单独缺失），LAML 三字段 173/173 全有效；两臂同一批患者，split 完整覆盖 label 患者（LUSC 496 人/214 事件、LAML 173 人/108 事件）；本实验 A 臂与源表个别折有 checkpoint 选择级微小浮点分歧（输入切片逐位一致），不影响臂内配对口径。局限：总增益不能拆给单个加入字段；LAML 前 5 涉及的 `molecular_tests` 字段未纳入，不声称验证了“前 5 全部互相冗余”；F* 由既有验证结果选出，区间不消除选择偏差；不能据此坐实语义冗余或独立病因效应。

## 命题与范围

**严格只做 TCGA-LUSC、TCGA-LAML。** 命题：在指定诊断族内最强的单字段之上，加入其余指定编码后，增益是否落在预设的小幅度范围内。两癌种分别分析，不扩大到其他队列。

## 候选字段与对照

候选名单锁死，不按全库搜索结果扩展：

| 癌种 | 本实验唯一诊断族 |
|---|---|
| TCGA-LUSC | `diagnoses[].tissue_or_organ_of_origin`、`diagnoses[].icd_10_code` |
| TCGA-LAML | `diagnoses[].primary_diagnosis`、`diagnoses[].morphology`、`diagnoses[].icd_10_code` |

族内最强字段 F* 由已有同口径 `results/single_lm0/univariate/prompt/landmark_0/{dataset}/mlp_clinic_flatten/field_cindex.csv` 的 `status=ok`、5 折 `c_index_mean` 确定。只在上表候选内选，不从全部字段选。

写说明时 LUSC 的 F* 是 `tissue_or_organ_of_origin`（0.578709），LAML 的 F* 是 `primary_diagnosis`（0.582890）。执行前核对源表与参数指纹；源表缺失、字段不全、折数不足或同口径核验失败时报告阻塞，不改用展示排名或重新搜索。若源表已有合法更新导致 F* 改变，记录新源表指纹及选择依据；同分按完整 field_path 字典序取第一个，确定后不再根据本实验结果换基线。

| 癌种 | A 臂 | B 臂，按此顺序 |
|---|---|---|
| LUSC | F* | F*、其余 1 个字段 |
| LAML | F* | F*、其余 2 个字段（按完整 field_path 字典序） |

每癌种只做 `C(全族)-C(F*)` 这一个比较，其余字段整体加入。合计 **4 个臂、20 个训练折、2 行比较结果**。不追加逐个加字段、全排列、诱饵字段或新贪婪搜索。

## 取值与输入准备

- 全部字段只切片各自现有 t0 prompt bank，保留既有模板、编码、取值和缺失处理；不按 ICD 规则重编码，不把不同诊断词手工合并。
- 两臂使用同一患者集合，不为多个诊断字段取完整病例。报告各字段有效/缺失人数以及输入顺序。
- LAML 现有前 5 还涉及 `follow_ups[].molecular_tests[].variant_type` 和 `test_value`，这两个不是本次锁定的诊断编码族，**不纳入**；也不新增 `fab_morphology_code`。本实验不能据此声称验证了“前 5 全部互相冗余”。
- 本实验只分析联合加入其余编码后的总增益，不能把结果拆成每个加入字段各自的增益。
- F* 曾利用现有验证结果选出，因此这是对已发现现象的探索性复核；区间不消除该选择偏差，不声称拥有独立测试集。
- 派生输入只写 `outputs/field_signal/09_diagnosis_codes/`；训练与汇总只写 `results/field_signal/Exp01_field_effects/extensions/ext06_diagnosis_codes/`。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。本实验只回答下述命题，不扩展癌种、字段、模型或时间点。

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；遇到未能按已有用户指令解决的冲突，停止并询问 |
| 生存终点 | 现有本地 OS label：`Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv`；`survival_months` 为月，`censorship=0` 为事件、1 为删失；不重建结局、不截断随访 |
| 时间口径 | 仅 `landmark_0`：沿用现有 t0 取值门控、风险集与 label 派生；不新增 365/730 或 no_mask 对照 |
| 患者 | 使用同一份有效 label 与既有 split 覆盖集；各臂保留同一批患者，不按字段是否有值删人 |
| 划分 | 原样读取 `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv`；5 折全跑，训练/验证 ID 不重叠，5 个验证集互不重叠；不重生成 split |
| 随机性 | 训练 `seed=0`；这是训练 seed，不是重新用 seed 0 划分；不新增多 seed 训练 |
| 编码 | 主线 `prompt`；现有字段从 `outputs/{dataset}/field_bank/prompt/landmark_0/` 按原字段顺序切片，保留原 CONCH 编码、模板、转换与缺失占位句 |
| 模型 | 仅 `mlp_clinic_flatten`，单临床模态；每 token 维度以 bank 为准，当前为 512；token 数随臂变化，其余结构相同 |
| 训练 | `max_epochs=12, batch_size=1, opt=radam, lr=0.0005, reg_type=L2, reg=0.001` |
| 损失与调度 | `bag_loss=nll_surv, n_classes=4, alpha_surv=0.5, lr_scheduler=cosine, warmup_epochs=1, weighted_sample=false`；分桶沿用现有实现，两臂一致 |
| checkpoint | `save_best_from_epoch=10`，按现有代码在零基 epoch 10、11，即第 11、12 轮中取验证 C 最大者；同分沿用现有最后一次更新规则 |
| 主指标 | `sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]`；风险越大表示越危险 |
| 汇总 | `prefer_val=True`；必须实际存在 5 个验证折结果，不准回退 test；报告 5 折 C 的等权算术均值及样本标准差（ddof=1），不合并跨折风险分数计算另一个 C |
| 对照量 | 每折 `d_k=C_B,k-C_A,k`；`ΔC=mean(d_0,...,d_4)`，不是两个无配对结果的比较 |
| 运行 | `wandb_mode=disabled`；使用现有 conch/SurvPGC 环境；如用 GPU，只在 0–3 中选择空闲资源，不抢占或终止他人的任务 |

写说明时 LUSC、LAML 的既有 split 均完整覆盖对应 label 患者。执行时仍须核验两侧差集及每折实际人数、事件数；如有变化必须报告，不补患者、不重分折。编码必须覆盖固定集合，缺文件不能靠再次取交集掩盖。

## 区间与结论口径

- 不增加训练次数。对选定 checkpoint 的验证患者预测做 **2000 次患者级配对 bootstrap**，每个比较单独重置 `numpy.random.default_rng(0)`，按 dataset、fold、事件状态和 patient_id 排序后采样。
- 每折内分别对事件患者、删失患者有放回抽取原组人数；同一患者的时间、事件与 A/B 风险一起抽取。每次重新算 5 折 C 和其等权平均差，再取 ΔC 分布的 2.5%、97.5% 分位数，`numpy.quantile(method="linear")`。
- 这是固定预测下、条件于现有训练和 checkpoint 选择的描述性区间，不覆盖重训练波动或字段选择偏差；不能把 5 折当作 5 个独立样本作显著性检验。bootstrap 不重训、不制造训练患者或结局。
- 预先固定“实质增益”界值 `ε=0.005`，沿用现有 greedy 的增益阈值，仅作为本次操作性标准：区间完整落在 `[-ε, ε]` 内，写“当前评估下未见实质增益”；下界大于 ε，写“有超过预设界值的增益”；上界小于 -ε，报告“性能下降”；其余写“证据不足/不确定”。
- 点估计接近 0、或区间跨 0，都不能单独判定等效。代理关系、完全信息包含、独立病因效应均不能仅凭这个实验坐实。
- 任一原始折或 bootstrap 重采样无可比较生存对，报告具体原因，该比较的区间不验收；不能填 0.5、删掉失败折、只保留有效重采样或改用别的判据。

## 实现与验收约束

1. 先用 `rg` 扫描拟改路径的全部读写方，列出并逐个适配；遵守仓库删除确认规则。优先复用 `src/greedy/clinic_evaluator.py::ClinicSubsetEvaluator` 和 `src/greedy/clinic.py::evaluate_clinic_dir`，显式传上述参数及隔离结果根；不得覆盖现有 bank、label、split、正式结果。
2. 运行前记录：确切字段顺序、输入文件与 SHA256、模型参数、环境、实际执行命令、每折患者 ID/人数/事件数。已有缓存仅在输入、字段顺序、参数、5 折和预测产物均匹配时复用；不匹配则在本实验目录重新跑。
3. 必须核对全部输入 ID 唯一、时间与风险有限、标签取值合法、原始取值与模型输入一致。每折 A/B 验证患者、时间、事件逐一相同；缺文件、长度/人数不符、重复 ID 均报告，不补齐、不截断、不伪造。
4. bootstrap 使用 `split_{fold}_results_val.pkl` 中所选 checkpoint 的患者风险；须覆盖该折全部验证患者。逐折重算 C 与 `val_result_fold{fold}.csv` 的 `val_cindex` 误差不超过 `1e-8`。若现有产物不够，先修复本实验的预测导出；不能改读其他 epoch/test 预测冒充。
5. 最小交付：`summary.csv`（每个预定比较的两臂 C 均值/标准差、ΔC、95% 区间及结论）、`folds.csv`（逐折 C、配对差、人数和事件数）、`run_config.json`（上述输入指纹、参数、差集及可复跑命令）；原始预测/checkpoint/日志沿用评估器产物。实验用控制量不写回正式临床字段表。
6. 只实现完成本实验所必需的执行入口；不另建搜索框架、模型/编码比较或图表工程。最终汇报用 `complete / partial / blocked`，附真实运行及验收命令的原始输出；有失败则修代码或报告阻塞，不降低验收标准。

## 本实验完成条件

两个癌种各有一组 5 折配对结果。无实质增益仅支持“本癌种这组指定编码，在最强单字段之上未见实质额外预测信息”，不证明语义完全相同。有增益则如实保留；区间过宽则不能判定增益落在噪声范围内。

