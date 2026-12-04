# Exp01-ext02：参考范围与来源中心

旧编号：字段实验 03。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp01_field_effects/extensions/ext02_reference_range)；总导航：[实验总索引](../../实验总索引.md)。

## 结果摘要（2026-11-24 运行，complete）

在 TCGA-LIHC 数据集上，控制 TSS 来源中心输入（Z token，TCGA 条码第二段两字符代码）后，检验血检参考范围下限字段（F=`follow_ups[].molecular_tests[].blood_test_normal_range_lower`）是否仍有预测信号：5 折配对、`mlp_clinic_flatten`、landmark_0、2000 次患者级配对 bootstrap、ε=0.005，评估指标为 ΔC = C(Z+F) − C(Z)。

| 臂 | 5 折 C 均值±标准差 | 逐折验证 C |
|---|---|---|
| A = Z | 0.5876 ± 0.0909 | 0.5522 / 0.6393 / 0.5311 / 0.4956 / 0.7197 |
| B = Z、F | 0.6090 ± 0.1034 | 0.5662 / 0.6540 / 0.5096 / 0.5474 / 0.7678 |

| 指标 | 值 |
|---|---|
| ΔC = mean(d_0,…,d_4) | **+0.0214**（逐折配对差:+0.0140/+0.0148/−0.0215/+0.0518/+0.0482） |
| 2000 次配对 bootstrap 95% 区间 | **[−0.0210, +0.0696]**（0 次退化重采样） |
| 判定（ε=0.005） | **证据不足/不确定** → 区间跨 0 且跨 ε：既不能声称 F 在 TSS 之上有实质增益，也不能写成"已证明只是中心代理" |

关键输入核验：F 有效 317/缺失 55（1803 个 t0 槽位全部 record_hi≤0，来自 6 种检验项目：AFP 283 / 凝血酶原时间 299 / 血小板 309 / 肌酐 304 / 总胆红素 306 / 白蛋白 302，单位 mg/dL·Seconds·ng/mL·无）；槽位复算值与 bank prompts.csv 372/372 一致；Z 为 37 个 TSS 代码（有变异，不合并小中心）；352 名患者被既有 5 折划分覆盖（20 名 label 患者未被覆盖，沿用覆盖集）；每折 70–71 验证患者、25 事件、884–1149 可比对；逐折重算 C 与 `val_result_fold{fold}.csv` 误差 ≤1e-8。局限：不能据此确定代理关系、完全信息包含或独立病因效应；区间条件于固定训练与 checkpoint 选择；CONCH 对中心代码的表示及模型拟合能力也是结论的限制。

补充对照（2026-11-26，非本实验正式比较，产物 `supplement_chol_univariate/`）：该字段在原始数据中仅存在于 LIHC/CHOL/MESO/MMRF（MMRF 全为空值；MESO 因 t0 全缺失被过滤出 t0 bank），故 t0 bank 仅 LIHC 与 CHOL 携带。TCGA-CHOL 同口径单变量（48 人）：C=0.479±0.161，2000 次 bootstrap 95% CI [0.312, 0.635] 覆盖 0.5 → 无信号（46 名有效患者 29 种取值串，近一人一串，无可泛化分组）。机制证据：LIHC 123/125、CHOL 29/29 个取值串唯一对应单一中心（实验室面板签名），即 F 的信息 ≈ 中心身份 + 中心内实验室面板结构 + 缺失模式（缺失指示信号见 Exp01-ext03）。

## 命题与范围

仅做 **TCGA_LIHC**。命题：现有参考范围下限字段的预测信息主要与来源中心重叠。原记录约 0.621 对应的字段是本实验唯一待测量，不增加参考范围上限或其他血检字段。

## 字段与对照

| 记号 | 精确来源 |
|---|---|
| Z：来源中心 | 已有 patient_id/submitter_id 的 TCGA 条码第二段，保留原始两字符 TSS 代码 |
| F：参考范围下限 | `follow_ups[].molecular_tests[].blood_test_normal_range_lower` |

| 臂 | 输入，按此顺序 |
|---|---|
| A | Z |
| B | Z、F |

仅计算 `C(Z+F)-C(Z)`。共 **2 个臂、10 个训练折、1 行比较结果**。

## 取值与输入准备

- F 只切片现有 t0 bank，完整保留其取值聚合、模板、转换与缺失占位；先记录该 token 实际来自哪些检验项目、单位、槽位，不重筛检验项目、不统一单位、不选“最有效”的检验值。
- TSS 称为“组织来源中心代理”，不直接当作实际执行血检的实验室。代码不能转为有大小关系的数字；无法解析的 patient_id 是数据问题，列出后停止，不猜中心。
- Z 用唯一固定提示词 `The tissue source site code is {}.`，填原始代码；用原 bank 同一个 CONCH checkpoint、tokenizer、`embed_cls=False` 和 L2 归一化得到 512 维 token。每个代码的 token 固定，两臂共享，不学习中心词表或合并小中心。
- 只在隔离实验输入中加入 Z，按 patient_id 对齐 F，不修改全局 R1 或正式字段表。保持原 patient 集，不按 F 缺失与否删人。
- 报告每中心的患者数、事件数及 F 有效/缺失数，只作输入与样本核验，不启动中心分层模型。若 Z 没有变异，不能声称已检验中心代理命题。
- 派生输入只写 `outputs/field_signal/03_reference_range/`；训练与汇总只写 `results/field_signal/Exp01_field_effects/extensions/ext02_reference_range/`。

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

写说明时 LIHC 有 20 名 label 患者未被既有 split 覆盖。执行时重新列出两侧差集及每折实际人数、事件数，沿用既有划分的覆盖集，不补患者、不重分折。编码必须覆盖该固定集合，缺文件不能靠再次取交集掩盖。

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

交付唯一一个 5 折配对比较。无实质增益仅支持“当前输入和模型下，参考范围下限没有提供超出 TSS 的可见增益”；不能写成“证明只是实验室伪影”。有增益则报告中心控制后仍有预测信息，不自动将其解释成生物学信号。CONCH 对中心代码的表示及模型拟合能力也是结论的限制。

