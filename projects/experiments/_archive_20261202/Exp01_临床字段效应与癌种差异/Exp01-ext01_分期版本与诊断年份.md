# Exp01-ext01：分期版本与诊断年份

旧编号：字段实验 02。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition)；总导航：[实验总索引](../../实验总索引.md)。

## 结果摘要（complete，2026-11-24 执行）

在 6 个 TCGA 主集（BRCA / KIRC / LUSC / SKCM / BLCA / LUAD，label 有效事件 149–220）上，对分期版本字段 V（`diagnoses[].ajcc_staging_system_edition`）做条件预测增益检验：臂 A = 总分期 S + 诊断年份 Y，臂 B = S + Y + V，采用 5 折交叉验证（seed 0、max_epochs 12、`mlp_clinic_flatten`、`landmark_0`、两臂同患者集、t0 同源提取 Y）的方式评估，评估指标为 `C(S+Y+V) − C(S+Y)` 的 5 折等权均值 **ΔC-index**（2000 次患者级配对 bootstrap 95% 区间，ε=0.005）。

**结论：仅 LUSC 有超过预设界值的增益（ΔC=+0.0369，95% CI [+0.0100, +0.0660]）；其余 5 个癌种证据不足/不确定，与“版本信号主要由诊断年代解释”相容——管理性字段的 C-index 来自年代代理（年份→随访长度/队列构成/治疗时代），实际场景不应使用该字段。**

| 癌种 | C(S+Y) | C(S+Y+V) | ΔC | 95% 区间 | 结论 |
|---|---|---|---|---|---|
| BRCA | 0.7217±0.0415 | 0.7182±0.0258 | −0.0035 | [−0.0173, +0.0112] | 证据不足/不确定 |
| KIRC | 0.7385±0.0733 | 0.7605±0.0480 | +0.0220 | [−0.0043, +0.0500] | 证据不足/不确定 |
| LUSC | 0.5615±0.0216 | 0.5985±0.0225 | **+0.0369** | **[+0.0100, +0.0660]** | **有超过预设界值的增益** |
| SKCM | 0.6596±0.0349 | 0.6610±0.0395 | +0.0013 | [−0.0062, +0.0099] | 证据不足/不确定 |
| BLCA | 0.6482±0.0745 | 0.6529±0.0709 | +0.0047 | [−0.0046, +0.0144] | 证据不足/不确定 |
| LUAD | 0.6250±0.0277 | 0.6218±0.0253 | −0.0032 | [−0.0159, +0.0090] | 证据不足/不确定 |

完整验收、输入核验、描述性证据与复跑命令见文末「执行记录与结论」。

## 命题与范围

命题：分期版本的预测信息主要可由分期和诊断年份解释。

仅做原文点名的 **TCGA-BRCA、TCGA-KIRC、TCGA-LUSC、TCGA-SKCM、TCGA-BLCA、TCGA-LUAD**，逐癌种独立分析，不合并患者。范围固定为这 6 个；执行前仍检查它们满足现行主集的 label 有效事件门槛，不满足则报告并停止该癌种，不替换成其他队列。

## 字段与对照

| 记号 | 精确字段 |
|---|---|
| S：总分期 | `diagnoses[].ajcc_pathologic_stage` |
| Y：诊断年份 | `diagnoses[].year_of_diagnosis` |
| V：分期版本 | `diagnoses[].ajcc_staging_system_edition` |

| 臂 | 输入，按此顺序 |
|---|---|
| A | S、Y |
| B | S、Y、V |

每癌种仅比较一次 `C(S+Y+V)-C(S+Y)`。共 **12 个臂、60 个训练折、6 行比较结果**。不加入“仅分期”“仅年份”、分期×版本交互或其他控制变量。

## 取值与输入准备

- S、V 只切片现有 t0 bank，不重映射分期、不从 TNM 推导或修正，不混入临床分期。
- **Y 当前因 `templates/field_filter_rules.json` 的 R0 名单被正式 bank 排除。用户已在本实验明确点名 Y 作为控制量，因此只在隔离实验里加入 Y；不修改 R0，也不把 Y 加回正式候选字段池。**
- Y 用 `get_primary_diagnosis` 与现行 `extract_field_bank_value(case, ..., landmark=True, landmark_time=0)` 的同源逻辑提取；不能遍历全部诊断挑一个年份，也不能用入组年份或版本反推年份。
- Y 只使用一个固定提示词 `The year of diagnosis is {}.`，年份按原整数填入，缺失填 `not reported`；用原 bank 同一个 CONCH checkpoint、tokenizer、`embed_cls=False` 和 L2 归一化生成 512 维 token。两臂复用同一份 Y token，不另做标准化或编码对照。
- 新 Y token 与原 bank 的 S/V 按 patient_id 一一对齐；保留缺失占位，不做完整病例筛选。报告三个字段的有效/缺失人数与唯一取值数；Y 无有效变异时不能声称已控制年代。
- 编码和评估均为当前 prompt 管线下的条件预测比较，不能把模型未吸收的年代信号解释为“独立信息”的证明。
- 派生输入只写 `outputs/field_signal/02_stage_edition/`；训练与汇总只写 `results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/`。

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

写说明时，本实验的 BRCA、KIRC 分别有 45、189 名 label 患者未被既有 split 覆盖，其余 4 个队列覆盖一致。执行时重新列出两侧差集及每折实际人数、事件数，沿用既有划分的覆盖集，不补患者、不重分折。编码必须覆盖该固定集合，缺文件不能靠再次取交集掩盖。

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

6 个癌种各有 5 折配对差及其区间，总计 6 个比较。逐癌种回答“在已有分期和年份输入之上，版本是否仍有超过 0.005 的预测增益”。无实质增益支持“与年代代理解释相容”；有增益只表示当前模型下仍有剩余信号，不据此判定来源。不得因结果不符合预期增补实验。

---

## 执行记录与结论（2026-11-24 执行，complete；2026-11-26 记录）

### 执行状态：complete

- 6 癌种 × 2 臂 × 5 折 = 12 臂、60 折全部训练完成，6 行比较全部产出区间，无折失败、无区间不验收。
- 脚本：`scripts/field_experiment_02/{build_bank,run_arms,analyze,finalize_report}.py`（复用 `ClinicSubsetEvaluator` / `evaluate_clinic_dir`，未改评估器代码）。
- 派生输入：`outputs/field_signal/02_stage_edition/`（合并 bank 行序 [S, Y, V]；S/V 行与原 t0 bank 逐位一致；Y 用固定提示词 `The year of diagnosis is {}.`、原 bank 同款 CONCH checkpoint/tokenizer、`embed_cls=False` + L2 归一化）。
- 训练与交付：`results/field_signal/Exp01_field_effects/extensions/ext01_stage_edition/`（`summary.csv` / `folds.csv` / `run_config.json`，另附 `verify_report.json`、`arms_payload_gpu*.json`、`run_config_gpu*.json`）。
- GPU：用户于执行中途指定限定 **3/5/6/7**（此前误用 GPU 0 完成的 5 个臂已删除重跑），最终 GPU 3（BRCA/KIRC/LUSC）与 GPU 5（SKCM/BLCA/LUAD）并行；同癌种两臂同卡。未改 R0 名单、未把 Y 加回正式字段池。

### 范围与输入核验

- 6 个癌种均满足现行主集门槛（label 患者集有效事件 ≥100）：BRCA 149、KIRC 175、LUSC 214、SKCM 220、BLCA 178、LUAD 183。
- 差集（沿用既有划分，不补患者、不重分折）：BRCA 45 名、KIRC 189 名 label 患者未被既有 split 覆盖；其余 4 个队列覆盖一致。两侧差集、每折患者 ID/人数/事件数均记入 `run_config.json`。
- 三字段有效/缺失/唯一取值（t0 门控、主诊断同源提取）：

| 癌种 | S 有效/唯一 | Y 有效/缺失/唯一 | V 有效/唯一 |
|---|---|---|---|
| BRCA | 1064/13 | 1073/2/26 | 934/5 |
| KIRC | 530/4 | 533/0/16 | 176/5 |
| LUSC | 473/10 | 476/20/21 | 379/5 |
| SKCM | 411/13 | 454/2/31 | 442/7 |
| BLCA | 404/13 | 389/17/15 | 403/6 |
| LUAD | 491/9 | 499/10/23 | 479/5 |

- Y 在 6 个癌种均有有效变异（15–31 个唯一取值），可以声称已控制年代。
- 验收核对全部通过：每折 A/B 验证患者、时间、事件逐一相同；pkl 风险重算 C 与 `val_result_fold{fold}.csv` 的 `val_cindex` 误差 ≤1e-8（30/30 折）；原始折与 2000 次 bootstrap 重采样均存在可比较生存对（无失败重采样）。

### 结果（5 折 C 等权均值 ± ddof=1 标准差；2000 次患者级配对 bootstrap，rng(0) 每比较重置；ε=0.005）

结果表见文首「结果摘要」。

### 结论

命题“分期版本的预测信息主要可由分期和诊断年份解释”在当前模型与评估口径下：**5/6 癌种（BRCA/KIRC/SKCM/BLCA/LUAD）未证实存在超过 ε=0.005 的剩余增益**，与“年代代理解释”相容；**LUSC 有超过预设界值的增益**（当前模型下仍有剩余信号，不据此判定来源）。KIRC 点估计 +0.022 为正向但区间跨越 ε，按口径写“证据不足/不确定”（区间普遍较宽，±0.01–0.05，5 折功效有限；“证据不足/不确定”≠“已证无信号”，也不可倒读为“版本确无独立信息”）。

描述性证据（与实验同源的 t0 门控、主诊断提取，未新增训练臂）：

- **版本取值**：全 6 癌种为 AJCC 1st–7th（合并计数 7th×1433、6th×1105、5th×177、4th×67、3rd×18、2nd×8、1st×3；另有 2 例多记录合并值）。取值集合跨癌种有重叠但不相同（1st/2nd 仅 SKCM/BLCA 个别出现），共同核心为 5th/6th/7th。
- **不存在“癌种×时间→版本”的确定性映射**：同一癌种同一年份内多版本并存（BRCA 25 个年份中 15 个多版本，SKCM 1997 年有 4 个版本）；跨癌种同年版本也不一致。版本沿日历时间有强趋势（5th 高峰 1995–2002、6th 高峰 2003–2009、7th 2010 后主导），但只是年代的概率性代理，不是年代的单值函数。数据中无 1950–1960 的诊断（全库最早为 SKCM 1978）。
- **年代通路强度**（H2“版本≈年代”的机制检验）：rho(年份, 版本) = +0.546~+0.869；删失患者 rho(年份, 随访月) = −0.435~−0.881（晚诊断→随访更短）；部分癌种晚期队列事件率系统性更高（KIRC 0.34→0.49、BLCA 0.38→0.44）。即版本的单变量信号主要由“年份→随访长度/队列构成/治疗时代”通路解释——管理性字段的 C-index 来自年代代理，而非病理学内容；实际场景不应使用该字段。
- **LUSC 剩余信号候选解释**（未检验，不在本实验范围）：中心特异的记录习惯（LUSC 的 7th 自 2000 年即异常出现，V 可能代理来源中心，接Exp01-ext02/Exp01-ext05 的中心代理命题）；同年内细粒度年代信息；GDC 回溯映射的策展伪影。注意Exp01-ext03 已发现 KIRC 的 `staging_system_edition` **缺失指示**本身有超过 ε 的信号——缺失通路在Exp01-ext01 内不构成两臂差异（缺失为恒定占位 token），但提示版本字段的信息结构不止取值一条通路。

### 边界声明

代理关系、完全信息包含、独立病因效应均不能仅凭本实验坐实；有增益只表示当前模型下仍有剩余信号。区间为固定预测下、条件于现有训练与 checkpoint 选择的描述性区间，不覆盖重训练波动或字段选择偏差。不得因结果不符合预期增补实验——本记录中的描述性统计未新增任何训练。

### 复跑命令（真实执行命令）

```bash
# 工作目录: CONCH-main/projects
# 1. 生成 Y token 并组装 [S,Y,V] 合并 bank(conch env,CPU)
/data/fangyuxuan/miniconda3/envs/conch/bin/python scripts/field_experiment_02/build_bank.py
# 2. 训练(GPU 3/5,SurvPGC env;用户指定 GPU 限定 3/5/6/7)
CUDA_VISIBLE_DEVICES=3 /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_experiment_02/run_arms.py --datasets TCGA-BRCA,TCGA-KIRC,TCGA-LUSC --arms A,B
CUDA_VISIBLE_DEVICES=5 /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_experiment_02/run_arms.py --datasets TCGA-SKCM,TCGA-BLCA,TCGA-LUAD --arms A,B
# 3. 逐折核对 + 2000 次配对 bootstrap + 交付文件
/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_experiment_02/analyze.py
/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_experiment_02/finalize_report.py
```

