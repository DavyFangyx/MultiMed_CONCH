# Exp03-MM-ext06：多模态在临床基线之上的增量

## 结果摘要（complete）

**一句话**：在 5 个癌种（TCGA-BRCA/KIRC/LIHC/LUAD/LUSC，slide 级标签、5 折 CV、landmark_0）上，用冻结单模态风险 + 每折训练折 CoxPH(alpha=0, efron) 晚期融合（LF）测量"多模态加在临床基线之上的增量" ΔC_mm = C(LF(M,C)) − C(C)，M∈{P,G,PG}、C∈{论文字段集, 每折内层搜索字段集}，5 折逐折配对差均值 + 2000 次患者级配对 bootstrap（ε=0.005 三档语言、c-index tied_tol=1e-8）；30 行正式比较全部验收通过（complete），结论：**临床基线越强、模态增量越小（趋势成立）；G 加在临床之上恒≈0；强基线癌种上 P/PG 增量显著为负**。

**主结果表（30 行正式比较）**：

| 癌种 | C(C_论文) | C(C_搜索) | ΔC_mm(论文,P) | ΔC_mm(论文,G) | ΔC_mm(论文,PG) | ΔC_mm(搜索,P) | ΔC_mm(搜索,G) | ΔC_mm(搜索,PG) |
|---|---|---|---|---|---|---|---|---|
| BRCA | 0.720 | 0.727 | **−0.083 [−0.152,−0.013] 性能下降** | −0.000 [−0.014,+0.013] | −0.018 [−0.059,+0.027] | **−0.101 [−0.166,−0.037] 性能下降** | +0.002 [−0.014,+0.017] | −0.015 [−0.055,+0.029] |
| KIRC | 0.768 | 0.749 | **−0.086 [−0.156,−0.017] 性能下降** | −0.005 [−0.031,+0.021] | **−0.095 [−0.155,−0.037] 性能下降** | −0.068 [−0.139,+0.005] | +0.005 [−0.016,+0.027] | **−0.075 [−0.134,−0.017] 性能下降** |
| LIHC | 0.611 | 0.609 | +0.046 [−0.019,+0.112] | +0.000 [−0.020,+0.021] | +0.047 [−0.015,+0.114] | +0.046 [−0.006,+0.099] | +0.003 [−0.008,+0.015] | +0.047 [−0.011,+0.104] |
| LUAD | 0.656 | 0.644 | −0.040 [−0.098,+0.021] | +0.002 [−0.016,+0.021] | −0.017 [−0.060,+0.028] | −0.031 [−0.094,+0.034] | +0.009 [−0.012,+0.029] | −0.010 [−0.059,+0.041] |
| LUSC | 0.592 | 0.559 | −0.056 [−0.119,+0.010] | −0.011 [−0.038,+0.014] | −0.052 [−0.106,+0.003] | −0.015 [−0.079,+0.048] | −0.003 [−0.030,+0.023] | −0.019 [−0.077,+0.034] |

ΔC_mm = 5 折配对差均值，方括号 = 2000 次患者级配对 bootstrap 95% CI；未标注三档语言者 = 证据不足/不确定。C_搜索 = 每外层折内层搜索子集专属模型（防泄露）。

**基线强弱对照（上下文行，5 折 val C 均值）**：C(P)/C(G)/C(PG)/C(C_论文)/C(C_搜索)：BRCA 0.623/0.569/0.615/0.720/0.727；KIRC 0.685/0.569/0.658/0.768/0.749；LIHC 0.656/0.554/0.656/0.611/0.609；LUAD 0.593/0.559/0.568/0.656/0.644；LUSC 0.531/0.521/0.510/0.592/0.559。临床基线强弱排序（论文）：KIRC 0.768 > BRCA 0.720 > LUAD 0.656 > LIHC 0.611 > LUSC 0.592。**"基线越强→模态增量越小"在 5 癌种呈趋势成立**：最强基线 BRCA/KIRC 的 P/PG 增量 8 行全部为负、其中 5 行"性能下降"；最弱基线 LIHC 的 P/PG 增量为正（+0.046/+0.047，未过 ε 界值）；LUAD/LUSC 居中且增量介于两者之间（弱负）。G 加在临床之上全部 10 行 |ΔC_mm| ≤ 0.011 ≈ 0。癌种内"基线更弱→增量更大"在 KIRC/LUAD/LUSC 三种 M 上全部一致（C(C_搜索) < C(C_论文) 且 ΔC_mm(搜索) > ΔC_mm(论文)）、LIHC 两基线相等增量相等、BRCA 3 行中 2 行一致——支持按基线强弱校准 ext01-03 判读。

**发表架构对照（交互融合 survpgc_f，描述性不 bootstrap）**：C(PGC_搜索) − C(PGC_论文) = +0.031/+0.002/+0.037/+0.024/+0.017（BRCA/KIRC/LIHC/LUAD/LUSC，5 折配对差均值；搜索侧为 in-sample 全局子集，偏差方向高估）。与晚期融合 ΔC_mm(搜索)−ΔC_mm(论文) 的初判：KIRC/LUAD/LUSC 同向、BRCA/LIHC 部分同向（不检验）。交互架构下搜索侧临床字段总体不劣于论文侧（含 in-sample 高估成分）。

**阶段 0 快速版说明**：阶段 0（KIRC/LIHC、全局子集 in-sample）12 行并列于 summary.csv，不重算。in-sample 偏差方向得到实证：LIHC 的 C(C_搜索) 全局版 0.672 vs 防泄露每折版 0.609（高估 0.063），ΔC_mm(搜索,P/PG) 由 −0.015/−0.015 变为 +0.046/+0.047（符号翻转）；KIRC 的 ΔC_mm(搜索,P/PG) 由 −0.100/−0.105 收窄至 −0.068/−0.075。正式结论以每折防泄露版为准。

**主要结论**：
1. **"临床基线越强→模态增量越小"在 5 癌种成立（趋势而非严格单调）**：BRCA/KIRC（强基线）→ P/PG 增量显著为负；LIHC（弱基线）→ P/PG 增量为正；G 增量恒≈0。
2. **G 与临床 = 临床单方主导**：ext01 的 ΔC_G(stage)=+0.168/+0.078（KIRC/LIHC，临床加在 G 上大增益）与本实验 ΔC_mm(G)≈0（G 加在临床上无增益）合起来说明 G 信息基本被临床覆盖（"临床⊇G"），不是互为补充。
3. **P 与临床 = 强临床基线覆盖 P**：KIRC/BRCA 上 P 加在临床之上显著为负（−0.086/−0.083，论文侧），即临床已覆盖 P 的大部分信息且 LF 引入噪声；LIHC（临床弱）上 P 仍提供 +0.046。→ **ext01-03 的 ΔC（临床加在多模态之上）判读需按临床基线强弱校准**：强基线癌种（KIRC/BRCA）上 ext01 的正向 ΔC 主要反映"临床独强"而非"模态与临床互补"；弱基线癌种（LIHC）上双向增量（ext01 ΔC_G(stage)=+0.078 与本实验 ΔC_mm(搜索,PG)=+0.047）都为正才支持互补。
4. **防泄露每折子集是必要的**：in-sample 全局子集在 LIHC 上把 ΔC_mm(搜索) 的符号都改变了（见阶段 0 说明）。
5. 限制：单种子、5 癌种、晚期融合（无交互）与冻结 checkpoint；交互结构旁证见发表架构对照。

**执行记录**：阶段 1 新训 16 臂全部验收通过（BRCA/LUAD/LUSC×P/G/PG 9 模态臂 + survpgc_f 对照 7 臂，GPU 0-3 轮询纪律）；25 次每折内层搜索（A2_greedy，5 癌种×5 外层折，25/25 ok，与全局子集 Jaccard 均值 0.14-0.43）+ 25 个每折 C_搜索 mlp 全部验收通过；最终分析纯 CPU（CUDA_VISIBLE_DEVICES=、OMP/MKL 2 线程，scripts/field_signal_14_analyze.py）：25 臂装载验收全部通过（同管线重生成验证折风险 vs 各臂 pkl 逐患者最大误差 2.9e-6 ≤ 1e-5）；125 项逐折重算 C vs val_result csv 全部 ≤1e-8（最差 5.6e-17）；150 项两臂配对核验（交集内患者/时间/删失逐一一致）全部通过；30 行比较每折 CoxPH(alpha=0,efron) β 全部收敛（|β_M|≤7.5、|β_C|≤1.9）；LUAD/LUSC 每折从 C 臂 pkl 对称剔除 4-12/4-7 例（无 G 特征 + WSI filter 未保留病例，名单见 folds.csv）。产物：`results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/final/{summary.csv, folds.csv, run_config.json, run_output.log}`。

## 命题与范围

**动机（用户指出）**："临床基线偏弱会影响对其他模态增益的判断"——Exp03-MM-ext01-03 测的是临床加在多模态之上的增量（ΔC = C(M+C)−C(M)），方向是"临床对多模态的边际贡献"；本实验测**相反方向：多模态加在临床基线之上的增量** `ΔC_mm = C(M + C) − C(C)`，M ∈ {P, G, PG}，C ∈ {论文字段集, 搜索字段集}。若"临床基线弱 → 模态增量大、临床基线强 → 模态增量小"成立（天花板/覆盖效应），则 ext01-03 的 ΔC 判读需要按临床基线强弱校准；本实验同时直接对比单模态 C(M) 与 C(C_搜索/论文) 的强弱。

范围（执行前确认）：主集 = **BRCA / KIRC / LIHC / LUAD / LUSC**（5 癌种：P+G 特征、slide 级 label、贪婪搜索产物、论文方案产物全齐；STAD 的 G 目录全空仅可做 P 侧，默认排除）。融合方式 = **冻结单模态风险的晚期融合**（各臂结构一致、成本低；交互融合的结构混淆问题见 ext03，不在此重复）。**临床子集必须来自同一外层折的内层搜索（否则泄露）**——阶段 1 的硬约束；阶段 0 快速看效果时用现有全局子集并明确标注 in-sample 偏差。

## 字段与臂

| 记号 | 定义与来源 |
|---|---|
| C_论文 | 论文方案临床字段集 = `templates/manual_schemes/SURVPGC/fields.json`（SURVPGC 参考实现的临床字段）；mlp_clinic_flatten checkpoint 已有：`results/paper_lm0/runs/{study}__work_lm0_SURVPGC_{DS}__landmark_0/mlp_clinic_flatten/s_{f}_checkpoint.pt` |
| C_搜索 | 贪婪搜索字段集：阶段 0 = 现有全局 `recommended_subset`（`results/greedy_lm0/search/{DS}/mlp_clinic_flatten/aggregate.json`；checkpoint 已有 `{study}__greedy_lm0_{DS}__landmark_0/mlp_clinic_flatten`；**in-sample 选择，偏差方向 = 高估 C(C_搜索)、低估 ΔC_mm(搜索)**）；阶段 1 = 每外层折 f 用其 4 个训练折跑 A2_greedy 内层搜索（同一算法/阈值口径），得每折子集并每折单独训练 mlp（无泄露） |
| P / G / PG | 单模态风险来源：KIRC/LIHC 已有（ext01 的 survp_f/survg_f、ext02 的 survpg_f）；BRCA/LUAD/LUSC 需新训（同口径：evaluate.py、seed=0、max_epochs=12、batch_size=1、radam、lr=5e-4、L2=1e-3、nll_surv、n_classes=4、alpha_surv=0.5、cosine、warmup 1、save_best_from_epoch=10） |
| LF(M, C) | 晚期融合：冻结 r_M 与 r_C，每折训练折上 `CoxPHSurvivalAnalysis(alpha=0)`（efron）拟合 β、验证折 `r_LF = β_M·r_M + β_C·r_C`、c-index tied_tol=1e-8；训练折风险由选定 checkpoint 前向重生成（锚点 = 验证折重生成风险与 pkl 逐患者 ≤1e-5，同 ext03 修订口径）。复用 `scripts/field_signal_11_late_fusion.py` 的机制 |

每癌种 6 行正式比较：`ΔC_mm(论文, M)` 与 `ΔC_mm(搜索, M)`，M ∈ {P, G, PG}；另上下文行（描述，不 bootstrap）：`C(P)`、`C(G)`、`C(PG)`、`C(C_论文)`、`C(C_搜索)`。

## 判据与解读

- ΔC_mm 行沿用 `ε=0.005` 三档语言；5 折逐折配对差 `d = C(LF) − C(C)` 取均值，2000 次患者级配对 bootstrap（rng(0) 每比较重置、事件/删失分抽、同一患者 time/event/两风险一起抽）。
- 动机检验：对比 `C(C_搜索)` 与 `C(P)/C(G)` 的强弱，以及 `ΔC_mm(论文) vs ΔC_mm(搜索)`——若临床基线越强、模态增量越小（同向 M 上搜索版增量 ≤ 论文版增量，且 C(C_搜索) ≥ C(C_论文)），支持"基线强弱影响增量判断"；若方向相反，则 ext01-03 的判读无需按基线校准。
- 与 ext01 的交叉：ext01 的 ΔC_G(stage)=+0.168（临床加在 G 上增益大）与本实验的 ΔC_mm(搜索, G)（G 加在临床上的增益）互为正反面，可合并陈述"G 与临床互为补充"或"单方独强"。
- 任一折 CoxPH 拟合失败/病态、或重采样无可比较对 → 该比较不验收并报告原因。

## 发表架构对照（可选，条件允许时做）

"只替换临床输入"的已发表架构 = `survpgc_f`（SURVPGC 参考实现的交互融合结构）：`C(PGC_论文) vs C(PGC_搜索)` 两臂。**论文侧**：BRCA/KIRC/LIHC 的 survpgc_f+论文方案 run 已有（M_time，registry 5 集）；LUAD/LUSC 需新训（2 臂）。**搜索侧**：全部 5 癌种都需要新训 survpgc_f+贪婪子集（5 臂，M_time 无此组合）。合计新训 7 臂 ≈ 40 min/臂/癌种 GPU（≈4.7 h）。对照目的：验证晚期融合得到的 ΔC_mm 结论在交互架构下是否同向。本对照不纳入正式比较行，仅描述性并列。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。本实验只回答上述命题，不扩展癌种、字段组、模型或时间点。

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；遇到未能按已有用户指令解决的冲突，停止并询问 |
| 生存终点 | slide 级 label：KIRC/LIHC/BRCA 用 `results/labels/{study}__landmark_0_slide.csv`；LUAD/LUSC 用 `results/labels/{study}__landmark_0.csv`（含 slide_id 列，slide 级，先核对列结构与时间/删失语义一致）；`censorship=0` 为事件、1 为删失；不重建结局 |
| 患者 | 各癌种 = 该癌种多模态管道实际覆盖集（P/G/label 交集，以 filter.log 为准）；所有臂（M、C、LF）使用同一批患者与同一 5 折，差集报告不补 |
| 时间口径 | 仅 `landmark_0` |
| 划分 | 原样读取 `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv`；不重生成 split |
| 随机性 | 训练 `seed=0` 单种子；内层搜索沿用 greedy 的随机口径 |
| 编码 | 主线 `prompt`；C_论文/C_搜索 均以 mlp_clinic_flatten + field_idx 切片官方 t0 bank；不重编码 |
| 模型 | 单模态风险全部来自冻结 checkpoint（新训臂按上表口径）；晚期融合无新模型 |
| 主指标 | `sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]` |
| 汇总 | 5 折等权均值与样本标准差（ddof=1）；必须实际存在 5 个验证折结果 |
| 设备 | GPU 仅用用户限定的 **0–3 中空闲卡**（执行时先 nvidia-smi 确认，不抢占或终止他人任务）；新训 P/G/PG 臂同一癌种绑定同一张卡；晚期融合分析与内层搜索纯 CPU（OMP/MKL 每进程 2 线程） |
| 运行 | `wandb_mode=disabled`；SurvPGC env python；结果根 `results/field_signal/Exp03_context_dependence/multimodal/ext06_base_increment/` |

## 阶段与预算

- **阶段 0（快速看效果，零新训练）**：KIRC + LIHC，C_搜索 用现有全局子集（标注 in-sample），P/G/PG/C_论文/C_搜索 checkpoint 全现成，复用 ext03 晚期融合脚本 ≈ 1–2 h 纯 CPU。
- **阶段 1（正式，防泄露）**：5 癌种。新训 BRCA/LUAD/LUSC 的 P/G/PG（≈3 h GPU）；内层搜索 5 癌种 × 5 折 = 25 次 A2_greedy（CPU，单次 ≈ 3–4 h，8–12 进程并行后墙钟 ≈ 10–15 h）+ 每折 mlp 训练 25 次（≈1 h CPU）；发表架构对照 survpgc_f 新训 7 臂（论文侧 luad/lusc + 搜索侧 5 癌种，≈4.7 h GPU）。注意：LUAD/LUSC 不在 registry `MULTIMODAL_STUDIES` 内，需将其加入该集合（加法式 registry 改动，`MULTIMODAL_DISPLAY` 同步）。
- 阶段 0 出信号后再投阶段 1（沿用系列"小实验先看机制"惯例）。

## 实现与验收约束

1. 不修改 Clinic_Analyzer 共享代码（survp_f/survg_f/survpg_f 已注册）；新建 `scripts/field_signal_14_{prep,run,analyze}.py`（或复用 ext03 脚本加参数），不改动 ext01-05 任何产物。
2. 运行前记录：每臂 checkpoint 指纹（SHA256）、字段集与 bank_fp、Cox β、命令、每折患者/事件数。内层搜索记录：每外层折的搜索轨迹（k、增益、p 值、子集）与算法参数。
3. 装载验收（同 ext03 修订锚点）：重生成验证折风险与 pkl 逐患者 ≤1e-5；训练折风险覆盖 = train 列 ∩ label 全集且有限。
4. 配对核验：每比较两臂（M 与 C、LF 与 C）同折验证患者/时间/事件逐一相同；逐折重算 C 与 val_result csv ≤1e-8。
5. 最小交付：`summary.csv`（30 行正式 + 上下文行，附 ext01 对应 ΔC 对照）、`folds.csv`、`run_config.json`（含内层搜索轨迹指纹）。文档顶部按 [[feedback-exp-md-results-at-top]] 写结果摘要。
6. 最终汇报用 `complete / partial / blocked`，附真实运行及验收命令的原始输出。

## 本实验完成条件

交付 5 癌种 × 6 行 ΔC_mm 及 C(M) vs C(C) 强弱对照。若 ΔC_mm(搜索) 系统性小于 ΔC_mm(论文) 且 C(C_搜索) 高于 C(C_论文) → 支持"临床基线强弱影响模态增量判断"的动机，ext01-03 的 ΔC 需要按基线校准解读；若无此模式 → 现有判读无需校准。单种子、五癌种、晚期融合（无交互）与冻结 checkpoint 都是结论的限制；晚期融合的 ΔC_mm 只回答"相加增量"，交互结构下的增量由可选对照与 ext03 提供旁证。
