# Exp03-MM-ext03：晚期融合对照_相加与交互

## 结果摘要（complete）

ext03（晚期融合）已经把这个拆开了——ΔC07 = ΔC_late + int：ΔC_late 是结构不变（纯风险相加）下的信息增益
实际上这个是对 ext01 实验的一个补充与互相印证 因为在 01 实验中PC_k（survpc_f）比 P（survp_f）多了交叉注意力结构，所以 ΔC_P(k) 里混着"新增临床信息"和"结构变化"两部分。

在 **TCGA-KIRC 与 TCGA_LIHC** 上，**零新训练**，对 ext01 的 P/G/C_k 四个字段组风险分数做**晚期融合**（每折训练折上 CoxPH 拟合 β、验证折加权相加，5 折 + 2000 次患者级配对 bootstrap、ε=0.005），指标为**晚期融合增益 ΔC_late-index 与交互部分 

`int = ΔC(早期交互融合) − ΔC_late`**（int 区间全正=交互为正、全负=交互融合反而损失）。核心发现：**G 侧全部增益是纯相加**（KIRC G 四组 ΔC_late 均超 ε、int 全跨 0）；**P 侧交互依赖且方向分化**——KIRC P(stage)/P(mol) 的增益完全依赖与病理的注意力交互（int 显著为正），age/grade 及 LIHC P 三组交互融合反而损失（int 显著为负）。

| 组（95% CI） | KIRC P d07/dlate/int | KIRC G d07/dlate/int | LIHC P d07/dlate/int | LIHC G d07/dlate/int |
|---|---|---|---|---|
| stage | +0.065 / −0.005 / **+0.070 [0.060, 0.081] 交互为正** | +0.168 / **+0.181 [0.103, 0.270] 增益** / −0.013 不确定 | −0.007 / 0.000 / **−0.007 [−0.012, −0.003] 交互反而损失** | +0.078 / +0.057 不确定 / +0.021 不确定 |
| grade | −0.009 / +0.003 / **−0.011 [−0.019, −0.004] 交互反而损失** | +0.089 / **+0.085 [0.025, 0.150] 增益** / +0.004 不确定 | −0.005 / +0.002 / **−0.007 [−0.012, −0.003] 交互反而损失** | −0.018 / −0.017 不确定 / −0.001 不确定 |
| age | −0.027 / +0.001 / **−0.028 [−0.035, −0.022] 交互反而损失** | +0.063 / **+0.070 [0.006, 0.131] 增益** / −0.007 不确定 | +0.002 / −0.001 不确定 / +0.003 不确定 | −0.107 / −0.055 不确定 / −0.052 不确定 |
| mol | +0.029 / −0.007 / **+0.036 [0.028, 0.045] 交互为正** | +0.025 / **+0.068 [0.010, 0.125] 增益** / −0.043 不确定 | −0.010 / −0.002 不确定 / **−0.009 [−0.012, −0.004] 交互反而损失** | +0.073 / +0.067 不确定 / +0.006 不确定 |

含义：临床字段与 G 融合只需风险相加、无需交叉注意力；与 P 融合时 stage/mol 的增益依赖交互（适合做注意力/FiLM 式调节），age/grade 简单拼接反而更好。

ΔC07 = ΔC_late + int 正好把两者拆开：ΔC_late 是结构不变时的纯信息增益，int 是注意力结构贡献。

公平版 DD_late 结论比原版更干净：两癌种 stage/mol 相对年龄都被病理侧特异吸收（KIRC stage +0.117、LIHC mol +0.123 等）；ext01 里 KIRC mol 的负 DD 是结构伪影（age 的注意力在 P 上反而 −0.028，扭曲了参照项）。

**最终可说的结论**：纯相加层面，临床信息对 P 几乎无增量（被病理覆盖）、对 G 有实质增量；交叉注意力结构只对 P 侧的 stage/mol 有正贡献（int=+0.070/+0.036）——即临床字段与 P 融合的价值是"调节结构"，与 G 融合的价值是"补充信息"。如需正式 95% 区间，可用 ext03 缓存风险补一个 DD_late bootstrap（纯 CPU 小任务，随时可做）。

---

旧编号：字段实验 11。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext03_fusion)；总导航：[实验总索引](../../实验总索引.md)。

## 命题与范围

仅做 **TCGA_KIRC 与 TCGA_LIHC**，**零新训练**：全部复用Exp03-MM-ext01 的 checkpoint 风险分数。命题：Exp03-MM-ext01 测到的 `ΔC_P(k)=C(PC_k)−C(P)` 与 `ΔC_G(k)=C(GC_k)−C(G)` 是早期/交互融合（交叉注意力）下的增益；同一字段组若改用晚期融合（各模态独立风险、训练折 Cox 加权相加），增益还剩多少——两者之差才是"融合交互"带来的部分。

只对 Exp03-MM-ext01 的 4 个字段组（stage/grade/age/mol）× 2 背景（P/G）× 2 癌种做 16 行比较。不新增任何训练、不新增模型、不重训、不扩字段组。

## 输入来源（Exp03-MM-ext01 产物 + 选定 checkpoint 推理重生成）

| 量 | 来源 |
|---|---|
| 验证折风险 | `results/field_signal/Exp03_context_dependence/multimodal/ext01_background/runs/{study}__fs07__{arm}/{modality}/split_{f}_results_val.pkl`，arm ∈ {P, G, C_k}（PC_k/GC_k 本实验不用） |
| 训练折风险 | **由Exp03-MM-ext01 选定 checkpoint `s_{f}_checkpoint.pt` 推理重生成**（2026-11-26 修订）：Exp03-MM-ext01 是 nll_surv 训练，`fold{f}_metrics_input.pkl` 的 `train_survival_risks` 恒为 None（实测 140/140），无现成训练风险。重生成 = 用 Exp03-MM-ext01 同款数据装载（官方 t0 bank + Exp03-MM-ext01 组文件 field_idx、同 label/split、同 num_patches、同 seed=0 初始化）对训练折患者做 `return_attn=False` 前向，风险公式与 `core_utils._calculate_risk` 同款（`-Σcumprod(1-σ(logits))`）。这是对固定 checkpoint 的推理计算，**不是新训练、不更新任何参数** |
| 训练患者 | 训练患者 = `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{f}.csv` 的 train 列 ∩ label；风险按患者 ID 键控，Cox 拟合与顺序无关 |
| **装载验收锚点（修订）** | 用同一管线重生成**验证折**风险，与Exp03-MM-ext01 `split_{f}_results_val.pkl` 逐患者误差 ≤1e-5（同 checkpoint 应逐位一致，容差给浮点平台差异）——不一致 = checkpoint 选择或数据装载错误，该臂不验收、不得继续用于 β 拟合。**原 run.log `train_c_index ≤1e-8` 锚点作废**：log 仅打印 4 位小数（`{:.4f}`），原理上不可满足 |
| 患者/时间/事件 | `results/labels/{study}__landmark_0_slide.csv`；验证折时间/删失与 pkl 核对同Exp03-MM-ext01 口径（时间容差 1e-4） |

## 晚期融合构造

每折 f 对每个背景侧（P 侧用臂 P 与 C_k，G 侧用臂 G 与 C_k）：

1. 训练折患者上，以 `(r_base, r_clinic)` 为两个协变量，`sksurv.linear_model.CoxPHSurvivalAnalysis(alpha=0)`（默认 efron ties）拟合 → 系数 `β_base, β_clinic`。
2. 验证折晚期融合风险 `r_LF = β_base·r_base + β_clinic·r_clinic`（系数固定，不在验证折上再拟合）。
3. `C_LF = concordance_index_censored(event, time, r_LF, tied_tol=1e-8)[0]`。

`ΔC_late_P(k) = C_LF(P,C_k) − C(P)`；`ΔC_late_G(k) = C_LF(G,C_k) − C(G)`（基线 C(P)/C(G) 用 Exp03-MM-ext01 的 5 折验证值）。

**交互部分**：`int_P(k) = ΔC_P07(k) − ΔC_late_P(k)`，`int_G(k) = ΔC_G07(k) − ΔC_late_G(k)`（ΔC07 直接读 Exp03-MM-ext01 的 summary.csv）。

每癌种 8 行（4 组 × 2 侧）；两癌种共 **16 行正式比较**。报告每行的 ΔC_late 与 int 及各自 bootstrap 区间。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。本实验只回答上述命题，不扩展癌种、字段组、模型或时间点。

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；遇到未能按已有用户指令解决的冲突，停止并询问 |
| 生存终点 | 同Exp03-MM-ext01 的 slide 级 label；`censorship=0` 为事件、1 为删失；不重建结局 |
| 患者/划分/时间口径 | 完全沿用 Exp03-MM-ext01：同一批患者、同一 5 折、`landmark_0`；不重新划分 |
| 训练 | **零新训练**；只读 Exp03-MM-ext01 的 checkpoint 与产物，训练折风险由选定 checkpoint 推理重生成（见上表）；不改写、不移动 Exp03-MM-ext01 任何产物 |
| Cox 拟合 | `sksurv.linear_model.CoxPHSurvivalAnalysis(alpha=0)`，默认 efron；两协变量 `(r_base, r_clinic)`；不标准化协变量（Cox 对尺度不变）；拟合在训练折、评估在验证折 |
| 主指标 | `sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]`；风险越大表示越危险 |
| 汇总 | 5 折等权算术均值及样本标准差（ddof=1）；`ΔC_late` 与 `int` 均为逐折配对差后取均值 |
| 设备 | 优先 0–3 中空闲 GPU 推理（先 nvidia-smi 确认，不抢占或终止任何进程，不与 Exp03-MM-ext02/12 的训练争卡）；GPU 不可用时纯 CPU（`CUDA_VISIBLE_DEVICES=`，OMP/MKL 每进程 2 线程）。仅推理，不训练 |
| 运行 | SurvPGC env python（sksurv 0.23.1 已验证可用）；结果根 `results/field_signal/Exp03_context_dependence/multimodal/ext03_fusion/` |

## 区间与结论口径

- **2000 次患者级配对 bootstrap**，每个比较单独重置 `numpy.random.default_rng(0)`，按 dataset、fold、事件状态和 patient_id 排序后采样；每折内分别对事件患者、删失患者有放回抽取原组人数；同一患者的时间、事件与（base、clinic、LF 三组）风险一起抽取；每次重算 5 折 C 与等权平均差。
- **β 系数固定不重拟合**：区间是"固定预测 + 固定训练折 β"下、条件于Exp03-MM-ext01 训练与 checkpoint 选择的描述性区间，不覆盖 β 拟合波动或 Exp03-MM-ext01 重训练波动。
- ΔC_late 行沿用 `ε=0.005` 三档语言（与Exp03-MM-ext01 的 ΔC 行同判据）。
- **int 行不套 ε**：区间完全在 0 上方 → "该组在交互融合下有超出晚期相加的增益（交互为正）"；完全在 0 下方 → "交互融合相对晚期相加反而损失"；跨 0 → "证据不足/不确定"。
- 任一折 CoxPH 拟合失败、不收敛或数值病态（异常大系数、退化矩阵），报告具体原因，该比较不验收；不能换用其他拟合方式或删折。任一原始折或 bootstrap 重采样无可比较生存对，同样不验收该比较。

## 实现与验收约束

1. 不修改任何训练代码与Exp03-MM-ext01 产物。脚本只读 Exp03-MM-ext01 的 pkl/csv/run.log。
2. 运行前记录：每个比较的输入 pkl 路径与 SHA256、Cox 拟合的 β、实际执行命令。
3. 装载验收（修订后锚点）：同一管线重生成验证折风险与Exp03-MM-ext01 pkl 逐患者误差 ≤1e-5（对不齐的臂报告并停止使用该臂，不得继续 β 拟合）；验证折风险覆盖 = 该折全部验证患者，时间/删失与 label 一致（容差 1e-4）；训练折重生成风险须有限、训练患者覆盖 = train 列 ∩ label 全集，缺失报告不补。
4. 逐折重算 Exp03-MM-ext01 各臂验证 C 与Exp03-MM-ext01 folds.csv 的 c 值误差 ≤1e-8（作为输入读数的验收）。
5. 最小交付：`summary.csv`（16 行：ΔC_late 与 int 的点估计、95% 区间、结论；并附 Exp03-MM-ext01 对应 ΔC 供对照）、`folds.csv`（逐折 C_base、C_clinic、C_LF、配对差、β、人数和事件数）、`run_config.json`（输入指纹、参数、可复跑命令）。交付根 `results/field_signal/Exp03_context_dependence/multimodal/ext03_fusion/`。
6. 最终汇报用 `complete / partial / blocked`，附真实运行及验收命令的原始输出；有失败则报告阻塞，不降低验收标准。

## 本实验完成条件

交付 2 癌种 × 8 行比较。若 stage/grade 的 int≈0 而 ΔC_G07 为正 → Exp03-MM-ext01 中它们的增益是纯相加（临床分数与 G 分数简单叠加即可），"交互融合"对它们无额外贡献；若某组 int 为正 → 该组的价值依赖与背景模态的注意力交互，适合作为调节特征（query/FiLM），为后续门控/调节设计提供依据。单种子、两癌种、Exp03-MM-ext01 checkpoint 与 β 拟合都是结论的限制；"int≈0"不排除更大模型或更多数据下出现交互。
