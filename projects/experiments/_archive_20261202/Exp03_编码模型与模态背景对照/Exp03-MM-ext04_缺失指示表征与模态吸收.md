# Exp03-MM-ext04：缺失指示表征与模态吸收

## 结果摘要（complete）

在 **TCGA-KIRC（队列 344 患者）与 TCGA_LIHC（队列 352 患者）** 上，将字段组表征换成**缺失指示**（每字段"有值/无值"两句固定提示词，CONCH 同 ckpt、embed_cls=False、L2 归一化；按官方 bank 布尔 mask 选 token、行序=官方 bank），训练 C_miss/PC_miss/GC_miss 共 12 臂×2 癌种（5 折、seed=0、evaluate.py 口径同 ext01：max_epochs=12、batch_size=1、radam、lr=0.0005、L2=0.001、nll_surv、n_classes=4、alpha_surv=0.5、cosine、warmup 1、save_best_from_epoch=10、num_patches=4096；P07/G07 基线复用 ext01 不重训）。指标为**缺失表征字段组加到 P/G 背景上的 ΔC_miss（5 折逐折配对差均值；2000 次患者级配对 bootstrap、rng(0) 每比较重置；ε=0.005 三档语言用于 ΔC 行、符号区间用于 DD 行）及与 ext01 值表征的描述性并列对照**。

**结论**：P 背景上缺失表征无增益（stage/mol 两癌种共 4 行 ΔC_P_miss 均未超 ε；ext01 值-stage 在 KIRC 的 +0.065 实质增益在缺失表征下消失）→ 与"病理吸收的是值内容、采集模式本身也不提供超出病理的信息"一致；G 背景上 **mol 缺失模式两癌种均出现实质增益**（KIRC +0.047 [0.011,0.080]、LIHC +0.063 [0.008,0.119]，ext01 值-mol 均未超 ε）——描述性并列提示"是否送检/记录分子检测"的采集模式对基因组背景有互补信息，不坐实因果；stage 的 G 侧实质增益（ext01 +0.168/+0.079）在缺失表征下消失。**退化不验收**：age 组全员有值（模式数 1）、grade 组仅 3/344 与 5/352 人无值（少数侧 <2%）——ΔC_P/G_miss(age,grade) 与全部 DD_miss（age 参照）行按"缺失率过低、表征无变异"报告不验收。

| 比较（每癌种） | TCGA-KIRC | TCGA_LIHC |
|---|---|---|
| ΔC_P_miss(stage) | +0.0054 [-0.046,+0.059] 证据不足/不确定（ext01 值：+0.065 [0.020,0.116] 有增益） | +0.0054 [-0.033,+0.044] 证据不足/不确定（ext01 值：-0.007 [-0.046,+0.032] 无增益） |
| ΔC_G_miss(stage) | +0.0111 [-0.001,+0.024] 证据不足/不确定（ext01 值：+0.168 [0.079,0.263] 有增益） | -0.0169 [-0.038,+0.005] 证据不足/不确定（ext01 值：+0.079 [0.008,0.149] 有增益） |
| ΔC_P_miss(mol) | -0.0222 [-0.074,+0.032] 证据不足/不确定（ext01 值：+0.029 [-0.020,+0.079] 无增益） | +0.0103 [-0.035,+0.057] 证据不足/不确定（ext01 值：-0.010 [-0.052,+0.032] 无增益） |
| ΔC_G_miss(mol) | **+0.0467 [+0.011,+0.080] 有超过预设界值的增益**（ext01 值：+0.025 [-0.054,+0.100] 无增益） | **+0.0629 [+0.008,+0.119] 有超过预设界值的增益**（ext01 值：+0.073 [-0.007,+0.154] 无增益） |
| ΔC_P/G_miss(age)、ΔC_P/G_miss(grade) | 退化不验收（age 全员有值；grade 341/3 人） | 退化不验收（age 全员有值；grade 347/5 人） |
| DD_miss(stage/grade/mol,age) | 退化不验收（age 参照无变异） | 退化不验收（age 参照无变异） |
| C_miss 上下文（stage/grade/age/mol） | 0.603/0.497/0.500/0.551（ext01 值-C：0.756/0.653/0.621/0.609） | 0.494/0.502/0.500/0.610（ext01 值-C：0.619/0.514/0.460/0.612） |

执行记录：缺失 bank 编码完成于 2026-11-26（`encode_manifest.json` 含两提示词原文、CONCH ckpt、每字段 token SHA256；核验：每患者向量行数=官方字段数、行序一致、L2 范数偏差 ≤1.2e-7、token 有限、按官方 mask 选 token 复核 5 患者通过）；C_miss 4 臂 2026-11-26 完成；PC_miss/GC_miss 8 臂 2026-11-26/27 完成（KIRC GPU 1 共 124.7 min、LIHC GPU 3 共 142.7 min，0 失败）。验收：14 臂（12 臂+P07/G07）×2 癌种逐折重算 C 与 val_result csv ≤1e-8、验证患者/时间/事件与 ext01 基线一致（时间容差 1e-4）、配对核验通过；交付 `results/field_signal/Exp03_context_dependence/multimodal/ext04_missingness/{summary.csv,folds.csv,run_config.json}`。

---

旧编号：字段实验 12。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext04_missingness)；总导航：[实验总索引](../../实验总索引.md)。

## 命题与范围

仅做 **TCGA_KIRC 与 TCGA_LIHC**。命题：Exp03-MM-ext01 用"字段值"表征测得临床组被病理（P）吸收；而 WSI 看不到"这个检验没做/这个字段没记录"这件事——若把表征换成**缺失指示**（每个字段只区分"有值/无值"），同一字段组在 P 背景上的增益是否重新出现。若出现，则"被 P 吸收的"是值内容，"采集模式"是临床独有、病理覆盖不了的信息——这是Exp03-MM-ext01 机制的自然反事实。

字段组与Exp03-MM-ext01 完全一致（stage/grade/age/mol，复用 Exp03-MM-ext01 的组文件）。不做值×缺失混合表征、不做逐字段缺失（Exp01-ext03 已做单字段）、不扩癌种。

## 缺失 token bank（派生输入，需新编码）

- 对每个字段 f（KIRC 15、LIHC 33，行序 = 官方 t0 bank 行序）定义**两个固定提示词**：
  - 有值：`The value of {f} is reported.`
  - 无值：`The value of {f} is not reported.`
  - 措辞一经确定全程固定；{f} 填字段路径原文（与官方 bank 字段名一致）。
- 用官方 bank 同一 CONCH checkpoint（`CONCH/pytorch_model.bin`）、同一 tokenizer、`embed_cls=False`、L2 归一化，得到每字段两个 512 维 token。
- 每患者每字段按**官方 bank 的布尔 mask**（`mask=True` 表示有值；Exp01-ext03 已核对 mask 与源提取一致）选有值/无值 token，组成该患者的缺失 bank 向量（行序 = 官方 bank 行序）。
- 产物结构对齐官方 bank：`outputs/field_signal/12_missingness_multimodal/{ds}/field_bank/prompt/landmark_0/{field_index.json, embeddings/pt/{patient}.pt, prompts.csv}`；field_index.json 的 fields = 官方 bank 同序字段名，另记 `value_bank_fp`（官方 bank 指纹）与两个固定提示词原文。编码用 conch env python，纯 CPU。
- 只写本实验隔离目录，不改官方 bank、不写回正式字段表。

## 模型臂（复用 Exp03-MM-ext01 的模型与运行方式，仅换 clinic_dir 与字段组）

| 臂 | 模型 | 输入 |
|---|---|---|
| C_miss_k | `mlp_clinic_flatten` + `--field_template`=组 k | 组 k 的缺失 token（CPU，上下文） |
| PC_miss_k | `survpc_f` + `--field_template`=组 k | P + 组 k 缺失 token |
| GC_miss_k | `survgc_f` + `--field_template`=组 k | G + 组 k 缺失 token |

每癌种 12 配置 × 5 折 = 60 训练折；两癌种共 **120 个训练折**。基线 P/G **直接复用 Exp03-MM-ext01 的臂**（不重训）。

## 比较量与判据

每癌种 8 行 ΔC + 3 行 DD + 4 行 C_miss 上下文：

- `ΔC_P_miss(k) = C(PC_miss_k) − C(P07)`；`ΔC_G_miss(k) = C(GC_miss_k) − C(G07)`（P07/G07 = Exp03-MM-ext01 的验证 C，逐折配对）
- `DD_miss(k,age) = (ΔC_G_miss(k) − ΔC_P_miss(k)) − (ΔC_G_miss(age) − ΔC_P_miss(age))`，bootstrap 与Exp03-MM-ext01 的 DD 同构（四臂风险同一次重采样内一起重算）
- ΔC_miss 行沿用 `ε=0.005` 三档语言；DD_miss 行按符号区间判定（同Exp03-MM-ext01 语言）
- **与Exp03-MM-ext01 的对照**：summary 中每行并列 Exp03-MM-ext01 对应行的 ΔC/DD 与区间（读 Exp03-MM-ext01 的 summary.csv）。这是跨实验（不同训练）的描述性并列，**不宣称配对差异的显著性**；对照语言：`ΔC_P_miss(k)` 区间下界 > ε 且 Exp03-MM-ext01 `ΔC_P(k)` 未超 ε → 写"缺失表征在病理背景上出现值表征所没有的实质增益，与'采集模式未被病理吸收'一致"；两者都无增益 → "当前输入下缺失表征也不互补"；其余写"证据不足/不确定"。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。本实验只回答上述命题，不扩展癌种、字段组、模型或时间点。

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；遇到未能按已有用户指令解决的冲突，停止并询问 |
| 生存终点 | 同 Exp03-MM-ext01：slide 级 label `results/labels/{study}__landmark_0_slide.csv`；`censorship=0` 为事件、1 为删失；不重建结局 |
| 患者 | 与Exp03-MM-ext01 同一批患者（KIRC 350、LIHC 360），不按缺失与否删人；执行时核对各臂覆盖与Exp03-MM-ext01 一致，差集列出后报告 |
| 时间口径 | 仅 `landmark_0` |
| 划分 | 原样读取 `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv`；5 折全跑；不重生成 split |
| 随机性 | 训练 `seed=0`，单种子 |
| 编码 | 主线 `prompt`；缺失 bank 如上；token 512 维；训练时 `--field_template`（Exp03-MM-ext01 组文件）+ `--bank_fp`（缺失 bank 自己的指纹）切片 |
| 模型 | 同 Exp03-MM-ext01：`survpc_f`/`survgc_f`/`mlp_clinic_flatten`，不新增模型 |
| 训练 | `max_epochs=12, batch_size=1, opt=radam, lr=0.0005, reg_type=L2, reg=0.001` |
| 损失与调度 | `bag_loss=nll_surv, n_classes=4, alpha_surv=0.5, lr_scheduler=cosine, warmup_epochs=1, weighted_sample=false` |
| checkpoint | `save_best_from_epoch=10`，按现有代码取零基 epoch 10、11 中验证 C 最大者；同分沿用现有最后一次更新规则 |
| 主指标 | `sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]`；风险越大表示越危险 |
| 汇总 | `prefer_val=True`；必须实际存在 5 个验证折结果，不准回退 test；5 折 C 等权均值与样本标准差（ddof=1） |
| 对照量 | 每折配对差 `d_k=C_B,k−C_A,k`；`ΔC=mean(d_0,...,d_4)` |
| 设备 | GPU 仅用用户限定的 **0–3 中空闲卡**（执行时先 nvidia-smi 确认，不抢占或终止他人任务；与Exp03-MM-ext02 的 Agent 分卡协商，互不占用同一张卡）；PC_miss/GC_miss 在 GPU（同一癌种绑定同一张卡），C_miss 可 CPU（OMP/MKL 每进程 2 线程）。**启动训练前必须确认 Exp03-MM-ext02 的代码改动已落地且全模态 import 干净**（交接信号：`survpg_f` 已注册、`python -c "import Clinic_Analyzer 相关模块"` 无异常），避免在共享文件编辑期间运行 |
| 运行 | `wandb_mode=disabled`；SurvPGC env python；结果根 `results/field_signal/Exp03_context_dependence/multimodal/ext04_missingness/` |

## 区间与结论口径

- 不增加训练次数（训练已按上表固定）。对选定 checkpoint 的验证患者预测做 **2000 次患者级配对 bootstrap**，每个比较单独重置 `numpy.random.default_rng(0)`，按 dataset、fold、事件状态和 patient_id 排序后采样；每折内分别对事件患者、删失患者有放回抽取原组人数；同一患者的时间、事件与 A/B 风险一起抽取；每次重新算 5 折 C 和其等权平均差，再取分布的 2.5%、97.5% 分位数，`numpy.quantile(method="linear")`。
- DD_miss 与 ΔC_miss 在同一次重采样内一起重算（同Exp03-MM-ext01 的 DD 口径）。Exp03-MM-ext01 侧对照值读 Exp03-MM-ext01 的 summary.csv，不重新 bootstrap Exp03-MM-ext01。
- 这是固定预测下、条件于现有训练和 checkpoint 选择的描述性区间，不覆盖重训练波动；不能把 5 折当作 5 个独立样本作显著性检验。
- ε 与符号区间判定语言同上文对照口径。任一原始折或 bootstrap 重采样无可比较生存对，报告具体原因，该比较的区间不验收。

## 实现与验收约束

1. 缺失 bank 编码脚本必须记录：两个固定提示词原文、官方 bank 的 mask 来源与指纹、CONCH ckpt/tokenizer 参数、每字段 token 的 SHA256。编码完成后核验：每患者向量行数 = 官方 bank 字段数、行序一致、token 有限且已 L2 归一化（抽查范数=1 容差 1e-6）。
2. 训练运行方式复用 Exp03-MM-ext01 的 `scripts/field_signal_07_run.py` 模式（evaluate.py + field_template），新建 `scripts/field_signal_12_{prep,run,analyze}.py`，不改动 Exp03-MM-ext01 脚本。PC_miss/GC_miss/C_miss 的 run_name 用 `{study}__fs12__{arm}`。
3. 必须核对：各臂同折验证患者、时间、事件与Exp03-MM-ext01 对应基线一致；逐折重算 C 与 `val_result_fold{fold}.csv` 误差 ≤1e-8；缺文件/人数不符/重复 ID 均报告。
4. 最小交付：`summary.csv`（16 行正式比较 + 4 行 C_miss 上下文，每行附 Exp03-MM-ext01 对照值）、`folds.csv`（逐折 C、配对差、人数和事件数）、`run_config.json`（输入指纹、提示词、参数、差集、可复跑命令）。交付根 `results/field_signal/Exp03_context_dependence/multimodal/ext04_missingness/`。
5. 只实现完成本实验所必需的执行入口。最终汇报用 `complete / partial / blocked`，附真实运行及验收命令的原始输出；有失败则修代码或报告阻塞，不降低验收标准。

## 时间预算与 GPU

- 编码 ≈ 分钟级（48 字段 × 2 句，conch CPU）。训练：PC_miss ≈ 24–30 min/5 折 ×4、GC_miss ≈ 4–5 min ×4、C_miss ≈ 1 min ×4；每癌种 ≈ 2–2.5 GPU 小时，两癌种 ≈ 2–2.5 小时（一张卡顺序）或更短（两张卡并行）。与Exp03-MM-ext02 分卡执行。

## 本实验完成条件

交付 2 癌种 ×（8 ΔC_miss + 3 DD_miss）及与Exp03-MM-ext01 的对照。若 PC_miss 侧出现 Exp03-MM-ext01 值表征没有的实质增益 → 支持"病理吸收的是值内容、采集模式是临床互补信息"；若缺失表征同样被 P 侧吸收（ΔC_P_miss 无增益）→ 写"当前输入下缺失表征也不提供超出病理的信息"。跨实验对照是描述性并列，不坐实因果；单种子、两癌种、缺失率本身可能偏低（KIRC 组内多数字段缺失率低）都是结论的限制——执行时先报告各字段组的缺失率分布（有值/无值人数），某组若几乎所有患者同侧（如 age 全有值），该组的缺失臂退化，该行比较按"该组缺失率过低、表征无变异"报告并不验收。
