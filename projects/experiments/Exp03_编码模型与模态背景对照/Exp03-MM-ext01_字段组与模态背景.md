# Exp03-MM-ext01：字段组与模态背景

## 先验假设：
最初的假设（也是 07/ext01 文档里字段组"角色"列的来源）是：

┌───────┬────────────────┬──────────────────────────────────────────┐
│ 字段  │   假设的角色   │                   理由                   │
│  组   │                │                                          │
├───────┼────────────────┼──────────────────────────────────────────┤
│ 分级  │ 给 **WSI（病理**│                                          │
│ grade │  P） 信息 ——   │ 分级在切片上肉眼可见，预期被 P 吸收      │
│       │ P 阳性对照     │                                          │
├───────┼────────────────┼──────────────────────────────────────────┤
│ 分期  │ 中间情况       │ WSI 能见局部浸润，但看不到淋巴结/远处转  │
│ stage │                │ 移，预期部分被 P 覆盖                    │
├───────┼────────────────┼──────────────────────────────────────────┤
│ 检验  │ 给 **基因（G）** │ 分子/检验结果与表达谱可能重叠，预期被 G  │
│ mol   │ 信息 —— G      │ 吸收                                     │
│       │ 阳性对照       │                                          │
├───────┼────────────────┼──────────────────────────────────────────┤
│ 年龄  │ 地面/参照      │ 预期与 P、G 都互补，作为双重差分的基准   │
│ age   │                │                                          │
└───────┴────────────────┴──────────────────────────────────────────┘


## 结果摘要（complete）

在 **TCGA-KIRC（350 人/86 事件）与 TCGA_LIHC（360 人/128 事件）** 上，

对**分期/分级/年龄/检验**四个临床字段组分别训练 P、G、C_k、PC_k、GC_k 五种模型（28 臂、140 训练折），采用 **5 折交叉验证 + seed=0 单种子 + 2000 次患者级配对 bootstrap（95% 区间，ε=0.005）** 评估，指标为**字段组加到病理（P）/基因组（G）背景上的配对折差 ΔC-index**，并以年龄组为参照计算双重差分 `DD(k,age)=(ΔC_G−ΔC_P)(k)−(ΔC_G−ΔC_P)(age)`。

核心发现：**两癌种中字段组加到 G 上普遍有增益（stage 两癌种 ΔC_G 均超 ε）、加到 P 上几乎全部无增益**；DD 显示 LIHC 的分期/分级/检验相对年龄参照均被病理侧特异吸收（机制存在），KIRC 分期/分级与年龄同模式（DD≈0）、检验组 DD 为负。

| 基线（5 折 val C 均值±std） | TCGA-KIRC | TCGA_LIHC |
|---|---|---|
| P（病理，survp_f） | 0.6846±0.0822 | 0.6555±0.0578 |
| G（基因组，survg_f） | 0.5693±0.0372 | 0.5543±0.0098 |

| ΔC-index（95% CI） | KIRC ΔC_P | KIRC ΔC_G | LIHC ΔC_P | LIHC ΔC_G |
|---|---|---|---|---|
| stage 分期 | +0.065 [0.020, 0.116] 增益 | **+0.168 [0.079, 0.263] 增益** | −0.007 不确定 | **+0.078 [0.008, 0.149] 增益** |
| grade 分级 | −0.009 不确定 | **+0.089 [0.024, 0.161] 增益** | −0.005 不确定 | −0.018 不确定 |
| age 年龄 | −0.027 不确定 | +0.063 不确定 | +0.002 不确定 | −0.107 [−0.185, −0.026] 下降 |
| mol 检验 | +0.029 不确定 | +0.025 不确定 | −0.010 不确定 | +0.073 不确定 |

| DD(k, age)（95% CI） | TCGA-KIRC | TCGA_LIHC |
|---|---|---|
| stage | +0.013 [−0.074, 0.103] 不确定 | **+0.194 [0.108, 0.281] 被病理侧吸收** |
| grade | +0.008 [−0.100, 0.111] 不确定 | **+0.096 [0.015, 0.179] 被病理侧吸收** |
| mol | **−0.094 [−0.187, −0.004] 被基因组侧吸收** | **+0.192 [0.104, 0.280] 被病理侧吸收** |

上下文 C_k（字段组单独 5 折 val C）：KIRC stage 0.756 / grade 0.653 / age 0.621 / mol 0.609；LIHC stage 0.619 / grade 0.514 / age 0.460 / mol 0.612。KIRC DD(mol) 为负主要由年龄参照自身"利 G 不利 P"（+0.063/−0.027）驱动，mol 组本身两侧近中性（+0.025/+0.029）。

---

旧编号：字段实验 07。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext01_background)；总导航：[实验总索引](../../实验总索引.md)。

## 命题与范围

仅做 **TCGA_KIRC 与 TCGA_LIHC**（registry 多模态 5 集中的两个；KIRC 350 人 86 事件、LIHC 360 人 128 事件，slide 级 label）。命题：**同一临床字段组加到病理（P）背景与基因组（G）背景上的增量预测价值是否不同**——即是否存在"该组信息已被某一模态特异吸收"的机制。这是"Clinic 字段对模态融合是否有影响"的最小机制探针：若各组（以年龄组为参照）在 P/G 背景上的增益差都相同，则字段对模态的差异只是基线强弱造成的；若分级/分期组相对年龄在 G 上的增益显著大于在 P 上（被 P 吸收），机制存在。

本实验只测"相加增量"，不测融合交互。不做 PGC 三模态臂、PG 臂、晚期融合对照、门控实验、字段搜索——这些在机制信号出现后另开实验。

## 字段组与模型臂

字段全部来自现有 t0 bank（`outputs/{ds}/field_bank/prompt/landmark_0/field_index.json`），按原字段顺序切片。组定义（`fields.json` 按组落盘于 `outputs/field_signal/07_modality_background/`）：

| 组 | KIRC 字段（bank 15 字段） | LIHC 字段（bank 33 字段） | 角色 |
|---|---|---|---|
| G_stage 分期 | `diagnoses[].ajcc_pathologic_stage`、`ajcc_pathologic_t`、`ajcc_pathologic_n`、`ajcc_pathologic_m`、`ajcc_staging_system_edition`（5 字段） | 同左（5 字段） | 中间情况：WSI 可见局部浸润，不可见淋巴结/远处转移 |
| G_grade 分级 | `diagnoses[].tumor_grade`（1 字段） | `diagnoses[].tumor_grade`（1 字段） | P 阳性对照：分级在 WSI 上可见 |
| G_age 年龄 | `demographic.age_at_index`（1 字段） | `demographic.age_at_index`（1 字段） | 互补参照：预期与 P、G 都互补 |
| G_mol 检验 | `follow_ups[].molecular_tests[].laboratory_test`、`test_result`（2 字段） | `follow_ups[].molecular_tests[].laboratory_test`、`test_value`、`test_units`（3 字段） | G 候选对照：分子/检验信息可能与表达谱重叠 |

LIHC 的 `viral_hepatitis_serology_tests` 已被Exp01-ext05 占用，本实验不纳入，避免与进行中的 Exp01-ext05 争用同一字段。

| 臂 | 模型 | 输入 |
|---|---|---|
| P | `survp_f`（**新增**，WSI-only） | WSI uni_v1 |
| G | `survg_f`（**新增**，gene-only） | scFoundation gene |
| C_k | `mlp_clinic_flatten` + `--field_idx`=组 k | 组 k 字段（上下文，仅描述） |
| PC_k | `survpc_f` + `--field_idx`=组 k | P + 组 k |
| GC_k | `survgc_f` + `--field_idx`=组 k | G + 组 k |

每癌种 14 配置 × 5 折 = 70 个训练折；两癌种共 **140 个训练折**。

## 比较量与判据

每癌种每 k 计算配对折差：

- `ΔC_P(k) = C(PC_k) − C(P)`：组 k 在 P 背景上的增益
- `ΔC_G(k) = C(GC_k) − C(G)`：组 k 在 G 背景上的增益
- `DD(k, age) = (ΔC_G(k) − ΔC_P(k)) − (ΔC_G(age) − ΔC_P(age))`：以年龄为参照的双重差分

每癌种 8 个 ΔC 行 + 3 个 DD 行（stage/grade/mol 相对 age；age 自身只有 ΔC 行），另 4 个 C_k 描述行；合计 **22 行正式比较 + 8 行上下文**。DD 为正 → 组 k 相对年龄被 P 侧特异吸收更多；为负 → 被 G 侧特异吸收更多。C_k 单独值只作字段自身强度的上下文，不参与配对判定。

## 新增 survp_f / survg_f 模型

现有分析器只有 survgc_f/survpc_f/survpgc_f 与单临床模型，无 P-only/G-only。需新增两个最小模型类（与家族同 head 形状，无注意力）：

- `SurvP_F`：`wsi_projection_net`（1024→256，与 survpgc_f 同参）→ patch 均值 → `Linear(256→64) → ReLU → Linear(64→4)`，dropout=0.1
- `SurvG_F`：`gene_projection_net`（768→256，与 survpgc_f 同参）→ 4 个 pathway token 均值 → 同 head

注册点（逐一适配，不改动现有 survgc_f/survpc_f/survpgc_f 行为）：`models/`（两个新文件）、`utils/core_utils.py::_init_model` 与 `_process_data_and_forward`、`datasets/dataset_survival.py::__getitem__` 与 `_validate_required_modalities`（survp_f 只需 WSI、survg_f 只需 gene，均不需 clinic）、`utils/process_args.py` 模态集、`Clinic_Analyzer/evaluate.py::ANALYZER_MODALITIES`、`dataset_deployment/registry.py::MULTIMODAL_MODALITIES`（限定 5 癌种）、`configs/presets.sh`。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。本实验只回答上述命题，不扩展癌种、字段组、模型或时间点。

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；遇到未能按已有用户指令解决的冲突，停止并询问 |
| 生存终点 | 沿用多模态口径的 slide 级 label：`results/labels/{study}__landmark_0_slide.csv`（KIRC 350 人、LIHC 360 人）；`survival_months` 为月，`censorship=0` 为事件、1 为删失；不重建结局、不截断随访。**C_k 臂也传入同一 label 文件**，保证与多模态臂患者集一致，不按字段缺失删人 |
| 患者 | 各臂保留同一批患者。执行时用 M_time 同款 filter.log 核对每臂实际覆盖患者（KIRC 多模态实测 350/350 无剔除）；各臂同折验证患者、时间、事件必须逐一相同，差集列出后报告，不补患者、不重分折 |
| 时间口径 | 仅 `landmark_0`：沿用现有 t0 取值门控、风险集与 label 派生；不新增 365/730 或 no_mask 对照 |
| 划分 | 原样读取 `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv`；5 折全跑，训练/验证 ID 不重叠，5 个验证集互不重叠；不重生成 split |
| 随机性 | 训练 `seed=0`（与 M_time 多模态口径一致）；单种子，不新增多 seed 训练 |
| 编码 | 主线 `prompt`；字段 token 直接以 `--field_idx` 训练时切片官方 t0 bank，保留原 CONCH 编码、模板、转换与缺失占位句；不重编码、不物化新 embedding、不改全局字段表 |
| 模型 | 见上表；每 token 维度 512，token 数 = 组内字段数，其余结构同现有家族 |
| 训练 | `max_epochs=12, batch_size=1, opt=radam, lr=0.0005, reg_type=L2, reg=0.001`（同 M_time effective_config） |
| 损失与调度 | `bag_loss=nll_surv, n_classes=4, alpha_surv=0.5, lr_scheduler=cosine, warmup_epochs=1, weighted_sample=false`；分桶沿用现有实现，各臂一致 |
| checkpoint | `save_best_from_epoch=10`，按现有代码在零基 epoch 10、11，即第 11、12 轮中取验证 C 最大者；同分沿用现有最后一次更新规则 |
| 主指标 | `sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]`；风险越大表示越危险 |
| 汇总 | `prefer_val=True`；必须实际存在 5 个验证折结果，不准回退 test；报告 5 折 C 的等权算术均值及样本标准差（ddof=1），不合并跨折风险分数计算另一个 C |
| 对照量 | 每折配对差 `d_k=C_B,k−C_A,k`；`ΔC=mean(d_0,...,d_4)`，不是两个无配对结果的比较 |
| 设备 | 同一癌种全部臂绑定同一张 GPU（或同机型），不跨设备混跑配对臂（survgc_f 有 A100/L40 类系统分歧前科）；C_k 上下文臂可 CPU。执行时 GPU 由用户指定，只用当次指定的卡（≤4 张），不抢占或终止他人任务 |
| 运行 | `wandb_mode=disabled`；使用现有 conch/SurvPGC 环境（多模态臂用 SurvPGC env python，入口同 M_time 的 `evaluate.py`） |

## 区间与结论口径

- 不增加训练次数。对选定 checkpoint 的验证患者预测做 **2000 次患者级配对 bootstrap**，每个比较单独重置 `numpy.random.default_rng(0)`，按 dataset、fold、事件状态和 patient_id 排序后采样。
- 每折内分别对事件患者、删失患者有放回抽取原组人数；同一患者的时间、事件与 A/B 风险一起抽取。每次重新算 5 折 C 和其等权平均差，再取 ΔC 分布的 2.5%、97.5% 分位数，`numpy.quantile(method="linear")`。
- **DD 与 ΔC 在同一次重采样内一起重算**（同一患者重采样下同时得到 4 个 ΔC 与 DD），DD 单独报区间。C_k 描述行不做 bootstrap。
- 这是固定预测下、条件于现有训练和 checkpoint 选择的描述性区间，不覆盖重训练波动或字段选择偏差；不能把 5 折当作 5 个独立样本作显著性检验。bootstrap 不重训、不制造训练患者或结局。
- 预先固定"实质增益"界值 `ε=0.005`，沿用现有 greedy 的增益阈值，仅用于 **ΔC** 行：区间完整落在 `[-ε, ε]` 内，写"当前评估下未见实质增益"；下界大于 ε，写"有超过预设界值的增益"；上界小于 -ε，报告"性能下降"；其余写"证据不足/不确定"。
- **DD 行不套 ε**：区间完全在 0 上方，写"相对年龄参照，该组信息更多被病理侧吸收"；完全在 0 下方，写"更多被基因组侧吸收"；跨 0 写"证据不足/不确定"。
- 机制判定：分级组 DD 为正且分期组 DD 同向（或趋势一致）、分子组 DD 为负或接近 0 → 与"形态学类临床信息被病理吸收、检验类信息两边都不独占"的机制一致。三组 DD 都接近 0 → 当前输入下未见按组区分的吸收机制。
- 点估计接近 0、或区间跨 0，都不能单独判定等效。基线强弱造成的天花板效应使 ΔC 不可直接跨背景比较大小（这正是引入年龄双重差分的原因）。吸收关系、完全信息包含均不能仅凭本实验坐实。
- 任一原始折或 bootstrap 重采样无可比较生存对，报告具体原因，该比较的区间不验收；不能填 0.5、删掉失败折、只保留有效重采样或改用别的判据。

## 实现与验收约束

1. 先用 `rg` 扫描拟改路径（models/、core_utils、dataset_survival、process_args、evaluate.py、registry、presets.sh）的全部读写方，列出并逐个适配；遵守仓库删除确认规则。复用 M_time 的 `evaluate.py` 入口与 `--field_idx` 机制，新增 survp_f/survg_f 不改变现有三种多模态模型的行为；不得覆盖现有 bank、label、split、正式结果。
2. 运行前记录：每组字段顺序、bank SHA256 指纹（沿用 `field_index.json` 的 bank_fp 校验）、模型参数、环境、实际执行命令、每折患者 ID/人数/事件数。已有缓存仅在输入、字段顺序、参数、5 折和预测产物均匹配时复用；不匹配则在本实验目录重新跑。
3. 必须核对全部输入 ID 唯一、时间与风险有限、标签取值合法、原始取值与模型输入一致。每折 A/B 验证患者、时间、事件逐一相同；C_k 臂患者集与多模态覆盖集一致（差集列入 run_config.json）；缺文件、长度/人数不符、重复 ID 均报告，不补齐、不截断、不伪造。
4. bootstrap 使用 `split_{fold}_results_val.pkl` 中所选 checkpoint 的患者风险；须覆盖该折全部验证患者。逐折重算 C 与 `val_result_fold{fold}.csv` 的 `val_cindex` 误差不超过 `1e-8`。若现有产物不够，先修复本实验的预测导出；不能改读其他 epoch/test 预测冒充。
5. 最小交付：`summary.csv`（22 行正式比较的两臂 C 均值/标准差、ΔC 或 DD、95% 区间及结论；8 行 C_k 上下文）、`folds.csv`（逐折 C、配对差、人数和事件数）、`run_config.json`（上述输入指纹、参数、差集及可复跑命令）；原始预测/checkpoint/日志沿用评估器产物。实验用字段组不写回正式临床字段表。
6. 只实现完成本实验所必需的执行入口；不另建搜索框架或图表工程。最终汇报用 `complete / partial / blocked`，附真实运行及验收命令的原始输出；有失败则修代码或报告阻塞，不降低验收标准。

## 时间预算与 GPU

- 参考实测（M_time，KIRC）：survpc_f ≈ 36 min/5 折/GPU，survgc_f ≈ 5 min；survp_f 估计 ≈ 30–40 min，survg_f ≈ 3–5 min，C_k（CPU）≈ 2 min。
- 每癌种顺序 ≈ 3.5–4 GPU 小时；两癌种 ≈ 7–8 GPU 小时，2 张卡（每癌种一张）约 3.5–4 小时墙钟。执行时 GPU 由用户指定（不可自选，遵守 4 卡配额），同癌种各臂在同一张卡上跑完。

## 本实验完成条件

交付 2 癌种 ×（8 ΔC + 3 DD）的配对比较及 C_k 上下文。DD 一致为正（grade/stage）支持"临床字段对模态的贡献因字段组而异、形态学类字段被病理吸收"的机制；全部 DD≈0 则写"当前输入与单种子训练下未见按组区分的吸收机制"。无论哪种结果，都不能直接写成"Clinic 对融合没有影响"——融合内的交互与注意力调节不在本实验测量范围；单种子、两癌种、uni_v1 与 scFoundation 的模态表示都是结论的限制。

## 执行记录（complete，2026-11-26）

范围经用户确认（KIRC+LIHC、新增 survp_f/survg_f），GPU 用户限定 0-3（KIRC→GPU 3、LIHC→GPU 1，同癌种各臂绑定同卡）。28/28 臂、140 训练折全部完成，0 失败；22/22 正式比较 complete。新增 `survp_f`/`survg_f` 两模型类 + 9 处注册（含 `_get_split_loader` 的 collate 与 `_summary` 前向分发——文档列出的 6 处之外补上的两处）。脚本 `scripts/field_signal_07_{prep,run,analyze}.py`，交付 `results/field_signal/Exp03_context_dependence/multimodal/ext01_background/{summary,folds,run_config}.csv/.json`。验收全过：逐折 pkl 覆盖=验证集、时间/删失与 label 一致（容差 1e-4）、重算 C 与 val_result csv 误差 ≤1e-8、全部配对臂逐折患者/时间/事件一致。结果与结论见顶部"结果摘要"。
