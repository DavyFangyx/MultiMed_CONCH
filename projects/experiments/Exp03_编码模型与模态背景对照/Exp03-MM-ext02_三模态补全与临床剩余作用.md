# Exp03-MM-ext02：三模态补全与临床剩余作用

## 结果摘要（complete）

在 **TCGA-KIRC 与 TCGA_LIHC**（slide 级 landmark_0，患者/划分/编码同 ext01，5 折、seed=0、训练口径同 ext01）上，以新增 survpg_f（P+G）为基线，测临床字段组在三模态背景下的增量，指标为**配对折差 ΔC_PG-index**（2000 次患者级配对 bootstrap，每比较重置 rng(0)，ε=0.005 三档语言）。60/60 训练折完成，10/10 正式比较 complete。

| 比较 | KIRC C(PGC_k) | KIRC ΔC_PG [95% 区间] | KIRC 结论 | LIHC C(PGC_k) | LIHC ΔC_PG [95% 区间] | LIHC 结论 |
|---|---|---|---|---|---|---|
| ΔC_PG(full) | 0.7087±0.0880 | +0.0506 [−0.0017,+0.1049] | 证据不足/不确定 | 0.6803±0.0366 | +0.0246 [−0.0187,+0.0705] | 证据不足/不确定 |
| ΔC_PG(stage) | 0.7697±0.0553 | +0.1117 [+0.0455,+0.1732] | 有超过预设界值的增益 | 0.6873±0.0393 | +0.0315 [−0.0106,+0.0762] | 证据不足/不确定 |
| ΔC_PG(grade) | 0.6888±0.0849 | +0.0307 [−0.0195,+0.0821] | 证据不足/不确定 | 0.6713±0.0406 | +0.0156 [−0.0255,+0.0565] | 证据不足/不确定 |
| ΔC_PG(age) | 0.6873±0.1026 | +0.0293 [−0.0196,+0.0772] | 证据不足/不确定 | 0.6490±0.0335 | −0.0067 [−0.0473,+0.0308] | 证据不足/不确定 |
| ΔC_PG(mol) | 0.6830±0.0839 | +0.0249 [−0.0270,+0.0806] | 证据不足/不确定 | 0.6721±0.0298 | +0.0163 [−0.0222,+0.0568] | 证据不足/不确定 |

PG 基线上下文（仅描述，不 bootstrap）：C(PG) KIRC 0.6581±0.0737、LIHC 0.6558±0.0942；C(PG)−C(P)（ext01）：KIRC −0.0265、LIHC +0.0002；C(PG)−C(G)（ext01）：KIRC +0.0888、LIHC +0.1015。

主要结论：KIRC 的 stage 组在三模态背景下仍有超过 ε 的边际增益（+0.112；ext01 中 P 背景 +0.065、G 背景 +0.168）——stage 未被任一模态覆盖，"形态学类被 P 吸收"不延伸到它；KIRC 的 grade（ext01 G 背景 +0.089 有增益）与 LIHC 的 stage（ext01 G 背景 +0.078 有增益）在三模态背景下变为证据不足——与"其信息在 P+G 同时在场时被覆盖"一致；full 与 age/mol 两癌种均证据不足（KIRC full 的 95% 下界 −0.002 已跨入 ε 内，不足以下"有增益"结论）。

执行记录：断点续跑 2026-11-27，8 臂全部 GPU 2（CUDA_VISIBLE_DEVICES=2，KIRC 117.6 min / LIHC 119.2 min，0 失败）；PGC_stage 整臂重跑 5 折覆盖（保证臂内同设备），PGC_grade/age/mol 各新训 5 折；PG/PGC_full 沿用前轮产物（KIRC GPU 0 / LIHC GPU 3）。验收全过：PG↔PGC_k 逐折验证患者/时间/事件逐一相同；pkl 重算 C 与 val_result csv ≤1e-8；患者覆盖与 ext01 一致（无差集）。产物：`results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc/{summary.csv,folds.csv,run_config.json}`。

---

旧编号：字段实验 08。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc)；总导航：[实验总索引](../../实验总索引.md)。

## 命题与范围

仅做 **TCGA_KIRC 与 TCGA_LIHC**。命题：病理（P）与基因组（G）同时在场时，临床字段组还有多少增量预测价值——即 Exp03-MM-ext01 测到的"被 P 吸收"在各组上是否延续到三模态背景。这是用户最初问题（Clinic 对模态融合是否有影响）在三模态下的直接答案，也是Exp03-MM-ext01（基础实验）的第一后续。

本实验只测"相加增量"，不测融合交互（见Exp03-MM-ext03）、不测缺失表征（见Exp03-MM-ext04）、不测注意力（见Exp03-MM-ext05）。不做晚期融合对照、不做门控。

## 模型臂

| 臂 | 模型 | 输入 | 说明 |
|---|---|---|---|
| PG | `survpg_f`（**新增**） | P + G，无临床 | 三模态基线 |
| PGC_full | `survpgc_f`（现有） | P + G + 全部 bank 字段（KIRC 15 / LIHC 33，不传 field_template 即全行） | "临床全部"答案 |
| PGC_k | `survpgc_f` + `--field_template`=组 k | P + G + 组 k | k ∈ {stage, grade, age, mol}，组定义与字段文件**直接复用 Exp03-MM-ext01** 的 `outputs/field_signal/07_modality_background/{ds}/{k}.fields.json` |

每癌种 6 配置 × 5 折 = 30 训练折；两癌种共 **60 个训练折**。

## 新增 survpg_f 模型

`SurvPG_F` = SurvPGC_F 去掉 clinic 分支（GP 分支），以 `models/model_SurvPC_foundation.py::SurvPC_F` 为模板逐行镜像，把 clinic 换成 gene：

- `wsi_projection_net`（1024→256）、`gene_projection_net`（768→256），参数名与 SurvPGC_F 同名层一致
- `cross_attender = MMAttentionLayer(dim=256, dim_head=128, heads=1, residual=False, dropout=0.1, num_pathways=4)`（gene pathway 数 4，同 SurvPGC_F 的 cross_attender1）
- `tokens = cat([gene_embed, wsi_embed], dim=1)`（gene 在前、WSI 在后，与 SurvPGC_F 的 tokens1 一致）
- FF(128)+LN(128) 后聚合：`gene_postSA = mean(mm_embed[:, :4])`、`wsi_postSA = mean(mm_embed[:, 4:])`，`embedding = cat([gene_postSA, wsi_postSA])`（256）→ `to_logits` Linear(256→64)→ReLU→Linear(64→4)
- `forward(x_path, x_omic, return_attn)`；nll_surv 返回 logits；return_attn=True 时返回 `(logits, attn_pathways, cross_attn_genepath, cross_attn_pathgene)`（与 SurvPGC_F 的 cross_attender1 返回命名一致）

注册点（**逐一适配，不改动现有任何模态行为**，参考 Exp03-MM-ext01 已落地的 9 处）：`models/`（新文件）、`utils/core_utils.py`（`_init_model`、`_unpack_data`、`_process_data_and_forward`、`_summary`）、`utils/general_utils.py`（新增 `_collate_survpg_f` + `_get_split_loader` 分支）、`datasets/dataset_survival.py`（`MULTIMODAL_MODALITIES` 集合 + `__getitem__` 分支）、`utils/process_args.py`、`main.py`、`evaluate.py::ANALYZER_MODALITIES`、`dataset_deployment/registry.py::MULTIMODAL_MODALITIES`、`configs/presets.sh`。

数据元组约定（与 survpc_f 同位对齐）：`__getitem__` 返回 `(patch_features, gene_features, label, event_time, c, clinical_data, mask)` 共 7 元；`_collate_survpg_f` 与 `_collate_survpc_f` 同构（item[1] 是 gene 而非 clinic）；`_unpack_data` 中 `data_WSI=data[0]`、`data_omics=data[1]`、mask 取 `data[6]`（沿用 survpc_f 的 `data[6][0,0]==1 → mask=None` 惯例）、`y_disc/event_time/censor/clinical_data_list = data[2..5]`。

## 比较量与判据

每癌种 5 行正式比较（配对折差）：

- `ΔC_PG(full) = C(PGC_full) − C(PG)`
- `ΔC_PG(k) = C(PGC_k) − C(PG)`，k ∈ {stage, grade, age, mol}

另报告上下文行：`C(PG)`（5 折均值±std）与 `C(PG) − C(P)`、`C(PG) − C(G)`（用 Exp03-MM-ext01 的 P/G 值，仅描述，不 bootstrap）。判据：ΔC_PG 行沿用 ε=0.005 三档语言；若 full 有增益而各组均无 → "临床信息分散在各组、单组不足以在三模态背景下显著"；若 stage/grade 在三模态背景下增益消失而 age/mol 仍在 → 与Exp03-MM-ext01 的"形态学类被 P 吸收"一致并延伸到三模态。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。本实验只回答上述命题，不扩展癌种、字段组、模型或时间点。

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；遇到未能按已有用户指令解决的冲突，停止并询问 |
| 生存终点 | 同 Exp03-MM-ext01：slide 级 label `results/labels/{study}__landmark_0_slide.csv`；`survival_months` 为月，`censorship=0` 为事件、1 为删失；不重建结局、不截断随访 |
| 患者 | 与Exp03-MM-ext01 同一批患者；执行时用 filter.log 核对每臂实际覆盖患者与Exp03-MM-ext01 一致（KIRC 350、LIHC 360），差集列出后报告，不补患者、不重分折 |
| 时间口径 | 仅 `landmark_0` |
| 划分 | 原样读取 `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv`；5 折全跑；不重生成 split |
| 随机性 | 训练 `seed=0`，单种子 |
| 编码 | 主线 `prompt`；PGC_k 直接以 `--field_template`（Exp03-MM-ext01 的组文件）训练时切片官方 t0 bank；PGC_full 不传 field_template（全行）；不重编码、不物化新 embedding、不改全局字段表 |
| 模型 | 见上表；clinic 每 token 512 维，token 数 = 组内字段数（full = 全 bank 字段数） |
| 训练 | `max_epochs=12, batch_size=1, opt=radam, lr=0.0005, reg_type=L2, reg=0.001` |
| 损失与调度 | `bag_loss=nll_surv, n_classes=4, alpha_surv=0.5, lr_scheduler=cosine, warmup_epochs=1, weighted_sample=false` |
| checkpoint | `save_best_from_epoch=10`，按现有代码取零基 epoch 10、11 中验证 C 最大者；同分沿用现有最后一次更新规则 |
| 主指标 | `sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]`；风险越大表示越危险 |
| 汇总 | `prefer_val=True`；必须实际存在 5 个验证折结果，不准回退 test；报告 5 折 C 的等权算术均值及样本标准差（ddof=1） |
| 对照量 | 每折配对差 `d_k=C_B,k−C_A,k`；`ΔC=mean(d_0,...,d_4)` |
| 设备 | GPU 仅用用户限定的 **0–3 中空闲卡**（执行时先 nvidia-smi 确认，不抢占或终止他人任务，遵守 4 卡配额）；同一癌种全部臂绑定同一张卡（或同机型），两癌种可用两张卡并行 |
| 运行 | `wandb_mode=disabled`；SurvPGC env python，入口同Exp03-MM-ext01 的 `evaluate.py`；结果根 `results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc/`，日志与失败清单同Exp03-MM-ext01 布局 |

## 区间与结论口径

- 不增加训练次数。对选定 checkpoint 的验证患者预测做 **2000 次患者级配对 bootstrap**，每个比较单独重置 `numpy.random.default_rng(0)`，按 dataset、fold、事件状态和 patient_id 排序后采样；每折内分别对事件患者、删失患者有放回抽取原组人数；同一患者的时间、事件与 A/B 风险一起抽取；每次重新算 5 折 C 和其等权平均差，再取分布的 2.5%、97.5% 分位数，`numpy.quantile(method="linear")`。
- 这是固定预测下、条件于现有训练和 checkpoint 选择的描述性区间，不覆盖重训练波动；不能把 5 折当作 5 个独立样本作显著性检验。bootstrap 不重训。
- 预先固定"实质增益"界值 `ε=0.005`：区间完整落在 `[-ε, ε]` 内，写"当前评估下未见实质增益"；下界大于 ε，写"有超过预设界值的增益"；上界小于 -ε，报告"性能下降"；其余写"证据不足/不确定"。
- 任一原始折或 bootstrap 重采样无可比较生存对，报告具体原因，该比较的区间不验收；不能填 0.5、删掉失败折、只保留有效重采样或改用别的判据。

## 实现与验收约束

1. 先用 `rg` 扫描拟改路径的全部读写方，列出并逐个适配。新增 survpg_f 不改变现有任何模态行为；**改完代码后立即验证**：`python -c "import Clinic_Analyzer.utils.core_utils as c; assert 'survpg_f' in c.ANALYZER_MODALITIES"` 且 survpc_f/survgc_f/survpgc_f 冒烟前向不受影响（可与Exp03-MM-ext04 的 Agent 以"survpg_f 已注册 + 全模态 import 干净"为交接信号）。
2. 运行前记录：每组字段顺序、bank SHA256 指纹（沿用 bank_fp 校验）、模型参数、环境、实际执行命令、每折患者 ID/人数/事件数。已有缓存仅在输入、字段顺序、参数、5 折和预测产物均匹配时复用。
3. 必须核对全部输入 ID 唯一、时间与风险有限、标签取值合法。每折 PG/PGC 验证患者、时间、事件逐一相同（PG 与 PGC_k 配对核验，同Exp03-MM-ext01 口径）；缺文件、长度/人数不符、重复 ID 均报告，不补齐、不截断、不伪造。
4. bootstrap 使用 `split_{fold}_results_val.pkl` 中所选 checkpoint 的患者风险；须覆盖该折全部验证患者。逐折重算 C 与 `val_result_fold{fold}.csv` 的 `val_cindex` 误差不超过 `1e-8`。
5. 最小交付：`summary.csv`（10 行正式比较的两臂 C 均值/标准差、ΔC、95% 区间及结论 + PG 上下文行）、`folds.csv`（逐折 C、配对差、人数和事件数）、`run_config.json`（输入指纹、参数、差集及可复跑命令）；原始预测/checkpoint/日志沿用评估器产物。
6. 只实现完成本实验所必需的执行入口；不另建搜索框架或图表工程。最终汇报用 `complete / partial / blocked`，附真实运行及验收命令的原始输出；有失败则修代码或报告阻塞，不降低验收标准。

## 时间预算与 GPU

- 参考 Exp03-MM-ext01 实测：survpc_f ≈ 24–27 min/5 折；survpgc_f（双注意力）估计 ≈ 35–50 min/5 折，PGC_full（15/33 token）略高；PG ≈ 25–30 min。
- 每癌种 ≈ 3.5–4.5 GPU 小时顺序；两癌种两张卡并行 ≈ 4–5 小时墙钟。GPU 执行前先检查 0–3 空闲情况，与Exp03-MM-ext04 的 Agent 协商分卡（互不抢占）。

## 本实验完成条件

交付 2 癌种 × 5 行 ΔC_PG 配对比较及 PG 上下文。若 ΔC_PG(stage)/ΔC_PG(grade) 无实质增益而 Exp03-MM-ext01 中它们在 G 背景上有增益 → 与"这些组的信息在 P+G 在场时已被覆盖"一致，即临床在融合中的边际作用集中于未被任一模态覆盖的组（预期 age/mol）。若 ΔC_PG(full) 有增益而各组均无 → 写"临床信息分散、整体联合才有边际作用"。结果仍受单种子、两癌种、uni_v1/scFoundation 表示限制；"无增益"不等于"临床对融合没有影响"（交互与注意力调节见 11/13）。
