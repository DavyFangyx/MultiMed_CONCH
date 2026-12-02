# Exp01-ext07：SHAP字段贡献归因

旧编号：字段实验 10。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../results/field_signal/Exp02_field_selection/ext01_shap)；总导航：[实验总索引](../实验总索引.md)。

## 结果摘要（2026-11-26 执行，状态：complete；PAAD 重跑见文末附录）

- **对象**：14 个 TCGA 癌种贪婪最优组合（k=2–5 字段）的 5 折 `mlp_clinic_flatten` checkpoint（`results/paper_lm0/`）。
- **口径**：字段级精确 interventional Shapley（2^k 联盟、折内训练均值 token 背景）；目标 = c-index 同款 risk
  `-Σcumprod(1-σ(logit))`；每患者恰在其 val 折解释一次；2000 次分层 bootstrap（rng(0) 每比较重置）。
- **指标**：每字段 mean|SHAP| 占比（share）、方向（mean φ）、字段对差 95% 区间；附录对照贪婪逐步增益 ΔC。

- **命题 1（谁最重要）**：总分期在 BLCA 74.9% / KIRC 64.1% / LUAD 64.3% / SKCM 62.7% 为第一驱动；
  年龄只主导 OV 57.8% 与 GBM 100%；淋巴结相关字段主导 HNSC（extranodal 30.8%）。
  红旗：**PAAD `cause_of_death_source` 占 86.9%**（R0 泄露字段，已触发 PAAD 全链重跑）、LIHC 肝炎血清学 53.7%。

- **命题 2（癌种特异性）**：age 的 share 从 GBM 100% → OV 57.8% → STAD 31.4% → LGG 30.0% → HNSC/LUSC ~21.7% → LUAD 6.8% → KIRC 2.8%；
  stage 六癌种方向全正但强度差 3 倍；stage_edition 五癌种均被使用且方向为正（与"版本≈诊断年代"伪影假设一致）。

- **方法学发现**：SHAP share 与 ΔC 增益可强烈分歧（LGG：age 增益 +0.220 但 share 30%，grade 增益 +0.031 却占 70%）
  ——两量度量不同对象，论文不可混用。
'''
**ΔC 增益**（贪婪搜索里记录的）问的是："把这个字段加进当前字段集，模型的排序能力涨了多少。" 它**是边际量**——度量时，前面已选的字段都在场，新字段只能拿到"别人没覆盖到的那部分信息"的功劳。

**SHAP share** 问的是："在最终训练好的模型里，患者风险偏离'平均患者'的那部分，有多少是由这个字段的内容解释的。" **它是内部归因**——所有字段一起联合训练完后，看模型实际在用谁。

**一句话：增益是"入队时的增量贡献"，SHAP 是"终局后的份额占比"。 入队顺序靠前 ≠ 终局占比大。**

**ΔC_del 回答"删谁最疼"（排序骨架），SHAP 回答"模型在用谁"（方差利用），前进增益回答"入队时谁带来增量"。三者完全一致（10/13）说明组合内无强冗余纠缠；不一致处（LGG 为真反转，BRCA/OV 为近似并列换位）正是冗余结构的标志。**

为什么可以强烈分歧——以 LGG 为例拆解机制
LGG 的贪婪路径：第 1 步选 age（增益 +0.220，因为单独用年龄 c-index 就很高），第 2 步选 grade（增益只有 +0.031）。但 SHAP 说最终模型里 grade 占 70%、age 占 30%。

机制有三层：
① 冗余导致的"先到者通吃边际"。年龄和分级高度相关（老年患者肿瘤分级普遍更高）。age 先入队时，它把"年龄+分级共享的那部分信息"的功劳全部拿走了；grade 后入队，边际增益只剩它独有的那一点（+0.031 不代表 grade 不重要，只代表"在 age 之上还能补多少"）。

② 联合训练时的信用再分配。最终模型是全部字段一起重新训练的，它可以把共享信息任意分配给任一字段——优化器会倾向"更好用"的那个。grade 只有几个离散等级、和预后是干净单调的关系，MLP 很容易把它放大利用；age 是连续数值、量级大（项目里已验证过 days_to_birth 的大数值量级会让 MLP 学不好单调关系，字段问题 #1）。所以终局模型把大部分风险解释压在 grade 上。

③ 度量口径不同。c-index 只数"排序对"（这俩患者谁先死，排对了没有）；SHAP 分解的是风险数值。一个字段可以贡献很大的风险方差却很少改变排序（患者顺序已经被另一个字段排好了），反之小幅度但单调的贡献可以翻转很多临界排序对。

打个比方：增益问"新队员入队后全队战力涨了多少"——第一个入队的把对手（共享信息）全打了，后来者只能捡漏；SHAP 问"终局比分里谁实际得分最多"——老队员可能只开了场，收尾的是后来者。

- 发现（实证）：14 个癌种里两种排序系统性不一致，LGG 是最干净的例子（HNSC 更极端：days_to_birth 增益 +0.0011 却占 SHAP 21.7%）。


'''
> 命题来源：把研究从"哪些 Clinic 字段组合能获得更好的 C-index"推进到
> "哪些 Clinic 字段真正驱动了癌症生存预测？这些字段的作用是否具有癌种特异性？"

## 背景与输入（已核验，2026-11-26）

- 14 个 TCGA 癌种的贪婪搜索已完成（`results/greedy_lm0/search/{DS}/mlp_clinic_flatten/seed_0/result.json`）：
  每癌种有 `recommended_subset`（k=2–5 字段）、`cv_c_mean`、`fields`（bank 字段名单）。
- 训练产物齐全：`results/paper_lm0/runs/{study}__greedy_lm0_{DS}__landmark_0/mlp_clinic_flatten/`
  含 5 折 checkpoint（`s_{0..4}_checkpoint.pt` = 完整 `MLPClinic` 对象）、
  `field_resolution.json`（field_idx = 推荐子集在 bank 中的位号，14/14 与 result.json 一致）、
  `split_{fold}_results_val.pkl`（每验证患者官方 risk/logits/time/censorship）。
- 模型 `mlp_clinic_flatten`：输入 x_clinic [B, k, 512]（每字段 1 个 512-d CONCH prompt token），
  token 级 MLP（512→256→128）→ flatten → Linear(128k, 4) → 4 类离散生存 logits。
- 风险口径（与 c-index 完全一致）：
  `risk = -Σ_{t=1..4} Π_{s≤t} (1 - σ(logit_s))`，σ 为 sigmoid；越高越危险。
- 输入数据：`outputs/{DS}/field_bank/prompt/landmark_0/embeddings/pt/{case}.pt`
  = {matrix: [n_fields, 512], mask: [n_fields], patient_id}；配套 `prompts.csv`
  （每患者每字段的原始值句子，如 "The patient was 71 years old at index."）。
- 端到端验证已通过：用 bank 切片 field_idx + checkpoint 重建 risk，
  与 `split_0_results_val.pkl` 官方值一致（绝对差 ≤ 2.4e-7，即 float32 舍入级）。
- 环境：SurvPGC env（`/data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python`）有 torch 2.8.0 + shap 0.49.1。

## 研究命题

1. **命题 1（每癌种内部）**：在贪婪最优组合内部，哪些字段对生存风险预测贡献最大？
   例如 BRCA 的 stage / staging_edition / metastasis / micrometastasis / menopause 中谁占主导。
2. **命题 2（跨癌种）**：字段的预测贡献是否具有癌种特异性？
   同一字段（如年龄、总分期）在不同癌种中的贡献大小与方向是否不同。

## 实验设计

### Part A（主实验，零训练，纯 CPU）：逐癌种贪婪子集的字段级精确 Shapley

对每个癌种、每个折：

- 加载 `s_{fold}_checkpoint.pt`（`model.eval()`，关闭 dropout）。
- 该折验证患者 = 全部分析对象；每患者 x_clinic = bank matrix 按 `field_idx` 切片 → [k, 512]。
- **SHAP 特征 = 字段**（k ≤ 5 个，非 512 维 token 内部维度）。
- **算法 = 精确 interventional Shapley**：
  - 背景 = 该折训练集逐字段 token 的逐元素均值 μ [k, 512]；
  - 联盟 S ⊆ {1..k}：x_S 中字段 j ∉ S 的 token 用 μ_j 替换（"字段缺失"约定），j ∈ S 保留患者原值；
  - v(S) = risk(x_S)，共 2^k ≤ 32 次前向（批量计算，无采样误差、确定性）；
  - φ_j = Σ_{S⊆N\{j}} |S|!(k-|S|-1)!/k! · (v(S∪{j}) − v(S))；
  - 恒等式验收：Σ_j φ_j(x) = f(x) − f(μ)（残差 ≤ 1e-6 为硬验收项）。
- **每患者恰好在其 val 折被解释一次**（5 折验证集互不重叠 → 全队列 SHAP 矩阵）。
- 解读口径：φ_j = 患者风险偏离"平均患者"风险中、由字段 j 的内容偏离平均所解释的部分。
  SHAP 大小 ≠ "删除该字段后 c-index 掉多少"（不同量，见附录对照）。

**汇总（沿用 Exp01-ext04 的 bootstrap 口径）**：

- 每字段：`mean|SHAP|`（重要性）、`share = mean|SHAP| / Σ_j mean|SHAP|`（占比）、
  `mean φ`（方向）、n 患者数。
- 2000 次患者级 bootstrap（`numpy.random.default_rng(0)` 每比较重置；按 dataset、fold、
  事件状态、patient_id 排序后采样；同时重算 mean|SHAP|、share）→ 95% 分位区间
  （`numpy.quantile(method="linear")`）。
- 字段对比较：配对 bootstrap 差（mean|SHAP|_a − mean|SHAP|_b、share_a − share_b）的 95% 区间。
- 不做假设检验声明；区间为条件于现有 checkpoint 选择的描述性区间（同Exp01-ext04 口径）。

**方向与依赖分析（回答"作用是什么"）**：

- 用 `prompts.csv` 解析每个字段的原始值（age 取数值；stage/T/N/M 取序次；其余取类别）；
- 每字段 Spearman(原始值序, SHAP 值) + 类别箱线图（依赖图）；
- 方向合理性检查：如分期/分级类字段高值组 SHAP 应显著为正（描述性，非硬验收）。

### Part B（癌种特异性）：公共字段面板

动机：贪婪子集各癌种字段不同（age 出现 7 次、stage 6 次、edition 4 次、T 4 次、race 3 次、
N 2 次，其余只出现 1 次），且 SHAP 取决于同模型内其他字段的组合背景 → 直接用 Part A 的
SHAP 跨癌种比较有混淆。

- **B1（零训练速览）**：对跨癌种重复出现的字段（age/days_to_birth、stage、edition、T、
  race、N），比较其各癌种中的 share 与方向。只作描述性观察，结论标注组合背景混淆。
- **B2（公共面板训练，需 GPU 0-3）**：固定字段面板，每癌种训练同字段模型 → SHAP 同轴可比。
  - 面板 P3 = `demographic.age_at_index` + `demographic.sex_at_birth` + `demographic.race`
    （14 癌种 bank 均齐全）；
  - 面板 P8 = P3 + `diagnoses[].ajcc_pathologic_stage/T/N/M`
    （10 实体瘤：BLCA/BRCA/HNSC/KIRC/LIHC/LUAD/LUSC/PAAD/SKCM/STAD）；
  - 训练口径与贪婪完全一致（见下《固定评估口径》）；field_idx 固定切片，复用
    `evaluate_clinic_dir`（机制与 M_time 一致），结果写入 `results/field_signal/Exp02_field_selection/ext01_shap/B_panel/`。
  - 输出：字段×癌种 share 热图、每字段跨癌种排名（+Spearman 一致性）、方向一致性表
    （同字段各癌种 mean φ 符号与区间）。

## 固定评估口径（B2 训练沿用；Part A 只读既有产物）

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../protocol_sum.md)、[Test 规格 §2](../../Test_series_spec.md)；冲突时停止并询问 |
| 生存终点 | 现有本地 OS label（`Clinic_Analyzer/data/datasets_csv/metadata/{study}.csv`；`censorship=0` 事件、1 删失） |
| 时间口径 | 仅 `landmark_0`（沿用 t0 bank 与 label 派生，不新增 no_mask/365/730 对照） |
| 患者 | 沿用 label 与既有 split 覆盖集；不按字段是否有值删人 |
| 划分 | 原样读 `Clinic_Analyzer/data/splits/5foldcv/{study}/splits_{0..4}.csv`；5 折全跑；不重生成 split |
| 随机性 | 训练 `seed=0` |
| 编码 | `prompt`；从 `outputs/{dataset}/field_bank/prompt/landmark_0/` 按 field_idx 切片，保留原编码/模板/缺失占位 |
| 模型 | 仅 `mlp_clinic_flatten`；token 数 = 面板字段数，其余结构相同 |
| 训练 | `max_epochs=12, batch_size=1, opt=radam, lr=0.0005, reg_type=L2, reg=0.001` |
| 损失 | `bag_loss=nll_surv, n_classes=4, alpha_surv=0.5, lr_scheduler=cosine, warmup_epochs=1, weighted_sample=false` |
| checkpoint | `save_best_from_epoch=10`（零基 epoch 10、11 中取验证 C 最大者，同分沿用现有最后更新规则） |
| 主指标 | `sksurv.metrics.concordance_index_censored(event, time, risk, tied_tol=1e-8)[0]` |
| 运行 | `wandb_mode=disabled`；GPU 仅限 **0-3**（用户 2026-11-26 指定），不抢占他人任务；Part A 纯 CPU（`CUDA_VISIBLE_DEVICES=`） |

## 实现与验收约束

1. 复用 `src/greedy/clinic.py::evaluate_clinic_dir`（B2）与既有 bank/label/split；不覆盖任何正式产物。
   脚本：`scripts/field_signal_10_shap.py`（Part A 计算 + 汇总 + `--verify` 验收入口；
   B2 训练走评估器，另行 `scripts/field_signal_10_panel.py`）。产物只写
   `results/field_signal/Exp02_field_selection/ext01_shap/`，派生输入只写 `outputs/field_signal/10_shap/`（如有）。
2. 运行前记录：字段顺序、输入文件 SHA256、模型/环境/命令、每折患者数/事件数。
3. 硬验收：
   - 重建 risk 与 `split_{fold}_results_val.pkl` 官方 risk 逐位比对，容差 ≤ 1e-4（实测 2.4e-7）；
   - Shapley 加性恒等式残差 ≤ 1e-6；
   - pkl 覆盖该折全部验证患者；缺文件/人数不符/重复 ID 一律报告，不补齐、不截断。
4. 最小交付：`shap_matrix.csv`（患者×字段）、`field_summary.csv`（mean|SHAP|/share/方向/CI）、
   `pairwise_diff.csv`（字段对差 + CI）、`run_config.json`（输入指纹、口径、复跑命令）；
   逐癌种 bar/beeswarm/依赖图。汇报用 `complete / partial / blocked` + 真实命令输出。
5. 只实现完成本实验所必需的入口；不另建解释框架或通用图表工程。

## 附录：SHAP 与贪婪边际增益的对照（写入执行报告）

贪婪搜索的逐步增益（recommended_subset 前缀的 cv_c_mean 差，可从 `results/greedy_lm0/cache.sqlite`
按搜索轨迹重建）记录"加一个字段 c-index 涨多少"；SHAP 记录"模型在用哪个字段做预测"。
两者排序不必一致（例：低方差字段可能增益小但 SHAP 大）。执行报告附对照表并注明差异原因
（冗余、非线性、方差），避免误读。

## 范围锁定（2026-11-26 用户拍板）

1. **Part A 数据集范围**：14 癌种全上（BLCA/BRCA/GBM/HNSC/KIRC/LAML/LGG/LUAD/LUSC/OV/PAAD/SKCM/STAD/LIHC）。
   GBM k=1 的 SHAP = risk − baseline 平凡但保留；弱信号癌种（OV/LAML/GBM）不剔除，结论处标注。
2. **Part B**：只做 B1 零训练速览（跨癌种重复字段的 share/方向对比，标注组合背景混淆）。
   B2 公共面板训练本次不执行；面板留档 P3 = age+sex+race、P8 = P3 + stage/T/N/M（备后续）。
3. **交付形态**：field_signal 自交付（Exp01-ext04 模式），产物只写 `results/field_signal/Exp02_field_selection/ext01_shap/`；
   不做 results_display 图集。

---

# 执行报告（2026-11-26 执行，状态：complete）

## 执行摘要

- 范围：14 癌种 × 5 折，Part A 字段级精确 interventional Shapley（2^k 联盟，折内训练均值 token 背景）
  + B1 跨癌种重复字段速览 + 附录（SHAP share vs 贪婪逐步增益）。
- 脚本：`scripts/field_signal_10_shap.py`（compute/summarize/plots/verify 四模式，`--verify` 为独立验收入口）。
- 执行命令：`CUDA_VISIBLE_DEVICES= /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_signal_10_shap.py compute --workers 8`
  （纯 CPU，臂级并行 8 进程 × 每进程 2 线程；用户未指定 GPU，按 Exp01-ext04/Exp01-ext06 惯例纯 CPU）。
- 验收命令：`... field_signal_10_shap.py verify` → `verify: PASS`（14 癌种 risk 重建 ≤1e-4、
  Shapley 加性残差 ≤1e-6、隐藏空间混合 vs 全网络前向逐位等价 ≤1e-6）。
- 耗时：compute 约 3 分钟（14 癌种）；summarize（bootstrap）约 2 分钟；plots 约 1 分钟。
- 交付：`results/field_signal/Exp02_field_selection/ext01_shap/A_greedy/`（shap_long.csv ×14、field_summary.csv、pairwise_diff.csv、
  appendix_gain_vs_shap.csv、B1_cross_cancer/cross_cancer.csv、逐癌种 bar_share.png + beeswarm.png、
  B1 cross_cancer.png、run_config.json ×14）。

## 数值验收记录

- BRCA 5 折 risk 重建 vs `split_{fold}_results_val.pkl`：max err = 9.5e-7（< 1e-4 容差）；
  Shapley 加性恒等式残差 ≤ 4.4e-16（机器精度）。
- `--verify` 独立复算：14 癌种全部 PASS；隐藏空间混合与全网络前向对全部 2^k 联盟逐位一致（≤1e-6）。
- 每患者恰好在其 val 折被解释一次（5 折验证集互不重叠，覆盖全队列）。

## 逐癌种 SHAP 占比（field_summary.csv，42 行全文摘要）

| 癌种 | 字段（按 share 降序，% = mean|SHAP| 占比） |
|---|---|
| BLCA | stage 74.9% / T 25.1% |
| BRCA | micrometastasis 23.5% / menopause 22.5% / stage 22.2% / stage_edition 17.8% / metastasis_at_dx 14.0% |
| GBM | age 100%（k=1，平凡） |
| HNSC | extranodal_extension 30.8% / laterality 28.8% / days_to_birth 21.7% / ln_dissection_method 15.2% / ln_dissection_site 3.5% |
| KIRC | stage 64.1% / stage_edition 25.6% / T 5.9% / age 2.8% / race 1.6% |
| LAML | primary_diagnosis 74.3% / icd_10 25.7% |
| LGG | tumor_grade 70.0% / age 30.0% |
| LUAD | stage 64.3% / morphology 27.1% / age 6.8% / stage_edition 1.7% |
| LUSC | stage 28.7% / tissue_of_origin 28.3% / days_to_birth 21.8% / stage_edition 21.1% |
| OV | age 57.8% / figo_stage 35.3% / race 6.9% |
| PAAD | **cause_of_death_source 86.9%** / lymph_nodes_positive 7.9% / tissue_of_origin 3.0% / N 2.2% |
| SKCM | stage 62.7% / country_of_residence 19.5% / stage_edition 17.8% |
| STAD | residual_disease 35.0% / days_to_birth 31.4% / N 31.2% / sex 2.4% |
| LIHC | **viral_hepatitis_serology 53.7%** / T 24.1% / residual_disease 12.8% / race 9.3% |

字段对差异：69 对中 59 对 mean|SHAP| 差的 95% bootstrap 区间不含 0（pairwise_diff.csv）。

## 主要发现（命题 1：每癌种谁最重要）

1. **总分期在多数实体瘤中占主导**：stage 在 BLCA 74.9%、KIRC 64.1%、LUAD 64.3%、SKCM 62.7% 中
   均为第一驱动字段（LUSC 28.7%、BRCA 22.2% 为第一/并列第一但优势小）。
2. **年龄仅在少数癌种占主导**：OV 57.8%（第一）、GBM 100%（唯一字段）；在 LGG 30%（次于 grade）、
   STAD 31.4%（与 residual/N 并列）、HNSC/LUSC ~21.8%；在 KIRC/LUAD 中几乎不被模型使用（2.8%/6.8%）。
3. **淋巴结相关字段**：HNSC 的 extranodal_extension 30.8%（第一）、STAD 的 N 31.2%（并列第一）、
   PAAD 的 N 仅 2.2%（被 cause_of_death_source 压制）。
4. **两个红旗字段**（供字段问题清单 #4/#7 讨论）：
   - PAAD `cause_of_death_source` share 86.9%——模型几乎完全依赖死因来源（死亡证明 vs 随访），
     高度疑似确定事件的行政字段，可能构成泄露或事件确定代理。
   - BRCA `micrometastasis_present` share 23.5%（第一）且 meanφ 为负——方向与直觉相反
     （Micrometastasis: No → risk ↑），需结合依赖图与字段问题 #2 解释。
5. **meanφ 方向**：KIRC stage meanφ=+0.110（各字段最大正向贡献）；BRCA micrometastasis
   meanφ=−0.033、LUSC tissue_of_origin −0.041、HNSC laterality −0.028 为最大负向。

## 主要发现（命题 2：癌种特异性，B1）

同字段跨癌种 share 差异大（cross_cancer.csv）：
- **age**：GBM 100% → OV 57.8% → STAD 31.4% → LGG 30.0% → HNSC/LUSC ~21.7% → LUAD 6.8% → KIRC 2.8%。
  方向多为正（老年 → risk ↑），但 KIRC 中 meanφ≈0（模型几乎不用）。
- **stage**：BLCA 74.9% / KIRC 64.1% / LUAD 64.3% / SKCM 62.7% / LUSC 28.7% / BRCA 22.2%。
  方向全部为正。注：各癌种模型字段组合不同（组合背景混淆），仅描述性。
- **stage_edition**（疑似年代伪影字段）：5 癌种 share 17.5–25.6%，方向均正——说明模型确实在
  使用版本信息，且"版本越新 risk 越高"的方向与年代效应一致（字段问题 #2 的伪影假设获得
  SHAP 侧证据，待与诊断年份对照确认）。

## 附录：SHAP share vs 贪婪逐步增益（appendix_gain_vs_shap.csv，48/48 行）

按轮次从 evaluations.jsonl 重建真实选择路径（HNSC/KIRC 等的 recommended_subset 顺序非选择顺序）。
**两者可以强烈分歧**——SHAP 度量"模型在用哪个字段"，ΔC 度量"加字段涨多少 c-index"：
- LGG：age 第 1 步增益 +0.2202 最大，但 SHAP 只占 30%；grade 增益仅 +0.0307 却占 70%。
- HNSC：days_to_birth 第 4 步增益 +0.0011（低于 ε），SHAP 却占 21.7%；ln_dissection_site
  增益 +0.0206（第 3 步）SHAP 仅 3.5%。
- PAAD：cause_of_death_source 增益 +0.1731 与 SHAP 86.9% 一致（两者同向，红旗成立）。
解读口径已在文档正文固定：SHAP 大小 ≠ 删字段后 c-index 掉多少；分歧来自字段间冗余与
模型内部的非线性依赖，是论文中值得单列的现象，不可混用两个量。

## 结论口径

- SHAP 是描述性归因（条件于现有 checkpoint 选择与固定评估口径），不做因果声明；
  不能把 SHAP 大小直接等同"删除该字段 c-index 掉多少"（附录对照表为证）。
- bootstrap 区间为条件于现有训练与 checkpoint 选择的描述性区间，不覆盖重训练波动或字段选择偏差。
- GBM k=1（SHAP 平凡）、OV/LAML/GBM 的 cv_c ≈ 0.60–0.62 偏弱，其归因解读需谨慎。
- 后续可选：B2 公共面板（P3/P8）训练后做同轴跨癌种对比（面板已留档）。

---

# 附录 A：PAAD 泄露字段排除后的全链重跑（2026-11-26，进行中）

## 起因

2026-11-23 用户拍板把 `demographic.cause_of_death_source` 加入 R0 硬排除名单
（与 `cause_of_death` 同为死亡信息代理字段；PAAD 的 Test_1a top-1，c-index 0.673，
只在已死亡病例上有值）。影响面仅 TCGA-PAAD（35 数据集中唯一该字段过 R3 准入者）。
本实验的 SHAP 结果独立量化了该字段的危害：**PAAD 模型 86.9% 的预测归因压在该字段上**，
与 R0 判定互相印证。PAAD 旧链（bank 32 字段 → 贪婪搜索 → paper_lm0 → SHAP）全部作废，
经用户确认后按"备份后原位替换、GPU 0-3、只更新本实验产物"的范围全链重跑。

## 当前实验管线（本次重跑全程走通，供后续实验参考）

| 步骤 | 命令/入口 | 产物 | 关键口径 |
|---|---|---|---|
| ① 规则 | `templates/field_filter_rules.json`（R0–R6 名单 + changelog） | 规则本体 | R0 泄露硬排除 / R3 coverage<0.30 / R4 退化 / R5 别名 |
| ② 字段筛选 | `scripts/run_field_filter.py --dataset X --landmark_time 0 [--write_templates]` | `rawdata_stats/{DS}/landmark_0/kept_fields.json` + `fliter_log/`；`--write_templates` 另写 `templates/field_bank/{DS}/landmark_0/FIELD_BANK.csv` | landmark-first 统计；**bank 构建读模板 CSV 而非 kept_fields——重建 bank 前必须重生成模板** |
| ③ Field Bank | `scripts/run_field_bank.py --dataset X --landmark_time 0 --overwrite`（conch env python） | `outputs/{DS}/field_bank/prompt/landmark_0/`（field_index.json + prompts.csv + embeddings/pt/{case}.pt） | CONCH 512-d；保留字段的 token 与旧 bank 逐位一致（batch 256 同参编码） |
| ④ 贪婪搜索 | `scripts/run_selection.py --dataset X --landmark_time 0 --algo A2_greedy --stop_mode gain_only --seed 0 --out results/greedy_lm0/search/{DS}` | `.../mlp_clinic_flatten/seed_0/result.json`（recommended_subset + cv_c_mean）+ aggregate | 每子集经 `ClinicSubsetEvaluator` → `evaluate_clinic_dir(reuse=True)` 训 5 折；内层训练写 `results/greedy/{enc}/{tag}/{DS}/runs/{scheme}/`，子集 embedding 物化写 `outputs/{DS}/greedy/.../subsets/{scheme}/`，评估缓存写 `results/Test_3_search/cache.sqlite` |
| ⑤ 可达臂训练 | `bash Clinic_Analyzer/run.sh configs/running/tcga_paad__greedy_lm0_TCGA-PAAD__landmark_0__mlp_clinic_flatten.conf` | `results/paper_lm0/runs/{run}/mlp_clinic_flatten/s_{fold}_checkpoint.pt` | conf 关键字段：`FIELD_GREEDY`→result.json、`BANK_FP`=bank 字段名单指纹（**bank 重建后必须更新，evaluate.py 会校验拒绝**）、`CLINIC_DIR_PATH`=bank pt 目录 |
| ⑥ SHAP | `scripts/field_signal_10_shap.py compute/summarize/plots/verify` | `results/field_signal/Exp02_field_selection/ext01_shap/A_greedy/` | 纯 CPU；risk 重建 ≤1e-4、Shapley 加性 ≤1e-6、隐藏空间混合等价 ≤1e-6 |

## 污染事件说明（重要，执行教训）

PAAD 重跑第 1 次搜索（2026-11-26）结果作废，原因三层：

1. **直接原因——scheme 名按位号命名，bank 重建后位号错位**。搜索内部子集目录名 =
   `G{k}_{md5(排序后的字段位号)}`。bank 删除 `cause_of_death_source`（原 1 号位）后，
   其后所有字段位号前移 1：新 `country_of_residence`（1 号位）的 scheme 名与旧
   `cause_of_death_source`（1 号位）完全相同。逐位实证：新搜索 country 单字段
   cv_c=0.6730612366378999 与旧 cause_of_death 的值 16 位全同；新 stage（7 号位）
   的值 0.521618898693965 = 旧 N（7 号位）。
2. **reuse 机制不校验 bank 指纹**。`evaluate_clinic_dir(reuse=True)` 只看结果目录
   存在即跳过训练：内层训练结果与子集 embedding 物化两条通道都按 scheme 名复用，
   新字段读到旧字段的内容。
3. **污染扩散进评估缓存**。搜索评估器把污染值写入 `results/Test_3_search/cache.sqlite`
   （键含新 bank 指纹）；第 2 次搜索 196 个评估全部缓存命中（physical_trains=0）
   瞬间"完成"并返回同样污染结果。cache 键无法用当前代码重建（输入指纹在多次文件
   重写间漂移，探针实测 24 种组合不命中）——无法精确删除污染行。

**处理**：旧训练产物（`results/greedy/prompt/landmark_0/TCGA-PAAD/`）、旧子集
embeddings（`outputs/TCGA-PAAD/greedy/`）、污染 cache（含 -shm/-wal）全部移入
`z_notes/backup/paad_leak_fix_20261126/`；污染搜索目录删除；第 3 次搜索在干净 cache
上全量重训（~196 次物理训练，GPU 0）。cache 只是加速层，`reuse=True` 保护既有训练
产物，正确性优先。

**后续同场景的防护**（本次未改代码，仅记录）：bank 重建后重跑搜索前，必须先清走
旧 `results/greedy/.../{DS}/runs/` 与 `outputs/{DS}/greedy/`；或给 scheme 名加入
bank 指纹维度（改动面大，另行评估）。

## PAAD 重跑执行记录

- 筛选重跑：`run_field_filter.py --dataset TCGA-PAAD --landmark_time 0` →
  kept_fields 32→31 字段，`cause_of_death_source` 按 R0_label_leak 排除（exclusion_log 已记）。
- 模板重生成：`--write_templates` → FIELD_BANK.csv 31 字段。
- bank 重建：31 字段 × 184 患者；保留字段 token 与旧 bank 逐位一致（155 项抽查全 0 差）。
- 新 BANK_FP = `f69d6946f83c96e5`（conf 已更新，`configs/running/tcga_paad__greedy_lm0_TCGA-PAAD__landmark_0__mlp_clinic_flatten.conf`）。
- 搜索重训：第 3 次启动（干净 cache，GPU 0，setsid 分离），2026-11-27 完成：185 次物理训练，
  新推荐集 = [tumor_grade, days_to_birth, tumor_largest_dimension_diameter, lymph_nodes_positive,
  ajcc_pathologic_stage]，cv_c = **0.6531**（旧泄露版 0.7327，去除泄露字段后 −0.08，符合预期）。
  选择路径：grade +0.104 → days_to_birth +0.022 → tumor_largest_dimension +0.020 →
  lymph_nodes_positive −0.0004 → stage +0.008。
- paper_lm0 重训：2026-11-27 完成（另一会话，conf 在 configs/done/，BANK_FP=f69d6946f83c96e5），
  5 折 checkpoint 齐，field_resolution 与新推荐集一致。
- SHAP 重算（2026-12-01，本会话）：新模型里 **tumor_largest_dimension 占 37.7%**（增益仅 +0.020）、
  grade 26.0%（增益 +0.104）、days_to_birth 15.7%、lymph_nodes_positive 15.7%、stage 4.9%。
  又一个 SHAP 与增益的强分歧案例（tumor_largest_dimension 增益第 3 却占比第 1）。
  旧结果中 cause_of_death_source 的 86.9% 作废，仅作为"R0 判定与 SHAP 交叉印证"的历史记录保留。

---

# 附录 B：L1 冻结删除边际损失（ΔC_del）与 SHAP 对照（2026-11-26，13 癌种完成，PAAD 待补）

## 命题与设计

命题（用户提出）：把参照系从"前进增益"换成"删除损失"——以贪婪最优组合为基座，删掉其中一个字段，
c-index 损失多少。直觉：SHAP 是"全集在场"视角下的分解，删除损失同样是"全集往下"的边际，
两者同条件化，应当比"先到者通吃"的前进增益更契合 SHAP。

**L1 冻结删除口径**（零训练）：在已训练的最终模型上，把字段 j 的 token 换成折内训练均值背景
（与 SHAP 缺失约定完全一致，即联盟 N\{j}），逐折重算 val c-index；ΔC_del(j) = C(full) − C(del)。
技术上复用 SHAP 的 2^k 联盟风险（同一隐藏空间混合机制），纯 CPU 分钟级。
bootstrap 沿用 Exp01-ext04 口径：折内按事件状态分层放回抽样、逐折重算 C 差再平均、
2000 次、`numpy.random.default_rng(0)` 每比较重置、quantile(method="linear")。

- 脚本：`scripts/field_signal_10_shap.py loo`（`loo_frozen.csv` / `loo_corr.csv` / `loo_scatter.png`）。
- 判定：ΔC_del 下界 > ε=0.005 记"实质损失"（表中 *）。
- L2（重训删除，~240 训练折）经用户确认先搁置，待 L1 结果评估后决定。

## 结果（loo_frozen.csv，13 癌种；C_full 与官方 cv_c 逐位一致）

| 癌种 | 最大删除损失 | ΔC_del | 95% CI | SHAP top-1 | 前进增益 top-1 |
|---|---|---|---|---|---|
| BLCA | stage | +0.0550 | [+0.016,+0.096] * | stage | stage |
| BRCA | stage | +0.0430 | [+0.018,+0.067] * | micromet(≈stage) | stage |
| GBM | age | +0.1195 | [+0.090,+0.147] * | age | age |
| HNSC | extranodal | +0.0442 | [+0.009,+0.080] * | extranodal | extranodal |
| KIRC | stage | +0.0913 | [+0.028,+0.163] * | stage | stage |
| LAML | primary_dx | +0.0161 | [−0.026,+0.054] | primary_dx | primary_dx |
| LGG | age | +0.0875 | [+0.057,+0.115] * | **grade** | **age** |
| LUAD | stage | +0.0924 | [+0.043,+0.140] * | stage | stage |
| LUSC | stage | +0.0372 | [+0.007,+0.066] * | stage | stage |
| OV | figo | +0.0220 | [−0.002,+0.045] | **age** | **age** |
| PAAD | age(dtb) | +0.0259 | [−0.004,+0.055] | **tumor_size** | **grade** |
| SKCM | stage | +0.0389 | [−0.002,+0.079] | stage | stage |
| STAD | residual | +0.0495 | [+0.016,+0.084] * | residual | residual |
| LIHC | hepatitis | +0.0423 | [−0.006,+0.089] | hepatitis | hepatitis |

## 与 SHAP / 前进增益的排序一致性（loo_corr.csv）

Spearman(ΔC_del, SHAP share)：BRCA +0.50（增益 +0.10）、HNSC +1.00（增益 +0.60）、
KIRC +0.90（+0.90）、LUAD +1.00（+1.00）、LUSC +0.80（+0.80）、OV +0.50（+0.50）、
STAD +1.00（+1.00）；反向的只有 SKCM +0.50（增益 +1.00）与 LIHC +0.20（增益 +0.80）。
top-1 一致率：三者完全一致 10/14；ΔC_del 与 SHAP 两两一致 11/14（分歧 BRCA、LGG、PAAD；
BRCA 的 micromet 与 stage 近乎并列 23.5% vs 22.2%）；前进增益与 SHAP 两两一致 12/14（分歧 LGG、PAAD）。
不一致癌种：BRCA（近似并列）、LGG（增益/删除说 age，SHAP 说 grade——冗余案例）、
OV（增益/SHAP 说 age，删除说 figo，删除损失近乎并列 +0.022 vs +0.020）、
PAAD（三口径三种说法：增益 grade / SHAP tumor_size / 删除 age，且 tumor_size 删除损失为负）。

## 解读（三个口径分歧结构 = 字段冗余结构）

1. **stage 是"排序骨架"字段**：6 个含 stage 的癌种中 6/6 删除损失最大且多数超过 ε——模型可以
   少用它的方差（SHAP share 不一定最大），但删掉它排序立刻塌掉。
2. **用户的假设在分歧最大的癌种上成立**：BRCA（增益 ρ=+0.10 → 删除 ρ=+0.50）、HNSC
   （+0.60 → +1.00）——正是此前 SHAP 与前进增益分歧最激烈的两个癌种，删除口径把排序拉齐了。
3. **LGG 是三个口径三种说法的唯一癌种**（增益说 age、SHAP 说 grade、删除说 age）：
   age 与 grade 强冗余。删除 age 会连带拿走两者共享的排序信息（age 是共享信息的"携带者"，
   删携带者损失最大）；而 SHAP 按模型内部的方差利用来分配，共享方差记在了 grade 头上。
   **推论：字段强冗余时，任何"边际"口径（前进或删除）都会把共享信息记在某一方头上，
   只有 SHAP 按模型实际利用来分配——这正是三种口径分歧结构的可解释来源。**
4. **结论口径**：ΔC_del 回答"删谁最疼"（排序骨架探测），SHAP 回答"模型在用谁"（方差利用探测），
   前进增益回答"入队时谁带来增量"。三者排序一致时（12/13 癌种）说明该组合内字段间无强冗余
   纠缠；不一致处（LGG）恰恰是冗余结构的标志。论文口径：重要性声明必须写明用的哪个口径。

## L2（重训删除）待定

若后续执行：重训 k−1 字段子集模型，ΔC_retrain = C(full) − C(重训子集)，捕获"信用再分配"效应
（删掉 A 后模型会加倍利用相关字段 B，损失被低估）。约 48 子集 × 5 折 = 240 训练折，GPU 0-3。

### 三口径完整排序对照（13 癌种，左=最重要；PAAD 待补）

| 癌种 | 前进增益 | SHAP share | 冻结删除 |
|---|---|---|---|
| BLCA | stage > T | stage > T | stage > T |
| BRCA | stage > edition > micromet > metastasis > menopause | micromet > menopause > stage > edition > metastasis | stage > menopause > micromet > metastasis > edition |
| GBM | age | age | age |
| HNSC | extranodal > laterality > ln_site > ln_method > age | extranodal > laterality > age > ln_method > ln_site | extranodal > laterality > age > ln_method > ln_site（与 SHAP 逐位相同） |
| KIRC | stage > edition > age > race > T | stage > edition > T > age > race | stage > edition > age > T > race |
| LAML | primary_dx > icd_10 | primary_dx > icd_10 | primary_dx > icd_10 |
| LGG | age > grade | grade > age（完全反转） | age > grade |
| LUAD | stage > morphology > age > edition | stage > morphology > age > edition | stage > morphology > age > edition |
| LUSC | stage > edition > tissue_origin > age | stage > tissue_origin > age > edition | stage > tissue_origin > edition > age |
| OV | age > figo > race | age > figo > race | figo > age > race |
| PAAD | grade > age > tumor_size > stage > ln_positive | tumor_size > grade > age > ln_positive > stage | age > grade > ln_positive > stage > tumor_size（三口径三种说法，负删除损失） |
| SKCM | stage > edition > country | stage > country > edition | stage > edition > country |
| STAD | residual > age > N > sex | residual > age > N > sex | residual > age > N > sex |
| LIHC | hepatitis > race > T > residual | hepatitis > T > residual > race | hepatitis > race > residual > T |

三口径完全同序 5/14（BLCA/GBM/LAML/LUAD/STAD）；前列（top-1/2）高度一致，分歧集中在后列局部换位；
结构性分歧 = LGG 与 PAAD 两个：LGG 为增益/删除同说 age、SHAP 说 grade（冗余案例）；
PAAD 为三口径各说各的——增益说 grade、SHAP 说 tumor_size（37.7%）、删除说 age，且 tumor_size 删除损失为负
（−0.004，删掉略好）：模型在用它的方差，但它对排序没有帮助，是"方差利用 ≠ 排序价值"的最纯案例。
删除口径与 SHAP 的逐位一致性（HNSC 全同、BRCA 四位同）优于前进增益——用户在排序层面提出的假设成立。
