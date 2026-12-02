# Exp01-ext09：整段联合编码与逐字段编码对照（贪婪最优子集）

本实验回答一个编码机制问题：**同一贪婪最优字段子集，把字段模板句拼成一段话一次性过 CONCH 编码器（字段间注意力可见），与现行逐字段独立编码（字段间互不可见）相比，预测性能是否不同。** 属于字段组合选择下的编码上下文对照（与 Exp02 贪婪搜索、Exp01-ext08 共享口径）。

## 结果摘要（2026-11-27 运行，complete：14/14 训练完成，14/14 可比）

在 14 个主集上，把贪婪推荐子集（1~5 个字段，既有结果）的两臂对照：**PER-FIELD 臂**（逐字段编码 + 行切片，既有贪婪结果，不重训）vs **JOINT 臂**（同一子集模板句按 bank 字段顺序以 `". "` 拼成一段、一次性编码，新训练）。5 折 val C 等权均值（ddof=1）、`mlp_clinic_flatten`、landmark_0、seed 0、max_epochs 12、同一划分与 label，**唯一差异 = 编码上下文（字段间注意力可见与否）**。

主比较量：逐数据集 ΔC = C(JOINT) − C(PER-FIELD)。

**结论：整段一次编码在 14/14 数据集上全部更差**。排除 GBM（k=1，单字段无拼接效应，作准复现对照）后 13/13 全负，符号检验 p = 2·(1/2)¹³ ≈ 0.0002；ΔC 范围 −0.007 ~ −0.092（均值 −0.0405）。字段间上下文没有带来增益——反而稀释/干扰了逐字段信号。GBM 对照 ΔC = −0.0043（两臂文本仅差句尾句号、输入维相同 1×512），与 0 接近，链路与口径自洽。逐字段编码保持为字段组合的默认编码方式。

**区间敏感性（患者级配对 bootstrap，2000 次 rng(0)，折内按事件分层，quantile 2.5%/97.5%）**：5/14 数据集（BRCA/LUSC/PAAD/SKCM/STAD）整段编码为统计意义上的**性能下降**（95% 区间上限 < −ε=−0.005）；其余 9 集点估计全负但区间跨 0，证据不足/不确定；**0/14 有增益**。逐数据集风险级 ΔC 与主表点估计一致（PER-FIELD 侧用官方 run 风险，与 two_arm.csv 差 ≤ 0.0035）。

| 数据集 | 贪婪子集大小 k | C(PER-FIELD 逐字段) | C(JOINT 整段) | ΔC = JOINT − PER-FIELD |
|---|---|---|---|---|
| TCGA-BLCA | 2 | 0.6521 | 0.6409 | **−0.0112** |
| TCGA-BRCA | 5 | 0.7676 | 0.7215 | **−0.0461** |
| TCGA-GBM | 1 | 0.6194 | 0.6151 | **−0.0043**（k=1 对照） |
| TCGA-HNSC | 5 | 0.6697 | 0.6588 | **−0.0109** |
| TCGA-KIRC | 5 | 0.7798 | 0.7435 | **−0.0363** |
| TCGA-LAML | 2 | 0.5962 | 0.5579 | **−0.0384** |
| TCGA-LGG | 2 | 0.7545 | 0.7473 | **−0.0072** |
| TCGA-LUAD | 4 | 0.6733 | 0.6437 | **−0.0296** |
| TCGA-LUSC | 4 | 0.6358 | 0.5441 | **−0.0917** |
| TCGA-OV | 3 | 0.6031 | 0.5646 | **−0.0385** |
| TCGA-PAAD | 5 | 0.6531 | 0.5814 | **−0.0718** |
| TCGA-SKCM | 3 | 0.6693 | 0.6197 | **−0.0496** |
| TCGA-STAD | 4 | 0.6867 | 0.6249 | **−0.0618** |
| TCGA_LIHC | 4 | 0.6745 | 0.6415 | **−0.0330** |

**bootstrap 敏感性表**（患者级配对，`bootstrap_ci.csv` / `bootstrap_folds.csv`；C 值由两臂官方 run 的逐患者风险重算）：

| 数据集 | C(PER) | C(JOINT) | ΔC(风险级) | 95% CI | 判定 |
|---|---|---|---|---|---|
| TCGA-BLCA | 0.6513 | 0.6409 | −0.0105 | [−0.0322, 0.0107] | 证据不足/不确定 |
| TCGA-BRCA | 0.7641 | 0.7215 | −0.0426 | [−0.0710, −0.0146] | **性能下降** |
| TCGA-GBM | 0.6194 | 0.6151 | −0.0043 | [−0.0199, 0.0107] | 证据不足/不确定（k=1 对照） |
| TCGA-HNSC | 0.6672 | 0.6588 | −0.0084 | [−0.0426, 0.0270] | 证据不足/不确定 |
| TCGA-KIRC | 0.7788 | 0.7435 | −0.0353 | [−0.0814, 0.0092] | 证据不足/不确定 |
| TCGA-LAML | 0.5953 | 0.5579 | −0.0375 | [−0.0777, 0.0055] | 证据不足/不确定 |
| TCGA-LGG | 0.7509 | 0.7473 | −0.0037 | [−0.0247, 0.0172] | 证据不足/不确定 |
| TCGA-LUAD | 0.6713 | 0.6437 | −0.0276 | [−0.0547, −0.0033] | 证据不足/不确定 |
| TCGA-LUSC | 0.6344 | 0.5441 | −0.0904 | [−0.1320, −0.0502] | **性能下降** |
| TCGA-OV | 0.6009 | 0.5646 | −0.0363 | [−0.0685, −0.0032] | 证据不足/不确定 |
| TCGA-PAAD | 0.6531 | 0.5814 | −0.0718 | [−0.1357, −0.0151] | **性能下降** |
| TCGA-SKCM | 0.6693 | 0.6197 | −0.0496 | [−0.0753, −0.0218] | **性能下降** |
| TCGA-STAD | 0.6867 | 0.6249 | −0.0618 | [−0.0983, −0.0268] | **性能下降** |
| TCGA_LIHC | 0.6719 | 0.6415 | −0.0304 | [−0.0599, −0.0017] | 证据不足/不确定 |

**复现校验**：GBM（k=1）两臂文本与输入维几乎一致，ΔC = −0.0043 落在重训练噪声内；PER-FIELD 侧 13 集另用 run 目录逐字段值交叉校验（与 two_arm.csv 差 ≤ 0.0035，见对照表 `c_perfield_rundir` 列），结论对参照来源选择稳健；bootstrap 逐折重算 C 与两臂 `val_result_fold{f}.csv` 记录值误差 ≤ 1e-8（14 集 × 5 折 × 2 臂全部通过），2000 次重采样 0 退化。

**口径注**：JOINT 臂输入维 512（1 个段落级 CLS）< PER-FIELD 臂 k×512（k 个字段级 CLS），模型容量随之更低；本实验回答"整段编码作为管线选择"的整体效应（同 Exp03-E 的 CONCH vs OneHot 口径），容量差异是整段编码的固有属性。若需分离"上下文"与"向量数"，见执行备注中的后续消融建议。

## 命题与范围

**研究问题**：与贪婪搜索完全相同的条件（同 t0、字段子集、模型、患者、划分）下，把子集字段作为一段话一次性编码的预测性能，是否等于逐字段独立编码的性能。

- 范围 = 14 个主集（与 ext08 相同的统一口径主集名单）。
- 只比两臂（用户拍板 2026-11-27）：**JOINT（整段编码）vs PER-FIELD（逐字段编码）**，子集固定为贪婪推荐子集（recommended_subset，与 greedy_lm0 臂同源），不做新的字段搜索。
- GPU：编码 + JOINT 臂训练 = GPU 1（用户指定 2026-11-27）；PAAD 逐字段臂补跑 = GPU 2（用户指定 2026-11-27）。

## 对照设计（两臂，除编码上下文外一切条件相同）

| 臂 | 编码方式 | 数据来源 | 状态 |
|---|---|---|---|
| **PER-FIELD** | 逐字段独立编码（现行 bank）：每字段句 → 1 个字段级 CLS 向量，子集按行切片 `[k, 512]` | `results/greedy_lm0/two_arm.csv`（13 集；PAAD 用官方补跑值，见下） | 已有，不重训 |
| **JOINT** | 同一子集模板句按 bank 字段顺序用 `". "` 拼成一段，一次性过编码器 → 1 个段落级 CLS 向量 `[1, 512]` | 新编码（`scripts/encode_joint_bank.py`）+ 新训练，方案名 `joint_lm0_{ds}` | 本实验 |

**特征口径说明（2026-11-27 实现时核验）**：现行逐字段 bank 的每字段嵌入 = `encode_text(embed_cls=False)` 返回的 latent（CLS）向量（bank pt 矩阵 `[n_fields, 512]`，每字段 1 行），并非 token 级特征。因此 JOINT 臂采用**同一配方**：段落级 CLS 向量。两臂唯一差异 = 文本范围（单字段句 vs 整段）与随之的向量数（k vs 1）——CLS 对整段做注意力，即"字段间注意力可见"的操作化。模型输入维（k×512 vs 512）随之不同，这是整段编码作为管线选择的固有属性（同 Exp03-E 的 CONCH vs OneHot 口径：比较整体管线，不强行对齐输入维）。

共同条件（逐字沿用 Test_3 搜索口径）：landmark_0 三要件（风险集 / 时间原点平移 / t_hi≤T 取值裁剪）、同一 5 折划分（Clinic_Analyzer/data/splits/5foldcv）、同一 label、`mlp_clinic_flatten`、seed 0、max_epochs 12、同一训练超参、同一模板句（joint 段落由 prompts.csv 的既有句子拼接，不新写模板）。

**主比较量**：逐数据集 ΔC = C(JOINT) − C(PER-FIELD)。

**机制预期**：JOINT > PER-FIELD → 字段在上下文里互相消歧/增益；JOINT < → 相互干扰或顺序敏感；≈ → 编码器对字段上下文不敏感。

**PER-FIELD 参照来源**：
- 13 个数据集：`two_arm.csv` 的 C_c（ext08 GREEDY 列同源；其搜索池与当前 bank 字段名单一致，已由 ext08 核验）。
- TCGA-PAAD：官方逐字段臂于 2026-11-27 补跑（bank 2026-11-26 重建后旧 conf 指纹失效，已挪至 `_stale_pre_ext09_20261127/` 重新入队，GPU 2），val C = 0.6531309148，与搜索重跑值 `recommended_cv_c_mean` 0.6531309… 逐位一致（搜索 result.json 2026-11-27 02:52）——主表用官方 run 值。

## 固定评估口径

5 折 val C 等权均值、ddof=1、2000 次 bootstrap rng(0) 每比较重置、tied_tol=1e-8、ε=0.005（与字段实验系列一致；本实验主比较为逐数据集差值点估计，bootstrap 区间作敏感性）。

## 执行链路

- 新增 `joint_{t}_{ds}` 方案（`src/manual_pipeline/arm_names.py`）+ `FIELD_JOINT` conf 机制（`src/manual_pipeline/cindex.py` → `Clinic_Analyzer/{evaluate.py,run.sh}`）。
- FIELD_JOINT=1 时：clinic_dir 指向整段 bank 的 embeddings/pt，训练时不传 `--field_idx`（矩阵全行 = 段落级 CLS 向量，1 行）；bank 指纹（BANK_FP）照常校验（字段名单 = 子集字段，仅作溯源与防漂移，不切片）。
- 整段 bank 构建：`scripts/encode_joint_bank.py --dataset all`（conch env，读 prompts.csv + 贪婪 result.json，落 `outputs/{ds}/field_bank/joint_prompt/landmark_0/`）。
- 入队：`bash scripts/exp_queue.sh enqueue --arm exp01_ext09_joint --variant joint`（14 conf）。
- 执行：`CUDA_VISIBLE_DEVICES=1 WORKERS=1 bash scripts/exp_queue.sh run`（GPU 1，用户指定 2026-11-27）。

## 产物

- 整段 bank：`outputs/{ds}/field_bank/joint_prompt/landmark_0/`（field_index.json + prompts_joint.csv + embeddings/pt）。
- 训练结果：`results/field_signal/Exp01_field_effects/extensions/ext09_joint_vs_perfield/paper_lm0/runs/{study}__joint_lm0_{ds}__landmark_0/mlp_clinic_flatten/`（含 `field_resolution.json`，field_idx 为空 = 段落级 CLS 向量全行）。
- 官方汇总表：`results/field_signal/Exp01_field_effects/extensions/ext09_joint_vs_perfield/paper_lm0/{ds}/cindex.csv` + `run_config.json`。
- 对照表：`results/field_signal/Exp01_field_effects/extensions/ext09_joint_vs_perfield/joint_vs_perfield.csv`（脚本 `scripts/field_exp_ext09_summarize.py`）。
- bootstrap 敏感性：`…/ext09_joint_vs_perfield/{bootstrap_ci.csv, bootstrap_folds.csv}`（脚本 `scripts/field_exp_ext09_bootstrap.py`，SurvPGC env，纯 CPU；协议逐字同 field_signal_03_verify）。
- 执行日志：`results/logs/ext09_run_*.log`、`results/logs/ext09_paad_run.log`。

## 执行备注

- 2026-11-27 实现期核验：逐字段 bank 每字段 = CLS 向量（`[n_fields, 512]`），非 token 特征；JOINT 臂遂定为段落级 CLS `[1, 512]`（同配方，见对照设计）。此前口头口径"token 特征"已按此更正。
- 模板句自带句号，拼接时先剥离句尾 `.` 再以 `". "` 连接（避免 `Stage II.. The`）。
- GPU 1（用户指定 2026-11-27）；编码日志 `results/logs/ext09_joint_encode.log`，训练日志 `results/logs/ext09_run_2026-11-27_*.log`（systemd 单元 `ext09-joint-run`，已自然结束）。
- 共享队列 `Clinic_Analyzer/configs/` 当时混有另一会话（Exp02-method02 nested_search）的 conf，为避免统一 run 误领，本实验 conf 移入私有队列根 `/tmp/ext09_joint_queue` 执行（`--queue_root`），完成后 conf 已移回共享 done 桶。
- PAAD 逐字段臂补跑（2026-11-27，GPU 2，systemd 单元 `ext09-paad-run`）：旧 `greedy_lm0_TCGA-PAAD` conf 的 BANK_FP 指向重建前 bank，已挪至 `Clinic_Analyzer/configs/_stale_pre_ext09_20261127/` 并重新入队（`--arm test_3_arms --variant ksig --datasets TCGA-PAAD`）；官方 val C = 0.6531309148 与搜索重跑值逐位一致。顺带补齐了 ext08 的 PAAD 待回填行所需的值（ext08 文档未改，如需回填可另行处理）。
- bootstrap 敏感性（2026-11-27 落盘）：`scripts/field_exp_ext09_bootstrap.py`，逐折核验（两臂验证患者/时间/事件一致 + 重算 C vs 记录 ≤ 1e-8）全部通过后做 2000 次患者级配对重采样，0 退化。
- LUSC 整段跌幅最大（−0.092，折间 std 仅 0.008，五折一致地差）：4 字段整段编码在该癌种上系统性失效，机制未究（可后续看其段落文本与逐字段 top 字段的差异）。
- 可做后续消融（未入本实验范围）：逐字段 CLS 但编码时带整段上下文（字段跨度池化），可分离"上下文"与"向量数"两个因素。
