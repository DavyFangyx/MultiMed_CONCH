# Exp01-ext08：全字段与贪婪最优子集对照

本实验回答一个机制性问题：**如果 field bank 里全部字段都进入编码、不做任何字段选择，性能是否与贪婪搜索找到的最优字段子集相同。** 属于字段组合选择的对照线（与 Exp02 的贪婪搜索共享口径）。

当前结果：[独立实验产物](../../../../results/field_signal/Exp01_field_effects/extensions/ext08_full_vs_greedy)；总导航：[实验总索引](../../实验总索引.md)。

## 结果摘要（2026-11-27 运行，complete：14/14 训练完成，13/14 可比）

在 14 个主集上，把 field bank 全部字段（5~37 个）一起编码训练（FULL 臂），与贪婪搜索推荐子集（1~5 个字段，GREEDY 臂，既有结果）逐数据集对照：5 折 val C 等权均值（ddof=1）、`mlp_clinic_flatten`、landmark_0、seed 0、max_epochs 12、同一划分与 label，**唯一差异 = 字段集**。

**结论：全字段 ≠ 贪婪最优，且全字段在 13/13 个可比数据集上全部更差**（ΔC = C(FULL) − C(GREEDY) 全负，范围 −0.019 ~ −0.065，均值 −0.034；符号检验 13/13 全负，p = 2·(1/2)¹³ ≈ 0.0002）。字段越多并不越好——噪声字段会稀释预测信号，贪婪选择有真实价值。PAAD 暂不可比：其 bank 于 2026-11-26 重建（移除泄露字段 `cause_of_death_source`），旧贪婪值来自含泄露字段的旧 bank，贪婪搜索重跑进行中。

| 数据集 | bank 全字段数 p | 贪婪子集大小 k | C(FULL 全字段) | C(GREEDY 贪婪) | ΔC = FULL − GREEDY |
|---|---|---|---|---|---|
| TCGA-BLCA | 36 | 2 | 0.6095 | 0.6521 | **−0.0426** |
| TCGA-BRCA | 20 | 5 | 0.7259 | 0.7676 | **−0.0418** |
| TCGA-GBM | 5 | 1 | 0.5888 | 0.6194 | **−0.0306** |
| TCGA-HNSC | 37 | 5 | 0.6449 | 0.6697 | **−0.0249** |
| TCGA-KIRC | 15 | 5 | 0.7398 | 0.7798 | **−0.0399** |
| TCGA-LAML | 20 | 2 | 0.5314 | 0.5962 | **−0.0648** |
| TCGA-LGG | 18 | 2 | 0.7261 | 0.7545 | **−0.0284** |
| TCGA-LUAD | 22 | 4 | 0.6448 | 0.6733 | **−0.0285** |
| TCGA-LUSC | 22 | 4 | 0.6092 | 0.6358 | **−0.0266** |
| TCGA-OV | 8 | 3 | 0.5840 | 0.6031 | **−0.0191** |
| TCGA-PAAD | 31 | — | 0.5299 | 待贪婪重跑 | 不可比（见下） |
| TCGA-SKCM | 19 | 3 | 0.6471 | 0.6693 | **−0.0222** |
| TCGA-STAD | 20 | 4 | 0.6389 | 0.6867 | **−0.0479** |
| TCGA_LIHC | 33 | 4 | 0.6533 | 0.6745 | **−0.0213** |

**复现校验**：GBM（0.588832）与 LGG（0.726113）与 Test_6 A0_full 逐位一致（6 位小数），链路验证通过；Test_6 的 PAAD A0_full（0.6858）跑在旧 bank（含 `cause_of_death_source` 泄露字段），与本实验不可比。

## 命题与范围

**研究问题**：与贪婪搜索相同的条件（同 t0、编码、模型、患者、划分）下，把 bank 全部字段一起编码（无字段选择）的预测性能，是否等于贪婪搜索推荐子集的性能。

- 范围 = 14 个主集（用户确认 2026-11-26 统一重跑，含 GBM/LGG/PAAD 三个 Test_6 试点以校验 A0_full 复现性）。
- 只比两臂（用户拍板 2026-11-26）：**FULL（全字段）vs GREEDY（贪婪最优）**，论文组合不进入本实验对照。
- GPU 由用户指定 = 1（CUDA_VISIBLE_DEVICES=1，WORKERS=1）。

## 对照设计（两臂，除字段集外一切条件相同）

| 臂 | 字段集 | 数据来源 | 状态 |
|---|---|---|---|
| **FULL** | bank 全部 p 个字段（不额外过滤；GBM p=5 ~ HNSC p=37） | 新训练，方案名 `full_lm0_{ds}` | 本实验训练 |
| **GREEDY** | 贪婪推荐子集（每数据集 1~5 个字段） | `results/greedy_lm0/`（搜索 result.json 的 best_cv_c_mean / two_arm.csv C_c） | 已有，不重训 |

共同条件（逐字沿用 Test_3 搜索口径）：landmark_0 三要件（风险集 / 时间原点平移 / t_hi≤T 取值裁剪）、同一 5 折划分（Clinic_Analyzer/data/splits/5foldcv）、同一 label、`mlp_clinic_flatten`、seed 0、max_epochs 12、同一训练超参、同一 bank 编码基座（FULL = 全行切片，零重编码）。

**主比较量**：逐数据集 ΔC = C(FULL) − C(GREEDY)。

**Test_6 A0_full 预兆（3 试点，本实验重跑以校验复现，不构成独立比较）**：

| 数据集 | A0_full（全字段） | 本实验 FULL 重跑 | 贪婪 | ΔC |
|---|---|---|---|---|
| GBM (p=5) | 0.588832 | 0.588832（逐位一致） | 0.6194 | −0.031 |
| LGG (p=18) | 0.726113 | 0.726113（逐位一致） | 0.7545 | −0.028 |
| PAAD | 0.6858（旧 bank，含泄露字段 `cause_of_death_source`） | 0.5299（新 bank） | 重跑中 | 不可比 |

## 固定评估口径

5 折 val C 等权均值、ddof=1、2000 次 bootstrap rng(0) 每比较重置、tied_tol=1e-8、ε=0.005（与字段实验系列一致；本实验主比较为逐数据集差值点估计，bootstrap 区间作敏感性）。

## 执行链路

- 新增 `full_{t}_{ds}` 方案（`src/manual_pipeline/arm_names.py`）+ `FIELD_FULL` conf 机制（`src/manual_pipeline/cindex.py` → `Clinic_Analyzer/{evaluate.py,run.sh,configs/defaults.conf}`）+ 统一入口臂 `exp01_ext08_full`（`scripts/exp_queue.py`，`--variant full`）。
- FIELD_FULL=1 时训练现场解析 bank field_index.json 取全部字段（不做任何选择/过滤），bank 指纹（BANK_FP）照常校验。
- 入队：`bash scripts/exp_queue.sh enqueue --arm exp01_ext08_full --variant full`（14 conf）。
- 执行：`CUDA_VISIBLE_DEVICES=1 WORKERS=1 bash scripts/exp_queue.sh run`（每数据集 1 次 5 折评估，约 1.5~4.5 分钟）。

## 产物

- 队列 conf：`Clinic_Analyzer/configs/{queue,running,done,failed}/` 中 `*__full_lm0_{ds}__landmark_0__mlp_clinic_flatten.conf`（14/14 done，0 failed）。
- 训练结果：`results/field_signal/Exp01_field_effects/extensions/ext08_full_vs_greedy/paper_lm0/runs/{study}__full_lm0_{ds}__landmark_0/mlp_clinic_flatten/`（含 `field_resolution.json`，field_idx = 全部字段）。
- 官方汇总表：`results/field_signal/Exp01_field_effects/extensions/ext08_full_vs_greedy/paper_lm0/{ds}[gdc]/cindex.csv` + `run_config.json`。
- 对照表：`results/field_signal/Exp01_field_effects/extensions/ext08_full_vs_greedy/full_vs_greedy.csv`（脚本 `scripts/field_exp_ext08_summarize.py`）。
- 执行日志：`results/logs/ext08_run_*.log`（systemd 单元 `ext08-full-run`，已停止）。

## 执行备注（2026-11-27）

- 首轮后台 run 随会话被杀（HNSC 半成品被 5 折齐全性检查正确拒绝复用），换 systemd-run 用户单元重启后 14/14 完成。
- PAAD bank 2026-11-26 重建（移除泄露字段 `demographic.cause_of_death_source`，旧 bank 32 字段 → 新 bank 31 字段），其贪婪搜索由另一进程重跑中（`run_selection.py --dataset TCGA-PAAD`）；重跑出 result.json 后回填本表 PAAD 行。
- 其余 13 个数据集旧搜索池与当前 bank 字段名单完全一致（且 GBM/LGG FULL 与 Test_6 逐位复现），贪婪值直接可用。
