# Exp01-ext11：缺失代理信号全癌种扩展

**范围已锁定（2026-12-01 用户拍板）。** 本文件是 Exp01-ext03（缺失指示变量，LIHC/KIRC 48 对）的扩展计划与执行规格；本轮只完成计划锁定，实验执行另行排期。
编号说明：ext08 已被 `Exp01-ext08_全字段与贪婪最优子集对照.md` 占用，本扩展顺延为 ext11（已拍板）。

## 结论式摘要（调研 2026-12-01，只读）

- 调研口径：字段名单 = 各数据集 t0 bank（`outputs/{DS}/field_bank/prompt/landmark_0/field_index.json`，PAAD 为泄露排除后 31 字段）；缺失率 = field_stats.csv（PAAD 用 `z_notes/backup/paad_leak_fix_20261126/rawdata_stats_landmark_0/field_stats.csv`）。24 个 OS 癌种 bank 字段 600 个，全部有缺失率记录。详见同目录 [_调研附表.md](./_调研附表.md)。
- 12 个 OS 主集（events≥100）：268 字段，缺失率分档 0–5%：169 / 5–20%：38 / 20–50%：43 / 50–95%：18 / >95%：0；**非退化（5%–95%）99 对**。
- 数据集特有字段（只出现在 1 个数据集 bank，12 主集口径，已拍板）**36 个**（HNSC 10、LAML 8、LIHC 8、BLCA 4、PAAD 3、OV/SKCM/STAD 各 1），其中 25 个非退化、11 个退化（如 LAML `fab_morphology_code` 0%、SKCM `melanoma_known_primary` 0%）；24 癌种口径 51 个（13 退化）仅存附表备查。
- 锁定范围：**档 B = 268 对**（12 个 OS 主集 × 全部 t0 bank 字段；GBM 5 字段自动包含；退化缺失率字段按 ext03 常数折惯例记录）。未选档位备查：档 A = 110 对（非退化 99 + 退化特有 11）、档 C = 600 对（24 个 OS 癌种全部字段）。
- 成本：ext03 实际 48 对 25 秒（run_config 04:28:52→04:29:17，含逐位提取核对），线性外推档 B 268 对评分部分 ≈ 3 分钟，加 KM 与出图整体 <1 CPU·时。
- 两方法一句话：方法二（ext03 解析评分）定"缺失指示变量有无预测信号"，方法一（KM+log-rank）定"人群层生存差异是否可见且方向一致"；两者一致才算强证据。

## 命题

1. 字段缺失状态 M（M=1−t0 bank mask）本身是否携带生存代理信号（不看取值）。
2. 该信号是否随缺失率变化——记录比例很低（约 10%）与较高（约 90%）的字段之间，缺失的代理信号是否有可见差异。
3. 该信号是否随癌种变化；**数据集特有字段**（承载该癌种诊疗/检验流程信息）是否为缺失信号最集中的组（ext03 的 15 个信号字段恰集中在 LIHC 特有字段族：child_pugh/ishak/血管侵犯/风险因素等）。

## 范围方案（已锁定：档 B，2026-12-01 用户拍板）

- **锁定范围**：12 个 OS 主集（events≥100：BLCA/GBM/HNSC/KIRC/LAML/LUAD/LUSC/OV/PAAD/SKCM/STAD/LIHC）× 各自 t0 bank 全部字段，共 **268 对 (dataset, field)**，每对 5 折 → 1340 个验证折结果。
- GBM 5 字段自动包含（缺失率全 <5%，按 ext03 口径正常计算，M 近乎常数的折按惯例记录）；任何字段不因缺失率筛选跳过，退化缺失率字段按 ext03 常数折惯例记录。
- 特有字段（12 主集口径 36 个）全部在档 B 内（36 ⊂ 268），专项分析见下节；24 癌种口径 51 个仅存附表备查。
- 未选档位备查：档 A = 110 对（非退化 99 ∪ 特有 36）、档 C = 600 对（24 个 OS 癌种全部字段）；如后续扩展需再行确认。
- 缺失率分档供范围设计用 bank 口径（调研表）；正式运行按 ext03 口径在既有 split 覆盖集上重算缺失率（覆盖差集逐数据集核验，LIHC 352/372、KIRC 344/533 为已知值）。
- 每数据集调研数见摘要与 [_调研附表.md](./_调研附表.md) 表 1（12 主集部分；扩展 12 癌种 SARC/COAD/UCEC/ESCA/MESO/CESC/KIRP/UCS/ACC/UVM/CHOL/KICH 同表仅备查）。

## 方法一：KM 曲线 + log-rank

- **分组**：覆盖集内按 M=0（有值）vs M=1（无值）两组；M 真值与 ext03 同源（bank 逐患者 mask，M=1−mask）。每 (dataset, field) 对画一条 KM 曲线并做两组 log-rank。
- **实现**：`sksurv.compare.compare_survival(y, group_indicator)`（K 样本 log-rank，两组合）返回 `(chi2, pvalue)` 二元组，双侧 p；KM 用 `sksurv.nonparametric.kaplan_meier_estimator`。两者已在本机 sksurv 0.23.1 验证可用。
- **方向口径**：sksurv 不返回方向，自算缺失组 O−E（与 chi2 同源的两样本 log-rank 口径）：O−E>0 → 缺失组事件多于期望 → "缺失→风险更高"；O−E=0 记 0。方向以 O−E 符号记录，不另取中位生存（中位常不可达）。
- **退化处理**：任一组患者 <5 或 M 在该覆盖集上恒定 → log-rank 不适用，记"组退化不适用"，不填充 p 值；此类对只有方法二结果。
- **多重比较**（口径已拍板）：268 对可测 log-rank 为一个 family，报**原始 p 与 BH-FDR q**（不主张 Bonferroni，q 仅作幅度参考）；log-rank 为边际比较（未校正分期/年龄等），解读为描述性定位，不宣称因果。
- **出图策略**（已拍板，避免数百张图）：出图对 = 方法二判定有信号 ∪ log-rank 原始 p<0.05 ∪ 数据集特有字段（见专项节）。每对一张 `km_curves/{dataset}__{field}.png`（两组合格数、KM 曲线、log-rank p、O−E 方向）；无信号非特有对只留表。

## 方法二：ext03 解析评分扩展

完全沿用 ext03 口径，不另立口径：M=1−mask、不训练 MLP、landmark_0、5 折、训练折定方向 s_k（同分 +1、训练常数折预设 +1 并记录）、2000 次患者级 bootstrap（每字段 rng(0)、quantile linear）、ε=0.005、常数 M 折按口径记录不填 0.5、覆盖集与既有 split 原样、指标 `concordance_index_censored(tied_tol=1e-8)[0]`、5 折等权 C±sd 与 95% 区间、判定词与 ext03 完全一致。唯一变化 = 范围（参数化 SCOPE）与输出目录。

- **实现**：新脚本（编号执行时按惯例顺延，如 `scripts/field_signal_15_missingness_km.py`），复用 `scripts/field_signal_04_missingness.py` 的 `load_bank`/`c_index`/`score_field_task`/验收函数（SCOPE 与输出路径在其内部硬编码，新脚本以参数传入并指向新输出目录）；**不改原脚本**。新增：log-rank/O−E、FDR、特有字段标记、KM 出图。
- PAAD 用泄露排除后 31 字段 bank（已核对与备份 field_stats 全对齐，31/31 有缺失率）。

## 两方法交叉判定

| 方法二（ε=0.005） | 方法一 | 交叉判定 |
|---|---|---|
| 有信号（区间下界 >0.505） | log-rank p<0.05 且 O−E 方向与 C 方向一致 | **强证据** |
| 有信号 | 方向不一致 / p≥0.05 / 组退化 | 弱证据（方向存疑） |
| 无信号 / 不确定 | p<0.05 | 弱证据（仅人群层） |
| 无 | 无 | 无信号 |

- 方法二方向 = sign(5 折等权 C − 0.5)（各折已按训练方向定向）；一致 = 与 O−E 符号同号。
- 负方向（缺失→风险更低）如实报告不翻转；区间整体 <0.495 按 ext03 记"训练与验证风险方向不一致"并保留原分数，交叉表单列。

## 数据集特有字段专项分析（用户补充指示）

- **定义**：只出现在 1 个数据集 bank 的字段，口径为 12 主集范围（已拍板）：**36 个**（24 癌种口径 51 个见附表 §3 备查）。
- **关注理由**：特有字段的缺失模式往往承载该癌种的诊疗/检验流程信息（如 LIHC 的 child_pugh/ishak、LAML 的 FAB 分型与分子检验、HNSC 的 ajcc_clinical 系列），是"缺失 = 流程代理"最可能出现的组；ext03 信号字段恰集中在 LIHC 特有字段族，是本命题的直接既有证据。
- **交付**：① `specific_fields.csv`——36 个特有字段每字段一行：缺失率、方法二 C/CI/判定、log-rank p/q、方向、交叉判定（含退化者，标注"常数折按口径记录"）；② 特有字段**全部出图**（无论信号强弱），按数据集合并小图集 `km_curves/specific/{dataset}_grid.pdf`（每癌种一页 grid），供直接查看这些癌种特有信息的缺失行为；③ REPORT.md 单列一节按癌种讨论。

## 输出与交付

`results/field_signal/Exp01_field_effects/extensions/ext03_missingness/extension_all_datasets/`：

- `summary.csv`：每对一行——dataset、field、is_specific、缺失率（bank 口径与覆盖集口径）、n_patients、n_missing、方法二 C/sd/CI/判定、logrank_chi2、logrank_p、fdr_q、km_direction、cross_verdict、notes。
- `folds.csv`（ext03 列 + is_specific）、`specific_fields.csv`、`km_curves/`（有信号对 PNG + `specific/` 特有字段 grid PDF）、`run_config.json`（范围/输入 SHA256/差集/参数/复跑命令）、`masks/`、`risks/`（沿用 ext03 供复算）、`REPORT.md`（结论式摘要置顶）。

## 风险与局限（沿用 ext03 口径）

- 只称"缺失信号"，不自动判时间泄露、不据此删字段或改准入规则。
- 缺失可能是治疗/诊断/登记流程的代理（检查未做 vs 做了未记录无法区分）；KM 为边际比较未校正混杂，解释为"缺失状态与生存的边际关联"。
- bootstrap 区间条件于固定划分与训练方向；逐字段区间不是全字段同时显著性保证。
- （仅备查）若后续扩展到档 C，事件 44–99 的 6 个癌种（KIRP/UCS/ACC/UVM/CHOL/KICH）CI 更宽，仅作描述性参考。
- 特有字段信号更可能反映单癌种流程差异，不可外推为通用结论。

## 执行与验收要点

- 沿用 ext03"实现与验收"节（P 对恰 5P 个验证折、mask 逐位核对、C 逐折复算误差 ≤1e-8、缺项必须显式报告不得缩小范围称完成）；新增验收项：log-rank p 与 O−E 可手工复算、特有字段无一漏算、出图清单与判定表一致。
- 扩展 12 癌种的 bank 字段已与各自 field_stats.csv 对齐（0 缺失），执行前再核验 bank 与 kept_fields.json 一致性（沿用 ext03 脚本现有检查）。

## 拍板记录（2026-12-01，用户已定，5 项）

1. 范围 = **档 B**：12 个 OS 主集 × 全部 268 字段（GBM 5 字段自动包含；退化缺失率字段按 ext03 常数折惯例记录）。
2. 特有字段专项 = **12 主集口径 36 个**。
3. 编号 = **顺延 ext11**（本文件名）。
4. 多重比较 = **原始 p + BH-FDR q**；出图策略 = 方法二有信号 ∪ p<0.05 ∪ 特有字段全出图，按上文方法节执行。

---

# 执行报告（2026-12-01 执行，状态：complete）

- 范围：档 B = 12 个 OS 主集 × 268 字段（1340 验证折），解析评分纯 CPU，~25 分钟，0 失败。
- 脚本：`scripts/field_signal_ext11_missing_signal.py`（原 field_signal_04 未改动）；产物
  `results/field_signal/Exp01_field_effects/extensions/ext03_missingness/extension_all_datasets/`。
- 验收：LIHC/KIRC 48 对与 ext03 逐位一致（max|Δ|=0）；mask 逐位核对 96,448 患者×字段对 0 不一致；
  逐折 C 复算 ≤1e-8；主会话独立重算 KIRC staging_edition fold0（s=+1，C=0.645161）与 folds.csv 一致。

## 结果

- 方法二（缺失指示变量 C）：**35/268 有信号**（CI 下界 > ε），2 负方向，164 不确定，67 无信号。
- 方法一（KM/log-rank）：47 对 p<0.05（报原始 p + BH-FDR q）；114 对组退化不适用（常数折惯例记录）。
- 交叉判定：**强证据 13**（LIHC 11 + KIRC 1 + HNSC 1）、弱证据 36（方向存疑 22 + 仅人群层 14）、无信号 219。
- 信号榜单 Top 5（强证据）：LIHC molecular_tests test_value/laboratory_test C=0.611 p=7.3e-18；
  LIHC test_units 0.609 p=7.0e-17；KIRC ajcc_staging_system_edition 0.603 p=6.7e-06；
  LIHC blood_test_normal_range 0.600 p=4.2e-12；LIHC child_pugh 0.594 p=7.5e-07。
- 方向反转组：LUSC/LUAD 共 18 个方法二信号对的 KM 方向全部相反（O−E<0，缺失组事件偏少）——判弱证据（方向存疑），如实报告不翻转。
- 特有字段专项（36 个）：8/36 方法二有信号，其中 7 个强证据全部在 LIHC 特有字段族
  （child_pugh/ishak/血管侵犯类型/血检范围/检验单位/risk_factors）——缺失=流程代理信号集中在 LIHC，
  与 ext03 结论一致。PAAD tumor_largest_dimension C=0.556 有信号但方向相反（弱·方向存疑）。
- 解读口径（沿用 ext03 局限）：只称"缺失信号"，不自动判时间泄露；方向存疑组不作翻转。
