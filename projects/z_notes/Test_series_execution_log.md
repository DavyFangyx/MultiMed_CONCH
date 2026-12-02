# 改动登记

## 设计反思(2026-10-12,用户拍板)

> **简单的代码才是美的、清晰的、易于使用的。垃圾设计与过度设计必须避免,不要死守垃圾。**
>
> 本轮整改清理了一批历史遗留的过度设计,教训登记如下,后续设计不得回退:
>
> 1. **队列 configs 统一成 SurvPGC 式 flat 布局**:一个 `Clinic_Analyzer/configs/` 根 + 共享 queue/running/done/failed 四桶;禁止再按实验拆目录(曾出现过 12 个 per-arm 目录,每个实验一套四桶 = 过度设计)。conf 名自带家族区分(univariate/search 靠 job_key 前缀;cindex 靠 `t2b__`/`t3__`/`t5_{sub}__` 前缀)。
> 2. **环境变量只保留三个通用名**:GPU 用 `CUDA_VISIBLE_DEVICES`,并发用 `WORKERS`,解释器用 `PYTHON3`;禁止再发明按臂前缀展开的变量族(S5_/S4_/T0_… 与 shell 前缀扇出已删)。
> 3. **一个实验一条命令**:`drain` = 起 drainer + 失败重试 + 死进程补位 + 收尾报表,守到完成退出;独立 watch 自愈循环已删(功能并入 drain)。
> 4. **label 构建只做生存结局表**(规则0 先删坏行);多模态完备过滤属于 split 生成;两者不得合并进一个脚本。
> 5. **协议文档口径 = 权威**:执行层(runbook/usage/代码)只做功能概括并反向引用协议层,不重复派生数字、不写自造机制——文档跟不上版本往往是因为执行层私自复述了本不属于它的细节。

- 编号系列：**D** = TCGA 数据相关，**T** = 实验相关，**P** = 管线与工程，**G** = 文档与治理；各系列从 1 递增，一行一号；（决策点）= 用户拍板/口径确认。
- 每行 = 一次改动（一个 git 提交，或同一件事合并的多次提交）；**只有明确的决策点才成为提交**（spec §9），脚本小改 / 改名 / 单步实现随所属决策点提交。git 提交名保持原样，本表编号为准。
- 旧长篇执行日志（2026-09-29–10-05，含旧编号 D0-D9 / R1-R13 / S 系列的结论明细）已归档：`backup/execution_log_legacy_20261005.md`；历史细节以 git 为准。
- 口径规格：`Test_series_spec.md`；时间轴协议：`protocol/1_landmark/time_axis.md`；数据规则总纲：`protocol/README.md`；实验速查：`experiment_list/experiment_list.md`。

## 待决事项

| 编号 | 事项 | 状态 |
|---|---|---|
| D14 | 365/730 的 landmark 统计缺失时 `run_field_filter` 的行为（回退 raw 统计 vs 直接报错） | 待用户拍板 |
| T35 重跑 | 用户将按 runbook 全链重跑（干净基座 + max_epochs 统一 12） | 进行中；T32 补 / T34 补随全链重跑自然覆盖，条目移除 |
| T38 补 | splits 是否按 label 宇宙重生成（`generate_5fold_splits.py --all --seed 1`；split∪label 差集 = gt≤0 患者，运行时交集剔除语义已正确，重生成可让折内事件数与文件一致） | 待用户拍板 |
| T40 补 | Test_2b 冻结历史表不恢复（用户拍板）：重跑期间 Test_4 档 1 = n/a、Test_2b_delta 暂停、Test_1b 降级 13 集，待 report 臂重建批次自然补齐 | 已拍板，登记 |

## 改动登记（最新在前）

| 编号 | 改动名称 | git 提交 | 时间 | 简单描述 |
|---|---|---|---|---|
| G9 | 实验主从结构整理（用户确认） | （未提交） | 2026-11-26 | 研究主干改为Exp01字段效应、Exp02字段选择、Exp03条件依赖性；时间三项并入Exp04_time；旧Test_4汇总归档；12字段机制说明/结果与8展示分组归位，更新路径消费者；保留共享训练配置、原始输入与历史run_id，旧结果路径以相对软链兼容在途进程与真实历史记录；当前导航见[实验总索引](experiments/index.md) |
| D16 | R0 补录死因来源代理字段（决策点） | （未提交） | 2026-11-23 | 用户拍板：TCGA-PAAD Test_1a top-1 为 `demographic.cause_of_death_source`（c-index 0.673）——该字段只在已死亡病例上有值，本质是死亡信息代理字段。`R0_label_leak.leaves` 增补 `cause_of_death_source`（原名单只有 `cause_of_death`，精确叶子匹配漏掉 `_source` 变体）；35 数据集仅 PAAD 因 coverage 0.342 过 R3 曾被准入，其余已由 R3 排除或不存在。影响面 = PAAD 准入字段集少 1 个字段；字段筛选 / field bank / Test_1a 重跑另行安排；测试补断言 |
| G8 | 协议层权威化：协议文件自成权威，执行层反向引用（用户口径修正） | `563f5ad` | 2026-10-10 | 用户指出协议文件引用执行层（spec/runbook/tcga_pipeline）是方向颠倒。整改：①`protocol_sum.md` 总纲重定位——协议层 = 规则本体唯一权威，执行层引用协议层、冲突以协议层为准（评估口径未迁入前暂以 spec §2，登记待办）；②规则0 README 重写为规则本体（gt≤0 剔除 → label 宇宙 → 四档/13 主集全部自含；D1 过期暂定档 ≥150/70/30 入「作废口径」节）；③field_filter.md 头部改指协议层、R4 补 R4_exempt、R5 订正为别名映射（现行语义）；④time_axis §3.1 与 spec 头部声明执行层引用协议层；⑤probe 两篇探查记录迁入 protocol2（决策依据附录）；⑥随批入库工作区目录扁平化（protocol/{0,1,2}_* → 平级 protocol0/1/2_* + protocol_sum.md；tcga_pipeline/README.md → tcga_pipeline.md），全仓旧路径引用同步；pytest 304 passed 10 skipped |
| G7 | 文档治理：数据规则总纲 protocol/ 目录 + E2 设计文档删除（决策点） | `9e96061` | 2026-10-10 | ①新建 `z_notes/protocol/`：规则总纲 + 规则0（队列与患者筛选）/规则1（landmark）/规则2（字段处理）索引页；规则1 目录 = 原 `z_notes/time_axis/` 整体迁入、规则2 收 `field_filter.md`（R0–R6 筛选权威，自 `tcga_pipeline/`）与 `frozen_schemes_contract.md`（PGC 冻结契约，自 `time_axis/`，与时间轴无关）——各文档内容未动，仅引用路径同步（README/spec/runbook/tcga_pipeline/rawdata_stats/A_pipeline_pgc/代码注释）；规则0 立口径：label 宇宙有效事件 = gt≤0 全局剔除后的结果（T38/T39 同口径，一条链非并列）；②删除 `z_notes/E2_Selection_Gain_Algorithm/E2_selection_algorithm_design.md`（算法竞赛目标已作废；现役算法文档 = `search_algorithm/Test_6_search_algorithms.md`，实现以 `src/selection/` 代码为准），全仓引用替换；③修复三处断链 `cleaned_runs_landmark_first_20261005.md`（文件已随历史清洗删除，改指本表 D13 登记行） |
| T38 | 患者级前置过滤：字段链病例宇宙收敛到 label metadata（决策点） | `8fba496` | 2026-10-09 | 用户拍板「患者级预处理应在字段级预处理之前」：gt≤0 等不可靠患者从**统计/筛选/编码之前**即被剔除，不再靠评估期 label∩split 静默丢弃。落点：新 `src/common/patient_universe.py`（权威宇宙 = Clinic_Analyzer label metadata；`restrict_cases_to_label_universe`/`label_universe_ids`/`display_to_study`，STUDY_BY_DISPLAY 自 greedy/data.py 上移并 re-export）；消费点 = field_bank(prompt+onehot)、field_stats（统计分母 = label 宇宙）、s5b raw bank、longitudinal bank、manual_pipeline baseline 编码与共享词表拟合、hgcn 共享词表拟合；审计阶段（event_stats/time_stats/leak audit/presence/scan）保持原始口径。splits 按协议未动（差集 = gt≤0 患者，交集剔除语义正确；重生成待拍板）。测试 298 passed 10 skipped |
| T37 | onehot 全局共享词表落地（决策点） | `23350bf` | 2026-10-09 | 用户拍板「E 轴三编码应相互对标」：Field Bank onehot 由逐数据集拟合改为**全局共享名义词表**（全部数据集患者合并后逐字段拟合，min_count 以下进 `__OTHER__`，index k 跨数据集语义一致，与 baseline/HGCN 共享词表口径对齐）；词表落盘 `rawdata_stats/_shared/{tag}/onehot_global_mapping.json`（vocab_scope=global_shared + 拟合数据集数）；`--dataset all` 拟合+编码、单数据集消费已落盘词表（缺失报错、拟合范围不足全量警告）；连续字段 min/max/median 仍逐数据集拟合（与 baseline 线同口径）；逐数据集拟合保留为 API 能力。测试：拟合/落盘/缺字段报错/编码（torch 环境跑） |
| T36 | 清理：manual 线 landmark_none 常量与 legacy 分支（决策点） | `941fdc7` | 2026-10-09 | 用户拍板清理：`LANDMARK_NONE_TAG` 常量删除、`LandmarkSetting.arm_tag` 对 landmark off 返回 `""`（与 encode_subdir 同语义）、cindex `clinic_subdir` 直接取 landmark_tag；测试同步（landmark off 的 result_table_dir = arm_A）；历史名词仅保留在文档层（paths.py 注释 / time_axis.md / arm_registry 遗留对照表） |
| T41 | 脚本编号收尾：旧 S/E2 编号改名与死工具删除（决策点） | `03aa636` | 2026-10-09 | ①删除 `s4_validate_firstwave.py`（Test_2b 首波校验：validate verb 已退役为对照引导、脚本硬编码 apipe 历史目录且指向已清产物）；②改名（旧步骤编号 → 语义名）：`s5b_build_raw_field_bank.py → build_raw_field_bank.py`、`s5b_audit_arms.py → Test_1a_audit_arms.py`、`s5c_merge_t0_bank.py → merge_t0_field_bank.py`、`run_e2_selection.py → run_selection.py`、`run_e2_selection_queue.py → run_selection_queue.py`；③全仓引用同步（exp_queue bank_script/drainer argv、Test_3_search_queue、t6_scheduler、tests、spec/清单/runbook/usage/设计文档）；E2 框架名保留于 `src/selection` 与 `z_notes/E2_Selection_Gain_Algorithm`（test_e2_* 测试名不变）；环境变量前缀（S4_/S5B_/S5C_/T3_/T5_）是臂队列接口约定，保持不动；④退役队列脚本（s4/s5 系列、Test_3_queue.sh、Test_5_*）随本批删除入库；pytest 304 passed 10 skipped |
| T40 | 复审整改批次：2b 链 bank 口径改造 + Test_5 判据 + 守卫指纹化（决策点） | `14ee637` | 2026-10-09 | 全链路偏差复审（第二轮）整改：①2b 链（阶段 4）bank 口径改造（改造不重跑，用户拍板）——s4 网格读 n_event_label（13 主集）、combo → Test_3_{work}_{ds} 切片方案、done_expected 552→220、watch/status 数全部 conf、cmd_2b_encode 臂 A = raw 变体切片零 CONCH、validate 退役引导、runbook 阶段 4 判据/顺序同步（依赖阶段 5 generate/encode）；②Test_5 判据改 13 主集实际枚举 110/65/146(110+36 parked)/65、parked=36(BRCA/LIHC)；③**守卫指纹化**（用户拍板本轮做）——新 `common/fingerprint.py`，field_bank/s5b/s5c 守卫键含模板内容 sha256（改动自动重建），Test_3_arms 切片守卫校验字段位号+患者数；④--arm best 语义修复（best_subset 附录变体）；⑤hgcn 节点编码补患者级过滤；⑥展示层分层改读 n_event_label；⑦文档订正（13 名单拼写、time_axis §3.1、no_mask 残留、run_schemes 退役标注、连字符 flag 改下划线、dataset_source 更名 main13、死代码删除）；pytest 304 passed 10 skipped |
| T39 | 协议 A 主集 = 13 个（label 宇宙有效事件 ≥ 100）（决策点） | `88aec59` | 2026-10-09 | 用户拍板「主实验数据集就是 13 个」：门槛计数口径改为 label 宇宙有效事件（患者级前置过滤同口径），阈值 100 不变；主集 = 原 15 主集 − COAD(90) − KIRC(86)。落点：`common.patient_universe`（label_event_count / tcga_label_event_table / main_datasets_by_label_events 单一事实来源）；Test_3_common / Test_5_common / exp_queue 三处 gate 统一；event_summary 与 manifest 增 n_event_label 列并交叉核对；spec U1 协议 A 表（COAD/KIRC 移入 70-100 档）、§8bis 多模态子集 = BRCA/LIHC（随 13 主集收窄）、experiment_list/runbook/usage 同步（raw bank 13/13、Test_3_arms done ≥ 55 = 13×4+3 HGCN 绑定）；exp_queue.py 与 runbook/usage 工作区版本随本决策点入库；pytest 300 passed 10 skipped |
| T35 | max_epochs 全链统一 12 + 历史遗物全链清洗（决策点） | `cace245` | 2026-10-09 | ①**max_epochs 全链统一 12**：搜索/单变量链默认 None→12（`selection/runner.py`、`greedy/cli.py`、`greedy/univariate_cli.py`、`run_selection_queue.py`），`evaluate_clinic_dir`/`ClinicSubsetEvaluator`/factory 默认 12 恒显式传参（不再依赖 evaluate.py 默认 20）；cindex 链本就 defaults.conf MAX_EPOCHS=12 → 两链训练配置同源，save_best_from_epoch=10 的选择窗口也一致（12 轮下 11-12）；spec §2.2 补统一口径行，"reach 的 c-index 即搜索 best_cv_c_mean" 按构造成立；Clinic_Analyzer/utils/process_args.py 默认 20→12（盘上生效，Clinic_Analyzer 不入库）。②**历史遗物全链清洗（盘上，用户拍板）**：outputs 50G（field_bank/_raw/_merged/A_manual/schemes/greedy/_archive/CPTAC/MMRF 等全部编码与切片）+ results 24G（Test_1a/2a/2b/3/5/6、greedy 搜索 runs、univariate、A_manual_landmark、_runbook、评估缓存 cache.sqlite 等全部结果）+ Clinic_Analyzer/configs/Test_* 队列 conf（含旧 max_epochs=null 行）+ Clinic_Analyzer/logs + results_display 生成物（README/scripts 等入库代码保留）；**保留**：rawdata_stats（现行 landmark-first 统计与 kept_fields）、templates 手填 FIELD_BANK.csv、Clinic_Analyzer/data/splits（协议固定 split）+ datasets_csv label metadata、outputs_pgc（PGC 冻结线）；Test_2b/arm_B/labels 派生 label 无需保留（评估入口自动派生，runbook 阶段 2）。③全链将由用户按 runbook 重跑（干净基座 + 统一 12 轮）。④验证：pytest 296 passed 9 skipped |
| T34 | 编码统一 bank 收尾 + 臂注册表落地（决策点） | `2473a91` | 2026-10-09 | ①编码层收尾：apipe 全量编码路径彻底删除（`src/manual_pipeline/{json2prompt,encode}.py` 与 cli `json2prompt/encode/pipeline` 三子命令，exp_queue 2b encode 入口改报错引导）；磁盘死物清除（`outputs/TCGA-READ/A_manual/D0` 空骨架、`outputs/TCGA_LIHC/B_scan` 8.5G 历史 greedy/FIELD_BANK、`outputs/_archive` 旧 onehot 94M）；编码库存盘点确认 bank 为唯一存活编码（field bank 33/33、raw bank 33/33、bank 切片 15/15；apipe 方案编码/L2-L5 schemes/HGCN_clinic 均 0，CPTAC/MMRF bank-only）——原 json2prompt fail-fast 桩与配套测试一并删除；②命名整顿：新增 `z_notes/experiment_list/arm_registry.md`（**先编码后实验：field bank 为一次性统一编码基座，臂 = {F 字段组合, T 时间口径} 二元组 + 语义名，bank 切片是装配操作非条件因子**；现行 report/deleak/reach/field_raw/field_lm0，退役 report_apipe/deleak_apipe；Test_5 子检查 = 轴 × 臂对；磁盘落点映射表），字母代号 A/B/Bp/C 退役；`Test_5_common.SUB_SPEC` 改语义标签并修复 Bp 回归（T31 更名未同步 SUB_SPEC 标签，5E_3/5M_3 的 deleak 臂重枚举时从不入队——已提交现役的回归）；③Test_4 口径正名：档 2 = deleak 臂 bank 行（现状实现，非"Test_2b 臂 B"），档 1 = 冻结 apipe 历史待 report 臂重建，Δ1 混 apipe→bank 路径差已注明（干净口径 = Test_2b_delta 的 A−B 同路径对照）；④文档同步：spec §7.2/§8bis/§8 三档、实验清单/runbook/usage/命名公约；⑤验证：pytest 296 passed 9 skipped；apipe vs bank 去泄露值实测 56 对 mean\|Δ\|=0.0077（最大 ±0.039）——两臂非冗余，Δ2 同 bank 路径必要性物证 |
| D15 | 新增 TCGA-LUAD/LUSC 数据集 + 共享词表重建（决策点） | `1f0b9b5` | 2026-10-08 | ①A_pipeline_pgc/datasets.json 登记 LUAD/LUSC（数据源 `/data/lizhe/Medteam_projects/Lung/clinical/clinical.cart.2026-06-01.json` 956 例，同文件按 project_ids 拆 478+478，与肾癌三集同模式；多诊断比例 LUAD 233/LUSC 166，D13 口径直接适用）；②frozen_schemes_contract.md 数据集名单 9→11；③词表重建决策：全量 11 集同跑 baseline/hgcn 重构共享 nominal 词表（`baseline_onehot_mapping_tables/category_mapping.json`），旧 9 集 D0–D5/HGCN 产物将随词表变化（旧批次备份 = outputs_pgc_bak_20261008）；L0–L5 独立编码不受词表影响，新集先跑 pipeline 再跑 baseline/hgcn；下游 SurvPGC build_workspace.sh 软链与 hgcn 拷贝待同步 |
| P20 | 口径定案：landmark 三模式 + no_mask 对齐 + shift 删除（决策点） | `c5c2f12` | 2026-10-08 | ①static_only→no_mask 更名（landmark off 语义不变：中央常量 + 33 文件 + 盘上 100 目录 mv，find 零残留）；②新 static_only 模式 = 剔除 diagnoses[]/follow_ups[] 路径族只留稳定字段、独立产物目录（run_field_bank --static_only 入口，none 互斥，未接入队列）；③R0 过时条款删除（no_landmark 整层删 timed 移除，path_contains 名单清除），no_mask 统计产物按 landmark_0 统计重生成（35 数据集 166→784 字段，BRCA 2→20 与 landmark_0 逐字段一致）；④--landmark_shift 整项删除（平移=固定要件③恒开，__noshift 逻辑与 3 个盘上产物全清，不变性证据留历史 cindex.csv 与日志备份；前提查证：gt≤0 全局过滤对所有臂生效→T=0 时要件②③冗余）；⑤E2 链 4 处字面量与 s5b_enqueue 改引 LANDMARK_OFF_TAG，两处迁移回退字面量清除；⑥文档同步；pytest 298 passed 0 failed |
| T32 | Test_1a 噪声本底归零：切片合并 + 编码参数对齐（决策点） | `8a1ff81` | 2026-10-08 | 探针定因：两臂编码 batch_size 不同（t0=64/off=256）→ 同句子 GEMM 舍入差异 ~7e-7 → mask_unaffected Δc 本底（±0.0015）根因；padding 宽度机制未激活（15 集两臂同宽实测；固定 127 重编码探针 cos 仅 0.80~0.85，按用户标准排除）；MLP 重训位确定（同 seed/k/输入两跑逐位相同实测）。修复：①field_bank batch_size 默认 64→256 与 off 臂对齐；②s5b 新增硬校验④两臂全局 token 宽度一致（防 padding 噪声激活）；③新增 merge_t0_field_bank.py（outputs/_merged 变体根：未改动单元格直接复用 off 臂行，零 CONCH 重编码）+ s5c_univariate_enqueue.py（队列 Test_1a_t0_merged，结果落 results/Test_1a/arm_t0_merged）；④显示脚本加 --strict_noise_floor 断言（mask_unaffected Δc 精确 0，违反 exit 1）+ noise_floor_note 归因更新；验证 = 13 稳定集全量 276 字段 STRICT PASS（mask_unaffected 164 字段 Δc 全 0；mask_affected 112 字段效应保留 p90=0.0262），报表 results_display/Test_1a_field_level_merged/；BRCA/GBM 待 raw bank 新字段表重建后补跑；tag 随 static_only→no_mask 更名改引 LANDMARK_OFF_TAG（s5b/s5c/显示脚本） |
| T31 | bank-only 编码统一 + Test_3 两臂更名（决策点） | `5362637` | 2026-10-07 | scheme 句式模板分支整体删除（74 个 template.csv 备份至 z_notes/backup/manual_schemes_template_csv_20261007/），manual_schemes 只保留 fields.json 字段登记（元数据）；Test_3 三臂→两臂：原臂 B（scheme 模板）退役、原臂 B′ 更名臂 B（bank 切片），头条 Δc = C − B；编码统一 bank 切片（materialize_bank_subset 零 CONCH 重编码，与搜索评估同路径）；--landmark_time 值域 {0/365/730, static_only, raw, none=static_only 别名}（raw = mask off + 与 landmark_0 同字段集，时间轴 B_off 对照用；与 static_only 静态字段口径不可混用）；compare 产出 two_arm.csv（原 three_arm 更名，scheme 交叉列删除）；Test_4 去泄露值 = B 行、可达值 = 搜索 best_cv_c_mean；spec §7.2/清单/runbook/usage/命名公约同步修订；pytest 通过 |
| P19 | 接口修订：撤销一键串行设计 + usage GPU/workers 显式化（决策点） | `4fc6dd2` `6ad20fc` | 2026-10-07 | 删除 scripts/runbook.sh：长序列运行、多处需人工核查审计，一键串行不适用（P17 的 runbook.sh 撤销，runbook.md 相应引用改为分步手动执行说明）；usage.md 删「一键串行」节；usage.md 全部 GPU 消费命令按 9f64feb 模式行首内联 env 赋值（默认值可见可改）：编码=FIELD_BANK_GPU/A_PIPELINE_GPU/S5B_ENC_GPU（两编码内核内部覆盖 CUDA_VISIBLE_DEVICES，故不用 CUDA 前缀），训练=S5_GPUS+S5_WORKERS / S5B_GPUS+S5B_WORKERS / S4_GPU_TRAIN+S4_WORKERS / T3_SEARCH_GPUS / T3_GPU+T3_WORKERS / T5_WORKERS，workers 全部显式可配无硬编码 |
| P18 | 接口修订：usage 速查 + 命令块注释化 + 筛选入口恢复开放两步（决策点） | `35be4b8` | 2026-10-06 | 新增 z_notes/experiment_list/usage.md（100 行速查：三句开场+一键串行+分步注释命令块）；runbook.md 命令块全部注释+命令即用风格；删除 scripts/run_landmark_first_filter.py（1443af6 引入的封闭入口），恢复 9f64feb 时代开放两步：run_field_stats --landmark_time 0 → run_field_filter --landmark_time 0 --R3_coverage/--R4_n_unique/--R4_mode_share（命令行可覆盖，默认 0.30/2/0.95）；runbook.sh/spec/tcga_pipeline 文档同步；pytest 302 passed 0 failed |
| P17 | 接口整理 D1/D2：runbook 手册重排 + 串行入口（决策点） | `56ba9c0` | 2026-10-06 | runbook.md 重排为全链八阶段手册（闸门→审查→编码→Test_1a→Test_2→Test_3/4→Test_5→Test_6→报表），每阶段命令块+判据+产物三段式，命令路径随吸收更新为 scripts/run_a_manual.py；scripts/runbook.sh 新建：run_all/stage N/status，判据=队列四桶计数（期望数常量区集中），日志 results/_runbook/，幂等 SKIP；验证：stage 0 两闸门实跑 PASS、stage 8 展示层实跑、status 总览正常 |
| P16 | 接口整理 T32：manual_pipeline 删除 L0-L5/D0-D5 注册（决策点） | `32912d9` | 2026-10-06 | L0-L5/D0-D5 在 gdc 线零消费，彻底删除：schemes.json 删注册+模板目录删；config 删 DEFAULT_TEXT_SCHEMES/D_SCHEME_BY_TEXT_SCHEME、VALID_SCHEME_SOURCES 收窄 gdc；baseline/cindex 删 D 组；hgcn_clinic 删占位符命名空间；三处 manual 主动报错引导；测试改写（代表方案 MULTISURV）；L5_PLACEHOLDER_BY_FIELD_PATH 保留（活代码：词表归一化+rawdata_stats 列，T31 对象）；pytest 302 passed 0 failed；T33 同批：PGC 仓库 hgcn_graph_build.py 路径改指 outputs_pgc（跨仓库盘上，未提交） |
| P15 | 接口整理：PGC 线独立化 + A_pipeline 吸收 + 冻结（决策点） | `337cf3e` | 2026-10-06 | PGC 线独立：A_pipeline_pgc 自包含子项目（内核+common 快照独立复制，无 landmark/cindex，--force 冻结闸门），117 个 L0-L5/D0-D5/HGCN_clinic 产物目录迁至 outputs_pgc/（2.3G），SurvPGC_Workspace 46,848 条 C 软链重指向+build_workspace.sh/Readme 更新（PGC 仓库 SurvPGC_Workspace 不入库，盘上生效）；A_pipeline 吸收：编码内核→src/manual_pipeline/，入口→scripts/run_a_manual.py，模板→templates/manual_schemes/，12 消费点（s4/Test_3/Test_5/leak）更新，三缺口修复（cindex 白名单/encode GPU/hgcn L0-L5 硬要求），A_pipeline/ 删除；冻结契约 z_notes/time_axis/frozen_schemes_contract.md（含 D1-D5 多 6 维、D13 一例差异登记）；验证：pytest 302 passed、json2prompt diff=0、s4/Test_3 冒烟；备注：工作区原有未提交 Test_3 模板改动与 .gitignore 用户行随批入库，Test_6/E2 在途文件未动 |
| P14 | 接口整理 D3：脚本接口顺手清理 | `8d107c0` | 2026-10-06 | 提交 s5_univariate_queue.sh 工作区已有修复（manifest 派生 DS_LIST/EXPECTED、QUEUE_ROOT=Test_1a_t0）；check_search_labels 闸门 FAIL 补 sys.exit(1)（编排判据依赖退出码）；s5b 注释修正报告路径为 results/Test_1a/arm_off |
| P13 | 接口整理 B3：slide 级 label 本地派生 | `a62e4c0` | 2026-10-06 | 新增 scripts/build_slide_metadata.py：P 特征文件名枚举 slide 清单（slide_id=stem+.svs、case_id=前 12 位，等价 PGC pipeline.py 做法），左连接本地 case 级 label；输出与 case 级表分离的 metadata_slide/{study}.csv（避免 clinic-only 链路的缓存哈希/闸门被 slide 行数波及，多模态 conf 解 park 时经 LABEL_FILE_PATH 显式指向）；已生成 5 个多模态 study（brca 1100/coad 417/kirc 350/kirp 278/lihc 360 行，kirc 丢弃 168 = P 目录增量，与调研一致） |
| P12 | 接口整理 B1/B2/B4：label/clinical/split 解耦去 PGC 回退 | `3a21acd` | 2026-10-06 | landmark_labels.resolve_label_file 与 greedy.data（load_survival_table/default_label_file_for）删 PGC 回退——仅本地、缺失即报错；test_survival_metrics 对照源改为 tests/_vendored 快照（122 行原版 vendored），不再读 PGC 仓库，SurvPGC env 下 21 测试全过；Clinic_Analyzer 不入库（P3 裁定）：run.sh（删 prefer_existing_path）、registry.py、defaults.conf 同步去回退、SURVPGC_ROOT 语义收窄为外部特征根（P/G/omics/HGCN），仅盘上生效 |
| P11 | 接口整理 A2：死分支删除 | `f324753` | 2026-10-06 | linear_probe 旧 mask 口径（t_record_le_last_time，以 gt 为 last_time，CLI 无路径可达）整支删除，landmark_policy 参数随死分支移除；check_search_labels 死常量 MONTHS_TO_DAYS（30.44）删除、月空间比较注释修正（该文件首次入库） |
| P10 | 接口整理 A1：协议数值常量集中 | `b8c851d` | 2026-10-06 | 新增 src/common/constants.py：DAYS_PER_MONTH（月→天反推）、LABEL_MONTHS_TO_DAYS（30.44，仅登记为 PGC 外部标签除数）、DAYS_PER_YEAR、LANDMARK_TIMES；landmark_labels/baseline/onehot/converters 与测试内联 365.25 全部改引用 |
| P9 | 收尾：R2 移除 + legacy 回退映射删除 + static_only 更名 + 术语修订（决策点） | `4fac584` `5afccf3` | 2026-10-05 | R2（timepoint 标记）移除——无下游消费者，时点语义由 landmark-first R3 承载；paths.py 三组 \*\_LEGACY 目录回退映射删除（旧名目录已不存在），LEGACY_TO_TEST_RESULTS 保留（历史 run_config 字面量仍被 Test_2b 展示消费）；landmark_none → static_only 全量更名（36 rawdata_stats + 35 outputs bank 目录，代码/测试同步，Clinic_Analyzer registry 盘上同步）；「官方」称谓废弃（唯一官方 = TCGA GDC 词典），kept_fields 等一律称「现行」 |
| D13 | landmark-first 扶正 + 旧 raw-first 运行清理（决策点，选项 C） | `3b1570d` | 2026-10-05 | t0stats 产物扶正为现行 `landmark_0/kept_fields.json`（36 数据集）；`run_field_filter` 默认消费 landmark 统计；删除旧口径下游 23G（field bank 921M + `outputs/_raw` 17G + `results/Test_1a` 5.2G），旧 kept_fields 与两臂 field_cindex 移走 `z_notes/backup/landmark_first_promotion_20261005/`；清理清单 `z_notes/cleaned_runs_landmark_first_20261005.md` |
| G6 | TCGA 处理流程一页地图 | `8b87e45` | 2026-10-05 | `z_notes/tcga_pipeline/tcga_pipeline.md`：八阶段流程（扫描→统计→筛选→Field Bank→schemes→label→评估→报表）+ 两条筛选链对照（raw-first vs landmark-first）+ 关键口径一句话版 |
| D13 | 主诊断时间锚点修正（决策点） | `94f3da9` | 2026-10-06 | get_primary_diagnosis 改为 days 锚定（flag 仅 tie-break）；修掉 SKCM 型「随访记录被当主诊断 → 真实 t0 分期被占位符覆盖」；修后 MMSURV 两臂取值全库一致（0/470）；受影响数据集 arm A 工件需重编码 |
| T28 | 论文字段存在性审计 | `b5681fc` | 2026-10-05 | 论文字段缺失被静默占位符化：29 项根本不存在 + 60 项近零（`z_notes/temp/field_existence_audit.md`，字段轴链低估论据） |
| T27 | Test_1a 存在性头条图 | `e9fc79f` | 2026-10-05 | 新增 Main_field_existence 图（coverage 崩塌散点 + 逐数据集准入构成）；头条命题改为「时间口径决定单字段是否存在」，172/468 在 t0 下不存在或退化 |
| G5 | 文档体系整理（决策点） | `7b46233` `90df0eb` `7b6e664` | 2026-10-05 | 删 9 个遗物文档；登记表统一为 D/T/P/G 编号；spec §9 提交协议修订（只有决策点才提交）；README 合一导航；旧日志归档 backup/ |
| D8 | landmark-first 字段准入（决策点） | `1443af6` | 2026-10-05 | t0 口径字段统计 + R0-R6 重跑；172/468 字段排除；Test_1a 报表准入集 296 字段 |
| D7 | gt≤0 全局剔除（决策点） | `2a1ee01` | 2026-10-05 | 训练/评估全局过滤 gt≤0 占位坑患者（label 层、splits 不动）；rawdata_stats 分类计数 + 排除清单；MMSURV 132 confs 重跑：59/66 对 Δ 逐位归零，7 对残差根因 = 特征工件不一致 |
| T26 | Test_3 局部预览 + 搜索修复提速 | `a50dedc` `ae630bd` `b2c7ade` | 2026-10-04 | 三臂表局部预览；conf 分裂修复、按 GPU 配置 drainer |
| T25 | Test_3 停止标准修订（决策点） | `08aaa36` | 2026-10-04 | gain-only δ=0.005 替代 sig_stop |
| T24 | 头条图重设计 + 修订 | `eda5c36` `d94a445` | 2026-10-04 | Test_1a/1b 头条图重设计（密度分组图 + 山脊图），指标口径不变 |
| T23 | Test_4 三档表预览 + 柱图 | `44898f5` `47f2707` | 2026-10-04 | 三档汇总表局部预览（64 行）+ 均值柱状图 |
| T22 | Test_5 批跑基建（决策点） | `977a273` | 2026-10-04 | 批跑基建 + diff=0 小样验证关闭 + GPU0-3 投放 |
| P8 | baseline 编码批产 | `a444c56` | 2026-10-03 | 188 编码产物，幂等验证通过 |
| P7 | cox 自检修复 + 补记 | `7cfd516` `a6dde93` | 2026-10-03 | tie 翻转根因修复；arm_A cox 时代差异记录；训练限 GPU0-3 |
| P6 | HGCN 等价放行确认（决策点） | `b525f76` | 2026-10-03 | HGCN L0-L5 等价 → 放行；产物维持冻结 |
| P5 | HGCN 编码落地 | `3f57887` | 2026-10-03 | 任意 scheme + landmark 编码，等价性回归通过 |
| P4 | Q 离线重算 | `1507cba` | 2026-10-03 | 离线重算脚本 + 训练侧 metrics-input 落盘 |
| T21 | Test_5 方案修订（决策点） | `0be1511` `37b49ca` | 2026-10-03 | HGCN 不纳入 → 编码先落地、模型暂不接入 |
| P3 | Q 指标修复 + 补记 | `830efd6` `bf804c5` | 2026-10-03 | survival_metrics 移植 + cox Breslow；Clinic_Analyzer 不入库裁定 |
| T20 | Test_5 规格落地（决策点） | `b8f4f28` | 2026-10-03 | E/M/Q 三轴不变性规格 + HGCN 产物备份 |
| T19 | Test_3 链恢复（4 连） | `546ed9b` `556eae1` `0d502c7` `f4e1a5f` | 2026-10-03 | 臂 B 陈旧行修复、早停语义核对、搜索与臂 C 链恢复、遗留归档 |
| T18 | Test_2a 新口径重跑 | `027673b` | 2026-10-03 | 值来源槽位 t_hi 判定的泄露审计重跑 |
| T17 | Test_1b 主图拆分 | `e0a7228` | 2026-10-03 | topk 重叠拆两张 Main |
| T16 | Test_2b 主图改版 | `1f5fd04` | 2026-10-02 | 两档值直画（橙=论文报告值，蓝=去泄露值） |
| G4 | 结果前缀规范 + 目录 README | `41a3617` `e2ec56c` | 2026-10-02 | Main/Appx/Raw/Meta 前缀重组 + 结果目录 README 入库 |
| P2 | 命名统一迁移（决策点） | `c08bf04` `60148c6` `b698cb7` `e66828e` `1ca3f45` | 2026-10-02 | 三处目录 Test 编号主键统一：文档层 → 路径登记中心 → configs/results 物理迁移（基线归档先行） |
| T15 | Test_3 批跑终止归档 | `9dc0c5b` | 2026-10-02 | 批跑停止、进度留盘 |
| D6 | 编码噪声本底存档 | `2ebcc58` | 2026-10-02 | CONCH 全局 padding 长度敏感性记录（文档已随遗物删除） |
| T14 | Test_3 字段轴链落地 | `1bb2a36` `c035a17` `479518f` `14aa395` | 2026-10-02 | 搜索队列 + 三臂 B′ 全量 + 臂 C 自动接力 + 比较脚本与 Δc 图；missed_fields 遗漏字段清单产出于此 |
| T13 | Test_1a off 臂落地 | `1d3b9bb` | 2026-10-02 | off 臂（raw 变体）落地 + Δc 报表 |
| T12 | 训练范围限定（决策点） | `5594e0b` | 2026-10-02 | 训练限 n_event ≥ 100 的 15 主集 |
| T11 | Test_1b 落地 | `8db193a` | 2026-10-02 | 三指标 + 四档分层 + top-k 重叠 |
| G3 | 实验编号重组（决策点） | `0c3a3a7` `bb1495b` `27e0bf4` | 2026-10-02 | Test_1 动机 / Test_2 高估 / Test_3 低估 / Test_4 三档表；清单改列与执行口径说明 |
| T10 | H3b 取消 | `82da8d2` | 2026-09-30 | 单字段排序对照取消 |
| G2 | 实验命题总表（3 迭代） | `eb00fbe` `2813dad` `049aea4` | 2026-09-30 | 命题总表补写 / 改写 / 补全 |
| T9 | H2 步骤1（冒烟中止） | `2c492dd` | 2026-09-30 | 自定义方案生成与三臂对照脚本 |
| T8 | leak_rate 口径纠错（决策点） | `d93a0f3` | 2026-09-30 | 改为追踪论文管线实际输入的时间槽 |
| T7 | 单字段泄露对照 | `fd2dc3e` | 2026-09-30 | 串联 H1a 与 H1b（Test_1a 前身） |
| T6 | Δc 对照报表 | `0c256dd` | 2026-09-30 | 报告值 vs 去泄露值 |
| T5 | 贪婪停止标准确认（决策点） | `eef900e` | 2026-09-30 | sig_stop 阈值早停 0.005 |
| T4 | Test_2b 批跑完成 | `e4178e0` `5bcb33d` `96ecde7` `ee3ba89` `02f4100` | 2026-09-30 | 138 组合×2 臂×2 分析器放量，552/552 confs 完成；期间 watch 判活修复、GPU 迁移与 drainer 重启 |
| D5 | n_event 判据补全 | `854de4e` | 2026-09-30 | 70-100 带 CI 不排名；33 TCGA 计数校正 |
| P1 | landmark 管线扩展（决策点） | `c5f1e9e` `ee8d688` | 2026-09-30 | A_pipeline --landmark_time 扩展与冒烟自检；放量确认 |
| D4 | 数据协议 A 判据（决策点） | `f787410` `4c0aeaf` `a9a051a` | 2026-09-30 | n_event 四档：≥100 / 70-100 / 30-70 / <30；全部按 A 判据执行，B/C 存档不执行 |
| D3 | 门槛锚点 + HGCN 绑定 | `9937ba9` | 2026-09-30 | 门槛锚点改由效应量先验反推（未解决）；HGCN 按癌种绑定 |
| D2 | 范围纠正（决策点） | `84c68a3` | 2026-09-29 | 仅 33 TCGA；外部数据集暂不纳入；未确认事项先报告 |
| T3 | 删除 E 系列结果（决策点） | `2144102` | 2026-09-29 | 按方案 B 删除 E 系列结果，释放约 200GB |
| T2 | 泄露审计初版 | `2f4e0c1` `5dd455a` | 2026-09-29–30 | 审计模块与全数据集审计；按新绑定重跑（HGCN 仅本癌种，剔除 CPTAC/MMRF） |
| D1 | 时间口径变更（决策点） | `9ff280d` `fc019b3` | 2026-09-29 | 经典 landmark 三要件确立；默认 landmark_0，landmark_none 更名 static_only |
| T1 | 可用数据集评估 | `6b04cc0` | 2026-09-29 | 评估脚本 + 初版 manifest（Test_0 前身） |
| G1 | 规格与日志建立 | `a14e01a` | 2026-09-29 | H 系列规格与执行日志（Test_ 系列前身） |
| — | 前史（19 提交） | `21bf422` … `9f64feb` | 2026-07-27–09-12 | 仓库初始化 → 多数据集集成 → 贪婪部署 → A/B 管线演变与 A 清理 → GDC/CHC 数据接入 → E1/E2 实验组织 |

| G10 | 实验报告恢复具体中文名称 | （未提交） | 2026-11-26 | 按用户纠正，将30份报告及文档目录改为描述性中文名称；编号仅作索引辅助；入口 z_notes/experiments/实验总索引.md；同步文档链接与脚本文档引用，保留Exp04_time及现有结果路径，不改实验内容与数值结果。 |

| G11 | 实验报告统一编号加具体中文名称 | （未提交） | 2026-11-26 | 按用户纠正，为24份当前实验报告文件名和标题补回所属编号，保留完整中文实验名称；同步索引、报告链接与脚本文档路径，不改分组、实验内容和结果。 |
