# 数据规则总纲

本页保留规则0／1／2的数据处理调用关系，并链接矩阵之后的规则3训练与评估。字段管线按步骤引用相应协议，协议正文不从历史运行日志重新推导；用户后续明确裁定覆盖对应旧条款。本文不复制各协议的详细规则。

| 协议 | 管线引用位置 | 说明 |
|---|---|---|
| [规则0：队列与患者筛选](protocol0_cohort_selection/cohort_rules.md) | **B** 确定癌种、OS/PFI及患者范围 | 当前32癌种、固定split、标签与支持；旧事件数分档只解释旧结果 |
| [规则1：时间轴与landmark](protocol1_landmark/time_axis.md) | **D** 判定T0可用记录 | t_record判据及临床可用性；[推导与实例](protocol1_landmark/t_record_derivation.md)、[轴锚点审计](protocol1_landmark/index_date_anchor_audit.md)保留为依据；[t_write](protocol1_landmark/t_write.md)不参与landmark |
| [规则2：字段处理](protocol2_field_processing/field_filter.md) | **C／E／F／G／I** 的对应字段处理规则 | 对象/字段定义、取值与冲突、R/V、用途池及编码；不把C的对象分组混同R5预测实验，也不恢复旧R3/R4硬删阈值 |
| [规则3：训练与评估](protocol3_evaluation/evaluation.md) | **J之后** 的模型训练、评分与汇总 | 当前旧临床训练设置、分箱与删失参考、C/NLL/v、分层配对bootstrap；实验配置另见experiments |

完整数据流 **A→B→C→D→E→F→G→H→I→J** 见[Main 字段管线说明](../results/main_pipeline_reconnect_20261212/Main_管线改造与验收.md)；[字段主管线定义](tcga_pipeline/field_main_pipeline.md)说明各阶段职责，snapshot只是H的编码前保存节点。

| 其他内容 | 既有入口 |
|---|---|
| 实验目标、比较配置与研究输出 | [实验执行清单](../experiments/实验执行清单.md)及同目录实验一至五 |
| 逐族处理与真实病例 | [Main](../results/main_pipeline_reconnect_20261212/Main_管线改造与验收.md)、[对象组织依据](tcga_pipeline/field_multirecord_objects.md)；含真实病例，原始审计与固定 split 分母分别说明 |
| 参考文献与论文附录 | [reference/](reference/)，集中保存论文PDF及Liu2018附录；OS/PFI 的核对口径与任务说明见[规则0配套说明](protocol0_cohort_selection/OS_PFI实现与Liu2018表3核对说明.md)（审计产物已归档） |
| 旧实现说明 | [backup/experiment_list/](backup/experiment_list/)、[backup/a_manual/](backup/a_manual/)，只用于对应旧版本追溯 |
| 旧PGC冻结资产 | [frozen_schemes_contract](protocol2_field_processing/frozen_schemes_contract.md)，只适用于该支线，不代替现行临床输入 |
| 版本与审计记录 | [Main 实验协议差异审计](../results/protocol_audit_20261213/Main_实验协议差异审计.md)；文档更新不改变代码与结果的验证状态 |

当前模型输入为 type-wise 两态编码；旧三态结果属于旧编码，不用于两态实验。当前执行只按规则0／1／2／3及实验正文。
