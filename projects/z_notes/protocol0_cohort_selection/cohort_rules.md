# 规则0：队列与患者筛选

本协议由主管线 **B（确定癌种、OS/PFI及患者范围）** 引用，定义研究支持，不定义字段对象、landmark取值或模型编码。完整流程见[Main 字段管线说明](../../results/main_pipeline_reconnect_20261212/Main_管线改造与验收.md)，相关协议见[总纲](../protocol_sum.md)。

当前主线为排除PCPG后的32个TCGA癌种、固定split共10,494名患者，按既定24 OS／8 PFI路由。PFI癌种为BRCA、DLBC、LGG、PRAD、READ、TGCT、THCA、THYM，使用现行CDR-PFI标签及对应split；OS使用既定OS标签。旧“14主集”、有效事件≥100及四档不再作为当前遍历或训练的准入条件。实验五按其正文冻结四个OS癌种的共同多模态患者，不把全临床人数当作该实验分母。

核对时必须先按端点选源：OS使用`Clinic_Analyzer/data/datasets_csv/metadata/<study>.csv`与`Clinic_Analyzer/data/splits/5foldcv/<study>/splits_*.csv`；上述8个PFI癌种使用`results/labels_cdr_pfi/<study>__landmark_0.csv`与`Clinic_Analyzer/data/splits/cdr_pfi/<study>/splits_*.csv`（例如BRCA的study为`tcga_brca`）。不能拿PFI标签与标准OS split交叉核对；CDR-PFI标签与对应cdr_pfi split的支持逐数据集一致。

## 0.1 患者层：保留gt≤0全局过滤

- 既定规则不变：ground_truth_time≤0的患者从各实验臂排除，split文件不因此重写。实现为`Clinic_Analyzer/datasets/dataset_survival.py::_drop_nonpositive_time_labels`；时间判定见[规则1](../protocol1_landmark/time_axis.md)。
- 旧源数据存在死亡时间0占位及负末次随访时间；不能把这些行补成正时间。加载器保留NaN的行为不是正式评估可使用缺时间患者的许可，缺时间／事件或其他非法标签须报告并按既定评估规则拒用。
- 原始记录审计、合法标签集与固定split支持是不同分母；不能把原始病例数或旧事件表总数直接代替训练人数。

## 0.2 固定患者、标签、split与输入对齐

- 从既定端点配置和固定split确定本实验患者；逐项核对源label、临床内容及所需模态支持。缺文件、缺患者、重复ID或长度不符须报告，不静默取交集缩小队列，不补齐、截断或重新分折。 固定split并集须与本文声明的snapshot患者支持一致，并由对应端点label完整覆盖。源label元数据可含固定队列之外的病例，须区分并报告差集，不能因此把它们加入既定split。核对结果：32 数据集 split 与 snapshot 均一致（共 10,494 人），split内缺label为0；源label在COAD/KIRC/KIRP/LIHC分别另有28/189/34/20人。因此旧“源label全集＝split并集”不适用于这四份当前元数据文件，不能直接恢复成全库断言。
- 字段统计与编码使用声明的患者支持；词表和缩放仅按每折实际训练患者拟合。raw审计可保留原始病例全集，但须明确与实验分母不同。
- OS/PFI端点、标签路径和split必须一致；当前整理不重新构建Liu2018结局，也不根据旧OS示例覆盖PFI。
- `n_event`与`n_event_label`等旧计数仍可用于描述支持和旧结果解释；它们不自动触发当前数据集降级、重分折或删除。

## 0.3 历史事件数分档（2026-10-09，保留作旧结果解释）

- **计数**:`n_event_label` = label metadata 中 censorship==0 的行数(raw n_event 含从不进训练的病例,
  不再用于门槛;event_summary / manifest 的 `n_event_label` 列为审计对照)。
- **四档**:

  | n_event_label | 处理 | 数据集 |
  |---|---|---|
  | ≥ 100 | 主图,干净集(训练/搜索只在此档新增训练) | **14 主集**:BLCA / BRCA / GBM / HNSC / KIRC / LAML / LGG / LUAD / LUSC / OV / PAAD / SKCM / STAD / LIHC(2026-10-12 label 全表口径重建后 KIRC 175 回归;COAD 95 出主集) |
  | 70–100 | 进主图,必须报告 CI,不参与严格排名 | CESC / MESO / ESCA / UCEC / SARC / COAD |
  | 30–70 | 补充材料,bootstrap CI,不排名 | UVM / ACC / UCS / KIRP |
  | < 30 | 定量图不收录;单列"低事件组"定性讨论 | 9 个低事件集 |

- 名单**不硬编码**,派生自 `common.patient_set::main_datasets_by_label_events(threshold=100)`。

## 0.4 更早的作废口径（仅供追溯）

- D1 暂定档(≥150/70/30、event_rate<0.1 降级、EPV 每折≥10×字段数、manifest `provisional` tier 列):
  曾由≥100四档取代；四档本身也不再作为当前32癌种的训练门槛。历史明细见执行日志D4／D5／T39。
