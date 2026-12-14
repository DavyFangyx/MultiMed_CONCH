> 本文件记录 OS/PFI 与 Liu2018 表3的核对口径和任务要求，不是当前训练或标签重建的执行指令；审计产物归档在 `_archive_20261212/results/liu2018_endpoint_audit/`。

# 本地 OS 和 PFI 实现与 Liu2018 表3核对说明

本阶段有两个目的：核对本地数据的人数、OS/PFI 事件数与 Liu2018 表3是否一致；独立检查 PFI 的事件判定和首次事件时间是否正确。执行 Agent 先实现并审计结局，不进入模型训练，不替换现有 Clinic 标签。

**事件总数相同只能说明汇总数量一致，不能证明患者级标签或事件时间正确。** 数据差异和实现错误必须分开报告；禁止为了对齐论文而补值、删人、截断时间或修改事件定义。

## 1 范围与本地来源

工作目录为 `CONCH-main/projects`。仅使用本地文件，不下载 TCGA-CDR、GDC 更新数据或其他结局表。

| 来源 | 路径 | 用途 |
|---|---|---|
| 论文 | `z_notes/reference/An Integrated TCGA Pan-Cancer Clinical Data Resource to Drive High-Quality Survival Outcome Analytics.pdf` | 表3，以及 STAR Methods 中的终点定义、特殊病例处理、文件优先级和时间零点 |
| JSON | `datasets.json` 指向的 `ClinicDatasets/gdc_clinical/raw_json/TCGA-*.json` | 检查当前 Clinic 使用的本地病例与结局信息 |
| BCR Biotab | `ClinicDatasets/gdc_clinical/biotab/TCGA-*/` | 从本地 patient、follow-up 和 NTE 原始表独立重建结局，与论文比较 |
| 现有 OS 统计 | `rawdata_stats/_shared/event_summary.csv`、各癌种 `event_stats.csv` | 回归对照，不能作为重新推导结局的输入 |
| 历史事件影响分析 | `rawdata_stats/_shared/event_impact_analysis/` | 说明原有 OS 统计背景，不作为 PFI 正确性的真值 |

按表3核对全部33个 TCGA 癌种。PCPG 只参加这次原始数据审计，不改变用户后续排除 PCPG、使用32个癌种的决定。LAML 只计算 OS，PFI 为不适用；不把缺数据解释成零事件或全部删失。本阶段不实现 DFI/DSS，也不重现表3推荐符号背后的随访充分性检验。

Biotab 和 JSON 分别计算，按患者 ID 核对，不能拼接成一套混合标签。Biotab 更接近论文使用的 BCR 表结构，但不能据此宣称它就是论文最终人工整理的同一快照。

本地初查已有33个 Biotab 癌种目录、226个 txt 文件；其中 patient 表 BRCA=1097、DLBC=48、TGCT=134、LUAD=522、UCEC=548。这些人数比 JSON 更接近表3，但也存在 CHOL=48 对论文45、GBM=599 对596、READ=171 对170的差异。执行时重新统计，不能通过裁剪患者集强行对齐。

## 2 实现落点与现有读写方

先用 `rg` 扫描整个仓库中拟改路径、函数和产物的全部读写方，列出清单并逐个适配。优先复用现有 `scripts/run_event_stats.py`，增加独立的 `--liu2018_audit` 模式；不新增独立入口脚本。审计模式必须直接读取本地原始数据，不读取旧 `time_write/patient_time_stats.csv` 来冒充重新计算。

| 已知落点或读写方 | 本阶段要求 |
|---|---|
| `scripts/run_event_stats.py` | 承接审计入口；原默认行为及旧输出保持原义 |
| `src/time_stats.py` | 只核对现有 OS 逻辑；不改其现行时间轴和字段槽位逻辑 |
| `src/common/clinical_io.py`、`src/common/datasets.py` | 复用路径及癌种别名处理；审计中不得沿用“重复 ID 保留首次”来掩盖冲突 |
| `tests/test_event_stats.py` | 增加本次 OS/PFI 判定、解析和核对测试，保留原有回归测试 |
| `scripts/fold_event_counts.py` | 仍读取旧 OS 统计，本阶段不拿它统计 PFI |
| `src/common/patient_set.py` | 仍按旧 OS label 和 `censorship` 计数，不用于论文复现的患者资格 |
| `Clinic_Analyzer/dataset_deployment/scripts/rebuild_labels.py` | 不运行，不覆盖正式 metadata |
| `Clinic_Analyzer/datasets/dataset_survival.py`、`src/manual_pipeline/landmark_labels.py` | 本阶段不接入、不运行；PFI 支持和默认 OS 列问题留到审计后处理 |

新增审计文件只写 `results/liu2018_endpoint_audit/`，不覆盖 `rawdata_stats`、正式 metadata、split、field bank 或既有实验结果。需要支撑函数时，保持实现集中，不顺带重构其他管线。

## 3 患者集与解析规则

### 3.1 先审计原始患者集

JSON 按配置读取全部 TCGA 病例，Biotab 以各癌种 patient 表的唯一 `bcr_patient_barcode` 为基准。随访或 NTE 中出现、但 patient 表不存在的患者单列为孤立记录，不静默纳入或丢弃。分别输出 JSON 独有、Biotab 独有和共同患者。

主键对应为 JSON `submitter_id` 与 Biotab `bcr_patient_barcode`。GDC UUID、切片 ID、随访 ID 均不能代替患者主键；`TCGA_LIHC` 仅作配置别名，比较时癌种统一为 LIHC，不重命名原路径。

论文比较使用原始临床患者集，不先取 OS label、split、WSI、RNA、embedding 或模型可用患者的交集，不应用现行训练协议的 `gt<=0` 剔除和事件数门槛。这是独立审计，不修改现行训练协议；另列目标终点缺时间、零时间、负时间的数量。

### 3.2 Biotab 必须读取全部相关表

读取 `clinical_patient_*`、所有版本普通 `clinical_follow_up_*`、`clinical_nte_*` 和随访下 `clinical_follow_up_*_nte_*`。只读取最新版本或只读取带 follow-up 的 NTE 会漏事件。药物、放疗、OMF 表不得未经定义核验就当成 NTE；不能把既往其他恶性肿瘤自动计入。

本地 txt 为制表符分隔，前三行通常依次为字段名、字段说明和 CDE ID，正文从第四行开始。逐文件核验结构，不能把第二、三行作为患者。核对每行列数；发现长度不一致，报告文件和行号，不用截断、补列或 `zip` 静默丢字段。

保留每条记录的文件路径、行号、原字段、原值、患者 ID 和可用随访 ID。NTE 与随访优先按患者及 `bcr_followup_barcode` 关联，禁止仅按患者多对多连接导致行数膨胀。无法定位到某次随访的 patient 级 NTE 仍保留其事件证据，不虚构父记录。

缺失编码按原文保留并区分，例如 `[Not Available]`、`[Unknown]`、`[Not Applicable]`、`[Discrepancy]`。缺失不是 NO、Alive、TUMOR FREE 或时间0。数字解析失败必须报告，禁止用 `errors='coerce'` 后无记录地吞掉异常。

本地部分类型含 `|` 多值。逐项解析并保留来源；若类型、日期等关联数组长度不同，不截断或做笛卡尔积。完全相同的重复证据可在记录重复清单后只计一次；同一 ID 的不同内容必须保留并核查，不能保留第一行或最后一行解决冲突。

## 4 OS 定义与状态合并

OS 从初始诊断至任何原因死亡。确认存活的患者在末次有效接触时删失。原始状态未知时保留无法判定，不自动归为删失。

Biotab 使用 `vital_status`、`death_days_to`、`last_contact_days_to`，汇集 patient 与全部普通随访记录。论文要求按临床随访长度处理文件优先级，不能按文件版本号、`form_completion_date` 或文件修改时间挑最新一行。保存用于最终判定的证据；同一患者不同死亡日期、死亡后仍出现存活随访等矛盾逐项报告。

| 情况 | OS 事件 | OS 时间 |
|---|---:|---|
| 明确死亡，死亡时间可确定 | 1 | 死亡时间 |
| 明确死亡，但死亡时间缺失 | 1 | 缺失，单列为事件缺时间 |
| 明确存活，未被可信死亡证据更新 | 0 | 全部有效接触记录中的最大天数 |
| 无法确定最终生命状态 | 缺失 | 保留可用证据，不能生成完整标签 |

JSON 使用 `demographic.vital_status`、`demographic.days_to_death`，存活接触候选来自全部 `diagnoses[].days_to_last_follow_up` 和 `follow_ups[].days_to_follow_up`。与现有代码单独比较：`src/time_stats.py::_collect_days_to_last_follow_up` 当前是 diagnosis 有值就不再比较 follow-up，不能未经核查就认为与论文“全部接触记录取最大”相同。

论文另记载一例 patient 表 Alive、有随访时间，后来随访 Dead、却无死亡时间，作者保留较早 Alive 记录。本地发现同类情况时列出原始证据和论文规则，只有证据满足该情形才采用该分支，并保留死亡缺时间警示；不能泛化成所有死亡缺时间者都回退删失。遇到无法消解的状态冲突，不按事件数接近论文与否决定取舍。

## 5 PFI 定义与首次事件时间

PFI 采用论文主定义，起点为初始诊断。首次疾病进展、局部或区域复发、远处转移、新原发肿瘤，或带瘤死亡均为事件。新原发肿瘤包括其他器官；已确认 NTE 但类型缺失的病例也纳入。无须先达到无病状态，不按 DFI 规则排除基线 Stage IV。

### 5.1 事件证据

| 用途 | Biotab 字段或记录 | JSON 字段或记录 |
|---|---|---|
| 明确发生 NTE | `new_tumor_event_dx_indicator=YES`；或真实 NTE 表中的有效事件类型、诊断日期证据 | `follow_ups[].progression_or_recurrence=Yes`；有值时核对 diagnosis 同名字段 |
| 事件类型 | `new_tumor_event_type`、`new_neoplasm_event_type` | progression/recurrence 相关类型及证据字段 |
| NTE 日期 | `new_tumor_event_dx_days_to`；历史别名 `days_to_new_tumor_event_after_initial_treatment` 须依据所在表字段说明确认同义 | `follow_ups[].days_to_progression`、`follow_ups[].days_to_recurrence`；有值时核对 `diagnoses[].days_to_recurrence` |
| 死亡 | `vital_status`、`death_days_to` | `demographic.vital_status`、`demographic.days_to_death` |
| 肿瘤状态 | patient/普通 follow-up 的 `tumor_status` | `follow_ups[].disease_response`、`diagnoses[].last_known_disease_status` |
| 删失接触时间 | `last_contact_days_to` | diagnosis 和 follow-up 的有效随访天数 |

执行前列出实际字段及全部类型枚举并逐项建立映射，覆盖本地 `Progression of Disease`、`Locoregional Disease`、`Intrahepatic Recurrence`、`Extrahepatic Recurrence`、`Intrapleural Progression`、PRAD 的 `Biochemical evidence of disease` 等历史写法，不能只匹配英文 recurrence/progression 两个子串。若某枚举含义无法由本地字段说明和论文确定，报告并询问，不为增加事件而猜测归类。

真实 NTE 表中只有 ID、其余全缺失的空壳行，不算发生事件。类型 `No New Tumor Event` 不是事件；类型缺失但明确 YES 的记录是事件。若 indicator、类型、日期互相矛盾，保存矛盾，不用任一字段无条件覆盖其余字段。

### 5.2 时间与删失

| 情况 | PFI 事件 | PFI 时间 |
|---|---:|---|
| 明确 NTE，首次时间可确定 | 1 | 首次符合定义的 NTE 时间；若还存在可判定的带瘤死亡，比较两类事件的先后 |
| 无 NTE，确认带瘤死亡 | 1 | 死亡时间 |
| 明确 NTE，但首次事件日期不可确定 | 1 | 缺失，标为首次事件时间无法确定 |
| 未发生上述事件，确认存活 | 0 | 末次有效接触时间 |
| 无此前 NTE，确认无瘤死亡 | 0 | 死亡时间 |
| 无 NTE，死亡时肿瘤状态无法确定 | 缺失 | 保留死亡时间及状态证据，不能默认算事件或删失 |

对日期确定且无更早未定时事件的候选取最早值。若一条明确的更早 NTE 没日期，另一条晚期 NTE 有日期，不能把晚期日期冒充首次时间。也不能因患者后来带瘤死亡就用死亡日期填补已知 NTE 的缺失日期。

“带瘤死亡”先检查死亡记录中的肿瘤状态，并核对相关随访的临床时间。缺失时不能使用“曾经任意一次 WITH TUMOR”替代死亡时状态；若只能靠跨记录推断且论文未给出足够消歧规则，保留无法判定并列入差异报告。JSON 的 `WT-With Tumor` 本身不是进展事件；`TF-Tumor Free` 不能撤销更早已经发生的 NTE。

不能使用 `days_to_follow_up`、`last_contact_days_to`、手术日期、入库时间或 `form_completion_date` 替代 NTE 日期。`days_to_progression_free` 是确认无进展的时间，不能当进展时间。基线已有转移不等于诊断后的新转移；不能把全部死亡都算 PFI 事件，那会改变为另一种终点。

### 5.3 零点与论文人工处理

以各来源的真实诊断锚点计天，不把两套来源的天数直接拼接。SKCM 尤其核对 Biotab 的初始诊断轴和 JSON `index_date`/`days_to_diagnosis`；未确定偏移时，时间差不能直接解释成算法错误。

论文曾将部分负 `last_contact_days_to` 和负 NTE 日期设为0。本项目禁止补值、截断，因此此次本地审计保留原值、记录异常及其数量影响，不自动执行负数归零。这可能造成与作者整理表的差异，必须明示；不能通过放宽验证或调整数据消除差异。0与负数也不能在论文原始数量比较前静默剔除；它们不进入未来训练的资格判断留到下一阶段。

论文还包含人工复核病例，特别是肿瘤状态与死因冲突。无法从本地材料重建作者判断时，记录为未解决，不凭癌种名或表3目标数修正个体标签。

## 6 表3固定对照值

下表逐项抄自本地论文表3，正文页405–406。只核对 OS/PFI。`NA` 是不适用，不是0。推荐与谨慎符号不影响是否进行原始数量审计。

| 癌种 | N | OS Event | OS Censored | PFI Event | PFI Censored |
|---|---:|---:|---:|---:|---:|
| ACC | 92 | 34 | 58 | 49 | 43 |
| BLCA | 412 | 181 | 231 | 177 | 235 |
| BRCA | 1097 | 151 | 946 | 145 | 952 |
| CESC | 307 | 71 | 236 | 71 | 236 |
| CHOL | 45 | 22 | 23 | 23 | 22 |
| COAD | 459 | 102 | 357 | 123 | 336 |
| DLBC | 48 | 9 | 39 | 12 | 36 |
| ESCA | 185 | 77 | 108 | 87 | 98 |
| GBM | 596 | 491 | 105 | 506 | 90 |
| HNSC | 528 | 223 | 305 | 198 | 330 |
| KICH | 113 | 13 | 100 | 17 | 96 |
| KIRC | 537 | 177 | 360 | 162 | 375 |
| KIRP | 291 | 44 | 247 | 58 | 233 |
| LAML | 200 | 133 | 67 | NA | NA |
| LGG | 515 | 125 | 390 | 192 | 323 |
| LIHC | 377 | 132 | 245 | 185 | 192 |
| LUAD | 522 | 188 | 334 | 213 | 309 |
| LUSC | 504 | 219 | 285 | 149 | 355 |
| MESO | 87 | 74 | 13 | 61 | 26 |
| OV | 587 | 349 | 236 | 414 | 173 |
| PAAD | 185 | 100 | 85 | 110 | 75 |
| PCPG | 179 | 6 | 173 | 21 | 158 |
| PRAD | 500 | 10 | 490 | 93 | 407 |
| READ | 170 | 26 | 144 | 39 | 131 |
| SARC | 261 | 99 | 162 | 139 | 122 |
| SKCM | 470 | 216 | 247 | 309 | 154 |
| STAD | 443 | 172 | 271 | 143 | 300 |
| TGCT | 134 | 4 | 130 | 35 | 99 |
| THCA | 507 | 16 | 491 | 52 | 455 |
| THYM | 124 | 9 | 115 | 22 | 102 |
| UCEC | 548 | 91 | 457 | 124 | 424 |
| UCS | 57 | 35 | 22 | 37 | 20 |
| UVM | 80 | 23 | 57 | 30 | 50 |

注意两处论文信息：SKCM 的 OS 与 PFI 均为 Event+Censored=463，小于 N=470，不能补7个删失；DLBC 的方法段有“不能计算 PFI”表述，但表3及后续检验段明确列12个 PFI 事件。本任务以表3为数量对照，同时保留上述差异，不据方法段把 DLBC 全列 NA。

## 7 两个目的分别验收

### 7.1 本地数据能否对上论文

按来源、癌种和终点分别报告原始患者数、事件数、删失数、无法判定数、事件缺时间数、删失缺时间数、零/负时间数，以及事件和时间均可用的人数。事件状态已知但时间缺失者可进入“状态事件数”，不能进入“完整标签事件数”；两者必须分别展示，防止两种口径恰好抵消差异。

与论文同时展示 N、Event、Censored 的绝对差值，不能只看事件数。每组满足本地 `N=event+censored+unknown`；LAML PFI 独立标记不适用。SKCM 论文未进入两类计数的7人只作论文数量差额，不猜测具体患者或原因。

Biotab 与 JSON 的共同患者逐一比较 event/time，列出单侧患者及不一致患者。没有本地 TCGA-CDR 患者级真值时，不能确认哪些患者被论文纳入，也不能把某些本地病例随意排除来构造“论文同队列”。可证明的是汇总数字是否一致、两套本地来源差异和可追溯的规则结果。

### 7.2 PFI 实现是否正确

先执行具有手工预期值的边界测试，再审查真实患者。边界数据仅用于测试，不写入真实病例产物。至少覆盖：

| 测试情况 | 必须得到的结果 |
|---|---|
| NTE=300天、带瘤死亡=800天 | PFI=1，time=300 |
| 多次 NTE=300/500天，记录顺序颠倒 | 仍取300，不依赖行序 |
| 同一 NTE 跨文件重复 | 只计一个患者事件，保留重复证据 |
| 只有无日期 NTE，或另有晚期带日期 NTE | event=1，首次时间无法确定，不补随访或死亡日期 |
| 无 NTE、带瘤死亡=800天 | PFI=1，time=800 |
| 无 NTE、无瘤死亡=800天 | PFI=0，time=800 |
| 无 NTE、死亡肿瘤状态未知 | PFI 无法判定，不能自动归0或1 |
| 早期带瘤、死亡记录无瘤，无 NTE | 不因“曾经带瘤”算带瘤死亡 |
| NTE后恢复无瘤，再死亡 | 保留原 NTE 事件及首次时间 |
| 明确 YES、类型缺失且事件日可确定 | 纳入 PFI，不能因类型空值排除 |
| 跨器官新原发肿瘤 | 纳入论文主 PFI |
| 空壳 NTE、NO且无阳性证据、仅 progression-free 日期 | 不凭这些产生 PFI 事件 |
| 基线转移、既往其他恶性肿瘤 | 不直接当诊断后 NTE |
| 零时间、负时间、非法数字、关联数组长度不一致 | 保留并报告，不修补、截断或静默跳过 |
| OS存活且两类随访候选为100/200天 | 论文审计时间取200，指出旧逻辑差异 |
| 同一随访下多个 NTE | 正确一对多关联，不产生患者笛卡尔积 |

每个实际事件分支至少挑选一个本地真实患者，展示原始行、归一化证据、event、time和判定理由；带瘤死亡、类型未知 NTE、日期缺失及状态冲突病例必须覆盖。分支无真实病例时如实报告，不构造真实案例。

对全部患者检查：有效事件时间等于最早可确定的符合定义事件；已知更早未定时事件不得被忽略；死亡后 NTE、同记录矛盾、重复 ID 和无效关联均进入异常清单。不强制 PFI 事件数大于 OS，也不在锚点未对齐时强制两个来源的时间一致。

测试通过且真实病例证据符合规则，可报告“本地规则实现通过已列验证”；没有作者患者级标签，不声称已证明与作者逐患者完全一致。数量不一致先检查解析、患者范围、事件规则，再报告有证据支持的数据差异；不能把所有差异笼统归为版本更新。

## 8 必需产物与执行命令

仅输出以下四份审计产物，字段限于本次复算与追溯需要：

| 文件 | 内容 |
|---|---|
| `patients.csv` | 来源、癌种、患者、终点、event、time_days、判定依据及可追溯原始证据；每个来源每名患者每个终点一行 |
| `table3_comparison.csv` | 两个来源各33癌种的 OS/PFI 数量、缺失/异常统计、论文目标数和差值；LAML PFI 保留不适用行 |
| `discrepancies.csv` | 患者集差异、重复/孤立记录、解析和状态/时间矛盾、跨来源不一致，以及真实病例复核证据；保留未解决项 |
| `run_config.json` | 本地输入路径及 SHA256、数据范围、字段/枚举映射、规则版本、软件环境、实际命令及两项目的的验收结论 |

以下是执行 Agent 实现后的约定验收命令，本文件完成不代表这些功能已经实现。审计模式的 `all` 只处理33个 TCGA，明确排除配置中的 MMRF/CPTAC；`--out_root` 指定上述隔离产物目录，不能混入普通模式的旧统计。

```bash
cd CONCH-main/projects
python -m pytest -q tests/test_event_stats.py
python scripts/run_event_stats.py --liu2018_audit --dataset all --out_root results/liu2018_endpoint_audit
```

第一条验证原 OS 回归和新 OS/PFI 边界规则；第二条从本地原始文件重新计算并生成表3对照。

相同输入重跑，三个 CSV 的内容和顺序必须一致，配置中的输入 SHA256 与规则一致；不能因本次只选一个癌种而把其他旧运行文件混入汇总。打印每来源实际癌种数、患者行数、完整对照数量、未解决项数，以及两个目的各自的结论。

最终汇报仅使用 `complete / partial / blocked`，附上述验收命令的原始输出。对“实现验证”和“表3数量复现”分别给状态：代码测试失败要修复实现；数据差异保留证据，数量未对齐时不能称表3复现 complete。若本地输入完整但数字不同，可完成差异分析，仍须明确精确数量复现为 partial；关键文件缺失或规则歧义使后续无法推进时报告 blocked 并指出具体原因。遇到本说明与用户指令或现行任务书不能解决的冲突，停下询问，不修改原始数据或降低验收标准。
