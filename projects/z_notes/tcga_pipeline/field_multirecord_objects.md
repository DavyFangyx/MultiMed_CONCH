# 多记录字段的对象组织定义

本文件是 [字段主管线定义](field_main_pipeline.md) 的对象组织细节与数据依据，给出九个多成员族的分组键、对象行方式与核实统计。总管线的职责与处理口径以 field_main_pipeline.md 为准；两者冲突时以该文件为准。

## 0. 统计口径

- 32癌种＝33个TCGA project剔除PCPG；本文件对象定义审计使用11,249名原始患者。患者级读出与实验使用固定split共10,494名患者，两种分母用途不同，不要求人数相等。
- 时间门控 = 主管线 D 的 T0（landmark 0）；无时间实体（demographic／exposures／family_histories）不打门控，按全量记录统计。
- "对象空间"= 门控后合格记录；支持度按患者数。
- 历史文档引用的 33 文件（含 PCPG）口径数字与本文件 T0 数字不同（如诊断 18,839 条），引用时须注明口径。

## 1. 总则

1. **不同对象分别保留**：每对象／每记录保留来源行，行内属性绑定，不跨对象回填或汇总成一份值。同一已定义对象的拆分记录仅按已裁定的分量组合规则处理，例如同一治疗事件的药物并集。
2. **分组键携带主导语义身份**：治疗=类型，病理=标本/报告类型，分子=检测对象，other_clinical=时间点×属性组，exposures=暴露域，family=亲属（或癌种汇总），诊断/随访=时间。
3. **长尾的处理是分量编码 + G 支持度如实登记**，不是合并对象；不只用对象组合一个作为 one-hot 类别。
4. **组织类型**：① 每患者单条（demographic）；② 无时间·多对象（exposures、family_histories）；③ 时间为主（diagnoses、follow_ups）；④ 对象为主、对象内再比时间（treatments、pathology_details、molecular_tests、other_clinical_attributes）。

## 2. 对象空间与支持度总表（T0）

| 族 | 组织类型 | 分组键 | 对象空间（T0） | 支持度分布 | 是否长尾 |
|---|---|---|---|---|---|
| demographic | ① 每患者单条 | — | 11,301/11,428 患者各 1 条 dict（33 文件口径），127 人缺失 | — | 否 |
| exposures[] | ② 无时间·多对象 | 暴露域 | 3,713 人、4,500 条；域 6 个（Tobacco 3,583、Occupation 302、Chemical 60、Asbestos 56、Smokeless 20、Radiation 19） | 患者域集合 14 种，仅 1 个单人 | 否 |
| family_histories[] | ② 无时间·多对象（A/B 两组） | A：亲属×癌种；B：癌种条目 | 2,575 人、3,037 条（A 493 条、B 2,544 条） | A：190 组合、46.3% 单人（小样本）；B：分量健康（关系 16 值 0 单人、癌种 34 值仅 2 单人） | A 组合层轻度（样本小），B 否 |
| diagnoses[] | ③ 时间为主 | 诊断时间 | 18,839 条、4,258 人多条（33 文件口径） | 同日跨记录拼装 31 人（T0） | 已裁定维持现状 |
| follow_ups[] | ③ 时间为主 | 随访时间 | 72,435 条、11,262 人多条（33 文件口径） | 同日多条常见（11,215 人） | 否 |
直接回答：同日多条大多数不是冲突，是互补或可解；但发现了一类特殊的"检查拆分"结构
| treatments[] | ④ 对象为主 | 父诊断×类型×开始日 | 447/11,249 人（4%）、718 条；对象组 667 个 | 多记录组仅 29 个；分量：type 10 值（健康）、agents 48 值 56.2% 单人、sites 40 值 57.5% 单人；组合元组 407 个、92.4% 单患者 | **是（域稀疏 4% + 分量长尾）** |
| pathology_details[] | ④ 对象为主 | 每条 detail（标本/报告） | 7,698 人、9,569 条；对象身份=清扫部位×方法仅 8 个、measurement_type 3 个、淋巴结站 2 个 | 全部 ≥15 人支持，0 个单人 | 否 |
| molecular_tests[] | ④ 对象为主 | gene@位点／fusion／antigen／lab 项目 | 1,763 人、9,157 条；对象键仅 47 个（Platelets／Hemoglobin 等化验占大头，CEA 400、gene RAS 197…） | 85.1% ≥5 人，仅 2 个单人 | 否 |
| other_clinical_attributes[] | ④ 对象为主 | 时间点×属性组 | 5,131 人、7,739 条；属性组签名 32 个、×时点 33 个 | 93.7% ≥5 人，仅 1 个单人 | 否 |

## 3. 逐族定义与依据

### 3.1 demographic（① 每患者单条）

- **定义**：每患者一条 dict，直接单字段，无需组合。
- **依据**：11,301/11,428 患者各 1 条（33 文件口径），127 人缺失；唯一单对象族。

### 3.2 exposures[]（② 暴露域=对象）

- **定义**：对象=暴露域。Tobacco／Alcohol／Smokeless 由 `exposure_type` 识别；Occupation 由 `occupation_type[]`、Chemical 由 `chemical_exposure_type[]` 识别（这两类记录没有 `exposure_type`，对象身份由属性块决定）。域内属性组合保留（status、pack-years、age_at_onset 等）；不同域永不合并。
- **依据**：3,713 人、4,500 条；777 名多记录患者的属性组全部互异（纯"每域一条"，无同对象重复问题）；患者域集合 14 种、仅 1 个单人。同域重复 3 / 3,713（0.08%，Smokeless，互补残缺记录，逐路径聚合可并）。
- **低支持小域**（Smokeless 20、Radiation 19）按分量各自登记，不合并。

### 3.3 family_histories[]（② 拆 A/B 两个逻辑组，用户已裁定）

- **定义**：
  - **A pedigree（有名亲属谱系）**：对象=（relationship_type × relationship_primary_diagnosis）；一对象一行；保留"哪位亲属患哪种癌"的配对。分量：关系（16 值）、癌种（34 值）、age at diagnosis（如有）。
  - **B summary（匿名癌种汇总）**：对象=癌种条目；`Cancer` 通用值=未指明癌种（合法类别，不丢弃）；每记录一行。分量：cancer、status（yes/no/unknown）、relatives count（`relatives_with_cancer_history_count`，236 条，取值 1–9）。
  - 状态语义：**status=no 是 observed 负值（实值）**，Unknown／Not Reported及字面字符串None为placeholder，JSON null／空字符串／缺属性为missing；这是 F 的内容状态区分，模型两态在 I 合并，不能混淆。
- **依据（全量 3,037 条）**：
  - 两种录入体制并存：A 组仅 493 条（491 条 yes）；B 组 2,544 条（83.8%）。
  - B 组中"有癌种"2,143 条：generic `Cancer` 1,151、Gastric 369、Testicular 231、Esophageal 183、Colorectal 146、Thyroid 21…——这是按癌种项目化的汇总录入习惯（STAD 全部 Gastric Cancer、COAD/READ Colorectal、LIHC/LGG generic Cancer、TGCT Testicular 231…），不是"亲属字段缺失"。
  - B 组状态：有癌种记录中 no 1,477、yes 451、unknown/空 215；无癌种记录 401 条（no 264、unknown/空 135）。
  - 患者：仅匿名记录 2,269 人、仅谱系 209 人、两种混合 97 人；跨 A/B 出现同癌种 1 / 2,575（0.04%，分属不同对象，不合并）。
- **A 组长尾说明**：190 组合中 46.3% 单人，是 493 条小样本的自然结果；配对不可丢，按分量编码即可，不作合并。

### 3.4 diagnoses[]（③ 时间为主）

- **定义**：E 取最近合格记录；同日规则：join 字段（`laterality`、`tissue_or_organ_of_origin`、`sites_of_involvement`）同日合并为集合，其余实值／真实 class 优先、必要时序号靠前。诊断族不按对象拆行（用户此前裁定维持现状）。
- **依据**：18,839 条、4,258 人多条（33 文件口径）。T0 深审计：top 日多诊断患者 748 / 10,996 有诊断患者（6.8%）；同日结构主体是 primary vs **prior primary／synchronous primary**（协议把未知时间的 prior 定位到第 0 天），E 的主诊断偏好（`diagnosis_is_primary_disease=True` 先过滤）在组合前消除**主诊断记录之间**的一切冲突（同日 ≥2 条主诊断记录的患者=0）。真正的残余是**主诊断记录缺字段时由同日 prior／synchronous 记录补值**：精确模拟 E 后跨记录拼装 80 / 10,996（0.73%；accepted-12 内 36），来源字段集中在 AJCC 分期（edition 41、M 34、T 26、N 24、stage 22、tumor_of_origin 19…）。例 TCGA-GV-A40E（BLCA）：主诊断记录 pT 为空，pT=T1 取自同日 prior 癌记录，拼出"TCC＋T1＋Stage II"这一任何单一记录都不存在的组合。跨日字段混选 6 / 10,996（0.05%）。已裁定维持现状（当时 170 例量级，统计口径不同）；当前精确口径更小，结论不变，接受。
- **状态**：维持现状，已关闭（方法说明级）。

### 3.5 follow_ups[]（③ 时间为主）

- **定义**：E 取最近合格记录；同日多条维持既有同日规则（序号靠前者优先）；**不按检查会话／finding 分组为对象**（用户已裁定）。
- **依据**：72,435 条、11,262 人多条（33 文件口径）；同日多条常见（11,215 人）——即使一次影像检查拆成多条 finding，同日也按既有规则取一条；同日同字段冲突（如 disease_response TF/Unknown/Unknown）按同一规则解决，且该类 O 类字段不入预测池。
- **同日结构审计（T0，169 组 / 171 人 / 812 有随访患者，占 21.1%）**：96 组为同值重复（disease_response 为主）、40 组为字段互补（如 ecog+disease_response 各一条）、128 对字段重叠是"实值 vs 占位"（实值优先可解）；真冲突仅 disease_response 5 对（O 类）与影像 28 对。**影像 28 对不是矛盾，而是一次检查拆成多条 finding 记录**（11 / 812 有随访患者=1.4%，均为 CESC，每次 2–12 条，每条 finding 自带 result）：按现行"取一条"会丢 finding，且可能把 Positive 结果丢成 Negative（imaging_findings／imaging_result 为 D 类）。是否对该子结构按行保留（方案 B）待用户裁定；跨日字段混选 16 / 812（2.0%），无害。
- **状态**：除影像 finding 子结构待裁定外，无需额外对象层。

### 3.6 treatments[]（④ 父诊断×类型×开始日=对象，用户已裁定）

- **定义**：对象=（父诊断 × `treatment_type` × `days_to_treatment_start`）。同对象内多条记录=同一事件的拆分记录，内容按分量组合：
  - `therapeutic_agents` 取并集 = 同方案多药拆分（M1）；
  - `treatment_anatomic_sites` 取并集 = 同一疗程多野；
  - end、cycles、route、intent、dose、fractions、outcome 等为对象内容属性，**不参与对象键**；
  - 不同治疗类型／不同开始日／不同父诊断永不合并；
  - `treatment_or_therapy=no` 的记录在 D 的 slot 收集阶段即被排除，不构成对象；
  - 同日同类型 Surgery 异部位（Distant Site + Locoregional Site，344 组全量）经用户裁定**不拆分**，维持一个事件。
- **依据（T0）**：
  - 漏斗：任何治疗记录 10,378 人（其中非 No 7,975）→ 有任一日期 5,788 → **T0 合格仅 447 人（4%）**、718 条；排除主因=诊断后辅助治疗（日期 >0）与无日期记录（unlocated）。
  - 对象组 667 个；多记录组 29 / 667（4.3%）：agents 异 28（M1 预期）、sites 异 1（E2-A9RU 放疗一程两野）、end/outcome/dose/fractions 异各 1–2。
  - 内容元组（type+agents+sites+route+cycles+start+end 当一类）407 个、**92.4% 单患者**——组合不可当类别。
  - 分量：`treatment_type` 仅 10 值（Surgery 361、Radiation 138、Pharmaceutical 129、Immunotherapy 48、Hormone 23…，仅 2 单人）；`therapeutic_agents` 48 值 56.2% 单人；`treatment_anatomic_sites` 40 值 57.5% 单人。
  - 全量同父同类型**跨日复治 1,900 组**（如放疗 36/40 天两程、六程 1058–1289）——分组键必须含开始日。
  - 负记录泄漏 0、type 空但有内容 0。边界例：LL-A6FP 同日两激素药（Anastrozole+Tamoxifen）并为一个对象，在裁定内。
- **结论**：治疗是唯一有实质量级问题的族（域稀疏 4% + 分量长尾）；按分量编码 + G 支持度如实登记处理，不合并对象。

### 3.7 pathology_details[]（④ 每 detail 一对象行，方案 B）

- **定义**：每份 detail 记录一个对象行（主报告／左右颈清扫／不同淋巴结站／Radiologic／Pathologic 测量各自成行）；行内属性绑定、行间不回填；时点继承父诊断（detail 自身无日期，跨父诊断才按时间区分）；对象行保留为内容载体，下游按[Main](../../results/main_pipeline_reconnect_20261212/Main_管线改造与验收.md)读出患者级语义列，不把每份detail当作独立生存样本。
- **依据（T0）**：7,698 人、9,569 条；对象身份（清扫部位×方法）仅 8 组合且全部 ≥15 人、measurement_type 3 值、淋巴结站 2 值——**不长尾**；多 detail 患者 1,206 / 7,698（15.7%；3,077 行，1–6 行为主）。
- **旧规则损失实证**：earliest-detail 会丢失仅存在于非首行的值——dissection_site 860、method 589、measurement_type 522、involved_site 410、淋巴结计数与肿瘤测量各约 300–400 个。方案 B 全部保留。

### 3.8 molecular_tests[]（④ 检测对象=对象）

- **定义**：两个逻辑组 `molecular_marker`（gene@位点／fusion 对／antigen）与 `molecular_lab`（化验项目）；分量编码（object_type、gene_symbol、site_or_fusion、antigen、laboratory_test、method、result、value、unit）。对象内多条记录选择：多方法=method_layer_keep（全部保留分层）；同单位且有日期=最近天；其余=最早回退。单位未报告按既定裁定补 `not report`（placeholder）。无对象身份的记录（unknown）单列报告，不混入任何对象。
- **依据（T0）**：1,763 人、9,157 条；对象键仅 47 个（lab：Platelets 1,106／Hemoglobin 765／Leukocytes 750／Calcium 652…；antigen：CEA 400；gene：gene RAS 197…）；85.1% ≥5 人、仅 2 单人——**不长尾**（临床 JSON 无基因组长尾，基因组突变数据不在此 JSON）。多记录对象 22 / 8,652 对象组（0.25%；21 个多方法层、1 个 earliest、单位冲突 0）；unknown 记录 483 / 9,157（5.3%）。
- **结论**：对象空间小、支持好，无长尾障碍。

### 3.9 other_clinical_attributes[]（④ 时间点×属性组=对象）

- **定义**：对象=（timepoint_category × 属性组签名），每记录一行；分量编码。属性组示例：weight/height/bmi 一组、comorbidities+risk_factors 一组、孕产 `(number_of_pregnancies, pregnancy_outcome)` 配对一组、fev1/dlco 一组等；**配对不跨行拼接**。
- **依据（T0）**：5,131 人、7,739 条；属性组签名 32 个、×时点 33 个；93.7% ≥5 人、仅 1 个单人——**不长尾**。
- **需要按行保留的证据**：孕产 (count, outcome) 配对 174 / 7,195 签名组（2.4%；逐路径聚合会丢配对）；同签名重复合计 209 / 7,195（2.9%），其中同时点值不同另有 comorbidities 5 组等。跨时间点同签名 27 / 5,131（0.5%）且**值全部相同**（聚合只重复不混义，按对象行处理更干净）。
- **结论**：按对象行实现；不长尾。

## 4. 对象组织的语义核对（按上述定义模拟 E + T0 组合）

分母 = T0 有该类合格记录的患者数（molecular／other_clinical 条目另注明对象组数）。所有条目按"数量 / 总数（比例）"报告。

| 族 | 语义错误/关注项（数量 / 总数，比例） | 处理状态 |
|---|---|---|
| treatments | 同日多记录合并组 29 / 667 对象组（4.3%：28 组=M1 多药拆分、1 组=同程多野）；负记录泄漏 0 / 718 条（0%）；T0 有治疗对象患者 447 / 11,249（4.0%，域稀疏属事实） | 长尾级；按分量处理 |
| pathology_details | 跨行拼装 0 / 7,698 患者（0%，方案 B 构造保证）；旧 earliest 规则会丢值的患者 1,206 / 7,698（15.7%，即多 detail 患者） | 按规则保留 |
| diagnoses | 跨记录拼装 **80 / 10,996 有诊断患者（0.73%）**（accepted-12 内 36；主因=主诊断缺字段由同日 prior／synchronous 补值，AJCC 分期字段为主）；主诊断记录之间冲突 0 / 748 同日多诊断患者（0%）；跨日字段混选 6 / 10,996（0.05%） | 已裁定接受（方法说明级） |
| follow_ups | 同日多记录 171 / 812 有随访患者（21.1%）——其中 96/169 组重复（56.8%）、40/169 字段互补（23.7%）、33/169 表面冲突（19.5%）；真冲突 disease_response 5/169（3.0%，O 类不入池）；**影像检查拆分 11 / 812（1.4%）**（待 A/B 裁定）；跨日字段混选 16 / 812（2.0%） | 影像待裁定，其余按规则保留 |
| molecular_tests | 多记录对象 22 / 8,652 对象组（0.25%）；单位冲突 0 / 22（0%）；unknown 对象记录 483 / 9,157 条（5.3%，单列报告不入对象） | 按规则保留 |
| other_clinical_attributes | 同签名重复 209 / 7,195 签名组（2.9%）；其中孕产 (count,outcome) 配对 174 / 7,195（2.4%，需按行保留）；跨时间点 27 / 5,131 患者（0.5%，值全同） | 按对象行保留 |
| exposures | 同域重复 3 / 3,713（0.08%） | 长尾级；按分量处理 |
| family_histories | 跨 A/B 同癌种 1 / 2,575（0.04%） | 按规则保留 |

**影响面速读**：对象组织后其余各族语义错误率均在 1% 上下或更低；比例最大的是 follow_ups 同日多记录（21.1% 的有随访患者），但其中约 80% 是重复或字段互补，真正涉及预测池的只有影像检查拆分（1.4% 患者，待裁定）与极少 O 类冲突。

**总结论**：按本文件的定义，E 之后字段组合无实质语义错误；所有残差为长尾级或已裁定接受的小规模病例。长尾只在"对象组合当单一类别"时爆发；分量编码不受影响。

## 5. 裁定记录

- 病理 detail：每 detail 一对象行（方案 B），行内绑定、行间不回填。
- 治疗：对象=（父诊断 × 类型 × 开始日）；内容分量组合；end/cycles 移出对象键；同日同类型 Surgery 异部位不拆分。
- follow_ups：时间为主，按时间处理；不按检查会话／finding 分组。
- family_histories：拆 pedigree／summary 两组；`Cancer`=未指明癌种合法类别。
- 通用原则：多记录字段一律分别保留，不合并取一份。

## 6. 相关文件

- [字段主管线定义（权威）](field_main_pipeline.md)
- [旧执行层地图](tcga_pipeline.md)
- 时间协议：[t_record 推导](../protocol1_landmark/t_record_derivation.md)、[时间轴](../protocol1_landmark/time_axis.md)

## 附：follow_ups 同日结构（T0）

T0 最近日的 169 个同日组（171 名患者）中：96 组为同值重复（几乎全是 `disease_response` 重复写两遍），40 组为字段互补（如一条 `ecog`、一条 `disease_response`），33 组为表面冲突；拆到字段级后真值冲突仅 33 对，其中 `disease_response` 5 对（O 类，不入预测池）、影像 28 对。影像 28 对是一次检查拆成多条 finding，不是同一测量对象的真冲突。

真实例：TCGA-C5-A1MH，源文件`ClinicDatasets/gdc_clinical/raw_json/TCGA-CESC.json`。下面六行逐项核对源记录，仅摘录这四个属性；JSON路径中的数组索引为0-based。原粘贴示例有字段截断，现以源值表列出，不猜测补齐。

| JSON路径 | days_to_follow_up | imaging_type | imaging_findings | imaging_result |
|---|---|---|---|---|
| follow_ups[2] | -2 | CT Scan | Parametrium Involvement | Negative |
| follow_ups[4] | -2 | CT Scan | Pelvic Lymph Node Involvement | Negative |
| follow_ups[6] | -2 | CT Scan | Bladder Involvement | Negative |
| follow_ups[7] | -2 | CT Scan | Supraclavicular Lymph Node Involvement | Negative |
| follow_ups[9] | -2 | CT Scan | Extra-Pelvic Metastatic Disease | Positive |
| follow_ups[10] | -2 | CT Scan | Paraaortic Lymph Node Involvement | Negative |

同日、同一CT类型的不同finding各自带result，不能把Positive/Negative当成同一测量对象的真冲突。该例说明记录组织问题，不代表影像finding的输入方案已裁定；其待定范围及当前不入输入的状态见Main。
