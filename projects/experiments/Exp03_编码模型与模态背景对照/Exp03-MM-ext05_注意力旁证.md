# Exp03-MM-ext05：注意力旁证

## 结果摘要（complete）

- ext01 用的是行为层面的消融：字段组加到 P 上无增益 → 推断"病理已吸收这些信息"。但这是从预测表现反推的，看不到模型"内部"发生了什么。
- ext05 换机制层面：直接看 ext01 训练出的 PC/GC 模型的交叉注意力权重——如果"被吸收"的字段组（stage/grade/mol）真的是病理已经掌握的信息，那么它们的 clinic token 在注意力中应该被冷落；而互补的 age 应该获得更多注意力。

在 **TCGA-KIRC 与 TCGA_LIHC** 上，**零新训练**，对 ext01 的 PC/GC 共 16 臂选定 checkpoint 做 `return_attn=True` 前向（5 折全部验证患者，80/80 折风险重建验收通过，max err 4.7e-6 ≤ 1e-5），指标为**字段组 clinic token 的注意力 logits 组均值 ca_mean（背景模态→token 方向，softmax 前）的组间对照**（被吸收组 vs age 参照，描述性、无检验）。

核心发现：**LIHC·PC 中被吸收的 stage/grade/mol 的 ca_mean 系统性低于 age，与 ext01 消融方向一致（弱旁证）**；
**KIRC·PC 无此模式**（与 ext01"无 P 侧吸收"互不矛盾）；
**GC 无系统性旁证**（另有 SurvGC_F 的 token 布局 quirk：num_pathways 固定 4 而 clinic 拼在前，C<4 时 pathway 块混入 gene token，解释力受限）。softmax 注意力质量四组均饱和（0.997–0.999），无组间区分。

| ca_mean（PC，背景→token 方向 logits） | stage | grade | age（参照） | mol |
|---|---|---|---|---|
| TCGA-LIHC · PC | −2.53 | −3.91 | **−1.80** | −2.74 |
| TCGA-KIRC · PC | −2.94 | −4.51 | −3.02 | −5.20 |

GC 背景：KIRC stage +2.66 / age −1.95；LIHC stage +2.43 / age −2.46（stage 高于 age，方向与"被吸收组更弱"相反；grade/mol 两癌种不一致）。按判据：注意力模式不推翻 ext01 消融结论，LIHC·PC 的 ca_mean 方向一致可作弱旁证。

---

旧编号：字段实验 13。本实验归属于当前主实验的机制补充；历史脚本名、输入目录与 run_id 保持原样。

当前结果：[独立实验产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext05_attention)；总导航：[实验总索引](../../实验总索引.md)。

## 命题与范围

仅做 **TCGA_KIRC 与 TCGA_LIHC**，**零新训练**：全部复用Exp03-MM-ext01 的 checkpoint。命题：Exp03-MM-ext01 用消融/双重差分测出"字段组在 P 背景上的增益被病理吸收"；作为机制旁证，看同一批模型的**注意力权重**是否呈现同一模式——被吸收组的 clinic token 在交互融合中获得的注意力是否系统性低于互补组。

分析对象 = Exp03-MM-ext01 的 `PC_k`（survpc_f）与 `GC_k`（survgc_f）各臂的 `s_{fold}_checkpoint.pt`，对每折全部验证患者以 `return_attn=True` 前向。不做三模态注意力（Exp03-MM-ext02 的 checkpoint 不在本实验范围）、不做注意力可视化工程、不做任何显著性检验（纯描述性旁证）。

## 输入与提取口径

| 项 | 固定值 |
|---|---|
| checkpoint | `results/field_signal/Exp03_context_dependence/multimodal/ext01_background/runs/{study}__fs07__{arm}/{modality}/s_{f}_checkpoint.pt`，arm ∈ {PC_stage, PC_grade, PC_age, PC_mol, GC_* 同}，f=0..4 |
| 前向 | 用 Exp03-MM-ext01 同款数据装载（官方 t0 bank + `--field_idx` 同组切片），`return_attn=True`；逐患者收集模型返回的注意力量 |
| 注意力量 | 执行时先读 `models/layers/cross_attention.py` 与各模型 forward 的聚合方式，弄清并报告三个量的精确语义：`attn_pathways`（clinic/gene token 的自注意力）、`cross_attn_pathways`（背景模态→token 方向）、`cross_attn_histology`（token→背景模态方向）；对每折每患者聚合为标量统计（均值/最大值），不手工挑层 |
| 患者 | 每折全部验证患者（与Exp03-MM-ext01 pkl 覆盖一致，逐位核对） |
| 设备 | 纯 CPU 或 0–3 中空闲 GPU 推理（不训练、不写 checkpoint）；优先 CPU（每臂 5 折 × ≤72 患者，量小） |

## 比较与判据

- 主表：每癌种每背景（PC/GC）× 4 组 × 5 折的注意力标量均值±std（组内跨患者平均后跨折汇总），以及组间对照：`stage/grade（预期被吸收） vs age（互补参照）` 的注意力差。
- 判据（描述性，不套 ε、不做检验）：被 P 吸收的组（Exp03-MM-ext01 中 ΔC_P 无增益）其 clinic token 在 PC 中的注意力（尤其 `cross_attn_pathways`，即 WSI 侧施加给 clinic token 的注意力）**系统性低于**互补组 → 写"注意力模式与消融结论一致，互为旁证"；无系统性差异或方向相反 → 写"注意力模式未显示组间区分，或与消融结论不一致"，并注明注意力可解释性有限、不推翻 Exp03-MM-ext01 的消融结论。
- 交付注意力汇总表（组 × 背景 × 折 × 统计量）与上述对照结论；不产出热图/可视化工程（如顺手可做一张组均值条形图则附 `attention_summary.png`，非必需）。

## 固定评估口径

本文件可单独交给执行 Agent。工作目录为 `CONCH-main/projects`。本实验只回答上述命题，不扩展癌种、模型、字段组或时间点。

| 项目 | 固定值 |
|---|---|
| 协议来源 | [规则总纲](../../../protocol_sum.md)、[队列规则](../../../protocol0_cohort_selection/cohort_rules.md)、[时间规则](../../../protocol1_landmark/time_axis.md)、[Test 规格 §2](../../../Test_series_spec.md)；遇到未能按已有用户指令解决的冲突，停止并询问 |
| 生存终点/患者/划分/时间口径 | 完全沿用 Exp03-MM-ext01；本实验不训练、不评估 C，只做前向注意力提取 |
| 随机性 | 无训练；前向用 `model.eval()` 与Exp03-MM-ext01 同款数据顺序 |
| 编码 | 官方 t0 bank + Exp03-MM-ext01 组文件切片，与Exp03-MM-ext01 训练时逐位一致 |
| 主输出 | 每折每患者的注意力标量；汇总表 `attention_summary.csv` + `run_config.json`（checkpoint 指纹、模型参数、注意力量语义说明、可复跑命令） |
| 设备 | 优先纯 CPU；如用 GPU 仅 0–3 空闲卡，不与 Exp03-MM-ext02/12 的训练争卡 |
| 运行 | SurvPGC env python；结果根 `results/field_signal/Exp03_context_dependence/multimodal/ext05_attention/` |

## 验收约束

1. 提取前核对 checkpoint 模型参数与Exp03-MM-ext01 训练配置一致（clinic_num_tokens = 组内字段数等），加载后逐折前向风险重建：用 return_attn=False 前向得到的 logits 算风险，与Exp03-MM-ext01 `split_{f}_results_val.pkl` 的风险逐患者误差 ≤1e-5（同一 checkpoint 应逐位一致，容差给浮点平台差异）——不一致 = 加载/数据切片错误，停止该臂不报告注意力。
2. 注意力标量的聚合口径（对谁平均、跨什么维度）在 run_config.json 中写明，保证可复算。
3. 最小交付：`attention_summary.csv`、`run_config.json`。最终汇报用 `complete / partial / blocked`，附真实运行及验收命令的原始输出。

## 本实验完成条件

交付 2 癌种 ×（PC 4 组 + GC 4 组）的注意力汇总与组间对照结论。结果只作为 Exp03-MM-ext01 消融结论的旁证：一致则加强"吸收机制"的置信；不一致或无法区分则如实报告，不改写 Exp03-MM-ext01 结论（注意力权重对模型内部机制的解释能力有限，且单种子、两癌种）。
