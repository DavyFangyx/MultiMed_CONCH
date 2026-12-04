# Exp03-MM：临床字段在多模态生存预测中的作用

这五项实验共同解释同一问题：临床字段组的作用为何随模态背景或表征条件变化。基础实验为“字段组与模态背景”；三模态补全、晚期融合、缺失表征和注意力实验分别补充一个方面，不作为五条并列研究主线。仅保留既有KIRC、LIHC范围、字段组与评估口径，不扩展训练。

| 编号 | 角色与比较 | 报告 | 既有结果 | 状态 |
|---|---|---|---|---|
| Exp03-MM-ext01 | 字段组在P/G背景上的增益：基础实验 | [报告](Exp03-MM-ext01_字段组与模态背景.md) | [产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext01_background) | complete |
| Exp03-MM-ext02 | P＋G同时在场：背景延伸 | [报告](Exp03-MM-ext02_三模态补全与临床剩余作用.md) | [产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext02_pgc) | partial |
| Exp03-MM-ext03 | 晚期融合：融合方式补充 | [报告](Exp03-MM-ext03_晚期融合对照_相加与交互.md) | [产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext03_fusion) | complete |
| Exp03-MM-ext04 | 缺失表征：信息来源补充 | [报告](Exp03-MM-ext04_缺失指示表征与模态吸收.md) | [产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext04_missingness) | partial |
| Exp03-MM-ext05 | 注意力：模型旁证 | [报告](Exp03-MM-ext05_注意力旁证.md) | [产物](../../../../results/field_signal/Exp03_context_dependence/multimodal/ext05_attention) | complete |

“字段组与模态背景”提供字段组在P/G背景上的增益及相对年龄参照的双重差分；“三模态补全与临床剩余作用”检验P＋G背景；“晚期融合对照”比较既有交互融合与晚期相加；“缺失指示表征与模态吸收”改用缺失状态表征；“注意力旁证”提供模型内部旁证。各比较的统计量及解释界限以各自原方案为准，本次不改判据或归因措辞。

“三模态补全与临床剩余作用”和“缺失指示表征与模态吸收”尚无最终summary.csv；保留已产出的训练折，不补齐、不缩小范围后宣称完成。历史脚本名、官方bank、组文件、患者集和checkpoint身份均保持原样。公共口径见 [执行规格](../../../Test_series_spec.md) 与 [协议总纲](../../../protocol_sum.md)。
