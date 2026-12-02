# Exp02：临床字段组合选择与论文方案对照

研究问题：在相同 t0、编码、模型、患者与划分条件下，现有搜索组合相对论文字段组合的预测性能如何。沿用既有实验范围与5折验证口径，不将搜索所得组合称为全局最优。

对照量为 `C(搜索组合)−C(论文组合)`，主分析沿用 `mlp_clinic_flatten`。共享源为 `results/paper_lm0/` 与 `results/greedy_lm0/`；当前展示为 [两臂结果](../../../results_display/Exp02_field_selection/two_arm.csv) 和 [遗漏字段清单](../../../results_display/Exp02_field_selection/missed_fields.csv)。本次只迁移组织，不重新训练或检验结果。

- 方法支撑：[搜索算法比较](Exp02-method01_字段搜索算法比较.md)（原 Test_6）。
- 无偏估计：[嵌套交叉验证](Exp02-method02_嵌套交叉验证.md)——外层 5 折只评估,内层在训练患者上搜索;修正搜索臂的选择偏差,并统一三臂到 2026-11-21 新划分。
- Exp02-ext01：[SHAP归因](Exp02-ext01_SHAP字段贡献归因.md)，解释已选组合内部的模型贡献，不等同增加/删除字段后的性能差。
- 字段来源与冗余解释引用 [Exp01及其机制补充](../Exp01_临床字段效应与癌种差异/Exp01_临床字段预测效果与癌种差异.md)，不重复存放。
- 原四档表仅作为 [历史汇总](../历史归档/原Test_4_字段选择与时间处理四档汇总.md) 引用，不另立实验。

现有搜索与汇报共用验证结果；报告保留探索性口径，不伪造独立测试集。详细执行条件见 [执行规格](../../Test_series_spec.md) §7，公共数据规则见 [协议总纲](../../protocol_sum.md)。

```bash
python scripts/Test_3_compare.py --help
```
