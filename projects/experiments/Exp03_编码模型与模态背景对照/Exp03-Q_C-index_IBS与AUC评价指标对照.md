# Exp03-Q：C-index_IBS与AUC评价指标对照

比较既有 C-index、IBS、AUC 结果，不增加训练。

当前入口：[实验总索引](../实验总索引.md)。执行范围与评价口径沿用[执行规格](../../Test_series_spec.md)和[协议总纲](../../protocol_sum.md)。

当前图表见 [指标图表](../../../results_display/Exp03_context_dependence/Q)，离线指标源见 [q_metrics.csv](../../../results_display/Exp03_context_dependence/q_metrics.csv)。

<details>
<summary>迁入的历史报告与文件说明（非本轮验收）</summary>

## Test_5 Q 轴:指标不变性(链 Δ 配对,c-index vs IBS / AUC@24 / AUC@60)

**问题**:换评估指标后两条链的结论是否不变?检验对象 = **链 Δ 配对**(c-index 链 Δ vs
各指标链 Δ),逐 (dataset, work) 一点,对角线 = 完全不变。方向对齐:IBS 越低越好 →
Δ = 后项 − 前项;AUC 越高越好 → Δ = 前项 − 后项。所有链 Δ 都是"结论效应量"方向,
两轴 sign 一致 = 结论不变。数据 = q_metrics.csv 离线重算(零新训练,即"0Q")。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 数据源审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_chain_pairs.png` | 头条图 | 3 链 × 3 指标格:c-index 链 Δ vs 指标链 Δ;蓝 = 同向、红 = 反向 |
| `Main_chain_by_metric.csv` | 头条表 | 三链 × 三指标全行:逐对 Δ_base / Δ_swap / ΔΔ / agree |
| `Main_stats.csv` | 头条表 | 每 (链 × 指标) 方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_topk_overlap.csv` | 头条表 | 链 Δ 降序排名的 top-k 集合重合(k=5/10/20,交叠数/k) |
| `Main_field_trend.png` | 头条图 | 每指标一个子图、横轴 = 字段组合;浅线 = 逐数据集,子图间趋势一致 = 指标无影响(2026-10-16 补) |
| `Appx_metric_corr.png` | 附录 | 原"分布样式"逐 fold 指标相关(指标一致性,非链结论) |
| `Meta_sources.csv` | 元数据 | 数据源与行数审计 |

**口径**:基线臂 = prompt×mlp(两条链结论的原始口径);q_metrics.csv 的 encoding 列
区分 prompt/onehot(2026-10-15 起),旧版无该列的行按 prompt 计。greedy_raw 行在
Q 补算完成后第三臂对 ΔR 自动出现,缺臂跳过不中断。

</details>
