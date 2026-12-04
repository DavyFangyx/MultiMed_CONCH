# Exp03-E：CONCH与OneHot编码对照

比较既有 prompt 与 onehot 条件下的字段收益方向、幅度与排序，不预设编码不变性。

当前入口：[实验总索引](../实验总索引.md)。执行范围与评价口径沿用[执行规格](../../Test_series_spec.md)和[协议总纲](../../protocol_sum.md)。

当前图表见 [编码图表](../../../results_display/Exp03_context_dependence/E)；原始联合表中的时间比较归属 Exp04_time，字段收益比较由本报告解释。

<details>
<summary>迁入的历史报告与文件说明（非本轮验收）</summary>

## Test_5 E 轴:编码不变性(链 Δ 配对,基线 prompt×mlp vs onehot×mlp)

**问题**:换编码后两条链的结论是否不变?检验对象 = **链 Δ 配对**(基线轴链 Δ vs 换轴链 Δ),
逐 (dataset, work) 一点,对角线 = 完全不变。链 Δ 定义:
时间轴链 ΔT = report − deleak;字段轴链 ΔF = reach − deleak;
第三臂对 ΔR = reach_raw − reach(2026-10-15 拍板补,Test_4 Δ4 的保护)。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 数据源审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_time_chain.png` | 头条图 | ΔT(prompt×mlp) vs ΔT(onehot×mlp),60 点;蓝 = 同向(结论不变)、红 = 反向 |
| `Main_field_chain.png` | 头条图 | ΔF(prompt×mlp) vs ΔF(onehot×mlp),56 点;回答"换编码后 F' 对 F 的领先是否仍在" |
| `Main_reach_chain.png` | 头条图 | ΔR 配对,14 点(缺 reach_raw×onehot 训练时该链记 pending) |
| `Main_chain_pairs.csv` | 头条表 | 三链全行:逐对 Δ_base / Δ_swap / ΔΔ / agree |
| `Main_stats.csv` | 头条表 | 每链方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_topk_overlap.csv` | 头条表 | 链 Δ 降序排名的 top-k 集合重合(k=5/10/20,交叠数/k) |
| `Main_field_trend_lm0.png` / `Main_field_trend_lmnone.png` | 头条图 | 横轴 = 字段组合、每条编码一条线;lm0 与 lm 关(raw)各一张(2026-10-18 拍板拆图);线形一致 = 编码对字段轴结论无影响 |
| `Appx_level_scatter.png` | 附录 | 原"分布样式"水平对照(水平敏感性,非链结论) |
| `Meta_sources.csv` | 元数据 | 每臂数据源文件与行数审计 |

**口径**:基线 = prompt×mlp;换轴 = onehot×mlp。ΔT/ΔF 逐 (dataset, work) 配对;
ΔR 逐 dataset。reach_raw×onehot 训练完成前 ΔR 换轴侧缺臂,脚本自动跳过不中断。

</details>
