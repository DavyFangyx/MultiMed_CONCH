# Exp03-M：MLP_SNN_Cox及多模态模型对照

比较既有 MLP、Cox、SNN 与多模态条件下的字段收益；多模态机制补充集中见 多模态机制补充/Exp03-MM_临床字段在多模态生存预测中的作用.md。

当前入口：[实验总索引](../实验总索引.md)。执行范围与评价口径沿用[执行规格](../../Test_series_spec.md)和[协议总纲](../../protocol_sum.md)。

当前图表见 [模型图表](../../../results_display/Exp03_context_dependence/M)；多模态五项机制报告见 [多模态总报告](多模态机制补充/Exp03-MM_临床字段在多模态生存预测中的作用.md)。

<details>
<summary>迁入的历史报告与文件说明（非本轮验收）</summary>

## Test_5 M 轴:模型不变性(链 Δ 配对,基线 mlp vs 换分析器)

**问题**:换分析器后两条链的结论是否不变?检验对象 = **链 Δ 配对**(基线 mlp 链 Δ vs
换分析器链 Δ),逐 (dataset, work) 一点,对角线 = 完全不变。链 Δ 定义:
时间轴链 ΔT = report − deleak;字段轴链 ΔF = reach − deleak;
第三臂对 ΔR = reach_raw − reach(2026-10-15 拍板补,Test_4 Δ4 的保护)。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 数据源审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_time_chain.png` | 头条图 | ΔT(mlp) vs ΔT(snn/cox/survgc_f/survpc_f/survpgc_f),每分析器一色;图例带方向一致率 |
| `Main_field_chain_{m}.png` | 头条图 | ΔF(mlp) vs ΔF(cox);回答"换分析器后 F' 对 F 的领先是否仍在" |
| `Main_reach_chain_{m}.png` | 头条图 | ΔR 配对(缺 reach_raw×cox 训练时跳过) |
| `Main_chain_pairs.csv` | 头条表 | 全部分析器 × 链的全行:逐对 Δ_base / Δ_swap / ΔΔ / agree |
| `Main_stats.csv` | 头条表 | 每 (链 × 分析器) 方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_topk_overlap.csv` | 头条表 | 链 Δ 降序排名的 top-k 集合重合(k=5/10/20,交叠数/k) |
| `Main_field_trend_lm0.png` / `Main_field_trend_lmnone.png` | 头条图 | 横轴 = 字段组合、每个分析器一条线;lm0 与 lm 关(raw)各一张(2026-10-18 拍板拆图);线形一致 = 分析器对字段轴结论无影响 |
| `Appx_level_scatter.png` | 附录 | 原"分布样式"水平对照(水平敏感性,非链结论) |
| `Meta_sources.csv` | 元数据 | 每臂数据源文件与行数审计 |

**口径**:基线 = prompt×mlp;换轴 = 各分析器 × prompt 编码(复用 Test_2b/Test_3 编码产物,
零新编码)。多模态(survgc_f/survpc_f/survpgc_f)仅 registry 5 集(BRCA/COAD/KIRC/KIRP/LIHC),
缺臂的 (dataset, work) 行自动缺失、不中断;clinic_cox 的时间轴链由 Test_2b 既有 cox 行提供。

</details>
