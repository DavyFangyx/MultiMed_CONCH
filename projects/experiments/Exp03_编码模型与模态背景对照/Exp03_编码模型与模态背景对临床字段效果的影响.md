# Exp03：编码模型与模态背景对临床字段效果的影响

分别考察编码、预测模型、模态背景与评价指标变化后的字段收益；不预设不变性成立。时间效应的检查归入 Exp04_time，保留已有联合矩阵作为同源结果引用。

当前入口：[实验总索引](../实验总索引.md)。执行范围与评价口径沿用[执行规格](../../Test_series_spec.md)和[协议总纲](../../protocol_sum.md)。

分轴报告：[编码条件](Exp03-E_CONCH与OneHot编码对照.md)、[模型条件](Exp03-M_MLP_SNN_Cox及多模态模型对照.md)、[指标补充](Exp03-Q_C-index_IBS与AUC评价指标对照.md)；多模态机制集中在 [多模态总报告](多模态机制补充/Exp03-MM_临床字段在多模态生存预测中的作用.md)。当前联合结果见 [既有联合结果](../../../results_display/Exp03_context_dependence/Main_invariance_matrix.csv)，保留原始三类比较并由 Exp04_time 引用时间相关部分。

<details>
<summary>迁入的历史报告与文件说明（非本轮验收）</summary>

## Test_5 不变性(链 Δ 配对收口目录)

**命题**:两条链(时间轴链 / 字段轴链)+ 第三臂对(贪婪字段时间效应)的结论在换
E(编码)/ M(分析器)/ Q(指标)轴后依然成立。检验对象 = **链 Δ 配对**——基线轴
(prompt × mlp_clinic_flatten)的链 Δ vs 换轴后的链 Δ,逐 (dataset, work) 一点,
对角线 = 完全不变。链 Δ 定义与统计量口径见 `results_display/scripts/Test_5_chains.py`。

**子目录**:E/ = 编码不变性(onehot)、M/ = 模型不变性(snn/cox/多模态)、
Q/ = 指标不变性(IBS/AUC@24/AUC@60,离线重算零新训练)。

**文件角色**:`Main_` = 头条(回答命题)、`Appx_` = 附录、`Meta_` = 元数据与审计。

| 文件 | 角色 | 含义 |
|---|---|---|
| `Main_invariance_matrix.csv` | 头条表 | 全格明细:每 (链 × 轴 × 换轴值) 一行,方向一致率 / mean ΔΔ / Wilcoxon p / top-k 重合 |
| `Main_invariance_matrix.png` | 头条图 | 3 链 × 3 轴矩阵收口(spec T28);M/Q 列取方向一致率最优的换轴值,明细看 CSV |
| `Main_topk_overlap.csv` | 头条表 | 全部子检查 × k∈{5,10,20} 的 top-k 重合(链 Δ 降序排名的集合交叠数/k) |
| `q_metrics.csv` | 原始数据 | Q 轴离线重算产物(Test_5_q_recompute.py,encoding 列区分 prompt/onehot) |
| `E/ M/ Q/` | 分轴目录 | 各轴头条图/表 + 附录(水平对照)+ Meta(数据源审计),逐文件含义见各目录 README |

**解读口径**:时间轴链的 |ΔT| 多为噪声级(基线 85% 配对 |Δ| < 0.005,与 Test_2b
"无系统性高估"一致),此时方向一致率受符号噪声支配,时间链的主统计 = mean ΔT 与
paired Wilcoxon p(无移位 = 结论不变);字段轴链 / 第三臂对的 Δ 有物质量级,方向一致率
+ top-k 重合是主统计。

**缺臂哲学**:换轴臂未训练完的格记 `pending`,脚本跳过不中断;训练完成后重跑
汇总 + 各轴脚本即可补全(幂等,重跑 diff=0)。

</details>
