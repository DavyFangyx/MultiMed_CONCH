# Exp02-method02:嵌套交叉验证(无偏估计)

方法实现文档;基座性结论与 Exp01 体系登记见 [Exp01-ext10 字段选择偏差与嵌套交叉验证](../Exp01_临床字段效应与癌种差异/Exp01-ext10_字段选择偏差与嵌套交叉验证.md)。

## 结果摘要(2026-11-28 完成)

- **对象**:TCGA-GBM / LGG / PAAD × landmark_0 × mlp_clinic_flatten × seed 0;搜索臂 = 外层 5 折测试 c-index 均值(无偏),固定臂(论文 4 方案 + FULL)= 同一划分普通 5 折 CV(无选择即无偏)。
- **口径要点**:外层 5 折只评估;内层在外层训练患者上贪心搜索(gain_only, δ=0.005, patience=3);每折子集由内层轨迹决定,不取历史最高分。
- **划分更正**:2026-11-21 的默认划分"重生成"实为患者 ID 格式清理(去掉 `.svs` 后缀),分区结构与 10-14 完全一致(逐折验证);论文/FULL 臂新值与旧值逐位相同 = 同划分真实重训,非复用。
- **指标**:嵌套估计 vs 旧有偏估计;ΔC_nested = 搜索臂 − 固定臂(同划分)。

### 结果表

| 数据集 | 搜索臂嵌套估计 | 旧有偏估计 | 偏差量(旧−嵌套) | 最优论文臂(嵌套) | ΔC_nested | FULL | ΔC_nested_full |
|---|---|---|---|---|---|---|---|
| TCGA-GBM | 0.6189±0.0358 | 0.6194 | **+0.0005** | 0.6158 (MMSURV/DNN) | +0.0031 | 0.5888 | +0.0301 |
| TCGA-LGG | 0.7217±0.0648 | 0.7545 | **+0.0328** | 0.7142 (SURVPGC) | +0.0075 | 0.7261 | **−0.0044** |
| TCGA-PAAD | 0.6217±0.0582 | 0.7327* | 不可比* | 0.5513 (DNN) | +0.0703 | 0.5299 | +0.0918 |

\* PAAD 旧值含 2026-11-26 已移除的泄露字段 cause_of_death_source,与现 bank(31 字段)不可比;旧 ΔC(+0.18~+0.30)同时被选择偏差与泄露字段抬高。

### 结论

1. **选择偏差被量化**:GBM 几乎为零(+0.0005,age 单字段主导、无过拟合空间);LGG 为 +0.033,ΔC_field 从旧口径 +0.040~+0.055 降到嵌套口径 +0.0075~+0.0222——原"搜索组合显著优于论文组合"的结论幅度被高估约 3-5 倍,但方向保持。
2. **FULL 对比方向翻转(LGG)**:无偏口径下 LGG 的 FULL(30 字段)0.7261 略高于搜索子集(age+grade)0.7217(Δ=−0.0044,在噪声内)——"FULL 低于搜索子集"在 LGG 不成立;GBM(+0.030)与 PAAD(+0.092)仍成立。
3. **PAAD 新 bank 下结论不变**:搜索子集仍大幅优于论文组合(ΔC_nested +0.070~+0.192)。
4. **子集稳定性**:GBM age 5/5 折一致;LGG age 5/5 + grade 4/5;PAAD days_to_birth 5/5 + tumor_grade 5/5 + lymph_nodes_positive 4/5。
5. **生产子集不变**:仍为全数据贪心 recommended_subset;嵌套 CV 提供其诚实性能估计(GBM 0.6189 / LGG 0.7217 / PAAD 0.6217)。

## 设计

1. **外层折 f**:测试患者 = 统一划分的 val_f;训练患者 = 全集 minus val_f(已逐折验证该结构成立)。
2. **内层搜索**(仅在训练患者上):内层 CV = 其余 4 个外层 val 集作验证折(确定性,无新随机性);`GreedySearcher` 同 method01 参数,子集 = 内层轨迹的 k_sig 前缀。
3. **外层评估**:该折内层子集在训练患者上训练一次(k=1),在 val_f 上打分;5 折均值 = 无偏估计。
4. **复用隔离**:每外层折独立 `results_dir_base`(results/nested_lm0/{ds}/outer_{f}/{search,test});E2 SQLite 缓存 key 含 split hash,跨折天然隔离。**关键点**:内层分析器级 reuse 的结果目录不含划分信息,故必须按折隔离,否则会复用别的划分下同子集结果。
5. **固定臂(论文 4 方案 + FULL)**:无选择 → 同一划分上普通 5 折 CV 即无偏,每臂每数据集 5 次训练。**划分说明**:2026-11-21 的 split 文件变化仅为 ID 格式清理(.svs 后缀去除),分区结构与 10-14 一致;固定臂新值与旧值逐位相同是同一划分真实重训的结果,经验证非复用(产物 mtime 全新、无拷贝步骤、内层搜索 0 缓存命中)。
6. **生产子集不变**:仍为全数据贪心搜索的 recommended_subset;嵌套 CV 只负责给它诚实的性能估计。

## 代码

| 内容 | 位置 |
|---|---|
| 划分构造(内层 4 折 / 外层测试 1 折) | `src/selection/nested_splits.py`(单测 `tests/test_nested_splits.py`) |
| 嵌套搜索 runner | `scripts/run_nested.py`(流程单测 `tests/test_nested_runner.py`) |
| Evaluator 折数参数化 | `src/selection/evaluator.py`(`n_folds`,默认 5;内层用 4) |
| 队列臂注册 | `scripts/exp_queue.py`(`nested_search` / `nested_arms`) |
| 三臂对照报表 | `scripts/run_nested_report.py` → `results_display/Exp02_field_selection/nested/` |

## 执行

```bash
# 0) 投前闸门(只读检查,label 已过则跳过)
python3 scripts/check_search_labels.py --dataset TCGA-GBM,TCGA-LGG,TCGA-PAAD

# 1) 入队(已入队:3 个 nested_search conf + 15 个 nested_arms conf)
python3 scripts/exp_queue.py enqueue --arm nested_search
python3 scripts/exp_queue.py enqueue --arm nested_arms --variant deleak
python3 scripts/exp_queue.py enqueue --arm nested_arms --variant full

# 2) 执行(GPU 由用户指定)
CUDA_VISIBLE_DEVICES=<用户指定> bash scripts/exp_queue.sh run

# 3) 报表
python3 scripts/run_nested_report.py
```

成本估算(GBM):5 外层 × ~15 提案 × 4 内层折 ≈ 300 次小 MLP 训练(嵌入按子集共享),1–2 小时量级;论文/FULL 臂每数据集 25 次训练。
