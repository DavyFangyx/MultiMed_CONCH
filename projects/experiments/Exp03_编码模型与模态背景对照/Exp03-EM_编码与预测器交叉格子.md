# Exp03-EM:编码 × 预测器 2×2 交叉格子(字段轴链)

补全 Test_5 不变性系列的交叉格:此前换编码时预测器固定 MLP(E 轴,方向一致 95%),换预测器时编码固定 CONCH 文本(M 轴,Cox 方向一致仅 65%)。本实验新跑 **onehot × clinic_cox** 格,凑齐 2×2,回答"编码与预测器是否有特异性适配"(如 one-hot 更配 Cox、CONCH 文本更配 MLP)。

## 结果摘要(2026-11-30 完成)

- **对象**:60 链对(14 主集 × 4 泛癌种方案 + HGCN 绑定 4)× landmark_0 × seed 0;字段轴链 ΔF = reach(greedy_lm0)− deleak(work_lm0),5 折 val c-index。
- **新跑格**:onehot×clinic_cox = 96 conf(delak 68 含 COAD/KIRP + reach 14 + reach_raw 14),GPU 0/1/2 三卡 × 4 workers,~10 分钟完成,96/96 成功;PAAD onehot bank 顺带重建(11-26 删泄露字段后缺失)。
- **交叉验证**:prompt×cox、onehot×mlp 两格逐位复现 M/E 链既有值(max|diff| = 0);新格 c-index 分布健康(与 prompt×cox 同量级)。

| 比较(固定预测器,换编码) | 方向一致率 | Spearman ρ | mean ΔΔ(onehot−prompt) | Wilcoxon p |
|---|---|---|---|---|
| MLP:prompt vs onehot | **57/60 = 95%** | **0.869**(p=2e-19) | −0.0179 | 2e-7 |
| Cox:prompt vs onehot | **31/60 = 51.7%** | **−0.027**(p=0.84) | −0.0152 | 0.26 |

| 信号强度(60 对) | ΔF 均值 | mean\|ΔF\| |
|---|---|---|
| prompt×mlp | +0.069 | 0.069 |
| onehot×mlp | +0.051 | 0.052 |
| prompt×cox | +0.020 | 0.045 |
| onehot×cox | +0.004 | 0.039 |

**交互(特异性)检验**:逐对编码效应 d_enc = ΔF(onehot) − ΔF(prompt),在两种预测器下配对比较:mean(d_enc(mlp) − d_enc(cox)) = −0.0028,Wilcoxon p = 0.61 —— **编码效应不随预测器显著变化**。换预测器的秩相关同样近乎为零(prompt 编码下 ρ(mlp,cox) = −0.162;onehot 编码下 ρ = −0.089)——Cox 与 MLP 读出的字段增益模式互不相关。

### 结论

1. **无编码×预测器特异性证据**。"one-hot 更适配 Cox"不成立:one-hot 没有救起 Cox 的信号(ρ≈0、均值反而 −0.015),也没有改变编码效应的平均幅度(p=0.61)。
2. **真正的差异在预测器的信号读取强度,不在编码**:MLP 的字段增益信号强(ΔF 均值 +0.069)、换编码高度稳定(95%、ρ=0.87);Cox 的信号弱(均值 +0.020 < 噪声尺度 0.045),换编码后方向一致性 ≈ 掷硬币(51.7%,符号检验 p≈0.9)。
3. 与既有单轴结论自洽:E 轴 95% 是"MLP 读得稳"的表现,不是"编码无差别"的普适规律;换到弱预测器 Cox 上,编码不变性消失。前文"增益主要来自信息、编码次之"的表述需加限定:**该结论在 MLP 下成立;Cox 下字段增益本身近乎噪声,编码不变性无从谈起**。

产物:`results/Test_5_invariance/EM_field/`(runs + 16 数据集表);展示 `results_display/Exp03_context_dependence/EM/`(Main_field_chain.png / Main_stats.csv / Main_chain_pairs.csv / Meta_sources.csv),分析脚本 `results_display/scripts/Test_5_EM_cross.py`。

## 方案

- **四格装配**(与 M/E 轴脚本同源):
  - prompt×mlp:deleak = paper_lm0 表,reach = greedy_lm0/two_arm.csv(基线)
  - onehot×mlp:deleak = E_time 表,reach = E_field 表(既有)
  - prompt×cox:deleak = paper_lm0 表 cox 行(Test_2b 复用),reach = M_field 表(既有)
  - onehot×cox:EM_field 表(本实验新跑)
- **新子检查 EM_field**:`Test_5_common.SUB_SPEC` 增 `EM_field`(encoding=onehot,modality=clinic_cox,arms=deleak/reach/reach_raw,schemes=work 以覆盖 HGCN 绑定);`exp_queue.py` 增 `test_5_EM_field` 臂与别名。执行:enqueue → 3 × `CUDA_VISIBLE_DEVICES={0,1,2} WORKERS=4 bash scripts/exp_queue.sh run` → `Test_5_summarize.py --sub EM_field`。
- **执行备注**:① 投递前清空队列(删除 11-28 晚遗留的 nested CV 扩展 conf,用户拍板);② PAAD 的 onehot landmark_0/no_mask bank 缺失,用 trident env python 重建;③ 主集定义在运行期间被改(patient_set.py 23:16 把 BRCA/LGG 入 PFI_STUDIES,主集 14→12),本实验按 M_field 时代 14 主集口径汇总(--datasets 显式补 BRCA/LGG),COAD/KIRP 只有 deleak 行(无搜索产物,不进入 60 对)。
