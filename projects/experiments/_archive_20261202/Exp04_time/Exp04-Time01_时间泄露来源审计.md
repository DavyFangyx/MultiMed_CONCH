# Exp04-Time01：时间泄露来源审计

原执行标识为 Test_2a。本分析追溯实际进入模型的值的来源槽位，以 `t_hi>0` 的患者比例量化字段泄露；不训练模型，不将来源泄露直接解释为性能高估。定义与范围沿用 [执行规格](../../Test_series_spec.md) §2.1/§5.2，时间判定见 [时间协议](../../protocol1_landmark/time_axis.md)。

审计源保留 `results/leak_audit/`，显示输出统一位于 [当前展示目录](../../../results_display/Exp04_time/time01_leak_audit)。字段/方案明细和有效/泄露计数继续读取原审计产物，本次未重新运行审计。

```bash
python scripts/run_leak_audit.py --help
python results_display/Exp04_time/time01_leak_audit/scripts/audit_leak.py --audit_root results/leak_audit
```
