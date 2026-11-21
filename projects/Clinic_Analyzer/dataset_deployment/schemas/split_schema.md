# split schema

Clinic Analyzer 的划分写在 `data/splits/5foldcv/<study>/splits_<fold>.csv`，不覆盖 SurvPGC 原目录。

每个 `splits_<fold>.csv` 约定包含：

- `train`
- `val`
- `test`

当前兼容逻辑中 `test` 与 `val` 相同。

规则：

- 28 个 clinic 单模态数据集：有 `survival_months` 和 `censorship` 即可进 fold。
- BRCA / COAD / KIRC / KIRP / LIHC：按 SurvPGC_init 机制，P、C、G 和 RNA csv 全齐才进 fold。
