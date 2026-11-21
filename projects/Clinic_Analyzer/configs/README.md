# configs 统一队列根(SurvPGC 式 flat 布局)

所有实验共享**这一个** configs 根与固定四桶(2026-10-12 拍板:不再按实验拆目录):

```text
Clinic_Analyzer/configs/
  queue/     # 待执行(投递目标)
  running/   # 执行中(worker 认领)
  done/      # 成功归档
  failed/    # 失败(可重试)
  retry_state.json   # (univariate 按需)重试记账
```

conf 文件名 = **语义元组**(配置口径,不含实验/家族前缀):

| 后端 | conf 名 |
|---|---|
| univariate | job_key 前缀(如 `981369e69510__TCGA-BLCA__landmark_0.conf`) |
| cindex | `{study}__{scheme}__{landmark_tag}__{modality}[__onehot].conf`(scheme = work_raw_*/work_lm0_*/greedy_lm0_*/greedy_raw_*;`__onehot` 后缀 = Test_5 E 轴) |
| search | job_key 前缀(selection/queue.py) |

同配置跨实验同名 → enqueue 判重共享,先跑谁谁生成;结果落点写在 conf 的 EXP_GROUP 里。
所有代码经 `src/common/paths.py::config_family_dir` 单一入口取本根。

## 周边文件

- `clean_all.sh` 清空队列桶(慎用)。
- `defaults.conf` + `presets.sh`:`run.sh` 无条件 source 的训练默认值/评估器预设
  (2026-10-13 重构期间误删后重建,**必须与 run.sh 共存**,勿再删除;预设名单 =
  `evaluate.py::ANALYZER_MODALITIES`)。
