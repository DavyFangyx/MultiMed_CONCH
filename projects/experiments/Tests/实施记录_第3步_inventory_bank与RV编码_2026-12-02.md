# 实施记录：第 3 步（inventory 驱动 bank + R/V 编码 schema）

**日期：** 2026-12-02。对应[实现说明](实现说明_统一字段与实验管线.md)第 4.1 节与用户 2026-12-02 的编码协议裁定。**未重算盘点/快照**，未改训练循环、搜索算法、缓存/队列或旧结果。

## 1．改动清单

| 文件 | 改动 |
|---|---|
| `src/discovery/inventory_bank.py` | 新增：prompt R/V 两行布局、onehot 行内 R/V 块布局、物理行/列映射、mask 组装、bank 内容指纹 |
| `scripts/build_inventory_field_bank.py` | 新增：`prompt` / `onehot` 两个子命令，从 accepted inventory 快照构建 bank |
| `src/common/paths.py` | 新增 `dataset_inventory_field_bank_dir`（日期 + policy version + pool + encoding + tag） |
| `Clinic_Analyzer/evaluate.py` | 名单解析改走 `physical_rows`：prompt R/V 两行、onehot 一行；bank 指纹改为布局感知（旧 bank 保持原字段哈希） |
| `src/manual_pipeline/arm_names.py` | `resolve_field_indices` 改为缺字段硬失败 + 物理行映射；`bank_fingerprint` 布局感知 |
| `src/greedy/embeddings.py` | 子集物化支持 `rows_per_field`；保留并切片 mask/v_mask；写 scheme 根 `field_index.json`；skip 改为源 bank 哈希 + subset 身份 |
| `tests/test_inventory_bank.py` | 新增 6 个用例：布局、R/V mask、onehot 词表隔离、物理行映射、evaluate 解析 |

## 2．编码 schema

### prompt_rv

- 逻辑字段 p 个 → 物理行 2p：`f0:R, f0:V, f1:R, f1:V, ...`。
- 每患者 `.pt`：`matrix [2p, 512]`、`mask [2p]`、`v_mask [p]`。
- R 行始终编码，mask=1；V 行仅实值患者编码，mask=1，缺失 V 为全零行且 mask=0。
- `field_index.json`：`row_layout.kind=field_channel_rows`、`row_field_index`、`row_channel`、`field_rows`、`n_rows=2p`；搜索预算/选中频率按 `fields`（p）计。`field_subset` 标记是否只编码了快照字段子集（正式 bank 必须为 false）。

### onehot_rv

- 逻辑字段 p 个 → 物理行 p；每行 R 块 + V 块 + 显式 gate 列。
- 每患者 `.pt`：`matrix [p, width]`、`v_mask [p]`。
- R 块始终 one-hot；V 块仅实值患者有值，缺失 V 全零且 gate=0。
- `field_index.json`：`column_layout.kind=per_field_blocks`、每字段 `r_offset/r_width/v_offset/v_width/gate_column`、`width`；`vocab_scope=train_only`、`fit_patients_sha256`。
- onehot 必须在显式训练患者上拟合：`--fit-fold`、`--fit-patients` 或显式 `--fit-all-patients` 诊断开关；缺省直接失败。
- 测试新类别映射 `__OTHER__`，不扩词表；连续 V 的训练侧 min/max/median 只在 fit 患者上计算。

## 3．实际构建（SKCM，accepted RV分离/RSTATE 快照）

命令（cwd=projects，SurvPGC env）：

```bash
python scripts/build_inventory_field_bank.py onehot \
  --dataset TCGA-SKCM --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/formal --fit-fold 0
python scripts/build_inventory_field_bank.py prompt \
  --dataset TCGA-SKCM --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/formal
python scripts/build_inventory_field_bank.py onehot \
  --dataset TCGA-SKCM --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/research --fit-fold 0
python scripts/build_inventory_field_bank.py prompt \
  --dataset TCGA-SKCM --snapshots-dir results/field_pool_snapshots_20261202_RSTATE/research
```

产物：

| bank | 字段 | 物理行 | 备注 |
|---|---:|---:|---|
| formal prompt_rv | 34 | 68 | 456 患者；ckpt 写入 index |
| formal onehot_rv | 34 | 34 | width=20；fit fold0=364 患者 |
| research prompt_rv | 40 | 80 | 456 患者 |
| research onehot_rv | 40 | 40 | width=20；fit fold0=364 患者 |

路径（复审后新版本）：`outputs/TCGA-SKCM/field_bank/{prompt,onehot}_inventory/field-pool-inventory-2026-12-02-rstate/rv2/{formal,research}/{nofit,fold0}/landmark_0/`。

## 4．验收输出

- 全量测试：`452 passed, 11 skipped`（torch 9 + sksurv 2 环境跳过）。
- prompt bank：456 个 `.pt`，每个 `[2p,512]`；R 行全部 mask=1 且非零；V 行 mask 与实值一致；缺失 V 全零。SKCM research 有 9 个 R-only 字段（clark_level、laterality、breslow_thickness_category、sites_of_involvement 等），其 V 行全部 mask=0。
- onehot bank：456 个 `.pt`，每个 `[p,width]`；所有患者所有逻辑字段 R 块恰有一个 1；缺失 V 的 V 块全零且 gate=0；`vocab_scope=train_only`。
- 用途守卫：formal prompt bank `field_full` 解析为 68 行并通过 D/P；research bank 被正式入口拒绝 M 字段；onehot formal 解析为 34 行。
- 模板映射：`field_template` 子集按逻辑字段返回对应物理 R/V 行（示例：race→[4,5]、clark_level→[0,1]）。
- 子集物化：prompt 子集 `[0,2]` 输出 4 行、mask `[T,F,T,T]`、v_mask `[F,T]`，并写 scheme 根 `field_index.json`；重复调用按源 bank 哈希 + subset 身份跳过。

## 4b．复审修正（2026-12-02）

按复审意见修正四处，并在新版本目录 `.../rv2/{pool}/{fit_tag}/` 重建 one-hot（`fit_tag=fold0`；prompt 为 `nofit`）：

1. **gate 列写入矩阵**：`onehot_rows_from_encoder` 现在把逐患者/逐字段的 V 是否存在同时写入 `v_mask` 和矩阵 `gate_column`。最终 SKCM 复核：
   ```text
   formal observed_V 9830 gate_mismatches 0 v_mask_existence_mismatches 0
   research observed_V 12102 gate_mismatches 0 v_mask_existence_mismatches 0
   ```
2. **字段顺序统一**：`select_fields` 一律按快照字段顺序返回；请求顺序不再进入 bank。索引、encoder、布局、矩阵行序统一。`--fields 'diagnoses[].clark_level,demographic.race'` 构建后 index/encoder 均为 `['demographic.race','diagnoses[].clark_level']`（快照顺序）。
3. **源快照完整预检**：构建前执行 `field_graph.data.preflight`（R/V 门控、字段、标签、5 折），并核对 provenance 的 inventory 字段/顺序哈希、pool CSV/fingerprints 与 `source_fingerprints`（分类表、label、raw JSON、split）。异常 R=missing 却有 V 的快照被拒绝，builder 退出码 1，未生成 bank。
4. **内容身份指纹**：`bank_fingerprint` 现覆盖 `encoding_protocol_version`、schema、字段/子集、row/column layout、inventory provenance、患者清单哈希、prompt 内容哈希、ckpt 路径+内容哈希、onehot encoder 完整哈希、fit 患者/上下文、vocab scope、rare threshold、v_mask 规则。路径加入 `rv2` 与 `fit_tag`（`fold0` / `fit-<hash>` / `all-diagnostic` / `nofit`），不同拟合上下文不会互相覆盖。修改 prompt 哈希、患者清单或 ckpt 均改变指纹（单测覆盖）。

新版本目录：

```text
outputs/TCGA-SKCM/field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate/rv2/{formal,research}/nofit/landmark_0/
outputs/TCGA-SKCM/field_bank/onehot_inventory/field-pool-inventory-2026-12-02-rstate/rv2/{formal,research}/fold0/landmark_0/
```

全量测试：`450 passed, 11 skipped`。

## 4c．复审修正二：内容身份绑定与 rv1 移除处置（2026-12-02）

**内容身份：**

- 构建入口现在强制读取快照根的 `snapshot_fingerprints.json`，逐快照核对文件 sha256、字段顺序哈希与 inventory pool order hash；缺失清单直接失败。
- `rv_content_sha256(snapshot, fields, patients)` 把实际参与编码的全部患者及逐字段 R/V 原值写入内容哈希；`field_index.json` 新增 `content_sha256`，`bank_fingerprint` 一并纳入。encoder 哈希仍单独保留。
- 复现“只改一名非拟合患者 V”：

```text
field demographic.age_at_index patient TCGA-3N-A9WB fit? False
VALID_VALUE_CHANGED_SOURCE_VERIFICATION rejected: snapshot file hash disagrees with accepted manifest
TRAIN_ENCODER_UNCHANGED True
TRANSFORMED_TEST_MATRIX_CHANGED True
ONEHOT_BANK_FINGERPRINT_CHANGED True
```

新增测试：`test_rv_content_hash_binds_non_fit_patient_values`、`test_verify_snapshot_manifest_rejects_changed_snapshot`，以及指纹对 `content_sha256` 的敏感性。全量 `452 passed, 11 skipped`。

**rv1 移除清单与恢复：**

- 移除的四个目录（均为本轮执行 Agent 自己刚生成的中间产物，不是既有历史结果）：
  - `outputs/TCGA-SKCM/field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate/formal/landmark_0`
  - `.../research/landmark_0`
  - `outputs/TCGA-SKCM/field_bank/onehot_inventory/field-pool-inventory-2026-12-02-rstate/formal/landmark_0`
  - `.../research/landmark_0`
- 实际处置命令：

```bash
rm -rf outputs/TCGA-SKCM/field_bank/prompt_inventory/field-pool-inventory-2026-12-02-rstate/{formal,research} \
       outputs/TCGA-SKCM/field_bank/onehot_inventory/field-pool-inventory-2026-12-02-rstate/{formal,research}
```

- 恢复副本：`outputs/_recovery/rv1_20261202/`，含 `RECOVERY_MANIFEST.json` 与四个重建副本：
  - `prompt/{formal,research}`：从 rv2 复制；prompt 矩阵由快照+模板+CONCH 决定性生成，rv1/rv2 矩阵相同；索引为 rv2 元数据。
  - `onehot/{formal,research}`：从 rv2 复制并把 gate 列置 0，恢复 rv1 修复前语义；v_mask/encoder/其余列不变。
  - `onehot/research_exact_rv1_tmp`：`/tmp/bank_onehot_skcm` 的精确 rv1 research one-hot 副本；与重建副本抽样 5 个患者逐位比较，`value_differences=0`。
- 可恢复性核验：四套恢复副本各 456 个 `.pt`，形状与有限性通过；onehot 的 gate 列全部为 0，`gate_nonzero_cells=0`。
- 诚实边界：**rv1 的原始 index 字节未被备份，无法逐字节恢复**；恢复的是矩阵内容与可加载性。后续不再清理任何历史目录。

## 5．边界与未做事项（第 4 步）

- **mask 已写入 bank、子集物化并保留，但尚未传入模型池化**：`_as_clinic_matrix` 仍只取 matrix；MLP/SNN 的 mean/flatten、Cox、联合/多模态分支尚未消费 mask。按计划在第 4 步接入训练入口，并固定 mean 分母规则。
- 搜索/队列默认仍指向旧 bank；新 bank 需显式 `--field_bank_dir`。第 4 步接入候选池与 enqueue。
- `Clinic_Analyzer/main.py` 直接入口、`field_profile_enqueue*.py` 的 fields-only 指纹、缓存/done 身份尚未适配新 bank。
- 全量 12 癌种 bank 未构建；本轮只做 SKCM 真实全量 + 合成单测。
- Rscript/metafor 仍 blocked。
