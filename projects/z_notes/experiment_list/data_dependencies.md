# 外部数据依赖表

实验链路的输入数据分三种模态(P=WSI 切片特征 / G=基因表达嵌入 / C=临床表与嵌入)外加 label 表。
本体在仓库外,**全部同磁盘软链接入,无远程挂载**;谁生成谁维护。开跑前核对。

| 数据 | 本体位置(仓库) | 接入方式 | 本项目读取点与断链症状 |
|---|---|---|---|
| P:WSI 切片特征 `.pt` | `SurvPGC_github_init` 内 `SurvPGC_Workspace/_cache/wsi_pt/uni_v1/{study}/` | workspace `{study}/P/uni_v1/*.pt` 为软链(源项目 `build_workspace.sh` 维护) | run.sh `DATA_ROOT_DIR_PATH`(默认 `$SURVPGC_ROOT/SurvPGC_Workspace/{study}/P/{WSI_EXPERIMENT}`);断链 → WSI filter kept 0 / 缺 `.pt` 报错 |
| G:基因表达嵌入 | `scFoundation` 仓库 `projects/cancer_multimodal/outputs/embeddings/{study}/` | workspace `{study}/G/` 内软链 | run.sh `GENE_DIR_PATH`(默认 workspace `G/{GENE_EXPERIMENT}`);断链 → 缺嵌入报错、样本对不上 |
| C:临床表与嵌入 | **本项目** `outputs_pgc/{ds}/A_manual/`(A_pipeline_pgc 生成);训练时索引用本项目 `outputs/{ds}/field_bank/` | workspace `{study}/C/{L0-L5,D0-D5}` 为软链(46,848 条,`build_workspace.sh` 维护,重指向口径见 frozen_schemes_contract P15) | run.sh `CLINIC_DIR_PATH`(conf 直接给 bank 切片);断链 → clinic shape 不一致 / 缺 `.pt` |
| label / metadata 表 | case 级:`SurvPGC_github_init/datasets_csv`;slide 级(多模态):**本项目** `Clinic_Analyzer/data/datasets_csv/metadata_slide/` | `Clinic_Analyzer/datasets_csv` → 源项目软链;slide 级由 `scripts/build_slide_metadata.py` 自产 | 多模态 conf 的 `LABEL_FILE_PATH` 指向 slide 级 landmark label(`results/labels/*__landmark_0_slide.csv`);断链 → 多模态 conf enqueue 时被跳过 |

## 口径

- **不建额外软链层**:三模态的软链已由各方维护(P/G 源项目、C 本项目),再包一层 = 软链套软链,多一个断链点、零新增信息。
- **迁移或换源只需改 run.sh 的 `*_PATH` 注入点(或逐 conf 覆盖),不搬数据、不动软链。**
- P/G 的软链维护方是源项目(重生成 WSI 缓存或重跑 scFoundation 嵌入后需重链);C 的软链维护方是本项目(A_pipeline_pgc 产物变更后重跑 `build_workspace.sh`)。
