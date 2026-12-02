#!/usr/bin/env python
"""字段存在性与记录比例统计（实验三, 12 个 OS 主集, landmark-first 口径）。

只读产物:
  - rawdata_stats/{DS}/landmark_0/field_stats.csv   (PAAD 例外, 见下)
  - rawdata_stats/{DS}/landmark_0/kept_fields.json
  - outputs/{DS}/field_bank/prompt/landmark_0/field_index.json
只写产物:
  - results/field_profile_lm0/analysis/field_existence/

口径说明:
  - coverage = valid / total (rawdata_stats 的 landmark-first 口径, 0~1)。
  - 主矩阵值 = 该字段被该数据集 bank 保留时的 coverage; 未保留为空。
  - 二值存在性矩阵 = 字段在原始 landmark-first 统计中 coverage>0 记 1,
    coverage=0 记 0, 不在统计中为空。
  - TCGA-PAAD 的 rawdata_stats/TCGA-PAAD/landmark_0/field_stats.csv 不存在
    (泄露字段修复时移入备份), 改用 rawdata_stats/_shared/landmark_0/field_stats.csv
    中 dataset=='TCGA-PAAD' 的行; 与 z_notes/backup/paad_leak_fix_20261126 的
    备份文件核对 148 行 coverage 完全一致后选用。

用法: /data/fangyuxuan/miniconda3/envs/SurvPGC/bin/python scripts/field_existence_stats.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common.patient_set import main_datasets_by_label_events  # noqa: E402

OUT_DIR = ROOT / "results" / "field_profile_lm0" / "analysis" / "field_existence"
FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")

# ---------------------------------------------------------------- 数据集
DATASETS = main_datasets_by_label_events(100)
assert len(DATASETS) == 12, DATASETS
SHORT = {d: d.replace("TCGA-", "").replace("TCGA_", "") for d in DATASETS}  # BLCA, GBM, ... (LIHC 目录名为下划线, 同样去前缀)

# 固定分类色 (按数据集排序顺序固定分配, 两图共用)
CMAP20 = plt.get_cmap("tab20")
DS_COLOR = {d: CMAP20(i % 20) for i, d in enumerate(DATASETS)}

# ---------------------------------------------------------------- 读取
def load_raw_field_stats(ds: str) -> pd.DataFrame:
    """landmark-first 口径 field_stats; PAAD 例外改读 _shared。"""
    if ds == "TCGA-PAAD":
        shared = pd.read_csv(ROOT / "rawdata_stats" / "_shared" / "landmark_0" / "field_stats.csv")
        return shared[shared.dataset == "TCGA-PAAD"].reset_index(drop=True)
    return pd.read_csv(ROOT / "rawdata_stats" / ds / "landmark_0" / "field_stats.csv")


def load_kept(ds: str) -> dict:
    p = ROOT / "rawdata_stats" / ds / "landmark_0" / "kept_fields.json"
    return json.load(open(p, encoding="utf-8"))


def load_bank(ds: str) -> dict:
    p = ROOT / "outputs" / ds / "field_bank" / "prompt" / "landmark_0" / "field_index.json"
    return json.load(open(p, encoding="utf-8"))


raw: dict[str, pd.DataFrame] = {}     # ds -> field_stats (field_path, coverage)
kept_cov: dict[str, dict] = {}        # ds -> {field: coverage}
bank_fields: dict[str, list[str]] = {}
for ds in DATASETS:
    fs = load_raw_field_stats(ds)
    fs = fs[["field_path", "coverage"]].copy()
    raw[ds] = fs
    kp = load_kept(ds)
    cov = kp.get("coverage", {})
    if not isinstance(cov, dict):
        raise RuntimeError(f"{ds} kept_fields.json 无 coverage 字典")
    kept_cov[ds] = cov
    bank_fields[ds] = load_bank(ds)["fields"]
    # sanity: bank 字段与 kept coverage 的交叉核对
    miss = [f for f in bank_fields[ds] if f not in cov]
    if miss:
        print(f"  [warn] {ds}: bank 字段不在 kept coverage: {miss}")
    # sanity: kept coverage 与 field_stats coverage 的一致性
    fs_map = dict(zip(fs.field_path, fs.coverage))
    diffs = [
        (f, cov[f], fs_map.get(f))
        for f in bank_fields[ds]
        if f in fs_map and abs(cov[f] - fs_map[f]) > 1e-6
    ]
    if diffs:
        print(f"  [warn] {ds}: kept vs field_stats coverage 不一致 {len(diffs)} 字段: {diffs[:3]}")

bank_union = sorted({f for v in bank_fields.values() for f in v})
raw_exists_union = sorted(
    {f for ds, fs in raw.items() for f, c in zip(fs.field_path, fs.coverage) if c > 0}
)

# ---------------------------------------------------------------- 矩阵 1: bank 保留口径 coverage
mat = pd.DataFrame(index=bank_union, columns=DATASETS, dtype=float)
for ds in DATASETS:
    kept = set(bank_fields[ds])
    fs_map = dict(zip(raw[ds].field_path, raw[ds].coverage))
    for f in bank_union:
        if f in kept:
            mat.loc[f, ds] = kept_cov[ds].get(f, fs_map.get(f, np.nan))

n_datasets_bank = mat.notna().sum(axis=1)
order = bank_union  # 行排序: 按出现频次降序, 再按名
order = sorted(bank_union, key=lambda f: (-n_datasets_bank[f], f))
mat = mat.loc[order]

def commonality_label(n: int) -> str:
    if n >= int(np.ceil(0.8 * len(DATASETS))):
        return "公共"
    if n < int(np.ceil(0.2 * len(DATASETS))):
        return "特有"
    return "中间"

# ---------------------------------------------------------------- 矩阵 2: 二值存在性 (原始统计 coverage>0)
bin_mat = pd.DataFrame(index=sorted(raw_exists_union), columns=DATASETS, dtype=object)
for ds in DATASETS:
    fs_map = dict(zip(raw[ds].field_path, raw[ds].coverage))
    for f in bin_mat.index:
        if f in fs_map:
            bin_mat.loc[f, ds] = int(fs_map[f] > 0)
        else:
            bin_mat.loc[f, ds] = np.nan

# ---------------------------------------------------------------- 原始统计 coverage 矩阵 (供极端差异与 raw 口径列)
raw_cov_mat = pd.DataFrame(index=sorted(raw_exists_union), columns=DATASETS, dtype=float)
for ds in DATASETS:
    fs_map = dict(zip(raw[ds].field_path, raw[ds].coverage))
    for f in raw_cov_mat.index:
        raw_cov_mat.loc[f, ds] = fs_map.get(f, np.nan)
raw_pos = raw_cov_mat.where(raw_cov_mat > 0)

# ---------------------------------------------------------------- field_commonality
rows = []
for f in mat.index:
    vals = mat.loc[f].dropna()
    n_raw_exists = int(bin_mat.loc[f].notna().sum()) if f in bin_mat.index else 0
    n_raw_pos = int(bin_mat.loc[f].eq(1).sum()) if f in bin_mat.index else 0
    rvals = raw_pos.loc[f].dropna() if f in raw_pos.index else pd.Series(dtype=float)
    row = {
        "field": f,
        "n_datasets_bank": int(vals.size),
        "commonality": commonality_label(int(vals.size)),
        "n_datasets_raw_stats": n_raw_exists,
        "n_datasets_raw_coverage_gt0": n_raw_pos,
        "cov_min": round(vals.min(), 6),
        "cov_min_dataset": vals.idxmin() if vals.size else "",
        "cov_median": round(vals.median(), 6),
        "cov_max": round(vals.max(), 6),
        "cov_max_dataset": vals.idxmax() if vals.size else "",
        "cov_gap_pp": round(100 * (vals.max() - vals.min()), 2) if vals.size else np.nan,
        "raw_cov_min": round(rvals.min(), 6) if rvals.size else "",
        "raw_cov_min_dataset": rvals.idxmin() if rvals.size else "",
        "raw_cov_max": round(rvals.max(), 6) if rvals.size else "",
        "raw_cov_max_dataset": rvals.idxmax() if rvals.size else "",
        "raw_cov_gap_pp": round(100 * (rvals.max() - rvals.min()), 2) if rvals.size >= 2 else "",
    }
    for ds in DATASETS:
        row[f"cov_{SHORT[ds]}"] = round(mat.loc[f, ds], 6) if pd.notna(mat.loc[f, ds]) else ""
    rows.append(row)
commonality_df = pd.DataFrame(rows).sort_values(
    ["n_datasets_bank", "field"], ascending=[False, True]
).reset_index(drop=True)

# ---------------------------------------------------------------- 字段族定义 (按名字语义)
def last_seg(f: str) -> str:
    return f.split(".")[-1]

def family_of(f: str):
    """按名字语义归族; 返回 None 表示不属于任何族。"""
    seg = last_seg(f)
    if re.search(r"stage", seg, re.I) or re.search(r"grade", seg, re.I):
        return "分期/分级族"
    if re.search(r"_(t|n|m)$", seg):
        return "TNM族"
    if re.search(r"sex|gender", seg, re.I):
        return "性别族"
    if re.search(r"race|ethnicity", seg, re.I):
        return "种族族"
    if seg in {"age_at_index", "age_at_diagnosis", "days_to_birth", "year_of_birth", "age_is_obfuscated"}:
        return "年龄族"
    if seg in {"vital_status", "days_to_death"} or re.search(
        r"days_to_last_follow_up|^days_to_follow_up$", seg
    ):
        return "生存结局族"
    return None

# ---------------------------------------------------------------- 极端差异 (原始统计口径, >=80 个百分点)
# 注: bank 保留口径天然滤掉低覆盖字段, 探测不到跨癌种极端差异; 该表基于
# 原始 landmark-first 统计中 coverage>0 的字段, 排除裸节名行 (无 '.' 的容器标记行)。
ext_rows = []
for f in raw_pos.index:
    if "." not in f:  # 容器节名行 (如 exposures / follow_ups)
        continue
    rvals = raw_pos.loc[f].dropna()
    if rvals.size < 2:
        continue
    gap = rvals.max() - rvals.min()
    if gap < 0.8:
        continue
    row = {
        "field": f,
        "family": family_of(f) if family_of(f) else "",
        "n_datasets_with_values": int(rvals.size),
        "cov_min": round(rvals.min(), 6),
        "cov_min_dataset": rvals.idxmin(),
        "cov_median": round(rvals.median(), 6),
        "cov_max": round(rvals.max(), 6),
        "cov_max_dataset": rvals.idxmax(),
        "cov_gap_pp": round(100 * gap, 2),
        "flag_90_10": bool(rvals.max() >= 0.9 and rvals.min() < 0.1),
        "in_bank_min_dataset": f in set(bank_fields[rvals.idxmin()]),
        "in_bank_max_dataset": f in set(bank_fields[rvals.idxmax()]),
    }
    for ds in DATASETS:
        v = raw_pos.loc[f, ds]
        row[f"cov_{SHORT[ds]}"] = round(v, 6) if pd.notna(v) else ""
    ext_rows.append(row)
ext = pd.DataFrame(ext_rows).sort_values("cov_gap_pp", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------- 字段族
FAMILY_ORDER = ["分期/分级族", "TNM族", "年龄族", "性别族", "种族族", "生存结局族"]
sub_of = lambda f: (
    "grade" if re.search(r"grade", last_seg(f), re.I) else "stage"
) if family_of(f) == "分期/分级族" else (
    "T" if last_seg(f).endswith("_t") else "N" if last_seg(f).endswith("_n") else "M"
) if family_of(f) == "TNM族" else family_of(f)

fam_rows = []
for f in sorted(raw_exists_union):
    fam = family_of(f)
    if fam is None:
        continue
    for ds in DATASETS:
        fs_map = dict(zip(raw[ds].field_path, raw[ds].coverage))
        if f in fs_map and fs_map[f] > 0:
            fam_rows.append({
                "family": fam,
                "sub": sub_of(f),
                "member_field": f,
                "dataset": ds,
                "coverage": round(fs_map[f], 6),
                "in_bank": f in set(bank_fields[ds]),
            })
family_df = pd.DataFrame(fam_rows)
family_df["family"] = pd.Categorical(family_df["family"], categories=FAMILY_ORDER, ordered=True)
family_df = family_df.sort_values(["family", "sub", "member_field", "dataset"]).reset_index(drop=True)

# 族 × 数据集 宽表: 单元格 = "成员(coverage); ..."  (无记录为空)
fam_wide = pd.DataFrame(index=FAMILY_ORDER, columns=DATASETS, dtype=object)
for fam in FAMILY_ORDER:
    for ds in DATASETS:
        sub = family_df[(family_df.family == fam) & (family_df.dataset == ds)]
        cell = "; ".join(
            f"{last_seg(r.member_field)}({r.coverage:.3f})" for r in sub.itertuples()
        )
        fam_wide.loc[fam, ds] = cell
fam_wide = fam_wide.reset_index().rename(columns={"index": "family"})

# ---------------------------------------------------------------- 输出
OUT_DIR.mkdir(parents=True, exist_ok=True)

def save(df: pd.DataFrame, name: str):
    df.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")

save(mat.reset_index().rename(columns={"index": "field"}), "field_dataset_matrix.csv")
save(
    bin_mat.reset_index().rename(columns={"index": "field"}),
    "field_dataset_matrix_binary_raw.csv",
)
save(commonality_df, "field_commonality.csv")
save(family_df, "field_family_dataset.csv")
save(fam_wide, "field_family_dataset_wide.csv")
save(ext, "extreme_coverage_gap.csv")

# ---------------------------------------------------------------- 图 1: coverage 热图
def short_label(f: str) -> str:
    seg = last_seg(f)
    return seg if len(seg) <= 24 else seg[:22] + "…"

fp = font_manager.FontProperties(fname=str(FONT_PATH))
font_manager.fontManager.addfont(str(FONT_PATH))
plt.rcParams["font.family"] = fp.get_name()
plt.rcParams["axes.unicode_minus"] = False

data = mat.to_numpy(dtype=float)
n_rows, n_cols = data.shape
fig, ax = plt.subplots(figsize=(max(6.5, 1.0 + 0.42 * n_cols), 0.9 + 0.26 * n_rows))
masked = np.ma.masked_invalid(data)
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("#d9d9d9")
im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=1)
ax.set_xticks(range(n_cols))
ax.set_xticklabels([SHORT[d] for d in DATASETS], rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(n_rows))
ax.set_yticklabels([short_label(f) for f in mat.index], fontsize=6.5)
ax.set_xlim(-0.5, n_cols - 0.5)
ax.set_ylim(n_rows - 0.5, -0.5)
ax.set_title("字段 × 数据集 coverage 热图（bank 保留口径; 行按出现数据集数降序; 灰=未保留）", fontsize=10)
for i in range(n_rows + 1):
    ax.axhline(i - 0.5, color="white", lw=0.4)
for j in range(n_cols + 1):
    ax.axvline(j - 0.5, color="white", lw=0.4)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("coverage", fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(OUT_DIR / "field_dataset_coverage_heatmap.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 图 2: 公共字段 coverage 跨数据集分布
public = commonality_df[commonality_df.commonality == "公共"].copy()
if public.empty:
    print("[warn] 无公共字段(>=80% 数据集), 跳过分布图")
else:
    public = public.sort_values("n_datasets_bank", ascending=False).reset_index(drop=True)
    labels = [short_label(f) for f in public["field"]]
    # 去重短标签
    seen = {}
    for i, lb in enumerate(labels):
        if lb in seen:
            seen[lb] += 1
            labels[i] = f"{lb}#{seen[lb]}"
        else:
            seen[lb] = 1
    xpos = np.arange(len(public))
    fig, ax = plt.subplots(figsize=(max(6.5, 0.9 + 0.62 * len(public)), 5.2))
    # 箱线
    box_data = [mat.loc[f].dropna().to_numpy() for f in public["field"]]
    bp = ax.boxplot(
        box_data, positions=xpos, widths=0.5, patch_artist=True,
        showfliers=False, medianprops=dict(color="black", lw=1.0),
        whiskerprops=dict(color="#666666"), capprops=dict(color="#666666"),
        boxprops=dict(facecolor="#f2f2f2", edgecolor="#666666"),
    )
    # 散点 (按数据集固定色)
    rng = np.random.default_rng(0)
    for k, ds in enumerate(DATASETS):
        xs, ys = [], []
        for i, f in enumerate(public["field"]):
            v = mat.loc[f, ds]
            if pd.notna(v):
                xs.append(xpos[i] + rng.uniform(-0.19, 0.19))
                ys.append(v)
        ax.scatter(xs, ys, s=12, color=DS_COLOR[ds], label=SHORT[ds], alpha=0.85,
                   edgecolors="white", linewidths=0.3, zorder=3)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("coverage（landmark-first 口径）", fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("公共字段（≥80% 数据集 bank 保留）coverage 跨数据集分布", fontsize=10)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.5)
    ax.legend(loc="lower left", bbox_to_anchor=(1.0, 0.0), ncol=1, fontsize=7,
              frameon=False, title="数据集")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "common_field_coverage_distribution.png", dpi=200)
    plt.close(fig)

# ---------------------------------------------------------------- 控制台摘要
print(f"数据集: {DATASETS}")
print(f"bank 字段并集: {len(bank_union)}; 原始统计(>0)字段并集: {len(raw_exists_union)}")
print(f"公共字段(>=80% 数据集): {(commonality_df.commonality == '公共').sum()}")
print(f"中间字段: {(commonality_df.commonality == '中间').sum()}; 特有字段(<20%): {(commonality_df.commonality == '特有').sum()}")
print(f"极端差异条目(>=80pp): {len(ext)}")
print(f"字段族记录条数: {len(family_df)}")
print(f"产物目录: {OUT_DIR}")
