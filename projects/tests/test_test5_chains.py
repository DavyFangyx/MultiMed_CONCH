"""Test_5 链 Δ 共享库的回归测试(2026-10-15 展示口径重写)。

口径:不变性检验对象 = 链 Δ 配对(基线轴 vs 换轴),非水平对照。链 Δ:
  ΔT = report − deleak;ΔF = reach − deleak;ΔR = reach_raw − reach。
测试纯函数:_pair_work/_pair_field/_pair_reach / topk_overlap / direction_agreement /
arm_rows(数值强制 + 空表 dtype)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT, ROOT / "results_display" / "scripts"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import Test_5_chains as C  # noqa: E402


def _arm_df(rows):
    cols = ["dataset", "scheme", "work", "arm", "t", "val_c_index_mean"]
    return pd.DataFrame(rows, columns=cols)


def test_pair_work_delta_is_report_minus_deleak():
    report = _arm_df([("DS1", "work_raw_MULTISURV_DS1", "MULTISURV", "work", "raw", 0.7),
                      ("DS1", "work_raw_MMSURV_DS1", "MMSURV", "work", "raw", 0.6)])
    deleak = _arm_df([("DS1", "work_lm0_MULTISURV_DS1", "MULTISURV", "work", "lm0", 0.68),
                      ("DS1", "work_lm0_MMSURV_DS1", "MMSURV", "work", "lm0", 0.62)])
    out = C._pair_work(report, deleak)
    assert out.loc[0, "delta"] == pytest.approx(0.02)
    assert out.loc[1, "delta"] == pytest.approx(-0.02)


def test_pair_field_uses_reach_per_dataset():
    deleak = _arm_df([("DS1", "work_lm0_MULTISURV_DS1", "MULTISURV", "work", "lm0", 0.60),
                      ("DS2", "work_lm0_MULTISURV_DS2", "MULTISURV", "work", "lm0", 0.55)])
    reach = _arm_df([("DS1", "greedy_lm0_DS1", "", "greedy", "lm0", 0.65),
                     ("DS2", "greedy_lm0_DS2", "", "greedy", "lm0", 0.57)])
    out = C._pair_field(deleak, reach)
    assert out.loc[0, "delta"] == pytest.approx(0.05)
    assert out.loc[1, "delta"] == pytest.approx(0.02)


def test_pair_reach_delta_is_reach_raw_minus_reach():
    raw = _arm_df([("DS1", "greedy_raw_DS1", "", "greedy", "raw", 0.66)])
    reach = _arm_df([("DS1", "greedy_lm0_DS1", "", "greedy", "lm0", 0.65)])
    out = C._pair_reach(raw, reach)
    assert out.loc[0, "delta"] == pytest.approx(0.01)
    assert list(out.columns) == ["dataset", "c_reach_raw", "c_reach", "delta"]


def test_topk_overlap_intersection_over_k():
    df = pd.DataFrame({
        "dataset": [f"DS{i}" for i in range(6)],
        "delta_base": [9, 8, 7, 6, 5, 4],
        "delta_swap": [9, 8, 7, 1, 1, 1],
    })
    assert C.topk_overlap(df, ks=(3,))[3] == pytest.approx(1.0)
    df2 = df.copy()
    df2["delta_swap"] = [1, 1, 1, 9, 8, 7]
    assert C.topk_overlap(df2, ks=(3,))[3] == pytest.approx(0.0)
    # k > n 记 nan
    assert C.topk_overlap(df, ks=(10,))[10] != C.topk_overlap(df, ks=(10,))[10]


def test_direction_agreement_counts_same_sign():
    df = pd.DataFrame({"delta_base": [0.1, -0.1, 0.2, 0.3],
                       "delta_swap": [0.2, -0.2, -0.1, 0.4],
                       "agree": [True, True, False, True]})
    agree, n = C.direction_agreement(df)
    assert (agree, n) == (3, 4)


def test_arm_rows_coerces_numeric_and_empty_dtype(tmp_path):
    csv = tmp_path / "cindex.csv"
    pd.DataFrame({
        "dataset": ["TCGA-X[gdc]"], "scheme": ["work_raw_MULTISURV_TCGA-X"],
        "encoding": ["prompt"], "modality": ["mlp_clinic_flatten"],
        "val_c_index_mean": ["0.123"],
    }).to_csv(csv, index=False)
    out = C.arm_rows([csv], encoding="prompt", modality="mlp_clinic_flatten")
    assert out["val_c_index_mean"].dtype == float
    assert out.iloc[0]["work"] == "MULTISURV"
    assert out.iloc[0]["dataset"] == "TCGA-X"  # [gdc] 剥离
    # 空输入:数值列仍是 float(concat 空表 + 非空表不抬 object)
    empty = C.arm_rows([tmp_path / "nope.csv"], encoding="prompt", modality="mlp_clinic_flatten")
    assert empty["val_c_index_mean"].dtype == float


def test_build_chain_agree_and_delta_delta():
    base_report = _arm_df([("DS1", "work_raw_MULTISURV_DS1", "MULTISURV", "work", "raw", 0.7)])
    base_deleak = _arm_df([("DS1", "work_lm0_MULTISURV_DS1", "MULTISURV", "work", "lm0", 0.6)])
    swap_report = _arm_df([("DS1", "work_raw_MULTISURV_DS1", "MULTISURV", "work", "raw", 0.8)])
    swap_deleak = _arm_df([("DS1", "work_lm0_MULTISURV_DS1", "MULTISURV", "work", "lm0", 0.7)])
    df = C.build_chain("time", {"report": base_report, "deleak": base_deleak},
                       {"report": swap_report, "deleak": swap_deleak})
    assert df.iloc[0]["delta_base"] == pytest.approx(0.1)
    assert df.iloc[0]["delta_swap"] == pytest.approx(0.1)
    assert df.iloc[0]["delta_delta"] == pytest.approx(0.0)
    assert bool(df.iloc[0]["agree"]) is True
