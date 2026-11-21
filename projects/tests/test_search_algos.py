"""搜索算法实现的合成数据回归测试(不触真实数据)。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for item in (ROOT, ROOT / "src"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from selection.search.aco import AntColonySearcher


class _FakeEvaluator:
    """最小评估器:evaluate 恒 ok;字段 f1 先验 ≤ 0.5 → η=0,永不可被构造。"""

    def __init__(self, budget):
        self.budget = budget
        self.logical_evals = 0
        self.proposal_count = 0
        self.univariate_scores = (0.6, 0.4)
        self.seed = 0
        self.best_score = 0.5

    def evaluate(self, subset):
        self.logical_evals += 1
        return SimpleNamespace(status="ok", cv_c_mean=0.6)


def test_aco_breaks_when_construction_degenerates():
    # η² 对 c≤0.5 字段为 0 → 可构造子集只有 {f0} 与 {f0,f1};两轮内全部提案完,
    # 之后每轮 10 只蚂蚁全是重复提案(不计预算)。预算设大堵死 budget_exhausted 逃生,
    # 旧代码在此 99% CPU 空转(2026-10-18 GBM 实锤),修复后应以 no_novel_proposals 收工。
    evaluator = _FakeEvaluator(budget=1000)
    result = AntColonySearcher().run(evaluator, ("f0", "f1"), np.random.default_rng(0))
    assert result.stop_reason == "no_novel_proposals"
    assert result.best_subset in (("f0",), ("f0", "f1"))
