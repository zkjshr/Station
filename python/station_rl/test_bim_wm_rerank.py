"""G10 D1 物理分数重排的单元测试(纯函数 + 一条 ckpt smoke)。"""
from __future__ import annotations
import math
from pathlib import Path
import pytest

from station_rl.bim_wm_rerank import (avg_ranks, spearman, rank_metrics,
                                      zscore, physical_whatif, scores_of,
                                      evaluate_ranking, SCORE_KEYS)
from station_rl.bim_wm_case_eval import DEFAULT_CANDIDATES

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "python/runs/bim_iter/round_06/cf1_seed3/cell_wm.pt"
HUB_NPZ = ROOT / "python/runs/bim_case_hub/data/baseline/data_train.npz"
REWARD_SCALE = 9.163860321044922


def test_avg_ranks_descending_and_ties():
    import numpy as np
    r = avg_ranks([10.0, 5.0, 1.0])
    assert list(r) == [1.0, 2.0, 3.0]
    r2 = avg_ranks([10.0, 10.0, 1.0])          # 并列第 1 -> 名次 1.5
    assert list(r2) == [1.5, 1.5, 3.0]


def test_spearman_extremes():
    a = {"a": 3, "b": 2, "c": 1}
    assert spearman(a, {"a": 30, "b": 20, "c": 10}) == pytest.approx(1.0)
    assert spearman(a, {"a": 1, "b": 2, "c": 3}) == pytest.approx(-1.0)
    assert math.isnan(spearman({"a": 1, "b": 1}, {"a": 1, "b": 2}))  # 常数


def test_rank_metrics_overlap_and_rank1():
    score = {"east": 10, "west": 9, "north": 8, "bad": 0}
    truth = {"east": 100, "west": 90, "x": 80, "bad": 1}   # top3 = east,west,x
    m = rank_metrics(score, truth, k=3)
    assert m["rank1_correct"] is True
    assert m["topk_overlap"] == pytest.approx(2 / 3)       # east,west 命中
    assert m["pred_rank1"] == "east"
    m2 = rank_metrics({"a": 1, "b": 2}, {"a": 9, "b": 1}, k=1)
    assert m2["rank1_correct"] is False                    # 预测 b 第 1,真值 a 第 1


def test_zscore_normalizes_and_constant():
    import numpy as np
    z = zscore([1.0, 2.0, 3.0])
    assert z.mean() == pytest.approx(0.0, abs=1e-9)
    assert z.std(ddof=0) == pytest.approx(1.0, abs=1e-9)
    assert list(zscore([5.0, 5.0, 5.0])) == [0.0, 0.0, 0.0]


@pytest.mark.skipif(not CKPT.exists() or not HUB_NPZ.exists(),
                    reason="G9 checkpoint/hub npz 缺失")
def test_physical_whatif_reads_exit_head_and_ranks():
    phys = physical_whatif(str(CKPT), str(HUB_NPZ), DEFAULT_CANDIDATES,
                           k=5, rows=2, t0=0, seed=0, reward_scale=REWARD_SCALE)
    assert len(phys["candidates"]) == 10
    import numpy as np
    thr = np.array([c["thr_norm"] for c in phys["candidates"]])
    que = np.array([c["queue_norm"] for c in phys["candidates"]])
    combo = np.array([c["score_combo"] for c in phys["candidates"]])
    # exit_cap=False 时 thr 为无约束 MLP 输出(可为小负值),只要求有限;
    # 组合分跨候选标准化后均值 0
    assert np.isfinite(thr).all() and np.isfinite(que).all()
    assert combo.mean() == pytest.approx(0.0, abs=1e-6)
    # 五种分数都能取出且有限
    for s in SCORE_KEYS:
        sc = scores_of(phys, s)
        assert len(sc) == 10 and all(math.isfinite(v) for v in sc.values())
    # 真值缺一列时 evaluate_ranking 仍应返回 5 种分数
    truth = {c["id"]: {"r120": float(i), "evac": float(i)}
             for i, c in enumerate(phys["candidates"])}
    ev = evaluate_ranking(phys, truth)
    assert set(ev) == set(SCORE_KEYS)
    assert "vs_reward120" in ev["combo"] and "vs_evac" in ev["combo"]
