"""go/no-go 闸门 + 分层归类单测(纯函数,无 Godot)。对照 spec §4 / 验收 #5。"""
from __future__ import annotations

import numpy as np
import pytest

from station_rl import hotspot_headroom_test as ht

NARROW = {"exit_north", "exit_west"}  # w<1.5


def _evac(mean, n=5, spread=0.005):
    rng = np.random.default_rng(0)
    return [float(mean + rng.uniform(-spread, spread)) for _ in range(n)]


def test_gate_go_when_oracle_clearly_best():
    arms = {"static_nearest": _evac(0.70), "shortest_queue": _evac(0.79),
            "oracle": _evac(0.92)}
    d = ht.decide(arms)
    assert d["verdict"] == "GO"
    assert d["oracle_mean"] > max(d["static_mean"], d["sq_mean"])


def test_gate_stop_when_oracle_not_separated():
    arms = {"static_nearest": _evac(0.79), "shortest_queue": _evac(0.79),
            "oracle": _evac(0.795)}  # 差距 << 3σ
    d = ht.decide(arms)
    assert d["verdict"] == "STOP"


def test_gate_dispatch_go_when_dispatch_clearly_best():
    arms = {"static_nearest": _evac(0.70), "shortest_queue": _evac(0.79),
            "central_dispatch": _evac(0.93)}
    d = ht.decide_dispatch(arms)
    assert d["verdict"] == "GO"
    assert d["dispatch_mean"] > max(d["static_mean"], d["sq_mean"])
    assert d["stronger_baseline"] == "shortest_queue"


def test_gate_dispatch_stop_when_not_separated():
    arms = {"static_nearest": _evac(0.79), "shortest_queue": _evac(0.80),
            "central_dispatch": _evac(0.795)}  # 差距 << 3σ
    d = ht.decide_dispatch(arms)
    assert d["verdict"] == "STOP"


def test_theoretical_ub_no_travel():
    # 单出口、零距离:cap=1.3,预算 100s 疏 130 人 > 100 → evac_ub=1.0
    ub = ht.theoretical_ub([1.0], [0.0], n_peds=100, budget=100.0)
    assert ub["evac_ub"] == pytest.approx(1.0)
    assert ub["T_lb"] == pytest.approx(100.0 / 1.3, rel=1e-3)  # N/C
    assert ub["total_capacity"] == pytest.approx(1.3)


def test_theoretical_ub_travel_binds():
    # 单出口 0.8 宽、行程 80m/1.6=50s:预算 100s 只能疏 1.04×(100−50)=52 → ub=0.52
    ub = ht.theoretical_ub([0.8], [80.0], n_peds=100, budget=100.0)
    assert ub["evac_ub"] == pytest.approx(0.52, rel=1e-3)
    # T_lb:1.04×(T−50)=100 → T=50+96.15=146.15
    assert ub["T_lb"] == pytest.approx(146.15, rel=1e-2)


def test_theoretical_ub_multi_exit_capacity_sums():
    # 两出口并行:cap=1.3+1.04=2.34,零距离 T_lb=100/2.34
    ub = ht.theoretical_ub([1.0, 0.8], [0.0, 0.0], n_peds=100, budget=100.0)
    assert ub["total_capacity"] == pytest.approx(2.34, rel=1e-3)
    assert ub["T_lb"] == pytest.approx(100.0 / 2.34, rel=1e-3)


def test_gate_paired_go_when_consistent_positive_diff():
    # 配对:同 seed 下 dispatch 恒 ≥ sq(差值低方差)→ t 大 → GO
    per_seed = [{"central_dispatch": d, "shortest_queue": d - 0.05}
                for d in (0.99, 0.98, 1.0, 0.97, 0.99, 0.98, 1.0, 0.99, 0.98, 1.0)]
    g = ht.decide_dispatch_paired(per_seed)
    assert g["verdict"] == "GO"
    assert g["mean_diff"] > 0 and g["t"] >= 3.0


def test_gate_paired_stop_when_diff_inconsistent():
    # 配对:差值忽正忽负(均值≈0)→ STOP
    per_seed = [{"central_dispatch": 0.9 + (0.05 if i % 2 else -0.05),
                 "shortest_queue": 0.9} for i in range(10)]
    g = ht.decide_dispatch_paired(per_seed)
    assert g["verdict"] == "STOP"


def test_decide_mappo_go_when_consistently_better():
    # mappo 恒优于 sq(差值低方差)→ t ≥ 3 → GO(G2 显著优)
    per_seed = [{"mappo": d, "shortest_queue": d - 0.06}
                for d in (0.99, 0.98, 1.0, 0.97, 0.99, 0.98, 1.0, 0.99, 0.98, 1.0, 0.97, 0.99)]
    g = ht.decide_mappo(per_seed)
    assert g["verdict"] == "GO"
    assert g["g2_superior"] is True and g["g1_noninferior"] is True
    assert g["t"] >= 3.0


def test_decide_mappo_flat_when_indistinguishable():
    # mappo ≈ sq(差值噪声、均值≈0)→ |t| < 3 → FLAT(G1 过、G2 不过)
    per_seed = [{"mappo": 0.9 + (0.03 if i % 2 else -0.03),
                 "shortest_queue": 0.9} for i in range(12)]
    g = ht.decide_mappo(per_seed)
    assert g["verdict"] == "FLAT"
    assert g["g1_noninferior"] is True and g["g2_superior"] is False


def test_decide_mappo_fail_when_consistently_worse():
    # mappo 恒劣于 sq → t ≤ −3 → FAIL(G1 不过)
    per_seed = [{"mappo": d - 0.06, "shortest_queue": d}
                for d in (0.99, 0.98, 1.0, 0.97, 0.99, 0.98, 1.0, 0.99, 0.98, 1.0, 0.97, 0.99)]
    g = ht.decide_mappo(per_seed)
    assert g["verdict"] == "FAIL"
    assert g["g1_noninferior"] is False and g["g2_superior"] is False
    assert g["t"] <= -3.0


def test_decide_mappo_insufficient_when_too_few_seeds():
    g = ht.decide_mappo([{"mappo": 0.95, "shortest_queue": 0.9}])
    assert g["verdict"] == "INSUFFICIENT"


def test_mappo_act_deterministic_argmax():
    # 评估用 argmax:同一 obs 重复调用动作一致(argmax 与权重无关的确定性保证)
    from station_rl.mappo import MAPPO
    pol = MAPPO(obs_size=6, n_agents=3, n_actions=4, seed=0)
    obs = np.zeros(6, np.float32)
    a1, _, _ = pol.act(obs, deterministic=True)
    a2, _, _ = pol.act(obs, deterministic=True)
    assert np.array_equal(a1, a2)  # 确定性:同 obs 同动作
    assert a1.shape == (3,)        # 每 agent 一个动作


def test_gate_conditional_on_narrow_subset():
    # 平均不显著,但窄出口 episode oracle 显著高 → CONDITIONAL GO
    narrow_oracle = _evac(0.95); wide_oracle = _evac(0.78)
    narrow_sq = _evac(0.70); wide_sq = _evac(0.80)
    per_seed = [
        {"overloaded_exit": "exit_north", "oracle": narrow_oracle[0],
         "shortest_queue": narrow_sq[0], "static_nearest": 0.65},
        {"overloaded_exit": "exit_west", "oracle": narrow_oracle[1],
         "shortest_queue": narrow_sq[1], "static_nearest": 0.66},
        {"overloaded_exit": "exit_south", "oracle": wide_oracle[0],
         "shortest_queue": wide_sq[0], "static_nearest": 0.79},
        {"overloaded_exit": "exit_east", "oracle": wide_oracle[1],
         "shortest_queue": wide_sq[1], "static_nearest": 0.78},
    ]
    d = ht.decide_stratified(per_seed)
    assert d["narrow"]["verdict"] in ("GO", "CONDITIONAL_GO")
    assert d["narrow"]["oracle_mean"] > d["narrow"]["sq_mean"]


def test_stratify_narrow_wide_classification():
    rows = [{"overloaded_exit": e} for e in
            ("exit_north", "exit_south", "exit_west", "exit_east")]
    narrow, wide = ht.split_narrow_wide(rows)
    assert [r["overloaded_exit"] for r in narrow] == ["exit_north", "exit_west"]
    assert [r["overloaded_exit"] for r in wide] == ["exit_south", "exit_east"]


def test_split_narrow_wide_custom_set():
    rows = [{"overloaded_exit": e} for e in
            ("exit_north", "exit_south", "exit_west", "exit_east")]
    # 自定义 narrow(如布局宽度变了):只有 north 算窄
    narrow, wide = ht.split_narrow_wide(rows, narrow={"exit_north"})
    assert [r["overloaded_exit"] for r in narrow] == ["exit_north"]
    assert len(wide) == 3


def test_decide_stratified_custom_narrow():
    per_seed = [
        {"overloaded_exit": "exit_north", "oracle": 0.95,
         "shortest_queue": 0.70, "static_nearest": 0.65},
        {"overloaded_exit": "exit_south", "oracle": 0.94,
         "shortest_queue": 0.71, "static_nearest": 0.66},
        {"overloaded_exit": "exit_east", "oracle": 0.78,
         "shortest_queue": 0.80, "static_nearest": 0.79},
    ]
    d = ht.decide_stratified(per_seed, narrow={"exit_north", "exit_south"})
    assert d["narrow"]["verdict"] in ("GO", "CONDITIONAL_GO")
    assert d["wide"]["verdict"] == "INSUFFICIENT"  # 只 1 行
