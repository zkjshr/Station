"""F14 牌数扰动的测试。"""
import json
import numpy as np

from station_rl.cell_state import MAX_SIGNS
from station_rl.layout_gen import SIGN_COUNT_RANGE, _perturb_sign_count


def _layout(n=8):
    return {"exits": [{"id": "exit_a", "pos": [10, 0], "width": 1.0},
                      {"id": "exit_b", "pos": [-10, 0], "width": 1.0}],
            "signs": [{"id": "sign_%d" % i, "pos": [i * 5.0, 0.0],
                       "yaw_deg": 90.0, "target_exit": "exit_a"}
                      for i in range(1, n + 1)]}


def test_count_lands_in_range_and_within_max_signs():
    for seed in range(40):
        L = _layout()
        _perturb_sign_count(np.random.default_rng(seed), L)
        n = len(L["signs"])
        assert SIGN_COUNT_RANGE[0] <= n <= SIGN_COUNT_RANGE[1], n
        assert n <= MAX_SIGNS, "超过零填充上限会在 collate 时报错"


def test_counts_actually_vary_across_seeds():
    """必须真的变化 —— 否则这条轴等于没加(40 个布局牌数恒为 8 就是这个毛病)。"""
    got = {len(_run(s)) for s in range(60)}
    assert len(got) >= 4, "牌数只出现 %d 种取值" % len(got)


def _run(seed):
    L = _layout()
    _perturb_sign_count(np.random.default_rng(seed), L)
    return L["signs"]


def test_ids_are_unique_and_sorted():
    """牌序 = id 字母序,必须与 obs/动作槽位同源;重复 id 会让两块牌抢同一个槽。"""
    for seed in range(30):
        signs = _run(seed)
        ids = [s["id"] for s in signs]
        assert len(set(ids)) == len(ids), ids
        assert ids == sorted(ids), ids


def test_new_signs_have_required_fields_and_valid_target():
    for seed in range(30):
        L = _layout()
        _perturb_sign_count(np.random.default_rng(seed), L)
        valid = {e["id"] for e in L["exits"]}
        for s in L["signs"]:
            assert {"id", "pos", "yaw_deg", "target_exit"} <= set(s)
            assert s["target_exit"] in valid
            assert len(s["pos"]) == 2 and all(np.isfinite(s["pos"]))


def test_never_drops_to_zero():
    L = _layout(1)
    _perturb_sign_count(np.random.default_rng(0), L)
    assert len(L["signs"]) >= 1, "牌数为 0 会让联合动作维度为 0"
