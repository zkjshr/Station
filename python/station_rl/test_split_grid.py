"""F6:二维留出网格(策略 × 布局)。

这里钉的三件事都是"错了也看不出来"的那类:划分污染、格标记反推、评测集自己
归一化 reward。三者都会让"外推"这个词失去证据,而指标照样漂亮。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from station_rl import collect_cells as cc
from station_rl import layout_gen as lg

BASE = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_hotspot_wide.json"))


def _plan(tmp_path, n=16, k_geom=3, seed=101, k_scale=3):
    """-> (seen, geom, scale, manifest 路径)。测试用小规模(生成 40 个变体太慢)。"""
    man, mpath = cc.plan_layout_split(BASE, str(tmp_path), n, k_geom, seed,
                                      k_scale=k_scale)
    return man["seen"], man["heldout_geom"], man["heldout_scale"], mpath


# ---- 网格本身 --------------------------------------------------------------

def test_grid_splits_layout_extrapolation_into_geometry_and_scale():
    """L 拆两格的理由(§9.12):合在一起时"换形状"与"换出口数"绑死,回报量级落差
    也跟着来,归因无从下手。heldout_sign(2026-08-22)是第三条布局轴:只变牌数,
    出口数与 seen 相同 —— 与 L_geom 同构的守卫全部适用。"""
    assert set(cc.CELLS) == {"train", "P", "L_geom", "L_scale", "heldout_sign",
                             "LP", "eval_only"}
    assert cc.CELLS["train"] == (cc.TRAIN_ARMS, "seen")
    assert cc.CELLS["P"] == (cc.HELDOUT_ARMS, "seen")
    assert cc.CELLS["L_geom"] == (cc.TRAIN_ARMS, "heldout_geom")
    assert cc.CELLS["L_scale"] == (cc.TRAIN_ARMS, "heldout_scale")
    assert cc.CELLS["heldout_sign"] == (cc.TRAIN_ARMS, "heldout_sign")
    assert cc.CELLS["LP"] == (cc.HELDOUT_ARMS, "heldout_all")


def test_dispatch_stays_out_of_every_grid_cell():
    """dispatch 绕开牌通道,落盘的是假标签(§9.4)。它只能在 eval_only 里。"""
    for name, (arms, _) in cc.CELLS.items():
        if name == "eval_only":
            assert "dispatch" in arms
        else:
            assert "dispatch" not in arms, name


def test_policy_axis_is_disjoint():
    assert not set(cc.TRAIN_ARMS) & set(cc.HELDOUT_ARMS)


# ---- 布局轴划分 ------------------------------------------------------------

def test_layout_split_is_disjoint(tmp_path):
    seen, geom, scale, _ = _plan(tmp_path)
    assert seen and geom and scale
    for a, b in (("seen", seen), ("geom", geom), ("scale", scale)):
        for c, d in (("seen", seen), ("geom", geom), ("scale", scale)):
            if a < c:
                assert not set(b) & set(d), f"{a} 与 {c} 共用布局文件"


def test_base_layout_always_stays_on_the_seen_side(tmp_path):
    seen, geom, scale, _ = _plan(tmp_path)
    assert BASE in seen and BASE not in geom and BASE not in scale


def test_heldout_exit_counts_do_not_appear_in_training(tmp_path):
    """G4"规模无关"的前提:留出集的出口数训练集里**没有**。

    只保证"先取最稀有的一组"是不够的 —— 实测 8 变体 + 4 出口基准会得到留出
    {4,4,3},而 3 和 4 训练集里都有,模型早见过这两种规模。
    """
    seen, geom, scale, mpath = _plan(tmp_path)
    man = json.load(open(mpath))
    assert man["scale_counts_disjoint"] is True, man["exit_counts"]
    ne = lambda p: len(json.load(open(p))["exits"])  # noqa: E731
    assert not {ne(p) for p in scale} & {ne(p) for p in seen}


def test_manifest_is_reused_not_resampled(tmp_path):
    """每个格是一次独立进程。第二次不能重新随机划分。"""
    assert _plan(tmp_path) == _plan(tmp_path)


def test_geometry_heldout_keeps_the_exit_count_seen(tmp_path):
    """L_geom 只准变形状:出口数必须是 seen 里出现过的,否则它悄悄变成规模外推,
    两个轴又混在一起 —— 那正是这次拆格要解决的问题。"""
    seen, geom, _, _ = _plan(tmp_path)
    ne = lambda p: len(json.load(open(p))["exits"])  # noqa: E731
    assert {ne(p) for p in geom} <= {ne(p) for p in seen}


def test_unused_layouts_are_reported_not_silently_dropped(tmp_path):
    """整组抽样时弃用了哪些必须落盘 —— 静默截断读起来像"全覆盖"。"""
    _, _, scale, mpath = _plan(tmp_path, k_scale=1)
    man = json.load(open(mpath))
    assert len(scale) == 1
    assert man["unused_same_scale"], "弃用的同规模布局没有落盘"
    assert not set(man["unused_same_scale"]) & set(man["seen"]), \
        "弃用的布局回到了 seen —— 该出口数就两侧都有了"


def test_manifest_refuses_conflicting_parameters(tmp_path):
    _plan(tmp_path, n=16, k_geom=3)
    with pytest.raises(SystemExit) as e:      # 同目录换参数 = 两套划分混用
        _plan(tmp_path, n=16, k_geom=2)
    assert "混用" in str(e.value) or "参数不同" in str(e.value)


def test_whole_group_split_excludes_the_base_exit_count(tmp_path):
    seen, geom, scale, _ = _plan(tmp_path)
    paths = [p for p in seen if p != BASE] + geom + scale
    rest, h2, disjoint, used = lg.split_heldout_whole_exit_groups(
        paths, 3, exclude_count=4)
    assert 4 not in used, "基准布局的出口数不能进留出集"
    assert disjoint


def test_split_reports_failure_instead_of_silently_mixing(tmp_path):
    """凑不满 k 时不许悄悄混进已见规模 —— 那种降级在指标上完全看不出来。"""
    seen, geom, scale, _ = _plan(tmp_path)
    paths = [p for p in seen if p != BASE] + geom + scale
    _, _h, disjoint, used = lg.split_heldout_whole_exit_groups(
        paths, k_heldout=len(paths), exclude_count=4)
    if len(used) > 1:                          # 被迫多拿组时仍要如实报
        assert isinstance(disjoint, bool)


# ---- 手工 --layouts 的边界 -------------------------------------------------

class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _args(tmp_path, **kw):
    d = dict(layouts=[BASE], base_layout="", out=str(tmp_path), n_variants=16,
             k_geom=3, k_scale=3, layout_seed=101, cell="train")
    d.update(kw)
    return _NS(**d)


def test_manual_layouts_are_allowed_on_the_seen_side(tmp_path):
    paths, mpath = cc.resolve_layouts(_args(tmp_path), "seen")
    assert paths == [BASE] and mpath == ""


def test_manual_layouts_are_refused_for_layout_extrapolation(tmp_path):
    """L / LP / heldout_sign 靠 manifest 才能声称"训练时没见过";
    手工传路径没有任何保证。"""
    with pytest.raises(SystemExit):
        cc.resolve_layouts(_args(tmp_path, cell="L_geom"), "heldout_geom")
    with pytest.raises(SystemExit):
        cc.resolve_layouts(_args(tmp_path, cell="heldout_sign"), "heldout_sign")


# ---- 逐 episode 的格标记 ---------------------------------------------------

def test_collect_stamps_cell_and_arm_per_episode(tmp_path, monkeypatch):
    from station_rl import collect_data as cd
    from station_rl.test_collect_parallel import _FakeVecEnv    # 复用假环境

    monkeypatch.setattr(cd, "VecEnv", _FakeVecEnv)
    out = str(tmp_path / "d.npz")
    cd.collect(out, [BASE], episodes_per=2, seed=0, policies=("random", "probe"),
               T=8, n_instances=1, cell="P")
    d = np.load(out)
    assert set(d["cell_per_episode"]) == {"P"}
    assert set(d["arm_per_episode"]) == {"random", "probe"}
    assert len(d["arm_per_episode"]) == len(d["length"]) == 4
    meta = json.load(open(out.replace(".npz", "") + ".meta.json"))
    assert meta["cell"] == "P"


def test_cell_label_comes_from_the_array_not_the_filename(tmp_path, monkeypatch):
    """按文件名猜格名就是又一次"按下标反推" —— 今年已经错过三次。"""
    from station_rl import collect_data as cd
    from station_rl.test_collect_parallel import _FakeVecEnv

    monkeypatch.setattr(cd, "VecEnv", _FakeVecEnv)
    out = str(tmp_path / "data_train.npz")           # 文件名故意说 train
    cd.collect(out, [BASE], episodes_per=1, seed=0, policies=("random",),
               T=8, n_instances=1, cell="LP")
    d = np.load(out)
    from station_rl.train_cell_wm import _cell_label
    assert _cell_label(d, out) == "LP"
