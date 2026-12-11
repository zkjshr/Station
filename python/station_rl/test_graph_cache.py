# python/station_rl/test_graph_cache.py
"""`--graph-cache` 是纯性能开关 —— 这里锁住"它不改数值"。

profile(batch_rows=8, data_all): 单步构图 166 ms 里 cells_to_graph 占 149 ms
(90%),且 build_batch 与 build_actionfree_ctx 各自对同一份 cells 建一次同样的
图。缓存 (row, t) -> 图后两边都省。它能安全缓存的前提是下游不原地改图,
这里对那个前提做断言 —— 一旦 set_action_edges / static_only_nodes 改成原地写,
下面 test_cached_graph_is_not_mutated_by_downstream 会红。
"""
import numpy as np
import pytest
import torch

from station_rl.cell_state import (cells_static, cells_to_graph, MAX_SIGNS,
                                   pack_episode_cells, set_action_edges,
                                   static_only_nodes)
from station_rl.train_cell_wm import _CellsView, make_batch
from station_rl.test_cell_state import _cells_with_connect


def _mini_data(n_ep=3, T=4, nx=4, nz=3, ne=2, ns=2):
    """最小 data dict,只满足 _CellsView / make_batch 的取数需求。"""
    c = _cells_with_connect(nx=nx, nz=nz, ne=ne, n_signs=ns)
    st = cells_static(c)
    pk = pack_episode_cells([c] * T, T=T)
    rast = np.stack([pk["raster"][:T]] * n_ep)          # (n_ep, T, C, nz, nx)
    ex = np.stack([pk["exits"][:T]] * n_ep)
    sg = np.stack([pk["signs"][:T]] * n_ep)
    rng = np.random.default_rng(0)
    # 动作随时间变 —— 若不变,缓存/非缓存的差异会被"图恰好一样"掩盖
    acts = rng.integers(0, ne, size=(n_ep, T, ns))
    return {
        "npz": {"cells_raster": rast, "cells_exits": ex, "cells_signs": sg,
                "cells_static_exit_mask": np.stack([pk["exit_mask"]]),
                "cells_static_sign_mask": np.stack([pk["sign_mask"]]),
                "cells_static_grid": np.stack([st["grid"]]),
                "cells_static_connect": np.stack([st["connect"]])},
        "sel": list(range(n_ep)),
        "layout_idx": np.zeros(n_ep, np.int64),
        "actions": acts,
        "rewards": np.zeros((n_ep, T), np.float32),
        "dones": np.zeros((n_ep, T), np.float32),
        "T_use": T,
    }


def _assert_same(a, b, path="batch"):
    """递归逐位比较 make_batch 的产物。"""
    if isinstance(a, dict):
        assert set(a) == set(b), f"{path}: 键不同 {set(a) ^ set(b)}"
        for kk in a:
            _assert_same(a[kk], b[kk], f"{path}.{kk}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: 长度 {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{i}]")
    elif torch.is_tensor(a):
        assert torch.equal(a, b), f"{path}: 张量不逐位相等"
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), f"{path}: 数组不逐位相等"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def test_graph_cache_produces_bitwise_identical_batch():
    """开关缓存,make_batch 的产物必须逐位相同(纯性能改动的定义)。"""
    d = _mini_data()
    k = 2
    rows = [0, 2]
    plain = _CellsView(d)
    cached = _CellsView(d, graph_cache=True)
    a = make_batch(plain, d, rows, 0, k, graph_cache=False)
    b = make_batch(cached, d, rows, 0, k, graph_cache=True)
    _assert_same(a, b)


def test_graph_cache_identical_across_all_t0():
    """t0 会被随机抽,每个起点都要对得上(而不只是 t0=0)。"""
    d = _mini_data(T=5)
    k = 2
    for t0 in range(d["T_use"] - k):
        a = make_batch(_CellsView(d), d, [0, 1], t0, k, graph_cache=False)
        b = make_batch(_CellsView(d, graph_cache=True), d, [0, 1], t0, k,
                       graph_cache=True)
        _assert_same(a, b, f"t0={t0}")


def test_cache_is_reused_not_rebuilt():
    """同一 (row, t) 第二次必须命中缓存,拿到同一个对象 —— 否则等于没缓存。"""
    d = _mini_data()
    v = _CellsView(d, graph_cache=True)
    g1 = v.graph(0, 0)
    g2 = v.graph(0, 0)
    assert g1 is g2
    assert len(v._gcache) == 1
    v.graph(0, 1)
    assert len(v._gcache) == 2


def test_cached_graph_is_not_mutated_by_downstream():
    """缓存可用的前提:set_action_edges / static_only_nodes 不原地改传入的图。

    这两个函数今天是拷贝语义(dict(graph) + nodes.copy())。若哪天改成原地写,
    缓存会被上一步的动作边污染,而损失照样会降 —— 那种 bug 不会自己暴露。
    """
    d = _mini_data()
    v = _CellsView(d, graph_cache=True)
    g = v.graph(0, 0)
    before_nodes = g["nodes"].copy()
    before_ei = g["edge_index"].copy()
    before_et = g["edge_type"].copy()
    before_tgt = list(g["sign_targets"])

    out = set_action_edges(g, [1, 0])
    out["static_nodes"] = static_only_nodes(out)
    _ = set_action_edges(g, None)
    _ = static_only_nodes(g)

    assert np.array_equal(g["nodes"], before_nodes), "nodes 被原地改了"
    assert np.array_equal(g["edge_index"], before_ei), "edge_index 被原地改了"
    assert np.array_equal(g["edge_type"], before_et), "edge_type 被原地改了"
    assert list(g["sign_targets"]) == before_tgt, "sign_targets 被原地改了"
    assert v.graph(0, 0) is g


def test_cache_off_by_default_returns_cells_not_graph():
    """默认不开缓存:graph() 退回 cells dict,现有探针的 view(r,t) 用法不受影响。"""
    d = _mini_data()
    v = _CellsView(d)
    assert v._gcache is None
    c = v.graph(0, 0)
    assert "grid" in c, "未开缓存时应返回 cells dict(带 grid 键)"
    assert v(0, 0) is c


def test_cached_graph_has_no_grid_key_so_build_batch_skips_rebuild():
    """build_batch 用 `"grid" in cells` 判断是否要建图 —— 缓存的图必须不带该键,
    否则每步照旧重建一遍,缓存等于白加。"""
    d = _mini_data()
    v = _CellsView(d, graph_cache=True)
    g = v.graph(0, 0)
    assert "grid" not in g
    assert "nodes" in g and "edge_index" in g


def test_geo_mismatch_is_rejected():
    """geo 决定节点特征维度。缓存按某个 geo 建好后拿另一个 geo 取会静默错维,
    这里要求显式报错。"""
    d = _mini_data()
    v = _CellsView(d, graph_cache=True, geo=False)
    with pytest.raises(ValueError, match="geo"):
        v.graph(0, 0, geo=True)


def test_cache_drops_cells_entry_to_save_memory():
    """图建好后原 cells 不再需要 —— 全量数据下这一项不小。"""
    d = _mini_data()
    v = _CellsView(d, graph_cache=True)
    v(0, 0)
    assert (0, 0) in v._cache
    v.graph(0, 0)
    assert (0, 0) not in v._cache
