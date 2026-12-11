# python/station_rl/test_layout_channel_fixpack.py
"""F1(保尺度池化)+ F2(测地距离节点特征)的结构测试。

这些测试保护的是**机制**,不是数值:
  - F2 的测地列必须落在意图列之前(否则 static_only_nodes 的 [-max_exits:] 会把
    测地距离当意图清零 —— obs 偏移量漂移今年已经错过三次)
  - 测地距离必须真的绕开墙(直线可达但被隔断切断时,距离要变大)
  - F1 打开后,池化输出必须随节点数变化(关闭时按 LayerNorm 的尺度不变性不变)
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from station_rl.cell_state import (GEO_COL0, MAX_EXITS, cell_node_feat_dim,
                                   cells_to_graph, collate_cell_graphs,
                                   static_only_nodes)
from station_rl.cell_world_model import CellRGCN, CellWorldModel, build_batch
from station_rl.geodesic import (geodesic_features, geodesic_node_feat,
                                 geodesic_to_exits)


def _cells(nz=4, nx=8, walls=(), exits=((0.0, 0.0),), cell=5.0):
    """合成场地。walls: [(i, dir)] 把该处 connect 置 0(dir 0=+x, 1=+z)。"""
    n = nz * nx
    conn = np.ones((nz, nx, 2), np.float32)
    for i, d in walls:
        conn[i // nx, i % nx, d] = 0.0
    return {
        "grid": {"nz": nz, "nx": nx, "cell": cell, "ox": 0.0, "oz": 0.0,
                 "size_x": nx * cell, "size_z": nz * cell},
        "density": np.zeros(n, np.float32), "speed": np.zeros(n, np.float32),
        "vx": np.zeros(n, np.float32), "vz": np.zeros(n, np.float32),
        "walkable": np.ones(n, np.float32), "connect": conn,
        "intent": np.zeros((n, len(exits)), np.float32),
        "exits": [[x, z, 4.0, 0.0, 0.0, 0.0] for x, z in exits],
        "exit_ids": [f"e{j}" for j in range(len(exits))],
        "signs": [[10.0, 10.0, 0.0, 1.0, 0.0]], "sign_ids": ["s0"],
        "sign_targets": [0],
    }


# --- F2 布局:测地列的位置 ---------------------------------------------------

def test_geo_columns_sit_before_intent():
    """意图必须仍是最后 max_exits 列 —— static_only_nodes 靠这个切片清零。"""
    c = _cells()
    g = cells_to_graph(c, geo=True)
    assert g["nodes"].shape[1] == cell_node_feat_dim(MAX_EXITS, geo=True)
    assert GEO_COL0 + MAX_EXITS + MAX_EXITS + 1 == g["nodes"].shape[1]  # +1 compliance(T2)
    nc = g["n_cell_nodes"]
    g["nodes"][:nc, GEO_COL0:GEO_COL0 + MAX_EXITS] = 0.7
    g["nodes"][:nc, -MAX_EXITS - 1:-1] = 0.9  # 意图块紧贴 compliance 列之前(T2)
    st = static_only_nodes(g)
    assert np.allclose(st[:nc, GEO_COL0:GEO_COL0 + MAX_EXITS], 0.7), \
        "测地列被 static_only_nodes 清零了 —— 列顺序错位"
    assert np.allclose(st[:nc, -MAX_EXITS - 1:-1], 0.0), "意图列没被清零"
    assert np.allclose(st[:nc, -1], g["nodes"][:nc, -1]), "compliance 条件列应存活于 ctx(T2 语义)"


def test_geo_off_keeps_legacy_dim():
    assert cell_node_feat_dim(MAX_EXITS, geo=False) == 3 + 2 + 6 + MAX_EXITS + 1
    g = cells_to_graph(_cells(), geo=False)
    assert g["nodes"].shape[1] == cell_node_feat_dim(MAX_EXITS)


def test_geo_static_under_action_change():
    """测地距离是几何量,换动作不能让它变。"""
    c = _cells()
    a = cells_to_graph(c, geo=True)["nodes"][:, GEO_COL0:GEO_COL0 + MAX_EXITS]
    c2 = dict(c, sign_targets=[0])
    b = cells_to_graph(c2, geo=True)["nodes"][:, GEO_COL0:GEO_COL0 + MAX_EXITS]
    assert np.allclose(a, b)


# --- F2 数值:Dijkstra 真的绕墙 ---------------------------------------------

def test_geodesic_grows_along_row():
    nz, nx = 1, 8
    gd = geodesic_to_exits(_cells(nz, nx, exits=((2.5, 2.5),)))
    d = gd[:, 0]
    assert d[0] == pytest.approx(0.0)
    assert np.all(np.diff(d) > 0.0), "同一行上距离应单调递增"
    assert d[3] == pytest.approx(3 * 5.0, rel=1e-4)


def test_partition_forces_detour():
    """一道竖隔断把第 3 列切断,只能绕行 -> 被挡住的行距离必须变大。"""
    nz, nx = 4, 8
    base = geodesic_to_exits(_cells(nz, nx, exits=((2.5, 2.5),)))[:, 0]
    walls = [(iz * nx + 2, 0) for iz in range(nz - 1)]      # 留最下一行做绕口
    cut = geodesic_to_exits(_cells(nz, nx, walls=walls, exits=((2.5, 2.5),)))[:, 0]
    blocked = [iz * nx + 4 for iz in range(nz - 1)]
    assert np.all(cut[blocked] > base[blocked] + 1e-3), "隔断没有让绕行距离变大"
    assert np.isfinite(cut[blocked]).all(), "留了绕口却算成不可达"
    # 绕口所在那一行本来就走这条路,距离不该变 —— 变了说明算的不是最短路
    open_row = (nz - 1) * nx + 4
    assert cut[open_row] == pytest.approx(base[open_row], rel=1e-6)


def test_fully_sealed_is_unreachable():
    nz, nx = 2, 6
    walls = [(iz * nx + 2, 0) for iz in range(nz)]          # 整列封死
    gd = geodesic_to_exits(_cells(nz, nx, walls=walls, exits=((2.5, 2.5),)))
    assert not np.isfinite(gd[4, 0]), "封死了还算出有限距离"
    f = geodesic_features(_cells(nz, nx, walls=walls, exits=((2.5, 2.5),)))
    assert f["geo_reachable_frac"] < 1.0


def test_geo_node_feat_normalized_and_unreachable_is_one():
    nz, nx = 2, 6
    walls = [(iz * nx + 2, 0) for iz in range(nz)]
    f = geodesic_node_feat(_cells(nz, nx, walls=walls, exits=((2.5, 2.5),)),
                           MAX_EXITS)
    assert f.shape == (nz * nx, MAX_EXITS)
    assert f.min() >= 0.0 and f.max() <= 1.0
    assert f[4, 0] == pytest.approx(1.0), "不可达应取最远值 1.0"
    assert f[:, 1:].min() == pytest.approx(1.0), "没有的出口列应填 1.0"


def test_geo_cache_returns_same_values_for_same_layout():
    from station_rl.geodesic import geodesic_to_exits_cached
    c = _cells(walls=[(3, 0)])
    a = geodesic_to_exits_cached(c)
    b = geodesic_to_exits_cached(_cells(walls=[(3, 0)]))
    assert np.allclose(a, b, equal_nan=True)
    # 换了几何必须**不**命中缓存。用整列封死(仅多加一道相邻的墙并不改变最短路
    # —— 绕行路径原样存在,那种"值相同"是正确结果,不能当缓存命中的证据)。
    nz, nx = 4, 8
    sealed = [(iz * nx + 2, 0) for iz in range(nz)]
    d = geodesic_to_exits_cached(_cells(nz, nx, walls=sealed))
    assert not np.allclose(a, d, equal_nan=True)


# --- F1 保尺度池化 -----------------------------------------------------------

def _rgcn_batch(n_nodes, feat_dim, seed=0):
    rng = np.random.default_rng(seed)
    nodes = rng.normal(size=(1, n_nodes, feat_dim)).astype(np.float32)
    return {"nodes": nodes, "mask": np.ones((1, n_nodes), bool),
            "edge_index": np.zeros((2, 0), np.int64),
            "edge_type": np.zeros(0, np.int64),
            "edge_weight": np.zeros(0, np.float32)}


def test_layernorm_pooling_is_near_blind_to_node_count():
    """基线行为的证据:LN(N·v̄) ≈ LN(v̄)。

    不是**精确**相等 —— LayerNorm 有 eps,`(x-μ)/√(σ²+eps)` 只在 eps→0 时才严格
    正标量不变。实测 N=1 vs N=5 的相对差 ~7e-4(0.07%)。这个量级本身值得记着:
    实测 c 布局半的跨布局间距只有其模长的 0.8%,同一量级 —— 现存的那点布局信号
    有可能部分就是这个 eps 残差,不能当成"拓扑学到了一点"。
    """
    torch.manual_seed(0)
    enc = CellRGCN(4, 8, keep_scale=False).eval()
    one = np.ones((1, 1, 4), np.float32)
    mk = lambda n: {"nodes": np.repeat(one, n, axis=1),
                    "mask": np.ones((1, n), bool),
                    "edge_index": np.zeros((2, 0), np.int64),
                    "edge_type": np.zeros(0, np.int64),
                    "edge_weight": np.zeros(0, np.float32)}
    with torch.no_grad():
        p1, _ = enc(mk(1))
        p5, _ = enc(mk(5))
    rel = float((p1 - p5).norm() / p1.norm())
    assert rel < 5e-3, f"尺度不变性假设变了(相对差 {rel:.2e}),F1 的立论要重写"
    assert rel > 0.0, "完全相等反而奇怪:LayerNorm 的 eps 应留下微小残差"


def test_keep_scale_pooling_sees_node_count():
    torch.manual_seed(0)
    enc = CellRGCN(4, 8, keep_scale=True).eval()
    one = np.ones((1, 1, 4), np.float32)
    mk = lambda n: {"nodes": np.repeat(one, n, axis=1),
                    "mask": np.ones((1, n), bool),
                    "edge_index": np.zeros((2, 0), np.int64),
                    "edge_type": np.zeros(0, np.int64),
                    "edge_weight": np.zeros(0, np.float32)}
    with torch.no_grad():
        p1, _ = enc(mk(1))
        p5, _ = enc(mk(5))
    assert not torch.allclose(p1, p5, atol=1e-3), "保尺度池化仍看不到节点数"


def test_keep_scale_ignores_padding():
    """批内零填充不能被当成真节点计数。"""
    torch.manual_seed(0)
    enc = CellRGCN(4, 8, keep_scale=True).eval()
    nodes = np.zeros((1, 6, 4), np.float32)
    nodes[0, :3] = 1.0
    padded = {"nodes": nodes, "mask": np.array([[1, 1, 1, 0, 0, 0]], bool),
              "edge_index": np.zeros((2, 0), np.int64),
              "edge_type": np.zeros(0, np.int64),
              "edge_weight": np.zeros(0, np.float32)}
    tight = {"nodes": nodes[:, :3], "mask": np.ones((1, 3), bool),
             "edge_index": np.zeros((2, 0), np.int64),
             "edge_type": np.zeros(0, np.int64),
             "edge_weight": np.zeros(0, np.float32)}
    with torch.no_grad():
        a, _ = enc(padded)
        b, _ = enc(tight)
    assert torch.allclose(a, b, atol=1e-5)


# --- 两项与模型的接线 --------------------------------------------------------

@pytest.mark.parametrize("keep_scale,geo", [(False, False), (True, False),
                                            (False, True), (True, True)])
def test_model_runs_under_all_flag_combos(keep_scale, geo):
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=8, c_dim=8, pool_keep_scale=keep_scale,
                        geo_feat=geo)
    cells = _cells(exits=((2.5, 2.5), (37.5, 17.5)))
    sb, cb = build_batch([cells], [np.array([0])], geo=geo)
    z = wm.encode_state(sb)
    c, _ = wm.encode_ctx(cb)
    z1, r, v, d = wm.step(z, c)
    assert z1.shape == (1, 8) and c.shape == (1, 8)
    assert torch.isfinite(z1).all() and torch.isfinite(r).all()


def test_geo_flag_mismatch_is_loud_not_silent():
    """模型开了 geo、批没开(或反过来)必须报错,不能静默错算。"""
    wm = CellWorldModel(z_dim=8, c_dim=8, geo_feat=True)
    sb, cb = build_batch([_cells()], [np.array([0])], geo=False)
    with pytest.raises(RuntimeError):
        wm.encode_state(sb)


def test_ckpt_roundtrip_restores_flags(tmp_path):
    from station_rl.cell_world_model import load_cell_wm
    wm = CellWorldModel(z_dim=8, c_dim=8, pool_keep_scale=True, geo_feat=True)
    p = tmp_path / "wm.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "pool_keep_scale": True, "geo_feat": True}, p)
    got = load_cell_wm(str(p))
    assert got.pool_keep_scale and got.geo_feat

    legacy = CellWorldModel(z_dim=8, c_dim=8)
    p2 = tmp_path / "legacy.pt"
    torch.save(legacy.state_dict(), p2)
    old = load_cell_wm(str(p2), z_dim=8)
    assert not old.pool_keep_scale and not old.geo_feat


# --- 噪声下界 / α ------------------------------------------------------------

def test_noise_floor_is_one_when_all_variation_is_within_group():
    from station_rl.train_cell_wm import noise_floor
    rng = np.random.default_rng(0)
    cum = rng.normal(size=(20, 3))
    groups = np.array(["a"] * 20)          # 全部同组 -> 组内方差 = 总方差
    nf, n = noise_floor(cum, groups)
    assert n == 20
    assert np.allclose(nf, 1.0, atol=0.15)


def test_noise_floor_is_small_when_groups_are_tight():
    from station_rl.train_cell_wm import noise_floor
    cum = np.array([[0.0], [0.01], [10.0], [10.01]])
    groups = np.array(["a", "a", "b", "b"])
    nf, n = noise_floor(cum, groups)
    assert n == 4 and nf[0] < 0.01


def test_noise_floor_needs_repeats():
    from station_rl.train_cell_wm import noise_floor
    nf, n = noise_floor(np.arange(6.0).reshape(3, 2),
                        np.array(["a", "b", "c"]))
    assert n == 0 and np.isnan(nf).all()
