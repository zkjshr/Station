# python/station_rl/test_cell_state.py
"""cell_state 的两种视图 + 动作边。用合成 cells 夹具,不需要跑 Godot。"""
import numpy as np
import pytest

from station_rl.cell_state import (MAX_EXITS, CELL_BASE_CHANNELS, n_channels,
                                   cells_to_raster, collate_rasters,
                                   cells_to_graph, parse_cells,
                                   cell_node_feat_dim, REL_CELL_CELL,
                                   REL_SIGN_EXIT, REL_EXIT_SIGN,
                                   EXIT_QUEUE_NPZ_COL, EXIT_EVAC_NPZ_COL,
                                   EXIT_THR_NPZ_COL, EXIT_QUEUE_COL,
                                   EXIT_EVAC_COL, EXIT_THR_COL)


def make_cells(nx=4, nz=3, ne=2, n_signs=2, wall_col=2):
    """4×3 网格,wall_col 整列不可通行 —— 把网格切成左右两半。"""
    n = nx * nz
    walk = np.ones(n, np.float32)
    dens = np.zeros(n, np.float32)
    intent = np.zeros((n, ne), np.float32)
    for iz in range(nz):
        walk[iz * nx + wall_col] = 0.0
    dens[0] = 10.0                      # ped/m²
    intent[0] = [1.0] + [0.0] * (ne - 1)
    return {
        "grid": {"nx": nx, "nz": nz, "cell": 5.0, "ox": -nx * 2.5,
                 "oz": -nz * 2.5, "size_x": nx * 5.0, "size_z": nz * 5.0},
        "exit_ids": [f"exit_{i}" for i in range(ne)],
        "sign_ids": [f"sign_{i}" for i in range(n_signs)],
        "density": dens, "speed": np.full(n, 1.5, np.float32),
        "vx": np.full(n, -1.5, np.float32), "vz": np.zeros(n, np.float32),
        "intent": intent.reshape(-1), "walkable": walk,
        "exits": [[-nx * 2.5 + 1.0, 0.0, 4.0, 0.1, 0.2, 0.01] for _ in range(ne)],
        "signs": [[0.0, 0.0, 0.0, 1.0, 2.5] for _ in range(n_signs)],
        "sign_targets": [0, ne - 1][:n_signs],
        "evacuated_ratio": 0.2, "time_norm": 0.5,
    }


def test_raw_npz_exit_columns_match_graph_exit_columns():
    c = make_cells(ne=1)
    row = c["exits"][0]
    assert (row[EXIT_QUEUE_NPZ_COL], row[EXIT_EVAC_NPZ_COL],
            row[EXIT_THR_NPZ_COL]) == (0.1, 0.2, 0.01)
    graph = cells_to_graph(c)
    e0, _ = graph["exit_slice"]
    assert graph["nodes"][e0, EXIT_QUEUE_COL] == pytest.approx(0.1)
    assert graph["nodes"][e0, EXIT_EVAC_COL] == pytest.approx(0.2)
    assert graph["nodes"][e0, EXIT_THR_COL] == pytest.approx(0.01)


def test_raster_shape_and_normalization():
    c = make_cells()
    out = cells_to_raster(c)
    assert out["raster"].shape == (n_channels(), 3, 4)
    r = out["raster"]
    assert r[0, 0, 0] == pytest.approx(10.0 / 5.0)   # density / _DENSITY_NORM
    assert r[1, 0, 0] == pytest.approx(1.0)          # speed / _SPEED_NORM
    assert r[2, 0, 0] == pytest.approx(-1.0)         # vx 有符号
    assert np.all(r[5] == 1.0)                       # canvas 全 1
    # 意图零填充到 MAX_EXITS,尾部通道恒 0
    assert r[CELL_BASE_CHANNELS, 0, 0] == pytest.approx(1.0)
    assert np.all(r[CELL_BASE_CHANNELS + 2:] == 0.0)
    assert out["exit_valid"].tolist() == [1, 1] + [0] * (MAX_EXITS - 2)


def test_raster_rowmajor_matches_godot_index():
    """Godot 的 _cell_index 是 iz*nx+ix;reshape(nz,nx) 必须原样对上。"""
    c = make_cells()
    c["density"] = np.arange(12, dtype=np.float32)
    r = cells_to_raster(c)["raster"]
    assert r[0, 1, 2] == pytest.approx((1 * 4 + 2) / 5.0)


def test_walkable_column_becomes_graph_cut():
    """墙列既被丢出节点、也切断 cell-cell 边 —— 图上真出现两个连通块。"""
    c = make_cells()
    g = cells_to_graph(c)
    assert g["n_cell_nodes"] == 3 * 3          # 12 - 3 个墙单元
    ei, et = g["edge_index"], g["edge_type"]
    cc = ei[:, et == REL_CELL_CELL]
    # 只在保留单元间连边,且左半(ix<2)与右半(ix>2)之间无边
    xs = g["nodes"][:g["n_cell_nodes"], 3]
    left = set(np.where(xs < 0)[0].tolist())
    for s, d in cc.T.tolist():
        assert (s in left) == (d in left)


def test_action_is_an_edge_not_a_feature():
    c = make_cells(ne=2, n_signs=2)
    g = cells_to_graph(c)
    e0, _ = g["exit_slice"]
    s0, _ = g["sign_slice"]
    ei, et = g["edge_index"], g["edge_type"]
    act = ei[:, et == REL_SIGN_EXIT].T.tolist()
    assert sorted(act) == sorted([[s0, e0], [s0 + 1, e0 + 1]])
    assert (et == REL_EXIT_SIGN).sum() == 2          # 反向边成对
    # 改动作只改边,节点特征逐位不变(动作没有泄漏进特征)
    c2 = make_cells(ne=2, n_signs=2)
    c2["sign_targets"] = [1, 0]
    g2 = cells_to_graph(c2)
    assert np.array_equal(g["nodes"], g2["nodes"])
    act2 = g2["edge_index"][:, g2["edge_type"] == REL_SIGN_EXIT].T.tolist()
    assert sorted(act2) == sorted([[s0, e0 + 1], [s0 + 1, e0]])
    assert sorted(act) != sorted(act2)


def test_unpointed_sign_has_no_action_edge():
    c = make_cells(n_signs=2)
    c["sign_targets"] = [-1, 1]
    g = cells_to_graph(c)
    assert (g["edge_type"] == REL_SIGN_EXIT).sum() == 1


def test_shape_is_scene_independent():
    """换场景(不同网格 / 出口数 / 牌数)只改节点数,不改任何张量的特征维。"""
    a = cells_to_graph(make_cells(nx=4, nz=3, ne=2, n_signs=2))
    b = cells_to_graph(make_cells(nx=7, nz=5, ne=5, n_signs=3, wall_col=3))
    assert a["nodes"].shape[1] == b["nodes"].shape[1] == cell_node_feat_dim()
    ra = cells_to_raster(make_cells(nx=4, nz=3, ne=2))["raster"]
    rb = cells_to_raster(make_cells(nx=7, nz=5, ne=5))["raster"]
    assert ra.shape[0] == rb.shape[0] == n_channels()


def test_collate_pads_never_resizes():
    ra = cells_to_raster(make_cells(nx=4, nz=3))["raster"]
    rb = cells_to_raster(make_cells(nx=7, nz=5, wall_col=3))["raster"]
    batch = collate_rasters([ra, rb])
    assert batch.shape == (2, n_channels(), 5, 7)
    # 小画布的原始像素逐位保留(没有插值/缩放),画布外 canvas=0
    assert np.array_equal(batch[0, :, :3, :4], ra)
    assert np.all(batch[0, 5, 3:, :] == 0.0) and np.all(batch[0, 5, :, 4:] == 0.0)


def test_too_many_exits_is_loud():
    with pytest.raises(ValueError):
        cells_to_raster(make_cells(ne=MAX_EXITS + 1))


def test_parse_cells_bundles_both_views():
    out = parse_cells(make_cells())
    assert out["raster"].shape[0] == n_channels()
    assert out["graph"]["nodes"].shape[1] == cell_node_feat_dim()
    assert out["scalars"].tolist() == pytest.approx([0.2, 0.5])


def test_connect_channel_overrides_area_as_edge_weight():
    """薄墙:可通行面积全满,但连通度为 0 —— 边必须断在连通度上,不是面积上。"""
    c = make_cells(nx=4, nz=3, wall_col=2)
    c["walkable"] = np.ones(12, np.float32)      # 面积看不出墙
    conn = np.ones((12, 2), np.float32)
    for iz in range(3):                          # ix=1->2 与 2->3 的东向不通
        conn[iz * 4 + 1, 0] = 0.0
        conn[iz * 4 + 2, 0] = 0.0
    c["connect"] = conn.reshape(-1)
    g = cells_to_graph(c)
    assert g["n_cell_nodes"] == 12                # 面积满,一个单元都不丢
    ei, et = g["edge_index"], g["edge_type"]
    xs = g["nodes"][:12, 3]
    left = set(np.where(xs < 0)[0].tolist())      # ix 0,1
    for s, d in ei[:, et == REL_CELL_CELL].T.tolist():
        assert (s in left) == (d in left), "连通度为 0 的方向仍连了边"


def test_connect_detour_becomes_soft_weight():
    c = make_cells(nx=3, nz=1, ne=1, n_signs=1)
    c["walkable"] = np.ones(3, np.float32)
    c["connect"] = np.array([[0.4, 0.0], [1.0, 0.0], [0.0, 0.0]], np.float32).reshape(-1)
    g = cells_to_graph(c)
    ei, et, ew = g["edge_index"], g["edge_type"], g["edge_weight"]
    w = {(s, d): float(x) for (s, d), x in
         zip(ei[:, et == REL_CELL_CELL].T.tolist(), ew[et == REL_CELL_CELL])}
    assert w[(0, 1)] == pytest.approx(0.4) and w[(1, 0)] == pytest.approx(0.4)
    assert w[(1, 2)] == pytest.approx(1.0)


def _cells_with_connect(**kw):
    c = make_cells(**kw)
    nz, nx = int(c["grid"]["nz"]), int(c["grid"]["nx"])
    conn = np.ones((nz * nx, 2), np.float32)
    conn[1, 0] = 0.3
    c["connect"] = conn.reshape(-1)
    return c


def test_pack_unpack_roundtrip_rebuilds_same_graph():
    """存盘再还原必须与直接建图一致 —— 训练期不再走 Godot,这条是那件事的前提。"""
    from station_rl.cell_state import (cells_static, pack_episode_cells,
                                       unpack_cells)
    c = _cells_with_connect(nx=4, nz=3, ne=2, n_signs=2)
    st = cells_static(c)
    pk = pack_episode_cells([c, c], T=3)
    assert pk["raster"].shape == (4, n_channels(), 3, 4)
    assert pk["raster"].dtype == np.float16
    back = unpack_cells(pk["raster"][0], pk["exits"][0], pk["signs"][0],
                        pk["exit_mask"], pk["sign_mask"], st["grid"],
                        st["connect"], c["sign_targets"],
                        exit_ids=c["exit_ids"], sign_ids=c["sign_ids"])
    g0, g1 = cells_to_graph(c), cells_to_graph(back)
    assert np.allclose(g0["nodes"], g1["nodes"], atol=2e-3)   # f16 量化容差
    assert np.array_equal(g0["edge_index"], g1["edge_index"])
    assert np.array_equal(g0["edge_type"], g1["edge_type"])
    assert np.allclose(g0["edge_weight"], g1["edge_weight"], atol=1e-6)


def test_unpack_drops_padding_rows():
    from station_rl.cell_state import (cells_static, pack_episode_cells,
                                       unpack_cells, MAX_SIGNS)
    c = _cells_with_connect(ne=2, n_signs=2)
    st, pk = cells_static(c), pack_episode_cells([c], T=1)
    assert pk["signs"].shape[1] == MAX_SIGNS      # 存的是填充后的
    back = unpack_cells(pk["raster"][0], pk["exits"][0], pk["signs"][0],
                        pk["exit_mask"], pk["sign_mask"], st["grid"],
                        st["connect"], [0, 1] + [0] * (MAX_SIGNS - 2))
    assert len(back["signs"]) == 2 and len(back["exits"]) == 2
    assert back["sign_targets"] == [0, 1]         # 填充列被掩码裁掉
    assert cells_to_graph(back)["nodes"].shape == cells_to_graph(c)["nodes"].shape
