# python/station_rl/test_f3_multiscale.py
"""F3(加深 + 多尺度粗网格)的机制测试。

台账:docs/superpowers/plans/2026-08-15-wm-layout-channel-fixpack.md §6

这里测的不是"最终指标变好了",而是**这条路通不通**:
  1. 粗化结构本身对不对(块划分、批内不串台、填充节点被排除、墙=缺块);
  2. 感受野真的变大了 —— 同一个远处扰动,单尺度传不到、粗化传得到;
  3. flag 关闭时逐位等价于旧模型(默认路径不被污染);
  4. flag 记进 ckpt 且能原样载回(有效代码不会在下一轮被漏掉)。
"""
from __future__ import annotations

import numpy as np
import torch

from station_rl.cell_state import (cells_to_graph, coarse_structure,
                                   collate_cell_graphs)
from station_rl.cell_world_model import (CellWorldModel, build_batch,
                                         load_cell_wm)


def _cells(nz=8, nx=16, seal_col=None, n_exits=2):
    n = nz * nx
    walk = np.ones(n, np.float32)
    conn = np.ones((n, 2), np.float32)
    if seal_col is not None:
        for iz in range(nz):
            conn[iz * nx + seal_col, 0] = 0.0      # 竖墙:整列的 +x 方向断开
    return {
        "grid": {"nz": nz, "nx": nx, "ox": 0.0, "oz": 0.0, "cell": 5.0,
                 "size_x": nx * 5.0, "size_z": nz * 5.0},
        "density": np.zeros(n, np.float32), "speed": np.zeros(n, np.float32),
        "vx": np.zeros(n, np.float32), "vz": np.zeros(n, np.float32),
        "walkable": walk, "connect": conn.reshape(-1),
        "intent": np.zeros((n, n_exits), np.float32).reshape(-1),
        "exit_ids": [f"e{i}" for i in range(n_exits)],
        "exits": [[5.0 + 20.0 * i, 5.0, 3.0, 0.0, 0.0, 0.0]
                  for i in range(n_exits)],
        "sign_ids": ["s0"], "signs": [[10.0, 10.0, 0.0, 1.0, 0.0]],
        "sign_targets": [0],
        "evacuated_ratio": 0.0, "time_norm": 0.0,
    }


def _batch(cells_list):
    return collate_cell_graphs([cells_to_graph(c) for c in cells_list])


# --- 1. 粗化结构 ------------------------------------------------------------

def test_coarse_blocks_partition_the_grid():
    b = _batch([_cells(nz=8, nx=16)])
    block, n_blocks, cedge = coarse_structure(b["grid_iz"], b["grid_ix"], 4)
    iz, ix = b["grid_iz"].reshape(-1), b["grid_ix"].reshape(-1)
    ok = iz >= 0
    # 同一块内的节点,网格坐标必须落在同一个 4×4 方格里
    for blk in np.unique(block[ok]):
        m = (block == blk) & ok
        assert iz[m].max() // 4 == iz[m].min() // 4
        assert ix[m].max() // 4 == ix[m].min() // 4
    # 8×16 / 4 = 2×4 = 8 块,全部有节点
    assert len(np.unique(block[ok])) == 8
    assert n_blocks == 8


def test_padding_nodes_get_no_block():
    """填充节点必须是 -1 —— 并进 (0,0) 块会让左上角表征被零污染。"""
    b = _batch([_cells(nz=4, nx=4), _cells(nz=8, nx=16)])
    block, _, _ = coarse_structure(b["grid_iz"], b["grid_ix"], 4)
    block = block.reshape(b["grid_iz"].shape)
    n_small = int(b["mask"][0].sum())
    assert (block[0, n_small:] == -1).all()
    assert (block[0, :n_small] >= 0).all()


def test_blocks_do_not_leak_across_batch_samples():
    b = _batch([_cells(nz=8, nx=16), _cells(nz=8, nx=16)])
    block, _, cedge = coarse_structure(b["grid_iz"], b["grid_ix"], 4)
    block = block.reshape(b["grid_iz"].shape)
    s0 = set(np.unique(block[0][block[0] >= 0]).tolist())
    s1 = set(np.unique(block[1][block[1] >= 0]).tolist())
    assert not (s0 & s1), "两个样本共用了粗块编号 —— 布局会互相串信息"
    # 粗边也不能跨样本
    for u, v in zip(*cedge):
        assert (u in s0) == (v in s0)


def test_wall_shows_up_as_missing_coarse_block():
    """整块不可通行 -> 细节点被 drop -> 粗图上缺一块。这就是拓扑信号。"""
    c = _cells(nz=8, nx=16)
    w = c["walkable"].copy()
    for iz in range(4, 8):
        for ix in range(4, 8):
            w[iz * 16 + ix] = 0.0
    c["walkable"] = w
    b = _batch([c])
    block, _, _ = coarse_structure(b["grid_iz"], b["grid_ix"], 4)
    present = set(np.unique(block[block >= 0]).tolist())
    missing = (1) * 4 + 1          # 粗坐标 (bz=1, bx=1) -> 1*4+1
    assert missing not in present
    assert len(present) == 7


def test_coarse_k_1_is_one_block_per_cell():
    """k=1 -> 每个单元自成一块。出口/牌节点沿用所在格,不额外产生块。"""
    g = cells_to_graph(_cells(nz=4, nx=4))
    b = collate_cell_graphs([g])
    block, _, _ = coarse_structure(b["grid_iz"], b["grid_ix"], 1)
    ok = block >= 0
    assert len(np.unique(block[ok])) == g["n_cell_nodes"] == 16
    assert int(ok.sum()) == g["nodes"].shape[0]      # 19:含 2 出口 + 1 牌


# --- 2. 感受野 --------------------------------------------------------------

def _perturb_far_corner(cells):
    """把远角落的密度改掉,看这个改动能不能传到近处的牌节点。"""
    out = dict(cells)
    d = cells["density"].copy()
    nz, nx = cells["grid"]["nz"], cells["grid"]["nx"]
    for iz in range(nz - 2, nz):
        for ix in range(nx - 2, nx):
            d[iz * nx + ix] = 4.0
    out["density"] = d
    return out

def _long_corridor(nz=4, nx=40, n_exits=2):
    """20 m × (nx·5) m 长走廊,牌与两个出口**都在左端**,sign_targets=-1。

    为什么出口不放右端、动作边必须断开:牌—出口是一条边,出口又连到它最近的
    格。把出口放在场地另一头,就等于在图上开了一条**长程捷径** —— 实测 6 层
    在 39 跳的走廊上也能读到远端扰动(1.8e-5),量到的是捷径而不是感受野。
    这类"夹具自己漏了个后门"的错误会让一次无效修复看起来有效,是台账里 C 类
    失败(归因错)的典型来源。
    """
    n = nz * nx
    return {
        "grid": {"nz": nz, "nx": nx, "ox": 0.0, "oz": 0.0, "cell": 5.0,
                 "size_x": nx * 5.0, "size_z": nz * 5.0},
        "density": np.zeros(n, np.float32), "speed": np.zeros(n, np.float32),
        "vx": np.zeros(n, np.float32), "vz": np.zeros(n, np.float32),
        "walkable": np.ones(n, np.float32),
        "connect": np.ones(n * 2, np.float32),
        "intent": np.zeros(n * n_exits, np.float32).reshape(-1),
        "exit_ids": [f"e{i}" for i in range(n_exits)],
        "exits": [[5.0, 5.0, 5.0, 0.0, 0.0, 0.0],
                  [5.0, 15.0, 5.0, 0.0, 0.0, 0.0]],
        "sign_ids": ["s0"], "signs": [[5.0, 5.0, 0.0, 1.0, 0.0]],
        "sign_targets": [-1],
        "evacuated_ratio": 0.0, "time_norm": 0.0,
    }


def _sign_repr(model, cells):
    b = collate_cell_graphs([cells_to_graph(cells)])
    with torch.no_grad():
        h, B, N = model.ctx_enc.nodes(b)
    idx = int(b["sign_idx"][0, 0])
    return h[idx].numpy()


def test_coarse_layer_enlarges_receptive_field():
    """**层数相同**时:单尺度传不到远角,粗化传得到。

    长走廊 4×40 (20 m × 200 m),牌在左端 (ix=0),扰动在右端 (ix=38..39),
    细图 38 跳,2 层到不了。k=40 粗图只有 1 列 4 排,牌和扰动都在同一列,
    1 个粗跳就到 —— 2 层够。层数相同,只加粗化,所以量的是感受野。
    """
    base = _long_corridor(nx=40)
    far = _perturb_far_corner(base)
    torch.manual_seed(0)
    flat = CellWorldModel(z_dim=32, c_dim=32, rgcn_layers=2, coarse_k=0)
    torch.manual_seed(0)
    multi = CellWorldModel(z_dim=32, c_dim=32, rgcn_layers=2, coarse_k=40)
    d_flat = np.abs(_sign_repr(flat, base) - _sign_repr(flat, far)).max()
    d_multi = np.abs(_sign_repr(multi, base) - _sign_repr(multi, far)).max()
    # **恰好 0** 才是"结构上到不了";只是很小说明信号衰减,那是另一回事。
    assert d_flat == 0.0, f"单尺度 2 层竟然传到了远端({d_flat}),夹具还有捷径"
    assert d_multi > 0.0, "粗化后远端扰动仍传不到牌节点"


def test_deeper_layers_alone_also_enlarge_receptive_field():
    """加深是另一条独立的路径 —— 与粗化区分开,便于留一消融归因。"""
    base = _long_corridor(nx=10)      # 牌在 ix=0,扰动在 ix=8..9 -> 9~10 跳
    far = _perturb_far_corner(base)
    torch.manual_seed(0)
    deep = CellWorldModel(z_dim=32, c_dim=32, rgcn_layers=12, coarse_k=0)
    torch.manual_seed(0)
    shallow = CellWorldModel(z_dim=32, c_dim=32, rgcn_layers=2, coarse_k=0)
    assert np.abs(_sign_repr(deep, base) - _sign_repr(deep, far)).max() > 0.0
    assert np.abs(_sign_repr(shallow, base) - _sign_repr(shallow, far)).max() == 0.0
    # 加深的代价:覆盖 L 米场地要 L/5 层(160 m -> 32 层);粗化只要 L/(5k) 层。
    # 这条不等式是选 F3 两个 flag 相对权重的依据。


# --- 3. 默认路径不被污染 ----------------------------------------------------

def test_defaults_are_bitwise_identical_to_pre_f3_model():
    cells = _cells()
    torch.manual_seed(0)
    a = CellWorldModel(z_dim=32, c_dim=32)
    torch.manual_seed(0)
    b = CellWorldModel(z_dim=32, c_dim=32, rgcn_layers=2, coarse_k=0)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert not any("c_msg" in k or "c_out" in k for k in a.state_dict())
    ca, _ = a.encode_ctx(build_batch([cells], [[0]])[1])
    cb, _ = b.encode_ctx(build_batch([cells], [[0]])[1])
    assert torch.equal(ca, cb)


def test_coarse_without_grid_meta_is_loud_not_silent():
    """手搭 batch 少了 grid_iz 时必须报错 —— 静默退化会伪造'粗化无效'的结论。"""
    cells = _cells()
    batch = build_batch([cells], [[0]])[1]
    del batch["grid_iz"]
    m = CellWorldModel(z_dim=32, c_dim=32, coarse_k=4)
    try:
        m.encode_ctx(batch)
    except KeyError as e:
        assert "grid_iz" in str(e)
    else:
        raise AssertionError("缺 grid_iz 却静默跑通了")


def test_coarse_result_is_invariant_to_batch_padding():
    """把同一个布局与一个更大的布局同批,它的 c 不能变(填充不参与粗化)。"""
    small, big = _cells(nz=4, nx=8), _cells(nz=8, nx=16)
    torch.manual_seed(0)
    m = CellWorldModel(z_dim=32, c_dim=32, coarse_k=4)
    with torch.no_grad():
        c_alone, _ = m.encode_ctx(build_batch([small], [[0]])[1])
        c_mixed, _ = m.encode_ctx(build_batch([small, big], [[0], [0]])[1])
    assert torch.allclose(c_alone[0], c_mixed[0], atol=1e-5)


# --- 4. ckpt 往返 -----------------------------------------------------------

def test_ckpt_roundtrip_keeps_f3_flags(tmp_path):
    m = CellWorldModel(z_dim=32, c_dim=32, pool_keep_scale=True,
                       rgcn_layers=4, coarse_k=4)
    p = tmp_path / "wm.pt"
    torch.save({"state_dict": m.state_dict(), "z_dim": 32, "c_dim": 32,
                "pool_keep_scale": True, "geo_feat": False,
                "rgcn_layers": 4, "coarse_k": 4}, p)
    back = load_cell_wm(str(p), z_dim=32)
    assert back.rgcn_layers == 4 and back.coarse_k == 4
    assert back.pool_keep_scale is True
    assert len(back.ctx_enc.upd) == 4


def test_legacy_ckpt_defaults_to_no_f3(tmp_path):
    m = CellWorldModel(z_dim=32, c_dim=32)
    p = tmp_path / "old.pt"
    torch.save(m.state_dict(), p)
    back = load_cell_wm(str(p), z_dim=32)
    assert back.coarse_k == 0 and back.rgcn_layers == 2


# --- 5. 评测尺子本身(S0 抓到的抽样噪声) ------------------------------------

def test_eval_defaults_to_full_coverage_not_subsampling():
    """留出格评测默认必须**全量**,不许抽样。

    S0 实测:每窗口抽 16 条(L_geom 共 100 条)把 seed 抖动带宽从 0.53 放大到
    2.68,而任何候选修复的效应量都在 0.05~0.3 —— 尺子的噪声盖住了被测量。
    F1 曾据此被判"有效"(0.856 vs 1.068),全量复测后两臂 0.99 vs 1.03,无差别。
    这一项防的是有人为了跑快把默认改回抽样。
    """
    import inspect

    from station_rl import train_cell_wm as tcw
    from station_rl import wm_diag_levels as wdl
    for fn in (wdl.cumulative_pairs, tcw.cumulative_metrics):
        d = inspect.signature(fn).parameters["n_rows"].default
        assert d == 0, f"{fn.__name__} 的 n_rows 默认变回了抽样({d})"


# ---------------------------------------------------------------- 探针量具口径
def test_probe_split_defaults_to_layout_not_sample():
    """量具回归:探针默认必须按布局分折。

    按样本对半切时,布局内常数标签(geo_mean/n_cells/area)可被"认出布局身份"冒充,
    2026-08-15 实测 F3 的 acc 与 R² 同步涨 4 倍。默认值退回 sample 就会重现该假阳。
    """
    import inspect
    from station_rl import wm_probe_c as wpc
    src = inspect.getsource(wpc.main)
    assert '"layout", "sample"' in src or "'layout', 'sample'" in src
    assert 'default="layout"' in src, "--probe-split 默认值不是 layout"


def test_folds_by_layout_no_layout_crosses_the_split():
    """同一布局的样本不能同时出现在训练折和测试折 —— 否则常数标签直接泄漏。"""
    from station_rl.wm_probe_c import _folds_by_layout
    groups = np.array([f"L{i // 5}" for i in range(40)])   # 8 个布局 × 5 样本
    folds = _folds_by_layout(groups, n_folds=4, seed=0)
    assert len(folds) == 4
    seen_te = set()
    for tr, te in folds:
        assert len(te) > 0 and len(tr) > 0
        gt, ge = set(groups[tr].tolist()), set(groups[te].tolist())
        assert not (gt & ge), f"布局跨折泄漏: {gt & ge}"
        seen_te |= ge
    assert seen_te == set(groups.tolist()), "有布局从未进过测试折"


def test_probe_r2_constant_within_layout_label_collapses_under_layout_split():
    """构造性验证:c 只编码布局身份时,按样本切 R² 高、按布局切 R² 不高。"""
    from station_rl.wm_probe_c import probe_r2
    rng = np.random.default_rng(0)
    nL, per = 8, 20
    groups = np.array([f"L{i}" for i in range(nL) for _ in range(per)])
    X = np.zeros((nL * per, nL))                      # one-hot 身份,别的什么都没有
    for i in range(nL * per):
        X[i, i // per] = 1.0
    X += 0.01 * rng.standard_normal(X.shape)
    y = np.repeat(rng.standard_normal(nL), per)       # 布局内常数标签
    r_sample = probe_r2(X, y, lam=1e-3)
    r_layout = probe_r2(X, y, lam=1e-3, groups=groups, n_folds=4)
    assert r_sample > 0.9, r_sample
    assert r_layout < 0.2, f"按布局切也读出来了({r_layout:.3f}),分折没生效"
