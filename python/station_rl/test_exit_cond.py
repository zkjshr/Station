# python/station_rl/test_exit_cond.py
"""G11 实验 A(--exit-cond,出口条件化解码头)的回归与性质测试。

锁定四条:
1. flag 默认关,关闭时 decode_exits 与 G10 逐位一致(输入维度、参数形状、输出值);
2. 显式协变量通道真实接线(宽度/位置/容量进输入端,两个输出通道同等受条件化);
3. 置换等变 + 出口数可变(R1/R3 不破);
4. 协变量只取自 ctx 静态图 —— 动态列(排队/吞吐)变化不得影响读出。
"""
import numpy as np
import torch

from station_rl.cell_state import (EXIT_WIDTH_COL, POS_COLS, cells_to_graph,
                                   collate_cell_graphs, set_action_edges,
                                   static_only_nodes)
from station_rl.cell_world_model import (CellWorldModel, build_batch,
                                         unroll_loss, load_cell_wm)
from station_rl.test_cell_state import make_cells


def _cells_distinct_exits(ne=3, n_signs=2):
    """出口宽度/位置互不相同(否则置换/协变量测试观测不到差异)。"""
    c = make_cells(ne=ne, n_signs=n_signs)
    for j in range(ne):
        c["exits"][j] = [-5.0 + 4.0 * j, 1.0 * j, 1.0 + 1.5 * j, 0.1, 0.2, 0.01]
    return c


def _ctx_of(cells_list, actions_list):
    return build_batch(cells_list, actions_list)[1]


def test_flag_off_bitwise_identical():
    """exit_cond 默认关:exit_mlp 输入维度与输出值和旧路径逐位一致。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    assert not wm.exit_cond
    H = 16 // 2
    assert wm.exit_mlp[0].in_features == 16 + H          # 旧: [z, h_exit]
    c = _cells_distinct_exits(ne=3)
    _, cb = build_batch([c], [[0, 1]])
    torch.manual_seed(1)
    z = torch.randn(1, 16)
    _, h = wm.encode_ctx(cb)
    out = wm.decode_exits(z, h, cb)
    # 手工复现旧路径:MLP([z, h_exit])
    ei = torch.as_tensor(cb["exit_idx"])
    he = h.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
    ref = wm.exit_mlp(torch.cat([z.unsqueeze(1).expand(-1, he.shape[1], -1), he],
                                dim=-1))
    assert torch.equal(out, ref)


def test_exit_cond_input_dim_and_ckpt_roundtrip(tmp_path):
    """开 flag 后输入 +4 维;ckpt 带 flag,load_cell_wm 不靠调用方传对。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cond=True)
    assert wm.exit_mlp[0].in_features == 16 + 8 + 4
    p = tmp_path / "cell_wm.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 16, "c_dim": 16,
                "exit_head": True, "exit_cond": True}, p)
    wm2 = load_cell_wm(str(p))
    assert wm2.exit_cond and wm2.exit_mlp[0].in_features == 28
    # 旧 ckpt(无 exit_cond 键)必须仍能载,且默认关
    torch.save({"state_dict": CellWorldModel(
        z_dim=16, c_dim=16, exit_head=True).state_dict(),
        "z_dim": 16, "c_dim": 16, "exit_head": True}, p)
    wm3 = load_cell_wm(str(p))
    assert not wm3.exit_cond and wm3.exit_mlp[0].in_features == 24


def test_explicit_channel_wiring():
    """把 z/h 两块的输入权重清零:输出只由显式协变量决定。

    这锁住「协变量真的进了输入端」——宽度不同的两个出口必须读出不同值,
    且与 z 无关(z 通道被零化)。
    """
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cond=True)
    with torch.no_grad():
        wm.exit_mlp[0].weight[:, :16 + 8] = 0.0          # 只留 4 维协变量通道
    c = _cells_distinct_exits(ne=3)
    cb = _ctx_of([c], [[0, 1]])
    _, h = wm.encode_ctx(cb)
    out = wm.decode_exits(torch.zeros(1, 16), h, cb)
    # 三个出口宽度/位置都不同 -> 读出两通道都必须两两不同
    for ch in range(2):
        v = out[0, :, ch]
        assert abs(float(v[0]) - float(v[1])) > 1e-5
        assert abs(float(v[0]) - float(v[2])) > 1e-5
    # 换掉 z:输出逐位不变(z 通道已零化,动态状态不可能泄漏进读出)
    out2 = wm.decode_exits(torch.randn(1, 16), h, cb)
    assert torch.allclose(out, out2, atol=1e-6)


def test_permutation_equivariance_and_variable_exits():
    """置换出口节点编号 -> 逐出口读出跟着置换;批内出口数不同 -> 形状自适应。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cond=True)
    c = _cells_distinct_exits(ne=3)
    g = set_action_edges(cells_to_graph(c), [0, 1])
    g["static_nodes"] = static_only_nodes(g)
    e0, e1 = g["exit_slice"]
    # 交换出口 0 与 2 的节点行(出口块内置换,slice 不变)
    perm = np.arange(g["nodes"].shape[0])
    perm[e0], perm[e0 + 2] = perm[e0 + 2], perm[e0]
    inv = np.argsort(perm)
    gp = dict(g)
    gp["nodes"] = g["nodes"][perm]
    gp["static_nodes"] = g["static_nodes"][perm]
    gp["edge_index"] = inv[g["edge_index"]]
    b0 = collate_cell_graphs([g], "static_nodes")
    b1 = collate_cell_graphs([gp], "static_nodes")
    z = torch.randn(1, 16, dtype=torch.float32)
    _, h0 = wm.encode_ctx(b0)
    _, h1 = wm.encode_ctx(b1)
    o0 = wm.decode_exits(z, h0, b0)[0]
    o1 = wm.decode_exits(z, h1, b1)[0]
    assert torch.allclose(o0[0], o1[2], atol=1e-5)       # 出口 0 <-> 槽位 2
    assert torch.allclose(o0[2], o1[0], atol=1e-5)
    assert torch.allclose(o0[1], o1[1], atol=1e-5)
    # 变长:ne=2 与 ne=5 同批,读出宽度 = 批内最大出口数,且不崩
    cb = _ctx_of([_cells_distinct_exits(ne=2), _cells_distinct_exits(ne=5)],
                 [[0, 1], [0, 1]])
    _, hb = wm.encode_ctx(cb)
    ob = wm.decode_exits(torch.randn(2, 16), hb, cb)
    assert ob.shape == (2, 5, 2) and torch.isfinite(ob).all()


def test_dynamic_columns_do_not_leak_into_decode():
    """同一布局、出口排队/吞吐真值不同 -> ctx 读出必须逐位相同(静态图盲于状态)。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cond=True)
    a = _cells_distinct_exits(ne=3)
    b = _cells_distinct_exits(ne=3)
    b["exits"] = [[r[0], r[1], r[2], 0.9, 0.8, 0.5] for r in b["exits"]]
    assert not np.array_equal(cells_to_graph(a)["nodes"],
                              cells_to_graph(b)["nodes"])   # 状态确实不同
    cb_a = _ctx_of([a], [[0, 1]])
    cb_b = _ctx_of([b], [[0, 1]])
    z = torch.randn(1, 16)
    _, ha = wm.encode_ctx(cb_a)
    _, hb = wm.encode_ctx(cb_b)
    assert torch.equal(wm.decode_exits(z, ha, cb_a), wm.decode_exits(z, hb, cb_b))


def test_unroll_loss_runs_with_exit_cond():
    """exit_cond 模型走完整 unroll_loss(含 l_exit/l_exit_roll)并反传。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cond=True)
    B, k = 2, 2
    steps, inv_ctx = [], []
    from station_rl.cell_world_model import build_actionfree_ctx
    for t in range(k + 1):
        cl = [_cells_distinct_exits(ne=3) for _ in range(B)]
        for i, c in enumerate(cl):
            c["density"] = np.full(12, 0.5 * (t + i), np.float32)
        acts = [[0, 1] for _ in range(B)]
        steps.append(build_batch(cl, acts))
        inv_ctx.append(build_actionfree_ctx(cl))
    actions = torch.zeros(B, k, 2, dtype=torch.long)
    batch = {"steps": steps, "inv_ctx": inv_ctx, "actions": actions,
             "rewards": torch.randn(B, k), "dones": torch.zeros(B, k)}
    out = unroll_loss(wm, batch, k, lambdas={"exit": 0.2, "exit_roll": 0.2})
    out["loss"].backward()
    g = wm.exit_mlp[0].weight.grad
    assert g is not None and torch.isfinite(g).all()
    # 协变量通道的梯度必须非零 —— 监督确实经过新通道
    assert float(g[:, 16 + 8:].abs().sum()) > 0.0
