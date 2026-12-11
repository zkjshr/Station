# python/station_rl/test_cell_world_model.py
"""场景通用世界模型的形状/等变/敏感性检查。用合成 cells,不跑 Godot。"""
import numpy as np
import pytest
import torch

from station_rl.cell_state import (MAX_EXITS, cells_to_graph,
                                   collate_cell_graphs, set_action_edges,
                                   static_only_nodes, cell_node_feat_dim)
from station_rl.cell_world_model import (CellWorldModel, build_batch,
                                         unroll_loss, _variance_hinge,
                                         build_actionfree_ctx)
from station_rl.test_cell_state import make_cells


def _batch(cells_list, actions_list):
    return build_batch(cells_list, actions_list)


def test_static_ctx_hides_all_dynamic_columns():
    """c 只准看布局+动作。两个密度/意图完全不同的状态,静态节点矩阵必须逐位相同。"""
    a = make_cells(); b = make_cells()
    b["density"] = np.full(12, 3.0, np.float32)
    b["speed"] = np.zeros(12, np.float32)
    b["vx"] = np.full(12, 0.7, np.float32)
    b["intent"] = np.tile([0.3, 0.7], 12).astype(np.float32)
    b["exits"] = [[r[0], r[1], r[2], 0.9, 0.8, 0.5] for r in a["exits"]]
    b["signs"] = [[r[0], r[1], r[2], r[3], 4.0] for r in a["signs"]]
    ga, gb = cells_to_graph(a), cells_to_graph(b)
    assert not np.array_equal(ga["nodes"], gb["nodes"])          # 状态确实不同
    assert np.array_equal(static_only_nodes(ga), static_only_nodes(gb))


def test_set_action_edges_overrides_recorded_targets():
    c = make_cells(ne=2, n_signs=2)
    g = set_action_edges(cells_to_graph(c), [1, 0])
    e0, _ = g["exit_slice"]; s0, _ = g["sign_slice"]
    from station_rl.cell_state import REL_SIGN_EXIT
    act = g["edge_index"][:, g["edge_type"] == REL_SIGN_EXIT].T.tolist()
    assert sorted(act) == sorted([[s0, e0 + 1], [s0 + 1, e0]])
    assert g["sign_targets"] == [1, 0]


def test_forward_shapes_and_scene_independence():
    """两个规模完全不同的场景喂同一个模型:不改任何形状,z 维度不变。"""
    wm = CellWorldModel(z_dim=16, c_dim=16)
    for kw, acts in ((dict(nx=4, nz=3, ne=2, n_signs=2), [0, 1]),
                     (dict(nx=7, nz=5, ne=5, n_signs=3, wall_col=3), [4, 0, 2])):
        sb, cb = _batch([make_cells(**kw)], [acts])
        z = wm.encode_state(sb)
        c, h = wm.encode_ctx(cb)
        z2, r, v, d = wm.step(z, c)
        assert z.shape == (1, 16) and z2.shape == (1, 16)
        assert r.shape == v.shape == d.shape == (1,)
        lg = wm.inverse_logits(z, z2, h, cb)
        assert lg.shape == (1, len(acts), MAX_EXITS if False else cb["exit_idx"].shape[1])


def test_inverse_logits_mask_padding_exits():
    """出口数 < 批内最大时,填充出口必须是 -inf,否则 softmax 分母算错。"""
    wm = CellWorldModel(z_dim=8, c_dim=8)
    sb, cb = _batch([make_cells(ne=2, n_signs=2), make_cells(ne=4, n_signs=2)],
                    [[0, 1], [3, 2]])
    z = wm.encode_state(sb)
    c, h = wm.encode_ctx(cb)
    z2, *_ = wm.step(z, c)
    lg = wm.inverse_logits(z, z2, h, cb)
    assert lg.shape == (2, 2, 4)
    assert torch.isinf(lg[0, :, 2:]).all() and (lg[0, :, 2:] < 0).all()
    assert torch.isfinite(lg[1]).all()
    p = torch.softmax(lg[0], dim=-1)
    assert torch.allclose(p[:, :2].sum(-1), torch.ones(2), atol=1e-6)


def test_action_changes_c_and_next_z():
    """动作只经由图边进入。换动作必须改 c、进而改 z' —— 这是 F1 的验收点。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    cells = make_cells(ne=4, n_signs=4)
    sb, cb1 = _batch([cells], [[0, 0, 0, 0]])
    _, cb2 = _batch([cells], [[3, 2, 1, 0]])
    z = wm.encode_state(sb)
    c1, _ = wm.encode_ctx(cb1)
    c2, _ = wm.encode_ctx(cb2)
    assert not torch.allclose(c1, c2, atol=1e-6)
    z1, r1, *_ = wm.step(z, c1)
    z2, r2, *_ = wm.step(z, c2)
    assert (z1 - z2).abs().max() > 1e-4
    assert abs(float(r1.detach()) - float(r2.detach())) > 1e-6


def test_ctx_is_blind_to_state():
    """同一动作 + 不同状态 -> c 必须完全相同(状态只能经 z 进入)。"""
    wm = CellWorldModel(z_dim=8, c_dim=8)
    a = make_cells(ne=2, n_signs=2)
    b = make_cells(ne=2, n_signs=2)
    b["density"] = np.full(12, 2.0, np.float32)
    _, cb_a = _batch([a], [[0, 1]])
    _, cb_b = _batch([b], [[0, 1]])
    ca, _ = wm.encode_ctx(cb_a)
    cbv, _ = wm.encode_ctx(cb_b)
    assert torch.allclose(ca, cbv, atol=1e-6)


def test_node_permutation_equivariance_of_pooled_z():
    """置换牌与出口的编号,池化后的 z 与 c 不变(R3)。"""
    wm = CellWorldModel(z_dim=16, c_dim=16)
    c = make_cells(ne=2, n_signs=2)
    g = set_action_edges(cells_to_graph(c), [0, 1])
    perm = np.arange(g["nodes"].shape[0])
    s0, s1 = g["sign_slice"]
    perm[s0], perm[s1 - 1] = perm[s1 - 1], perm[s0]     # 交换两块牌
    inv = np.argsort(perm)
    gp = dict(g)
    gp["nodes"] = g["nodes"][perm]
    gp["edge_index"] = inv[g["edge_index"]]
    gp["static_nodes"] = static_only_nodes(g)[perm]
    g["static_nodes"] = static_only_nodes(g)
    b0 = collate_cell_graphs([g], "nodes")
    b1 = collate_cell_graphs([gp], "nodes")
    assert torch.allclose(wm.encode_state(b0), wm.encode_state(b1), atol=1e-5)


def test_variance_hinge_punishes_collapse():
    z_collapsed = torch.zeros(32, 8)
    z_spread = torch.randn(32, 8)
    # eps=1e-4 -> std=0.01,铰链值 = target - 0.01
    assert float(_variance_hinge(z_collapsed)) == pytest.approx(0.99, abs=1e-3)
    assert float(_variance_hinge(z_spread)) < 0.5


def test_unroll_loss_runs_and_backprops():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    B, k = 3, 2
    steps, inv_ctx = [], []
    for t in range(k + 1):
        cl = [make_cells(ne=4, n_signs=4) for _ in range(B)]
        for i, c in enumerate(cl):
            c["density"] = np.full(12, 0.5 * (t + i), np.float32)
        steps.append(_batch(cl, [[t % 4] * 4 for _ in range(B)]))
        inv_ctx.append(build_actionfree_ctx(cl))   # 逆动力学:无动作边的图
    batch = {"steps": steps, "inv_ctx": inv_ctx,
             "actions": np.tile(np.arange(4), (B, k, 1))[:, :, :4] % 4,
             "rewards": torch.randn(B, k), "values": torch.randn(B, k),
             "dones": torch.zeros(B, k)}
    batch["actions"] = np.zeros((B, k, 4), np.int64)
    out = unroll_loss(wm, batch, k, {"c": 0.5, "r": 1.0, "v": 0.5, "d": 0.1,
                                     "inv": 1.0, "var": 1.0})
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad for p in wm.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


def test_no_scene_fixed_dimension_in_state_dict():
    """R1 的机械检查:模型参数里不能出现随出口数/牌数/单元数变化的维度。"""
    a = CellWorldModel(z_dim=16, c_dim=16)
    b = CellWorldModel(z_dim=16, c_dim=16)
    sa = {k: tuple(v.shape) for k, v in a.state_dict().items()}
    sb = {k: tuple(v.shape) for k, v in b.state_dict().items()}
    assert sa == sb
    # 输入特征维只与 MAX_EXITS 有关(意图通道),与本场景的出口数无关
    assert sa["state_enc.inp.weight"][1] == cell_node_feat_dim()


def test_actionfree_ctx_has_no_action_edges():
    """逆动力学的图里**不能**有动作边 —— 否则它是从输入读答案(实测 inv_acc
    0.998 就是这么来的),训练时 l_inv 也近乎恒零、从不逼 z 保留动作信息。"""
    from station_rl.cell_state import REL_EXIT_SIGN, REL_SIGN_EXIT
    cl = [make_cells(ne=4, n_signs=4) for _ in range(2)]
    free = build_actionfree_ctx(cl)
    et = np.asarray(free["edge_type"])
    assert not np.isin(et, (REL_SIGN_EXIT, REL_EXIT_SIGN)).any()
    with_act = _batch(cl, [[1, 2, 3, 0], [0, 0, 0, 0]])[1]
    assert np.isin(np.asarray(with_act["edge_type"]),
                   (REL_SIGN_EXIT, REL_EXIT_SIGN)).any(), "ctx 本该带动作边"


def test_actionfree_ctx_keeps_node_indices_aligned():
    """inverse_logits 用它取 sign_idx / exit_idx / exit_mask,索引必须与带动作边
    的 ctx 完全一致,否则会静默按错节点算 logits。"""
    cl = [make_cells(ne=4, n_signs=4) for _ in range(3)]
    free = build_actionfree_ctx(cl)
    cb = _batch(cl, [[1, 2, 3, 0]] * 3)[1]
    for key in ("sign_idx", "exit_idx", "exit_mask", "sign_mask", "cell_mask"):
        assert np.array_equal(np.asarray(free[key]), np.asarray(cb[key])), key


def test_reward_aux_step_requires_ctx_and_feeds_exit_aggregates():
    """方案 4a:reward_aux 开启时 step 必须拿到 h_nodes/ctx_batch,奖励头输入含出口聚合。"""
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, reward_aux=True)
    cells = make_cells(ne=3, n_signs=2)
    sb, cb = _batch([cells], [[0, 1]])
    z = wm.encode_state(sb)
    c, h = wm.encode_ctx(cb)
    with pytest.raises(ValueError, match="reward_aux"):
        wm.step(z, c)
    z2, r, v, d = wm.step(z, c, h, cb)
    assert torch.isfinite(r).all() and r.shape == (1,)
    # 旁路特征形状与内容
    aux = wm.exit_aux_features(z2, h, cb)
    assert aux.shape == (1, 5)
    assert torch.isfinite(aux).all()
    # 奖励头输入维度必须是 z+c+5
    first = wm.reward_head[0]
    assert first.in_features == 8 + 8 + 5


def test_reward_aux_requires_exit_head():
    with pytest.raises(ValueError, match="exit_head"):
        CellWorldModel(z_dim=8, c_dim=8, reward_aux=True)


def test_reward_aux_ckpt_roundtrip(tmp_path):
    """ckpt 必须记录 reward_aux,load 后行为一致(不靠调用方记得传参)。"""
    import os
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, reward_aux=True)
    path = tmp_path / "wm.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "exit_head": True, "reward_aux": True}, path)
    from station_rl.cell_world_model import load_cell_wm
    wm2 = load_cell_wm(str(path))
    assert wm2.reward_aux is True
    cells = make_cells(ne=3, n_signs=2)
    sb, cb = _batch([cells], [[0, 1]])
    z = wm2.encode_state(sb)
    c, h = wm2.encode_ctx(cb)
    with pytest.raises(ValueError, match="reward_aux"):
        wm2.step(z, c)
    _, r, _, _ = wm2.step(z, c, h, cb)
    assert torch.isfinite(r).all()


def test_unroll_loss_runs_with_reward_aux():
    """unroll_loss 在 reward_aux 模型上可前向可反传,奖励损失参与梯度。"""
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, reward_aux=True)
    torch.manual_seed(0)
    B, k = 2, 2
    steps, inv = [], []
    for t in range(k + 1):
        cl = [make_cells(nx=3, nz=2, ne=2, n_signs=2) for _ in range(B)]
        steps.append(_batch(cl, [[0, 1]] * B))
        inv.append(build_actionfree_ctx(cl))
    batch = {"steps": steps, "inv_ctx": inv,
             "actions": torch.zeros(B, k, 2, dtype=torch.long),
             "rewards": torch.ones(B, k), "dones": torch.zeros(B, k)}
    out = unroll_loss(wm, batch, k, {"c": 0.5, "r": 1.0, "v": 0.5, "d": 0.1,
                                     "inv": 0.2, "exit": 1.0})
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert wm.reward_head[0].weight.grad is not None


def test_exit_evac_channel_shape_and_bounds():
    """方案9:exit_evac 模型第 3 通道=累计疏散占比,sigmoid 有界;ckpt 记录 flag。"""
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_cap=True,
                        exit_evac=True)
    cells = make_cells(ne=3, n_signs=2)
    sb, cb = _batch([cells], [[0, 1]])
    z = wm.encode_state(sb)
    c, h = wm.encode_ctx(cb)
    ex = wm.decode_exits(z, h, cb)
    assert ex.shape == (1, 3, 3)
    assert (ex[..., 2] > 0).all() and (ex[..., 2] < 1).all()
    assert wm.exit_var.shape == (3,)
    wm2 = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_cap=True)
    _, h2 = wm2.encode_ctx(cb)
    ex2 = wm2.decode_exits(z, h2, cb)
    assert ex2.shape == (1, 3, 2)


def test_exit_evac_requires_exit_head():
    import pytest as _pytest
    with _pytest.raises(ValueError, match="exit_head"):
        CellWorldModel(z_dim=8, c_dim=8, exit_evac=True)


def test_unroll_loss_exit_evac_three_channel_targets():
    """出口监督含 evac 列时损失可反传,三列都拿到梯度。"""
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_cap=True,
                        exit_evac=True)
    torch.manual_seed(0)
    B, k = 2, 2
    steps, inv = [], []
    for t in range(k + 1):
        cl = [make_cells(nx=3, nz=2, ne=2, n_signs=2) for _ in range(B)]
        steps.append(_batch(cl, [[0, 1]] * B))
        inv.append(build_actionfree_ctx(cl))
    batch = {"steps": steps, "inv_ctx": inv,
             "actions": torch.zeros(B, k, 2, dtype=torch.long),
             "rewards": torch.ones(B, k), "dones": torch.zeros(B, k)}
    out = unroll_loss(wm, batch, k, {"c": 0.5, "r": 1.0, "v": 0.5, "d": 0.1,
                                     "inv": 0.2, "exit": 1.0, "exit_roll": 1.0})
    out["loss"].backward()
    assert torch.isfinite(out["l_exit"]) and torch.isfinite(out["l_exit_roll"])
    assert wm.exit_mlp[-1].weight.grad is not None
    assert wm.exit_mlp[-1].weight.grad.shape[0] == 3


def test_scale_cond_changes_dynamics_and_set_scale():
    """规模条件化: scale_log 改变 GRU 轨迹;set_scale 换档;ckpt 记录 flag。"""
    import os
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True)
    cells = make_cells(ne=2, n_signs=2)
    sb, cb = _batch([cells], [[0, 1]])
    z = wm.encode_state(sb)
    c, h = wm.encode_ctx(cb)
    wm.set_scale(500)
    z1, _, _, _ = wm.step(z, c)
    wm.set_scale(5000)
    z2, _, _, _ = wm.step(z, c)
    # 换档必须改变动力学(条件向量生效)
    assert not torch.allclose(z1, z2)
    assert wm.dynamics.weight_ih.shape[1] == 8 + 8 + 1  # z+c+scale
    from station_rl.cell_world_model import load_cell_wm
    path = os.path.join(str(tmp_path_global if False else "."), "wm_scale.pt")
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True}, "/tmp/_wm_scale_test.pt")
    wm2 = load_cell_wm("/tmp/_wm_scale_test.pt")
    assert wm2.scale_cond is True
    os.remove("/tmp/_wm_scale_test.pt")


def test_scale_film_zero_init_removes_concat_and_is_identity():
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True, scale_film=True)
    z, c = torch.randn(2, 8), torch.randn(2, 8)

    wm.set_scale(500)
    z1 = wm.dynamics_step(z, c)
    wm.set_scale(5000)
    z2 = wm.dynamics_step(z, c)

    assert wm.dynamics.weight_ih.shape[1] == 8 + 8
    assert torch.allclose(z1, z2)


def test_scale_film_modulates_hidden_state_after_learning():
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True, scale_film=True)
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    with torch.no_grad():
        wm.scale_film_net[0].weight.fill_(1.0)
        wm.scale_film_net[0].bias.fill_(1.0)
        wm.scale_film_net[-1].weight.fill_(0.1)

    wm.set_scale(500)
    z1 = wm.dynamics_step(z, c)
    wm.set_scale(5000)
    z2 = wm.dynamics_step(z, c)

    assert not torch.allclose(z1, z2)


def test_scale_film_checkpoint_roundtrip(tmp_path):
    from station_rl.cell_world_model import load_cell_wm
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True, scale_film=True)
    path = tmp_path / "wm_scale_film.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True, "scale_film": True}, path)

    restored = load_cell_wm(str(path))

    assert restored.scale_cond is True
    assert restored.scale_film is True
    assert restored.dynamics.weight_ih.shape[1] == 16


def test_gru_input_norm_normalizes_full_dynamics_input():
    import torch.nn.functional as F
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        gru_input_norm=True)
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    scale = torch.tensor([-0.6931472, 1.6094379])
    captured = {}

    def capture(module, args, output):
        captured["input"] = args[0].detach().clone()
        captured["output"] = output.detach().clone()

    wm.gru_in_norm.register_forward_hook(capture)
    wm.dynamics_step(z, c, scale)

    raw = torch.cat([z, c, scale.reshape(-1, 1)], dim=-1)
    assert torch.equal(captured["input"], raw)
    assert torch.allclose(captured["output"], F.layer_norm(raw, (17,)),
                          atol=1e-6)


def test_gru_input_norm_default_off_preserves_state_and_forward():
    old = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True)
    restored = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True)
    restored.load_state_dict(old.state_dict())
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    scale = torch.tensor([-0.6931472, 1.6094379])

    assert old.gru_input_norm is False
    assert not any(key.startswith("gru_in_norm.") for key in old.state_dict())
    assert torch.equal(old.dynamics_step(z, c, scale),
                       restored.dynamics_step(z, c, scale))


def test_gru_input_norm_checkpoint_roundtrip_and_legacy_default(tmp_path):
    from station_rl.cell_world_model import load_cell_wm
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        gru_input_norm=True)
    path = tmp_path / "wm_gru_input_norm.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True, "gru_input_norm": True}, path)
    restored = load_cell_wm(str(path))

    assert restored.gru_input_norm is True
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    scale = torch.tensor([-0.6931472, 1.6094379])
    assert torch.equal(restored.dynamics_step(z, c, scale),
                       wm.dynamics_step(z, c, scale))
    legacy = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True)
    legacy_path = tmp_path / "wm_legacy_scalefix.pt"
    torch.save({"state_dict": legacy.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True}, legacy_path)
    assert load_cell_wm(str(legacy_path)).gru_input_norm is False


def test_residual_gru_zero_gate_identity_and_gradient():
    import torch.nn.functional as F
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        residual_gru=True)
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    scale = torch.tensor([-0.6931472, 1.6094379])

    assert torch.count_nonzero(wm.residual_gate) == 0
    out = wm.dynamics_step(z, c, scale)
    assert torch.equal(out, z)
    F.mse_loss(out, torch.randn_like(z)).backward()
    assert wm.residual_gate.grad is not None
    assert torch.count_nonzero(wm.residual_gate.grad) > 0


def test_residual_gru_unit_gate_restores_original_path_and_checkpoint(tmp_path):
    from station_rl.cell_world_model import load_cell_wm
    torch.manual_seed(1)
    base = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True)
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        residual_gru=True)
    loaded = wm.load_state_dict(base.state_dict(), strict=False)
    assert loaded.missing_keys == ["residual_gate"]
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    scale = torch.tensor([-0.6931472, 1.6094379])
    with torch.no_grad():
        wm.residual_gate.fill_(1.0)

    assert base.residual_gru is False
    assert "residual_gate" not in base.state_dict()
    assert torch.allclose(wm.dynamics_step(z, c, scale),
                          base.dynamics_step(z, c, scale), atol=1e-6)
    path = tmp_path / "wm_residual_gru.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True, "residual_gru": True}, path)
    restored = load_cell_wm(str(path))
    assert restored.residual_gru is True
    assert torch.equal(restored.dynamics_step(z, c, scale),
                       wm.dynamics_step(z, c, scale))
    legacy_path = tmp_path / "wm_legacy_scalefix.pt"
    torch.save({"state_dict": base.state_dict(), "z_dim": 8, "c_dim": 8,
                "scale_cond": True}, legacy_path)
    assert load_cell_wm(str(legacy_path)).residual_gru is False


def test_residual_gate_init_unit_restores_raw_and_backprops():
    torch.manual_seed(1)
    base = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True)
    torch.manual_seed(1)
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        residual_gru=True, residual_gate_init=1.0)
    loaded = wm.load_state_dict(base.state_dict(), strict=False)
    assert loaded.missing_keys == ["residual_gate"]
    assert torch.equal(wm.residual_gate, torch.ones(8))
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    scale = torch.tensor([-0.6931472, 1.6094379])
    out = wm.dynamics_step(z, c, scale)
    assert torch.allclose(out, base.dynamics_step(z, c, scale), atol=1e-6)
    out.square().mean().backward()
    assert torch.count_nonzero(wm.dynamics.weight_ih.grad) > 0


def test_residual_gate_init_validation_and_legacy(tmp_path):
    from station_rl.cell_world_model import load_cell_wm
    with pytest.raises(ValueError, match="residual_gate_init"):
        CellWorldModel(z_dim=8, c_dim=8, residual_gate_init=1.0)
    for invalid in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="residual_gate_init"):
            CellWorldModel(z_dim=8, c_dim=8, residual_gru=True,
                           residual_gate_init=invalid)
    wm = CellWorldModel(z_dim=8, c_dim=8, residual_gru=True)
    with torch.no_grad():
        wm.residual_gate.copy_(torch.linspace(-0.3, 0.7, 8))
    path = tmp_path / "legacy_residual.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "residual_gru": True}, path)
    restored = load_cell_wm(str(path))
    assert restored.residual_gate_init == 0.0
    assert torch.equal(restored.residual_gate, wm.residual_gate)


def test_residual_scale_gate_zero_init_equivalence_and_gradient():
    torch.manual_seed(1)
    base = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                          residual_gru=True, residual_gate_init=1.0)
    torch.manual_seed(1)
    wm = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                        residual_gru=True, residual_gate_init=1.0,
                        residual_scale_gate=True)
    for key, value in base.state_dict().items():
        assert torch.equal(wm.state_dict()[key], value), key
    assert torch.count_nonzero(wm.residual_scale_gate_weight) == 0
    assert torch.count_nonzero(wm.residual_scale_gate_bias) == 0
    z, c = torch.randn(2, 8), torch.randn(2, 8)
    scale = torch.tensor([-0.6931472, 1.6094379])
    base_out = base.dynamics_step(z, c, scale)
    out = wm.dynamics_step(z, c, scale)
    assert torch.allclose(out, base_out, atol=1e-6)
    out.square().mean().backward()
    assert torch.count_nonzero(wm.residual_scale_gate_weight.grad) > 0
    assert torch.count_nonzero(wm.residual_scale_gate_bias.grad) > 0
    with torch.no_grad():
        wm.residual_scale_gate_weight.fill_(0.5)
    changed = wm.dynamics_step(z, c, scale)
    assert not torch.allclose(changed, base_out)
    assert not torch.allclose(changed[0], changed[1])


def test_residual_scale_gate_requires_residual_and_scale():
    base = CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                          residual_gru=True)
    assert not hasattr(base, "residual_scale_gate_weight")
    with pytest.raises(ValueError, match="residual_scale_gate"):
        CellWorldModel(z_dim=8, c_dim=8, scale_cond=True,
                       residual_scale_gate=True)
    with pytest.raises(ValueError, match="residual_scale_gate"):
        CellWorldModel(z_dim=8, c_dim=8, scale_cond=False,
                       residual_gru=True, residual_scale_gate=True)
