"""F11 锚定重建项(--dens-recon)的单元测试。

要锁住的三件事:
1. 默认关闭时,损失与旧版**逐位相同** —— 否则所有已报数字的可比性作废。
2. 重建目标取的是密度列,不是速度列。列序改一次就会静默错位成「重建速度场」,
   而损失照样会降,指标照样会动,没人看得出来。
3. 开启后梯度**真的到了状态编码器** —— 这一项的全部目的就是逼编码器留住人群,
   如果梯度只到重建头(而 z 被 detach 之类),这一项等于没加。
"""
import numpy as np
import torch

from station_rl.cell_state import DENS_COL, cell_node_feat_dim
from station_rl.cell_world_model import CellWorldModel, unroll_loss


def _tiny_graph(n_cell=6, ne=2, ns=2, seed=0, dens=None):
    rng = np.random.RandomState(seed)
    F = cell_node_feat_dim()
    N = n_cell + ne + ns
    nodes = np.zeros((N, F), np.float32)
    nodes[:n_cell, 0] = 1.0
    nodes[n_cell:n_cell + ne, 1] = 1.0
    nodes[n_cell + ne:, 2] = 1.0
    nodes[:n_cell, 3:5] = rng.randn(n_cell, 2)
    nodes[:n_cell, DENS_COL] = (rng.rand(n_cell) if dens is None else dens)
    nodes[:n_cell, DENS_COL + 1] = rng.rand(n_cell)      # 速度列:必须不被当成目标
    ei = np.array([[i for i in range(N - 1)], [i + 1 for i in range(N - 1)]], np.int64)
    return {"nodes": nodes, "mask": np.ones(N, bool),
            "cell_mask": np.concatenate([np.ones(n_cell, np.float32),
                                         np.zeros(ne + ns, np.float32)]),
            "edge_index": ei, "edge_type": np.zeros(ei.shape[1], np.int64),
            "edge_weight": np.ones(ei.shape[1], np.float32),
            "grid_iz": -np.ones(N, np.int64), "grid_ix": -np.ones(N, np.int64),
            "sign_idx": np.arange(n_cell + ne, N)[None, :],
            "exit_idx": np.arange(n_cell, n_cell + ne)[None, :],
            "sign_mask": np.ones((1, ns), np.float32),
            "exit_mask": np.ones((1, ne), np.float32)}


def _batch(k=2, seed=0):
    steps = []
    for t in range(k + 1):
        g = _tiny_graph(seed=seed + t)
        for key in ("nodes", "mask", "cell_mask", "grid_iz", "grid_ix"):
            g[key] = g[key][None]
        steps.append((g, {kk: vv for kk, vv in g.items()}))
    inv = [steps[t][1] for t in range(k)]
    return {"steps": steps, "inv_ctx": inv,
            "actions": np.zeros((1, k, 2), np.int64),
            "rewards": torch.zeros(1, k), "dones": torch.zeros(1, k)}


def test_default_off_is_bitwise_identical():
    """lambda=0 -> 与不传 dens 的损失逐位相同。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    b = _batch()
    a = unroll_loss(wm, b, 2, {})
    c = unroll_loss(wm, b, 2, {"dens": 0.0})
    assert float(a["loss"]) == float(c["loss"])
    assert float(a["l_dens"]) == 0.0


def test_head_absent_means_term_skipped_even_if_lambda_set():
    """没建重建头时给了 lambda 也不该崩,而是跳过(旧 ckpt 复用场景)。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)          # dens_recon=False
    out = unroll_loss(wm, _batch(), 2, {"dens": 5.0})
    assert float(out["l_dens"]) == 0.0


def test_target_is_density_column_not_speed():
    """密度列全零、速度列非零时,重建目标方差应为 0 -> 该项退化。

    如果实现错拿了速度列,目标方差非零,损失会是个有限的正数。
    """
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, dens_recon=True)
    b = _batch()
    for sb, cb in b["steps"]:
        sb["nodes"][:, :, DENS_COL] = 0.0
        cb["nodes"][:, :, DENS_COL] = 0.0
    out = unroll_loss(wm, b, 2, {"dens": 1.0})
    # 目标恒为 0 -> 方差 0 -> 被 clamp(1e-8) 兜住;此处只要求它没有去读速度列:
    # 预测非零时 se>0,除以极小方差会爆到很大;读速度列则是 O(1)。
    assert float(out["l_dens"]) > 100.0 or float(out["l_dens"]) == 0.0


def test_gradient_reaches_state_encoder():
    """开启后,状态编码器的第一层必须拿到非零梯度。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, dens_recon=True)
    b = _batch()
    out = unroll_loss(wm, b, 2, {"c": 0.0, "r": 0.0, "v": 0.0, "d": 0.0,
                                 "inv": 0.0, "var": 0.0, "dens": 1.0})
    out["loss"].backward()
    g = wm.state_enc.inp.weight.grad
    assert g is not None and float(g.abs().sum()) > 0.0


def test_relative_normalization_is_scale_free():
    """目标整体缩放 α 倍时,归一化后的该项损失应基本不变(数量级内)。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, dens_recon=True)
    vals = []
    for alpha in (1.0, 10.0):
        torch.manual_seed(0)
        b = _batch()
        for sb, cb in b["steps"]:
            sb["nodes"][:, :, DENS_COL] *= alpha
            cb["nodes"][:, :, DENS_COL] *= alpha
        vals.append(float(unroll_loss(wm, b, 2, {"dens": 1.0})["l_dens"]))
    # 未归一化时会差 100 倍;归一化后同量级(允许 3 倍内,因为预测端未随之缩放)
    assert vals[1] / max(1e-9, vals[0]) < 3.0


# ---- F12 出口头 ---------------------------------------------------------

def test_exit_head_default_off_is_bitwise_identical():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    b = _batch()
    a = unroll_loss(wm, b, 2, {})
    c = unroll_loss(wm, b, 2, {"exit": 0.0})
    assert float(a["loss"]) == float(c["loss"])
    assert float(a["l_exit"]) == 0.0


def test_exit_head_absent_means_skipped():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)      # exit_head=False
    assert float(unroll_loss(wm, _batch(), 2, {"exit": 5.0})["l_exit"]) == 0.0


def test_exit_head_gradient_reaches_state_encoder():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    out = unroll_loss(wm, _batch(), 2, {"c": 0.0, "r": 0.0, "v": 0.0, "d": 0.0,
                                        "inv": 0.0, "var": 0.0, "exit": 1.0})
    out["loss"].backward()
    g = wm.state_enc.inp.weight.grad
    assert g is not None and float(g.abs().sum()) > 0.0


def test_exit_head_targets_are_queue_and_throughput_columns():
    """把头的输出强制为 0,则 l_exit 必须等于「排队列与吞吐列的均方」手算值。

    这样能精确锁住取的是哪两列 —— 列序改一次就会静默变成预测另一个量,损失照样会降。
    (前两版判据都不成立:第一版依赖「单批零方差会炸」这个被修掉的缺陷;第二版想用
    「改别的列不影响损失」,但状态图**任何**一列都会经编码器影响 z,断言本身错。)
    """
    from station_rl.cell_state import EXIT_QUEUE_COL, EXIT_THR_COL
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    with torch.no_grad():                       # 预测恒为 0
        wm.exit_mlp[-1].weight.zero_()
        wm.exit_mlp[-1].bias.zero_()
    b = _batch()
    got = float(unroll_loss(wm, b, 2, {"exit": 1.0})["l_exit"])

    k = 2
    exp = 0.0
    for t in range(k):
        sb, cb = b["steps"][t]
        ei = np.asarray(cb["exit_idx"])
        em = np.asarray(cb["exit_mask"])
        flat = np.asarray(sb["nodes"]).reshape(-1, np.asarray(sb["nodes"]).shape[-1])
        denom = max(em.sum(), 1.0)
        for col in (EXIT_QUEUE_COL, EXIT_THR_COL):
            tgt = flat[ei.reshape(-1), col].reshape(ei.shape)
            exp += float(((tgt ** 2) * em).sum() / denom)
    assert abs(got - exp / k) < 1e-5, "l_exit 不等于排队/吞吐两列的手算均方 -> 取错列"


def test_exit_head_output_shape_follows_exit_count():
    """出口数可变:输出第二维必须跟着 exit_idx 走,而不是固定常数。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    b = _batch()
    sb, cb = b["steps"][0]
    z = wm.encode_state(sb)
    _, h = wm.encode_ctx(cb)
    out = wm.decode_exits(z, h, cb)
    assert out.shape[1] == cb["exit_idx"].shape[1]
    assert out.shape[-1] == 2


def test_exit_loss_uses_dataset_level_variance_not_batch():
    """单批目标方差≈0 时不能爆炸 —— 这是 2026-08-20 l_exit=7.1 的根因。

    构造:一批里所有出口的排队/吞吐都相同(批内方差 0),预测有固定偏差。
    用数据集级方差(设为 1.0)时,该项应等于偏差平方级别的有限值;
    若仍按批内方差归一,会被 1e-8 clamp 放大到天文数字。
    """
    torch.manual_seed(0)
    from station_rl.cell_state import EXIT_QUEUE_COL, EXIT_THR_COL
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    b = _batch()
    for sb, cb in b["steps"]:
        for col in (EXIT_QUEUE_COL, EXIT_THR_COL):
            sb["nodes"][:, :, col] = 0.3          # 批内完全无方差
            cb["nodes"][:, :, col] = 0.3
    v = float(unroll_loss(wm, b, 2, {"exit": 1.0})["l_exit"])
    assert v < 100.0, "单批零方差把该项放大了,归一化仍在用批内方差"


def test_exit_var_buffer_scales_the_loss():
    """buffer 变大 -> 该项按比例变小(说明归一化真的接上了)。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    b = _batch()
    v1 = float(unroll_loss(wm, b, 2, {"exit": 1.0})["l_exit"])
    with torch.no_grad():
        wm.exit_var.fill_(4.0)
    v2 = float(unroll_loss(wm, b, 2, {"exit": 1.0})["l_exit"])
    assert abs(v2 * 4.0 - v1) < 1e-4


def test_exit_scale_var_helper_matches_mixed_float32_batch():
    from station_rl.cell_world_model import _exit_var_for_scales
    import pytest
    reference = torch.tensor([1.0, 2.0])
    batch = {"scale": np.array([-0.693147, 1.609438], np.float32)}
    mapping = {-0.693147: [4.0, 8.0], 1.609438: [16.0, 32.0]}
    out = _exit_var_for_scales(batch, 2, reference, mapping)
    assert torch.equal(out, torch.tensor([[4.0, 8.0], [16.0, 32.0]]))
    tensor_batch = {"scale": torch.tensor(
        [-0.693147, 1.609438], requires_grad=True)}
    tensor_out = _exit_var_for_scales(tensor_batch, 2, reference, mapping)
    assert torch.equal(tensor_out, out)
    for bad in ({2.0: [4.0, 8.0]}, {-0.693147: [-4.0, 8.0]},
                {-0.693147: [float("nan"), 8.0]},
                {-0.693147: [float("inf"), 8.0]},
                {-0.693147: [4.0, 8.0, 16.0]}):
        with pytest.raises(ValueError):
            _exit_var_for_scales(batch, 2, reference, bad)


def test_exit_scale_var_scales_teacher_and_rollout_losses():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    with torch.no_grad():
        wm.exit_var.copy_(torch.tensor([1.0, 2.0]))
    b = _batch()
    b["scale"] = np.zeros(1, np.float32)
    lambdas = {"exit": 1.0, "exit_roll": 1.0}
    base = unroll_loss(wm, b, 2, lambdas)
    scaled = unroll_loss(wm, b, 2, lambdas,
                         exit_var_by_scale={0.0: [4.0, 8.0]})
    for key in ("l_exit", "l_exit_roll"):
        assert float(base[key].detach()) > 0.0
        assert abs(float(scaled[key].detach()) * 4.0
                   - float(base[key].detach())) < 1e-4
    default = unroll_loss(wm, _batch(), 2, lambdas)
    assert float(default["loss"].detach()) == float(base["loss"].detach())


def test_exit_var_is_saved_in_state_dict():
    """buffer 必须进 state_dict,否则载回来的模型归一化尺度不对(静默错算)。"""
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    with torch.no_grad():
        wm.exit_var.copy_(torch.tensor([0.01, 2e-5]))
    assert "exit_var" in wm.state_dict()
    assert abs(float(wm.state_dict()["exit_var"][1]) - 2e-5) < 1e-12


# ---- F13-a 容量参数化 / F13-b 滚动 z 训练 --------------------------------

def test_exit_cap_scales_prediction_with_gate_width():
    """容量参数化下,门宽翻倍 -> 该门的吞吐预测上限翻倍。

    宽度取自 ctx 图的宽度列(该列不被清零),所以反事实里也能用。
    """
    from station_rl.cell_state import EXIT_WIDTH_COL
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cap=True)
    b = _batch()
    sb, cb = b["steps"][0]
    z = wm.encode_state(sb)
    _, h = wm.encode_ctx(cb)
    ei = cb["exit_idx"]
    cb["nodes"][:, :, EXIT_WIDTH_COL] = 0.25            # width = 1.0 m
    p1 = wm.decode_exits(z, h, cb)[..., 1].detach().clone()
    cb["nodes"][:, :, EXIT_WIDTH_COL] = 0.5             # width = 2.0 m
    p2 = wm.decode_exits(z, h, cb)[..., 1].detach()
    assert torch.allclose(p2, p1 * 2.0, atol=1e-6), "吞吐没有随门宽线性缩放"


def test_exit_cap_throughput_is_non_negative():
    """softplus -> 吞吐预测不可能为负(无界回归会给出负吞吐,物理上无意义)。"""
    torch.manual_seed(3)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cap=True)
    b = _batch()
    sb, cb = b["steps"][0]
    z = wm.encode_state(sb)
    _, h = wm.encode_ctx(cb)
    assert float(wm.decode_exits(z, h, cb)[..., 1].min()) >= 0.0


def test_exit_roll_term_defaults_off_and_reaches_dynamics():
    """默认关时逐位不变;开启后梯度必须到 GRU(它训的是想象出来的 z)。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    b = _batch()
    assert float(unroll_loss(wm, b, 2, {})["l_exit_roll"]) == 0.0
    out = unroll_loss(wm, b, 2, {"c": 0.0, "r": 0.0, "v": 0.0, "d": 0.0,
                                 "inv": 0.0, "var": 0.0, "exit_roll": 1.0})
    out["loss"].backward()
    g = wm.dynamics.weight_ih.grad
    assert g is not None and float(g.abs().sum()) > 0.0


def test_exit_cap_flag_round_trips_through_ckpt():
    """flag 必须随 ckpt 存取 —— 载回来关掉的话,吞吐尺度会静默差一个容量倍数。"""
    import tempfile, os
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cap=True)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "m.pt")
        torch.save({"state_dict": wm.state_dict(), "z_dim": 16, "c_dim": 16,
                    "exit_head": True, "exit_cap": True}, p)
        from station_rl.cell_world_model import load_cell_wm
        wm2 = load_cell_wm(p, z_dim=16)
        assert wm2.exit_cap is True and wm2.exit_head is True


def test_old_ckpt_missing_optional_buffers_loads_but_bad_weights_still_error():
    """旧 ckpt 缺后加的配置 buffer 应能载入;但权重键缺失必须仍然报错。"""
    import os
    import tempfile
    from station_rl.cell_world_model import load_cell_wm
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cap=True)
    sd = {k: v for k, v in wm.state_dict().items()
          if k not in ("window_s", "max_ped")}
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "old.pt")
        torch.save({"state_dict": sd, "z_dim": 16, "c_dim": 16,
                    "exit_head": True, "exit_cap": True}, p)
        wm2 = load_cell_wm(p, z_dim=16)
        assert float(wm2.window_s) == 6.0            # 默认值
        sd2 = {k: v for k, v in sd.items() if "exit_mlp" not in k}
        p2 = os.path.join(td, "broken.pt")
        torch.save({"state_dict": sd2, "z_dim": 16, "c_dim": 16,
                    "exit_head": True, "exit_cap": True}, p2)
        try:
            load_cell_wm(p2, z_dim=16)
            raise AssertionError("权重缺失竟然载入成功了")
        except RuntimeError:
            pass


def test_variable_sign_count_in_one_batch_does_not_crash():
    """同一批混入不同牌数的布局时,逆动力学的牌维必须对齐。

    F14 之前 40 个布局牌数恒为 8,`logits`(批内最大牌数)与 `actions`(MAX_SIGNS 定长)
    恰好等宽,这个 bug 永远不会暴露;牌数变成 6–12 后立刻 11 vs 12 抛错。
    """
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    k = 2
    b = _batch(k)
    # 把动作数组按 MAX_SIGNS 加宽(模拟定长动作数组比批内牌数更宽)
    n_sg = b["steps"][0][1]["sign_mask"].shape[1]
    b["actions"] = np.zeros((1, k, n_sg + 4), np.int64)
    out = unroll_loss(wm, b, k, {})
    assert float(out["l_inv"]) >= 0.0
