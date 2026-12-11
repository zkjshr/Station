# python/station_rl/test_exit_util.py
"""G11 实验 B(--exit-util,无量纲目标重参数化)的回归与性质测试。

锁定四条:
1. flag 默认关,关闭时 decode/损失与 G10 逐位一致;
2. exit_util 与 exit_cap 互斥(叠加会把容量乘两次),构造即报错;
3. 读出端语义:decode 输出 = 头原始输出 × 本出口窗口容量(物理单位,评估零改动);
4. 损失侧等价性:l_exit(exit_util, 物理目标) ≡ l_exit(普通, 目标÷容量) ——
   即监督残差以容量为尺,容量进了梯度两侧(与 E-exitcap 的本质区别)。
"""
import numpy as np
import pytest
import torch

from station_rl.cell_state import (EXIT_QUEUE_COL, EXIT_THR_COL,
                                   EXIT_WIDTH_COL, SPECIFIC_FLOW)
from station_rl.cell_world_model import (CellWorldModel, build_batch,
                                         build_actionfree_ctx, unroll_loss,
                                         load_cell_wm)
from station_rl.test_cell_state import make_cells


def _cells(ne=3, n_signs=2):
    c = make_cells(ne=ne, n_signs=n_signs)
    for j in range(ne):                      # 宽度互不相同,cap 才分得开
        c["exits"][j] = [-5.0 + 4.0 * j, 1.0 * j, 1.0 + 1.5 * j, 0.1, 0.2, 0.01]
    return c


def _mk_batch(B=2, k=1, ne=3):
    steps, inv_ctx = [], []
    for t in range(k + 1):
        cl = [_cells(ne=ne) for _ in range(B)]
        for i, c in enumerate(cl):
            c["density"] = np.full(12, 0.5 * (t + i), np.float32)
        steps.append(build_batch(cl, [[0, 1]] * B))
        inv_ctx.append(build_actionfree_ctx(cl))
    return {"steps": steps, "inv_ctx": inv_ctx,
            "actions": torch.zeros(B, k, 2, dtype=torch.long),
            "rewards": torch.randn(B, k), "dones": torch.zeros(B, k)}


def test_flag_off_bitwise_identical():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    assert not wm.exit_util
    c = _cells(ne=3)
    _, cb = build_batch([c], [[0, 1]])
    z = torch.randn(1, 16)
    _, h = wm.encode_ctx(cb)
    out = wm.decode_exits(z, h, cb)
    ei = torch.as_tensor(cb["exit_idx"])
    he = h.index_select(0, ei.reshape(-1)).reshape(*ei.shape, -1)
    ref = wm.exit_mlp(torch.cat([z.unsqueeze(1).expand(-1, he.shape[1], -1), he],
                                dim=-1))
    assert torch.equal(out, ref)             # 无容量乘法,逐位等于旧路径


def test_exit_util_mutually_exclusive_with_exit_cap():
    with pytest.raises(ValueError, match="互斥"):
        CellWorldModel(z_dim=16, c_dim=16, exit_head=True,
                       exit_cap=True, exit_util=True)


def test_decode_returns_physical_units():
    """exit_util 开启:decode = head_raw × cap(逐出口、两通道同乘)。"""
    torch.manual_seed(0)
    wm_p = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    wm_u = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_util=True)
    wm_u.load_state_dict(wm_p.state_dict())  # 结构同形,直接共享权重
    c = _cells(ne=3)
    _, cb = build_batch([c], [[0, 1]])
    z = torch.randn(1, 16)
    _, h = wm_p.encode_ctx(cb)
    raw = wm_p.decode_exits(z, h, cb)
    phys = wm_u.decode_exits(z, h, cb)
    cap = wm_u.exit_capacity(cb).unsqueeze(-1)
    assert torch.allclose(phys, raw * cap, atol=1e-6)
    # cap 与宽度单调:宽度 1.0/2.5/4.0 m -> cap 严格递增
    cv = wm_u.exit_capacity(cb)[0]
    assert cv[0] < cv[1] < cv[2]


def test_ckpt_roundtrip(tmp_path):
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_util=True)
    p = tmp_path / "cell_wm.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 16, "c_dim": 16,
                "exit_head": True, "exit_util": True}, p)
    assert load_cell_wm(str(p)).exit_util
    torch.save({"state_dict": CellWorldModel(
        z_dim=16, c_dim=16, exit_head=True).state_dict(),
        "z_dim": 16, "c_dim": 16, "exit_head": True}, p)
    assert not load_cell_wm(str(p)).exit_util


def test_loss_divides_residual_by_capacity():
    """unroll_loss 的 l_exit 残差必须除以本出口容量(监督目标=利用率)。

    直接按公式复算 l_exit 与 unroll_loss 返回值对比(用模型自己的 z,
    避免「改目标会改编码输入」的反馈回路干扰)。
    """
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_util=True)
    with torch.no_grad():
        wm.exit_var.fill_(1.0)
    batch = _mk_batch(B=2, k=1)
    out = unroll_loss(wm, batch, 1, lambdas={"exit": 1.0})

    sb, cb = batch["steps"][0]
    z0 = wm.encode_state(sb)
    _, h = wm.encode_ctx(cb)
    ei = torch.as_tensor(cb["exit_idx"])
    nodes = torch.as_tensor(sb["nodes"])
    flat = nodes.reshape(-1, nodes.shape[-1])
    tgt = torch.stack([flat.index_select(0, ei.reshape(-1))[:, EXIT_QUEUE_COL],
                       flat.index_select(0, ei.reshape(-1))[:, EXIT_THR_COL]],
                      dim=-1).reshape(*ei.shape, 2)
    pred = wm.decode_exits(z0, h, cb)
    cap = wm.exit_capacity(cb).unsqueeze(-1)
    em = torch.as_tensor(cb["exit_mask"]).to(tgt.dtype)
    manual = 0.0
    for col in range(2):
        manual = manual + ((((pred[..., col] - tgt[..., col])
                             / cap.squeeze(-1)) ** 2) * em).sum() / em.sum()
    assert float(out["l_exit"]) == pytest.approx(float(manual), rel=1e-5)
    # 对照:同权重的普通头在同批数据上的 l_exit 必须**不同**(残差尺确实换了)
    wm_p = CellWorldModel(z_dim=16, c_dim=16, exit_head=True)
    wm_p.load_state_dict(wm.state_dict())
    with torch.no_grad():
        wm_p.exit_var.fill_(1.0)
    out_p = unroll_loss(wm_p, batch, 1, lambdas={"exit": 1.0})
    assert abs(float(out_p["l_exit"]) - float(out["l_exit"])) > 1e-3


def test_unroll_backprop_finite():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_util=True)
    batch = _mk_batch(B=2, k=2)
    out = unroll_loss(wm, batch, 2, lambdas={"exit": 0.2, "exit_roll": 0.2})
    out["loss"].backward()
    g = wm.exit_mlp[0].weight.grad
    assert g is not None and torch.isfinite(g).all()
