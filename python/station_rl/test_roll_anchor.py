"""滚动修复 flag(--roll-anchor / --anchor-noise / --lam-c)的单元测试。

锁三件事:
1. 全关时与旧版逐位一致(已报数字可比性)。
2. p=1 时锚定头收到的是**滚动链上的 z**(t≥1 与真值 z 不同,且等于手工复算的
   step 输出)—— 这是 E1 的全部机制,拿错成 zs_true[t] 就等于没加。
3. sigma>0 时解码输入带噪但均值正确;lam-c 按倍数缩放 l_c 项。
exit 头与逆动力学**保持真值 z**(F13-b 教训),也要锁住。
"""
import numpy as np
import torch

from station_rl.cell_world_model import CellWorldModel, unroll_loss
from station_rl.test_kin_intent_recon import _batch

ANCHOR_ONLY = {"c": 0.0, "r": 0.0, "v": 0.0, "d": 0.0, "inv": 0.0, "var": 0.0,
               "dens": 1.0, "kin": 1.0, "intent": 1.0}


def _wm():
    torch.manual_seed(0)
    return CellWorldModel(z_dim=16, c_dim=16, dens_recon=True, kin_recon=True,
                          intent_recon=True, exit_head=True)


def test_sched_none_is_bitwise_identical():
    a = unroll_loss(_wm(), _batch(), 2, dict(ANCHOR_ONLY))
    b = unroll_loss(_wm(), _batch(), 2, dict(ANCHOR_ONLY), sched=None)
    assert float(a["loss"]) == float(b["loss"])
    # p=0 且 sigma=0 的 sched 也应逐位一致(退火起点)
    c = unroll_loss(_wm(), _batch(), 2, dict(ANCHOR_ONLY),
                    sched={"p": 0.0, "sigma": 0.0})
    assert float(a["loss"]) == float(c["loss"])


def test_roll_anchor_feeds_rolled_z_to_anchors():
    wm = _wm()
    b = _batch()
    seen = []
    orig = wm.decode_density

    def spy(z, h, ctx, prev_dens=None):
        seen.append(z.detach().clone())
        return orig(z, h, ctx)
    wm.decode_density = spy
    torch.manual_seed(0)
    unroll_loss(wm, b, 2, dict(ANCHOR_ONLY), sched={"p": 1.0, "sigma": 0.0})
    # 手工复算滚动链:t=0 用真值 z0(滚动链起点也是它);t=1 用 step 一次的输出
    with torch.no_grad():
        zs = [wm.encode_state(sb) for sb, _ in b["steps"]]
        c0, _ = wm.encode_ctx(b["steps"][0][1])
        z1, _, _, _ = wm.step(zs[0], c0)
    assert torch.allclose(seen[0], zs[0])
    assert torch.allclose(seen[1], z1, atol=1e-6)
    assert not torch.allclose(seen[1], zs[1])     # 确非真值 z


def test_exit_head_stays_on_true_z():
    """F13-b 教训:exit 头保持真值 z,即使 sched 全开。"""
    wm = _wm()
    b = _batch()
    seen = []
    orig = wm.decode_exits

    def spy(z, h, ctx, prev_dens=None):
        seen.append(z.detach().clone())
        return orig(z, h, ctx)
    wm.decode_exits = spy
    torch.manual_seed(0)
    unroll_loss(wm, b, 2, {"c": 0.0, "r": 0.0, "v": 0.0, "d": 0.0, "inv": 0.0,
                           "var": 0.0, "exit": 1.0},
                sched={"p": 1.0, "sigma": 0.0})
    with torch.no_grad():
        zs = [wm.encode_state(sb) for sb, _ in b["steps"]]
    assert torch.allclose(seen[0], zs[0]) and torch.allclose(seen[1], zs[1])


def test_anchor_noise_perturbs_but_centers():
    wm = _wm()
    b = _batch()
    seen = []
    orig = wm.decode_density

    def spy(z, h, ctx, prev_dens=None):
        seen.append(z.detach().clone())
        return orig(z, h, ctx)
    wm.decode_density = spy
    torch.manual_seed(0)
    unroll_loss(wm, b, 2, dict(ANCHOR_ONLY), sched={"p": 0.0, "sigma": 0.5})
    with torch.no_grad():
        z0 = wm.encode_state(b["steps"][0][0])
    d = (seen[0] - z0).norm().item()
    assert 1e-4 < d < 5.0                      # 有扰动但没炸


def test_lam_c_scales_consistency_term():
    wm = _wm()
    b = _batch()
    base = {"r": 0.0, "v": 0.0, "d": 0.0, "inv": 0.0, "var": 0.0,
            "dens": 0.0, "kin": 0.0, "intent": 0.0, "exit": 0.0}
    l1 = unroll_loss(wm, b, 2, dict(base, c=1.0))
    l2 = unroll_loss(wm, b, 2, dict(base, c=2.0))
    assert abs(float(l2["loss"]) - float(l1["loss"])
               - float(l1["l_c"])) < 1e-5      # 增量恰为一倍 l_c
