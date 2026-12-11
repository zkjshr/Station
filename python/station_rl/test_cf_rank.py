"""F13-c 反事实排序损失的测试。"""
import numpy as np
import torch

from station_rl.cell_world_model import cf_rank_loss
from station_rl.test_dens_recon import _batch


class _FakeWM:
    """用可控的 decode_exits 替掉真模型,直接检验损失的排序语义。"""

    def __init__(self, per_arm):
        self.per_arm = per_arm       # 每次 decode 返回的吞吐(按调用顺序切换)
        self.calls = 0

    def encode_state(self, sb):
        return torch.zeros(len(np.asarray(sb["nodes"])), 4)

    def encode_ctx(self, cb):
        return torch.zeros(1, 4), torch.zeros(1, 4)

    def step(self, z, c):
        return z, None, None, None

    def decode_exits(self, z, h, cb):
        v = self.per_arm[0] if self.calls < self.n_first else self.per_arm[1]
        self.calls += 1
        B = z.shape[0]
        E = np.asarray(cb["exit_mask"]).shape[1]
        out = torch.zeros(B, E, 2)
        out[..., 1] = v
        return out


def _pair(k=2, B=1):
    a, b = _batch(k), _batch(k)
    if B > 1:                          # 复制成 B 个样本
        for batch in (a, b):
            for t in range(k + 1):
                sb, cb = batch["steps"][t]
                for d in (sb, cb):
                    for key in ("nodes", "mask", "cell_mask", "grid_iz", "grid_ix",
                                "sign_idx", "exit_idx", "sign_mask", "exit_mask"):
                        d[key] = np.repeat(d[key], B, axis=0)
    for key in ("nodes",):                      # 初始状态设为一致(调用方的前提)
        b["steps"][0][0][key] = a["steps"][0][0][key].copy()
    return a, b


def test_correct_order_gives_lower_loss_than_wrong_order():
    """真值 A>B 时,预测 A>B 的损失必须小于预测 A<B。"""
    k = 2
    a, b = _pair(k)
    td = np.array([1.0])
    wm_ok = _FakeWM([0.5, 0.1]); wm_ok.n_first = k
    wm_bad = _FakeWM([0.1, 0.5]); wm_bad.n_first = k
    lo = float(cf_rank_loss(wm_ok, a, b, k, td))
    hi = float(cf_rank_loss(wm_bad, a, b, k, td))
    assert lo < hi


def test_ambiguous_pair_gets_near_zero_weight():
    """真值差≈0 的对(真值本身分不出高下)权重应≈0,不该影响损失。

    用两对:第一对真值差很大、第二对≈0。把第二对的真值符号翻过来,损失应几乎不变。
    """
    k = 2
    a, b = _pair(k, B=2)
    wm1 = _FakeWM([0.5, 0.1]); wm1.n_first = k
    wm2 = _FakeWM([0.5, 0.1]); wm2.n_first = k
    l1 = float(cf_rank_loss(wm1, a, b, k, np.array([5.0, 1e-9])))
    l2 = float(cf_rank_loss(wm2, a, b, k, np.array([5.0, -1e-9])))
    assert abs(l1 - l2) < 1e-6


def test_identical_arms_give_exactly_zero_gradient():
    """两个臂完全相同时 预测差≡0,梯度精确抵消 —— 这是损失应有的行为,
    也说明「梯度是否流动」的测试必须让两个臂**真的不同**。"""
    from station_rl.cell_world_model import CellWorldModel
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cap=True)
    k = 2
    a, b = _pair(k)
    cf_rank_loss(wm, a, b, k, np.array([1.0])).backward()
    assert float(wm.state_enc.inp.weight.grad.abs().sum()) == 0.0


def test_sign_only_matters_not_scale():
    """真值差放大 100 倍,单对损失不变(只用符号,幅度仅用于**对之间**加权)。"""
    k = 2
    a, b = _pair(k)
    wm1 = _FakeWM([0.5, 0.1]); wm1.n_first = k
    wm2 = _FakeWM([0.5, 0.1]); wm2.n_first = k
    assert abs(float(cf_rank_loss(wm1, a, b, k, np.array([1.0])))
               - float(cf_rank_loss(wm2, a, b, k, np.array([100.0])))) < 1e-12


def test_gradient_flows_when_arms_differ():
    """两个臂不同时,梯度必须到编码器与动力学 —— 否则这一项等于没加。

    假图里没有动作边,所以这里用 ctx 的**门宽列**制造差异(容量参数化下它直接
    改变吞吐预测),充当「不同动作」的替身。
    """
    from station_rl.cell_state import EXIT_WIDTH_COL
    from station_rl.cell_world_model import CellWorldModel
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, exit_head=True, exit_cap=True)
    k = 2
    a, b = _pair(k)
    for t in range(k):
        b["steps"][t][1]["nodes"][:, :, EXIT_WIDTH_COL] = 0.75
    loss = cf_rank_loss(wm, a, b, k, np.array([1.0]))
    loss.backward()
    assert float(wm.state_enc.inp.weight.grad.abs().sum()) > 0.0
    assert float(wm.dynamics.weight_ih.grad.abs().sum()) > 0.0


class _FakeRewardWM:
    """G10 E-target: decode_exits 给 0,奖励通过 step 的 r 通道给(按臂切换)。"""
    def __init__(self, per_arm, n_first):
        self.per_arm, self.n_first = per_arm, n_first
        self.calls = 0
    def encode_state(self, sb):
        return torch.zeros(len(np.asarray(sb["nodes"])), 4)
    def encode_ctx(self, cb):
        return torch.zeros(1, 4), torch.zeros(1, 4)
    def step(self, z, c):
        arm = 0 if self.calls < self.n_first else 1
        B = z.shape[0]
        r = torch.full((B,), float(self.per_arm[arm]))
        self.calls += 1
        return z, r, None, None
    def decode_exits(self, z, h, cb):
        B = z.shape[0]
        E = np.asarray(cb["exit_mask"]).shape[1]
        return torch.zeros(B, E, 2)


def test_cf_target_thr_default_matches_old_behavior():
    """默认 target='thr'(显式传)与不传一致,排序语义保持。"""
    k = 2
    a, b = _pair(k)
    td = np.array([1.0])
    wm_ok = _FakeWM([0.5, 0.1]); wm_ok.n_first = k
    lo = float(cf_rank_loss(wm_ok, a, b, k, td, target="thr"))
    wm_ok2 = _FakeWM([0.5, 0.1]); wm_ok2.n_first = k
    lo_default = float(cf_rank_loss(wm_ok2, a, b, k, td))
    assert lo == lo_default


def test_cf_target_reward_ordering():
    """target='reward':预测累计 reward 与真值同序损失 < 反序。"""
    k = 2
    a, b = _pair(k)
    td = np.array([1.0])                       # 真值 A>B(累计 reward)
    wm_ok = _FakeRewardWM([0.5, 0.1], n_first=k)    # A 奖励高
    wm_bad = _FakeRewardWM([0.1, 0.5], n_first=k)   # A 奖励低(反序)
    lo = float(cf_rank_loss(wm_ok, a, b, k, td, target="reward"))
    hi = float(cf_rank_loss(wm_bad, a, b, k, td, target="reward"))
    assert lo < hi


class _FakeValueWM:
    """G10 E-cfvalue: value 头 v(只取第一步)按臂切换,reward 头给 0。"""
    def __init__(self, per_arm, n_first):
        self.per_arm, self.n_first = per_arm, n_first
        self.calls = 0
    def encode_state(self, sb):
        return torch.zeros(len(np.asarray(sb["nodes"])), 4)
    def encode_ctx(self, cb):
        return torch.zeros(1, 4), torch.zeros(1, 4)
    def step(self, z, c):
        arm = 0 if self.calls < self.n_first else 1
        B = z.shape[0]
        v = torch.full((B,), float(self.per_arm[arm]))
        r = torch.zeros(B)
        self.calls += 1
        return z, r, v, None
    def decode_exits(self, z, h, cb):
        B = z.shape[0]
        E = np.asarray(cb["exit_mask"]).shape[1]
        return torch.zeros(B, E, 2)


def test_cf_target_value_ordering():
    """target='value':value 头(第一步整窗 return-to-go)与真值同序损失 < 反序。"""
    k = 2
    a, b = _pair(k)
    td = np.array([1.0])                       # 真值 A>B(累计 reward)
    wm_ok = _FakeValueWM([0.5, 0.1], n_first=k)    # A value 高
    wm_bad = _FakeValueWM([0.1, 0.5], n_first=k)   # A value 低(反序)
    lo = float(cf_rank_loss(wm_ok, a, b, k, td, target="value"))
    hi = float(cf_rank_loss(wm_bad, a, b, k, td, target="value"))
    assert lo < hi


def test_cf_target_value_uses_only_first_step():
    """value 目标下,后续步 v 的变化不应影响损失(与评测 score_value 同口径)。

    把第 2 步的 v 置为反向大值;若实现误做逐步累加,同序/反序的排序会被破坏。
    """
    k = 2
    a, b = _pair(k)
    td = np.array([1.0])

    class _WM(_FakeValueWM):
        def step(self, z, c):
            arm = 0 if self.calls < self.n_first else 1
            t_in_arm = self.calls if arm == 0 else self.calls - self.n_first
            B = z.shape[0]
            v0 = float(self.per_arm[arm])
            # 第二步给一个反向、幅度更大的干扰值;正确实现只用第一步 v
            v = torch.full((B,), v0 if t_in_arm == 0 else -10.0 * self.per_arm[arm])
            r = torch.zeros(B)
            self.calls += 1
            return z, r, v, None

    lo = float(cf_rank_loss(_WM([0.5, 0.1], n_first=k), a, b, k, td, target="value"))
    hi = float(cf_rank_loss(_WM([0.1, 0.5], n_first=k), a, b, k, td, target="value"))
    assert lo < hi


# ---- B4 cf 组 t0 竞态守卫(2026-09-05) ---------------------------------------

def test_cf_group_t0_guard_drops_only_inconsistent_member():
    """竞态坏行(出生快照不同)被剔除,组保留;干净组原样通过。"""
    import numpy as np
    from station_rl.train_cell_wm import _filter_cf_groups_by_t0
    R = np.zeros((4, 2, 1, 2, 2), np.float32)
    R[1, 0, 0, 0, 0] = 5.0                    # 行1 的 t0 与其他行不同(坏行)
    sel = np.arange(4)
    groups = {"gA": [0, 1, 2], "gB": [2, 3]}
    out, dropped = _filter_cf_groups_by_t0(groups, R, sel)
    assert dropped == 1
    assert out["gA"] == [0, 2]                # 坏行剔除,组保留
    assert out["gB"] == [2, 3]                # 干净组原样
    # 组只剩 1 行时整组淘汰
    out2, dropped2 = _filter_cf_groups_by_t0({"gC": [0, 1]}, R, sel)
    assert dropped2 == 1 and "gC" not in out2


def test_cf_group_t0_guard_noop_on_clean_data():
    """干净数据(逐位一致)零剔除 —— v1 类数据行为不变。"""
    import numpy as np
    from station_rl.train_cell_wm import _filter_cf_groups_by_t0
    R = np.full((3, 2, 1, 2, 2), 0.5, np.float32)
    out, dropped = _filter_cf_groups_by_t0({"g": [0, 1, 2]}, R, np.arange(3))
    assert dropped == 0 and out["g"] == [0, 1, 2]
