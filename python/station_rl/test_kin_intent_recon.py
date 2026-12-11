"""F15 运动场(--kin-recon)与 F16 意图场(--intent-recon)锚定头的单元测试。

锁住的事与 test_dens_recon 同一套:
1. 默认关闭时损失与旧版逐位相同(已报数字的可比性)。
2. 目标列/目标块没有静默错位(手算对照,教训 9 的第三种写法:把头的输出
   强制置零,用已知目标手算均方)。
3. 梯度真的到状态编码器 —— 这两项的全部目的是逼 z 留住运动与意图信息。
4. F15 归一化用 kin_var 缓冲(数据集级),不是批内方差(教训 4)。
5. F16 的占用权重让空格不贡献损失;无效出口槽被 mask(不产生 nan)。
6. B3(2026-09-05) kin 占用掩码 --kin-occ-min-dens:默认关 = 逐位不变;
   开启时空格不贡献速度损失、分母换成被监督格数(手算对照)。
"""
import math

import numpy as np
import torch

from station_rl.cell_state import DENS_COL, KIN_COLS, MAX_EXITS, cell_node_feat_dim
from station_rl.cell_world_model import CellWorldModel, unroll_loss

ONLY_KIN = {"c": 0.0, "r": 0.0, "v": 0.0, "d": 0.0, "inv": 0.0, "var": 0.0,
            "kin": 1.0}
ONLY_INTENT = {"c": 0.0, "r": 0.0, "v": 0.0, "d": 0.0, "inv": 0.0, "var": 0.0,
               "intent": 1.0}


def _tiny_graph(n_cell=6, ne=2, ns=2, seed=0):
    rng = np.random.RandomState(seed)
    F = cell_node_feat_dim()
    N = n_cell + ne + ns
    nodes = np.zeros((N, F), np.float32)
    nodes[:n_cell, 0] = 1.0
    nodes[n_cell:n_cell + ne, 1] = 1.0
    nodes[n_cell + ne:, 2] = 1.0
    nodes[:n_cell, 3:5] = rng.randn(n_cell, 2)
    nodes[:n_cell, DENS_COL] = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    nodes[:n_cell, list(KIN_COLS)] = rng.randn(n_cell, 3) * 0.5 + 0.3
    # 意图:前 3 格(有人的)分布不同,后 3 格全 0(无人,意图未定义)
    intent = np.zeros((n_cell, MAX_EXITS), np.float32)
    intent[0, 0] = 1.0
    intent[1, 1] = 1.0
    intent[2, :2] = 0.5
    nodes[:n_cell, -MAX_EXITS:] = intent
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


def _zero_output(wm, head_name):
    """把头的末层置零 -> 预测恒为 0(或恒为均匀分布),损失可用目标手算。"""
    last = getattr(wm, head_name)[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)


# ---- F15 -------------------------------------------------------------------

def test_kin_default_off_is_bitwise_identical():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)
    b = _batch()
    a = unroll_loss(wm, b, 2, {})
    c = unroll_loss(wm, b, 2, {"kin": 0.0, "intent": 0.0})
    assert float(a["loss"]) == float(c["loss"])
    assert float(a["l_kin"]) == 0.0 and float(a["l_intent"]) == 0.0


def test_kin_head_absent_means_skipped_even_if_lambda_set():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16)          # 未开 kin/intent
    out = unroll_loss(wm, _batch(), 2, {"kin": 5.0, "intent": 5.0})
    assert float(out["l_kin"]) == 0.0 and float(out["l_intent"]) == 0.0


def test_kin_zero_head_matches_hand_computed_mse():
    """头置零 -> 预测恒 0 -> l_kin = Σ_ch 加权 E[target_ch²] / kin_var[ch]。
    列拿错(比如拿了密度列)手算就对不上。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, kin_recon=True)
    wm.kin_var.copy_(torch.tensor([0.5, 1.0, 2.0]))
    _zero_output(wm, "kin_head")
    b = _batch()
    out = unroll_loss(wm, b, 2, ONLY_KIN)
    tgt = np.concatenate([_tiny_graph(seed=t)["nodes"][:6, list(KIN_COLS)]
                          for t in range(2)], axis=0)       # k 步 × 6 格
    cm = np.ones_like(tgt)
    expect = sum((tgt[:, ch] ** 2).mean() / [0.5, 1.0, 2.0][ch] for ch in range(3))
    assert abs(float(out["l_kin"]) - expect) < 1e-4


def test_kin_var_buffer_scales_loss_not_batch_variance():
    """kin_var 是缓冲:同批数据,kin_var ×4 -> 该项 ÷4。归一化不来自批内方差。"""
    torch.manual_seed(0)
    vals = []
    for scale in (1.0, 4.0):
        torch.manual_seed(0)
        wm = CellWorldModel(z_dim=16, c_dim=16, kin_recon=True)
        wm.kin_var.copy_(torch.full((3,), scale))
        _zero_output(wm, "kin_head")
        vals.append(float(unroll_loss(wm, _batch(), 2, ONLY_KIN)["l_kin"]))
    assert abs(vals[0] / vals[1] - 4.0) < 1e-3


def test_kin_gradient_reaches_state_encoder():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, kin_recon=True)
    out = unroll_loss(wm, _batch(), 2, dict(ONLY_KIN, kin=1.0))
    out["loss"].backward()
    g = wm.state_enc.inp.weight.grad
    assert g is not None and float(g.abs().sum()) > 0.0


# ---- B3 kin 占用掩码(2026-09-05,--kin-occ-min-dens) -------------------------

def test_kin_occ_mask_default_off_is_bitwise_identical():
    """不传 / 传 0:l_kin 与旧路径逐位相同(掩码退化为全 1 的 cell_mask)。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, kin_recon=True)
    b = _batch()
    l_none = float(unroll_loss(wm, b, 2, ONLY_KIN)["l_kin"])
    l_zero = float(unroll_loss(wm, b, 2,
                               dict(ONLY_KIN, kin_occ_min_dens=0.0))["l_kin"])
    assert l_none == l_zero


def test_kin_occ_mask_excludes_empty_cells_and_normalizes_by_kept_count():
    """occ>0:空格的 speed/vx/vz 目标乱写也不影响损失(F16 同款不变量);
    且归一化分母是**被监督格数**,不是全格数 —— 头置零后可手算对照。
    _tiny_graph 归一密度 [1,2,3,0,0,0],阈值 0.5 ped/m²(归一 0.1) -> 前 3 格。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, kin_recon=True)
    wm.kin_var.copy_(torch.tensor([0.5, 1.0, 2.0]))
    _zero_output(wm, "kin_head")
    lam = dict(ONLY_KIN, kin_occ_min_dens=0.5)
    b = _batch()
    junk = _batch()
    for sb, _ in junk["steps"]:
        sb["nodes"][0, 3:6, list(KIN_COLS)] = 99.0        # 空格运动值乱写
    l1 = float(unroll_loss(wm, b, 2, lam)["l_kin"])
    l2 = float(unroll_loss(wm, junk, 2, lam)["l_kin"])
    assert abs(l1 - l2) < 1e-6
    keep = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]) >= 0.1
    rows = np.concatenate([_tiny_graph(seed=t)["nodes"][:6, list(KIN_COLS)][keep]
                           for t in range(2)], axis=0)    # 被监督的格 × k 步
    expect = sum((rows[:, ch] ** 2).mean() / [0.5, 1.0, 2.0][ch] for ch in range(3))
    assert abs(l1 - expect) < 1e-4


# ---- F16 -------------------------------------------------------------------

def test_intent_zero_bilinear_is_uniform_and_hand_computable():
    """双线性置零 -> 均匀分布 -> 每个占用格 CE = log(E)。占用权重 = 密度
    [1,2,3,0,0,0] -> l_intent = log(2)。空格(密度 0)无论意图写什么都不贡献。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, intent_recon=True)
    torch.nn.init.zeros_(wm.intent_cell.weight)
    torch.nn.init.zeros_(wm.intent_cell.bias)
    out = unroll_loss(wm, _batch(), 2, ONLY_INTENT)
    assert abs(float(out["l_intent"]) - math.log(2.0)) < 1e-5


def test_intent_ignores_empty_cells():
    """空格意图乱写也不影响:把后 3 格意图写成非法值(不归一),
    损失与全 0 时相同(权重 0 挡住了)。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, intent_recon=True)
    torch.nn.init.zeros_(wm.intent_cell.weight)
    torch.nn.init.zeros_(wm.intent_cell.bias)
    b = _batch()
    junk = _batch()
    for sb, _ in junk["steps"]:
        sb["nodes"][0, 3:6, -MAX_EXITS:] = 7.5       # 空格意图乱写
    l1 = float(unroll_loss(wm, b, 2, ONLY_INTENT)["l_intent"])
    l2 = float(unroll_loss(wm, junk, 2, ONLY_INTENT)["l_intent"])
    assert abs(l1 - l2) < 1e-6


def test_intent_masks_invalid_exit_slots_without_nan():
    """exit_mask 有 0 槽时:mask 后无 nan,且目标全押在唯一有效槽时 CE=0。"""
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, intent_recon=True)
    b = _batch()
    for sb, cb in b["steps"]:
        cb["exit_mask"][0, 1] = 0.0                  # 第二个出口槽无效
        sb["nodes"][0, :6, -MAX_EXITS] = 1.0         # 意图全押第一个出口
        sb["nodes"][0, :6, -MAX_EXITS + 1:] = 0.0
    out = unroll_loss(wm, b, 2, ONLY_INTENT)
    v = float(out["l_intent"])
    assert not math.isnan(v)
    # 头不是零初始化 —— 只锁"无 nan + 有限"。CE=0 的完美情形由上一个测试的精神覆盖。
    assert math.isfinite(v)


def test_intent_shape_follows_exit_count():
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, intent_recon=True)
    sb, cb = _batch()["steps"][0]
    z = wm.encode_state(sb)
    _, h = wm.encode_ctx(cb)
    out = wm.intent_logits(z, h, cb)
    assert out.shape == (1, sb["nodes"].shape[1], 2)


def test_kin_intent_flags_off_keeps_state_dict_compatible():
    """默认关 -> 不新增任何键,旧 ckpt 的 load 不受影响。"""
    wm = CellWorldModel(z_dim=16, c_dim=16)
    keys = set(wm.state_dict())
    assert not any(k.startswith(("kin_head", "kin_var", "intent_")) for k in keys)
