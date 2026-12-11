# python/station_rl/test_flow_head.py
"""spec 2026-08-15-wm-exit-flow-decoder §8 的回归锁。

重点不是"代码能跑",而是锁住三件**已经踩过或差点踩到**的事:
  1. 流量目标只有一处定义(两处各写一份是 obs 偏移量漂移那类事故的温床);
  2. masked softmax 真的按组归一、且真的看 mask(mask 被无声忽略最难发现);
  3. 验证集按布局切而不是按样本切(按样本切选出的"最优步"仍然是过拟合那一步)。
"""
from __future__ import annotations

import inspect

import numpy as np
import torch

from station_rl import wm_flow_ceiling, wm_flow_head, wm_flow_probe_z
from station_rl.wm_flow_ceiling import build_flow_table
from station_rl.wm_flow_head import group_softmax, train_head


def test_flow_target_has_single_definition():
    """头与探针都必须**复用** wm_flow_ceiling 的目标构造,不许各写一份。"""
    for mod in (wm_flow_head, wm_flow_probe_z):
        src = inspect.getsource(mod)
        assert "from station_rl.wm_flow_ceiling import" in src, mod.__name__
        # 不许出现自造的 share 计算
        assert "y_share" not in src.replace('T["y_share"]', "").replace(
            '"y_share"', ""), f"{mod.__name__} 里像是自己算了一份 share"


def test_group_softmax_sums_to_one_per_group():
    logit = torch.tensor([1.0, 2.0, 3.0, -1.0, 0.5])
    gidx = torch.tensor([0, 0, 0, 1, 1])
    p = group_softmax(logit, gidx, 2)
    assert np.isclose(float(p[:3].sum()), 1.0)
    assert np.isclose(float(p[3:].sum()), 1.0)


def test_group_softmax_handles_variable_group_sizes():
    """3 出口的组与 6 出口的组混在一个批里,各自独立归一。"""
    logit = torch.randn(9)
    gidx = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1])
    p = group_softmax(logit, gidx, 2)
    assert np.isclose(float(p[:3].sum()), 1.0)
    assert np.isclose(float(p[3:].sum()), 1.0)


def test_group_softmax_is_shift_invariant_and_not_global():
    """组内加常数不改结果(数值稳定);而把两组并成一组**必须**改结果 ——
    否则说明分组被无声忽略了,等于在全批上做了一次 softmax。"""
    logit = torch.tensor([1.0, 2.0, 5.0, 6.0])
    two = group_softmax(logit, torch.tensor([0, 0, 1, 1]), 2)
    one = group_softmax(logit, torch.tensor([0, 0, 0, 0]), 1)
    assert not np.allclose(two.numpy(), one.numpy())
    shifted = group_softmax(logit + torch.tensor([10.0, 10.0, 0.0, 0.0]),
                            torch.tensor([0, 0, 1, 1]), 2)
    assert np.allclose(two.numpy(), shifted.numpy(), atol=1e-6)


def test_val_split_is_by_layout_not_by_sample():
    """train_head 留出的验证布局不得同时出现在训练侧。"""
    rng = np.random.default_rng(0)
    n_lay, per = 6, 20
    LF = np.repeat([f"L{i}" for i in range(n_lay)], per)
    ds = {"X": rng.normal(size=(n_lay * per, 8)).astype(np.float32),
          "Y": rng.random(n_lay * per).astype(np.float32),
          "G": np.arange(n_lay * per) // 2,
          "LF": LF}
    seen = {}

    orig = wm_flow_head.r2_rel

    def spy(pred, Y):
        seen["n_val"] = len(Y)
        return orig(pred, Y)

    wm_flow_head.r2_rel = spy
    try:
        train_head(ds, seed=0, steps=2, hidden=4, val_layouts=2,
                   log_every=0, eval_every=1)
    finally:
        wm_flow_head.r2_rel = orig
    # 2 个布局 × 20 样本 = 40:证明切的是布局整块,而不是随机样本
    assert seen["n_val"] == 40, seen


def test_horizon_leaves_expected_window_starts():
    """T_use=21、agg=1、h=15 -> 起点数 = 21-1-15 = 5。

    spec 初稿写成 6,这条锁住真实值 —— 窗口起点数直接决定样本量,记错会让
    "样本够不够"的判断建立在假数上。
    """
    T_use, agg, horizon = 21, 1, 15
    starts = len(range(T_use - agg - horizon))
    assert starts == 5
    src = inspect.getsource(build_flow_table)
    assert "range(T - agg - horizon)" in src, "目标表的窗口循环变了,本锁需同步更新"


# ---------------------------------------------------------------- 曲线目标(§12.4 1)

def _fake_curve_inputs(monkey_TP, ne_of):
    """给 build_flow_curve_table 塞一份假的吞吐表,避免测试依赖 1.1 GB 的 npz。"""
    T, N, _ = monkey_TP.shape
    lf = np.array([f"L{i % 3}.tscn" for i in range(N)])
    return lambda npz_path, k: (monkey_TP, ne_of, lf, T, N)


def test_curve_slice_equals_single_point_table():
    """曲线目标在 h=horizon 处**必须**与单点目标逐元素相同(重排后)。

    这是"目标只有一处定义"在曲线版上的实质性检验:比断言 import 语句强得多 ——
    份额的分母、空窗处理、出口顺序任何一处漂移都会在这里炸。
    """
    rng = np.random.default_rng(0)
    T, N, ne_max, horizon = 21, 7, 4, 15
    TP = rng.random((T, N, ne_max)) * 3.0
    ne_of = np.array([4, 3, 4, 2, 4, 3, 4], np.int64)
    for r in range(N):                       # padding 列必须是 0
        TP[:, r, ne_of[r]:] = 0.0
    orig = wm_flow_ceiling.collect_exit_flows
    wm_flow_ceiling.collect_exit_flows = _fake_curve_inputs(TP, ne_of)
    try:
        c = wm_flow_ceiling.build_flow_curve_table("x", 15, horizon,
                                                   drop_empty=False)
    finally:
        wm_flow_ceiling.collect_exit_flows = orig
    m = c["H"] == horizon
    o = np.lexsort((c["idx_j"][m], c["idx_t0"][m], c["idx_r"][m]))
    # 单点表的等价算式(此处直接用定义重算,而不是调 build_flow_table —— 那需要真 npz)
    want = []
    for r in range(N):
        for t in range(T - 1 - horizon):
            fut = TP[t + horizon, r, :ne_of[r]]
            want.extend(fut / max(1e-9, fut.sum()))
    assert np.allclose(c["y_share"][m].ravel()[o], np.asarray(want))


def test_curve_shares_sum_to_one_per_horizon_after_dropping_empty():
    """剔除空窗后,**每个 (t0, h, episode) 组**的份额和必须为 1。

    空窗组(目标窗口内没人出去)分母为 0、y 全 0,而 masked softmax 输出恒和为 1 ——
    留着它们等于给所有臂加一份构造性误差,且空窗比例随 h 变化(h=1 时 27%,h=15 时
    6%),会让逐视界 R² 不可比。
    """
    rng = np.random.default_rng(1)
    T, N, ne_max, horizon = 12, 5, 3, 6
    TP = rng.random((T, N, ne_max))
    ne_of = np.full(N, 3, np.int64)
    TP[3] = 0.0                              # 人为造一个全空时刻
    orig = wm_flow_ceiling.collect_exit_flows
    wm_flow_ceiling.collect_exit_flows = _fake_curve_inputs(TP, ne_of)
    try:
        keep = wm_flow_ceiling.build_flow_curve_table("x", 15, horizon)
        allrows = wm_flow_ceiling.build_flow_curve_table("x", 15, horizon,
                                                        drop_empty=False)
    finally:
        wm_flow_ceiling.collect_exit_flows = orig
    assert allrows["n_dropped"] > 0, "造的全空时刻没被识别出来"
    assert len(keep["y_share"]) == len(allrows["y_share"]) - allrows["n_dropped"]
    for h in range(1, horizon + 1):
        m = keep["H"] == h
        if not m.any():
            continue
        _, inv = np.unique(keep["G"][m], return_inverse=True)
        s = np.bincount(inv, weights=keep["y_share"][m].ravel())
        assert np.allclose(s, 1.0), (h, s.min(), s.max())


def test_curve_arm_row_order_matches_table():
    """特征装配的行序假设(t0 -> h -> episode -> 出口)与目标表一致。

    build_curve_arms 用 curve['idx_*'] 做**向量化**索引,一旦目标表改了行序而这边
    没跟上,X 与 Y 会静默错位 —— 成绩会变成噪声,但不会报错。这条锁住那个契约。
    """
    rng = np.random.default_rng(2)
    T, N, ne_max, horizon = 10, 4, 3, 4
    TP = rng.random((T, N, ne_max)) + 0.1
    ne_of = np.array([3, 2, 3, 3], np.int64)
    for r in range(N):
        TP[:, r, ne_of[r]:] = 0.0
    orig = wm_flow_ceiling.collect_exit_flows
    wm_flow_ceiling.collect_exit_flows = _fake_curve_inputs(TP, ne_of)
    try:
        c = wm_flow_ceiling.build_flow_curve_table("x", 15, horizon,
                                                   drop_empty=False)
    finally:
        wm_flow_ceiling.collect_exit_flows = orig
    n_blk = int(ne_of.sum())
    # 前 n_blk 行必须是 (t0=0, h=1),按 episode 再按出口
    assert (c["idx_t0"][:n_blk] == 0).all()
    assert (c["H"][:n_blk] == 1).all()
    assert (c["idx_r"][:n_blk] == np.repeat(np.arange(N), ne_of)).all()
    assert (c["idx_j"][:n_blk] ==
            np.concatenate([np.arange(n) for n in ne_of])).all()
    # 第二块必须是 (t0=0, h=2) —— h 在 episode 外层
    assert (c["H"][n_blk:2 * n_blk] == 2).all()
    assert (c["idx_t0"][n_blk:2 * n_blk] == 0).all()
    # 组 id 在 (t0, h, episode) 上唯一
    key = c["idx_t0"] * 1000 + c["H"] * 100 + c["idx_r"]
    assert len(np.unique(key)) == len(np.unique(c["G"]))

