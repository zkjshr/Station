"""方案11(到达+服务分解)的单元测试:恒等式、服务层演算、宽度敏感性、旧读出兼容。"""
import importlib

import numpy as np
import pytest
import torch

from station_rl.cell_world_model import CellWorldModel, build_batch
from station_rl.test_cell_state import make_cells


def _module():
    return importlib.import_module("station_rl.cell_world_model")


# ---------- 1) 到达反解恒等式 ----------

def test_arrivals_inversion_identity_roundtrip():
    cw = _module()
    queue = torch.tensor([[1.0, 2.0], [0.5, 0.0], [3.0, 1.5]])   # [T,E]
    thr = torch.tensor([[0.5, 0.0], [1.0, 0.5], [0.0, 1.0]])     # thr_t 为 t→t+1 流量
    arr = cw.arrivals_from_states(queue[:-1], queue[1:], thr[1:])
    # 逐段恒等: arrivals_t = q_{t+1} - q_t + thr_{t+1}
    expected = queue[1:] - queue[:-1] + thr[1:]
    assert torch.allclose(arr, expected)
    # 逐出口守恒
    assert torch.allclose(arr.sum(dim=0), (queue[-1] - queue[0]) + thr[1:].sum(dim=0))
    # 守恒: Σarr = q_T - q_0 + Σthr(1..T)(逐出口)
    assert torch.allclose(arr.sum(dim=0), queue[-1] - queue[0] + thr[1:].sum(dim=0))


# ---------- 2) 服务层排队演算 ----------

def test_service_step_min_cap_and_queue_recursion():
    cw = _module()
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_arrivals=True)
    cells = make_cells(ne=2, n_signs=2)          # width=4 → cap = 4/4*1.3*6/1000? 用 helper
    sb, cb = build_batch([cells], [[0, 1]])
    cap = wm.exit_capacity(cb)                    # [B,E] 份额口径
    q = torch.zeros(1, 2)
    a = torch.tensor([[0.02, 0.05]])              # 到达(份额)
    thr, qn = wm.service_step(q, a, cb)
    # 未超容: thr = 到达, 队列累积
    assert torch.allclose(thr, torch.minimum(a, cap))
    assert torch.allclose(qn, q + a - thr)
    # 超容: thr = cap, 剩余排队
    a_big = cap * 3.0
    thr2, qn2 = wm.service_step(torch.zeros_like(q), a_big, cb)
    assert torch.allclose(thr2, cap)
    assert torch.allclose(qn2, a_big - cap)
    # 梯度可流
    a_g = a_big.clone().requires_grad_(True)
    t3, _ = wm.service_step(torch.zeros_like(q), a_g, cb)
    t3.sum().backward()
    assert a_g.grad is not None and torch.isfinite(a_g.grad).all()


def test_decode_exits_arrivals_mode_nonnegative():
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_arrivals=True)
    cells = make_cells(ne=3, n_signs=2)
    sb, cb = build_batch([cells], [[0, 1]])
    z = wm.encode_state(sb)
    _, h = wm.encode_ctx(cb)
    out = wm.decode_exits(z, h, cb)
    assert out.shape == (1, 3, 2)
    assert (out[..., 1] >= 0).all()   # softplus 到达


# ---------- 3) 宽度敏感性(解析层) ----------

def test_service_width_sensitivity_monotone():
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_arrivals=True)
    cells = make_cells(ne=2, n_signs=2)
    _, cb = build_batch([cells], [[0, 1]])
    cells_wide = dict(cells)
    cells_wide["exits"] = [[r[0], r[1], r[2] * 4.0, *r[3:]] for r in cells["exits"]]
    _, cb_wide = build_batch([cells_wide], [[0, 1]])
    q0 = torch.zeros(1, 2)
    a = torch.tensor([[0.5, 0.5]])   # 远超两种宽度的容量 → 观察解析层差异
    thr_narrow, _ = wm.service_step(q0, a, cb)
    thr_wide, _ = wm.service_step(q0, a, cb_wide)
    assert (thr_wide >= thr_narrow).all()
    assert (thr_wide > thr_narrow).any()


# ---------- 4) 旧读出兼容 ----------

def test_legacy_exit_cap_model_unchanged_and_flag_conflicts():
    # 旧 exit_cap 路径不受新 flag 影响(默认关)
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_cap=True)
    cells = make_cells(ne=2, n_signs=2)
    sb, cb = build_batch([cells], [[0, 1]])
    z = wm.encode_state(sb)
    _, h = wm.encode_ctx(cb)
    out = wm.decode_exits(z, h, cb)
    assert out.shape == (1, 2, 2)
    assert wm.exit_var.shape == (2,)
    # arrivals 与 evac 互斥
    with pytest.raises(ValueError, match="互斥"):
        CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_arrivals=True,
                       exit_evac=True)
    with pytest.raises(ValueError, match="exit_head"):
        CellWorldModel(z_dim=8, c_dim=8, exit_arrivals=True)


def test_arrivals_ckpt_roundtrip(tmp_path):
    import os
    from station_rl.cell_world_model import load_cell_wm
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True, exit_arrivals=True)
    path = tmp_path / "wm.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "exit_head": True, "exit_arrivals": True}, path)
    wm2 = load_cell_wm(str(path))
    assert wm2.exit_arrivals is True and wm2.exit_var.shape == (3,)


def test_cohort_service_conserves_remaining_and_terminal_absorption():
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True)
    cells = make_cells(ne=2, n_signs=2)
    _, cb = build_batch([cells], [[0, 1]])
    cap = wm.exit_capacity(cb)
    arrivals = cap * 3.0
    remaining = cap.sum() * 0.5
    thr, queue = wm.service_step(torch.zeros_like(cap), arrivals, cb,
                                 remaining=remaining)
    assert torch.allclose(thr.sum(), remaining)
    assert (queue >= 0).all()
    assert queue.sum() <= (remaining - thr.sum() + 1e-7)
    zero_thr, zero_queue = wm.service_step(queue, arrivals, cb,
                                           remaining=torch.zeros(1))
    assert torch.count_nonzero(zero_thr) == 0
    assert torch.count_nonzero(zero_queue) == 0


def test_cohort_service_rescales_queue_and_keeps_arrival_gradients():
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True)
    _, cb = build_batch([make_cells(ne=2, n_signs=2)], [[0, 1]])
    cap = wm.exit_capacity(cb)
    queue = cap * 10.0
    remaining = cap.sum() * 2.0
    thr, next_queue = wm.service_step(queue, torch.zeros_like(cap), cb,
                                      remaining=remaining)
    assert torch.allclose(next_queue.sum(), remaining - thr.sum())
    arrivals = (cap * 3.0).clone().requires_grad_(True)
    thr, _ = wm.service_step(torch.zeros_like(cap), arrivals, cb,
                             remaining=cap.sum() * 0.5)
    thr.sum().backward()
    assert arrivals.grad is not None and torch.isfinite(arrivals.grad).all()


def test_cohort_requires_remaining_and_checkpoint_roundtrip(tmp_path):
    from station_rl.cell_world_model import load_cell_wm
    with pytest.raises(ValueError, match="exit_arrivals"):
        CellWorldModel(z_dim=8, c_dim=8, exit_head=True, cohort_dynamics=True)
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True)
    _, cb = build_batch([make_cells(ne=2, n_signs=2)], [[0, 1]])
    with pytest.raises(ValueError, match="remaining"):
        wm.service_step(torch.zeros(1, 2), torch.zeros(1, 2), cb)
    path = tmp_path / "cohort.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "exit_head": True, "exit_arrivals": True,
                "cohort_dynamics": True}, path)
    assert load_cell_wm(str(path)).cohort_dynamics is True


def test_cohort_unroll_carries_remaining_between_steps():
    cw = _module()
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True)
    cells = [make_cells(ne=2, n_signs=2) for _ in range(3)]
    steps = [build_batch([cell], [[0, 0]]) for cell in cells]
    inv = [cw.build_actionfree_ctx([cell]) for cell in cells]
    batch = {"steps": steps, "inv_ctx": inv,
             "actions": torch.zeros(1, 2, 2, dtype=torch.long),
             "rewards": torch.zeros(1, 2), "dones": torch.zeros(1, 2),
             "scale": torch.tensor([float(np.log(0.5))])}
    seen = []
    original = wm.service_step

    def spy(queue, arrivals, ctx, remaining=None):
        seen.append(None if remaining is None else remaining.detach().clone())
        return original(queue, arrivals, ctx, remaining=remaining)

    wm.service_step = spy
    out = cw.unroll_loss(wm, batch, 2, {"exit_roll": 1.0, "var": 0.0})
    assert torch.isfinite(out["loss"])
    assert seen[0].item() == pytest.approx(500.0)
    assert 0.0 <= seen[1].item() < seen[0].item()


def test_cohort_remaining_fraction_is_explicit_gru_input():
    old = CellWorldModel(z_dim=8, c_dim=8)
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True)
    assert old.dynamics.weight_ih.shape[1] == 16
    assert wm.dynamics.weight_ih.shape[1] == 18
    z = torch.randn(1, 8)
    c = torch.randn(1, 8)
    low = wm.dynamics_step(z, c, cohort_state=torch.tensor([[0.1, 0.9]]))
    high = wm.dynamics_step(z, c, cohort_state=torch.tensor([[0.9, 0.1]]))
    assert not torch.allclose(low, high)


def test_service_step_uses_actual_exit_absorb_rates():
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True,
                        exit_service_rates=[2.0, 4.0])
    wm.max_ped.fill_(1.0)
    _, cb = build_batch([make_cells(ne=2, n_signs=2)], [[0, 1]])
    cap = wm.exit_capacity(cb)
    assert torch.allclose(cap, torch.tensor([[12.0, 24.0]]))
    arrivals = cap * 2.0
    thr, queue = wm.service_step(torch.zeros_like(cap), arrivals, cb,
                                 remaining=torch.tensor([100.0]))
    assert torch.allclose(thr, cap)
    assert torch.allclose(queue, cap)
    legacy = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                            exit_arrivals=True)
    legacy.max_ped.fill_(1.0)
    assert torch.allclose(legacy.exit_capacity(cb), torch.tensor([[31.2, 31.2]]))


def test_exit_service_rates_checkpoint_roundtrip(tmp_path):
    from station_rl.cell_world_model import load_cell_wm
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, exit_service_rates=[2.0, 4.0])
    path = tmp_path / "rates.pt"
    torch.save({"state_dict": wm.state_dict(), "z_dim": 8, "c_dim": 8,
                "exit_head": True, "exit_arrivals": True,
                "exit_service_rates": [2.0, 4.0]}, path)
    loaded = load_cell_wm(str(path))
    assert loaded.exit_service_rate.tolist() == [2.0, 4.0]


def test_exit_service_rate_count_must_match_exit_slots():
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, exit_service_rates=[2.0, 4.0])
    _, cb = build_batch([make_cells(ne=3, n_signs=2)], [[0, 1, 2]])
    with pytest.raises(ValueError, match="出口数"):
        wm.exit_capacity(cb)


def test_arrival_overcapacity_loss_emphasizes_queue_forming_targets():
    cw = _module()
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True,
                        exit_service_rates=[2.0, 4.0])
    wm.max_ped.fill_(1.0)
    cells = []
    for t in range(3):
        cell = make_cells(ne=2, n_signs=2)
        if t > 0:
            cell["exits"] = [[*row[:5], 20.0] for row in cell["exits"]]
        cells.append(cell)
    steps = [build_batch([cell], [[0, 0]]) for cell in cells]
    batch = {"steps": steps,
             "inv_ctx": [cw.build_actionfree_ctx([cell]) for cell in cells],
             "actions": torch.zeros(1, 2, 2, dtype=torch.long),
             "rewards": torch.zeros(1, 2), "dones": torch.zeros(1, 2),
             "scale": torch.tensor([float(np.log(0.5))])}
    base = cw.unroll_loss(wm, batch, 2, {"exit": 1.0, "var": 0.0})
    off = cw.unroll_loss(wm, batch, 2, {"exit": 1.0, "var": 0.0,
                                        "exit_arrival_peak": 0.0})
    weighted = cw.unroll_loss(wm, batch, 2, {"exit": 1.0, "var": 0.0,
                                             "exit_arrival_peak": 4.0})
    assert float(off["loss"]) == float(base["loss"])
    assert float(weighted["l_exit"]) > float(base["l_exit"])


def test_exit_service_rates_expand_across_batch_rows():
    wm = CellWorldModel(z_dim=8, c_dim=8, exit_head=True,
                        exit_arrivals=True, exit_service_rates=[2.0, 4.0])
    wm.max_ped.fill_(1.0)
    cells = [make_cells(ne=2, n_signs=2), make_cells(ne=2, n_signs=2)]
    _, cb = build_batch(cells, [[0, 1], [0, 1]])
    assert torch.allclose(wm.exit_capacity(cb),
                          torch.tensor([[12.0, 24.0], [12.0, 24.0]]))
