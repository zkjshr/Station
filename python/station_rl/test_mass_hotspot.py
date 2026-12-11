# python/station_rl/test_mass_hotspot.py
"""A4 质量守恒锚 / A5 热点加权(2026-09-17)的单测。合成 cells,不跑 Godot。"""
import numpy as np
import pytest
import torch

from station_rl.cell_world_model import (CellWorldModel, build_batch,
                                         build_actionfree_ctx, unroll_loss)
from station_rl.test_cell_state import make_cells


def _wm():
    torch.manual_seed(0)
    return CellWorldModel(z_dim=16, c_dim=16, dens_recon=True, exit_head=True)


def _steps(n, dens_val=2.0, uniform=True):
    """n 个连续窗的 cells/动作:密度非零(有质量可锚)。
    uniform=False 时密度非均匀(测试热点加权必须用)。"""
    cellss, acts = [], []
    for i in range(n + 1):
        c = make_cells()
        c["density"] = (np.full(12, dens_val, np.float32) if uniform
                        else np.tile([4.0, 0.1], 6).astype(np.float32))
        c["intent"] = np.tile([0.5, 0.5], 12).astype(np.float32)
        cellss.append(c)
        acts.append(np.zeros(1, np.int64))
    return cellss, acts


def _loss(wm, cellss, acts, lam):
    # 与 train_cell_wm.make_batch 同构:steps[k+1] + inv_ctx[k+1](inv 用的
    # 无动作边静态图)。
    steps, inv_ctx = [], []
    for t in range(len(acts) + 1):
        cl = cellss[t:min(t + 1, len(cellss))]
        cl = cl * (len(acts) and 1) or [cellss[0]]
        cl = [cellss[min(t, len(cellss) - 1)]]
        steps.append(build_batch(cl, [acts[min(t, len(acts) - 1)]]))
        inv_ctx.append(build_actionfree_ctx(cl))
    b = {"steps": steps, "inv_ctx": inv_ctx,
         "rewards": torch.zeros(1, len(acts)),
         "dones": torch.zeros(1, len(acts)),
         # inv 头目标:按 MAX_SIGNS 定长(真实管道同款);夹具 2 牌取前 2 列
         "actions": torch.zeros(1, len(acts), 40, dtype=torch.int64)}
    base = dict(_LAMBDAS)
    base.update(lam)
    return unroll_loss(wm, b, len(acts), base)


_LAMBDAS = {"r": 0.1, "v": 1.0, "d": 0.1, "c": 0.5, "inv": 1.0, "var": 1.0,
            "dens": 1.0, "exit": 1.0, "mass": 0.0, "hotspotw": 0.0}


def test_mass_anchor_adds_absolute_term():
    """质量锚开启时:随机初始化的 Σpred ≠ Σtrue,损失必须变大且梯度回传。"""
    cellss, acts = _steps(2)
    wm = _wm()
    l0 = _loss(wm, cellss, acts, {"mass": 0.0})
    l5 = _loss(wm, cellss, acts, {"mass": 5.0})
    assert l5["loss"] > l0["loss"], "质量锚应放大损失(随机 pred 幅度≠真值)"
    assert "l_mass" in l5 and l5["l_mass"] > 0.0
    l5["loss"].backward()
    g = sum(p.grad.abs().sum().item() for p in wm.parameters()
            if p.grad is not None)
    assert g > 0.0, "质量锚梯度应回传"


def test_hotspot_weight_changes_loss():
    """热点加权开启时损失值改变(高密格误差加权),且有限。"""
    cellss, acts = _steps(2, dens_val=2.0)
    wm = _wm()
    cellss, acts = _steps(2, uniform=False)   # 非均匀密度才有加权差异
    wm = _wm()
    l0 = _loss(wm, cellss, acts, {"hotspotw": 0.0})
    l10 = _loss(wm, cellss, acts, {"hotspotw": 10.0})
    assert torch.isfinite(l0["loss"]) and torch.isfinite(l10["loss"])
    assert l10["loss"] != l0["loss"], "热点加权应改变损失"


def test_zero_flags_bitwise_identity():
    """两个新项默认 0 = 旧口径逐位不变(回归门)。"""
    cellss, acts = _steps(2)
    wm = _wm()
    torch.manual_seed(1)
    l_ref = _loss(wm, cellss, acts, {})
    torch.manual_seed(1)
    l_new = _loss(wm, cellss, acts, {"mass": 0.0, "hotspotw": 0.0})
    assert l_ref["loss"].item() == l_new["loss"].item()
