"""T2 服从率条件轴的单元测试。

锁四件事:
1. cells_to_graph:有 compliance 键 -> 末列追加(F+1,全节点广播同值);无键不变。
2. 模型 flag:F_in+1;默认关时与旧形状一致。
3. 敏感性:不同服从率 -> encode+step 输出必须不同(条件真的进了通路)。
4. _env_compliance 解析与 pedestrian.gd 语义一致(未设/ideal/字面值)。
"""
import os

import numpy as np
import torch

from station_rl.cell_state import cell_node_feat_dim, cells_to_graph
from station_rl.cell_world_model import CellWorldModel
from station_rl.collect_data import _env_compliance
from station_rl.test_kin_intent_recon import _tiny_graph


def _cells_with(comp):
    """_tiny_graph 是图不是 cells;直接构造最小 cells dict 走 cells_to_graph。"""
    n = 4
    return {
        "grid": {"nx": 2, "nz": 2, "cell": 5.0, "ox": -5.0, "oz": -5.0,
                 "size_x": 10.0, "size_z": 10.0},
        "density": np.full(n, 0.2, np.float32),
        "speed": np.full(n, 0.5, np.float32),
        "vx": np.zeros(n, np.float32), "vz": np.zeros(n, np.float32),
        "walkable": np.ones(n, np.float32),
        "intent": np.zeros(n * 2, np.float32),
        "exit_ids": ["e0", "e1"],
        "exits": [[0.0, 4.0, 2.0, 0.1, 0.0, 0.0], [0.0, -4.0, 2.0, 0.1, 0.0, 0.0]],
        "sign_ids": ["s0"], "signs": [[0.0, 0.0, 0.0, 1.0, 0.1]],
        "sign_targets": [0],
        "connect": np.ones(n * 2, np.float32),
        "compliance": comp,
    }


def test_graph_appends_column_when_present():
    g0 = cells_to_graph(_cells_with(0.4))
    g1 = cells_to_graph(_cells_with(1.0))
    base = cells_to_graph({k: v for k, v in _cells_with(0.4).items()
                           if k != "compliance"})
    F = cell_node_feat_dim()
    # 2026-09-16 契约收紧:恒宽 F,缺键 = 1.0(全员服从基线)
    assert g0["nodes"].shape[1] == F
    assert base["nodes"].shape[1] == F
    assert np.allclose(g0["nodes"][:, -1], 0.4)
    assert np.allclose(g1["nodes"][:, -1], 1.0)
    assert np.allclose(base["nodes"][:, -1], 1.0)


def test_model_flag_same_input_dim():
    """2026-09-16 契约收紧:compliance 列恒在(node 宽恒 = cell_node_feat_dim()),
    flag 只决定该列是否被使用,不再改输入维度。"""
    a = CellWorldModel(z_dim=16, c_dim=16)
    b = CellWorldModel(z_dim=16, c_dim=16, compliance_cond=True)
    wa = a.state_enc.inp.weight.shape[1]
    wb = b.state_enc.inp.weight.shape[1]
    assert wa == wb == cell_node_feat_dim()


def test_compliance_changes_step_output():
    """同图同 z,只换服从率列 -> step 输出必须不同(端到端敏感性)。"""
    from station_rl.cell_world_model import build_batch
    torch.manual_seed(0)
    wm = CellWorldModel(z_dim=16, c_dim=16, compliance_cond=True)
    sa, ca_ = build_batch([_cells_with(0.2)], [np.zeros(1, np.int64)])
    sb, cb_ = build_batch([_cells_with(0.9)], [np.zeros(1, np.int64)])
    with torch.no_grad():
        za = wm.encode_state(sa)
        zb = wm.encode_state(sb)
        ca, _ = wm.encode_ctx(ca_)
        cb, _ = wm.encode_ctx(cb_)
        za1, _, _, _ = wm.step(za, ca)
        zb1, _, _, _ = wm.step(zb, cb)
    assert not torch.allclose(za1, zb1)


def test_env_compliance_parsing(monkeypatch):
    monkeypatch.delenv("STATION_SIGN_COMPLIANCE", raising=False)
    assert _env_compliance() == 0.60
    monkeypatch.setenv("STATION_SIGN_COMPLIANCE", "ideal")
    assert _env_compliance() == 1.0
    monkeypatch.setenv("STATION_SIGN_COMPLIANCE", "-1")
    assert _env_compliance() == 1.0
    monkeypatch.setenv("STATION_SIGN_COMPLIANCE", "0.8")
    assert abs(_env_compliance() - 0.8) < 1e-9
    monkeypatch.setenv("STATION_SIGN_COMPLIANCE", "1.7")   # clamp
    assert _env_compliance() == 1.0
