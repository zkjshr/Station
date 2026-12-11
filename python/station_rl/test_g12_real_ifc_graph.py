# python/station_rl/test_g12_real_ifc_graph.py
"""G12 S3: 真实 IFC(PCERT)端到端的 WM 静态图适配 smoke。

夹具 = 真实管线产物(已入库):
  stages/ifc_real/pcert_building/graph.json          (IFC 解析 + sidecar)
  stages/ifc_real/pcert_building/observe_cells.json  (Godot 场景实测观测)
断言: 节点/边计数、出口/牌按 ID 字母序、sign→exit 候选边合法、
换动作不改静态布局(static_layout_signature 不变式)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from station_rl.bim_graph_adapter import (bim_graph_to_wm_graph,
                                          static_layout_signature)
from station_rl.cell_state import REL_SIGN_EXIT

_REPO = Path(__file__).resolve().parents[2]
_DIR = _REPO / "stages/ifc_real/pcert_building"


@pytest.fixture
def bim_graph():
    return json.loads((_DIR / "graph.json").read_text(encoding="utf-8"))


@pytest.fixture
def cells():
    return json.loads((_DIR / "observe_cells.json").read_text(encoding="utf-8"))


def test_real_ifc_node_and_edge_counts(bim_graph, cells):
    graph = bim_graph_to_wm_graph(bim_graph, cells)
    n_cells = sum(1 for w in cells["walkable"] if w > 0.0)
    assert n_cells > 0
    assert graph["nodes"].shape[0] == n_cells + 2 + 1     # 2 出口 + 1 牌
    assert graph["exit_ids"] == ["exit_back", "exit_front"]  # 字母序不变式
    assert graph["sign_ids"] == ["sign_hall"]
    # 牌候选边: sign_hall 可指 exit_back / exit_front 两个出口
    # (顺序随 sidecar candidate_exit_ids 书写序,按集合断言)
    assert sorted(graph["candidate_edges"]) == [(0, 0), (0, 1)]
    # 观测时牌指向默认 exit_front(字母序下标 1)
    assert graph["sign_targets"] == [1]


def test_real_ifc_static_layout_invariant_under_action(bim_graph, cells):
    graph_a = bim_graph_to_wm_graph(bim_graph, cells)
    graph_b = bim_graph_to_wm_graph(bim_graph, cells, sign_targets=[0])
    graph_c = bim_graph_to_wm_graph(bim_graph, cells, sign_targets=[-1])
    np.testing.assert_array_equal(static_layout_signature(graph_a),
                                  static_layout_signature(graph_b))
    np.testing.assert_array_equal(static_layout_signature(graph_a),
                                  static_layout_signature(graph_c))
    for g, n_edges in ((graph_a, 1), (graph_b, 1), (graph_c, 0)):
        assert int(np.sum(g["edge_type"] == REL_SIGN_EXIT)) == n_edges


def test_real_ifc_input_order_normalized_by_ids(bim_graph, cells):
    permuted = dict(bim_graph)
    permuted["exits"] = list(reversed(bim_graph["exits"]))
    graph = bim_graph_to_wm_graph(permuted, cells)
    assert graph["exit_ids"] == ["exit_back", "exit_front"]
    assert graph["sign_targets"] == [1]     # 仍指向 exit_front,与输入顺序无关
