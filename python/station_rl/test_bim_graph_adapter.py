from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from station_rl.bim_graph_adapter import bim_graph_to_wm_graph, merge_bim_cells, static_layout_signature
from station_rl.cell_state import REL_SIGN_EXIT

_REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def bim_graph():
    return json.loads((_REPO / "stages/ifc_sample/sample_bim_evac_graph.json").read_text(encoding="utf-8"))


@pytest.fixture
def cells():
    return json.loads((_REPO / "stages/ifc_sample/sample_observe_cells.json").read_text(encoding="utf-8"))


def test_graph_node_and_edge_counts(bim_graph, cells):
    graph = bim_graph_to_wm_graph(bim_graph, cells)
    n_cells = sum(1 for w in cells["walkable"] if w > 0.0)
    assert graph["nodes"].shape[0] == n_cells + 1 + 1
    assert graph["exit_ids"] == ["exit_main"]
    assert graph["sign_ids"] == ["sign_main"]
    assert graph["candidate_edges"] == [(0, 0)]


def test_changing_action_does_not_change_static_layout_nodes(bim_graph, cells):
    graph_a = bim_graph_to_wm_graph(bim_graph, cells)
    graph_b = bim_graph_to_wm_graph(bim_graph, cells, sign_targets=[-1])
    np.testing.assert_array_equal(static_layout_signature(graph_a), static_layout_signature(graph_b))
    action_edges_a = int(np.sum(graph_a["edge_type"] == REL_SIGN_EXIT))
    action_edges_b = int(np.sum(graph_b["edge_type"] == REL_SIGN_EXIT))
    assert action_edges_a == 1
    assert action_edges_b == 0


def test_input_object_order_is_normalized_by_bim_ids(bim_graph, cells):
    permuted = dict(bim_graph)
    permuted["exits"] = list(reversed(bim_graph["exits"]))
    permuted["signs"] = list(reversed(bim_graph["signs"]))
    graph = bim_graph_to_wm_graph(permuted, cells)
    assert graph["exit_ids"] == sorted(e["id"] for e in bim_graph["exits"])
    assert graph["sign_ids"] == sorted(s["id"] for s in bim_graph["signs"])
    assert graph["sign_targets"] == [0]


def test_rejects_missing_exit(cells):
    bad = {"exits": [], "signs": []}
    with pytest.raises(ValueError, match="exit count mismatch"):
        merge_bim_cells(bad, cells)
