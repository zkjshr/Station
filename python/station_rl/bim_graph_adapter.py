"""Adapter from canonical BIM evacuation graph + Godot cells to WM graph inputs."""
from __future__ import annotations

from typing import Any

import numpy as np

from station_rl.cell_state import (
    MAX_EXITS,
    REL_EXIT_SIGN,
    REL_SIGN_EXIT,
    cells_to_graph,
    static_only_nodes,
)


def _index_by_id(items: list[dict[str, Any]], item_type: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        item_id = item.get("id")
        if not item_id:
            raise ValueError(f"{item_type} is missing id")
        if item_id in out:
            raise ValueError(f"duplicate {item_type} id {item_id!r}")
        out[item_id] = item
    return out


def merge_bim_cells(bim_graph: dict[str, Any], cells: dict[str, Any], max_exits: int = MAX_EXITS, sign_targets: list[int] | None = None) -> dict[str, Any]:
    """Return a cells dict whose exit/sign IDs and rows are aligned to BIM IDs."""
    out = dict(cells)
    bim_exits = _index_by_id(bim_graph.get("exits", []), "exit")
    bim_signs = _index_by_id(bim_graph.get("signs", []), "sign")

    exit_ids = sorted(bim_exits)
    sign_ids = sorted(bim_signs)
    if len(exit_ids) > max_exits:
        raise ValueError(f"exits {len(exit_ids)} > max_exits {max_exits}")
    if len(exit_ids) != len(out.get("exit_ids", [])):
        raise ValueError(f"exit count mismatch: BIM={len(exit_ids)} cells={len(out.get('exit_ids', []))}")
    if len(sign_ids) != len(out.get("sign_ids", [])):
        raise ValueError(f"sign count mismatch: BIM={len(sign_ids)} cells={len(out.get('sign_ids', []))}")

    exit_pos_to_bim = {
        (round(float(e["pos"][0]), 6), round(float(e["pos"][1]), 6)): eid for eid, e in bim_exits.items()
    }
    sign_pos_to_bim = {
        (round(float(s["pos"][0]), 6), round(float(s["pos"][1]), 6)): sid for sid, s in bim_signs.items()
    }
    exit_order: list[int] = []
    for row in out.get("exits", []):
        key = (round(float(row[0]), 6), round(float(row[1]), 6))
        if key not in exit_pos_to_bim:
            raise ValueError(f"Godot exit row {key} has no matching BIM exit")
        exit_order.append(exit_ids.index(exit_pos_to_bim[key]))
    sign_order: list[int] = []
    for row in out.get("signs", []):
        key = (round(float(row[0]), 6), round(float(row[1]), 6))
        if key not in sign_pos_to_bim:
            raise ValueError(f"Godot sign row {key} has no matching BIM sign")
        sign_order.append(sign_ids.index(sign_pos_to_bim[key]))

    out["exit_ids"] = exit_ids
    out["sign_ids"] = sign_ids
    out["exits"] = [out["exits"][i] for i in exit_order]
    signs = [out["signs"][i] for i in sign_order]
    out["signs"] = signs

    if sign_targets is None:
        targets = []
        for sign_id in sign_ids:
            default_target = bim_signs[sign_id].get("default_exit_id")
            targets.append(-1 if default_target is None else exit_ids.index(default_target))
    else:
        if len(sign_targets) != len(sign_ids):
            raise ValueError(f"sign_targets length {len(sign_targets)} != sign count {len(sign_ids)}")
        targets = list(sign_targets)
        for target in targets:
            if target != -1 and not 0 <= target < len(exit_ids):
                raise ValueError(f"invalid sign target {target}")
    out["sign_targets"] = targets
    out["bim_graph"] = {
        "space_ids": [s["id"] for s in bim_graph.get("spaces", [])],
        "candidate_exit_ids": {sid: list(bim_signs[sid].get("candidate_exit_ids", [])) for sid in sign_ids},
        "provenance": bim_graph.get("provenance", {}),
    }
    return out


def _candidate_edges(graph: dict[str, Any], bim_graph: dict[str, Any]) -> list[tuple[int, int]]:
    exit_ids = list(graph["exit_ids"])
    sign_ids = list(graph["sign_ids"])
    edges: list[tuple[int, int]] = []
    for sign in sorted(bim_graph.get("signs", []), key=lambda x: x["id"]):
        si = sign_ids.index(sign["id"])
        for exit_id in sign.get("candidate_exit_ids", []):
            if exit_id not in exit_ids:
                raise ValueError(f"sign {sign['id']} candidate exit {exit_id!r} missing from exits")
            edges.append((si, exit_ids.index(exit_id)))
    return edges


def bim_graph_to_wm_graph(bim_graph: dict[str, Any], cells: dict[str, Any], max_exits: int = MAX_EXITS, sign_targets: list[int] | None = None) -> dict[str, Any]:
    merged = merge_bim_cells(bim_graph, cells, max_exits=max_exits, sign_targets=sign_targets)
    graph = cells_to_graph(merged, max_exits=max_exits)
    graph["bim"] = merged["bim_graph"]
    graph["candidate_edges"] = _candidate_edges(graph, bim_graph)
    return graph


def static_layout_signature(graph: dict[str, Any], max_exits: int = MAX_EXITS) -> np.ndarray:
    """Static node features only; used to prove actions do not alter layout state."""
    return static_only_nodes(graph, max_exits=max_exits)
