# python/station_rl/layout_encoder.py
"""Layout -> typed sparse graph + R-GCN encoder (M5c).

Was: fully-connected edges + mean aggregation + mean-pool — triple signal
washout (zero topology, node-count immune, over-smoothing). Now: typed sparse
adjacency from layout geometry (space↔space gates / exit↔space / sign↔space),
per-relation message weights (R-GCN, pure torch), masked SUM-pool (node-count
sensitive — a split space must change c).

Node features (10 dims; cols 0-5 FROZEN — state_encoder.parse_obs reads
cols 3/4/5): [is_space,is_exit,is_sign, x,z, area, f6,f7,f8,f9]
  spaces: f6-7 = Euclidean dist to nearest 2 exits / floor_diag (ponytail:
          Euclidean v1; swap in BFS/visibility-graph shortest paths only if
          acceptance shows it matters)
  exits : f6   = width / _WIDTH_NORM
  signs : f6-7 = unit vector sign->target_exit, f8-9 = sin/cos(yaw_deg)
"""
from __future__ import annotations

import json
import numpy as np
import torch
from torch import nn

NODE_FEAT_DIM = 10
N_RELATIONS = 5  # space_space, exit_space, space_exit, sign_space, space_sign
_WIDTH_NORM = 4.0


def load_layout(path: str) -> dict:
    return json.load(open(path, encoding="utf-8"))


def layout_meta(layout: dict) -> dict:
    """Layout counts + obs geometry (spec 2026-08-13-obs-feature-expansion).

    dynamic_len = global dynamic block length (every window refreshes it);
    static_len = per-sign static structure row; expected_obs = full macro obs
    the VecEnv emits (= single_obs_size). density_lo = per-sign local-density
    block start (kept for Stage 2 per-agent reward decomposition). All derived
    from the same Godot macro_observer ordering — keep in sync with
    scripts/rl/macro_observer.gd obs_size()/observe()."""
    ns = len(layout.get("spaces", []))
    ne = len(layout.get("exits", []))
    n_signs = len(layout.get("signs", []))
    density_lo = ns + ne + n_signs * ne
    dynamic_len = (ns + ne + n_signs * ne + n_signs + ne + 2
                   + ne + ns * ne + ns + 2)
    static_len = 2 + ne + ns + n_signs + 1
    return {"n_spaces": ns, "n_exits": ne, "n_signs": n_signs,
            "density_lo": density_lo, "dynamic_len": dynamic_len,
            "static_len": static_len,
            "expected_obs": dynamic_len + n_signs * static_len}


def _polygon_centroid_area(poly):
    pts = np.asarray(poly, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    a = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    denom = 6.0 * a if abs(a) > 1e-6 else 1.0
    cx = np.sum((x + np.roll(x, -1)) * cross) / denom
    cy = np.sum((y + np.roll(y, -1)) * cross) / denom
    return cx, cy, abs(a)


def _rect(poly):
    p = np.asarray(poly, dtype=np.float64)
    return p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()


def _shared_gate_frac(pa, pb, gate_line):
    """Gate fraction of the shared boundary between two axis-aligned rect
    spaces; None if they don't share a boundary. ponytail: axis-aligned only
    (split variants are axis-aligned by construction); interior `walls` are
    not modeled — extend when a layout with interior walls appears."""
    ax0, ax1, az0, az1 = _rect(pa)
    bx0, bx1, bz0, bz1 = _rect(pb)
    # shared vertical edge (same x, overlapping z) or horizontal edge
    shared = None  # (axis, lo, hi, length)
    if abs(ax1 - bx0) < 1e-6 or abs(bx1 - ax0) < 1e-6:
        lo, hi = max(az0, bz0), min(az1, bz1)
        if hi - lo > 1e-6:
            shared = ("z", lo, hi, hi - lo)
    if shared is None and (abs(az1 - bz0) < 1e-6 or abs(bz1 - az0) < 1e-6):
        lo, hi = max(ax0, bx0), min(ax1, bx1)
        if hi - lo > 1e-6:
            shared = ("x", lo, hi, hi - lo)
    if shared is None:
        return None
    axis, lo, hi, length = shared
    if gate_line and axis == "x":
        gz = float(gate_line.get("z", 1e9))
        zc = az1 if abs(az1 - bz0) < 1e-6 else az0
        if abs(gz - zc) < 1e-6:
            gxs = [gx for gx in gate_line.get("gate_xs", []) if lo <= gx <= hi]
            opening = len(gxs) * float(gate_line.get("gate_width", 0.0))
            return min(opening, length) / length
    return 1.0  # touching with no barrier


def _point_in_rect(pt, poly):
    x0, x1, z0, z1 = _rect(poly)
    return x0 - 1e-6 <= pt[0] <= x1 + 1e-6 and z0 - 1e-6 <= pt[1] <= z1 + 1e-6


def _attach_space(pos, spaces, centroids):
    """Owning space by containment; fallback nearest centroid (exits/signs on
    boundaries still attach — every node must have an edge)."""
    for i, s in enumerate(spaces):
        if _point_in_rect(pos, s["polygon"]):
            return i
    d = [ (pos[0]-c[0])**2 + (pos[1]-c[1])**2 for c in centroids ]
    return int(np.argmin(d))


def build_graph(layout: dict) -> dict:
    fl = layout.get("floor", {}).get("size", [1.0, 1.0])
    ax, az = max(float(fl[0]), 1.0) / 2.0, max(float(fl[1]), 1.0) / 2.0
    an = max(float(fl[0]) * float(fl[1]), 1.0)
    diag = float(np.hypot(float(fl[0]), float(fl[1])))
    spaces = sorted(layout.get("spaces", []), key=lambda s: s["id"])
    exits = sorted(layout.get("exits", []), key=lambda e: e["id"])
    signs = layout.get("signs", [])  # signs 保持文件序:parse_obs 不配对 signs
    gate_line = layout.get("gate_line")
    ns, ne = len(spaces), len(exits)

    centroids, feats = [], []
    for s in spaces:
        cx, cz, area = _polygon_centroid_area(s["polygon"])
        centroids.append((cx, cz))
        feats.append([1.0, 0.0, 0.0, cx / ax, cz / az, area / an, 0, 0, 0, 0])
    # space exit-distance features
    epos = [(float(e["pos"][0]), float(e["pos"][1])) for e in exits]
    for i, (cx, cz) in enumerate(centroids):
        ds = sorted(np.hypot(cx - ex, cz - ez) / diag for ex, ez in epos)
        feats[i][6] = ds[0] if len(ds) > 0 else 1.0
        feats[i][7] = ds[1] if len(ds) > 1 else 1.0
    for e in exits:
        w = float(e.get("width", 1.0)) / _WIDTH_NORM
        feats.append([0.0, 1.0, 0.0, float(e["pos"][0]) / ax, float(e["pos"][1]) / az,
                      0.0, w, 0, 0, 0])
    for sg in signs:
        sx, sz = float(sg["pos"][0]), float(sg["pos"][1])
        tgt = next((p for e, p in zip(exits, epos) if e["id"] == sg.get("target_exit")), None)
        if tgt is None:
            vx, vz = 0.0, 0.0
        else:
            dx, dz = tgt[0] - sx, tgt[1] - sz
            nrm = float(np.hypot(dx, dz)) or 1.0
            vx, vz = dx / nrm, dz / nrm
        yaw = np.deg2rad(float(sg.get("yaw_deg", 0.0)))
        feats.append([0.0, 0.0, 1.0, sx / ax, sz / az, 0.0, vx, vz,
                      float(np.sin(yaw)), float(np.cos(yaw))])
    nodes = np.asarray(feats, dtype=np.float32)
    n = nodes.shape[0]

    edges = []  # (src, dst, relation, weight)
    for i in range(ns):
        for j in range(i + 1, ns):
            frac = _shared_gate_frac(spaces[i]["polygon"], spaces[j]["polygon"], gate_line)
            if frac is not None:
                edges += [(i, j, 0, frac), (j, i, 0, frac)]
    for j, e in enumerate(exits):
        i = _attach_space(epos[j], spaces, centroids)
        edges += [(ns + j, i, 1, 1.0), (i, ns + j, 2, 1.0)]
    for k, sg in enumerate(signs):
        i = _attach_space((float(sg["pos"][0]), float(sg["pos"][1])), spaces, centroids)
        edges += [(ns + ne + k, i, 3, 1.0), (i, ns + ne + k, 4, 1.0)]
    e_arr = np.asarray([(s, d) for s, d, _, _ in edges], dtype=np.int64).T
    e_type = np.asarray([t for _, _, t, _ in edges], dtype=np.int64)
    e_w = np.asarray([w for _, _, _, w in edges], dtype=np.float32)
    return {"nodes": nodes, "edge_index": e_arr, "edge_type": e_type,
            "edge_weight": e_w, "meta": layout_meta(layout),
            "node_ids": ([s["id"] for s in spaces] + [e["id"] for e in exits]
                         + [sg["id"] for sg in signs])}


def collate_graphs(graphs: list[dict]):
    """Pad nodes to N_max and offset each sample's edges into a single global
    edge list (PyG-style batching, no torch_geometric)."""
    B = len(graphs)
    N = max(g["nodes"].shape[0] for g in graphs)
    nodes = np.zeros((B, N, NODE_FEAT_DIM), np.float32)
    mask = np.zeros((B, N), bool)
    eis, ets, ews = [], [], []
    for b, g in enumerate(graphs):
        nb = g["nodes"].shape[0]
        nodes[b, :nb] = g["nodes"]
        mask[b, :nb] = True
        eis.append(g["edge_index"] + b * N)
        ets.append(g["edge_type"])
        ews.append(g["edge_weight"])
    return (nodes, np.concatenate(eis, axis=1), np.concatenate(ets),
            np.concatenate(ews), mask)


class LayoutEncoder(nn.Module):
    """2-layer R-GCN: h' = MLP(h + sum_r W_r·neighbors_r), masked SUM-pool -> c.
    Sum-pool keeps node-count information (a split space must change c); the
    magnitude growth is intentional — watch first training run for stability."""

    def __init__(self, node_feat_dim: int = NODE_FEAT_DIM, c_dim: int = 64,
                 n_relations: int = N_RELATIONS):
        super().__init__()
        self.inp = nn.Linear(node_feat_dim, c_dim)
        self.msg = nn.ModuleList([nn.Linear(c_dim, c_dim) for _ in range(n_relations)])
        self.upd = nn.Sequential(nn.Linear(c_dim, c_dim), nn.ReLU(), nn.Linear(c_dim, c_dim))
        self.upd2 = nn.Sequential(nn.Linear(c_dim, c_dim), nn.ReLU(), nn.Linear(c_dim, c_dim))

    def _agg(self, h, edge_index, edge_type, edge_weight):
        # h [B*N, F]; edge_index global (pre-offset by collate_graphs)
        msgs = torch.stack([m(h) for m in self.msg])          # [R, B*N, F]
        m = msgs[edge_type, edge_index[0]] * edge_weight.unsqueeze(-1)
        return torch.zeros_like(h).index_add_(0, edge_index[1], m)

    def forward(self, nodes, edge_index, edge_type, edge_weight, mask):
        B, N, _ = nodes.shape
        h = torch.relu(self.inp(nodes)).reshape(B * N, -1)
        ei = torch.as_tensor(edge_index)
        et = torch.as_tensor(edge_type)
        ew = torch.as_tensor(edge_weight, dtype=h.dtype)
        mask = torch.as_tensor(mask)
        for layer in (self.upd, self.upd2):
            h = torch.relu(layer(h + self._agg(h, ei, et, ew)))
        h = h.reshape(B, N, -1)
        maskf = mask.unsqueeze(-1).to(h.dtype)
        return (h * maskf).sum(1)
