# python/station_rl/state_encoder.py
"""State encoder: variable-dim zoned macro obs -> fixed scalars + per-entity
set -> DeepSet -> fixed-dim z (spec decision 5). Entity count varies with
layout; the set encoder keeps z fixed-dim so the world model is
layout-compatible without retraining (the M6 surrogate enabler)."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from station_rl.layout_encoder import build_graph

SCALAR_DIM = 2        # [evacuated_ratio, time_norm]
ENTITY_FEAT_DIM = 6   # [is_space, is_exit, v1(density/queue), v2(area/evac_frac), x, z]

def parse_obs(obs: np.ndarray, meta: dict, layout: dict):
    ns, ne = meta["n_spaces"], meta["n_exits"]
    obs = np.asarray(obs, dtype=np.float32)
    densities = obs[0:ns]
    queues = obs[ns:ns + ne]
    n_signs = meta["n_signs"]
    # sign one-hot 块 (n_signs*ne) 后紧跟每牌局部密度块 (n_signs),evac_frac 再后移。
    # legacy(2026-08-13 obs 扩充之前采的 npz):无局部密度块,obs 就是
    # [densities, queues, sign_onehot, evac_frac, ratio, time],长度 = 该值。
    onehot_hi = ns + ne + n_signs * ne
    legacy = obs.shape[0] == onehot_hi + ne + 2
    ef_lo = onehot_hi if legacy else onehot_hi + n_signs
    evac_frac = obs[ef_lo: ef_lo + ne]
    # ratio/time_norm 不再在尾部(2026-08-13 扩充后静态块在末尾):用固定偏移。
    ratio_lo = ef_lo + ne
    scalars = np.array([obs[ratio_lo], obs[ratio_lo + 1]], dtype=np.float32)
    # entity 几何复用 build_graph 的节点特征(space: cx,cz,area;exit: x,z)。
    # 显式 id→几何配对:obs densities/queues 是 Godot 字母序(_space_ids/_exit_ids
    # 已 sort),build_graph 节点也按 id 排序——双保险防任何一端排序漂移。
    g = build_graph(layout)
    nodes, ids = g["nodes"], g["node_ids"]
    row = {nid: nodes[k] for k, nid in enumerate(ids)}
    space_ids = sorted(s["id"] for s in layout["spaces"])
    exit_ids = sorted(e["id"] for e in layout["exits"])
    ent = np.zeros((ns + ne, ENTITY_FEAT_DIM), dtype=np.float32)
    for i, sid in enumerate(space_ids):
        r = row[sid]
        ent[i] = [1, 0, densities[i], r[5], r[3], r[4]]
    for j, eid in enumerate(exit_ids):
        r = row[eid]
        ent[ns + j] = [0, 1, queues[j], evac_frac[j], r[3], r[4]]
    mask = np.ones(ns + ne, dtype=bool)
    return scalars, ent, mask

class StateEncoder(nn.Module):
    """z = MLP(cat[scalar_emb, masked-mean(entity_emb)])."""
    def __init__(self, scalar_dim: int = SCALAR_DIM, entity_feat_dim: int = ENTITY_FEAT_DIM, z_dim: int = 64):
        super().__init__()
        self.scalar_head = nn.Sequential(nn.Linear(scalar_dim, z_dim), nn.ReLU())
        self.entity_head = nn.Sequential(nn.Linear(entity_feat_dim, z_dim), nn.ReLU(), nn.Linear(z_dim, z_dim))
        self.fuse = nn.Sequential(nn.Linear(2 * z_dim, z_dim), nn.ReLU(), nn.Linear(z_dim, z_dim))

    def forward(self, scalars, entities, mask):
        se = self.scalar_head(scalars)                          # [B,z]
        ee = self.entity_head(entities)                         # [B,Ne,z]
        maskf = mask.unsqueeze(-1).to(ee.dtype)
        pooled = (ee * maskf).sum(1) / maskf.sum(1).clamp(min=1.0)  # [B,z]
        return self.fuse(torch.cat([se, pooled], dim=-1))       # [B,z]
