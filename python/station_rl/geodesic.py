# python/station_rl/geodesic.py
"""单元图上的出口测地距离场(Dijkstra)。

为什么需要它
------------
`cells_to_graph` 只连 4 邻域,边权是**相邻两格**的绕行比。"从这里到出口要绕多远"
是全局最短路量,2 层消息传递(= 10 m 感受野)在 160 m 的场地上算不出来。与其指望
GNN 现学最短路算法,不如一次预计算好当节点特征。

边长换算
--------
`connect ∈ (0, 1]` = 直线距离 ÷ navmesh 绕行距离。所以两格中心之间的**实际可走
距离** ≈ cell / connect;connect→0 表示被墙掐断,不连边。
"""
from __future__ import annotations

import heapq

import numpy as np

#: 低于此值视为不连通(与 cell_state._CONNECT_EPS 同语义)。
CONNECT_EPS = 1e-3


def _grid(cells: dict):
    g = cells["grid"]
    return (int(g["nz"]), int(g["nx"]), float(g["ox"]), float(g["oz"]),
            float(g["cell"]))


def _adj(cells: dict) -> list[list[tuple[int, float]]]:
    """-> 邻接表 [(邻居线性下标, 边长米)]。不可通行格没有出边。"""
    nz, nx, _, _, cell = _grid(cells)
    n = nz * nx
    walk = np.asarray(cells["walkable"], np.float32).reshape(n)
    conn = np.asarray(cells["connect"], np.float32).reshape(n, 2)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        if walk[i] <= 0.0:
            continue
        iz, ix = divmod(i, nx)
        for d, (jz, jx) in enumerate(((iz, ix + 1), (iz + 1, ix))):
            if jx >= nx or jz >= nz:
                continue
            j = jz * nx + jx
            if walk[j] <= 0.0:
                continue
            c = float(conn[i, d])
            if c <= CONNECT_EPS:
                continue
            w = cell / c
            adj[i].append((j, w))
            adj[j].append((i, w))
    return adj


def _nearest_walkable(cells: dict, x: float, z: float) -> int:
    """出口常贴墙,落点可能不可通行 —— 退到最近的可通行格。"""
    nz, nx, ox, oz, cell = _grid(cells)
    n = nz * nx
    walk = np.asarray(cells["walkable"], np.float32).reshape(n)
    ix = min(max(int((x - ox) / cell), 0), nx - 1)
    iz = min(max(int((z - oz) / cell), 0), nz - 1)
    i = iz * nx + ix
    if walk[i] > 0.0:
        return i
    ok = np.flatnonzero(walk > 0.0)
    if not len(ok):
        return i
    izs, ixs = np.divmod(ok, nx)
    cx = ox + (ixs + 0.5) * cell
    cz = oz + (izs + 0.5) * cell
    return int(ok[np.argmin((cx - x) ** 2 + (cz - z) ** 2)])


def geodesic_to_exits(cells: dict) -> np.ndarray:
    """-> [n_cells, n_exits] 每格到每个出口的可走距离(米)。不可达 = inf。

    n_cells = nz*nx(**未**过滤不可通行格,与栅格视图同序);不可通行格整行 inf。
    """
    nz, nx, _, _, _ = _grid(cells)
    n = nz * nx
    ne = len(cells["exit_ids"])
    out = np.full((n, ne), np.inf, dtype=np.float32)
    if ne == 0:
        return out
    adj = _adj(cells)
    for j, row in enumerate(cells["exits"]):
        s = _nearest_walkable(cells, float(row[0]), float(row[1]))
        dist = np.full(n, np.inf, dtype=np.float64)
        dist[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            d, i = heapq.heappop(pq)
            if d > dist[i]:
                continue
            for k, w in adj[i]:
                nd = d + w
                if nd < dist[k]:
                    dist[k] = nd
                    heapq.heappush(pq, (nd, k))
        out[:, j] = dist.astype(np.float32)
    return out


#: 几何是**静态**的:同一布局的每个 (episode, t) 都会重建图,重复跑 Dijkstra 太贵。
#: 键取 walkable / connect / exits 三块字节的哈希 —— 它们一确定,距离场就确定。
_GEO_CACHE: dict[bytes, np.ndarray] = {}
_GEO_CACHE_MAX = 256


def _geo_key(cells: dict) -> bytes:
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for k in ("walkable", "connect"):
        h.update(np.ascontiguousarray(np.asarray(cells[k], np.float32)).tobytes())
    h.update(np.ascontiguousarray(
        np.asarray(cells["exits"], np.float32).reshape(-1, 6)[:, :3]).tobytes())
    return h.digest()


def geodesic_to_exits_cached(cells: dict) -> np.ndarray:
    """`geodesic_to_exits` 的记忆化版本。训练时每步建图都要用,必须走这条。"""
    k = _geo_key(cells)
    hit = _GEO_CACHE.get(k)
    if hit is None:
        if len(_GEO_CACHE) >= _GEO_CACHE_MAX:
            _GEO_CACHE.clear()
        hit = geodesic_to_exits(cells)
        _GEO_CACHE[k] = hit
    return hit


def geodesic_node_feat(cells: dict, max_exits: int) -> np.ndarray:
    """-> [nz*nx, max_exits] 归一化的测地距离节点特征(F2)。

    归一化用场地对角线长:换场景不引入新的定标常数。不可达 / 不可通行 = 1.0
    (= "比场地对角线还远"),与"距离 0"在数值上离得最远,不会被误读成近。
    """
    nz, nx, _, _, cell = _grid(cells)
    diag = float(np.hypot(nx * cell, nz * cell)) or 1.0
    gd = geodesic_to_exits_cached(cells)
    out = np.ones((nz * nx, max_exits), dtype=np.float32)
    ne = min(gd.shape[1], max_exits)
    if ne:
        d = np.clip(gd[:, :ne] / diag, 0.0, 1.0)
        out[:, :ne] = np.where(np.isfinite(d), d, 1.0)
    return out


def geodesic_features(cells: dict) -> dict:
    """布局级几何标量(F0 上界探针 / 机制指标用)。

    只用静态量 —— 不含密度、速度、意图,那些是状态不是几何。
    """
    nz, nx, _, _, cell = _grid(cells)
    n = nz * nx
    walk = np.asarray(cells["walkable"], np.float32).reshape(n)
    conn = np.asarray(cells["connect"], np.float32).reshape(n, 2)
    gd = geodesic_to_exits(cells)
    nearest = gd.min(axis=1)                       # 每格到最近出口
    ok = np.isfinite(nearest) & (walk > 0.0)
    per_exit = np.where(np.isfinite(gd), gd, np.nan)
    with np.errstate(invalid="ignore"):
        exit_mean = np.nanmean(per_exit[walk > 0.0], axis=0) if ok.any() else \
            np.zeros(gd.shape[1], np.float32)
    exits = np.asarray(cells["exits"], np.float32).reshape(-1, 6)
    reach = float(ok.sum()) / max(1.0, float((walk > 0.0).sum()))
    d = nearest[ok] if ok.any() else np.zeros(1, np.float32)
    return {
        "n_walkable": float((walk > 0.0).sum()),
        "area": float((walk > 0.0).sum()) * cell * cell,
        "n_cells_grid": float(n),
        "size_x": float(nx) * cell,
        "size_z": float(nz) * cell,
        "n_exits": float(gd.shape[1]),
        "geo_mean": float(d.mean()),
        "geo_max": float(d.max()),
        "geo_p90": float(np.percentile(d, 90)),
        "geo_std": float(d.std()),
        "geo_reachable_frac": reach,
        # 出口间测地距离的不均衡度 = "有没有某个出口特别远"
        "exit_geo_spread": float(np.nanstd(exit_mean)) if gd.shape[1] > 1 else 0.0,
        "exit_geo_mean": float(np.nanmean(exit_mean)),
        "exit_width_mean": float(exits[:, 2].mean()) if len(exits) else 0.0,
        "exit_width_min": float(exits[:, 2].min()) if len(exits) else 0.0,
        "connect_mean": float(conn[walk > 0.0].mean()) if (walk > 0.0).any() else 0.0,
        "connect_blocked_frac": float((conn <= CONNECT_EPS).mean()),
    }


#: `geodesic_features` 的键序。下游按这个顺序拼特征向量,不要靠 dict 迭代序。
GEO_KEYS = (
    "n_walkable", "area", "n_cells_grid", "size_x", "size_z", "n_exits",
    "geo_mean", "geo_max", "geo_p90", "geo_std", "geo_reachable_frac",
    "exit_geo_spread", "exit_geo_mean", "exit_width_mean", "exit_width_min",
    "connect_mean", "connect_blocked_frac")
