"""CA 快孪生 v1:场位元胞自动机,目标 = 方案排序与 Godot ABM 一致。

用途(RP 线评估器):在 ABM 真值上校准后,做方案对比的快速评估。
本文件先在 rp6_closure_pilot 的 16 工况 × 3 臂上校准(ABM 均值为考卷)。

模型(v1 锚点,全部与 Godot 侧同源或注明近似):
- 格 0.4 m( exclusive 占据),dt=0.3 s,Moore 8 邻域;
- 速度-密度:v = V0·max(0, 1-ρ/ρjam),V0=1.34 m/s,ρjam=5.0 ped/m²
  (ABM 用 Weidmann×增益,v1 线性近似——这是已声明的差异,校准看排序);
- 门排放:budget += width×SPECIFIC_FLOW(1.3)×dt,吸收门半径 2.0 m 内
  目标本门的最近者(= ABM DOOR_REGION_RADIUS 同源);
- 静态场:各出口 BFS 测地距离(开集合只控制吸收,不删场——关门后静态牌
  指向死门的行人继续走过去 = ABM 行为);
- 引导层:cell→exit = 最近牌的 static_nearest 目标(与 StaticNearestPolicy
  同算法);retarget 臂 = 关门后各牌改指最近开着门(与 ABM retarget 臂
  同算法),一次性重指派全部 agent;
- 出生:hotspot_center(seed, region) 无理数哈希与 Godot 逐位同源,
  f×N 撒圆内(不可行走格拒绝,容量不足溢出全场),其余均匀。

预注册判读标准(写于运行前):
- 池化 Pearson(CA 2 种子均值 vs ABM 5 副本均值,48 个 工况×臂 格)≥ 0.7;
- 工况内 3 臂排序 top-1 命中 ≥ 11/16;
- close_static < noclose 方向复现 ≥ 14/16。
不达标 → 单因素调一次(门半径/ρjam/增益),仍不达标 → 如实判负。
"""
from __future__ import annotations

import json
import math
from collections import deque

import numpy as np

from .hotspot_policies import (_dist, _load_geometry, _nearest_exit_idx,
                               hotspot_center)

CELL = 0.4
DT = 0.3
V0 = 1.34
RHO_JAM = 5.0
SPECIFIC_FLOW = 1.3
DOOR_R = 2.0
MACRO_STEPS = 6.0 / DT          # 20 tick / 宏步
N_TICKS = int(360 / DT)         # 1200
N_PED = 1000
OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class CATwin:
    def __init__(self, layout_path, seed=0):
        d = json.load(open(layout_path))
        self.layout = d
        sx, sz = float(d["floor"]["size"][0]), float(d["floor"]["size"][1])
        self.nx, self.nz = int(round(sx / CELL)), int(round(sz / CELL))
        self.walkable = np.ones((self.nz, self.nx), bool)
        x0, z0 = -sx / 2, -sz / 2
        # 墙(线段,厚 0.4)栅格化:沿线采样点刷blocked
        for w in d.get("walls", []):
            fx, fz = w["from"]; tx, tz = w["to"]
            L = math.hypot(tx - fx, tz - fz)
            for t in np.linspace(0, 1, max(2, int(L / (CELL / 2)))):
                px, pz = fx + (tx - fx) * t, fz + (tz - fz) * t
                self._block_disk(px - x0, pz - z0, CELL)
        # 出口/牌
        self.exits, self.signs = _load_geometry(layout_path)
        self.exit_pos = [(e["pos"][0] - x0, e["pos"][1] - z0) for e in self.exits]
        self.exit_width = np.array([max(float(e.get("width", 1.0)), 0.1)
                                    for e in self.exits])
        self.sign_pos = [s["pos"] for s in self.signs]
        # 挖门洞:墙栅格化会漫过与墙同宽度的门缝,按出口宽度恢复通行格
        # (门心距离 < width/2 + 半格的格恢复可行走)
        gx = (np.arange(self.nx) + 0.5) * CELL          # 局部坐标(与 exit_pos 同系)
        gz = (np.arange(self.nz) + 0.5) * CELL
        self.GX, self.GZ = np.meshgrid(gx, gz)
        for (ex, ez), w_ in zip(self.exit_pos, self.exit_width):
            carve = (self.GX - ex) ** 2 + (self.GZ - ez) ** 2 \
                < (w_ / 2 + CELL / 2) ** 2
            self.walkable |= carve
        self.sign_exit = np.array([_nearest_exit_idx(s["pos"], self.exits)
                                   for s in self.signs])
        # 门吸收带(walkable 格内距门心 < DOOR_R;GX/GZ 局部坐标,已在挖洞处建)
        gx = (np.arange(self.nx) + 0.5) * CELL
        gz = (np.arange(self.nz) + 0.5) * CELL
        self.GX, self.GZ = np.meshgrid(gx, gz)
        self.door_cells = []
        for ex, ez in self.exit_pos:
            m = (self.GX - ex) ** 2 + (self.GZ - ez) ** 2 < DOOR_R ** 2
            m &= self.walkable
            self.door_cells.append(m)
        # 各出口 BFS 场(格心测地,8 邻)
        self.field = np.full((len(self.exits), self.nz, self.nx), 1e9,
                             np.float32)
        for e in range(len(self.exits)):
            self._bfs(e)
        self.x0, self.z0 = x0, z0
        self.rng = np.random.default_rng(seed)
        self.cell_to_exit = None

    # ---- 几何工具
    def _block_disk(self, px, pz, r):
        # 简化:方格覆盖(墙厚 0.4=1 格,采样步 CELL/2 保证连续)
        i0, i1 = max(0, int((pz - r) / CELL)), min(self.nz, int((pz + r) / CELL) + 1)
        j0, j1 = max(0, int((px - r) / CELL)), min(self.nx, int((px + r) / CELL) + 1)
        for i in range(i0, i1):
            for j in range(j0, j1):
                self.walkable[i, j] = False

    def _bfs(self, e):
        ex, ez = self.exit_pos[e]
        src = self.door_cells[e]
        f = self.field[e]
        dq = deque()
        for i, j in zip(*np.where(src)):
            f[i, j] = 0.0
            dq.append((int(i), int(j)))
        while dq:
            i, j = dq.popleft()
            b = f[i, j]
            for di, dj in OFFS:
                ni, nj = i + di, j + dj
                if 0 <= ni < self.nz and 0 <= nj < self.nx \
                        and self.walkable[ni, nj] and f[ni, nj] > b + 1:
                    f[ni, nj] = b + 1
                    dq.append((ni, nj))

    def _cell_of(self, x, z):
        return int((z - self.z0) / CELL), int((x - self.x0) / CELL)

    # ---- 出生(与 Godot burst 同分布)
    def spawn(self, frac, radius):
        region = self.layout["hotspot_region"]
        cx, cz = hotspot_center(self.rng.integers(1 << 31), tuple(region))
        cx -= self.x0; cz -= self.z0
        cells = np.argwhere(self.walkable)
        self.rng.shuffle(cells)
        in_circ = ((cells[:, 1] + 0.5) * CELL - cx) ** 2 + \
                  ((cells[:, 0] + 0.5) * CELL - cz) ** 2 < radius ** 2
        circ = cells[in_circ]
        rest = cells[~in_circ]
        n_hot = int(round(frac * N_PED))
        chosen = []
        if len(circ) >= n_hot:
            chosen.extend(circ[:n_hot].tolist())
            chosen.extend(rest[:N_PED - n_hot].tolist())
        else:                                   # 容量不足,溢出全场
            chosen.extend(circ.tolist())
            chosen.extend(rest[:N_PED - len(chosen)].tolist())
        return np.array(chosen[:N_PED])         # (N,2) = (iz,ix)

    # ---- 引导层
    def build_assign(self, closed=()):
        """cell→exit:最近牌的指派。closed=出口下标集合(关门后重算)。"""
        m = np.full((self.nz, self.nx), -1, np.int16)
        sp = np.array(self.sign_pos)
        for i, j in zip(*np.where(self.walkable)):
            x = self.x0 + (j + 0.5) * CELL
            z = self.z0 + (i + 0.5) * CELL
            s = int(np.argmin((sp[:, 0] - x) ** 2 + (sp[:, 1] - z) ** 2))
            e = int(self.sign_exit[s])
            if e in closed:
                # 最近开着门(与 ABM retarget 臂同算法)
                e = min((k for k in range(len(self.exits)) if k not in closed),
                        key=lambda k: _dist(self.sign_pos[s],
                                            self.exits[k]["pos"]))
            m[i, j] = e
        return m

    # ---- 单场仿真
    def run(self, frac, radius, arm="noclose", close_step=20, n_close=1,
            retarget=False):
        occ = np.zeros((self.nz, self.nx), bool)
        pos_iz, pos_ix, target = [], [], []
        for i, j in self.spawn(frac, radius):
            occ[i, j] = True
            pos_iz.append(i); pos_ix.append(j)
        pos_iz = np.array(pos_iz); pos_ix = np.array(pos_ix)
        alive = np.ones(len(pos_iz), bool)
        self.cell_to_exit = self.build_assign()
        target = self.cell_to_exit[pos_iz, pos_ix].copy()
        budget = np.zeros(len(self.exits))
        closed = set()
        self.trace = []
        for t in range(N_TICKS):
            sim_t = t * DT
            if t % 200 == 0:
                trapped = int((alive & np.isin(target, list(closed))).sum()) \
                    if closed else 0
                self.trace.append({"t": round(sim_t), "alive": int(alive.sum()),
                                   "closed": sorted(closed), "trapped": trapped})
            if arm != "noclose" and sim_t >= close_step * 6.0 and not closed:
                # 最忙门 = 门带内存活 agent 数(近似 ABM 的排队最长)
                qn = np.zeros(len(self.exits))
                for e in range(len(self.exits)):
                    qn[e] = self.door_cells[e][pos_iz[alive],
                                               pos_ix[alive]].sum()
                for e in list(np.argsort(-qn))[:n_close]:
                    closed.add(int(e))
                    budget[int(e)] = 0.0
                if retarget:
                    self.cell_to_exit = self.build_assign(closed=closed)
                    target[alive] = self.cell_to_exit[pos_iz[alive],
                                                      pos_ix[alive]]
            # 局部密度(3×3 盒滤波 × 1/格面积)
            occf = occ.astype(np.float32)
            integral = np.pad(occf, 1)[2:, 2:] + np.pad(occf, 1)[:-2, :-2] \
                + np.pad(occf, 1)[2:, :-2] + np.pad(occf, 1)[:-2, 2:] \
                + np.pad(occf, 1)[1:-1, 1:-1]
            rho = integral / 9.0 / (CELL * CELL)
            v = V0 * np.maximum(0.0, 1.0 - rho / RHO_JAM)
            p_move = np.clip(v * DT / CELL, 0.0, 1.0)
            pm = p_move[pos_iz, pos_ix]
            # 门吸收
            for e in range(len(self.exits)):
                if e in closed:
                    continue
                budget[e] += self.exit_width[e] * SPECIFIC_FLOW * DT
                if budget[e] < 1.0:
                    continue
                idx = np.where(alive & (target == e)
                               & self.door_cells[e][pos_iz, pos_ix])[0]
                if len(idx) == 0:
                    continue
                d2 = ((self.GX[pos_iz[idx], pos_ix[idx]] - self.exit_pos[e][0]) ** 2
                      + (self.GZ[pos_iz[idx], pos_ix[idx]] - self.exit_pos[e][1]) ** 2)
                idx = idx[np.argsort(d2)]
                k = int(budget[e])
                k = min(k, len(idx))
                alive[idx[:k]] = False
                occ[pos_iz[idx[:k]], pos_ix[idx[:k]]] = False
                budget[e] -= k
            # 移动(请求-仲裁)
            movers = np.where(alive & (self.rng.random(len(alive)) < pm))[0]
            if len(movers) == 0:
                continue
            self.rng.shuffle(movers)
            best_i = np.full(len(movers), -1)
            best_j = np.full(len(movers), -1)
            best_f = np.full(len(movers), 1e9)
            for di, dj in OFFS:
                ti = pos_iz[movers] + di
                tj = pos_ix[movers] + dj
                ok = (ti >= 0) & (ti < self.nz) & (tj >= 0) & (tj < self.nx)
                ok &= self.walkable[np.clip(ti, 0, self.nz - 1),
                                    np.clip(tj, 0, self.nx - 1)]
                ok &= ~occ[np.clip(ti, 0, self.nz - 1),
                           np.clip(tj, 0, self.nx - 1)]
                ok &= target[movers] >= 0
                f_ = np.where(ok, self.field[np.clip(target[movers], 0, None),
                                             np.clip(ti, 0, self.nz - 1),
                                             np.clip(tj, 0, self.nx - 1)],
                              1e9)
                better = f_ < best_f
                best_i[better] = ti[better]
                best_j[better] = tj[better]
                best_f[better] = f_[better]
            mv = movers[best_f < 1e8]
            bi, bj = best_i[best_f < 1e8], best_j[best_f < 1e8]
            # 冲突仲裁:同格多人只进一个
            _, first = np.unique(bi * self.nx + bj, return_index=True)
            mv, bi, bj = mv[first], bi[first], bj[first]
            free = ~occ[bi, bj]
            occ[pos_iz[mv[free]], pos_ix[mv[free]]] = False
            pos_iz[mv[free]], pos_ix[mv[free]] = bi[free], bj[free]
            occ[bi[free], bj[free]] = True
        return {"evac360": float((~alive).sum()) / N_PED,
                "n_closed": len(closed)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--frac", type=float, required=True)
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--arm", default="noclose")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ca = CATwin(a.layout, seed=a.seed)
    r = ca.run(a.frac, a.radius, arm=a.arm)
    r.update({"layout": a.layout, "arm": a.arm, "seed": a.seed})
    print(json.dumps(r, ensure_ascii=False))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
