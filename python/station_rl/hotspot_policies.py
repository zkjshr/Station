"""三臂对照的两个新策略臂(spec 2026-08-10 §3,只测不训)。

- StaticNearestPolicy: 每牌指几何最近出口(真实部署基线,读布局坐标预算,固定)。
- OracleDetourPolicy: 热点感知绕行全知上界。覆盖热点的牌(其最近出口==热点
  最近出口=过载)改指最宽的非过载出口,其余牌保持各自最近。

两臂均 duck-type RulePolicy(act/update 同签名),供 hotspot_headroom_test 三臂
对照。出口按 id **字母序**排,与 Godot `_exit_ids()` / obs / 动作槽位一致 ——
这条是硬要求;而"恰好是哪四个名字"不是。2026-08-15 起布局生成会扰动出口数量
(3–5,设计文档 F4),所以只校验字母序与数量下界,不再钉死 EXIT_ORDER 那四个名字
(旧断言会让 static_nearest / oracle_detour / conc@m 在任何变体布局上直接崩)。
圆心 hash 与 crowd_manager._hotspot_center 逐位同源(驱动层据此复现注入)。
"""
from __future__ import annotations

import json

import numpy as np

#: 基础布局的出口名。仅用于基础布局的一致性自检,**不是**全局不变量。
EXIT_ORDER = ("exit_east", "exit_north", "exit_south", "exit_west")


def hotspot_center(seed: int, region):
    """旧随机圆心布局的哈希(仅兼容旧 hotspot_region 布局)。"""
    x0, z0, w, h = region
    cx = x0 + ((seed * 0.61803398875) % 1.0) * w
    cz = z0 + ((seed * 0.41421356237) % 1.0) * h
    return (cx, cz)


def hot_block_center(seed: int, base_rect, rows: int = 5, cols: int = 3,
                     block_rows: int = 2, block_cols: int = 2):
    """与 Godot crowd_manager._hot_block_rect 逐位同源(黄金比哈希选 2×2 块,勿改常数)。

    base_rect = [x0, z0, x1, z1](场景 HotZone 范围);行 0 = z 最小,列 0 = x 最小。
    """
    x0, z0, x1, z1 = [float(v) for v in base_rect]
    rows, cols = max(int(rows), 1), max(int(cols), 1)
    brow = min(max(int(block_rows), 1), rows)
    bcol = min(max(int(block_cols), 1), cols)
    n_pos = (rows - brow + 1) * (cols - bcol + 1)
    idx = min(int(((float(seed) * 0.61803398875) % 1.0) * n_pos), n_pos - 1)
    row0 = idx // (cols - bcol + 1)
    col0 = idx % (cols - bcol + 1)
    bw = (x1 - x0) * bcol / cols
    bh = (z1 - z0) * brow / rows
    cx = x0 + (x1 - x0) * col0 / cols + bw * 0.5
    cz = z0 + (z1 - z0) * row0 / rows + bh * 0.5
    return (cx, cz)


def _load_geometry(layout_path):
    d = json.load(open(layout_path))
    exits = sorted(d["exits"], key=lambda e: e["id"])  # 字母序 = 槽位序
    ids = [e["id"] for e in exits]
    if len(ids) < 2:
        raise ValueError(f"布局出口数 {len(ids)} < 2,几何臂无从分派:{ids}")
    if ids != sorted(ids):
        raise AssertionError(f"出口未按字母序:{ids}")   # 与动作槽位对齐的前提
    signs = sorted(d["signs"], key=lambda s: s["id"])
    return exits, signs


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _nearest_exit_idx(pos, exits):
    return min(range(len(exits)), key=lambda e: _dist(pos, exits[e]["pos"]))


def _static_acts(exits, signs):
    return np.array([_nearest_exit_idx(s["pos"], exits) for s in signs],
                    dtype=np.int64)


class StaticNearestPolicy:
    """每牌恒指几何最近出口(固定,不随 obs 变)。"""

    def __init__(self, layout_path, n_agents, n_actions):
        exits, signs = _load_geometry(layout_path)
        assert len(signs) == n_agents
        self._acts = _static_acts(exits, signs)

    def act(self, obs):
        return (self._acts.copy(), np.zeros(len(self._acts), np.float32), 0.0)

    def update(self, batch):
        return {}


class OracleDetourPolicy(StaticNearestPolicy):
    """热点感知绕行全知上界。set_hotspot 注入本回合圆心后,覆盖牌改指富余远出口。"""

    def __init__(self, layout_path, n_agents, n_actions):
        super().__init__(layout_path, n_agents, n_actions)
        self._base_acts = self._acts.copy()  # 每回合 set_hotspot 的基准
        exits, _ = _load_geometry(layout_path)
        self._exits = exits
        self._widths = np.array([float(e.get("width", 1.0)) for e in exits])

    def set_hotspot(self, center):
        overloaded = _nearest_exit_idx(center, self._exits)
        # 富余出口 = 最宽的非过载出口(保守启发式,spec §3)
        spare = max((e for e in range(len(self._exits)) if e != overloaded),
                    key=lambda e: self._widths[e])
        acts = self._base_acts.copy()  # 从最近分配出发,跨回合可复用
        for i in range(len(acts)):
            if int(acts[i]) == overloaded:  # 覆盖牌:最近=过载出口
                acts[i] = spare
        self._acts = acts


class AllToExitPolicy:
    """`allto@e`:全部牌恒指出口 e(RP3 候选上界臂:系统性"全员集一门"扫描)。

    e 按出口 id 字典序(与动作槽位同源);e ≥ 出口数时按模回绕(布局出口数
    4-6 不等,统一给 allto@0..5 时,少出口布局会有重复候选——对取 max 的
    上界无害,只浪费少量重复运行)。
    """

    def __init__(self, n_agents, n_actions, e):
        self._acts = np.full(int(n_agents), int(e) % max(int(n_actions), 1),
                             dtype=np.int64)

    def act(self, obs):
        return (self._acts.copy(), np.zeros(len(self._acts), np.float32), 0.0)

    def update(self, batch):
        return {}


class BalancedPolicy:
    """`balanced`:容量均衡静态分配(布局几何可算,不读 obs、不知热点)。

    代表"一个称职的静态设计者":逐牌在**几何最近的两候选出口**里选
    (已分配份额+1)/width 更低者——以宽度为容量代理做贪心均衡,同时避免
    把牌指到横穿全场的远门。确定性、无种子。
    """

    def __init__(self, layout_path, n_agents, n_actions):
        exits, signs = _load_geometry(layout_path)
        if len(signs) != n_agents:
            raise ValueError(f"布局牌数 {len(signs)} != n_agents {n_agents}")
        widths = np.array([max(float(e.get("width", 1.0)), 0.1) for e in exits])
        load = np.zeros(len(exits))
        acts = np.empty(n_agents, np.int64)
        for i, s in enumerate(signs):
            cand = sorted(range(len(exits)),
                          key=lambda e: _dist(s["pos"], exits[e]["pos"]))[:2]
            pick = min(cand, key=lambda e: (load[e] + 1.0) / widths[e])
            acts[i] = pick
            load[pick] += 1.0
        self._acts = acts

    def act(self, obs):
        return (self._acts.copy(), np.zeros(len(self._acts), np.float32), 0.0)

    def update(self, batch):
        return {}
