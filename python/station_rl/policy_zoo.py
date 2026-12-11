"""全部策略臂的**唯一**注册表(2026-08-15)。

起因:世界模型的数据采集一直沿用 collect_data 里那个"四选一"
(random / rule / probe / all_to_one),而仓库里早就写好、且在 M5 对照实验里
用过的几个臂 —— CentralDispatchPolicy(系统最优贪心调度)、StaticNearestPolicy
(真实部署基线)、OracleDetourPolicy(全知绕行上界)—— 从来没进过采集入口。
数据集因此只覆盖"随机/规则/极端单点"这几种动作分布,离部署时真正会出现的
引导模式很远。

这个模块把所有臂集中起来,并显式给出两个采集侧必需的钩子:

- `reset_options`(可选属性):本臂需要透传给 `env.reset(options=...)` 的键。
  dispatch 臂的调度发生在 Godot 的 central_dispatcher 里,不占牌通道,必须
  靠 reset 开关打开 —— 之前只有 sign_bare_test 手工透传,采集侧漏了。
- `set_hotspot(center)`(可选方法):oracle 臂每回合按 seed hash 复现热点圆心。
  采集侧若发现策略有这个方法且布局带 hotspot_region,就逐回合注入;不注入的
  oracle 臂等于 static_nearest,白占一个臂。

另外新增**集中度扫描族** `conc@m`:以几何最近分配为底,把 m 张牌(按 seed
轮转选)强行改指同一个出口。m=0 即 static_nearest,m=n_signs 即 all_to_one。
理由是 2026-08-15 的无模型实测:引导对回合回报的因果通道是动作的**集中度**
(max_share/熵/HHI,R²=0.572,与"策略身份"的 0.576 同量级),而不是"指哪个
出口"(边缘分布只有 0.094)。旧的四选一在集中度轴上只有 4 个点
(0.29/0.32/0.50/1.00),中间整段是空的;conc@m 把这条轴填满。
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from station_rl.hotspot_policies import (
    AllToExitPolicy, BalancedPolicy, OracleDetourPolicy, StaticNearestPolicy,
    _load_geometry, _nearest_exit_idx, hotspot_center)
from station_rl.mappo import load_mappo
from station_rl.rule_policy import RulePolicy


class RandomPolicy:  # 与 run_proof.RandomPolicy 同形, duck-typed
    def __init__(self, n_agents, n_actions, seed=0):
        self.n_agents, self.n_actions = n_agents, n_actions
        self._rng = np.random.default_rng(seed)

    def act(self, obs):
        a = self._rng.integers(0, self.n_actions, size=self.n_agents)
        return a.astype(np.int64), np.zeros(self.n_agents, np.float32), 0.0


class ProbePolicy:  # 块内恒定 + 块边界单 sign 轮转翻转,duck type 同 RandomPolicy
    """Action-perturbation probe (M5b follow-up): random/rule 数据里单次
    标志牌翻转对分区宏观观测的影响 ~噪声,WM 学成近似无动作动力学。块内
    恒定让窗口内出现"翻转前 vs 翻转后"对照,把动作因果写进训练数据。"""

    def __init__(self, n_agents, n_actions, block=10, seed=0):
        self.n_agents, self.n_actions, self.block = n_agents, n_actions, block
        self._rng = np.random.default_rng(seed)
        self._a = self._rng.integers(0, n_actions, size=n_agents)
        self._t = 0
        self._flip = 0

    def act(self, obs):
        if self._t > 0 and self._t % self.block == 0:
            j = self._flip % self.n_agents
            step = 1 + self._rng.integers(0, self.n_actions - 1)
            self._a[j] = (self._a[j] + step) % self.n_actions  # 必变
            self._flip += 1
        self._t += 1
        return (self._a.astype(np.int64).copy(),
                np.zeros(self.n_agents, np.float32), 0.0)


class AllToOnePolicy:
    """所有牌指向同一个出口,整段 episode 不变;不同 episode 轮换目标出口。

    集中度 = 1.0 的端点。等价于 ConcentrationPolicy(m=n_signs),保留独立类是
    因为它不需要布局文件(纯动作端点,无 Godot 依赖,单测里直接用)。
    """

    def __init__(self, n_agents, n_actions, seed=0):
        self.n_agents, self.n_actions = n_agents, n_actions
        self._target = int(seed) % max(n_actions, 1)

    def act(self, obs):
        a = np.full(self.n_agents, self._target, dtype=np.int64)
        return a, None, None


class CentralDispatchPolicy:
    """系统最优贪心调度臂(调度在 Godot 的 central_dispatcher 里执行)。

    牌通道输出全零 —— 行人不看牌,直接由调度器按队列指派。必须配合
    `reset_options = {"central_dispatch": True}` 才真正生效;忘了透传就只是
    一个"全指出口 0"的退化臂(sign_bare_test 里手工透传过,采集侧曾漏)。
    """

    reset_options = {"central_dispatch": True}

    def __init__(self, n_agents, n_actions=None, seed=0):
        self.n_agents = n_agents

    def act(self, obs):
        return (np.zeros(self.n_agents, np.int64),
                np.zeros(self.n_agents, np.float32), 0.0)

    def update(self, batch):
        return {}


class ConcentrationPolicy:
    """集中度扫描臂:几何最近分配为底,强行把 m 张牌改指同一出口。

    m=0 -> 与 StaticNearestPolicy 等价;m=n_signs -> 与 AllToOnePolicy 等价。
    被改的是哪 m 张、共同目标是哪个出口,都由 seed 决定(轮转,可复现),这样
    同一个 m 在不同 episode 覆盖不同空间格局,而集中度这个标量保持在同一档。
    """

    def __init__(self, layout_path, n_agents, n_actions, m, seed=0):
        exits, signs = _load_geometry(layout_path)
        if len(signs) != n_agents:
            raise ValueError(f"布局牌数 {len(signs)} != n_agents {n_agents}")
        base = np.array([_nearest_exit_idx(s["pos"], exits) for s in signs],
                        dtype=np.int64)
        m = int(np.clip(m, 0, n_agents))
        rng = np.random.default_rng(int(seed))
        pick = rng.permutation(n_agents)[:m]
        target = int(rng.integers(0, max(len(exits), 1)))
        acts = base.copy()
        acts[pick] = target
        self._acts = acts
        self.m = m

    def act(self, obs):
        return (self._acts.copy(), np.zeros(len(self._acts), np.float32), 0.0)

    def update(self, batch):
        return {}


class FixedActionPolicy:
    """受控实验臂:逐牌指定确切出口。`fixed@t1,t2,...`,每项是出口下标或 `n`。

    `n` = 该牌的几何最近出口(与 StaticNearestPolicy 同一算法)。于是
    `fixed@n,n,n,2,n,n,n,2` 读作「只把第 4、8 号牌改指 2 号出口,其余保持最近」——
    这正是受控压力工况需要的表述:一次只改指定的几块牌。

    为什么不用 conc@m:那个臂随机挑 m 张牌、随机挑目标出口(由 seed 定),
    集中度这个**标量**受控,但「把东侧人群引去南门」这种**空间格局**不受控。

    出口下标 = 布局里 exit id 的字典序(与 obs / cells 的出口列序同源)。
    """

    def __init__(self, layout_path, n_agents, n_actions, spec: str):
        exits, signs = _load_geometry(layout_path)
        if len(signs) != n_agents:
            raise ValueError(f"布局牌数 {len(signs)} != n_agents {n_agents}")
        # 同时接受 `+` 与 `,`:命令行的臂列表本身用逗号分隔,`fixed@n,n,...` 会被
        # 切碎成一堆假臂名(2026-08-15 实测),所以 CLI 一侧统一用 `+`。
        toks = [t.strip() for t in spec.replace("+", ",").split(",") if t.strip() != ""]
        if len(toks) != n_agents:
            raise ValueError(
                f"fixed@ 需要 {n_agents} 项(每块牌一项),给了 {len(toks)}:{spec}")
        acts = np.empty(n_agents, np.int64)
        for i, t in enumerate(toks):
            if t in ("n", "N"):
                acts[i] = _nearest_exit_idx(signs[i]["pos"], exits)
            else:
                v = int(t)
                if not 0 <= v < len(exits):
                    raise ValueError(
                        f"fixed@ 第 {i} 项出口下标 {v} 越界(本布局 {len(exits)} 个出口)")
                acts[i] = v
        self._acts = acts

    def act(self, obs):
        return (self._acts.copy(), np.zeros(len(self._acts), np.float32), 0.0)

    def update(self, batch):
        return {}


class SwitchPolicy:
    """`switch@k`:每 k 个宏步重采一次联合动作,期间保持不变。开环(不读 obs)。

    为什么不是 `random`(它已经每个宏步都换):行人走到备选门要 43–62 秒
    = 7–10 个宏步(实测,受控压力工况),每 6 秒改一次指向会让效果互相抵消、
    无法归因 —— 与「单步 R²=0.02、21 宏步 0.42」那条已知结论一致。
    k 取 4/8(24/48 秒)才让每一段动作有时间留下可归因的效果,也更接近真实调度
    的重规划节奏。

    开环 = 副本之间动作逐位相同,所以仍可用作反事实对照组。
    """

    def __init__(self, n_agents, n_actions, period, seed=0):
        self.n_agents, self.n_actions = int(n_agents), int(n_actions)
        self.period = max(1, int(period))
        self._rng = np.random.default_rng(int(seed))
        self._t = 0
        self._acts = self._draw()

    def _draw(self):
        return self._rng.integers(0, self.n_actions, size=self.n_agents).astype(np.int64)

    def act(self, obs):
        if self._t % self.period == 0 and self._t > 0:
            self._acts = self._draw()
        self._t += 1
        return (self._acts.copy(), np.zeros(self.n_agents, np.float32), 0.0)

    def update(self, batch):
        return {}


class ScheduledPolicy(StaticNearestPolicy):
    """按仿真秒安排牌向事件，动作在首个不早于事件时刻的2秒宏步生效。"""

    def __init__(self, layout_path, n_agents, n_actions, spec):
        super().__init__(layout_path, n_agents, n_actions)
        exits, signs = _load_geometry(layout_path)
        sign_indices = {sign["id"]: index for index, sign in enumerate(signs)}
        exit_indices = {exit_["id"]: index for index, exit_ in enumerate(exits)}
        if not isinstance(spec, str):
            raise ValueError("schedule@ 需要JSON事件数组")
        try:
            events = json.loads(spec)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError("schedule@ 需要合法JSON事件数组") from error
        if not isinstance(events, list):
            raise ValueError("schedule@ 需要JSON事件数组")
        self._events = []
        previous_t = 0.0
        seen = set()
        for event in events:
            if not isinstance(event, dict) or not {"t", "sign_id", "target_exit"}.issubset(event):
                raise ValueError("每个事件需要 t/sign_id/target_exit")
            t = event["t"]
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0.0:
                raise ValueError(f"事件时刻必须是非负有限数:{t!r}")
            t = float(t)
            if t < previous_t:
                raise ValueError("事件必须按时间非递减排列")
            sign_id, target_exit = event["sign_id"], event["target_exit"]
            if sign_id not in sign_indices:
                raise ValueError(f"未知标志牌:{sign_id}")
            if target_exit not in exit_indices:
                raise ValueError(f"未知出口:{target_exit}")
            key = (t, sign_id)
            if key in seen:
                raise ValueError(f"同一块牌在同一时刻有多个事件:{key}")
            seen.add(key)
            self._events.append((t, sign_indices[sign_id], exit_indices[target_exit]))
            previous_t = t
        self._time = 0.0
        self._next_event = 0

    def act(self, obs):
        while (self._next_event < len(self._events)
               and self._events[self._next_event][0] <= self._time + 1e-9):
            _, sign_index, exit_index = self._events[self._next_event]
            self._acts[sign_index] = exit_index
            self._next_event += 1
        self._time += 2.0
        return (self._acts.copy(), np.zeros(len(self._acts), np.float32), 0.0)


class ForkPolicy:
    """`fork@A+B+t0`:前 t0 个宏步用臂 A,之后切换为臂 B(ch4 分支 episode 构件)。

    同 (布局, e, rep) 组内不同 B 共享环境种子(episode_seeds 不含臂身份),且 A
    取确定性观测驱动臂(static_nearest / rule)时前缀动作逐位相同,于是 t0 时刻
    环境状态逐位相同 ——「同状态、不同未来动作」的反事实组由此成立;采集后必须
    用校验脚本断言该不变量,不能只靠构造论证。

    分隔符:首选 `>`(fork@A>B>t0,fixed@n,n,2 这类含 `+` 的规格可以嵌套;
    fixed 同时接受逗号分隔项),兼容旧 `+` 分隔(fork@A+B+t0)。A / B 名不能
    含所选分隔符本身与 `;`(CLI 分隔)。
    """

    def __init__(self, n_agents, n_actions, spec, *, seed=0, obs_size=None,
                 meta=None, layout_path=None):
        sep = ">" if ">" in spec else "+"
        parts = spec.split(sep)
        if len(parts) != 3:
            raise ValueError(f"fork@ 规格应为 A{sep}B{sep}t0,得到:{spec}")
        a_name, b_name, t0 = parts
        self._t0 = int(t0)
        if self._t0 <= 0:
            raise ValueError(f"fork@ 的 t0 必须 > 0:{spec}")
        kw = dict(obs_size=obs_size, n_agents=n_agents, n_actions=n_actions,
                  seed=seed, meta=meta, layout_path=layout_path)
        self._a = make_policy(a_name, **kw)
        self._b = make_policy(b_name, **kw)
        self._n_agents = int(n_agents)
        self._t = 0

    def set_hotspot(self, center):
        for sub in (self._a, self._b):
            if hasattr(sub, "set_hotspot"):
                sub.set_hotspot(center)

    @property
    def reset_options(self):
        opts = {}
        for sub in (self._a, self._b):
            opts.update(getattr(sub, "reset_options", None) or {})
        return opts

    def act(self, obs):
        pol = self._a if self._t < self._t0 else self._b
        self._t += 1
        return pol.act(obs)

    def update(self, batch):
        return {}


def action_concentration(acts, n_actions):
    """联合动作的集中度 = 最大出口份额(max_share)。因果通道的标量刻度。"""
    a = np.asarray(acts, np.int64).ravel()
    if a.size == 0:
        return 0.0
    counts = np.bincount(a, minlength=max(int(n_actions), 1))
    return float(counts.max()) / float(a.size)


#: 供采集侧枚举的臂名(不含需要参数的 mappo@ / conc@)。
BASE_ARMS = ("random", "probe", "rule", "all_to_one",
             "static_nearest", "oracle_detour", "dispatch")


def concentration_arms(n_signs):
    """`conc@1 .. conc@n_signs` —— 填满集中度轴。conc@0 = static_nearest,不重复给。"""
    return tuple(f"conc@{m}" for m in range(1, int(n_signs) + 1))


def policy_act(policy, obs, cells=None):
    if getattr(policy, "needs_cells", False):
        if cells is None:
            raise ValueError("该策略需要当前cells")
        return policy.act(obs, cells=cells)
    return policy.act(obs)


def make_policy(name, obs_size=None, n_agents=None, n_actions=None, *,
                seed=0, meta=None, layout_path=None):
    """按名字造一个臂。`meta` 来自 layout_encoder.layout_meta;需要布局几何的臂
    (static_nearest / oracle_detour / conc@m)必须给 `layout_path`。"""
    meta = meta or {}

    def _need_layout(arm):
        if not layout_path:
            raise ValueError(f"{arm} 需要 layout_path(读出口/牌坐标)")
        return layout_path

    if name == "random":
        return RandomPolicy(n_agents, n_actions, seed=seed)
    if name == "probe":
        return ProbePolicy(n_agents, n_actions, seed=seed)
    if name == "all_to_one":
        return AllToOnePolicy(n_agents, n_actions, seed=seed)
    if name == "dispatch":
        return CentralDispatchPolicy(n_agents, n_actions, seed=seed)
    if name == "rule":
        # queue_lo 必须显式给出:靠 obs_size 反推会读错槽位(2026-08-15 实测,
        # 详见 rule_policy.RulePolicy.__init__)。
        return RulePolicy(obs_size, n_agents, n_actions,
                          queue_lo=meta.get("exit_queue_lo"),
                          n_spaces=meta.get("n_spaces"))
    if name == "static_nearest":
        return StaticNearestPolicy(_need_layout(name), n_agents, n_actions)
    if name == "oracle_detour":
        return OracleDetourPolicy(_need_layout(name), n_agents, n_actions)
    if name == "balanced":
        return BalancedPolicy(_need_layout(name), n_agents, n_actions)
    if name.startswith("allto@"):
        return AllToExitPolicy(n_agents, n_actions,
                               int(name.split("@", 1)[1]))
    if name.startswith("switch@"):
        return SwitchPolicy(n_agents, n_actions,
                            period=int(name.split("@", 1)[1]), seed=seed)
    if name.startswith("fixed@"):
        return FixedActionPolicy(_need_layout(name), n_agents, n_actions,
                                 spec=name.split("@", 1)[1])
    if name.startswith("conc@"):
        return ConcentrationPolicy(_need_layout(name), n_agents, n_actions,
                                   m=int(name.split("@", 1)[1]), seed=seed)
    if name.startswith("fork@"):
        return ForkPolicy(n_agents, n_actions, name.split("@", 1)[1],
                          seed=seed, obs_size=obs_size, meta=meta,
                          layout_path=layout_path)
    if name.startswith("schedule@"):
        return ScheduledPolicy(_need_layout(name), n_agents, n_actions,
                               spec=name.split("@", 1)[1])
    if name.startswith("wm_dynamic@"):
        from station_rl.cell_world_model import load_cell_wm
        from station_rl.wm_dynamic_policy import WMDynamicPolicy
        ckpt = name.split("@", 1)[1]
        if not ckpt or not os.path.exists(ckpt):
            raise ValueError(f"wm_dynamic checkpoint not found: {name}")
        return WMDynamicPolicy(layout_path, n_agents, n_actions,
                               dict(meta), load_cell_wm(ckpt),
                               max_ped=float(meta.get("max_pedestrians", 500)))
    if name.startswith("mappo@"):
        ckpt = name.split("@", 1)[1]
        if not ckpt or not os.path.exists(ckpt):
            raise ValueError(f"mappo checkpoint not found: {name}")
        return load_mappo(ckpt, obs_size, n_agents, n_actions, seed=seed)
    raise ValueError(f"unknown policy: {name}")


def prepare_episode(policy, layout, seed):
    """回合级钩子:返回本回合要合并进 reset options 的键。

    顺带把 oracle 臂的热点圆心按 seed 注入(圆心公式与 Godot 的
    crowd_manager._hotspot_center 逐位同源)。没有 hotspot_region 的布局跳过。
    """
    region = (layout or {}).get("hotspot_region")
    if region is not None and hasattr(policy, "set_hotspot"):
        policy.set_hotspot(hotspot_center(int(seed), tuple(region)))
    return dict(getattr(policy, "reset_options", None) or {})
