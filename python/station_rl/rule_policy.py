"""Fixed-rule baseline (M5, spec 7): shortest-queue heuristic, NO learning.

Same duck-typed interface as MAPPO (see mappo.py):
    RulePolicy(obs_size, n_agents, n_actions, **kw)
    .act(obs) -> (actions (n_agents,) int, logprobs (n_agents,), value float)
    .update(batch) -> {}   (no-op)

Each sign points to the exit with the currently shortest queue, read from the
per-exit queue slots of the shared macro obs. Fully deterministic. This is the
lower-bound reference of the baseline suite (spec 10.2: MAPPO must end above
rule and random).

Obs layout (scripts/rl/macro_observer.gd, fixed sorted ids):
    [space densities        (n_spaces),
     exit queues            (n_exits),          <- the slots this policy reads
     per-sign one-hot flat  (n_signs * n_exits),
     per-exit evacuated     (n_exits),
     evacuated_ratio        (1),
     time_norm              (1)]
    obs_size = n_spaces + 2 * n_exits + n_signs * n_exits + 2
Queue slot indices are therefore [n_spaces, n_spaces + n_exits).

Dims are inferred from (obs_size, n_agents, n_actions) under the station env's
semantics (agents ARE signs, actions ARE exits):
    n_exits = n_actions, n_signs = n_agents,
    n_spaces = obs_size - 2 * n_exits - n_signs * n_exits - 2
Pass n_spaces / n_exits / n_signs explicitly to override the inference.

Tie-break / fallback: when several exits share the minimum queue length
(notably all-zero queues at episode start, where the shortest-queue signal is
uninformative), plain argmin would send EVERY sign to exit 0 and herd the
whole crowd through one door. Ties are instead broken deterministically by
sign index: sign i takes the (i % #tied)-th tied exit. With all queues zero
this reduces to sign i -> exit (i % n_exits), a layout-agnostic stand-in for
"layout-nearest exit" (true sign->exit distances are not present in the macro
obs — documented simplification). mode="nearest" makes that fixed assignment
the unconditional policy.
"""
from __future__ import annotations

import numpy as np


class RulePolicy:
    def __init__(self, obs_size, n_agents, n_actions, n_spaces=None,
                 n_exits=None, n_signs=None, mode="shortest_queue",
                 queue_lo=None, **_kw):
        if mode not in ("shortest_queue", "nearest"):
            raise ValueError(f"unknown rule mode: {mode}")
        self.n_agents = n_agents
        self.n_exits = n_exits if n_exits is not None else n_actions
        self.n_signs = n_signs if n_signs is not None else n_agents
        inferred = n_spaces is None and queue_lo is None
        if n_spaces is None:
            n_spaces = (obs_size - 2 * self.n_exits
                        - self.n_signs * self.n_exits - 2)
        if n_spaces < 0:
            raise ValueError(
                f"obs_size={obs_size} inconsistent with layout dims "
                f"(n_exits={self.n_exits}, n_signs={self.n_signs})")
        self.n_spaces = n_spaces
        self.mode = mode
        # 队列槽位起点。**必须显式给**(queue_lo,来自 Godot describe() 的
        # obs_offsets;或 n_spaces)。
        #
        # 2026-08-15 实测:老代码靠 obs_size 反推 n_spaces,在 obs 于 2026-08-13
        # 扩展到 204 维之后算出 162(真实值 2),于是把每牌静态结构块当队列读。
        # 那些位在一个 episode 内是常量,所以 8 块牌每步都选同一个出口,最短队列
        # 启发式退化成 all_to_one,回报从"应当优于随机"掉到 −13。
        #
        # 反推**无法**自证:obs_size = n_spaces + 2·ne + n_signs·ne + 2 是个恒等
        # 式,任何 obs_size 都能反解出一个"自洽"的 n_spaces。所以这里不做兜底
        # 猜测,直接要求调用方给。同一类偏移量漂移史上还出过 density_lo 事故。
        if queue_lo is not None:
            self._q_lo = int(queue_lo)
        elif inferred and self.mode == "shortest_queue":
            raise ValueError(
                "RulePolicy(shortest_queue) 需要显式的队列槽位起点:传 "
                "queue_lo=venv.obs_offsets['exit_queue_lo'](推荐,由 Godot 报出)"
                " 或 n_spaces=layout_meta(layout)['n_spaces']。靠 obs_size 反推"
                "是恒等式,永远'自洽'但会读错槽位。")
        else:
            self._q_lo = n_spaces

    def act(self, obs):  # obs: (obs_size,) shared -> actions, logprobs, value
        if self.mode == "nearest":
            acts = np.arange(self.n_agents, dtype=np.int64) % self.n_exits
        else:
            queues = np.asarray(obs, dtype=np.float64)[
                self._q_lo:self._q_lo + self.n_exits]
            cands = np.flatnonzero(queues <= queues.min() + 1e-12)
            acts = np.array([cands[i % len(cands)] for i in range(self.n_agents)],
                            dtype=np.int64)
        return acts, np.zeros(self.n_agents, np.float32), 0.0

    def update(self, batch):  # no learning
        return {}
