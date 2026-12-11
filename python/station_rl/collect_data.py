"""Transition-sequence dataset collector for world-model stage-A training.
Runs the VecEnv over multiple layouts x policies (random / rule) x seeds,
recording FULL episode sequences (consistency loss needs k-step continuous
unrolls, not shuffled single steps). Anchored at the congested setting
(max_pedestrians=1000) so the learned dynamics contain a real control lever
(spec 1.4).

Layout is fed to Godot via a `--layout-path` launch override (the only
Godot-side CLI passthrough allowed; no sim-logic change). Because layout is
injected AT LAUNCH, each layout gets its OWN env instance(s): collect()
launches a fresh VecEnv per layout, collects, closes, then moves on.

`record_cells=True` 额外落盘世界模型的网格状态通道(cell_state.py):栅格 /
出口行 / 牌行逐宏步存,`connect` 与网格参数按 layout 存一份。

不单独存 `sign_targets`:它就是联合动作本身。observe_cells() 在宏边界、施加
本步动作**之前**被调用,所以它返回的 sign_targets 是**上一步**的动作;要建
"状态 t + 动作 t"的图,用 actions[t],不要用 cells[t]["sign_targets"]。
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from station_rl.cell_state import cells_static, pack_episode_cells
from station_rl.layout_encoder import layout_meta, load_layout
from station_rl.policy_zoo import (  # noqa: F401  (向后兼容转出)
    AllToOnePolicy, CentralDispatchPolicy, ConcentrationPolicy, ProbePolicy,
    RandomPolicy, action_concentration, make_policy, policy_act, prepare_episode)
from station_rl.vec_env import VecEnv


def episode_seeds(seed, e, li, rep=0):
    """-> (环境种子, 策略种子)。**副本(rep)只动环境种子,不动策略种子。**

    为什么要把这两个种子分开(2026-08-15,spec §13.5 第 2a 步)
    ------------------------------------------------------
    旧写法两个种子都由 `e` 决定,于是换 episode 就同时换了人群实现**和**动作序列 ——
    结构上不可能造出「同布局、同动作、不同人群」的对照组。后果是实测的:出口分配
    比例目标 0.94 的可解释方差里,0.91 由(布局 + 动作序列)决定,只有 **0.027** 属于
    人群状态实现,而潜状态 z 只能在这 0.027 里挣钱。判据的抖动带宽(0.074)比这个
    空间还大 2.7 倍,任何架构改动都不可能通过。

    环境种子同时决定人群实现**与热点圆心**(Godot 的 `crowd_manager._hotspot_center`
    与 `policy_zoo.hotspot_center` 逐位同源)。所以副本之间变的是"人群往哪堆、怎么
    走",而这正是 z 能从密度场看见、而(布局, 牌向)静态映射看不见的东西。

    rep=0 时与旧公式**逐位相同**,既有 npz 的种子不变。
    """
    return seed + 31337 * int(e) + int(li) + 7919 * int(rep), seed + int(e)


def _env_compliance() -> float:
    """采集进程的服从率:STATION_SIGN_COMPLIANCE 解析与 pedestrian.gd 一致。

    未设置 -> SimParams.SIGN_COMPLIANCE_RATE 的默认 0.60;
    "ideal"/"-1" -> 1.0(机制关闭 = 全员服从);字面 0.0-1.0 -> 该值。
    """
    ov = os.environ.get("STATION_SIGN_COMPLIANCE", "")
    if ov == "":
        return 0.60
    if ov in ("ideal", "-1"):
        return 1.0
    return float(min(max(float(ov), 0.0), 1.0))


def collect_config(layout_paths, episodes_per, seed, max_pedestrians,
                   policies, T=200, action_repeat=1, replicas=1):
    """Everything that determines dataset content. Used to key the npz cache
    so a changed --pedestrians/--episodes-per/--policies can never silently
    reuse a stale file (final-review must-fix before real data-taking).
    action_repeat keys the macro-step window: old-window and new-window data
    must never mix."""
    cfg = {"layouts": sorted(os.path.abspath(p) for p in layout_paths),
           "episodes_per": int(episodes_per), "seed": int(seed),
           "max_pedestrians": int(max_pedestrians),
           "policies": list(policies), "T": int(T),
           "action_repeat": int(action_repeat)}
    if int(replicas) != 1:      # 保持旧配置的哈希不变(replicas=1 是既有语义)
        cfg["replicas"] = int(replicas)
    return cfg


def config_hash(cfg):
    blob = json.dumps(cfg, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def data_cache_path(out_dir, prefix, cfg):
    return os.path.join(out_dir,
                        f"{prefix}{cfg['seed']}_{config_hash(cfg)}.npz")


def _write_meta(out_path, layout_paths, metas, policies, cfg, cell=""):
    with open(out_path.replace(".npz", "") + ".meta.json", "w") as f:
        json.dump({"layouts": list(layout_paths), "metas": metas,
                   "policies": list(policies), "config": cfg,
                   "cell": cell}, f)


def pack_episode(ep: dict, T: int, D: int) -> dict:
    """-> 定长 (T+1, D) obs 与 (T, A) 联合动作。

    F1(2026-08-15):旧版在这里把联合动作截成 agent-0
    (`acts = acts[:, 0]`),那让转移在数学上根本不是函数 —— 一个 (z, a₀) 对应
    A^(n-1) 种真实联合动作、A^(n-1) 个不同的 z',最优拟合只能取平均,把动作的
    因果效应平均掉。这是 action_sensitivity 长期为 0 的一阶原因,与损失设计、
    GNN、unroll 窗口全都无关,且早于它们存在。现在整条联合动作原样保存;
    世界模型侧把它读成 sign->exit 的图边(§2.3),不再是定长动作向量。
    """
    n = min(len(ep["actions"]), T)
    obs = np.zeros((T + 1, D), np.float32)
    obs[:n + 1] = np.asarray(ep["obs"], np.float32)[:n + 1]
    acts = np.asarray(ep["actions"], np.int64)
    if acts.ndim == 1:                       # n_agents == 1
        acts = acts[:, None]
    A = acts.shape[1] if acts.size else 1
    actions = np.zeros((T, A), np.int64); actions[:n] = acts[:n]
    rewards = np.zeros(T, np.float32); rewards[:n] = ep["rewards"][:n]
    dones = np.zeros(T, np.float32); dones[:n] = ep["dones"][:n]
    return {"obs": obs, "actions": actions, "rewards": rewards,
            "dones": dones, "length": n}


# 策略臂全部集中在 policy_zoo(2026-08-15):这里只做向后兼容的转出,
# 采集侧一律走 policy_zoo.make_policy —— 旧的"四选一"曾把 dispatch /
# static_nearest / oracle_detour 三个已实现的臂漏在采集之外。
_make_policy = make_policy  # 旧名保留(既有单测按位置传 obs_size/n_agents/n_actions)


def _rollout_episode(venv, i, policy, agent0, n_agents, max_pedestrians, seed,
                     action_repeat=1, record_cells=False, reset_options=None):
    """Roll out one episode at MACRO steps: the policy is queried every
    `action_repeat` env steps and the action is held between queries (sign
    decisions are low-frequency; effect delays are tens of seconds — the
    bare-test-proven window mismatch). Rewards accumulate into the current
    macro step; obs is recorded at macro boundaries plus the terminal obs, so
    len(obs) == len(actions) + 1 always. action_repeat=1 is byte-identical to
    the old per-env-step behavior.

    record_cells: 同时在每个宏边界抓一份 `observe_cells()`(世界模型的网格状态
    通道)。与 204 维 obs 并存、互不影响 —— obs 那一路字节不变,既有 model-free
    ckpt 全部保留。ep["cells"] 与 ep["obs"] 一一对齐,长度都是 len(actions)+1。

    reset_options: 策略臂自带的 reset 键(policy_zoo.prepare_episode 给出)。
    dispatch 臂的调度开关 `central_dispatch` 就走这条路 —— 不透传的话该臂会
    静默退化成"全指出口 0"。
    """
    opts = {"max_pedestrians": max_pedestrians}
    opts.update(reset_options or {})
    obs, _ = venv.envs[i].reset(seed=seed, options=opts)
    o = obs[agent0]
    ep = {"obs": [o.copy()], "actions": [], "rewards": [], "dones": []}
    if record_cells:
        ep["cells"] = [venv.envs[i].observe_cells()]
    done, t, a = False, 0, None
    while not done:
        if t % action_repeat == 0:  # 宏边界:查询策略,开新宏步
            if t > 0:
                ep["obs"].append(o.copy())  # 新宏步的起始 obs
            # observe_cells 会推进出口增量快照；策略和落盘必须共用同一帧。
            cells = None
            if t == 0 and record_cells:
                cells = ep["cells"][0]
            elif getattr(policy, "needs_cells", False) or record_cells:
                cells = venv.envs[i].observe_cells()
                if record_cells:
                    ep["cells"].append(cells)
            a, _, _ = policy_act(policy, o, cells)
            ep["actions"].append(int(a[0]) if n_agents == 1 else a.copy())
            ep["rewards"].append(0.0)
            ep["dones"].append(0.0)
        joint = {ag: int(a[j]) for j, ag in enumerate(venv.possible_agents)}
        nobs, rews, dones, *_ = venv.envs[i].step(joint)
        ep["rewards"][-1] += float(rews[agent0])
        o = nobs[agent0]
        t += 1
        done = bool(dones[agent0])
    ep["dones"][-1] = 1.0
    ep["obs"].append(o.copy())  # 终止 obs(可能为零向量,与既有行为一致)
    if record_cells:
        ep["cells"].append(venv.envs[i].observe_cells())
    return ep


def collect(out_path, layout_paths, episodes_per, seed, max_pedestrians=1000,
            base_port=11008, policies=("random",), T=200, n_instances=1,
            action_repeat=1, record_cells=False, cell="", replicas=1,
            scene_path: str | None = None, time_scale: float = 1.0,
            max_episode_time: float = 0.0):
    """Collect episodes_per episodes per (layout, policy) combo -> npz + meta.json.

    record_cells: 额外落盘世界模型的网格状态通道(cell_state.py)。栅格/出口行/
    牌行逐宏步存,network 拓扑(connect)与网格参数按 layout 存一份 —— 它们不随
    时间变,逐步复制纯属浪费。

    cell: 二维留出网格的格名(F6:train / P / L / LP / eval_only)。逐 episode
    连同臂名一起落盘成 `cell_per_episode` / `arm_per_episode` —— 下游**不要**靠
    `policy_idx` 反推臂名或格归属,那种反推今年已经错过三次(§obs 偏移量漂移)。

    replicas>1(spec §13.5 第 2a 步):每个 (布局, 臂, e) 再跑 replicas 个**副本**,
    副本之间只换环境种子(人群实现 + 热点圆心),**策略种子保持不变**。对开环臂
    (动作不看 obs:random / probe / conc@m / static_nearest)这意味着动作序列逐位
    相同,于是「同布局、同动作、不同人群」的对照组第一次存在,潜状态 z 的可得空间
    才能被测量。反应式臂(rule)与依赖热点的臂(oracle_detour)动作会跟着变 ——
    这不是 bug,下游 `wm_replica_probe` 会逐臂检出并排除,见 episode_seeds。
    落盘 `replica_group_per_episode`(同组 = 同布局同臂同 e)与 `replica_idx_per_episode`。
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    buf = {k: [] for k in ("obs", "actions", "rewards", "dones",
                           "layout_idx", "policy_idx", "length", "obs_size",
                           "arm", "layout_file", "rgroup", "ridx")}
    cbuf = {k: [] for k in ("raster", "exits", "signs")}
    cstat = {"grid": [], "connect": [], "exit_mask": [], "sign_mask": []}
    wm_traces = []
    metas = [layout_meta(load_layout(lp)) for lp in layout_paths]
    layouts = [load_layout(lp) for lp in layout_paths]
    D = None
    for li, lp in enumerate(layout_paths):
        venv = VecEnv(n_instances=n_instances, base_port=base_port, layout_path=lp,
                         scene_path=scene_path, time_scale=time_scale,
                         max_episode_time=max_episode_time)
        try:
            agent0 = venv.possible_agents[0]
            n_agents = len(venv.possible_agents)
            D = venv.single_obs_size
            # 槽位起点由 Godot 报出(obs_offsets),不再靠 obs_size 反推。
            pmeta = dict(metas[li], **(getattr(venv, "obs_offsets", None) or {}))
            if any(name.startswith("wm_dynamic@") for name in policies):
                pmeta["max_pedestrians"] = max_pedestrians

            def _run(slot_job, _li=li, _lp=lp, _pmeta=pmeta, _D=D,
                     _n_agents=n_agents, _agent0=agent0, _venv=venv):
                """一个 episode 跑在实例 slot 上。每个 job 自己造策略实例 ——
                策略有内部状态(ProbePolicy 的块计数、RNG),并发共用会互相污染。"""
                slot, (pi, pol_name, e, rep) = slot_job
                ep_seed, pol_seed = episode_seeds(seed, e, _li, rep)
                pol = make_policy(pol_name, obs_size=_D, n_agents=_n_agents,
                                  n_actions=_venv.n_actions, seed=pol_seed,
                                  meta=_pmeta, layout_path=_lp)
                ropts = prepare_episode(pol, layouts[_li], ep_seed)
                ep = _rollout_episode(_venv, slot, pol, _agent0, _n_agents,
                                      max_pedestrians, ep_seed,
                                      action_repeat=action_repeat,
                                      record_cells=record_cells,
                                      reset_options=ropts)
                if getattr(pol, "choice_history", None):
                    ep["wm_choices"] = pol.choice_history
                return pi, ep, e, rep

            jobs = [(pi, pol_name, e, rep)
                    for pi, pol_name in enumerate(policies)
                    for e in range(episodes_per)
                    for rep in range(max(int(replicas), 1))]
            # 每批最多 n 个 episode 并发(一个实例一个)。pool.map 保序,所以
            # 落盘顺序与串行版逐位一致 —— n_instances=1 时行为完全不变。
            for c0_i in range(0, len(jobs), venv.n):
                chunk = list(enumerate(jobs[c0_i:c0_i + venv.n]))
                for pi, ep, e, rep in venv._pool.map(_run, chunk):
                    if ep.get("wm_choices"):
                        wm_traces.append({"scheme": policies[pi],
                                          "seed": episode_seeds(seed, e, li, rep)[0],
                                          "choices": ep["wm_choices"]})
                    packed = pack_episode(ep, T=T, D=D)
                    for k in ("obs", "actions", "rewards", "dones", "length"):
                        buf[k].append(packed[k])
                    buf["layout_idx"].append(li)
                    buf["policy_idx"].append(pi)
                    buf["obs_size"].append(D)
                    buf["arm"].append(str(policies[pi]))
                    buf["layout_file"].append(os.path.basename(_lpath(lp)))
                    # 同组 = 同布局、同臂、同 e ⇒ 同策略种子 ⇒ 开环臂动作逐位相同
                    buf["rgroup"].append("%d|%d|%d" % (li, pi, e))
                    buf["ridx"].append(int(rep))
                    if record_cells:
                        c0 = ep["cells"][0]
                        # 牌序必须与联合动作的列序一致 —— 两边都来自字典序排序,
                        # 但 StringName 排序曾在这里静默错位过(2026-08-15),所以
                        # 把它钉成硬断言而不是注释。
                        if list(c0["sign_ids"]) != list(venv.possible_agents):
                            raise RuntimeError(
                                f"sign 顺序与 agent 顺序不一致:"
                                f"{c0['sign_ids']} vs {venv.possible_agents}")
                        pkc = pack_episode_cells(ep["cells"], T=T)
                        for k in cbuf:
                            cbuf[k].append(pkc[k])
                        if len(cstat["grid"]) == li:   # 每个 layout 存一次
                            st = cells_static(c0)
                            cstat["grid"].append(st["grid"])
                            cstat["connect"].append(st["connect"])
                            cstat["exit_mask"].append(pkc["exit_mask"])
                            cstat["sign_mask"].append(pkc["sign_mask"])
        finally:
            venv.close()
    # F4:出口数在布局间可以不同(3-5),于是 obs_size 也不同 —— 直接 np.stack
    # 会崩。obs/actions 一律走 _pad_stack(只 padding 不缩放),并额外落盘每条
    # episode 的真实 obs 宽度。`obs_size` 保持标量语义(所有布局一致时就是它,
    # 不一致时是最大值)以免既有 model-free 读法失效;想按布局取真实宽度的,读
    # `obs_size_per_episode`。
    obs_sizes = np.array(buf["obs_size"], np.int64)
    arrays = dict(obs=_pad_stack(buf["obs"]), actions=_pad_stack(buf["actions"]),
                  rewards=np.stack(buf["rewards"]), dones=np.stack(buf["dones"]),
                  length=np.array(buf["length"]),
                  layout_idx=np.array(buf["layout_idx"]),
                  policy_idx=np.array(buf["policy_idx"]),
                  obs_size=int(obs_sizes.max()) if len(obs_sizes) else 0,
                  obs_size_per_episode=obs_sizes,
                  # F6:格名与臂名逐 episode 落盘。反推(按 policy_idx 查表)要求
                  # 下游持有同一份臂顺序,而臂顺序恰恰是随 split 变的量。
                  cell_per_episode=np.array([str(cell)] * len(obs_sizes)),
                  arm_per_episode=np.array(buf["arm"]),
                  layout_file_per_episode=np.array(buf["layout_file"]),
                  # T2(2026-08-23):服从率逐 episode 落盘 —— 采集进程的
                  # STATION_SIGN_COMPLIANCE 环境变量决定(pedestrian.gd 同一解析),
                  # 未设置 = SimParams 默认 0.6。世界模型的条件轴从此可审计。
                  compliance_per_episode=np.full(
                      len(obs_sizes), _env_compliance(), np.float32),
                  # 2a:副本分组。同组只差环境种子(人群实现+热点),策略种子相同。
                  replica_group_per_episode=np.array(buf["rgroup"]),
                  replica_idx_per_episode=np.array(buf["ridx"], np.int64))
    if record_cells:
        arrays.update({f"cells_{k}": _pad_stack(v) for k, v in cbuf.items()})
        arrays.update({f"cells_static_{k}": _pad_stack(v)
                       for k, v in cstat.items()})
    np.savez(out_path, **arrays)
    _write_meta(out_path, layout_paths, metas, policies,
                collect_config(layout_paths, episodes_per, seed,
                               max_pedestrians, policies, T,
                               action_repeat=action_repeat,
                               replicas=replicas), cell=cell)
    if wm_traces:
        with open(out_path.replace(".npz", ".wm_choices.json"), "w",
                  encoding="utf-8") as f:
            json.dump(wm_traces, f, ensure_ascii=False, indent=1)
    return out_path


def _lpath(lp):
    """layout 可以是路径字符串,也可以是已加载的 dict(单测用)。"""
    return lp if isinstance(lp, str) else str(lp)


def _pad_stack(arrs):
    """按各轴最大值零填充后 stack。不同布局的画布尺寸不同,**只 padding 不缩放**
    (密度是每单位面积的量,缩放会改变一个像素的物理含义);栅格的 canvas 通道让
    填充区自我标注。"""
    shape = tuple(max(a.shape[d] for a in arrs) for d in range(arrs[0].ndim))
    out = np.zeros((len(arrs),) + shape, dtype=arrs[0].dtype)
    for i, a in enumerate(arrs):
        out[(i,) + tuple(slice(0, s) for s in a.shape)] = a
    return out
