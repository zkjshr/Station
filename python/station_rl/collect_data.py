"""Godot 站厅动态标识牌回合采集器(无世界模型依赖)。

在多个布局 × 策略臂 × 种子下运行 VecEnv,记录完整回合序列
(obs / 联合动作 / reward / done / length)。布局通过 `--layout-path`
在启动时注入 Godot,因此每个布局使用独立的 VecEnv 实例。
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from station_rl.layout_utils import layout_meta, load_layout
from station_rl.policy_zoo import (  # noqa: F401  (向后兼容转出)
    AllToOnePolicy, ConcentrationPolicy, ProbePolicy,
    RandomPolicy, action_concentration, make_policy, policy_act, prepare_episode)
from station_rl.vec_env import VecEnv


def episode_seeds(seed, e, li, rep=0):
    """-> (环境种子, 策略种子)。副本(rep)只动环境种子,不动策略种子。

    rep=0 时环境种子 = seed + 31337*e + li,策略种子 = seed + e。
    """
    return seed + 31337 * int(e) + int(li) + 7919 * int(rep), seed + int(e)


def _env_compliance() -> float:
    """采集进程的服从率:与 pedestrian.gd 解析一致。默认 100% 服从(1.0)。"""
    ov = os.environ.get("STATION_SIGN_COMPLIANCE", "")
    if ov == "" or ov in ("ideal", "-1"):
        return 1.0
    return float(min(max(float(ov), 0.0), 1.0))


def collect_config(layout_paths, episodes_per, seed, max_pedestrians,
                   policies, T=200, action_repeat=1, replicas=1):
    """Everything that determines dataset content (keys the npz cache)."""
    cfg = {"layouts": sorted(os.path.abspath(p) for p in layout_paths),
           "episodes_per": int(episodes_per), "seed": int(seed),
           "max_pedestrians": int(max_pedestrians),
           "policies": list(policies), "T": int(T),
           "action_repeat": int(action_repeat)}
    if int(replicas) != 1:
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
                   "cell": cell}, f, ensure_ascii=False, indent=1)


def pack_episode(ep: dict, T: int, D: int) -> dict:
    """-> 定长 (T+1, D) obs 与 (T, A) 联合动作;len(obs) == len(actions) + 1。"""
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


_make_policy = make_policy  # 旧名保留(既有单测按位置传 obs_size/n_agents/n_actions)


def _rollout_episode(venv, i, policy, agent0, n_agents, max_pedestrians, seed,
                     action_repeat=1, reset_options=None):
    """Roll out one episode at MACRO steps: the policy is queried every
    `action_repeat` env steps and the action is held between queries.
    Rewards accumulate into the current macro step; obs is recorded at macro
    boundaries plus the terminal obs."""
    opts = {"max_pedestrians": max_pedestrians}
    opts.update(reset_options or {})
    obs, _ = venv.envs[i].reset(seed=seed, options=opts)
    o = obs[agent0]
    ep = {"obs": [o.copy()], "actions": [], "rewards": [], "dones": []}
    done, t, a = False, 0, None
    while not done:
        if t % action_repeat == 0:
            if t > 0:
                ep["obs"].append(o.copy())
            a, _, _ = policy_act(policy, o)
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
    ep["obs"].append(o.copy())
    return ep


def collect(out_path, layout_paths, episodes_per, seed, max_pedestrians=1000,
            base_port=11008, policies=("random",), T=200, n_instances=1,
            action_repeat=1, cell="", replicas=1,
            scene_path: str | None = None, time_scale: float = 1.0,
            max_episode_time: float = 0.0):
    """Collect episodes_per episodes per (layout, policy) combo -> npz + meta.json.

    cell: 实验批次标签,逐 episode 落盘为 `cell_per_episode` / `arm_per_episode`。
    replicas>1:每个 (布局, 臂, e) 再跑 replicas 个副本,副本之间只换环境种子,
    策略种子保持不变(开环臂动作序列逐位相同)。
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    buf = {k: [] for k in ("obs", "actions", "rewards", "dones",
                           "layout_idx", "policy_idx", "length", "obs_size",
                           "arm", "layout_file", "rgroup", "ridx")}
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
            pmeta = dict(metas[li], **(getattr(venv, "obs_offsets", None) or {}))

            def _run(slot_job, _li=li, _lp=lp, _pmeta=pmeta, _D=D,
                     _n_agents=n_agents, _agent0=agent0, _venv=venv):
                slot, (pi, pol_name, e, rep) = slot_job
                ep_seed, pol_seed = episode_seeds(seed, e, _li, rep)
                pol = make_policy(pol_name, obs_size=_D, n_agents=_n_agents,
                                  n_actions=_venv.n_actions, seed=pol_seed,
                                  meta=_pmeta, layout_path=_lp)
                ropts = prepare_episode(pol, layouts[_li], ep_seed)
                ep = _rollout_episode(_venv, slot, pol, _agent0, _n_agents,
                                      max_pedestrians, ep_seed,
                                      action_repeat=action_repeat,
                                      reset_options=ropts)
                return pi, ep, e, rep

            jobs = [(pi, pol_name, e, rep)
                    for pi, pol_name in enumerate(policies)
                    for e in range(episodes_per)
                    for rep in range(max(int(replicas), 1))]
            for c0_i in range(0, len(jobs), venv.n):
                chunk = list(enumerate(jobs[c0_i:c0_i + venv.n]))
                for pi, ep, e, rep in venv._pool.map(_run, chunk):
                    packed = pack_episode(ep, T=T, D=D)
                    for k in ("obs", "actions", "rewards", "dones", "length"):
                        buf[k].append(packed[k])
                    buf["layout_idx"].append(li)
                    buf["policy_idx"].append(pi)
                    buf["obs_size"].append(D)
                    buf["arm"].append(str(policies[pi]))
                    buf["layout_file"].append(os.path.basename(_lpath(lp)))
                    buf["rgroup"].append("%d|%d|%d" % (li, pi, e))
                    buf["ridx"].append(int(rep))
        finally:
            venv.close()
    obs_sizes = np.array(buf["obs_size"], np.int64)
    arrays = dict(obs=_pad_stack(buf["obs"]), actions=_pad_stack(buf["actions"]),
                  rewards=np.stack(buf["rewards"]), dones=np.stack(buf["dones"]),
                  length=np.array(buf["length"]),
                  layout_idx=np.array(buf["layout_idx"]),
                  policy_idx=np.array(buf["policy_idx"]),
                  obs_size=int(obs_sizes.max()) if len(obs_sizes) else 0,
                  obs_size_per_episode=obs_sizes,
                  cell_per_episode=np.array([str(cell)] * len(obs_sizes)),
                  arm_per_episode=np.array(buf["arm"]),
                  layout_file_per_episode=np.array(buf["layout_file"]),
                  compliance_per_episode=np.full(
                      len(obs_sizes), _env_compliance(), np.float32),
                  replica_group_per_episode=np.array(buf["rgroup"]),
                  replica_idx_per_episode=np.array(buf["ridx"], np.int64))
    np.savez(out_path, **arrays)
    _write_meta(out_path, layout_paths, metas, policies,
                collect_config(layout_paths, episodes_per, seed,
                               max_pedestrians, policies, T,
                               action_repeat=action_repeat,
                               replicas=replicas), cell=cell)
    return out_path


def _lpath(lp):
    """layout 可以是路径字符串,也可以是已加载的 dict(单测用)。"""
    return lp if isinstance(lp, str) else str(lp)


def _pad_stack(arrs):
    """按各轴最大值零填充后 stack(只 padding 不缩放)。"""
    shape = tuple(max(a.shape[d] for a in arrs) for d in range(arrs[0].ndim))
    out = np.zeros((len(arrs),) + shape, dtype=arrs[0].dtype)
    for i, a in enumerate(arrs):
        out[(i,) + tuple(slice(0, s) for s in a.shape)] = a
    return out
