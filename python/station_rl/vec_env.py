"""Vector env (M5): N StationParallelEnv instances, each its own headless Godot
on base_port+i. On-policy collection for MAPPO/baselines. Instances are stepped
CONCURRENTLY on a persistent ThreadPoolExecutor (spec 2026-08-10 §1): each
instance owns its socket/client, so N Godot processes advance physics in
parallel across cores; pool.map preserves instance order. RPC protocol
unchanged (one outstanding request per connection, per instance).

All agents share one global macro-state observation (centralized-critic
friendly), so VecEnv extracts a single shared vector per instance via
``obs[possible_agents[0]]``. ``single_obs_size`` is read back from the live
env's ``describe`` (never hardcoded) so Godot-side obs extensions (Task 2)
flow through unchanged.

Auto-reset on ``done`` is the rollout loop's job (train.py), not VecEnv's.
A per-instance crash-restart guard relaunches a dead Godot on the same port.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from station_rl.env import StationParallelEnv

log = logging.getLogger(__name__)

# Errors that mean "the Godot process / RPC socket died" and trigger relaunch.
_CRASH_ERRORS = (OSError, ConnectionError, TimeoutError)


class VecEnv:
    def __init__(self, n_instances: int = 2, base_port: int = 11008,
                 fixed_fps: int = 60, launch: bool = True,
                 layout_path: str | None = None, time_scale: float = 1.0,
                 scene_path: str | None = None,
                 max_episode_time: float = 0.0):
        self.n = n_instances
        self.base_port = base_port
        self.fixed_fps = fixed_fps
        self.launch = launch
        # M5b: layout is bound at Godot launch; all instances of this VecEnv
        # share it. collect() launches one VecEnv per layout.
        self.layout_path = layout_path
        self.time_scale = time_scale
        self.max_episode_time = max_episode_time
        self.scene_path = scene_path
        self.envs = [StationParallelEnv(port=base_port + i, launch=launch,
                                        fixed_fps=fixed_fps, layout_path=layout_path,
                                        time_scale=time_scale,
                                        scene_path=scene_path or "stages/station/station_train.tscn",
                                        max_episode_time=max_episode_time)
                     for i in range(n_instances)]
        # N 实例并发烘焙:envs[0] 构造期的 describe 可能空表(曾致 IndexError)
        self.envs[0].wait_for_agents()
        self.possible_agents = list(self.envs[0].possible_agents)
        self.single_obs_size = self.envs[0]._obs_size
        self.obs_offsets = dict(getattr(self.envs[0], "obs_offsets", {}) or {})
        self.n_actions = self.envs[0].action_space(self.possible_agents[0]).n
        self._pool = ThreadPoolExecutor(max_workers=n_instances,
                                        thread_name_prefix="vecenv")

    # -- crash-restart guard -------------------------------------------------
    def _relaunch(self, i: int) -> None:
        """Close + relaunch instance i on its original port, then re-reset it."""
        port = self.base_port + i
        log.warning("VecEnv: instance %d (port %d) crashed; relaunching", i, port)
        try:
            self.envs[i].close()
        except Exception:  # noqa: BLE001 - best-effort cleanup of a dead proc
            pass
        self.envs[i] = StationParallelEnv(port=port, launch=self.launch,
                                          fixed_fps=self.fixed_fps,
                                          layout_path=self.layout_path,
                                          time_scale=self.time_scale,
                                          scene_path=self.scene_path or "stages/station/station_train.tscn",
                                          max_episode_time=self.max_episode_time)

    # -- batched API ----------------------------------------------------------
    def reset(self, seed: int = 0, max_pedestrians: int | None = None):
        opts = {"max_pedestrians": max_pedestrians} if max_pedestrians else None
        obs = list(self._pool.map(lambda i: self._reset_one(i, seed, opts),
                                  range(self.n)))
        return np.stack(obs)  # (n_instances, obs_size)

    def _reset_one(self, i: int, seed: int, opts):
        """Reset instance i (seed=seed+i); crash -> relaunch + retry (per-instance)."""
        try:
            o, _ = self.envs[i].reset(seed=seed + i, options=opts)
        except _CRASH_ERRORS as err:
            log.warning("VecEnv: reset instance %d failed: %s", i, err)
            self._relaunch(i)
            o, _ = self.envs[i].reset(seed=seed + i, options=opts)
        return o[self.possible_agents[0]]  # shared obs identical across agents

    def step(self, actions):
        """actions: (n_instances, n_agents) int array -> per-instance joint action dict.

        Steps all N instances CONCURRENTLY on self._pool; pool.map preserves
        instance order. Returns (obs, rews, dones, infos) identical in shape /
        dtype / key order to the serial version:
          obs   (n_instances, obs_size) float32 shared macro vector
          rews  (n_instances,)         float32 shared scalar reward
          dones (n_instances,)         bool
          infos list of per-instance info dicts
        """
        joints = [{a: int(actions[i][j]) for j, a in enumerate(self.possible_agents)}
                  for i in range(self.n)]
        obs, rews, dones, infos = [], [], [], []
        for obs_vec, rew, done, info in self._pool.map(
                self._step_one, range(self.n), joints):
            obs.append(obs_vec)
            rews.append(rew)
            dones.append(done)
            infos.append(info)
        return (np.stack(obs), np.asarray(rews, np.float32),
                np.asarray(dones, bool), infos)

    def _step_one(self, i: int, joint: dict):
        """Step instance i; on crash relaunch + re-reset + report a done boundary.

        Only worker i touches self.envs[i], so the crash-relaunch path is
        per-instance isolated under concurrency.
        """
        e = self.envs[i]
        try:
            o, r, term, trunc, info = e.step(joint)
            obs_vec = (o[self.possible_agents[0]] if e.agents
                       else np.zeros(self.single_obs_size, np.float32))
            rew = r[self.possible_agents[0]] if self.possible_agents[0] in r else 0.0
            done = term.get(self.possible_agents[0], True)
            return obs_vec, rew, done, info
        except _CRASH_ERRORS as err:
            # Instance died mid-step: episode state is lost. Relaunch on the
            # same port, re-reset, and report a done boundary so the rollout
            # loop starts a fresh episode from the returned reset obs.
            log.warning("VecEnv: step instance %d failed: %s", i, err)
            self._relaunch(i)
            o, _ = self.envs[i].reset(seed=0)
            return (o[self.possible_agents[0]], 0.0, True,
                    {a: {"crashed": True} for a in self.possible_agents})

    def close(self):
        for e in self.envs:
            try:
                e.close()
            except Exception:  # noqa: BLE001 - close must not raise on teardown
                pass
        self._pool.shutdown(wait=True)
