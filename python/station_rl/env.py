"""PettingZoo ParallelEnv over the Godot station's in-episode RPC plane.

Launches a headless Godot process running the station scene, connects over
WorldRPC, and exposes the sign agents as a multi-agent RL env. All agents share
one global macro-state observation and one shared reward (centralized-critic
friendly)."""
from __future__ import annotations

import os
import subprocess
import time

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from station_rl.client import GodotRPCClient

GODOT_BIN = os.environ.get("GODOT_BIN", "/Applications/Godot.app/Contents/MacOS/Godot")
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# M5: RL training uses the M-tier fork; the S-tier station.tscn stays the M1 demo.
STATION_SCENE = "stages/station/station_train.tscn"
BIM_SCENE = "stages/bim/bim_hub.tscn"


class StationParallelEnv(ParallelEnv):
    metadata = {"name": "station_evac_v0"}

    def __init__(self, port: int = 11008, launch: bool = True, fixed_fps: int = 60,
                 connect_timeout: float = 30.0, layout_path: str | None = None,
                 time_scale: float = 1.0, scene_path: str = STATION_SCENE,
                 max_episode_time: float = 0.0):
        super().__init__()
        self._port = port
        self._proc = None
        self.scene_path = scene_path
        if launch:
            # STATION_HEADED=1: 有头目验模式(用户看采集逻辑),去掉 --headless。
            # 默认关 = 启动命令逐位不变。
            cmd = [GODOT_BIN]
            if os.environ.get("STATION_HEADED", "") != "1":
                cmd.append("--headless")
            cmd += ["--fixed-fps", str(fixed_fps),
                    "--path", PROJECT_ROOT, self.scene_path, "--", "--rpc-port", str(port)]
            # M5b: optional layout override, same launch-config passthrough
            # pattern as --rpc-port (no sim-logic change).
            if layout_path:
                cmd += ["--layout-path", layout_path]
            # M5 time dilation: engine-level global time scale (Godot side:
            # WorldRPCServer._resolve_time_scale). Only passed when non-default
            # so legacy launch commands stay byte-identical.
            if time_scale != 1.0:
                cmd += ["--time-scale", str(time_scale)]
            # RP1(2026-09-27): physical-second budget override (wall-compression
            # semantics). Only passed when non-default.
            if max_episode_time:
                cmd += ["--max-episode-time", str(max_episode_time)]
            # 诊断用附加引擎参数（如 --rendering-driver opengl3 绕开 Metal），
            # 插在 "--" 之前；仅 STATION_GODOT_ARGS 设置时生效。
            extra = os.environ.get("STATION_GODOT_ARGS", "")
            if extra:
                dash = cmd.index("--")
                cmd[dash:dash] = extra.split()
            godot_log = os.environ.get("STATION_GODOT_LOG", "")
            if godot_log:
                self._log_f = open(godot_log, "w")
                self._proc = subprocess.Popen(cmd, stdout=self._log_f,
                                              stderr=subprocess.STDOUT)
            else:
                self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._client = self._connect_with_retry(connect_timeout)
        info = self._client.call("describe")
        self.possible_agents = list(info["agents"])
        self._exit_ids = list(info["exit_ids"])
        self._obs_size = int(info["obs_size"])
        # obs 各块的起始下标,由 Godot(写 obs 的那一侧)报出。按偏移量取 obs 的
        # 消费者必须读这里,不要靠 obs_size 反推 —— 反推在 2026-08-13 的 obs
        # 扩展后已经让 RulePolicy 读错了槽位(详见 rule_policy.py)。
        self.obs_offsets = dict(info.get("obs_offsets") or {})
        self.decision_period = float(info["decision_period"])
        self.agents = list(self.possible_agents)

    def _connect_with_retry(self, timeout: float) -> GodotRPCClient:
        deadline = time.time() + timeout
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                return GodotRPCClient(port=self._port)
            except OSError as e:
                last_err = e
                time.sleep(0.25)
        raise ConnectionError(f"could not connect to Godot WorldRPC on {self._port}: {last_err}")

    def wait_for_agents(self, timeout: float = 1800.0) -> None:
        """轮询 describe 直到 signage agents 就绪。大布局(或多实例并发)烘焙
        期间,构造期的首次 describe 常拿到空 agent 表——bench 与 VecEnv 都
        曾因此误判/崩溃,统一在这里等。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            info = self._client.call("describe")
            if info.get("agents"):
                self.possible_agents = list(info["agents"])
                self._exit_ids = list(info["exit_ids"])
                self._obs_size = int(info["obs_size"])
                self.obs_offsets = dict(info.get("obs_offsets") or {})
                self.decision_period = float(info["decision_period"])
                self.agents = list(self.possible_agents)
                return
            time.sleep(2.0)
        raise RuntimeError(f"agents never registered on port {self._port}")

    def wait_for_navigation(self, timeout: float = 1800.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            info = self._client.call("describe")
            if "nav_iteration" not in info:
                raise RuntimeError(
                    "Godot describe 缺少 nav_iteration，无法确认导航同步协议")
            if int(info["nav_iteration"]) >= 2:
                return
            time.sleep(0.1)
        raise RuntimeError(f"navigation never synchronized on port {self._port}")

    def observation_space(self, agent):
        return spaces.Box(low=0.0, high=np.inf, shape=(self._obs_size,), dtype=np.float32)

    def action_space(self, agent):
        return spaces.Discrete(len(self._exit_ids))

    def observe_cells(self) -> dict:
        """World-model grid state channel (WM design v2 §2.2). Independent of
        the flat 204-dim `observe()` channel used by MAPPO — that one is
        byte-identical to before, so model-free baseline ckpts stay valid.

        Returns named arrays (NOT an offset-parsed flat vector): grid geometry,
        per-cell density / mean speed / mean flow (vx,vz) / intent distribution
        over exits / static walkability, plus per-exit and per-sign rows and
        `sign_targets` — EVERY sign's current exit index, so the full joint
        action is recoverable (the agent-0 truncation is what made the
        transition a non-function; see plan 2026-08-15 §6 F1)."""
        return self._client.call("observe_cells")

    def reset(self, seed=None, options=None):
        self.wait_for_navigation()
        seed = 0 if seed is None else int(seed)
        params = {"seed": seed}
        if options and options.get("max_pedestrians"):
            params["max_pedestrians"] = int(options["max_pedestrians"])
        # central_dispatch 第四臂开关(spec 2026-08-10):透传 reset 的可选键。
        if options and options.get("central_dispatch"):
            params["central_dispatch"] = True
        result = self._client.call("reset", params)
        self.agents = list(self.possible_agents)
        vec = np.asarray(result["obs"], dtype=np.float32)
        obs = {a: vec.copy() for a in self.agents}
        infos = {a: {} for a in self.agents}
        return obs, infos

    def step(self, actions):
        result = self._client.call("step", {"actions": {a: int(v) for a, v in actions.items()}})
        vec = np.asarray(result["obs"], dtype=np.float32)
        reward = float(result["reward"])
        done = bool(result["done"])
        obs = {a: vec.copy() for a in self.agents}
        rewards = {a: reward for a in self.agents}
        terminations = {a: done for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: {"evacuated": result.get("evacuated", 0), "sim_time": result.get("sim_time", 0.0),
                     "evacuated_per_exit": result.get("evacuated_per_exit", {}),
                     "imbalance": result.get("imbalance", 0.0),
                     "avail": result.get("avail", 0.0)} for a in self.agents}
        if done:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def close_exit(self, exit_id: str, reopen: bool = False) -> dict:
        """RP6: mid-egress exit closure (only when Godot launched with
        -- --exit-closure; otherwise Godot returns an error result)."""
        return self._client.call("close_exit",
                                 {"exit_id": str(exit_id), "open": bool(reopen)})

    def close(self):
        if getattr(self, "_client", None) is not None:
            self._client.close()
            self._client = None
        if self._proc is not None:
            # Windows console 版 Godot 是启动器,真身是其子进程:terminate 只杀
            # 壳会漏真身(全速空转占核占端口,2026-10-22 实测累积 16 个)。
            # taskkill /T 击杀整棵进程树;失败再退回原 terminate 路径。
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self._proc.pid)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
