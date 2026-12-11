import os
from pathlib import Path
import subprocess
import time

from .client import GodotRPCClient


class DynamicSchedulingEnv:
    def __init__(self, port=11008, launch=True, godot_bin=None, project_root=None,
                 layout_path=None, max_episode_time=252.0, time_scale=1.0,
                 headed=False, allow_exit_closure=False, fixed_fps=60,
                 connect_timeout=60.0, host="127.0.0.1", godot_log=None,
                 _client_factory=GodotRPCClient):
        self.port = int(port)
        self._proc = None
        self._client = None
        self._log_file = None
        self._allow_exit_closure = bool(allow_exit_closure)
        root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
        binary = godot_bin or os.environ.get(
            "GODOT_BIN", "/Applications/Godot.app/Contents/MacOS/Godot")
        try:
            if launch:
                command = [binary]
                if not headed:
                    command.append("--headless")
                command += ["--fixed-fps", str(fixed_fps), "--path", str(root.resolve()),
                            "stages/station/station_train.tscn", "--",
                            "--rpc-port", str(self.port)]
                selected_layout = (Path(layout_path).resolve() if layout_path else
                                   root / "runs/collection_sight/layouts_v11s/hot_block.json")
                command += ["--layout-path", str(selected_layout)]
                if max_episode_time is not None:
                    if max_episode_time <= 0:
                        raise ValueError("max_episode_time must be positive or None")
                    command += ["--max-episode-time", str(float(max_episode_time))]
                if time_scale <= 0:
                    raise ValueError("time_scale must be positive")
                if time_scale != 1.0:
                    command += ["--time-scale", str(float(time_scale))]
                if allow_exit_closure:
                    command.append("--exit-closure")
                if godot_log:
                    self._log_file = open(godot_log, "w", encoding="utf-8")
                    output = self._log_file
                else:
                    output = subprocess.DEVNULL
                self._proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            self._client = self._connect(host, connect_timeout, _client_factory)
            self._wait_until_ready(connect_timeout)
        except Exception:
            self.close()
            raise

    def _connect(self, host, timeout, factory):
        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                return factory(host=host, port=self.port, timeout=timeout)
            except OSError as error:
                last_error = error
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(f"Godot exited before WorldRPC was ready: {self._proc.returncode}")
                time.sleep(0.1)
        raise ConnectionError(f"could not connect to Godot WorldRPC on {self.port}: {last_error}")

    def _wait_until_ready(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            info = self._client.call("describe")
            if info.get("agents") and int(info.get("nav_iteration", 0)) >= 2:
                self.sign_ids = list(info["agents"])
                self.exit_ids = list(info["exit_ids"])
                self.decision_period = float(info["decision_period"])
                return
            time.sleep(0.1)
        raise TimeoutError("Godot signs or navigation did not become ready")

    def reset(self, seed=0, max_pedestrians=500, hot_block=None):
        seed = self._integer(seed, "seed", minimum=0)
        max_pedestrians = self._integer(max_pedestrians, "max_pedestrians", minimum=1)
        params = {"seed": seed, "max_pedestrians": max_pedestrians}
        if hot_block is not None:
            hot_block = self._integer(hot_block, "hot_block", minimum=0)
            if hot_block > 7:
                raise ValueError("hot_block must be between 0 and 7")
            params["hot_block"] = hot_block
        self._client.call("reset", params)
        return self.state()

    def step(self, actions):
        if not isinstance(actions, dict):
            raise ValueError("actions must be a sign_id -> exit_id dictionary")
        indexed = {}
        for sign_id, target in actions.items():
            if sign_id not in self.sign_ids:
                raise ValueError(f"unknown sign_id: {sign_id}")
            if isinstance(target, str):
                if target not in self.exit_ids:
                    raise ValueError(f"unknown exit_id: {target}")
                indexed[sign_id] = self.exit_ids.index(target)
            else:
                index = self._integer(target, f"action for {sign_id}", minimum=0)
                if index >= len(self.exit_ids):
                    raise ValueError(f"exit index out of range for {sign_id}: {index}")
                indexed[sign_id] = index
        result = self._client.call("step", {"actions": indexed})
        info = {key: result.get(key) for key in
                ("evacuated_per_exit", "rho_peak", "imbalance", "avail")}
        return result["state"], float(result["reward"]), bool(result["done"]), info

    def state(self):
        return self._client.call("scheduling_state")

    def close_exit(self, exit_id, reopen=False):
        if not self._allow_exit_closure:
            raise RuntimeError("exit closure requires allow_exit_closure=True")
        if exit_id not in self.exit_ids:
            raise ValueError(f"unknown exit_id: {exit_id}")
        return self._client.call("close_exit", {"exit_id": exit_id, "open": bool(reopen)})

    @staticmethod
    def _integer(value, name, minimum):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        return value

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._proc is not None:
            if self._proc.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(self._proc.pid)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
