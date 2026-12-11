import unittest
from unittest import mock

from ch4_dispatch.baselines import least_queue_actions, random_actions
from ch4_dispatch.env import DynamicSchedulingEnv


class FakeRPC:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.alive = 300

    def call(self, method, params=None):
        params = params or {}
        self.calls.append((method, params))
        if method == "describe":
            return {"agents": ["sign_a", "sign_b"], "exit_ids": ["exit_a", "exit_b"],
                    "nav_iteration": 2, "decision_period": 2.0}
        if method == "reset":
            self.alive = params["max_pedestrians"]
            return {"obs": [0.0]}
        if method == "scheduling_state":
            return self._state()
        if method == "step":
            return {"state": self._state(), "reward": 1.5, "done": False,
                    "evacuated_per_exit": {"exit_a": 0, "exit_b": 0},
                    "rho_peak": 0.2, "imbalance": 0.0, "avail": 0.0}
        if method == "close_exit":
            return {"ok": True, "exit_id": params["exit_id"], "closed": not params["open"]}
        raise AssertionError(method)

    def _state(self):
        return {"sim_time": 0.0, "alive": self.alive, "evacuated": 0,
                "done": False, "exit_ids": ["exit_a", "exit_b"],
                "sign_ids": ["sign_a", "sign_b"],
                "signs": {"sign_a": "exit_a", "sign_b": "exit_b"},
                "exits": {"exit_a": {"queue": 4}, "exit_b": {"queue": 1}}}

    def close(self):
        self.closed = True


class DynamicSchedulingEnvTests(unittest.TestCase):
    def connected_env(self):
        rpc = FakeRPC()
        env = DynamicSchedulingEnv(launch=False, allow_exit_closure=True, _client_factory=lambda **_kwargs: rpc)
        self.addCleanup(env.close)
        return env, rpc

    def test_reset_passes_seed_and_population(self):
        env, rpc = self.connected_env()
        state = env.reset(seed=42, max_pedestrians=175)
        self.assertEqual(state["alive"], 175)
        self.assertIn(("reset", {"seed": 42, "max_pedestrians": 175}), rpc.calls)
        env.reset(seed=42, max_pedestrians=175, hot_block=5)
        self.assertIn(("reset", {"seed": 42, "max_pedestrians": 175, "hot_block": 5}), rpc.calls)
        with self.assertRaises(ValueError):
            env.reset(hot_block=8)

    def test_reset_rejects_invalid_configuration(self):
        env, _ = self.connected_env()
        for seed, people in [(-1, 10), (0, 0), (0, -5), (0, 1.5)]:
            with self.subTest(seed=seed, people=people), self.assertRaises(ValueError):
                env.reset(seed=seed, max_pedestrians=people)

    def test_step_accepts_exit_ids_and_partial_actions(self):
        env, rpc = self.connected_env()
        env.reset()
        state, reward, done, info = env.step({"sign_a": "exit_b"})
        self.assertIn(("step", {"actions": {"sign_a": 1}}), rpc.calls)
        self.assertEqual(reward, 1.5)
        self.assertFalse(done)
        self.assertEqual(state["alive"], 500)
        self.assertEqual(info["rho_peak"], 0.2)

    def test_step_accepts_indices_but_rejects_unknown_ids(self):
        env, rpc = self.connected_env()
        env.reset()
        env.step({"sign_b": 0})
        self.assertIn(("step", {"actions": {"sign_b": 0}}), rpc.calls)
        for actions in [{"missing": 0}, {"sign_a": "missing"}, {"sign_a": 2}, {"sign_a": -1}]:
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                env.step(actions)

    def test_close_exit_and_close_rpc(self):
        env, rpc = self.connected_env()
        env.close_exit("exit_a")
        self.assertIn(("close_exit", {"exit_id": "exit_a", "open": False}), rpc.calls)
        env.close_exit("exit_a", reopen=True)
        self.assertIn(("close_exit", {"exit_id": "exit_a", "open": True}), rpc.calls)
        env.close()
        env.close()
        self.assertTrue(rpc.closed)

    def test_launch_configuration(self):
        rpc = FakeRPC()
        with mock.patch("subprocess.Popen") as popen:
            DynamicSchedulingEnv(
                project_root="unused", godot_bin="/godot", port=12000,
                layout_path="layout.json", max_episode_time=180.0,
                time_scale=4.0, allow_exit_closure=True,
                _client_factory=lambda **_kwargs: rpc)
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[:3], ["/godot", "--headless", "--fixed-fps"])
        self.assertIn("--layout-path", cmd)
        self.assertTrue(any(value.endswith("layout.json") for value in cmd))
        self.assertIn("--max-episode-time", cmd)
        self.assertIn("180.0", cmd)
        self.assertIn("--time-scale", cmd)
        self.assertIn("4.0", cmd)
        self.assertIn("--exit-closure", cmd)

    def test_default_population_and_hotzone_layout(self):
        rpc = FakeRPC()
        with mock.patch("subprocess.Popen") as popen:
            env = DynamicSchedulingEnv(godot_bin="/godot", _client_factory=lambda **_kwargs: rpc)
        self.addCleanup(env.close)
        command = popen.call_args.args[0]
        self.assertTrue(any(value.endswith("runs/collection_sight/layouts_v11s/hot_block.json") for value in command))
        self.assertEqual(env.reset()["alive"], 500)

    def test_queue_baseline_and_random_seed(self):
        state = FakeRPC()._state()
        self.assertEqual(least_queue_actions(state), {"sign_a": "exit_b", "sign_b": "exit_b"})
        self.assertEqual(random_actions(state, seed=7), random_actions(state, seed=7))


if __name__ == "__main__":
    unittest.main()
