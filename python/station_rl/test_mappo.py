"""MAPPO unit tests (M5): forward shapes, hand-computed GAE recursion,
PPO update finiteness + parameter movement, advantage-normalization guard.
No Godot, no VecEnv."""
import numpy as np
import torch

from station_rl.mappo import MAPPO, collect


def _synth_batch(m, T=16, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.random((T, 20), dtype=np.float32),
        "actions": rng.integers(0, 3, size=(T, 4)).astype(np.int64),
        "logprobs": np.full((T, 4), -1.0, np.float32),
        "rewards": rng.random(T).astype(np.float32),
        "dones": np.zeros(T, bool),
        "values": rng.random(T).astype(np.float32),
        "last_value": 0.0,
    }


def test_act_shapes():
    m = MAPPO(obs_size=20, n_agents=4, n_actions=3)
    a, lp, v = m.act(np.zeros(20, np.float32))
    assert a.shape == (4,) and lp.shape == (4,) and isinstance(v, float)
    assert a.min() >= 0 and a.max() < 3
    assert np.all(np.isfinite(lp)) and np.all(lp <= 0.0)  # log-probs of a categorical


def test_gae_no_done_gamma_lambda_1():
    # gamma=lambda=1, zero values: A_t = sum of remaining rewards.
    m = MAPPO(obs_size=4, n_agents=2, n_actions=2, gamma=1.0, gae_lambda=1.0)
    adv, ret = m.compute_gae(
        rewards=[1.0, 1.0, 1.0], values=[0.0, 0.0, 0.0],
        dones=[False, False, False], last_value=0.0)
    np.testing.assert_allclose(adv, [3.0, 2.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(ret, [3.0, 2.0, 1.0], rtol=1e-6)


def test_gae_done_boundary_blocks_bootstrap_and_accumulation():
    # gamma=lambda=1, zero values. dones=[F,T,F,T]; huge last_value must be
    # masked by done at T-1, and advantages must not leak across boundaries:
    #   t=3 (done):  d=1 + 100*(0) - 0 = 1;             A3 = 1
    #   t=2:         d=1 + V3*(1) - 0 = 1;              A2 = 1 + 1*A3 = 2
    #   t=1 (done):  d=1 + V2*(0) - 0 = 1;              A1 = 1 (+ 0*A2)
    #   t=0:         d=1 + V1*(1) - 0 = 1;              A0 = 1 + 1*A1 = 2
    m = MAPPO(obs_size=4, n_agents=2, n_actions=2, gamma=1.0, gae_lambda=1.0)
    adv, ret = m.compute_gae(
        rewards=[1.0, 1.0, 1.0, 1.0], values=[0.0, 0.0, 0.0, 0.0],
        dones=[False, True, False, True], last_value=100.0)
    np.testing.assert_allclose(adv, [2.0, 1.0, 2.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(ret, adv, rtol=1e-6)


def test_gae_discount_and_bootstrap_hand_computed():
    # gamma=lambda=0.9, values=0.5, last_value=1.0, no dones:
    #   d2 = 3 + .9*1.0 - .5 = 3.4;            A2 = 3.4
    #   d1 = 2 + .9*0.5 - .5 = 1.95;           A1 = 1.95 + .81*3.4  = 4.704
    #   d0 = 1 + .9*0.5 - .5 = 0.95;           A0 = 0.95 + .81*4.704 = 4.76024
    m = MAPPO(obs_size=4, n_agents=2, n_actions=2, gamma=0.9, gae_lambda=0.9)
    adv, ret = m.compute_gae(
        rewards=[1.0, 2.0, 3.0], values=[0.5, 0.5, 0.5],
        dones=[False, False, False], last_value=1.0)
    np.testing.assert_allclose(adv, [4.76024, 4.704, 3.4], rtol=1e-5)
    np.testing.assert_allclose(ret, np.array([4.76024, 4.704, 3.4]) + 0.5, rtol=1e-5)


def test_update_runs_and_changes_params():
    m = MAPPO(obs_size=20, n_agents=4, n_actions=3, epochs=2)
    before = [p.detach().clone() for p in m.actor.parameters()]
    stats = m.update(_synth_batch(m))
    for k in ("pi_loss", "v_loss", "entropy"):
        assert np.isfinite(stats[k]), k
    after = list(m.actor.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after)), \
        "actor parameters did not change after update"


def test_update_equal_advantages_no_nan():
    # All-identical advantages: normalization divides by (0-std + eps) -> zeros,
    # must not produce NaN losses. Exercises the precomputed adv/ret path.
    m = MAPPO(obs_size=20, n_agents=4, n_actions=3, epochs=2)
    batch = _synth_batch(m)
    batch["advantages"] = np.full(16, 5.0, np.float32)
    batch["returns"] = np.full(16, 5.0, np.float32)
    stats = m.update(batch)
    for k, v in stats.items():
        assert np.isfinite(v), f"{k} not finite: {v}"


# ---- Stage 2:per-agent 奖励分解 ----

def test_per_agent_critic_head_count():
    m_sh = MAPPO(obs_size=20, n_agents=4, n_actions=3)                      # λ=0
    m_pa = MAPPO(obs_size=20, n_agents=4, n_actions=3,
                 local_reward_coef=0.5, density_lo=10)                      # λ>0
    assert m_sh.per_agent is False
    assert m_pa.per_agent is True
    o = np.zeros(20, np.float32)
    assert m_sh.critic(torch.as_tensor(o).unsqueeze(0)).shape == (1, 1)      # 单头
    assert m_pa.critic(torch.as_tensor(o).unsqueeze(0)).shape == (1, 4)      # n_agents 头
    assert m_pa.value_per_agent(o).shape == (4,)


def test_per_agent_rewards_reads_density_slots():
    # density_lo=10,n_agents=4 → 密度块在 obs[10:14]。reward_i = shared − λ·density_i。
    m = MAPPO(obs_size=20, n_agents=4, n_actions=3,
              local_reward_coef=0.5, density_lo=10)
    nobs = np.zeros(20, np.float32)
    nobs[10:14] = [0.0, 0.2, 0.4, 1.0]
    r = m.per_agent_rewards(2.0, nobs)
    np.testing.assert_allclose(r, [2.0, 1.9, 1.8, 1.5], rtol=1e-6)


def test_update_per_agent_shapes_and_finiteness():
    m = MAPPO(obs_size=20, n_agents=4, n_actions=3, epochs=2,
              local_reward_coef=0.5, density_lo=10)
    T = 16
    batch = _synth_batch(m, T=T)
    batch["advantages"] = np.random.default_rng(1).random((T, 4)).astype(np.float32)
    batch["returns"] = np.random.default_rng(2).random((T, 4)).astype(np.float32)
    before = [p.detach().clone() for p in m.actor.parameters()]
    stats = m.update(batch)
    for k, v in stats.items():
        assert np.isfinite(v), f"{k} not finite: {v}"
    after = list(m.actor.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


class _FakeEnv:
    def reset(self, seed=0, options=None):
        return {"s0": np.zeros(20, np.float32)}, {}


class _FakeVecEnv:  # collect() 触及的最小接口;density 块 [10:14] 给可识别值
    def __init__(self):
        self.n = 1
        self.possible_agents = ["s0", "s1", "s2", "s3"]
        self.single_obs_size = 20
        self.envs = [_FakeEnv()]
        self._t = 0

    def reset(self, seed=0, max_pedestrians=None):
        return np.zeros((self.n, self.single_obs_size), np.float32)

    def step(self, actions):
        self._t += 1
        nxt = np.zeros((self.n, self.single_obs_size), np.float32)
        nxt[0, 10:14] = [0.1, 0.2, 0.3, 0.4]  # per-sign 密度
        done = self._t % 5 == 0
        return (nxt, np.array([1.0], np.float32), np.array([done]),
                [{"s0": {}}])

    def close(self):
        pass


def test_collect_per_agent_produces_per_agent_streams():
    m = MAPPO(obs_size=20, n_agents=4, n_actions=3,
              local_reward_coef=0.5, density_lo=10)
    batch = collect(_FakeVecEnv(), m, n_steps=10, seed=0)
    T = 10 * 1
    assert batch["rewards"].shape == (T, 4)
    assert batch["advantages"].shape == (T, 4)
    assert batch["returns"].shape == (T, 4)
    # reward_i = 1.0 − 0.5·density_i:density [0.1..0.4] → 各牌首窗 reward 不同
    assert not np.allclose(batch["rewards"][0, 0], batch["rewards"][0, 3])
    stats = m.update(batch)  # per-agent update 端到端有限
    assert all(np.isfinite(v) for v in stats.values())


def test_collect_lambda_zero_matches_shared_streams():
    m = MAPPO(obs_size=20, n_agents=4, n_actions=3)  # λ=0 → 共享信用
    batch = collect(_FakeVecEnv(), m, n_steps=10, seed=0)
    T = 10 * 1
    assert batch["rewards"].shape == (T,)        # 单流,与 Stage 1 一致
    assert batch["advantages"].shape == (T,)
