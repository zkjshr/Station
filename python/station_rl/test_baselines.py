"""Baselines unit tests (M5): IPPO / QMIX / Rule / Single-PPO.
No Godot, no VecEnv. Dims: obs_size=22, n_agents=4, n_actions=3 — with the
RulePolicy layout inference (n_exits=3, n_signs=4) this gives n_spaces=2:
    22 = 2 (spaces) + 3 (queues) + 12 (sign one-hots) + 3 (per-exit evac) + 2.
Run: cd python && python3 -m pytest station_rl/test_baselines.py -v"""
import numpy as np
import pytest
import torch

from station_rl.ippo import IPPO
from station_rl.qmix import QMIX, _Mixer
from station_rl.rule_policy import RulePolicy
from station_rl.single_ppo import SinglePPO

OBS, N, A = 22, 4, 3
# 队列槽位起点必须显式给(反推是恒等式,会静默读错;见 rule_policy.py)。
RULE_NS = OBS - 2 * A - N * A - 2

LEARNERS = [
    ("ippo", IPPO, {"epochs": 2}),
    ("qmix", QMIX, {"grad_steps": 3, "batch_size": 8}),
    ("single_ppo", SinglePPO, {"epochs": 2}),
]


def _synth_batch(T=16, n_inst=2, seed=0):
    """Same key set mappo.collect() returns (time-major flat, stride n_inst)."""
    rng = np.random.default_rng(seed)
    return {
        "obs": rng.random((T, OBS), dtype=np.float32),
        "actions": rng.integers(0, A, size=(T, N)).astype(np.int64),
        "logprobs": np.full((T, N), -1.0, np.float32),
        "rewards": rng.random(T).astype(np.float32),
        "dones": np.zeros(T, bool),
        "values": rng.random(T).astype(np.float32),
        "advantages": rng.standard_normal(T).astype(np.float32),
        "returns": rng.random(T).astype(np.float32),
        "last_value": np.zeros(n_inst, np.float32),
        "ep_returns": [],
    }


def _check_act(policy):
    a, lp, v = policy.act(np.zeros(OBS, np.float32))
    a, lp = np.asarray(a), np.asarray(lp)
    assert a.shape == (N,) and lp.shape == (N,)
    assert a.dtype.kind in "iu"
    assert a.min() >= 0 and a.max() < A
    assert np.all(np.isfinite(lp))
    assert isinstance(v, float) and np.isfinite(v)


# ------------------------------------------------------------ all learners
@pytest.mark.parametrize("name,cls,hp", LEARNERS)
def test_learner_act_shapes(name, cls, hp):
    _check_act(cls(obs_size=OBS, n_agents=N, n_actions=A, **hp))


@pytest.mark.parametrize("name,cls,hp", LEARNERS)
def test_learner_update_finite(name, cls, hp):
    stats = cls(obs_size=OBS, n_agents=N, n_actions=A, **hp).update(_synth_batch())
    assert isinstance(stats, dict) and stats
    for k, val in stats.items():
        assert np.isfinite(val), f"{name}.{k} = {val} is not finite"


# ------------------------------------------------------------------- IPPO
def test_ippo_critics_independent_and_trained():
    p = IPPO(obs_size=OBS, n_agents=N, n_actions=A, epochs=2)
    assert len(p.critic.heads) == N
    before = [h[0].weight.detach().clone() for h in p.critic.heads]
    p.update(_synth_batch())
    moved = [not torch.equal(b, h[0].weight)
             for b, h in zip(before, p.critic.heads)]
    assert any(moved), "no independent critic head received gradient"


# ------------------------------------------------------------------- QMIX
def test_qmix_mixer_scalar_and_monotonic():
    torch.manual_seed(0)
    mixer = _Mixer(n_agents=N, state_dim=OBS, embed_dim=8)
    state = torch.randn(5, OBS)
    qs = torch.randn(5, N)
    q_tot = mixer(state, qs)
    assert q_tot.shape == (5,)  # one scalar Q_tot per joint action
    assert torch.all(torch.isfinite(q_tot))
    # QMIX IGM monotonicity: raising any single agent's Q must not decrease
    # Q_tot (mixing weights pass through abs(), elu is non-decreasing).
    for i in range(N):
        qs_up = qs.clone()
        qs_up[:, i] += 1.0
        assert torch.all(mixer(state, qs_up) >= q_tot - 1e-6)


def test_qmix_ingest_reconstructs_instances():
    # T=16 rows flattened time-major with n_inst=2 -> each instance has an
    # 8-step stream -> 7 (s, a, r, s') transitions per instance = 14 total.
    p = QMIX(obs_size=OBS, n_agents=N, n_actions=A, grad_steps=1, batch_size=4)
    stats = p.update(_synth_batch(T=16, n_inst=2))
    assert stats["buffer_size"] == 14.0


def test_qmix_update_moves_q_net():
    p = QMIX(obs_size=OBS, n_agents=N, n_actions=A, grad_steps=4, batch_size=8)
    before = p.q_net[0].weight.detach().clone()
    p.update(_synth_batch())
    assert not torch.equal(before, p.q_net[0].weight)


def test_qmix_greedy_is_deterministic():
    # eps_end == eps_start == 0 -> pure argmax policy, same obs -> same action.
    p = QMIX(obs_size=OBS, n_agents=N, n_actions=A, eps_start=0.0, eps_end=0.0)
    obs = np.random.default_rng(3).random(OBS).astype(np.float32)
    a1, _, _ = p.act(obs)
    a2, _, _ = p.act(obs)
    np.testing.assert_array_equal(a1, a2)


def test_qmix_epsilon_greedy_logprobs_correct():
    # Regression: agent i's action logprob must reflect agent i's OWN greedy
    # move, not another agent's. At eps=1 every action is uniform (log 1/n);
    # at eps=0 a greedy action has prob 1 (logprob 0). Also logprobs must be
    # per-agent consistent even when agents' greedy actions collide.
    obs = np.random.default_rng(5).random(OBS).astype(np.float32)
    # eps = 1 -> uniform over n_actions for every agent.
    p1 = QMIX(obs_size=OBS, n_agents=N, n_actions=A, eps_start=1.0, eps_end=1.0)
    _, lp1, _ = p1.act(obs)
    np.testing.assert_allclose(lp1, np.log(1.0 / A), rtol=1e-5)
    # eps = 0 -> greedy prob 1; every returned logprob is exactly 0 (all acts greedy).
    p0 = QMIX(obs_size=OBS, n_agents=N, n_actions=A, eps_start=0.0, eps_end=0.0)
    _, lp0, _ = p0.act(obs)
    np.testing.assert_allclose(lp0, 0.0, atol=1e-6)


# ------------------------------------------------------------------- rule
def test_rule_deterministic_and_in_range():
    p = RulePolicy(obs_size=OBS, n_agents=N, n_actions=A, n_spaces=RULE_NS)
    obs = np.random.default_rng(1).random(OBS).astype(np.float32)
    a1, lp1, v1 = p.act(obs)
    a2, lp2, v2 = p.act(obs)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(lp1, lp2)
    assert a1.min() >= 0 and a1.max() < A
    np.testing.assert_array_equal(lp1, np.zeros(N, np.float32))
    assert v1 == 0.0 and v2 == 0.0


def test_rule_picks_shortest_queue():
    p = RulePolicy(obs_size=OBS, n_agents=N, n_actions=A, n_spaces=RULE_NS)
    obs = np.zeros(OBS, np.float32)
    # Queue slots are [n_spaces, n_spaces + n_exits) = [2, 5).
    obs[2:5] = [0.5, 0.1, 0.9]  # exit 1 uniquely shortest
    a, _, _ = p.act(obs)
    assert np.all(a == 1)


def test_rule_zero_queue_tiebreak_spreads_signs():
    p = RulePolicy(obs_size=OBS, n_agents=N, n_actions=A, n_spaces=RULE_NS)
    a, _, _ = p.act(np.zeros(OBS, np.float32))
    # All queues zero -> deterministic sign-index fallback i % n_exits.
    np.testing.assert_array_equal(a, np.array([0, 1, 2, 0]))


def test_rule_update_is_noop():
    assert RulePolicy(obs_size=OBS, n_agents=N, n_actions=A, n_spaces=RULE_NS).update(_synth_batch()) == {}


def test_rule_rejects_inconsistent_dims():
    with pytest.raises(ValueError):
        RulePolicy(obs_size=10, n_agents=N, n_actions=A)  # n_spaces would be < 0


# -------------------------------------------------------------- single-PPO
def test_single_ppo_actor_is_factored_joint():
    p = SinglePPO(obs_size=OBS, n_agents=N, n_actions=A)
    logits = p.actor(torch.zeros(7, OBS))
    assert logits.shape == (7, N, A)  # one head, factored per-sign logits


def test_rule_policy_refuses_to_infer_offsets_on_expanded_obs():
    """204 维 obs 下反推 n_spaces 会得到 162(真实 2),从而把每牌静态块当队列读。
    现在必须报错而不是静默读错槽位(2026-08-15 实测的真实 bug)。"""
    import pytest
    from station_rl.rule_policy import RulePolicy
    with pytest.raises(ValueError, match="queue_lo"):
        RulePolicy(204, n_agents=8, n_actions=4)


def test_rule_policy_uses_explicit_queue_lo():
    import numpy as np
    from station_rl.rule_policy import RulePolicy
    p = RulePolicy(204, n_agents=8, n_actions=4, queue_lo=2)
    obs = np.zeros(204, np.float32)
    obs[2:6] = [0.9, 0.9, 0.1, 0.9]          # exit 2 队列最短
    acts, _, _ = p.act(obs)
    assert acts.tolist() == [2] * 8
    obs[2:6] = [0.1, 0.1, 0.9, 0.9]          # 两个并列最短 -> 按牌下标轮流,不群聚
    acts, _, _ = p.act(obs)
    assert acts.tolist() == [0, 1, 0, 1, 0, 1, 0, 1]


def test_rule_policy_explicit_n_spaces_also_accepted():
    """显式给 n_spaces 也算显式(老调用点的兼容路径)。"""
    from station_rl.rule_policy import RulePolicy
    p = RulePolicy(204, n_agents=8, n_actions=4, n_spaces=2)
    assert p._q_lo == 2


def test_rule_policy_nearest_mode_needs_no_offsets():
    """nearest 模式不读 obs,不该被偏移量要求挡住。"""
    from station_rl.rule_policy import RulePolicy
    p = RulePolicy(204, n_agents=8, n_actions=4, mode="nearest")
    assert p.act(None)[0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
