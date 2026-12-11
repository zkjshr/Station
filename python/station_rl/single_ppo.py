"""Single-agent PPO baseline (M5, spec 7): the non-MARL comparison.

Same duck-typed interface as MAPPO (see mappo.py):
    SinglePPO(obs_size, n_agents, n_actions, **hp)
    .act(obs) -> (actions (n_agents,) int, logprobs (n_agents,), value float)
    .update(batch) -> dict of finite stats

The whole joint sign configuration is treated as ONE agent. The joint action
is the FACTORED MultiDiscrete([n_actions] * n_agents): the actor is a single
MLP mapping global obs -> n_agents * n_actions logits, reshaped to
(n_agents, n_actions) so each sign's Categorical is conditionally independent
given the shared state (factoring avoids the n_actions ** n_agents joint
space; spec 7). The critic is V(global_obs) -> scalar, and the shared scalar
reward IS this single agent's reward.

GAE, PPO clipping, minibatching and act() are inherited unchanged from MAPPO:
with the factored single agent, MAPPO's per-agent logprob dimension is
exactly the per-factor joint logprob, and the shared advantage is the single
agent's advantage. The only differences vs MAPPO are the actor architecture
(no agent-id one-hot, one head over the joint factored action) — i.e. no
multi-agent decomposition at all, which is the point of the comparison.

Batch usage: identical to MAPPO (obs/actions/logprobs + advantages/returns,
or rewards/dones/values/last_value for in-update GAE).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from station_rl.mappo import MAPPO, _mlp


class _FactoredActor(nn.Module):
    """One MLP over the joint factored action: (B, obs) -> (B, n_agents, n_actions)."""

    def __init__(self, obs_size, n_agents, n_actions, hidden):
        super().__init__()
        self.n_agents, self.n_actions = n_agents, n_actions
        self.net = _mlp([obs_size, hidden, hidden, n_agents * n_actions])

    def forward(self, obs):
        return self.net(obs).view(-1, self.n_agents, self.n_actions)


class SinglePPO(MAPPO):
    def __init__(self, obs_size, n_agents, n_actions, **hp):
        super().__init__(obs_size, n_agents, n_actions, **hp)
        hidden = hp.get("hidden", 128)
        # Replace the id-conditioned shared actor with the factored joint actor.
        self.actor = _FactoredActor(obs_size, n_agents, n_actions, hidden)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=hp.get("lr", 3e-4))

    def _actor_in(self, obs_t):  # one global agent: no agent-id one-hot
        return obs_t
