"""IPPO baseline (M5, spec 7): independent PPO with DECENTRALIZED critics.

Same duck-typed interface as MAPPO (see mappo.py):
    IPPO(obs_size, n_agents, n_actions, **hp)
    .act(obs) -> (actions (n_agents,) int, logprobs (n_agents,), value float)
    .update(batch) -> dict of finite stats

The actor is unchanged from MAPPO (one parameter-shared MLP, input = global
obs ++ agent-id one-hot). The critic is NOT MAPPO's single centralized
V(global_obs): each agent owns an INDEPENDENT value network V_i(obs), trained
toward its own copy of the shared return target. Critics share no parameters
and there is no centralized value over the joint state.

Honest scope note (spec 10): the station env gives every agent the SAME global
macro obs and the SAME scalar reward, so an "independent" critic's information
set equals the centralized one's. IPPO here therefore differs from MAPPO in
critic parameterization/centralization only (n independent value functions vs
one centralized value) — which is exactly the critic-centralization ablation
this baseline is meant to isolate.

Batch usage: identical to MAPPO — obs/actions/logprobs plus either
advantages/returns (from mappo.collect) or rewards/dones/values/last_value
(GAE computed here, inherited). The scalar `value` returned by act() is the
MEAN of the per-agent values so collect()'s single-stream GAE stays
well-defined; advantages are shared (the reward is shared), while the value
loss is per-agent independent.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from station_rl.mappo import MAPPO, _mlp


class _PerAgentCritic(nn.Module):
    """n_agents independent value heads; forward(obs) -> (B, n_agents)."""

    def __init__(self, obs_size, n_agents, hidden):
        super().__init__()
        self.heads = nn.ModuleList(
            [_mlp([obs_size, hidden, hidden, 1]) for _ in range(n_agents)])

    def forward(self, obs):  # (B, obs_size) -> (B, n_agents)
        return torch.cat([h(obs) for h in self.heads], dim=-1)


class IPPO(MAPPO):
    def __init__(self, obs_size, n_agents, n_actions, **hp):
        super().__init__(obs_size, n_agents, n_actions, **hp)
        hidden = hp.get("hidden", 128)
        # Replace the centralized critic with per-agent independent critics.
        self.critic = _PerAgentCritic(obs_size, n_agents, hidden)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=hp.get("lr", 3e-4))

    @torch.no_grad()
    def act(self, obs):  # obs: (obs_size,) shared -> actions, logprobs, value
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits = self.actor(self._actor_in(o)).squeeze(0)  # (n_agents, n_actions)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        # Scalar interface for collect(): mean of the independent values.
        v = float(self.critic(o).mean().item())
        return a.numpy(), dist.log_prob(a).numpy(), v

    def update(self, batch):
        """PPO update — identical machinery to MAPPO.update EXCEPT the value
        loss: each agent's independent critic is regressed toward the shared
        return target (broadcast), keeping critics fully decentralized. The
        loop is duplicated rather than inherited because the value-loss shape
        change ((B,) centralized vs (B, n_agents) independent) sits in the
        middle of MAPPO's monolithic update; the policy loss, clipping, GAE
        handling and minibatching are intentionally byte-equivalent so IPPO
        and MAPPO differ ONLY in critic centralization."""
        obs = torch.as_tensor(np.asarray(batch["obs"]), dtype=torch.float32)
        actions = torch.as_tensor(np.asarray(batch["actions"]), dtype=torch.long)
        old_logprobs = torch.as_tensor(np.asarray(batch["logprobs"]), dtype=torch.float32)
        if "advantages" in batch:
            adv = torch.as_tensor(np.asarray(batch["advantages"]), dtype=torch.float32)
            ret = torch.as_tensor(np.asarray(batch["returns"]), dtype=torch.float32)
        else:
            adv_np, ret_np = self.compute_gae(
                batch["rewards"], batch["values"], batch["dones"], batch["last_value"])
            adv = torch.as_tensor(adv_np)
            ret = torch.as_tensor(ret_np)

        T = obs.shape[0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        mb_size = max(1, T // self.minibatch)
        stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
        n_updates = 0
        idx = np.arange(T)
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for start in range(0, T, mb_size):
                mb = idx[start:start + mb_size]
                mb_obs, mb_act = obs[mb], actions[mb]
                mb_old_lp, mb_adv, mb_ret = old_logprobs[mb], adv[mb], ret[mb]

                logits = self.actor(self._actor_in(mb_obs))  # (B, n_agents, n_actions)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(mb_act)               # (B, n_agents)
                entropy = dist.entropy().mean()

                logratio = new_lp - mb_old_lp
                ratio = logratio.exp()
                mb_adv_b = mb_adv.unsqueeze(1).expand_as(ratio)  # shared A_t -> every agent
                pg_loss = torch.max(-mb_adv_b * ratio,
                                    -mb_adv_b * ratio.clamp(1 - self.clip, 1 + self.clip)).mean()

                # --- the ONLY functional difference vs MAPPO.update ---
                v = self.critic(mb_obs)                      # (B, n_agents)
                v_loss = F.mse_loss(v, mb_ret.unsqueeze(1).expand_as(v))
                # ------------------------------------------------------
                loss = pg_loss - self.ent_coef * entropy + self.vf_coef * v_loss

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()), 0.5)
                self.opt.step()

                stats["pi_loss"] += float(pg_loss.item())
                stats["v_loss"] += float(v_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["approx_kl"] += float(((ratio - 1) - logratio).mean().item())
                n_updates += 1
        for k in stats:
            stats[k] /= max(1, n_updates)
        return stats
