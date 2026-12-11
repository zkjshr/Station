"""QMIX baseline (M5, spec 7): per-agent Q networks + monotonic mixing.

Same duck-typed interface as MAPPO (see mappo.py):
    QMIX(obs_size, n_agents, n_actions, **hp)
    .act(obs) -> (actions (n_agents,) int, logprobs (n_agents,), value float)
    .update(batch) -> dict of finite stats

Design:
- Q_i: ONE parameter-shared MLP (global obs ++ agent-id one-hot) -> n_actions
  Q-values, applied per agent (same weight-sharing pattern as MAPPO's actor).
  Since the station obs is already the global macro vector, each agent's Q net
  consumes it directly (spec 7: "obs 本即全局，Q 网直接消费").
- Mixer: a hypernetwork generates mixing weights/biases from the global obs
  (QMIX's "state"). Weights pass through abs(), so Q_tot is monotonic
  non-decreasing in every agent's chosen Q — the QMIX IGM condition, which
  makes per-agent argmax consistent with joint argmax.
- Control: epsilon-greedy over per-agent Q; off-policy TD(0) from a small
  circular replay buffer with target networks (hard sync every
  `target_update` gradient steps). Double-Q (argmax from the online net,
  evaluation by the target net) is optional via double_q=True; default off
  (plain max with target nets, classic QMIX).

Batch usage: update(batch) consumes the SAME dict mappo.collect() returns but
uses ONLY obs / actions / rewards / dones / last_value. `last_value`'s length
is the number of VecEnv instances = the row stride of collect()'s time-major
flattening (row = t * n_instances + i), needed to rebuild per-instance time
sequences and their next-obs. advantages / returns / values / logprobs are
IGNORED (QMIX is off-policy TD, not PPO). Two reconstruction caveats:
  * the FINAL transition of each instance segment is dropped — the batch
    stores pre-step obs only, so no next-obs exists for it;
  * when done_t is True the stored next-obs is actually a reset obs, which is
    harmless because the (1 - done) mask zeroes the bootstrap.
compute_gae() is provided ONLY so mappo.collect() can run unchanged (it calls
policy.compute_gae); its outputs are unused by update(). act() returns the
TRUE log-probabilities of the epsilon-greedy behavior policy and value =
Q_tot of the chosen joint action (a float, for collect()'s value buffer).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from station_rl.mappo import MAPPO, _mlp


class _Mixer(nn.Module):
    """Monotonic mixing network (QMIX): Q_tot = f_state(chosen per-agent Qs).

    Hypernetworks produce the mixing weights from the global state; abs()
    on w1/w2 guarantees d Q_tot / d Q_i >= 0 for every agent i (elu is
    non-decreasing), i.e. the IGM monotonicity condition."""

    def __init__(self, n_agents, state_dim, embed_dim):
        super().__init__()
        self.n_agents, self.embed_dim = n_agents, embed_dim
        self.hyper_w1 = nn.Linear(state_dim, n_agents * embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

    def forward(self, state, qs):
        # state: (B, state_dim); qs: (B, n_agents) chosen Q-values -> (B,) Q_tot
        B = state.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)
        h = F.elu(torch.bmm(qs.unsqueeze(1), w1) + b1)         # (B, 1, embed)
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        return (torch.bmm(h, w2) + b2).view(B)


class QMIX:
    def __init__(self, obs_size, n_agents, n_actions, hidden=64, mix_embed=32,
                 lr=5e-4, gamma=0.99, gae_lambda=0.95,
                 eps_start=1.0, eps_end=0.05, eps_decay=50000,
                 buffer_size=20000, batch_size=64, grad_steps=8,
                 target_update=200, double_q=False, seed=0):
        torch.manual_seed(seed)
        self.obs_size, self.n_agents, self.n_actions = obs_size, n_agents, n_actions
        self.gamma = gamma
        self.lam = gae_lambda  # only used by the collect()-compat compute_gae
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.batch_size, self.grad_steps, self.target_update = (
            batch_size, grad_steps, target_update)
        self.double_q = double_q
        self.q_net = _mlp([obs_size + n_agents, hidden, hidden, n_actions])
        self.mixer = _Mixer(n_agents, obs_size, mix_embed)
        self.target_q_net = _mlp([obs_size + n_agents, hidden, hidden, n_actions])
        self.target_mixer = _Mixer(n_agents, obs_size, mix_embed)
        self._sync_targets()
        for p in list(self.target_q_net.parameters()) + list(self.target_mixer.parameters()):
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(
            list(self.q_net.parameters()) + list(self.mixer.parameters()), lr=lr)
        self._eye = torch.eye(n_agents)
        self._rng = np.random.default_rng(seed)
        self._act_steps = 0    # epsilon schedule counter
        self._grad_steps = 0   # target-sync counter
        # Circular replay buffer.
        self._buf_size = buffer_size
        self._buf_obs = np.zeros((buffer_size, obs_size), np.float32)
        self._buf_act = np.zeros((buffer_size, n_agents), np.int64)
        self._buf_rew = np.zeros(buffer_size, np.float32)
        self._buf_done = np.zeros(buffer_size, bool)
        self._buf_next = np.zeros((buffer_size, obs_size), np.float32)
        self._buf_n = 0
        self._buf_ptr = 0

    # ------------------------------------------------------------- helpers
    def _sync_targets(self):
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    @property
    def epsilon(self):
        frac = min(1.0, self._act_steps / max(1, self.eps_decay))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _qs(self, net, obs_t):  # (B, obs_size) -> (B, n_agents, n_actions)
        B = obs_t.shape[0]
        obs_rep = obs_t.unsqueeze(1).expand(B, self.n_agents, -1)
        ids = self._eye.unsqueeze(0).expand(B, -1, -1)
        return net(torch.cat([obs_rep, ids], dim=-1))

    def compute_gae(self, rewards, values, dones, last_value):
        """collect() compatibility ONLY — QMIX.update ignores advantages and
        returns. Delegates to MAPPO's recursion (self carries gamma/lam)."""
        return MAPPO.compute_gae(self, rewards, values, dones, last_value)

    # ----------------------------------------------------------------- act
    @torch.no_grad()
    def act(self, obs):  # obs: (obs_size,) shared -> actions, logprobs, value
        self._act_steps += 1
        eps = self.epsilon
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        qs = self._qs(self.q_net, o).squeeze(0)                # (n_agents, n_actions)
        greedy = qs.argmax(dim=-1)
        if eps > 0.0:
            rand = torch.randint(0, self.n_actions, (self.n_agents,))
            mask = torch.rand(self.n_agents) < eps
            a = torch.where(mask, rand, greedy)
        else:
            a = greedy
        chosen = qs.gather(1, a.unsqueeze(1)).squeeze(1)       # (n_agents,)
        q_tot = float(self.mixer(o, chosen.unsqueeze(0)).item())
        # Honest per-agent epsilon-greedy behavior log-probs: agent i's action
        # gets prob (1-eps + eps/n_actions) iff it is agent i's OWN greedy move,
        # else eps/n_actions. (QMIX.update is off-policy TD and ignores these;
        # they exist only for collect() interface compatibility.)
        is_greedy = a == greedy
        prob = torch.where(
            is_greedy,
            torch.full((self.n_agents,), 1.0 - eps + eps / self.n_actions),
            torch.full((self.n_agents,), eps / self.n_actions))
        logprobs = prob.log()
        return a.numpy(), logprobs.numpy(), q_tot

    # -------------------------------------------------------------- update
    def _push(self, obs, act, rew, done, next_obs):
        i = self._buf_ptr
        self._buf_obs[i], self._buf_act[i] = obs, act
        self._buf_rew[i], self._buf_done[i], self._buf_next[i] = rew, done, next_obs
        self._buf_ptr = (self._buf_ptr + 1) % self._buf_size
        self._buf_n = min(self._buf_n + 1, self._buf_size)

    def _ingest(self, batch):
        """Rebuild per-instance (s, a, r, done, s') transitions from the
        time-major flat batch (row = t * n_instances + i) and push them into
        the replay buffer. See module docstring for the two caveats."""
        obs = np.asarray(batch["obs"], np.float32)
        acts = np.asarray(batch["actions"], np.int64)
        rews = np.asarray(batch["rewards"], np.float32)
        dones = np.asarray(batch["dones"], bool)
        T = obs.shape[0]
        n_inst = int(np.atleast_1d(batch.get("last_value", 0.0)).shape[0])
        if n_inst < 1 or T % n_inst != 0:
            n_inst = 1  # single-stream fallback (hand-built batches)
        for i in range(n_inst):
            o_i, a_i = obs[i::n_inst], acts[i::n_inst]
            r_i, d_i = rews[i::n_inst], dones[i::n_inst]
            for t in range(len(o_i) - 1):  # last per instance: no next-obs
                self._push(o_i[t], a_i[t], r_i[t], bool(d_i[t]), o_i[t + 1])

    def update(self, batch):
        """Ingest the on-policy batch into the replay buffer, then run
        grad_steps TD updates on sampled minibatches. Returns finite stats."""
        self._ingest(batch)
        stats = {"td_loss": 0.0, "q_tot_mean": 0.0,
                 "epsilon": float(self.epsilon), "buffer_size": float(self._buf_n)}
        if self._buf_n < 2:
            return stats  # nothing to learn from yet; stats stay finite

        td_losses, q_tots = [], []
        for _ in range(self.grad_steps):
            idx = self._rng.integers(0, self._buf_n,
                                     size=min(self.batch_size, self._buf_n))
            s = torch.as_tensor(self._buf_obs[idx])
            a = torch.as_tensor(self._buf_act[idx])
            r = torch.as_tensor(self._buf_rew[idx])
            d = torch.as_tensor(self._buf_done[idx], dtype=torch.float32)
            s2 = torch.as_tensor(self._buf_next[idx])

            qs = self._qs(self.q_net, s)                           # (B, n_agents, n_actions)
            chosen = qs.gather(2, a.unsqueeze(-1)).squeeze(-1)     # (B, n_agents)
            q_tot = self.mixer(s, chosen)                          # (B,)

            with torch.no_grad():
                qs2_tgt = self._qs(self.target_q_net, s2)
                if self.double_q:  # argmax from online net, value from target net
                    a2 = self._qs(self.q_net, s2).argmax(dim=-1)
                    next_chosen = qs2_tgt.gather(2, a2.unsqueeze(-1)).squeeze(-1)
                else:              # classic QMIX: max over target net
                    next_chosen = qs2_tgt.max(dim=-1).values
                q_tot_next = self.target_mixer(s2, next_chosen)
                target = r + self.gamma * (1.0 - d) * q_tot_next

            loss = F.mse_loss(q_tot, target)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.q_net.parameters()) + list(self.mixer.parameters()), 1.0)
            self.opt.step()
            self._grad_steps += 1
            if self._grad_steps % self.target_update == 0:
                self._sync_targets()
            td_losses.append(float(loss.item()))
            q_tots.append(float(q_tot.mean().item()))

        stats["td_loss"] = float(np.mean(td_losses))
        stats["q_tot_mean"] = float(np.mean(q_tots))
        return stats
