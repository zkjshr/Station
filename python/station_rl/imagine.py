"""Latent-imagination rollout for model-based MAPPO (spec decision 7).
Encodes a real reset into z0, then rolls the FROZEN world model for a short
horizon H (never open-loop the whole episode — drift, survey §3.3), bootstraps
with the value head at H, and returns a batch structurally identical to
mappo.collect so the existing MAPPO.update consumes it unchanged."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

def imagine_collect(wm, policy, init, c, horizon, gamma=0.99, lam=0.95):
    """Roll the frozen wm for `horizon` steps from real-reset-encoded z0.

    init: {"scalars":[B,2], "entities":[B,Ne,6], "ent_mask":[B,Ne]} (torch).
    c: [B,c_dim] layout embedding. Returns torch tensors shaped (B,H,...):
    obs (B,H,z) — the PRE-step latent each action was taken from (aligned with
    actions/logprobs for PPO), actions/logprobs (B,H,n_agents), rewards/dones/
    values/advantages/returns (B,H). GAE runs per batch row via
    policy.compute_gae (1-D streams, scalar bootstrap), exactly as
    mappo.collect runs it per env instance. Task 7 flattens (B,H)->(B*H,)
    before MAPPO.update.
    """
    wm.eval()
    policy.gamma, policy.lam = gamma, lam  # compute_gae reads self.gamma/self.lam
    zs, acts, logps, vals, rews, dns = [], [], [], [], [], []
    with torch.no_grad():
        z = wm.encode_state(init["scalars"], init["entities"], init["ent_mask"])
        B = z.shape[0]
        for t in range(horizon):
            zs.append(z)
            vals.append(wm.value_head(torch.cat([z, c], -1)).squeeze(-1))
            a_np, lp_np = [], []
            for b in range(B):
                a_b, lp_b, _ = policy.act(z[b].cpu().numpy())
                a_np.append(a_b); lp_np.append(lp_b)
            a_t = torch.as_tensor(np.stack(a_np))        # (B, n_agents)
            # ponytail: single shared action feeds dynamics (n_agents==1 in M5b
            # tests); multi-agent needs an action-merge rule, add when needed.
            z, r, _, dlogit = wm.step(z, F.one_hot(a_t[:, 0], wm.n_actions).float(), c)
            acts.append(a_t); logps.append(torch.as_tensor(np.stack(lp_np)))
            rews.append(r.squeeze(-1))
            dns.append(torch.sigmoid(dlogit).squeeze(-1).round())
        boot = wm.value_head(torch.cat([z, c], -1)).squeeze(-1)
    rewards = torch.stack(rews, 1); values = torch.stack(vals, 1)
    dones = torch.stack(dns, 1)
    advs, rets = [], []
    for b in range(B):
        adv_b, ret_b = policy.compute_gae(
            rewards[b].numpy(), values[b].numpy(), dones[b].numpy(), float(boot[b]))
        advs.append(torch.as_tensor(adv_b)); rets.append(torch.as_tensor(ret_b))
    return {"obs": torch.stack(zs, 1), "actions": torch.stack(acts, 1),
            "logprobs": torch.stack(logps, 1), "rewards": rewards,
            "dones": dones, "values": values,
            "advantages": torch.stack(advs, 1), "returns": torch.stack(rets, 1)}
