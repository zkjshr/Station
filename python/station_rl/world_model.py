"""Layout-conditioned latent-dynamics world model (spec decisions 1/2/4/7/8).
EfficientZero/TD-MPC2 lineage: deterministic GRU dynamics + reward/value/done
heads + stop-grad consistency loss. NO observation decoder — the state is a
low-dim structured vector, so explicit reward/value supervision + consistency
is enough (survey §3). Layout embedding c is injected into dynamics/heads,
never into the state encoder (decision 4).

The original "consistency alone is stable enough" assumption was FALSIFIED by
the P0 probe (plan 2026-08-15 §2, runs/p0_minibatch_probe): with a detached
co-trained target the latent scale is unconstrained, so 30 full-batch steps
collapse toward a constant predictor (action_sensitivity 2.4e-3 -> 7e-5) and
20k minibatch steps run away instead (l_c -> 1e17), lr-independently. Three
structural terms now close both escape hatches:
  - LayerNorm on the latent (encoder output AND every dynamics step) removes
    the scale freedom that both failure modes exploit;
  - a VICReg-style variance hinge keeps each latent dim varying ACROSS the
    batch, which LayerNorm (per-sample) cannot enforce;
  - an inverse-dynamics head must recover a_t from (z_t, z_{t+1}), so an
    action-insensitive latent is no longer a valid optimum.
All three are weighted by `lambdas`, so setting a weight to 0 recovers the old
behaviour for ablation."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from station_rl.state_encoder import StateEncoder
from station_rl.layout_encoder import LayoutEncoder

class WorldModel(nn.Module):
    def __init__(self, n_actions: int, z_dim: int = 64, c_dim: int = 64):
        super().__init__()
        self.n_actions, self.z_dim = n_actions, z_dim
        self.state_encoder = StateEncoder(z_dim=z_dim)
        self.layout_encoder = LayoutEncoder(c_dim=c_dim)
        self.dynamics = nn.GRUCell(z_dim + n_actions + c_dim, z_dim)
        self.z_norm = nn.LayerNorm(z_dim)   # 尺度约束:抗坍缩 + 抗发散
        head_in = z_dim + c_dim
        self.reward_head = nn.Sequential(nn.Linear(head_in, 64), nn.ReLU(), nn.Linear(64, 1))
        self.value_head = nn.Sequential(nn.Linear(head_in, 64), nn.ReLU(), nn.Linear(64, 1))
        self.done_head = nn.Sequential(nn.Linear(head_in, 64), nn.ReLU(), nn.Linear(64, 1))
        # 逆动力学:从 (z_t, z_{t+1}, c) 反推 a_t。动作不敏感的 latent 无法解此任务。
        self.inv_head = nn.Sequential(nn.Linear(2 * z_dim + c_dim, 64), nn.ReLU(),
                                      nn.Linear(64, n_actions))

    def encode_state(self, scalars, entities, ent_mask):
        return self.z_norm(self.state_encoder(scalars, entities, ent_mask))

    def encode_layout(self, nodes, edge_index, edge_type, edge_weight, layout_mask):
        return self.layout_encoder(nodes, edge_index, edge_type, edge_weight,
                                   layout_mask)

    def step(self, z, a_onehot, c):
        z_next = self.z_norm(self.dynamics(torch.cat([z, a_onehot, c], dim=-1), z))
        hc = torch.cat([z_next, c], dim=-1)
        return z_next, self.reward_head(hc), self.value_head(hc), self.done_head(hc)

def _encode_seq(wm, batch):
    """Encode all timesteps' states to z (teacher-forcing targets) and layout to c."""
    B, T1 = batch["scalars"].shape[:2]
    zs = [wm.encode_state(batch["scalars"][:, t], batch["entities"][:, t],
                          batch["ent_mask"][:, t]) for t in range(T1)]
    c = wm.encode_layout(batch["nodes"], batch["edge_index"], batch["edge_type"],
                         batch["edge_weight"], batch["layout_mask"])
    return torch.stack(zs, dim=1), c  # [B,T+1,z], [B,c]

def _return_to_go(rewards, dones, gamma=0.99):
    B, T = rewards.shape
    rtg = torch.zeros_like(rewards)
    running = torch.zeros(B)
    for t in reversed(range(T)):
        running = rewards[:, t] + gamma * running * (1.0 - dones[:, t])
        rtg[:, t] = running
    return rtg

def _variance_hinge(z, eps=1e-4, target=1.0):
    """VICReg 方差项:每维在 batch 上的 std 低于 target 就受罚。LayerNorm 是
    逐样本归一,无法阻止"所有样本输出同一个向量"——这一项才能。"""
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(target - std).mean()

def unroll_loss(wm, batch, k, lambdas):
    zs, c = _encode_seq(wm, batch)            # z_0..z_T targets
    B, T = batch["actions"].shape
    k = min(k, T)
    a1h = F.one_hot(batch["actions"][:, :k], wm.n_actions).float()
    rtg = _return_to_go(batch["rewards"], batch["dones"])
    z = zs[:, 0]
    l_c = l_r = l_v = l_d = l_inv = 0.0
    for t in range(k):
        z_prev = z
        z, r, v, d = wm.step(z, a1h[:, t], c)
        l_c = l_c + F.mse_loss(z, zs[:, t + 1].detach())   # 一致性,stop-grad
        l_r = l_r + F.mse_loss(r.squeeze(-1), batch["rewards"][:, t])
        l_v = l_v + F.mse_loss(v.squeeze(-1), rtg[:, t])
        l_d = l_d + F.binary_cross_entropy_with_logits(d.squeeze(-1), batch["dones"][:, t])
        # 逆动力学用 encoder 的真值对(而非展开出的 z),否则梯度只训 dynamics。
        inv_in = torch.cat([zs[:, t], zs[:, t + 1], c], dim=-1)
        l_inv = l_inv + F.cross_entropy(wm.inv_head(inv_in), batch["actions"][:, t])
    l_c, l_r, l_v, l_d = l_c / k, l_r / k, l_v / k, l_d / k
    l_inv = l_inv / k
    # 方差项作用在 encoder 输出全时刻上(展平 B,T+1)
    l_var = _variance_hinge(zs.reshape(-1, zs.shape[-1]))
    loss = (lambdas["c"] * l_c + lambdas["r"] * l_r +
            lambdas["v"] * l_v + lambdas["d"] * l_d +
            lambdas.get("inv", 0.0) * l_inv + lambdas.get("var", 0.0) * l_var)
    return {"loss": loss, "l_c": l_c, "l_r": l_r, "l_v": l_v, "l_d": l_d,
            "l_inv": l_inv, "l_var": l_var}

def action_sensitivity(wm, z0, c, a_seq_a, a_seq_b):
    """End-latent distance between two action sequences from the same z0.
    Guards action-insensitive collapse (survey §3.1): a usable world model
    must produce diverging trajectories for diverging sign actions."""
    def _roll(a_seq):
        z = z0
        for t in range(a_seq.shape[1]):
            a1h = F.one_hot(a_seq[:, t], wm.n_actions).float()
            z, _, _, _ = wm.step(z, a1h, c)
        return z
    return F.mse_loss(_roll(a_seq_a), _roll(a_seq_b)).item()

def sensitivity_curve(wm, z0, c, a_seq_a, a_seq_b):
    """Per-step latent MSE between two action sequences from the same z0 —
    the divergence trajectory (action_sensitivity is its endpoint). Used to
    verify the B1 window fix: divergence must now be visible WITHIN the
    training unroll window, not just at episode scale."""
    za, zb, out = z0, z0, []
    with torch.no_grad():
        for t in range(a_seq_a.shape[1]):
            za, _, _, _ = wm.step(za, F.one_hot(a_seq_a[:, t], wm.n_actions).float(), c)
            zb, _, _, _ = wm.step(zb, F.one_hot(a_seq_b[:, t], wm.n_actions).float(), c)
            out.append(F.mse_loss(za, zb).item())
    return out
