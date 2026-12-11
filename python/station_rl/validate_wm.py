# python/station_rl/validate_wm.py
"""Staged validation protocol (spec §8). Stages 0-1 are offline (unit-testable);
stages 2-4 need Godot and run via the CLI runner. Each stage has a hard
pass-line; do not advance past a failing stage."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from station_rl.mappo import MAPPO
from station_rl.world_model import _encode_seq, _return_to_go, action_sensitivity

DEFAULT_PEDESTRIANS = 1000  # everything anchors at the congested setting


def stage0_metrics(wm, data):
    """表征 + 单步预测:单步 reward 误差、latent 坍缩检验(各维方差最小值)、
    动作敏感性(同 z0 异动作 → 轨迹分叉,防动作不敏感坍缩)。"""
    wm.eval()
    with torch.no_grad():
        zs, c = _encode_seq(wm, data)
        z0, a0 = zs[:, 0], data["actions"][:, 0]
        a1h = F.one_hot(a0, wm.n_actions).float()
        _, r, _, _ = wm.step(z0, a1h, c)
        reward_mse = F.mse_loss(r.squeeze(-1), data["rewards"][:, 0]).item()
        var_per_dim = zs.reshape(-1, zs.shape[-1]).var(dim=0)
        a_other = (a0 + 1) % wm.n_actions
        sens = action_sensitivity(wm, z0, c, a0.unsqueeze(1), a_other.unsqueeze(1))
        K = min(8, data["actions"].shape[1])
        seq_a = a0.unsqueeze(1).expand(-1, K)
        seq_b = a_other.unsqueeze(1).expand(-1, K)
        sens_k = action_sensitivity(wm, z0, c, seq_a, seq_b)
    return {"reward_mse": reward_mse,
            "latent_dim_var_min": float(var_per_dim.min()),
            "action_sensitivity": sens,
            "action_sensitivity_k": sens_k}


def stage1_openloop(wm, data, ks=(5, 10, 20, 50)):
    """多步开环:从 z0 用真实动作序列展开 K 步,报告 latent/reward 误差 vs K,
    定出可靠 horizon H*(误差 < 阈值的最大 K),即 imagination 的 H 上限。"""
    wm.eval()
    out = {}
    with torch.no_grad():
        zs, c = _encode_seq(wm, data)
        T = data["actions"].shape[1]
        for K in ks:
            K = min(K, T)
            z, l_lat, l_r = zs[:, 0], 0.0, 0.0
            for t in range(K):
                a1h = F.one_hot(data["actions"][:, t], wm.n_actions).float()
                z, r, _, _ = wm.step(z, a1h, c)
                l_lat = l_lat + F.mse_loss(z, zs[:, t+1].detach()).item()
                l_r = l_r + F.mse_loss(r.squeeze(-1), data["rewards"][:, t]).item()
            out[K] = {"latent_mse": l_lat / K, "reward_mse": l_r / K}
    return out


def h_star(openloop, reward_thresh=0.05):
    """Largest K whose mean reward error stays under `reward_thresh` — the cap
    on the imagination horizon H (spec §8 stage 1 pass-line: H* >= 5)."""
    good = [int(k) for k, v in openloop.items()
            if v["reward_mse"] <= reward_thresh]
    return max(good) if good else 0


# ---------------------------------------------------------------------------
# Stages 2-4: need a live Godot VecEnv; invoked from the CLI runners.

def stage2_imagination_bias(wm, policy, c, venv, init, n_episodes, horizon,
                            max_pedestrians=DEFAULT_PEDESTRIANS):
    """Same policy, real-env vs imagination return bias (+ policy-ranking
    Spearman when several policies are compared; pass-line > 0.9). With a
    single policy the ranking is undefined -> spearman=None (recorded, not
    faked). `policy` must act on BOTH raw obs (real env) and z (imagination)
    — see train_wm.ZedPolicy."""
    from station_rl.imagine import imagine_collect
    from station_rl.run_proof import evaluate

    real = evaluate(venv, policy, n_episodes, seed=0,
                    max_pedestrians=max_pedestrians)
    real_mean = float(np.mean(real)) if real else float("nan")
    batch = imagine_collect(wm, policy, init, c, horizon)
    # wm rewards are in the loader's scaled units (train_wm.load_wm_batch);
    # wm.reward_scale restores real units for an apples-to-apples bias.
    scale = getattr(wm, "reward_scale", 1.0)
    imag_returns = batch["rewards"].sum(dim=1) * scale  # undiscounted, like evaluate
    imag_mean = float(imag_returns.mean())
    return {"real_return_mean": real_mean,
            "imag_return_mean": imag_mean,
            "abs_bias": abs(imag_mean - real_mean),
            "rel_bias": abs(imag_mean - real_mean) / (abs(real_mean) + 1e-8),
            "n_real_episodes": len(real),
            "spearman": None}  # needs >=2 policies; single-policy smoke -> N/A


def stage3_sample_efficiency(mb_real_steps, mf_real_steps):
    """Model-based vs model-free: real-env-step counts to reach the same
    evacuation efficiency. Reports each arm mean±std plus the MB/MF ratio
    (headline number; < 1 means model-based wins on sample efficiency)."""
    mb = np.asarray(mb_real_steps, dtype=np.float64)
    mf = np.asarray(mf_real_steps, dtype=np.float64)
    ratio = mb / np.maximum(mf, 1)
    return {"mb_steps_mean": float(mb.mean()), "mb_steps_std": float(mb.std()),
            "mf_steps_mean": float(mf.mean()), "mf_steps_std": float(mf.std()),
            "ratio_mean": float(ratio.mean()), "ratio_std": float(ratio.std()),
            "n_seeds": int(len(mb))}


def stage4_layout_generalization(wm, heldout_batches, ks=(5, 10)):
    """Held-out layout generalization: open-loop errors on layouts never seen
    in stage-A training, per layout. (Policy-ranking Spearman across layouts,
    pass-line > 0.8, needs per-policy scores — recorded as None until the
    multi-policy eval exists.)"""
    out = {}
    for name, batch in heldout_batches.items():
        m0 = stage0_metrics(wm, batch)
        ol = stage1_openloop(wm, batch, ks=ks)
        out[name] = {"reward_mse_1step": m0["reward_mse"],
                     "openloop": {str(k): v for k, v in ol.items()},
                     "spearman": None}
    return out


def _ranks(xs):
    """Average ranks for ties, 1-based."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _spearman(x, y):
    """Spearman rank correlation (hand-rolled: no scipy). None if < 2 points."""
    if len(x) < 2:
        return None
    rx, ry = _ranks(list(x)), _ranks(list(y))
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None  # 常数序列无排名可谈,诚实记 None
    return float(cov / (vx * vy) ** 0.5)


def _rank_spearman(per_policy):
    """Pure ranking core: per_policy[name] = {"real": float, "imag": float}.
    Separated from env work so it is unit-testable offline."""
    names = sorted(per_policy)
    reals = [per_policy[n]["real"] for n in names]
    imags = [per_policy[n]["imag"] for n in names]
    return {"spearman": _spearman(reals, imags),
            "policies": names,
            "per_policy": {n: dict(per_policy[n]) for n in names}}


def prefix_returns(venv, policy, n_episodes, horizon, max_pedestrians,
                   seed=0):
    """Real-env PREFIX-H returns: reset, run exactly `horizon` steps, sum raw
    rewards (undiscounted — same basis as imag H-step sums), then reset for
    the next episode. Matched-horizon counterpart of imag H-step returns."""
    import numpy as _np
    agent0 = venv.possible_agents[0]
    n_agents = len(venv.possible_agents)
    out = []
    for e in range(n_episodes):
        obs, _ = venv.envs[0].reset(seed=seed + e,
                                    options={"max_pedestrians": max_pedestrians})
        o = obs[agent0]
        total = 0.0
        for _ in range(horizon):
            a, _, _ = policy.act(o)
            joint = _np.zeros((venv.n, n_agents), _np.int64); joint[0] = a
            nobs, rews, dones, _ = venv.step(joint)
            total += float(rews[0]); o = nobs[0]
            if bool(dones[0]):
                break
        out.append(total)
    return out


def stage2_matched_bias(wm, policy, c, venv, init, n_episodes, horizon,
                        max_pedestrians=DEFAULT_PEDESTRIANS):
    """MATCHED-horizon bias: real prefix-H returns vs imagination H-step
    returns (both undiscounted, both H steps). Replaces the uninterpretable
    full-episode-vs-H-step comparison (M5b follow-up)."""
    from station_rl.imagine import imagine_collect
    real = prefix_returns(venv, policy, n_episodes, horizon, max_pedestrians)
    real_mean = float(np.mean(real)) if real else float("nan")
    batch = imagine_collect(wm, policy, init, c, horizon)
    scale = getattr(wm, "reward_scale", 1.0)
    imag_mean = float((batch["rewards"].sum(dim=1) * scale).mean())
    return {"horizon": horizon,
            "real_prefix_h_mean": real_mean,
            "imag_h_mean": imag_mean,
            "abs_bias": abs(imag_mean - real_mean),
            "rel_bias": abs(imag_mean - real_mean) / (abs(real_mean) + 1e-8),
            "n_real_episodes": len(real)}


class _GaeAdapter:
    """imagine_collect requires policy.gamma/lam (set by it) and
    policy.compute_gae. GAE is network-free (reads only gamma/lam), so
    non-MAPPO ranking policies (random/probe) borrow MAPPO.compute_gae
    unbound while act() delegates."""
    def __init__(self, pol):
        self._pol = pol

    def act(self, obs):
        return self._pol.act(obs)

    compute_gae = MAPPO.compute_gae


def stage2_ranking(wm, policies, c, venv, init, n_episodes, horizon,
                   max_pedestrians=DEFAULT_PEDESTRIANS):
    """Policy-ranking Spearman on the matched-H basis (pass-line > 0.9).
    Every policy must act on BOTH raw obs (real env) and z (imagination);
    rule is excluded by design (raw-obs only). < 2 policies -> None."""
    from station_rl.imagine import imagine_collect
    scale = getattr(wm, "reward_scale", 1.0)
    per = {}
    for name, pol in sorted(policies.items()):
        real = prefix_returns(venv, pol, n_episodes, horizon, max_pedestrians)
        # imagine_collect needs gamma/lam + compute_gae; non-MAPPO policies
        # (random/probe) borrow them via the adapter (GAE is network-free).
        pol_imag = pol if hasattr(pol, "compute_gae") else _GaeAdapter(pol)
        batch = imagine_collect(wm, pol_imag, init, c, horizon)
        per[name] = {"real": float(np.mean(real)) if real else float("nan"),
                     "imag": float((batch["rewards"].sum(dim=1) * scale).mean())}
    out = _rank_spearman(per)
    out["horizon"] = horizon
    return out

def divergence_record(wm, data, k):
    """Dual-trajectory divergence artifact for the B1 acceptance: hold action
    a0 vs a0+1 for k macro steps from the same z0, record the curve."""
    from station_rl.world_model import sensitivity_curve
    wm.eval()
    with torch.no_grad():
        zs, c = _encode_seq(wm, data)
        z0, a0 = zs[:, 0], data["actions"][:, 0]
        a_other = (a0 + 1) % wm.n_actions
        K = min(k, data["actions"].shape[1])
        seq_a = a0.unsqueeze(1).expand(-1, K)
        seq_b = a_other.unsqueeze(1).expand(-1, K)
        curve = sensitivity_curve(wm, z0, c, seq_a, seq_b)
    return {"macro_steps": K, "curve": curve, "end": curve[-1]}
