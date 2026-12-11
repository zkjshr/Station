"""Single-file MAPPO (M5, spec 7.2): centralized critic, decentralized shared
actor (parameter sharing + agent-id one-hot), GAE, PPO clip. CleanRL-style,
self-owned training loop for later innovation grafting (GNN critic / comms /
world-model aux loss). torch CPU.

Shared-reward MAPPO design (station env semantics): every sign agent observes
the SAME global macro vector and receives the SAME scalar reward, with a shared
done flag. Therefore:

- Actor: ONE MLP shared across agents; input = concat(global_obs, agent_id
  one_hot) -> logits over n_exits. Applied per-agent to sample each sign's
  action.
- Critic: centralized MLP V(global_obs) -> scalar.
- Advantage: computed ONCE from the shared scalar reward stream (GAE over a
  single stream), then broadcast to every agent's logprob in the PPO loss.
  This is the standard shared-reward MAPPO reduction.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(sizes, act=nn.Tanh):
    layers = []
    for i in range(len(sizes) - 1):
        layers += [nn.Linear(sizes[i], sizes[i + 1])]
        if i < len(sizes) - 2:
            layers += [act()]
    return nn.Sequential(*layers)


class MAPPO:
    def __init__(self, obs_size, n_agents, n_actions, hidden=128, lr=3e-4,
                 gamma=0.99, gae_lambda=0.95, clip=0.2, ent_coef=0.01,
                 vf_coef=0.5, epochs=4, minibatch=4, seed=0,
                 local_reward_coef=0.0, density_lo=None,
                 dynamic_len=None, static_len=None):
        torch.manual_seed(seed)
        self.n_agents, self.n_actions = n_agents, n_actions
        self.gamma, self.lam, self.clip = gamma, gae_lambda, clip
        self.ent_coef, self.vf_coef = ent_coef, vf_coef
        self.epochs, self.minibatch = epochs, minibatch  # minibatch = # of minibatches
        # Stage 2 信用修复:λ=local_reward_coef>0 开启 per-agent 奖励分解
        # (reward_i = shared − λ·density_i),critic 换 n_agents 头、advantage 按牌应用;
        # λ=0 时与共享信用 MAPPO 逐位一致(单变量对照)。density_lo = obs 密度块起始偏移。
        self.local_reward_coef = float(local_reward_coef)
        self.density_lo = density_lo
        self.per_agent = self.local_reward_coef > 0.0
        # Per-agent actor obs (2026-08-13): 每 agent 输入 [全局动态块 + 自己静态行],
        # 不靠 agent-id 索引 (spec obs-feature-expansion §2)。dynamic_len/static_len
        # 给定则启用拆分;否则回退共享 obs + agent-id one-hot。
        self.dynamic_len = dynamic_len
        self.static_len = static_len
        self.split_actor = dynamic_len is not None and static_len is not None
        actor_in = (dynamic_len + static_len if self.split_actor
                    else obs_size + n_agents)
        self.actor = _mlp([actor_in, hidden, hidden, n_actions])
        self.critic = _mlp([obs_size, hidden, hidden, n_agents if self.per_agent else 1])
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=lr)
        self._eye = torch.eye(n_agents)

    def _actor_in(self, obs_t):  # obs_t: (B, obs_size) -> (B, n_agents, actor_in)
        B = obs_t.shape[0]
        if self.split_actor:
            dyn = obs_t[:, :self.dynamic_len].unsqueeze(1).expand(B, self.n_agents, -1)
            static = obs_t[:, self.dynamic_len:].reshape(B, self.n_agents, self.static_len)
            return torch.cat([dyn, static], dim=-1)
        obs_rep = obs_t.unsqueeze(1).expand(B, self.n_agents, -1)
        ids = self._eye.unsqueeze(0).expand(B, -1, -1)
        return torch.cat([obs_rep, ids], dim=-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):  # obs: (obs_size,) shared -> actions (n_agents,), logprobs, value
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits = self.actor(self._actor_in(o)).squeeze(0)          # (n_agents, n_actions)
        dist = torch.distributions.Categorical(logits=logits)
        # deterministic=True 取 argmax(评估用);默认采样(训练用,行为不变)。
        a = logits.argmax(dim=-1) if deterministic else dist.sample()
        # 标量 value 接口(per_agent 多头时取均值,保持旧调用方不变);GAE 用 value_per_agent。
        v = self.critic(o)                                          # (1, n_agents|1)
        return a.numpy(), dist.log_prob(a).numpy(), float(v.mean().item())

    @torch.no_grad()
    def value_per_agent(self, obs):  # (obs_size,) -> np (n_agents,) per-agent V(仅 per_agent 用)
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return self.critic(o).squeeze(0).numpy()

    def per_agent_rewards(self, shared_rew, next_obs_vec):
        """Stage 2:reward_i = shared_rew − λ·density_i(next_obs)。density_i 在
        density_lo + i 槽(per-sign 局部密度块,牌名排序对齐 possible_agents 下标)。
        返回 np (n_agents,)。"""
        dens = np.asarray(next_obs_vec, dtype=np.float32)[
            self.density_lo: self.density_lo + self.n_agents]
        return float(shared_rew) - self.local_reward_coef * dens

    # ------------------------------------------------------------------ GAE
    def compute_gae(self, rewards, values, dones, last_value):
        """Generalized Advantage Estimation over ONE shared scalar reward stream.

        Backward recursion (CleanRL):
            nextnonterminal_t = 1 - done_t
            nextvalue_t       = values[t+1]            (t < T-1)
                              = last_value             (t = T-1, bootstrap)
            delta_t = r_t + gamma * nextvalue_t * nextnonterminal_t - V(s_t)
            A_t     = delta_t + gamma * lambda * nextnonterminal_t * A_{t+1}

        `dones` reset the recursion at episode boundaries: when done_t is True
        the bootstrap value AND the accumulated next-step advantage are zeroed,
        so no return leaks across episodes. When done_{T-1} is True, last_value
        is masked out (its episode is over). Returns = A + V (the lambda-return
        targets for the centralized critic).

        rewards/values/dones: (T,) arrays; last_value: scalar.
        Returns (adv, ret), both (T,) float32 numpy arrays.
        """
        rewards = np.asarray(rewards, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        dones = np.asarray(dones, dtype=bool)
        T = rewards.shape[0]
        adv = np.zeros(T, dtype=np.float32)
        lastgaelam = 0.0
        for t in reversed(range(T)):
            nextnonterminal = 1.0 - float(dones[t])
            nextvalue = float(last_value) if t == T - 1 else float(values[t + 1])
            delta = rewards[t] + self.gamma * nextvalue * nextnonterminal - values[t]
            lastgaelam = delta + self.gamma * self.lam * nextnonterminal * lastgaelam
            adv[t] = lastgaelam
        ret = adv + values
        return adv, ret

    # ------------------------------------------------------------- PPO update
    def update(self, batch):
        """One PPO update over a flat batch of T transitions.

        batch keys (numpy): obs (T,obs_size), actions (T,n_agents),
        logprobs (T,n_agents), and EITHER precomputed advantages/returns (T,)
        (as produced by collect(), which computes GAE per env instance) OR
        rewards (T,), dones (T,), values (T,), last_value (scalar) for a
        single-stream batch (GAE computed here).

        Shared-reward MAPPO: the shared A_t is broadcast across the n_agents
        dimension — every agent's clipped surrogate uses the same advantage.
        """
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
        # Advantage normalization(guarded:全同 advantage -> 0,不 NaN)。
        # per-agent:adv (T, n_agents) 按各牌流(列)归一;shared:adv (T,) 整体归一。
        if adv.dim() == 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        else:
            adv = (adv - adv.mean(dim=0, keepdim=True)) / (adv.std(dim=0, keepdim=True) + 1e-8)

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

                logits = self.actor(self._actor_in(mb_obs))        # (B, n_agents, n_actions)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(mb_act)                     # (B, n_agents)
                entropy = dist.entropy().mean()

                logratio = new_lp - mb_old_lp
                ratio = logratio.exp()
                # shared:mb_adv (B,) 广播到 (B,n_agents);per-agent:mb_adv 已是 (B,n_agents)
                mb_adv_b = mb_adv.unsqueeze(1).expand_as(ratio) if mb_adv.dim() == 1 else mb_adv
                pg_loss = torch.max(-mb_adv_b * ratio,
                                    -mb_adv_b * ratio.clamp(1 - self.clip, 1 + self.clip)).mean()
                v = self.critic(mb_obs)                          # (B, n_agents|1)
                if self.per_agent:
                    v_loss = F.mse_loss(v, mb_ret)               # mb_ret (B, n_agents)
                else:
                    v_loss = F.mse_loss(v.squeeze(-1), mb_ret)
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


# ------------------------------------------------------------------ rollout
def collect(venv, policy, n_steps, seed=0, max_pedestrians=None):
    """Roll out n_steps env steps on each of venv.n instances; return a flat batch.

    VecEnv does NOT auto-reset, so per-instance reset on done happens here:
    when dones[i] is True we reset ONLY instance i (with a fresh varying seed)
    and continue from its reset obs on the next step. Crash guard: when
    VecEnv reports {"crashed": True} for an instance it has already relaunched
    and reset that Godot process, so the returned obs is a fresh reset obs;
    we keep the transition but with done=True (GAE boundary, zeroed bootstrap)
    and exclude the crashed episode's partial return from ep_returns.

    Buffers are kept (n_steps, n, ...) so GAE runs per instance along the time
    axis (no advantage leakage across instances), then flattened time-major
    (index = t * n + i) into the returned dict.

    Shared-credit mode (policy.per_agent False, λ=0):
      rewards/values/advantages/returns are (T,) single streams; one advantage
      broadcast to all agents.
    Per-agent mode (policy.per_agent True, λ>0):
      rewards/values/advantages/returns are (T, n_agents); reward_i = shared −
      λ·density_i(next_obs) 在每窗 step 后立即用 step 返回的 obs(在 done-reset
      覆盖前)读密度块;每牌独立 GAE,advantage 不再广播。ep_returns 仍记**共享**
      reward 流,保证与 Stage 1 的 mean_ep_return 指标可比。
    """
    n = venv.n
    obs_size = venv.single_obs_size
    agent0 = venv.possible_agents[0]
    n_agents = len(venv.possible_agents)
    per_agent = bool(getattr(policy, "per_agent", False))
    opts = {"max_pedestrians": max_pedestrians} if max_pedestrians else None

    obs = venv.reset(seed=seed, max_pedestrians=max_pedestrians)  # (n, obs_size)

    vshape = (n_steps, n, n_agents) if per_agent else (n_steps, n)
    obs_buf = np.zeros((n_steps, n, obs_size), np.float32)
    act_buf = np.zeros((n_steps, n, n_agents), np.int64)
    lp_buf = np.zeros((n_steps, n, n_agents), np.float32)
    rew_buf = np.zeros(vshape, np.float32)
    done_buf = np.zeros((n_steps, n), bool)
    val_buf = np.zeros(vshape, np.float32)

    ep_returns = []
    ep_ret = np.zeros(n, np.float32)
    reset_count = 0

    for t in range(n_steps):
        actions = np.zeros((n, n_agents), np.int64)
        logprobs = np.zeros((n, n_agents), np.float32)
        values = np.zeros((n, n_agents) if per_agent else (n,), np.float32)
        for i in range(n):
            a, lp, v = policy.act(obs[i])
            actions[i], logprobs[i] = a, lp
            values[i] = policy.value_per_agent(obs[i]) if per_agent else v

        next_obs, rews, dones, infos = venv.step(actions)

        obs_buf[t], act_buf[t], lp_buf[t] = obs, actions, logprobs
        done_buf[t], val_buf[t] = dones, values
        # per-agent reward 必须在 done-reset 覆盖 next_obs 之前,用本窗真实 obs 读密度
        if per_agent:
            for i in range(n):
                rew_buf[t, i] = policy.per_agent_rewards(rews[i], next_obs[i])
        else:
            rew_buf[t] = rews
        ep_ret += rews  # 指标口径:始终是共享 reward 流

        for i in range(n):
            if not dones[i]:
                continue
            crashed = bool(infos[i].get(agent0, {}).get("crashed", False))
            if crashed:
                # VecEnv already relaunched + reset instance i; next_obs[i] is
                # the fresh reset obs. Drop the partial episode return.
                ep_ret[i] = 0.0
            else:
                ep_returns.append(float(ep_ret[i]))
                ep_ret[i] = 0.0
                reset_count += 1
                o, _ = venv.envs[i].reset(seed=seed + 9973 * reset_count + i,
                                          options=opts)
                next_obs[i] = o[agent0]
        obs = next_obs

    # Per-instance bootstrap value of the final obs (masked by dones in GAE).
    last_value = np.zeros((n, n_agents) if per_agent else (n,), np.float32)
    for i in range(n):
        if per_agent:
            last_value[i] = policy.value_per_agent(obs[i])
        else:
            _, _, last_value[i] = policy.act(obs[i])

    # GAE per instance along its own time axis. per_agent: 每牌一条流。
    adv_buf = np.zeros(vshape, np.float32)
    ret_buf = np.zeros(vshape, np.float32)
    for i in range(n):
        if per_agent:
            for j in range(n_agents):
                adv, ret = policy.compute_gae(
                    rew_buf[:, i, j], val_buf[:, i, j], done_buf[:, i],
                    float(last_value[i, j]))
                adv_buf[:, i, j], ret_buf[:, i, j] = adv, ret
        else:
            adv, ret = policy.compute_gae(
                rew_buf[:, i], val_buf[:, i], done_buf[:, i], last_value[i])
            adv_buf[:, i], ret_buf[:, i] = adv, ret

    T = n_steps * n
    tail = (T, n_agents) if per_agent else (T,)
    return {
        "obs": obs_buf.reshape(T, obs_size),
        "actions": act_buf.reshape(T, n_agents),
        "logprobs": lp_buf.reshape(T, n_agents),
        "rewards": rew_buf.reshape(tail),
        "dones": done_buf.reshape(T),
        "values": val_buf.reshape(tail),
        "advantages": adv_buf.reshape(tail),
        "returns": ret_buf.reshape(tail),
        "last_value": last_value,
        "ep_returns": ep_returns,
    }


def load_mappo(path, obs_size, n_agents, n_actions, seed=0,
               dynamic_len=None, static_len=None):
    """Load a MAPPO from a train.py save_checkpoint file
    ({"actor": state_dict, "critic": state_dict}). Explicit ValueError on a
    malformed checkpoint — never a silently half-loaded policy.

    Critic 头数从 ckpt 推断(末层 `4.weight` 的行数 = value 头数):n_agents 头
    说明是 Stage 2 per-agent ckpt → 以 per_agent 架构构造(act 不依赖 density_lo,
    评估只需 argmax,无需 local_reward 配置)。dynamic_len/static_len 必须与训练时
    一致(per-agent actor 拆分),shape 校验由 load_state_dict 兜底。"""
    nets = torch.load(path, weights_only=True)
    if not isinstance(nets, dict) or "actor" not in nets or "critic" not in nets:
        raise ValueError(f"malformed mappo checkpoint (need actor+critic): {path}")
    critic_out = int(nets["critic"]["4.weight"].shape[0])
    per_agent = critic_out == n_agents and n_agents > 1
    pol = MAPPO(obs_size=obs_size, n_agents=n_agents, n_actions=n_actions,
                seed=seed, local_reward_coef=1.0 if per_agent else 0.0,
                dynamic_len=dynamic_len, static_len=static_len)
    pol.actor.load_state_dict(nets["actor"])
    pol.critic.load_state_dict(nets["critic"])
    return pol
