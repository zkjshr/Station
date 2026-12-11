# python/station_rl/test_collect_data.py
import numpy as np

from station_rl.collect_data import pack_episode


def test_pack_episode_pads_to_T():
    # 3 步 episode,pad 到 T=5:obs[T+1,D]、其余[T]
    obs = [np.full(4, t, np.float32) for t in range(4)]  # T+1 = 4 obs
    ep = {"obs": obs,
          "actions": [0, 1, 2], "rewards": [1.0, 1.0, 1.0], "dones": [0.0, 0.0, 1.0]}
    out = pack_episode(ep, T=5, D=4)
    assert out["obs"].shape == (6, 4)          # T+1
    assert out["actions"].shape == (5, 1)   # (T, A);单 agent 也是二维
    assert out["rewards"].shape == (5,)
    assert out["dones"].shape == (5,)
    assert out["dones"][2] == 1.0              # 真终止保留
    assert out["length"] == 3                  # 有效步数,供 mask


def test_pack_episode_truncates_over_T():
    # 5 步 episode,截断到 T=3:obs[T+1,D]、其余[T],不抛错
    obs = [np.full(4, t, np.float32) for t in range(6)]  # 6 obs
    ep = {"obs": obs,
          "actions": [0, 1, 2, 3, 4],
          "rewards": [1.0] * 5, "dones": [0.0, 0.0, 0.0, 0.0, 1.0]}
    out = pack_episode(ep, T=3, D=4)
    assert out["obs"].shape == (4, 4)          # T+1
    assert out["actions"].shape == (3, 1)
    assert out["rewards"].shape == (3,)
    assert out["dones"].shape == (3,)
    assert out["actions"][:, 0].tolist() == [0, 1, 2]   # 前缀保留
    assert out["length"] == 3


def test_pack_episode_keeps_full_joint_action():
    """F1:多 agent 的联合动作必须整条保留 —— 截成 agent-0 会让转移不是函数。"""
    obs = [np.full(4, t, np.float32) for t in range(4)]
    ep = {"obs": obs,
          "actions": [np.array([0, 1, 2]), np.array([3, 0, 1]), np.array([2, 2, 2])],
          "rewards": [1.0] * 3, "dones": [0.0, 0.0, 1.0]}
    out = pack_episode(ep, T=4, D=4)
    assert out["actions"].shape == (4, 3)
    assert out["actions"][:3].tolist() == [[0, 1, 2], [3, 0, 1], [2, 2, 2]]
    assert out["actions"][3].tolist() == [0, 0, 0]   # pad


def test_all_to_one_policy_is_constant_and_rotates():
    from station_rl.collect_data import AllToOnePolicy
    p0 = AllToOnePolicy(n_agents=8, n_actions=4, seed=0)
    a1, _, _ = p0.act(None)
    a2, _, _ = p0.act(None)
    assert a1.tolist() == [0] * 8 and a2.tolist() == [0] * 8   # 整段不变
    assert AllToOnePolicy(8, 4, seed=5).act(None)[0].tolist() == [1] * 8  # 轮换


# ------------------------------------------------ 副本采集(spec §13.5 第 2a 步)

def test_replica_seeds_vary_env_but_not_policy():
    """副本之间**只**换环境种子,策略种子必须一模一样。

    这是 2a 的全部要害:策略种子一变,开环臂的动作序列就变,「同布局同动作、不同
    人群」的对照组又没了 —— 而没有这个对照组,潜状态的可得空间根本无法测量
    (旧数据上实测只有 0.027,比判据带宽 0.074 还小)。
    """
    from station_rl.collect_data import episode_seeds
    env_seeds, pol_seeds = set(), set()
    for rep in range(6):
        es, ps = episode_seeds(seed=0, e=2, li=1, rep=rep)
        env_seeds.add(es)
        pol_seeds.add(ps)
    assert len(env_seeds) == 6, "环境种子没随副本变 -> 人群实现是同一个"
    assert len(pol_seeds) == 1, "策略种子随副本变了 -> 动作序列会跟着变"


def test_replica_zero_is_bitwise_identical_to_old_formula():
    """rep=0 必须与旧公式逐位相同,否则既有 npz 的种子语义被悄悄改掉。"""
    from station_rl.collect_data import episode_seeds
    for seed in (0, 7):
        for e in range(4):
            for li in range(3):
                es, ps = episode_seeds(seed, e, li, rep=0)
                assert es == seed + 31337 * e + li
                assert ps == seed + e


def test_replica_seeds_do_not_collide_across_e():
    """副本偏移量不能撞上"换 e"的偏移量,否则两个不同 (e, rep) 拿到同一份人群。"""
    from station_rl.collect_data import episode_seeds
    seen = {}
    for e in range(8):
        for li in range(4):
            for rep in range(6):
                es, _ = episode_seeds(0, e, li, rep)
                assert es not in seen, (es, (e, li, rep), seen[es])
                seen[es] = (e, li, rep)


def test_replicas_one_keeps_config_hash_stable():
    """replicas=1 不得进配置哈希 —— 否则既有数据集的缓存键全部失效、重采一遍。"""
    from station_rl.collect_data import collect_config
    base = dict(layout_paths=["/tmp/a.json"], episodes_per=3, seed=0,
                max_pedestrians=1000, policies=("random",))
    assert collect_config(**base) == collect_config(**base, replicas=1)
    assert "replicas" in collect_config(**base, replicas=4)
