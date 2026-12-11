import numpy as np, torch
from station_rl.world_model import WorldModel
from station_rl.mappo import MAPPO
from station_rl.imagine import imagine_collect

def test_imagine_collect_batch_shapes():
    NA, Z = 4, 64
    wm = WorldModel(n_actions=NA, z_dim=Z)
    policy = MAPPO(obs_size=Z, n_agents=1, n_actions=NA, seed=0)  # actor 吃 z
    B, NE = 3, 5
    init = {"scalars": torch.rand(B, 2),
            "entities": torch.rand(B, NE, 6),
            "ent_mask": torch.ones(B, NE, dtype=torch.bool)}
    c = torch.rand(B, 64)
    batch = imagine_collect(wm, policy, init, c, horizon=8, gamma=0.99, lam=0.95)
    H = 8
    assert batch["rewards"].shape[1] == H
    assert batch["advantages"].shape == batch["returns"].shape
    assert torch.isfinite(torch.as_tensor(batch["advantages"])).all()
