# python/station_rl/test_train_wm.py
import numpy as np
import torch
from station_rl.layout_encoder import NODE_FEAT_DIM, N_RELATIONS, collate_graphs
from station_rl.world_model import WorldModel
from station_rl.train_wm import train_world_model
from station_rl.validate_wm import stage0_metrics

def _graph(seed, n=7):
    rng = np.random.default_rng(seed)
    ei = np.stack([np.arange(n).repeat(n - 1),
                   np.concatenate([np.arange(n)[np.arange(n) != i]
                                   for i in range(n)])])
    return {"nodes": rng.random((n, NODE_FEAT_DIM), dtype=np.float32),
            "edge_index": ei,
            "edge_type": rng.integers(0, N_RELATIONS, ei.shape[1]),
            "edge_weight": np.ones(ei.shape[1], np.float32), "meta": {}}

def _data():  # 与 Task 4 相同的 batch 格式,固定 seed 保证可复现
    g = torch.Generator().manual_seed(1)
    B, T, NE, NA = 4, 6, 5, 4
    nodes, ei, et, ew, mask = collate_graphs([_graph(s) for s in range(B)])
    return {"scalars": torch.rand(B, T+1, 2, generator=g),
            "entities": torch.rand(B, T+1, NE, 6, generator=g),
            "ent_mask": torch.ones(B, T+1, NE, dtype=torch.bool),
            "actions": torch.randint(0, NA, (B, T), generator=g),
            "rewards": torch.rand(B, T, generator=g), "dones": torch.zeros(B, T),
            "nodes": torch.as_tensor(nodes), "edge_index": torch.as_tensor(ei),
            "edge_type": torch.as_tensor(et), "edge_weight": torch.as_tensor(ew),
            "layout_mask": torch.as_tensor(mask)}

def test_train_world_model_overfits_loss_decreases():
    torch.manual_seed(0)
    wm = WorldModel(n_actions=4)
    hist = train_world_model(wm, _data(), epochs=30, k=4,
                             lambdas={"r":1.0,"v":1.0,"d":0.1,"c":1.0}, lr=1e-3)
    assert hist["loss"][-1] < hist["loss"][0]

def test_stage0_metrics_keys_and_ranges():
    torch.manual_seed(0)
    wm = WorldModel(n_actions=4)
    m = stage0_metrics(wm, _data())
    for key in ("reward_mse", "latent_dim_var_min", "action_sensitivity",
                "action_sensitivity_k"):
        assert key in m
    assert m["reward_mse"] >= 0.0 and m["latent_dim_var_min"] >= 0.0
    assert m["action_sensitivity"] >= 0.0
    assert m["action_sensitivity_k"] >= 0.0
