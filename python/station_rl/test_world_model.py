import numpy as np, torch
from station_rl.layout_encoder import NODE_FEAT_DIM, N_RELATIONS, collate_graphs
from station_rl.world_model import WorldModel, unroll_loss, action_sensitivity

B, T, NE, NN, Z, C, NA = 3, 6, 5, 7, 64, 64, 4

def _graph(seed):
    rng = np.random.default_rng(seed)
    ei = np.stack([np.arange(NN).repeat(NN - 1),
                   np.concatenate([np.arange(NN)[np.arange(NN) != i]
                                   for i in range(NN)])])
    return {"nodes": rng.random((NN, NODE_FEAT_DIM), dtype=np.float32),
            "edge_index": ei,
            "edge_type": rng.integers(0, N_RELATIONS, ei.shape[1]),
            "edge_weight": np.ones(ei.shape[1], np.float32), "meta": {}}

def _batch():
    g = torch.Generator().manual_seed(0)
    nodes, ei, et, ew, mask = collate_graphs([_graph(s) for s in range(B)])
    return {
        "scalars": torch.rand(B, T + 1, 2, generator=g),
        "entities": torch.rand(B, T + 1, NE, 6, generator=g),
        "ent_mask": torch.ones(B, T + 1, NE, dtype=torch.bool),
        "actions": torch.randint(0, NA, (B, T), generator=g),
        "rewards": torch.rand(B, T, generator=g),
        "dones": torch.zeros(B, T),
        "nodes": torch.as_tensor(nodes), "edge_index": torch.as_tensor(ei),
        "edge_type": torch.as_tensor(et), "edge_weight": torch.as_tensor(ew),
        "layout_mask": torch.as_tensor(mask),
    }

def test_step_shapes():
    wm = WorldModel(n_actions=NA)
    z, c = torch.rand(2, Z), torch.rand(2, C)
    a = torch.nn.functional.one_hot(torch.tensor([0, 3]), NA).float()
    z1, r, v, d = wm.step(z, a, c)
    assert z1.shape == (2, Z) and r.shape == (2, 1) and v.shape == (2, 1) and d.shape == (2, 1)

def test_unroll_loss_scalar_and_finite():
    wm = WorldModel(n_actions=NA)
    out = unroll_loss(wm, _batch(), k=4,
                      lambdas={"r": 1.0, "v": 1.0, "d": 0.1, "c": 1.0})
    for key in ("loss", "l_r", "l_v", "l_d", "l_c"):
        assert torch.is_tensor(out[key]) and torch.isfinite(out[key]).all()
    out["loss"].backward()  # 端到端可反传
    grad = next(wm.parameters()).grad
    assert grad is not None

def test_action_sensitivity_zero_for_identical_actions():
    wm = WorldModel(n_actions=NA)
    z0, c = torch.rand(1, Z), torch.rand(1, C)
    a = torch.randint(0, NA, (1, 5))
    same = action_sensitivity(wm, z0, c, a, a.clone())
    assert same == 0.0
    b = (a + 1) % NA
    diff = action_sensitivity(wm, z0, c, a, b)
    assert diff >= 0.0
