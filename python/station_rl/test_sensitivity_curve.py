import torch
from station_rl.world_model import WorldModel, sensitivity_curve

def test_curve_length_and_finite():
    torch.manual_seed(0)
    wm = WorldModel(n_actions=4)
    z0 = torch.rand(3, 64)
    c = torch.rand(3, 64)
    a = torch.zeros(3, 5, dtype=torch.long)
    b = torch.ones(3, 5, dtype=torch.long)
    curve = sensitivity_curve(wm, z0, c, a, b)
    assert len(curve) == 5
    assert all(x >= 0.0 and torch.isfinite(torch.tensor(x)) for x in curve)

def test_identical_sequences_zero_curve():
    torch.manual_seed(0)
    wm = WorldModel(n_actions=4)
    z0, c = torch.rand(2, 64), torch.rand(2, 64)
    a = torch.ones(2, 4, dtype=torch.long)
    assert sensitivity_curve(wm, z0, c, a, a.clone()) == [0.0] * 4
