import numpy as np
import torch

from station_rl.gradient_audit import gradient_cosine, loss_gradients, decoupled_evac_backward
from station_rl.conservative_field_model import conservative_loss
from station_rl.spatial_temporal_model import build_spatial_temporal_model


def test_gradient_cosine_handles_direction_and_zero_norm():
    first = [torch.tensor([1.0, 0.0]), torch.tensor([2.0])]
    assert gradient_cosine(first, first) == 1.0
    assert gradient_cosine(first, [-value for value in first]) == -1.0
    assert gradient_cosine(first, [torch.tensor([0.0, 1.0]), torch.tensor([0.0])]) == 0.0
    assert gradient_cosine(first, [torch.zeros(2), torch.zeros(1)]) == 0.0


def test_loss_gradients_returns_one_flat_vector_per_task():
    parameter = torch.nn.Parameter(torch.tensor(2.0))
    losses = {"destination": (3.0 * parameter) ** 2, "velocity": (4.0 * parameter) ** 2}
    gradients = loss_gradients(losses, [parameter])
    assert gradients["destination"].shape == (1,)
    assert gradients["destination"].item() == 36.0
    assert gradients["velocity"].item() == 64.0
    assert gradient_cosine(gradients["destination"], gradients["velocity"]) == 1.0


def test_decoupled_backward_leaves_trunk_unchanged_by_evac_weight():
    torch.manual_seed(3)
    first = build_spatial_temporal_model(51, hidden=8, architecture="exit_conditioned")
    second = build_spatial_temporal_model(51, hidden=8, architecture="exit_conditioned")
    second.load_state_dict(first.state_dict())
    current = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.2, 0.1, 0.1, 0.04]])
    future = current.clone()
    future[:, -1] = 0.08
    future_evac = torch.zeros(1, 4)
    future_evac[0, 0] = 0.01

    def losses(model):
        output = model(torch.zeros(1, 51), current, torch.zeros(1, 8),
                       torch.zeros(1, 2, 10), torch.zeros(1, 16),
                       torch.full((1,), 25.0), torch.zeros(1, dtype=torch.long),
                       torch.zeros(1, 4, 2))
        return conservative_loss(output, current, future, torch.full((1,), 25.0),
                                 torch.zeros(1, dtype=torch.long), torch.zeros(1), future_evac)

    for model, weight in ((first, 1.0), (second, 50.0)):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        decoupled_evac_backward(model, losses(model), optimizer, evac_weight=weight)
    assert torch.equal(first.trunk[0].weight.grad, second.trunk[0].weight.grad)
    assert not torch.equal(first.exit_evac_head.weight.grad, second.exit_evac_head.weight.grad)


def test_decoupled_training_runs_one_full_rollout_epoch():
    from station_rl.test_spatial_temporal import _rollout_training_fixture, _use_four_steps
    from station_rl.spatial_temporal_model import train_spatial_temporal_model
    data, steps = _rollout_training_fixture()
    _use_four_steps(steps)
    result = train_spatial_temporal_model(data, data, {
        "epochs": 1, "hidden": 8, "batch_groups": 2, "seed": 0,
        "rollout_weight": 0.2, "decoupled_evac": True,
        "evac_weight": 50.0, "alive_weight": 1.0,
    }, rollout_steps=steps)
    assert len(result["history"]) == 1
    assert np.isfinite(result["best_val_loss"])


