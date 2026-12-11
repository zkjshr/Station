import numpy as np
import pytest
import torch

from station_rl.conservative_field_data import exit_state_features, exit_evac_delta
from station_rl.conservative_field_model import (
    ConservativeFieldMLP,
    conservation_projection,
    conservative_loss,
    train_conservative_model,
)


def test_exit_delta_uses_cumulative_direction_and_real_people():
    current = [[0, 0, 40, 0.1, 0.2, 0.01], [0, 0, 20, 0.0, 0.1, 0.0]]
    future = [[0, 0, 40, 0.2, 0.25, 0.02], [0, 0, 20, 0.1, 0.15, 0.01]]
    target = exit_evac_delta(current, future, max_pedestrians=500)
    np.testing.assert_allclose(target, [0.05, 0.05])
    features = exit_state_features(current)
    assert features.shape == (8,)
    np.testing.assert_allclose(features[:4], [1.0, 0.1, 0.2, 0.01])


def test_projection_matches_predicted_alive_with_noncontiguous_groups():
    raw = torch.tensor([0.1, 0.1, 0.0])
    current = torch.tensor([1.0, 2.0, 0.0])
    predicted_evac = torch.tensor([[0.02, 0.0, 0.0, 0.0], [0.04, 0.0, 0.0, 0.0]])
    area = torch.tensor([10.0, 10.0, 25.0])
    group = torch.tensor([10, 10, 20])
    density, alive = conservation_projection(raw, current, predicted_evac, area, group)
    np.testing.assert_allclose(alive.numpy(), [20.0, 0.0])
    np.testing.assert_allclose(density.numpy(), [1.0, 1.0, 0.0])
    np.testing.assert_allclose((density * area).sum().item(), 20.0)


def test_projection_clamps_excess_evac_and_zero_raw_density_without_nan():
    raw = torch.tensor([0.0, 0.0])
    current = torch.tensor([0.1, 0.2])
    predicted_evac = torch.tensor([[0.2, 0.0, 0.0, 0.0]])
    density, alive = conservation_projection(
        raw, current, predicted_evac, torch.tensor([10.0, 10.0]), torch.tensor([7, 7]))
    assert alive.item() == 0.0
    assert torch.all(density == 0.0)
    assert torch.isfinite(density).all()


def _small_conservative_data():
    current = np.tile(np.asarray([1, 0, 0, 0, .2, .1, .1, .04], dtype=np.float32), (4, 1))
    return {
        "X": np.random.default_rng(2).normal(size=(4, 51)).astype(np.float32),
        "current": current, "future": current.copy(),
        "exit_features": np.zeros((4, 16), dtype=np.float32),
        "evac_target": np.zeros((4, 4), dtype=np.float32),
        "walkable_area": np.full(4, 25.0, dtype=np.float32),
        "group": np.asarray([10, 10, 20, 20]), "responded": np.zeros(4, dtype=np.float32),
    }


def test_conservative_model_has_evac_head_and_restores_best_state():
    data = _small_conservative_data()
    result = train_conservative_model(data, data, {
        "epochs": 3, "hidden": 8, "batch_groups": 1, "learning_rate": .001, "seed": 0,
    })
    assert result["epoch"] == int(np.argmin([row["val_loss"] for row in result["history"]]))
    for key, value in result["model"].state_dict().items():
        assert torch.equal(value, result["state_dict"][key])
    model = result["model"]
    x = torch.from_numpy(data["X"]).float()
    current = torch.from_numpy(data["current"]).float()
    exit_features = torch.from_numpy(data["exit_features"]).float()
    area = torch.from_numpy(data["walkable_area"]).float()
    group = torch.from_numpy(data["group"]).long()
    with torch.no_grad():
        first = model(x, current, exit_features, area, group)
        x[:, 15] = 1.0
        second = model(x, current, exit_features, area, group)
    assert not torch.allclose(first["predicted_evac"], second["predicted_evac"])
    assert torch.all(second["density"] >= 0.0)


def test_conservative_loss_separates_evac_and_alive_errors():
    data = _small_conservative_data()
    model = ConservativeFieldMLP(51, hidden=8)
    with torch.no_grad():
        output = model(
            torch.from_numpy(data["X"]).float(), torch.from_numpy(data["current"]).float(),
            torch.from_numpy(data["exit_features"]).float(), torch.from_numpy(data["walkable_area"]).float(),
            torch.from_numpy(data["group"]).long())
        losses = conservative_loss(
            output, torch.from_numpy(data["current"]).float(), torch.from_numpy(data["future"]).float(),
            torch.from_numpy(data["walkable_area"]).float(), torch.from_numpy(data["group"]).long(),
            torch.from_numpy(data["responded"]).float(), torch.from_numpy(data["evac_target"]).float())
    assert losses["evac"].item() >= 0.0
    assert losses["alive"].item() >= 0.0
    assert torch.isfinite(losses["loss"])


def test_density_weight_scales_only_density_term():
    data = _small_conservative_data()
    data["future"][:, -1] += 0.1
    model = ConservativeFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-30.0)
        output = model(
            torch.from_numpy(data["X"]).float(), torch.from_numpy(data["current"]).float(),
            torch.from_numpy(data["exit_features"]).float(), torch.from_numpy(data["walkable_area"]).float(),
            torch.from_numpy(data["group"]).long())
        args = (output, torch.from_numpy(data["current"]).float(), torch.from_numpy(data["future"]).float(),
                torch.from_numpy(data["walkable_area"]).float(), torch.from_numpy(data["group"]).long(),
                torch.from_numpy(data["responded"]).float(), torch.from_numpy(data["evac_target"]).float())
        first = conservative_loss(*args, density_weight=1.0)
        weighted = conservative_loss(*args, density_weight=20.0)
    assert weighted["loss"].item() - first["loss"].item() == pytest.approx(19.0 * first["density"].item())


def test_density_change_weight_targets_real_population_change():
    data = _small_conservative_data()
    data["future"][0, -1] += 0.1
    model = ConservativeFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.evac_head.bias.fill_(-30.0)
        output = model(
            torch.from_numpy(data["X"]).float(), torch.from_numpy(data["current"]).float(),
            torch.from_numpy(data["exit_features"]).float(), torch.from_numpy(data["walkable_area"]).float(),
            torch.from_numpy(data["group"]).long())
        args = (output, torch.from_numpy(data["current"]).float(), torch.from_numpy(data["future"]).float(),
                torch.from_numpy(data["walkable_area"]).float(), torch.from_numpy(data["group"]).long(),
                torch.from_numpy(data["responded"]).float(), torch.from_numpy(data["evac_target"]).float())
        first = conservative_loss(*args, density_change_weight=0.0)
        focused = conservative_loss(*args, density_change_weight=10.0)
    assert first["density_change"].item() > 0.0
    assert focused["loss"].item() - first["loss"].item() == pytest.approx(10.0 * first["density_change"].item())


def test_empty_cells_have_zero_velocity_even_with_speed_head_bias():
    data = _small_conservative_data()
    data["current"][:, -1] = 0.0
    data["future"] = data["current"].copy()
    data["current"][:, 4:7] = 0.0
    data["future"][:, 4:7] = 0.0
    model = ConservativeFieldMLP(51, hidden=8)
    with torch.no_grad():
        model.output_head.bias[4] = 1.0
        model.output_head.bias[5] = 0.5
        model.output_head.bias[6] = -0.5
        model.output_head.bias[-1] = -100.0
        output = model(
            torch.from_numpy(data["X"]).float(), torch.from_numpy(data["current"]).float(),
            torch.from_numpy(data["exit_features"]).float(), torch.from_numpy(data["walkable_area"]).float(),
            torch.from_numpy(data["group"]).long())
        losses = conservative_loss(
            output, torch.from_numpy(data["current"]).float(), torch.from_numpy(data["future"]).float(),
            torch.from_numpy(data["walkable_area"]).float(), torch.from_numpy(data["group"]).long(),
            torch.from_numpy(data["responded"]).float(), torch.from_numpy(data["evac_target"]).float())
    assert torch.all(output["speed"] == 0.0)
    assert torch.all(output["vx"] == 0.0)
    assert torch.all(output["vz"] == 0.0)
    assert torch.isfinite(losses["loss"])
