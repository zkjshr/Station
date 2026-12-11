import pytest
import torch

from station_rl.person_to_grid import project_people_to_grid
from runs.short_motion_diagnosis_v1.person_to_field_probe import cell_indices


def test_bilinear_projection_preserves_mass_and_backpropagates():
    positions = torch.tensor([[0.75, 0.75]], dtype=torch.float64, requires_grad=True)
    grid = {"nx": 2, "nz": 2, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    result = project_people_to_grid(positions, grid, torch.ones(4, dtype=torch.float64))
    torch.testing.assert_close(result["count"], torch.tensor(
        [0.5625, 0.1875, 0.1875, 0.0625], dtype=torch.float64))
    torch.testing.assert_close(result["density"], result["count"])
    assert result["count"].sum().item() == pytest.approx(1.0)
    loss = (result["density"] * torch.arange(1, 5, dtype=torch.float64)).sum()
    loss.backward()
    assert torch.isfinite(positions.grad).all()
    assert torch.count_nonzero(positions.grad) > 0


def test_hard_projection_supports_weights_and_empty_people():
    grid = {"nx": 2, "nz": 1, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    result = project_people_to_grid(
        torch.tensor([[0.2, 0.2], [1.2, 0.2]]), grid, torch.ones(2),
        method="hard", person_weights=torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(result["count"], torch.tensor([1.0, 0.0]))
    empty = project_people_to_grid(torch.empty(0, 2), grid, torch.ones(2), method="hard")
    torch.testing.assert_close(empty["count"], torch.zeros(2))
    torch.testing.assert_close(empty["density"], torch.zeros(2))


def test_density_matches_observer_area_units():
    grid = {"nx": 1, "nz": 1, "cell": 5.0, "ox": 0.0, "oz": 0.0}
    result = project_people_to_grid(
        torch.tensor([[2.5, 2.5]]), grid, torch.tensor([0.5]))
    assert result["count"].item() == pytest.approx(1.0)
    assert result["density"].item() == pytest.approx(0.08)


def test_invalid_positions_raise():
    grid = {"nx": 1, "nz": 1, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    walkable = torch.ones(1)
    with pytest.raises(ValueError):
        project_people_to_grid(torch.tensor([[float("nan"), 0.5]]), grid, walkable)
    with pytest.raises(ValueError):
        project_people_to_grid(torch.tensor([[1.0, 0.5]]), grid, walkable)
    with pytest.raises(ValueError):
        project_people_to_grid(torch.tensor([[0.5, 0.5]]), grid, walkable, method="unknown")
    with pytest.raises(ValueError):
        project_people_to_grid(
            torch.tensor([[0.5, 0.5]]), grid, walkable,
            person_weights=torch.tensor([-1.0]))


def test_probe_rejects_invalid_current_positions():
    grid = {"nx": 1, "nz": 1, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    with pytest.raises(ValueError, match="outside"):
        cell_indices([{"x": -0.01, "z": 0.5}], grid)
    with pytest.raises(ValueError, match="finite"):
        cell_indices([{"x": float("nan"), "z": 0.5}], grid)


def test_straight_through_forward_is_exactly_hard():
    grid = {"nx": 2, "nz": 2, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    positions = torch.tensor([[0.0, 0.0], [0.9, 0.5], [1.2, 0.2], [1.999, 0.999]])
    weights = torch.tensor([1.0, 0.5, 1.0, 1.0])
    hard = project_people_to_grid(positions, grid, torch.ones(4), method="hard", person_weights=weights)
    actual = project_people_to_grid(
        positions, grid, torch.ones(4), method="straight_through", person_weights=weights)
    torch.testing.assert_close(actual["count"], hard["count"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual["density"], hard["density"], rtol=0.0, atol=0.0)
    assert actual["count"].sum().item() == pytest.approx(3.5)


def test_straight_through_has_local_boundary_gradient():
    positions = torch.tensor([[0.9, 0.5], [0.5, 0.5]], requires_grad=True)
    grid = {"nx": 2, "nz": 1, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    result = project_people_to_grid(
        positions, grid, torch.ones(2), method="straight_through", boundary_width=0.5)
    gradient = torch.autograd.grad(result["density"][0], positions)[0]
    torch.testing.assert_close(gradient, torch.tensor([[-1.0, 0.0], [0.0, 0.0]]))


def test_straight_through_rejects_invalid_width():
    positions = torch.tensor([[0.9, 0.5]])
    grid = {"nx": 2, "nz": 1, "cell": 1.0, "ox": 0.0, "oz": 0.0}
    for width in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            project_people_to_grid(
                positions, grid, torch.ones(1), method="straight_through", boundary_width=width)


def test_straight_through_width_vector_gradients_follow_people():
    positions = torch.tensor([[1.8, 1.0], [2.2, 1.0]], requires_grad=True)
    grid = {"nx": 2, "nz": 1, "cell": 2.0, "ox": 0.0, "oz": 0.0}
    result = project_people_to_grid(
        positions, grid, torch.ones(2), method="straight_through",
        boundary_width=torch.tensor([0.5, 1.0]))
    gradient = torch.autograd.grad(result["count"][0], positions)[0]
    torch.testing.assert_close(gradient, torch.tensor([[-1.0, 0.0], [-0.5, 0.0]]))


def test_straight_through_width_vector_supports_three_people():
    positions = torch.tensor([[1.8, 3.0], [3.8, 3.0], [4.2, 3.0]], requires_grad=True)
    grid = {"nx": 3, "nz": 3, "cell": 2.0, "ox": 0.0, "oz": 0.0}
    result = project_people_to_grid(
        positions, grid, torch.ones(9), method="straight_through",
        boundary_width=torch.tensor([0.5, 1.0, 0.25]))
    gradient = torch.autograd.grad(result["count"][4], positions)[0]
    torch.testing.assert_close(gradient, torch.tensor([[1.0, 0.0], [-0.5, 0.0], [-2.0, 0.0]]))
