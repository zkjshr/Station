import numpy as np
import pytest
import torch

from station_rl.regional_field_model import (
    RegionalFieldModel, collate_regional_groups, evacuation_survival_fraction,
    density_residual_scale, make_regional_field_model, predict_regional_fields,
    same_state_action_pairs, action_effect_loss,
    conservative_transport, RegionalTransportFieldModel, subset_regional_data,
    regional_field_loss, train_regional_field_model)
from tools.train_regional_field import _evaluate
import tools.train_regional_field as regional_tool


def _group(cells=2, exits=2, signs=1, action=False):
    current = np.zeros((cells, exits + 4), dtype=np.float32)
    current[:, :exits] = 1.0 / exits
    current[:, exits] = 0.2
    current[:, exits + 1] = 0.1
    current[:, -1] = 0.25
    events = 1 if action else 0
    result = {
        "group_current_t": np.zeros(1), "group_horizon": np.ones(1),
        "group_requested_horizon": np.ones(1),
        "group_current_0": current, "group_future_0": current.copy(),
        "group_area_0": np.full(cells, 4.0, dtype=np.float32),
        "group_connect_0": np.zeros((cells, 2), dtype=np.float32),
        "group_exits_0": np.asarray([[float(i), 0.0] for i in range(exits)], dtype=np.float32),
        "group_signs_0": np.zeros((signs, 4), dtype=np.float32),
        "group_observed_sign_targets_0": np.zeros(signs, dtype=int),
        "group_grid_nx": np.asarray([cells]), "group_grid_nz": np.ones(1, dtype=int),
        "group_grid_cell": np.ones(1), "group_grid_ox": np.zeros(1), "group_grid_oz": np.zeros(1),
        "group_exit_count": np.asarray([exits]), "group_sign_count": np.asarray([signs]),
        "group_exit_mask": np.ones((1, exits), dtype=bool),
        "group_sign_mask": np.ones((1, signs), dtype=bool),
        "group_action_mask": np.zeros((1, events), dtype=bool),
        "group_action_sign_index": np.zeros((1, events), dtype=int),
        "group_action_old_target": np.zeros((1, events), dtype=int),
        "group_action_new_target": np.zeros((1, events), dtype=int),
        "group_action_relative_t": np.zeros((1, events)),
    }
    if action:
        result["group_action_mask"][0, 0] = True
        result["group_action_new_target"][0, 0] = 1
    return result


def _two_groups():
    first = _group(cells=2, exits=2, signs=1, action=True)
    second = _group(cells=3, exits=3, signs=2, action=False)
    data = {}
    for source_index, source in enumerate([first, second]):
        for key, value in source.items():
            if key in {"group_exit_mask", "group_sign_mask", "group_action_mask",
                       "group_action_sign_index", "group_action_old_target",
                       "group_action_new_target", "group_action_relative_t"}:
                continue
            if key.endswith("_0"):
                data[key[:-1] + str(source_index)] = value
            elif key in data:
                data[key] = np.concatenate([data[key], value], axis=0)
            else:
                data[key] = value.copy()
    first_mask = first["group_action_mask"]
    second_mask = second["group_action_mask"]
    max_actions = 1
    for key in ["group_action_mask", "group_action_sign_index", "group_action_old_target",
                "group_action_new_target", "group_action_relative_t"]:
        values = []
        for group in [first, second]:
            value = group[key]
            padding = np.zeros((1, max_actions - value.shape[1]), dtype=value.dtype)
            values.append(np.concatenate([value, padding], axis=1))
        data[key] = np.concatenate(values, axis=0)
    data["group_exit_mask"] = np.asarray([[True, True, False], [True, True, True]])
    data["group_sign_mask"] = np.asarray([[True, False], [True, True]])
    return data


def test_variable_group_model_preserves_mass_and_ignores_padding():
    data = _two_groups()
    batch = collate_regional_groups(data, [0, 1], "cpu")
    model = RegionalFieldModel(hidden=8)
    model.eval()
    output = model(batch)
    assert output["density"].shape == (2, 3)
    assert output["destination_logits"].shape == (2, 3, 3)
    assert torch.all(output["alive"] <= output["current_total"])
    assert torch.all(output["alive"] >= 0.0)
    assert torch.all(output["density"][0, 2:] == 0.0)
    assert torch.all(output["density"][1] > 0.0)
    first = predict_regional_fields(model, data, group_mask=np.asarray([True, False]))[0]
    assert np.allclose(first[2:], 0.0)
    assert np.allclose(first[:2, -1], output["density"][0, :2].detach().numpy())


def test_action_and_current_state_change_regional_prediction():
    data = _group(action=True)
    model = RegionalFieldModel(hidden=8)
    with torch.no_grad():
        model.density_head.weight.fill_(1.0)
    baseline = predict_regional_fields(model, data)[0]
    no_action = _group(action=False)
    without_action = predict_regional_fields(model, no_action)[0]
    assert not np.array_equal(baseline, without_action)
    changed = _group(action=True)
    changed["group_current_0"][:, -1] *= 2.0
    changed_prediction = predict_regional_fields(model, changed)[0]
    assert not np.array_equal(baseline, changed_prediction)


def test_rollout_training_enters_train_and_validation_objective():
    base = _group(cells=2, exits=2, signs=1, action=False)
    data = {}
    for group, horizon in enumerate([1.0, 2.0]):
        for key, value in base.items():
            if key.endswith("_0"):
                data[f"{key[:-1]}{group}"] = value.copy()
            elif key in data:
                data[key] = np.concatenate([data[key], value], axis=0)
            else:
                data[key] = value.copy()
    data["group_source"] = np.zeros(2, dtype=int)
    data["group_current_t"] = np.zeros(2)
    data["group_requested_horizon"] = np.asarray([1.0, 2.0])
    data["group_horizon"] = np.asarray([1.0, 2.0])
    data["group_layout_id"] = np.zeros(2, dtype=int)
    data["group_spawn_id"] = np.zeros(2, dtype=int)
    data["group_replica"] = np.zeros(2, dtype=int)
    data["group_arm"] = np.zeros(2, dtype=int)
    data["group_action_effective_t"] = np.zeros((2, 0))
    result = train_regional_field_model(data, data, {
        "epochs": 1, "batch_groups": 2, "hidden": 8, "learning_rate": 0.001,
        "seed": 0, "device": "cpu", "transport": True, "evacuation_link": "cdf",
        "rollout_weight": 0.2, "rollout_horizons": [2.0], "rollout_step": 1.0})
    row = result["history"][0]
    assert row["train_rollout_loss"] >= 0.0
    assert row["val_rollout_loss"] >= 0.0
    assert row["val_loss"] == pytest.approx(
        row["val_field_loss"] + 0.2 * row["val_rollout_loss"])


def test_regional_loss_backpropagates_and_training_restores_best_state():
    data = _two_groups()
    model = RegionalFieldModel(hidden=8)
    batch = collate_regional_groups(data, [0, 1], "cpu")
    output = model(batch)
    losses = regional_field_loss(output, batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert model.trunk[0].weight.grad is not None
    result = train_regional_field_model(data, data, {
        "epochs": 2, "batch_groups": 1, "hidden": 8, "seed": 0, "device": "cpu"})
    assert result["epoch"] == int(np.argmin([row["val_loss"] for row in result["history"]]))
    for key, value in result["model"].state_dict().items():
        assert torch.equal(value, result["state_dict"][key])


def test_regional_loss_uses_assigned_destination_and_unassigned_truth():
    data = _group(cells=1, exits=2, signs=1, action=False)
    data["group_current_0"][:, :2] = np.asarray([[0.75, 0.25]])
    data["group_future_0"] = data["group_current_0"].copy()
    data["group_current_unassigned_0"] = np.asarray([0.5], dtype=np.float32)
    data["group_future_unassigned_0"] = np.asarray([0.5], dtype=np.float32)
    batch = collate_regional_groups(data, [0], "cpu")
    future = batch["future"][0, 0]
    count = future[-1] * batch["area"][0, 0]
    output = {
        "density": batch["current"][0, :, -1].unsqueeze(0),
        "speed": batch["current"][0, :, 2].unsqueeze(0),
        "vx": batch["current"][0, :, 3].unsqueeze(0),
        "vz": batch["current"][0, :, 4].unsqueeze(0),
        "destination_logits": torch.log(batch["current"][..., :2]),
        "unassigned": batch["current_unassigned"],
        "alive": count.sum().unsqueeze(0),
        "current_total": count.sum().unsqueeze(0),
    }
    losses = regional_field_loss(output, batch)
    assert torch.allclose(losses["destination"], torch.tensor(0.0), atol=1e-6)
    assert torch.equal(losses["unassigned"], torch.tensor(0.0))
    assert torch.allclose(losses["loss"], torch.tensor(0.0), atol=1e-6)


def test_perfect_model_and_persistence_share_unassigned_destination_contract():
    data = _group(cells=1, exits=2, signs=1, action=False)
    data["group_current_unassigned_0"] = np.asarray([0.5], dtype=np.float32)
    data["group_future_unassigned_0"] = np.asarray([0.5], dtype=np.float32)
    data["group_event_count"] = np.zeros(1, dtype=int)
    data["group_event_index"] = np.full(1, -1)
    data["group_source"] = np.zeros(1, dtype=int)

    class PerfectModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, batch):
            exits = int(batch["exit_count"][0])
            future = batch["future"]
            density = future[..., exits + 3] * batch["cell_mask"]
            return {"density": density, "speed": future[..., exits],
                    "vx": future[..., exits + 1], "vz": future[..., exits + 2],
                    "destination_logits": torch.log(future[..., :exits].clamp_min(1e-12)),
                    "unassigned": batch["future_unassigned"],
                    "alive": (density * batch["area"] * batch["cell_mask"]).sum(dim=1)}

    result = _evaluate(PerfectModel(), data, "cpu")
    assert result["model"]["overall"]["destination_count_mae"] == pytest.approx(0.0)
    assert result["persistence"]["overall"]["destination_count_mae"] == pytest.approx(0.0)


def test_regional_evaluation_allows_negative_velocity_components():
    data = _group()
    data["group_event_count"] = np.ones(1, dtype=int)
    data["group_event_index"] = np.zeros(1, dtype=int)
    data["group_source"] = np.zeros(1, dtype=int)
    data["group_current_0"][:, 3] = -0.1
    data["group_future_0"][:, 3] = -0.1
    result = _evaluate(RegionalFieldModel(hidden=8), data, "cpu")
    assert result["finite_nonnegative_state"]


def test_regional_model_alive_matches_density_mass_at_zero_raw_total():
    data = _two_groups()
    model = RegionalFieldModel(hidden=8)
    with torch.no_grad():
        model.density_head.bias.fill_(-100.0)
    batch = collate_regional_groups(data, [0, 1], "cpu")
    output = model(batch)
    density_total = (output["density"] * batch["area"] * batch["cell_mask"]).sum(dim=1)
    assert torch.allclose(output["alive"], density_total, atol=1e-5)
    assert torch.allclose(output["predicted_evac"], output["current_total"] - density_total, atol=1e-5)


def test_regional_training_scope_excludes_multi_event_episodes():
    data = _group()
    data["group_event_count"] = np.asarray([0, 1, 3])
    assert regional_tool.regional_training_scope(data).tolist() == [True, True, False]


def test_regional_output_guard_preserves_existing_artifacts(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "metrics.json").write_text("{}")
    with pytest.raises(FileExistsError):
        regional_tool.ensure_new_output(tmp_path)


def test_evacuation_cdf_is_cumulative_and_sigmoid_is_legacy():
    logits = torch.zeros(3)
    horizon = torch.tensor([0.0, 1.0, 2.0])
    cdf = evacuation_survival_fraction(logits, horizon, "cdf")
    expected = torch.exp(-torch.nn.functional.softplus(logits) * horizon)
    assert torch.allclose(cdf, expected)
    assert cdf[0].item() == 1.0
    assert cdf[0] > cdf[1] > cdf[2]
    legacy = evacuation_survival_fraction(logits, horizon, "sigmoid")
    assert torch.allclose(legacy, torch.sigmoid(logits))


def test_regional_factory_preserves_legacy_checkpoint_and_supports_cdf():
    data = _group()
    legacy = RegionalFieldModel(hidden=8)
    restored = make_regional_field_model({"hidden": 8})
    restored.load_state_dict(legacy.state_dict())
    assert np.array_equal(predict_regional_fields(legacy, data)[0],
                          predict_regional_fields(restored, data)[0])
    cdf = make_regional_field_model({"hidden": 8, "evacuation_link": "cdf"})
    assert cdf.evacuation_link == "cdf"
    assert cdf.alive_head.bias.item() == pytest.approx(-4.0)


def test_density_residual_gate_is_continuous_and_default_off():
    horizon = torch.tensor([0.0, 0.5, 1.0, 2.0])
    gate = density_residual_scale(horizon, True)
    expected = 1.0 - torch.exp(-horizon / 1.5)
    assert torch.allclose(gate, expected)
    assert gate[0].item() == 0.0
    assert torch.all(gate[1:] > 0.0) and torch.all(gate < 1.0)
    assert torch.equal(density_residual_scale(horizon, False), torch.ones_like(horizon))
    legacy = make_regional_field_model({"hidden": 8})
    assert not legacy.density_time_gate
    gated = make_regional_field_model({"hidden": 8, "density_time_gate": True})
    assert gated.density_time_gate


def _action_pair_data():
    static = _group(action=False)
    intervention = _group(action=True)
    data = {}
    for index, source in enumerate([static, intervention]):
        for key, value in source.items():
            if key in {"group_action_mask", "group_action_sign_index", "group_action_old_target",
                       "group_action_new_target", "group_action_relative_t"}:
                continue
            if key.endswith("_0"):
                data[key[:-1] + str(index)] = value
            elif key in data:
                data[key] = np.concatenate([data[key], value], axis=0)
            else:
                data[key] = value.copy()
    for key in ["group_action_mask", "group_action_sign_index", "group_action_old_target",
                "group_action_new_target", "group_action_relative_t"]:
        data[key] = np.concatenate([
            np.zeros((1, 1), dtype=static[key].dtype), intervention[key]], axis=0)
    data.update({
        "arm_names": np.asarray(["static", "intervention"]), "group_arm": np.asarray([0, 1]),
        "group_seed": np.zeros(2, dtype=int), "group_family": np.zeros(2, dtype=int),
        "group_layout_id": np.zeros(2, dtype=int), "group_spawn_id": np.zeros(2, dtype=int),
        "group_replica": np.zeros(2, dtype=int), "group_source": np.zeros(2, dtype=int),
        "group_event_count": np.asarray([0, 1]), "group_event_index": np.asarray([-1, 0]),
        "group_split": np.zeros(2, dtype=int),
    })
    return data


def test_same_state_action_effect_loss_backpropagates():
    data = _action_pair_data()
    assert same_state_action_pairs(data) == [(1, 0)]
    model = RegionalFieldModel(hidden=8)
    with torch.no_grad():
        model.density_head.weight.fill_(1.0)
    intervention = collate_regional_groups(data, [1], "cpu")
    static = collate_regional_groups(data, [0], "cpu")
    loss = action_effect_loss(model(intervention), intervention, model(static), static)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert model.action_encoder.weight.grad is not None


def test_conservative_transport_roundoff_does_not_create_negative_donor_count():
    transported = conservative_transport(
        torch.tensor([[3.0, 0.0, 0.0]]),
        torch.tensor([[1.0 / 7.0, 7.0 / 11.0]]),
        torch.tensor([[0, 0]]), torch.tensor([[1, 2]]), 6.0)
    assert torch.allclose(transported, torch.tensor([[0.0, 0.55, 2.45]]))
    assert torch.all(transported >= 0.0)


def test_conservative_transport_limiter_preserves_mass_and_nonnegative_counts():
    count = torch.tensor([[1.0, 0.0]])
    transported = conservative_transport(
        count, torch.tensor([[2.0]]), torch.tensor([[0]]), torch.tensor([[1]]), 1.0)
    assert torch.allclose(transported, torch.tensor([[0.0, 1.0]]))
    assert torch.equal(conservative_transport(
        count, torch.zeros(1, 1), torch.tensor([[0]]), torch.tensor([[1]]), 1.0), count)
    multi = conservative_transport(
        torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[2.0, 2.0]]),
        torch.tensor([[0, 0]]), torch.tensor([[1, 2]]), 1.0)
    assert torch.allclose(multi, torch.tensor([[0.0, 0.5, 0.5]]))
    chain = conservative_transport(
        torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[1.0, 1.0]]),
        torch.tensor([[0, 1]]), torch.tensor([[1, 2]]), 1.0)
    assert torch.allclose(chain, torch.tensor([[0.0, 1.0, 0.0]]))
    for value in [transported, multi, chain]:
        assert torch.all(value >= 0.0)
        assert value.sum().item() == pytest.approx(1.0)


def test_transport_model_zero_flux_is_persistence_before_cdf_and_rejects_future_action():
    data = _two_groups()
    model = RegionalTransportFieldModel(hidden=8, evacuation_link="cdf")
    batch = collate_regional_groups(data, [0, 1], "cpu")
    output = model(batch)
    current_density = batch["current"].gather(
        2, (batch["exit_count"] + 3).view(-1, 1, 1).expand(-1, batch["current"].shape[1], 1)
    ).squeeze(-1)
    assert torch.allclose(output["transported_count"], current_density * batch["area"])
    density_mass = (output["density"] * batch["area"] * batch["cell_mask"]).sum(dim=1)
    assert torch.allclose(output["alive"], density_mass, atol=1e-5)
    assert isinstance(make_regional_field_model({"hidden": 8, "transport": True}), RegionalTransportFieldModel)
    future = _group(action=True)
    future["group_action_relative_t"][0, 0] = 0.25
    future_batch = collate_regional_groups(future, [0], "cpu")
    with pytest.raises(ValueError, match="nonzero future"):
        model(future_batch)


def test_flux_head_has_finite_nonzero_subgradient_at_zero():
    data = _two_groups()
    data["group_connect_0"][:] = 1.0
    data["group_connect_1"][:] = 1.0
    data["group_future_0"][:, -1] *= np.asarray([1.1, 0.9], dtype=np.float32)
    data["group_future_1"][:, -1] *= np.asarray([1.1, 0.95, 0.9], dtype=np.float32)
    model = RegionalTransportFieldModel(hidden=8, evacuation_link="cdf")
    batch = collate_regional_groups(data, [0, 1], "cpu")
    loss = regional_field_loss(model(batch), batch)["loss"]
    loss.backward()
    assert torch.isfinite(model.flux_head.weight.grad).all()
    assert model.flux_head.weight.grad.abs().sum() > 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_subset_reindexes_v2_history_and_exit_state_arrays():
    data = _two_groups()
    data["group_history_state_0"] = np.zeros((2, 2, 6), dtype=np.float32)
    data["group_history_state_1"] = np.ones((2, 3, 7), dtype=np.float32)
    data["group_exit_state_current_0"] = np.zeros((2, 6), dtype=np.float32)
    data["group_exit_state_current_1"] = np.ones((3, 6), dtype=np.float32)
    data["group_exit_state_future_0"] = np.zeros((2, 6), dtype=np.float32)
    data["group_exit_state_future_1"] = np.ones((3, 6), dtype=np.float32)
    subset = subset_regional_data(data, np.asarray([False, True]))
    assert np.all(subset["group_history_state_0"] == 1.0)
    assert np.all(subset["group_exit_state_current_0"] == 1.0)
    assert np.all(subset["group_exit_state_future_0"] == 1.0)
    assert "group_history_state_1" not in subset
    assert "group_exit_state_future_1" not in subset


def _local_action_group(action):
    data = _group(cells=3, exits=2, signs=1, action=action)
    data["group_grid_cell"] = np.asarray([10.0])
    return data


def test_local_action_limits_direct_response_to_readable_cells():
    action = _local_action_group(True)
    without_action = _local_action_group(False)
    model = RegionalFieldModel(hidden=8, local_action=True)
    changed = model(collate_regional_groups(action, [0], "cpu"))["hidden"]
    unchanged = model(collate_regional_groups(without_action, [0], "cpu"))["hidden"]
    assert not torch.equal(changed[0, 0], unchanged[0, 0])
    assert torch.equal(changed[0, 1:], unchanged[0, 1:])
    legacy = RegionalFieldModel(hidden=8)
    legacy.load_state_dict(model.state_dict())
    legacy_changed = legacy(collate_regional_groups(action, [0], "cpu"))["hidden"]
    legacy_unchanged = legacy(collate_regional_groups(without_action, [0], "cpu"))["hidden"]
    assert not torch.equal(legacy_changed[0, 1:], legacy_unchanged[0, 1:])


def test_local_action_supports_multiple_actions_and_zero_readable_signs():
    action = _local_action_group(True)
    for key in ["group_action_mask", "group_action_sign_index", "group_action_old_target",
                "group_action_new_target", "group_action_relative_t"]:
        action[key] = np.concatenate([action[key], action[key]], axis=1)
    action["group_action_new_target"][0, 1] = 0
    without_action = _local_action_group(False)
    model = RegionalFieldModel(hidden=8, local_action=True)
    changed = model(collate_regional_groups(action, [0], "cpu"))["hidden"]
    unchanged = model(collate_regional_groups(without_action, [0], "cpu"))["hidden"]
    assert not torch.equal(changed[0, 0], unchanged[0, 0])
    assert torch.equal(changed[0, 1:], unchanged[0, 1:])
    masked = dict(action)
    masked["group_action_mask"] = np.zeros((1, 2), dtype=bool)
    masked_output = model(collate_regional_groups(masked, [0], "cpu"))["hidden"]
    assert torch.equal(masked_output, unchanged)
    no_sign = _local_action_group(False)
    no_sign["group_signs_0"][0, :2] = 100.0
    other_target = dict(no_sign)
    other_target["group_observed_sign_targets_0"] = np.ones(1, dtype=int)
    first = model(collate_regional_groups(no_sign, [0], "cpu"))["hidden"]
    second = model(collate_regional_groups(other_target, [0], "cpu"))["hidden"]
    assert torch.equal(first, second)


def test_local_destination_response_is_structured_and_readability_limited():
    action = _local_action_group(True)
    without_action = _local_action_group(False)
    model = RegionalFieldModel(
        hidden=8, local_action=True, local_destination_response=True)
    with torch.no_grad():
        model.destination_response_head.weight.zero_()
        model.destination_response_head.bias.fill_(1.0)
    changed = torch.softmax(model(collate_regional_groups(action, [0], "cpu"))["destination_logits"], -1)
    unchanged = torch.softmax(model(collate_regional_groups(without_action, [0], "cpu"))["destination_logits"], -1)
    assert changed[0, 0, 1] > unchanged[0, 0, 1]
    assert changed[0, 0, 0] < unchanged[0, 0, 0]
    assert torch.equal(changed[0, 1:], unchanged[0, 1:])
    legacy = RegionalFieldModel(hidden=8)
    restored = make_regional_field_model({"hidden": 8})
    restored.load_state_dict(legacy.state_dict())
    assert not any("destination_response_head" in key for key in legacy.state_dict())


def test_local_destination_response_handles_multiple_padding_and_noop_actions():
    action = _local_action_group(True)
    for key in ["group_action_mask", "group_action_sign_index", "group_action_old_target",
                "group_action_new_target", "group_action_relative_t"]:
        action[key] = np.concatenate([action[key], action[key]], axis=1)
    action["group_action_old_target"][0, 1] = 1
    action["group_action_new_target"][0, 1] = 0
    without_action = _local_action_group(False)
    model = RegionalFieldModel(
        hidden=8, local_action=True, local_destination_response=True)
    with torch.no_grad():
        model.destination_response_head.weight.zero_()
        model.destination_response_head.bias.fill_(1.0)
    baseline = model(collate_regional_groups(without_action, [0], "cpu"))["destination_logits"]
    opposing = model(collate_regional_groups(action, [0], "cpu"))["destination_logits"]
    assert torch.equal(opposing, baseline)
    padded = dict(action)
    padded["group_action_mask"] = np.asarray([[True, False]])
    padded["group_action_sign_index"][0, 1] = 0
    padded["group_action_new_target"][0, 1] = 1
    padded_output = model(collate_regional_groups(padded, [0], "cpu"))["destination_logits"]
    assert padded_output[0, 0, 1] > baseline[0, 0, 1]
    assert padded_output[0, 0, 0] < baseline[0, 0, 0]
    assert torch.equal(padded_output[0, 1:], baseline[0, 1:])
    noop = _local_action_group(True)
    noop["group_action_new_target"][0, 0] = 0
    noop_output = model(collate_regional_groups(noop, [0], "cpu"))["destination_logits"]
    assert torch.equal(noop_output, baseline)


def test_destination_action_effect_loss_trains_local_response_head():
    from station_rl.regional_field_model import destination_action_effect_loss

    data = _action_pair_data()
    data["group_future_1"][0, :2] = np.asarray([0.0, 1.0])
    data["group_future_1"][1, :2] = np.asarray([0.25, 0.75])
    model = RegionalFieldModel(
        hidden=8, local_action=True, local_destination_response=True)
    intervention = collate_regional_groups(data, [1], "cpu")
    static = collate_regional_groups(data, [0], "cpu")
    loss = destination_action_effect_loss(
        model(intervention), intervention, model(static), static)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    gradient = model.destination_response_head.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0.0


def test_destination_response_preserves_common_parameter_initialization():
    torch.manual_seed(11)
    plain = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True)
    torch.manual_seed(11)
    response = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        local_destination_response=True)
    for key, value in plain.state_dict().items():
        assert torch.equal(response.state_dict()[key], value), key


def test_frozen_destination_response_training_only_changes_response_head():
    from station_rl.regional_field_model import train_frozen_destination_response

    data = _action_pair_data()
    data["group_future_1"][0, :2] = np.asarray([0.0, 1.0])
    data["group_future_1"][1, :2] = np.asarray([0.25, 0.75])
    base = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True)
    saved = {"state_dict": base.state_dict(), "config": {
        "hidden": 8, "evacuation_link": "cdf", "local_action": True,
        "transport": True}}
    result = train_frozen_destination_response(saved, data, data, {
        "epochs": 2, "batch_groups": 1, "seed": 0, "device": "cpu",
        "destination_effect_weight": 1.0})
    for key, value in base.state_dict().items():
        assert torch.equal(result["state_dict"][key], value), key
    assert any(key.startswith("destination_response_head") for key in result["state_dict"])
    assert "val_destination_effect_loss" in result["history"][0]
    original = predict_regional_fields(base, data)
    restored = predict_regional_fields(result["model"], data)
    for group in original:
        assert np.array_equal(original[group][:, -4:], restored[group][:, -4:])


def test_responder_mass_moves_destination_only_near_action_and_short_horizon():
    action = _local_action_group(True)
    torch.manual_seed(7)
    base = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True)
    torch.manual_seed(7)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        local_responder_mass=True)
    with torch.no_grad():
        model.responder_mass_head.weight.zero_()
        model.responder_mass_head.bias.zero_()
    batch = collate_regional_groups(action, [0], "cpu")
    baseline = base(batch)
    output = model(batch)
    exits = int(batch["exit_count"][0])
    area = batch["area"][0, :, None]
    base_destination = torch.softmax(baseline["destination_logits"][0], -1) * baseline["density"][0, :, None] * area
    destination = torch.softmax(output["destination_logits"][0], -1) * output["density"][0, :, None] * area
    assert destination[0, 1] > base_destination[0, 1]
    assert destination[0, 0] < base_destination[0, 0]
    assert destination[1, 1] > base_destination[1, 1]
    assert torch.equal(destination[2:], base_destination[2:])
    assert torch.allclose(destination.sum(-1), base_destination.sum(-1))
    assert torch.equal(output["density"], baseline["density"])
    long_action = dict(action)
    long_action["group_horizon"] = np.asarray([4.0])
    long_action["group_requested_horizon"] = np.asarray([4.0])
    long_batch = collate_regional_groups(long_action, [0], "cpu")
    assert torch.equal(model(long_batch)["destination_logits"], base(long_batch)["destination_logits"])
    mismatched = dict(action)
    mismatched["group_horizon"] = np.asarray([4.0])
    mismatched["group_requested_horizon"] = np.asarray([1.0])
    mismatched_batch = collate_regional_groups(mismatched, [0], "cpu")
    assert torch.equal(model(mismatched_batch)["destination_logits"], base(mismatched_batch)["destination_logits"])
    assert not any("responder_mass_head" in key for key in base.state_dict())


def test_responder_mass_loss_has_gradient_and_rejects_multiple_actions():
    from station_rl.regional_field_model import responder_mass_loss

    data = _local_action_group(True)
    data["group_response_mask"] = np.asarray([True])
    data["group_responder_early_0"] = np.asarray([1.0, 0.0, 0.0])
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        local_responder_mass=True)
    batch = collate_regional_groups(data, [0], "cpu")
    loss = responder_mass_loss(model(batch), batch)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    gradient = model.responder_mass_head.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0.0
    for key in ["group_action_mask", "group_action_sign_index", "group_action_old_target",
                "group_action_new_target", "group_action_relative_t"]:
        data[key] = np.concatenate([data[key], data[key]], axis=1)
    with pytest.raises(ValueError, match="single current action"):
        model(collate_regional_groups(data, [0], "cpu"))


def test_subset_reindexes_responder_labels():
    data = _two_groups()
    data["group_responder_early_0"] = np.zeros(2, dtype=np.float32)
    data["group_responder_early_1"] = np.ones(3, dtype=np.float32)
    subset = subset_regional_data(data, np.asarray([False, True]))
    assert np.array_equal(subset["group_responder_early_0"], np.ones(3))
    assert "group_responder_early_1" not in subset


def test_frozen_responder_training_only_changes_responder_head():
    from station_rl.regional_field_model import train_frozen_responder_mass

    data = _local_action_group(True)
    data["group_response_mask"] = np.asarray([True])
    data["group_responder_eligible_0"] = np.asarray([1.0, 0.0, 0.0])
    data["group_responder_early_0"] = np.asarray([1.0, 0.0, 0.0])
    data["group_responder_late_0"] = np.zeros(3, dtype=np.float32)
    base = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True)
    saved = {"state_dict": base.state_dict(), "config": {
        "hidden": 8, "evacuation_link": "cdf", "local_action": True,
        "transport": True}}
    result = train_frozen_responder_mass(saved, data, data, {
        "epochs": 2, "batch_groups": 1, "seed": 0, "device": "cpu"})
    for key, value in base.state_dict().items():
        assert torch.equal(result["state_dict"][key], value), key
    assert "val_responder_loss" in result["history"][0]
    original = predict_regional_fields(base, data)
    restored = predict_regional_fields(result["model"], data)
    assert np.array_equal(original[0][:, -4:], restored[0][:, -4:])


def test_responder_mass_zero_available_loss_keeps_head_graph():
    from station_rl.regional_field_model import responder_mass_loss

    data = _local_action_group(True)
    data["group_response_mask"] = np.asarray([True])
    data["group_responder_early_0"] = np.zeros(3, dtype=np.float32)
    data["group_current_0"][:, :2] = np.asarray([0.0, 1.0])
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        local_responder_mass=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("responder_mass_head."))
    batch = collate_regional_groups(data, [0], "cpu")
    loss = responder_mass_loss(model(batch), batch)
    assert loss.requires_grad
    loss.backward()
    assert torch.isfinite(model.responder_mass_head.weight.grad).all()


def test_eligible_conditioned_responder_uses_current_eligible_as_cap():
    from station_rl.regional_field_model import eligible_responder_loss

    data = _local_action_group(True)
    data["group_response_mask"] = np.asarray([True])
    data["group_action_eligible_0"] = np.asarray([1.0, 0.0, 0.0])
    data["group_responder_early_0"] = np.asarray([1.0, 0.0, 0.0])
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        eligible_conditioned_responder=True)
    with torch.no_grad():
        model.eligible_responder_head.weight.zero_()
        model.eligible_responder_head.bias.zero_()
    batch = collate_regional_groups(data, [0], "cpu")
    output = model(batch)
    assert torch.equal(output["responder_available"][0, :, 0],
                       torch.tensor([1.0, 0.0, 0.0]))
    assert torch.all(output["responder_count_per_action"] >= 0.0)
    assert torch.all(output["responder_count_per_action"] <= output["responder_available"])
    loss = eligible_responder_loss(output, batch)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert model.eligible_responder_head.weight.grad.abs().sum() > 0.0


def test_subset_reindexes_current_action_eligibility_inputs():
    data = _two_groups()
    data["group_action_eligible_0"] = np.zeros(2, dtype=np.float32)
    data["group_action_eligible_1"] = np.ones(3, dtype=np.float32)
    subset = subset_regional_data(data, np.asarray([False, True]))
    assert np.array_equal(subset["group_action_eligible_0"], np.ones(3))
    assert "group_action_eligible_1" not in subset


def test_eligible_responder_long_horizon_is_batch_composition_invariant():
    data = _two_groups()
    data["group_response_mask"] = np.asarray([True, False])
    data["group_action_eligible_0"] = np.ones(2, dtype=np.float32)
    data["group_action_eligible_1"] = np.zeros(3, dtype=np.float32)
    data["group_responder_early_0"] = np.ones(2, dtype=np.float32)
    data["group_responder_early_1"] = np.zeros(3, dtype=np.float32)
    data["group_horizon"] = np.asarray([1.0, 4.0])
    data["group_requested_horizon"] = np.asarray([1.0, 4.0])
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        eligible_conditioned_responder=True)
    with torch.no_grad():
        model.destination_head.weight.fill_(0.1)
        model.destination_head.bias.fill_(0.2)
        model.eligible_responder_head.weight.zero_()
        model.eligible_responder_head.bias.zero_()
    mixed = model(collate_regional_groups(data, [0, 1], "cpu"))["destination_logits"][1]
    alone = model(collate_regional_groups(data, [1], "cpu"))["destination_logits"][0]
    assert torch.equal(mixed, alone)


def test_deterministic_eligible_responder_uses_all_current_eligible_without_head():
    data = _local_action_group(True)
    data["group_action_eligible_0"] = np.asarray([1.0, 0.0, 0.0])
    torch.manual_seed(5)
    base = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True)
    torch.manual_seed(5)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True)
    output = model(collate_regional_groups(data, [0], "cpu"))
    assert torch.equal(output["responder_available"][0, :, 0],
                       torch.tensor([1.0, 0.0, 0.0]))
    assert torch.equal(output["responder_count_per_action"], output["responder_available"])
    assert not any("responder_head" in key for key in model.state_dict())
    long_data = dict(data)
    long_data["group_horizon"] = np.asarray([4.0])
    long_data["group_requested_horizon"] = np.asarray([4.0])
    long_batch = collate_regional_groups(long_data, [0], "cpu")
    assert torch.equal(model(long_batch)["destination_logits"], base(long_batch)["destination_logits"])
    assert torch.all(model(long_batch)["responder_count_per_action"] == 0.0)


def test_action_invariant_alive_blocks_global_action_leakage():
    action = _group(cells=2, exits=2, signs=1, action=True)
    no_action = _group(cells=2, exits=2, signs=1, action=False)
    torch.manual_seed(23)
    baseline = RegionalTransportFieldModel(hidden=8, evacuation_link="cdf", local_action=True)
    torch.manual_seed(23)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        action_invariant_alive=True)
    for candidate in [baseline, model]:
        with torch.no_grad():
            candidate.alive_head.weight.fill_(0.1)
    action_batch = collate_regional_groups(action, [0], "cpu")
    static_batch = collate_regional_groups(no_action, [0], "cpu")
    assert not torch.equal(baseline(action_batch)["alive"], baseline(static_batch)["alive"])
    action_output = model(action_batch)
    static_output = model(static_batch)
    assert torch.equal(action_output["alive"], static_output["alive"])
    assert torch.equal(action_output["predicted_evac"], static_output["predicted_evac"])
    for batch, output in [(action_batch, action_output), (static_batch, static_output)]:
        mass = (output["density"] * batch["area"] * batch["cell_mask"]).sum()
        assert torch.allclose(mass, output["alive"][0])


def test_transport_exit_sink_replaces_global_scaling_without_new_parameters():
    data = _group(cells=2, exits=2, signs=1, action=False)
    data["group_exit_state_current_0"] = np.asarray([
        [0.0, 0.5, 100.0, 0.0, 0.0, 0.0],
        [10.0, 0.5, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    data["group_exit_state_future_0"] = data["group_exit_state_current_0"].copy()
    torch.manual_seed(19)
    baseline = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", explicit_unassigned=True,
        destination_cohort_transport=True)
    torch.manual_seed(19)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", explicit_unassigned=True,
        destination_cohort_transport=True, exit_sink=True)
    assert set(model.state_dict()) == set(baseline.state_dict())
    batch = collate_regional_groups(data, [0], "cpu")
    assert torch.equal(batch["exit_state_current"][0], torch.from_numpy(
        data["group_exit_state_current_0"]))
    output = model(batch)
    old_output = baseline(batch)
    assert torch.allclose(output["alive"], torch.tensor([1.0]))
    assert torch.allclose(output["predicted_exit_evac"], torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(output["predicted_evac"], torch.tensor([1.0]))
    assert torch.allclose((output["density"] * batch["area"]).sum(), output["alive"][0])
    destination = torch.softmax(output["destination_logits"], dim=-1) * output["density"][..., None] * batch["area"][..., None]
    assert torch.allclose(destination[..., 0], torch.zeros_like(destination[..., 0]))
    assert not torch.equal(output["density"], old_output["density"])

    plain = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", explicit_unassigned=True,
        destination_cohort_transport=True)
    plain.load_state_dict(baseline.state_dict())
    without_exit_data = {key: value for key, value in data.items() if "exit_state" not in key}
    plain_without = plain(collate_regional_groups(without_exit_data, [0], "cpu"))
    plain_with = plain(batch)
    assert torch.equal(plain_without["density"], plain_with["density"])
    assert torch.equal(plain_without["destination_logits"], plain_with["destination_logits"])


def test_exit_capacity_sink_only_removes_matching_cohort_and_conserves_mass():
    from station_rl.regional_field_model import exit_capacity_sink

    destination = torch.tensor([[[4.0, 6.0], [4.0, 6.0], [4.0, 6.0]]], requires_grad=True)
    unassigned = torch.tensor([[2.0, 2.0, 2.0]])
    result, remaining_unassigned, evacuated = exit_capacity_sink(
        destination, unassigned,
        exit_positions=torch.tensor([[[0.0, 0.5], [10.0, 0.5]]]),
        exit_width=torch.tensor([[2.0, 0.0]]),
        centers=torch.tensor([[[0.5, 0.5], [2.5, 0.5], [4.5, 0.5]]]),
        cell_size=torch.tensor([1.0]), horizon=torch.tensor([1.0]),
        cell_mask=torch.ones(1, 3, dtype=torch.bool),
        exit_mask=torch.ones(1, 2, dtype=torch.bool))
    assert torch.allclose(result[0, 0], torch.tensor([2.7, 6.0]))
    assert torch.allclose(result[0, 1], torch.tensor([2.7, 6.0]))
    assert torch.equal(result[0, 2], destination[0, 2])
    assert torch.equal(remaining_unassigned, unassigned)
    assert torch.allclose(evacuated, torch.tensor([[2.6, 0.0]]))
    assert torch.allclose(destination.sum() - result.sum(), evacuated.sum())
    evacuated.sum().backward()
    assert destination.grad is not None and torch.isfinite(destination.grad).all()


def test_exit_capacity_sink_respects_demand_and_closed_exits():
    from station_rl.regional_field_model import exit_capacity_sink

    destination = torch.tensor([[[1.0, 5.0], [3.0, 7.0]]])
    unassigned = torch.tensor([[2.0, 3.0]])
    arguments = dict(
        exit_positions=torch.tensor([[[0.0, 0.5], [10.0, 0.5]]]),
        centers=torch.tensor([[[0.5, 0.5], [1.5, 0.5]]]),
        cell_size=torch.tensor([1.0]), horizon=torch.tensor([10.0]),
        cell_mask=torch.ones(1, 2, dtype=torch.bool),
        exit_mask=torch.ones(1, 2, dtype=torch.bool))
    result, remaining, evacuated = exit_capacity_sink(
        destination, unassigned, exit_width=torch.tensor([[100.0, 0.0]]), **arguments)
    assert torch.equal(result, torch.tensor([[[0.0, 5.0], [0.0, 7.0]]]))
    assert torch.equal(remaining, unassigned)
    assert torch.equal(evacuated, torch.tensor([[4.0, 0.0]]))
    closed, _, closed_evac = exit_capacity_sink(
        destination, unassigned, exit_width=torch.zeros(1, 2), **arguments)
    assert torch.equal(closed, destination)
    assert torch.equal(closed_evac, torch.zeros(1, 2))


def test_short_conservative_fallback_disables_flux_and_velocity_delta_only_at_half_second():
    data = _two_groups()
    data["group_horizon"] = np.asarray([0.5, 1.0])
    data["group_requested_horizon"] = np.asarray([0.5, 1.0])
    data["group_action_eligible_0"] = np.ones(2, dtype=np.float32)
    data["group_action_eligible_1"] = np.zeros(3, dtype=np.float32)
    torch.manual_seed(9)
    base = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True)
    torch.manual_seed(9)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, short_conservative_fallback=True)
    for candidate in [base, model]:
        with torch.no_grad():
            candidate.flux_head.weight.fill_(0.1)
            candidate.flux_head.bias.fill_(0.1)
            candidate.velocity_head.weight.fill_(0.1)
            candidate.velocity_head.bias.fill_(0.1)
    batch = collate_regional_groups(data, [0, 1], "cpu")
    baseline = base(batch)
    output = model(batch)
    current_count = torch.from_numpy(data["group_current_0"][:, -1]) * batch["area"][0, :2]
    assert torch.equal(output["transported_count"][0, :2], current_count)
    assert torch.equal(output["density"][1], baseline["density"][1])
    assert torch.equal(output["destination_logits"][1], baseline["destination_logits"][1])
    assert torch.equal(output["speed"][0], batch["current"][0, :, 2])
    assert torch.equal(output["vx"][0], batch["current"][0, :, 3])
    assert torch.equal(output["vz"][0], batch["current"][0, :, 4])
