import numpy as np
import pytest
import torch

from station_rl.regional_field_model import joint_eligible_transfer


def test_joint_eligible_transfer_limits_shared_old_exit_and_conserves_mass():
    base = torch.tensor([[[4.0, 0.0, 0.0]]])
    responders = torch.tensor([[[2.0, 3.0]]])
    old = torch.tensor([[0, 0]])
    new = torch.tensor([[1, 2]])
    adjusted, applied = joint_eligible_transfer(base, responders, old, new)
    assert torch.allclose(applied, torch.tensor([[[1.6, 2.4]]]))
    assert torch.allclose(adjusted, torch.tensor([[[0.0, 1.6, 2.4]]]))
    assert torch.all(adjusted >= 0.0)
    assert torch.allclose(adjusted.sum(-1), base.sum(-1))


def test_joint_eligible_transfer_merges_same_new_exit_and_resolves_opposites():
    base = torch.tensor([[[4.0, 0.0]]])
    responders = torch.tensor([[[2.0, 3.0]]])
    adjusted, _ = joint_eligible_transfer(base, responders, torch.tensor([[0, 0]]), torch.tensor([[1, 1]]))
    assert torch.allclose(adjusted, torch.tensor([[[0.0, 4.0]]]))
    base = torch.tensor([[[2.0, 1.0]]])
    adjusted, _ = joint_eligible_transfer(base, torch.tensor([[[1.0, 1.0]]]), torch.tensor([[0, 1]]), torch.tensor([[1, 0]]))
    assert torch.allclose(adjusted, torch.tensor([[[2.0, 1.0]]]))


def test_joint_eligible_transfer_zero_response_is_exact_identity():
    base = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 4.0, 0.0]]])
    responders = torch.zeros(1, 2, 0)
    adjusted, applied = joint_eligible_transfer(base, responders, torch.zeros(1, 0), torch.zeros(1, 0))
    assert torch.equal(adjusted, base)
    assert torch.equal(applied, responders)


def test_deterministic_multi_action_forward_preserves_destination_mass():
    from station_rl.test_regional_field_model import _group
    from station_rl.regional_field_model import RegionalTransportFieldModel, collate_regional_groups

    data = _group(cells=1, exits=3, signs=2, action=True)
    for key in ["group_action_mask", "group_action_sign_index", "group_action_old_target",
                "group_action_new_target", "group_action_relative_t"]:
        data[key] = np.concatenate([data[key], data[key]], axis=1)
    data["group_action_new_target"][0, 1] = 2
    data["group_action_eligible_set_0"] = np.asarray([[2.0, 3.0]], dtype=np.float32)
    torch.manual_seed(4)
    baseline_model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True)
    torch.manual_seed(4)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True)
    batch = collate_regional_groups(data, [0], "cpu")
    baseline = baseline_model(batch)
    output = model(batch)
    base_count = (torch.softmax(baseline["destination_logits"], -1)
                  * baseline["density"].unsqueeze(-1) * batch["area"].unsqueeze(-1))
    count = (torch.softmax(output["destination_logits"], -1)
             * output["density"].unsqueeze(-1) * batch["area"].unsqueeze(-1))
    assert torch.all(count >= 0.0)
    assert torch.allclose(count.sum(-1), base_count.sum(-1))
    assert count[0, 0, 1] > base_count[0, 0, 1]
    assert count[0, 0, 2] > base_count[0, 0, 2]


def test_multi_event_scope_is_opt_in():
    from tools.train_regional_field import regional_training_scope

    data = {"group_event_count": np.asarray([0, 1, 3])}
    assert regional_training_scope(data).tolist() == [True, True, False]
    assert regional_training_scope(data, allow_multi_event=True).tolist() == [True, True, True]


def test_training_accepts_initialize_from_checkpoint():
    from station_rl.regional_field_model import RegionalTransportFieldModel, train_regional_field_model
    from station_rl.test_regional_field_model import _two_groups

    data = _two_groups()
    initial = RegionalTransportFieldModel(hidden=8, evacuation_link="cdf", local_action=True)
    result = train_regional_field_model(data, data, {
        "epochs": 1, "batch_groups": 1, "hidden": 8, "learning_rate": 0.0,
        "seed": 0, "device": "cpu"}, initial_model=initial)
    for key, value in initial.state_dict().items():
        assert torch.equal(result["state_dict"][key], value), key


def test_source_transfer_accepts_other_exit_and_unassigned_without_donor_theft():
    from station_rl.regional_field_model import joint_source_eligible_transfer

    base = torch.tensor([[[2.0, 3.0, 0.0]]])
    base_unassigned = torch.tensor([[1.0]])
    responders = torch.tensor([[[[0.0, 2.0, 0.0]]]])
    unassigned = torch.tensor([[[1.0]]])
    adjusted, remaining, applied, applied_unassigned = joint_source_eligible_transfer(
        base, base_unassigned, responders, unassigned, torch.tensor([[2]]))
    assert torch.allclose(applied, responders)
    assert torch.equal(applied_unassigned, unassigned)
    assert torch.allclose(adjusted, torch.tensor([[[2.0, 1.0, 3.0]]]))
    assert torch.equal(remaining, torch.zeros_like(base_unassigned))
    assert torch.allclose(adjusted.sum(-1) + remaining, base.sum(-1) + base_unassigned)


def test_source_transfer_caps_shared_sources_and_zero_actions_are_identity():
    from station_rl.regional_field_model import joint_source_eligible_transfer

    base = torch.tensor([[[4.0, 0.0, 0.0]]])
    responders = torch.tensor([[[[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]])
    adjusted, remaining, applied, _ = joint_source_eligible_transfer(
        base, torch.zeros(1, 1), responders, torch.zeros(1, 1, 2), torch.tensor([[1, 2]]))
    assert torch.allclose(applied, torch.tensor([[[[1.6, 0.0, 0.0], [2.4, 0.0, 0.0]]]]))
    assert torch.allclose(adjusted, torch.tensor([[[0.0, 1.6, 2.4]]]))
    assert torch.equal(remaining, torch.zeros_like(remaining))
    empty = torch.zeros(1, 2, 0, 3)
    same, same_unassigned, applied, applied_unassigned = joint_source_eligible_transfer(
        torch.ones(1, 2, 3), torch.zeros(1, 2), empty, torch.zeros(1, 2, 0), torch.zeros(1, 0, dtype=torch.long))
    assert torch.equal(same, torch.ones(1, 2, 3))
    assert torch.equal(same_unassigned, torch.zeros(1, 2))
    assert torch.equal(applied, empty)
    assert torch.equal(applied_unassigned, torch.zeros(1, 2, 0))


def test_source_transfer_ignores_negative_padding_targets():
    from station_rl.regional_field_model import joint_source_eligible_transfer

    base = torch.tensor([[[2.0, 0.0]]])
    responders = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
    adjusted, remaining, applied, _ = joint_source_eligible_transfer(
        base, torch.zeros(1, 1), responders, torch.zeros(1, 1, 2), torch.tensor([[1, -1]]))
    assert torch.allclose(adjusted, torch.tensor([[[1.0, 1.0]]]))
    assert torch.equal(remaining, torch.zeros_like(remaining))
    assert torch.equal(applied[0, 0, 1], torch.zeros(2))


def test_source_model_transfers_other_exit_and_unassigned_at_long_horizon():
    from station_rl.test_regional_field_model import _group
    from station_rl.regional_field_model import RegionalTransportFieldModel, collate_regional_groups

    data = _group(cells=1, exits=3, signs=1, action=True)
    data["group_action_old_target"][0, 0] = 0
    data["group_action_new_target"][0, 0] = 2
    data["group_current_0"][:, -1] = 1.0
    data["group_future_0"][:, -1] = 1.0
    data["group_horizon"] = np.asarray([4.0])
    data["group_requested_horizon"] = np.asarray([4.0])
    data["group_current_unassigned_0"] = np.asarray([0.25], dtype=np.float32)
    data["group_future_unassigned_0"] = np.asarray([0.25], dtype=np.float32)
    data["group_action_eligible_source_0"] = np.asarray([[[0.0, 1.0, 0.0]]], dtype=np.float32)
    data["group_action_eligible_unassigned_0"] = np.asarray([[1.0]], dtype=np.float32)
    torch.manual_seed(4)
    baseline_model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True, explicit_unassigned=True)
    torch.manual_seed(4)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, explicit_unassigned=True)
    with torch.no_grad():
        baseline_model.alive_head.bias.fill_(-20.0)
        model.alive_head.bias.fill_(-20.0)
    batch = collate_regional_groups(data, [0], "cpu")
    baseline = baseline_model(batch)
    output = model(batch)
    base_count = (torch.softmax(baseline["destination_logits"], -1)
                  * (1.0 - baseline["unassigned"]).unsqueeze(-1)
                  * baseline["density"].unsqueeze(-1) * batch["area"].unsqueeze(-1))
    count = (torch.softmax(output["destination_logits"], -1)
             * (1.0 - output["unassigned"]).unsqueeze(-1)
             * output["density"].unsqueeze(-1) * batch["area"].unsqueeze(-1))
    assert torch.allclose(count[0, 0, 2] - base_count[0, 0, 2], torch.tensor(2.0))
    assert torch.allclose(count.sum(-1) + output["unassigned"] * output["density"] * batch["area"],
                          base_count.sum(-1) + baseline["unassigned"] * baseline["density"] * batch["area"])
    assert output["unassigned"][0, 0] < baseline["unassigned"][0, 0]
    assert not any("unassigned_head" in key for key in RegionalTransportFieldModel(hidden=8).state_dict())


def test_pre_transport_response_changes_flux_while_post_response_cannot():
    from station_rl.test_regional_field_model import _group
    from station_rl.regional_field_model import RegionalTransportFieldModel, collate_regional_groups

    data = _group(cells=2, exits=3, signs=1, action=True)
    data["group_action_old_target"][0, 0] = 0
    data["group_action_new_target"][0, 0] = 2
    data["group_connect_0"][0, 0] = 1.0
    data["group_current_unassigned_0"] = np.zeros(2, dtype=np.float32)
    data["group_future_unassigned_0"] = np.zeros(2, dtype=np.float32)
    data["group_action_eligible_unassigned_0"] = np.zeros((2, 1), dtype=np.float32)
    data["group_action_eligible_set_0"] = np.asarray([[1.0], [0.0]], dtype=np.float32)
    variants = []
    for source in [0, 1]:
        variant = dict(data)
        eligible = np.zeros((2, 1, 3), dtype=np.float32)
        eligible[0, 0, source] = 1.0
        variant["group_action_eligible_source_0"] = eligible
        variants.append(collate_regional_groups(variant, [0], "cpu"))
    torch.manual_seed(12)
    post = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, explicit_unassigned=True)
    torch.manual_seed(12)
    pre = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, explicit_unassigned=True,
        response_before_transport=True)
    for model in [post, pre]:
        with torch.no_grad():
            model.flux_head.weight.fill_(0.1)
            model.flux_head.bias.fill_(0.1)
    post_outputs = [post(batch) for batch in variants]
    pre_outputs = [pre(batch) for batch in variants]
    assert torch.equal(post_outputs[0]["density"], post_outputs[1]["density"])
    assert (pre_outputs[0]["transported_count"] - pre_outputs[1]["transported_count"]).abs().max() > 1e-7


def test_pre_transport_response_is_applied_once_with_unassigned_conservation():
    from station_rl.test_regional_field_model import _group
    from station_rl.regional_field_model import RegionalTransportFieldModel, collate_regional_groups

    data = _group(cells=1, exits=3, signs=1, action=True)
    data["group_action_old_target"][0, 0] = 0
    data["group_action_new_target"][0, 0] = 1
    data["group_current_0"][:, -1] = 1.0
    data["group_future_0"][:, -1] = 1.0
    data["group_current_0"][:, :3] = np.asarray([[1.0, 0.0, 0.0]])
    data["group_current_unassigned_0"] = np.asarray([0.25], dtype=np.float32)
    data["group_future_unassigned_0"] = np.asarray([0.25], dtype=np.float32)
    data["group_action_eligible_source_0"] = np.asarray([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    data["group_action_eligible_unassigned_0"] = np.asarray([[1.0]], dtype=np.float32)
    data["group_action_eligible_set_0"] = np.asarray([[2.0]], dtype=np.float32)
    torch.manual_seed(5)
    baseline = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        explicit_unassigned=True, response_before_transport=True)
    torch.manual_seed(5)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, explicit_unassigned=True,
        response_before_transport=True)
    with torch.no_grad():
        baseline.alive_head.bias.fill_(-20.0)
        model.alive_head.bias.fill_(-20.0)
    batch = collate_regional_groups(data, [0], "cpu")
    base = baseline(batch)
    output = model(batch)
    base_destination = (torch.softmax(base["destination_logits"], -1)
                        * (1.0 - base["unassigned"]).unsqueeze(-1)
                        * base["density"].unsqueeze(-1) * batch["area"].unsqueeze(-1))
    destination = (torch.softmax(output["destination_logits"], -1)
                   * (1.0 - output["unassigned"]).unsqueeze(-1)
                   * output["density"].unsqueeze(-1) * batch["area"].unsqueeze(-1))
    assert torch.allclose(destination[0, 0, 1] - base_destination[0, 0, 1], torch.tensor(2.0), atol=1e-5)
    assert torch.allclose(output["unassigned"], torch.zeros_like(output["unassigned"]), atol=1e-6)
    assert torch.allclose(destination.sum(-1) + output["unassigned"] * output["density"] * batch["area"],
                          base_destination.sum(-1) + base["unassigned"] * base["density"] * batch["area"],
                          atol=1e-5)


def test_mixed_legacy_and_source_schema_batch_is_rejected():
    from station_rl.test_regional_field_model import _two_groups
    from station_rl.regional_field_model import RegionalTransportFieldModel, collate_regional_groups

    data = _two_groups()
    data["group_current_unassigned_1"] = np.zeros(3, dtype=np.float32)
    data["group_future_unassigned_1"] = np.zeros(3, dtype=np.float32)
    data["group_action_eligible_source_1"] = np.zeros((3, 1, 3), dtype=np.float32)
    data["group_action_eligible_unassigned_1"] = np.zeros((3, 1), dtype=np.float32)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, explicit_unassigned=True,
        response_before_transport=True)
    with pytest.raises(ValueError, match="mixed legacy and source-eligible"):
        model(collate_regional_groups(data, [0, 1], "cpu"))


def test_regional_rollout_feeds_back_predicted_state_and_time():
    from station_rl.regional_field_model import rollout_regional_fields
    from station_rl.test_regional_field_model import _group

    data = _group(cells=1, exits=2, signs=1, action=False)
    data["group_current_0"][:, -1] = 1.0
    data["group_horizon"] = np.asarray([2.0])
    data["group_requested_horizon"] = np.asarray([2.0])

    class HalfModel:
        def __init__(self):
            self.times = []

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, batch):
            self.times.append(float(batch["current_t"][0]))
            exits = int(batch["exit_count"][0])
            density = batch["current"][..., -1] * 0.5 * batch["cell_mask"]
            return {"density": density, "speed": batch["current"][..., exits],
                    "vx": batch["current"][..., exits + 1], "vz": batch["current"][..., exits + 2],
                    "destination_logits": batch["current"][..., :exits],
                    "unassigned": batch["current_unassigned"],
                    "alive": (density * batch["area"] * batch["cell_mask"]).sum(dim=1)}

    model = HalfModel()
    prediction = rollout_regional_fields(model, data, step=1.0)[0]
    assert model.times == [0.0, 1.0]
    assert prediction[0, -1] == pytest.approx(0.25)


def test_regional_rollout_updates_sign_and_applies_action_only_once():
    from station_rl.regional_field_model import (
        rollout_regional_fields, RegionalTransportFieldModel)
    from station_rl.test_regional_field_model import _group

    data = _group(cells=1, exits=3, signs=1, action=True)
    data["group_action_old_target"][0, 0] = 0
    data["group_action_new_target"][0, 0] = 1
    data["group_current_0"][:, -1] = 1.0
    data["group_current_0"][:, :3] = np.asarray([[1.0, 0.0, 0.0]])
    data["group_horizon"] = np.asarray([2.0])
    data["group_requested_horizon"] = np.asarray([2.0])
    data["group_current_unassigned_0"] = np.zeros(1, dtype=np.float32)
    data["group_future_unassigned_0"] = np.zeros(1, dtype=np.float32)
    data["group_action_eligible_source_0"] = np.asarray([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    data["group_action_eligible_unassigned_0"] = np.zeros((1, 1), dtype=np.float32)
    data["group_action_eligible_set_0"] = np.ones((1, 1), dtype=np.float32)
    base = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, explicit_unassigned=True,
        response_before_transport=True)
    with torch.no_grad():
        base.alive_head.bias.fill_(-20.0)

    class Recorder:
        def __init__(self):
            self.targets = []

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, batch):
            self.targets.append(int(batch["sign_targets"][0, 0]))
            return base(batch)

    model = Recorder()
    prediction = rollout_regional_fields(model, data, step=1.0)[0]
    assert model.targets == [0, 1]
    count = prediction[:, :3] * prediction[:, -1, None] * data["group_area_0"][:, None]
    assert np.allclose(count[0], [3.0, 1.0, 0.0], atol=1e-5)


def test_regional_one_second_rollout_equals_direct_prediction():
    from station_rl.regional_field_model import (
        rollout_regional_fields, predict_regional_fields, RegionalTransportFieldModel)
    from station_rl.test_regional_field_model import _group

    data = _group(cells=2, exits=2, signs=1, action=False)
    model = RegionalTransportFieldModel(hidden=8, evacuation_link="cdf")
    direct = predict_regional_fields(model, data)[0]
    rolled = rollout_regional_fields(model, data, step=1.0)[0]
    assert np.array_equal(direct, rolled)


@pytest.mark.parametrize("unassigned,expected_second_sum", [(0.5, 1.0), (1.0, 0.0)])
def test_regional_rollout_renormalizes_assigned_intent_before_feedback(unassigned, expected_second_sum):
    from station_rl.regional_field_model import rollout_regional_fields
    from station_rl.test_regional_field_model import _group

    data = _group(cells=1, exits=2, signs=1, action=False)
    data["group_horizon"] = np.asarray([2.0])
    data["group_requested_horizon"] = np.asarray([2.0])
    data["group_current_unassigned_0"] = np.asarray([unassigned], dtype=np.float32)
    data["group_future_unassigned_0"] = np.asarray([unassigned], dtype=np.float32)

    class Recorder:
        def __init__(self):
            self.intent_sums = []

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, batch):
            exits = int(batch["exit_count"][0])
            self.intent_sums.append(float(batch["current"][0, 0, :exits].sum()))
            density = batch["current"][..., -1] * batch["cell_mask"]
            return {"density": density, "speed": batch["current"][..., exits],
                    "vx": batch["current"][..., exits + 1], "vz": batch["current"][..., exits + 2],
                    "destination_logits": torch.log(batch["current"][..., :exits].clamp_min(1e-12)),
                    "unassigned": batch["current_unassigned"],
                    "alive": (density * batch["area"] * batch["cell_mask"]).sum(dim=1)}

    model = Recorder()
    rollout_regional_fields(model, data, step=1.0)
    assert model.intent_sums == pytest.approx([1.0, expected_second_sum], abs=1e-5)


def test_rollout_target_pairs_match_source_time_and_real_current():
    from station_rl.regional_field_model import rollout_target_pairs

    data = {"group_source": np.asarray([0, 0, 0, 1]), "group_current_t": np.zeros(4),
            "group_requested_horizon": np.asarray([1.0, 2.0, 4.0, 2.0]),
            "group_layout_id": np.zeros(4, dtype=int), "group_spawn_id": np.zeros(4, dtype=int),
            "group_replica": np.zeros(4, dtype=int), "group_arm": np.zeros(4, dtype=int),
            "group_action_mask": np.zeros((4, 1), dtype=bool),
            "group_action_sign_index": np.zeros((4, 1), dtype=int),
            "group_action_old_target": np.zeros((4, 1), dtype=int),
            "group_action_new_target": np.zeros((4, 1), dtype=int),
            "group_action_effective_t": np.zeros((4, 1)),
            "group_action_relative_t": np.zeros((4, 1))}
    for group in range(4):
        data[f"group_current_{group}"] = np.zeros((1, 6), dtype=np.float32)
    assert rollout_target_pairs(data) == [
        {"anchor": 0, "target": 1, "steps": 2},
        {"anchor": 0, "target": 2, "steps": 4}]


def test_differentiable_rollout_propagates_gradient_and_time():
    from station_rl.regional_field_model import (
        rollout_model_batch, RegionalTransportFieldModel, collate_regional_groups, regional_field_loss)
    from station_rl.test_regional_field_model import _group

    data = _group(cells=1, exits=2, signs=1, action=False)
    model = RegionalTransportFieldModel(hidden=8, evacuation_link="cdf")
    batch = collate_regional_groups(data, [0], "cpu")
    output, rolled = rollout_model_batch(model, batch, steps=2, step=1.0)
    loss = regional_field_loss(output, rolled)["loss"]
    loss.backward()
    assert rolled["current_t"].item() == 2.0
    assert torch.isfinite(rolled["current"]).all()
    assert model.trunk[0].weight.grad is not None
    assert torch.isfinite(model.trunk[0].weight.grad).all()


def test_differentiable_rollout_normalizes_intent_and_applies_event_once():
    from station_rl.regional_field_model import (
        rollout_model_batch, RegionalTransportFieldModel, collate_regional_groups)
    from station_rl.test_regional_field_model import _group

    data = _group(cells=1, exits=3, signs=1, action=True)
    data["group_action_new_target"][0, 0] = 1
    data["group_current_0"][:, -1] = 1.0
    data["group_current_0"][:, :3] = np.asarray([[1.0, 0.0, 0.0]])
    data["group_current_unassigned_0"] = np.zeros(1, dtype=np.float32)
    data["group_future_unassigned_0"] = np.zeros(1, dtype=np.float32)
    data["group_action_eligible_source_0"] = np.asarray([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    data["group_action_eligible_unassigned_0"] = np.zeros((1, 1), dtype=np.float32)
    data["group_action_eligible_set_0"] = np.ones((1, 1), dtype=np.float32)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        deterministic_eligible_responder=True, explicit_unassigned=True,
        response_before_transport=True)
    with torch.no_grad():
        model.alive_head.bias.fill_(-20.0)
    output, rolled = rollout_model_batch(
        model, collate_regional_groups(data, [0], "cpu"), steps=2, step=1.0)
    count = (torch.softmax(output["destination_logits"], -1)
             * (1.0 - output["unassigned"]).unsqueeze(-1)
             * output["density"].unsqueeze(-1) * rolled["area"].unsqueeze(-1))
    assert torch.allclose(count[0, 0], torch.tensor([3.0, 1.0, 0.0]), atol=1e-5)
    assert torch.allclose(rolled["current"][0, 0, :3].sum(), torch.tensor(1.0), atol=1e-5)
    assert not rolled["action_mask"].any()


def test_cohort_transport_conserves_each_destination_and_matches_total():
    from station_rl.regional_field_model import conservative_cohort_transport, conservative_transport

    destination = torch.tensor([[[2.0, 1.0], [0.0, 4.0]]])
    unassigned = torch.tensor([[0.5, 1.0]])
    raw = torch.tensor([[1.5]])
    donor = torch.tensor([[0]])
    receiver = torch.tensor([[1]])
    moved_destination, moved_unassigned = conservative_cohort_transport(
        destination, unassigned, raw, donor, receiver, 1.0)
    assert torch.all(moved_destination >= 0.0)
    assert torch.all(moved_unassigned >= 0.0)
    assert torch.allclose(moved_destination.sum(dim=1), destination.sum(dim=1), atol=1e-5)
    assert torch.allclose(moved_unassigned.sum(), unassigned.sum())
    total = conservative_transport(
        destination.sum(dim=-1) + unassigned, raw, donor, receiver, 1.0)
    assert torch.allclose(moved_destination.sum(dim=-1) + moved_unassigned, total, atol=1e-5)


def test_cohort_transport_zero_flux_is_exact_identity():
    from station_rl.regional_field_model import conservative_cohort_transport

    destination = torch.tensor([[[2.0, 1.0], [0.0, 4.0]]])
    unassigned = torch.tensor([[0.5, 1.0]])
    moved_destination, moved_unassigned = conservative_cohort_transport(
        destination, unassigned, torch.zeros(1, 1), torch.tensor([[0]]),
        torch.tensor([[1]]), 1.0)
    assert torch.equal(moved_destination, destination)
    assert torch.equal(moved_unassigned, unassigned)


def test_cohort_model_preserves_total_density_and_advects_destination():
    from station_rl.test_regional_field_model import _group
    from station_rl.regional_field_model import RegionalTransportFieldModel, collate_regional_groups

    data = _group(cells=2, exits=2, signs=1, action=False)
    data["group_connect_0"][0, 0] = 1.0
    data["group_current_0"][:, -1] = 1.0
    data["group_current_0"][:, :2] = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    data["group_current_unassigned_0"] = np.zeros(2, dtype=np.float32)
    data["group_future_unassigned_0"] = np.zeros(2, dtype=np.float32)
    torch.manual_seed(4)
    baseline_model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        explicit_unassigned=True, response_before_transport=True)
    torch.manual_seed(4)
    cohort_model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        explicit_unassigned=True, response_before_transport=True,
        destination_cohort_transport=True)
    with torch.no_grad():
        for model in [baseline_model, cohort_model]:
            model.alive_head.bias.fill_(-20.0)
            model.flux_head.weight.zero_()
            model.flux_head.bias.fill_(0.1)
    batch = collate_regional_groups(data, [0], "cpu")
    baseline = baseline_model(batch)
    cohort = cohort_model(batch)
    assert torch.allclose(cohort["density"], baseline["density"], atol=1e-6)

    def destination_count(output):
        return (torch.softmax(output["destination_logits"], -1)
                * (1.0 - output["unassigned"]).unsqueeze(-1)
                * output["density"].unsqueeze(-1) * batch["area"].unsqueeze(-1))

    base_destination = destination_count(baseline)
    cohort_destination = destination_count(cohort)
    assert cohort_destination[0, 1, 0] > base_destination[0, 1, 0] + 0.05
    assert torch.allclose(
        cohort_destination.sum(dim=-1) + cohort["unassigned"] * cohort["density"] * batch["area"],
        cohort["density"] * batch["area"], atol=1e-5)


def test_receiver_capacity_limits_total_and_cohort_flow():
    from station_rl.regional_field_model import conservative_receiver_cohort_transport

    destination = torch.tensor([[[4.0, 0.0], [0.0, 7.5]]])
    unassigned = torch.zeros(1, 2)
    moved_destination, moved_unassigned, total = conservative_receiver_cohort_transport(
        destination, unassigned, torch.tensor([[2.0]]), torch.tensor([[0]]),
        torch.tensor([[1]]), 1.0, torch.ones(1, 2), 8.0)
    assert total[0, 1].item() == pytest.approx(8.0)
    assert total[0, 0].item() == pytest.approx(3.5)
    assert torch.allclose(moved_destination.sum(dim=1), destination.sum(dim=1), atol=1e-5)
    assert torch.allclose(moved_destination.sum(dim=-1) + moved_unassigned, total, atol=1e-5)


def test_zero_receiver_capacity_is_exact_identity():
    from station_rl.regional_field_model import conservative_receiver_cohort_transport

    destination = torch.tensor([[[4.0, 0.0], [0.0, 8.0]]])
    unassigned = torch.zeros(1, 2)
    moved_destination, moved_unassigned, total = conservative_receiver_cohort_transport(
        destination, unassigned, torch.tensor([[2.0]]), torch.tensor([[0]]),
        torch.tensor([[1]]), 1.0, torch.ones(1, 2), 8.0)
    assert torch.equal(moved_destination, destination)
    assert torch.equal(moved_unassigned, unassigned)
    assert torch.equal(total, destination.sum(dim=-1) + unassigned)


def test_route_cohort_transport_conserves_independent_edge_cohorts():
    from station_rl.regional_field_model import route_cohort_transport

    destination = torch.tensor([[[2.0, 2.0], [0.0, 0.0]]])
    unassigned = torch.zeros(1, 2)
    raw_destination = torch.tensor([[[1.0, 0.5]]])
    raw_unassigned = torch.zeros(1, 1)
    moved_destination, moved_unassigned, total = route_cohort_transport(
        destination, unassigned, raw_destination, raw_unassigned,
        torch.tensor([[0]]), torch.tensor([[1]]), 1.0)
    assert torch.allclose(moved_destination[0, 0], torch.tensor([1.0, 1.5]))
    assert torch.allclose(moved_destination[0, 1], torch.tensor([1.0, 0.5]))
    assert torch.allclose(moved_destination.sum(dim=1), destination.sum(dim=1))
    assert torch.allclose(moved_destination.sum(dim=-1) + moved_unassigned, total)


def test_route_conditioned_flux_changes_total_transport_with_destination():
    from station_rl.test_regional_field_model import _group
    from station_rl.regional_field_model import RegionalTransportFieldModel, collate_regional_groups

    data = _group(cells=2, exits=2, signs=1, action=False)
    data["group_connect_0"][0, 0] = 1.0
    data["group_exits_0"] = np.asarray([[10.0, 0.0], [-10.0, 0.0]], dtype=np.float32)
    data["group_current_0"][:, -1] = 0.2
    data["group_current_unassigned_0"] = np.zeros(2, dtype=np.float32)
    data["group_future_unassigned_0"] = np.zeros(2, dtype=np.float32)
    torch.manual_seed(3)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        explicit_unassigned=True, response_before_transport=True,
        destination_cohort_transport=True, route_conditioned_flux=True)
    with torch.no_grad():
        model.flux_head.weight.zero_()
        model.flux_head.bias.fill_(0.1)
        model.alive_head.bias.fill_(-20.0)
    transported = []
    for target in [0, 1]:
        variant = dict(data)
        current = data["group_current_0"].copy()
        current[:, :2] = 0.0
        current[:, target] = 1.0
        variant["group_current_0"] = current
        output = model(collate_regional_groups(variant, [0], "cpu"))
        transported.append(output["transported_count"][0, 0].item())
    assert transported[0] < transported[1]


def test_route_cohort_transport_broadcasts_batched_horizon():
    from station_rl.regional_field_model import route_cohort_transport

    destination = torch.tensor([[[2.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [0.0, 0.0]]])
    unassigned = torch.zeros(2, 2)
    raw_destination = torch.ones(2, 1, 2) * 0.25
    raw_unassigned = torch.zeros(2, 1)
    moved_destination, moved_unassigned, total = route_cohort_transport(
        destination, unassigned, raw_destination, raw_unassigned,
        torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1, dtype=torch.long),
        torch.ones(2))
    assert moved_destination.shape == destination.shape
    assert torch.allclose(moved_destination.sum(dim=1), destination.sum(dim=1))
    assert torch.allclose(moved_destination.sum(dim=-1) + moved_unassigned, total)


def test_learn_route_flux_zero_head_preserves_baseline_and_trains():
    from station_rl.test_regional_field_model import _group
    from station_rl.regional_field_model import (
        RegionalTransportFieldModel, collate_regional_groups, regional_field_loss)

    data = _group(cells=2, exits=2, signs=1, action=False)
    data["group_connect_0"][0, 0] = 1.0
    data["group_current_unassigned_0"] = np.zeros(2, dtype=np.float32)
    data["group_future_unassigned_0"] = np.zeros(2, dtype=np.float32)
    torch.manual_seed(6)
    baseline = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        explicit_unassigned=True, response_before_transport=True,
        destination_cohort_transport=True, route_conditioned_flux=True)
    torch.manual_seed(6)
    learned = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", local_action=True,
        explicit_unassigned=True, response_before_transport=True,
        destination_cohort_transport=True, route_conditioned_flux=True,
        learn_route_flux=True)
    batch = collate_regional_groups(data, [0], "cpu")
    with torch.no_grad():
        baseline.alive_head.bias.fill_(-20.0)
        learned.alive_head.bias.fill_(-20.0)
        baseline.flux_head.bias.fill_(0.1)
        learned.flux_head.bias.fill_(0.1)
    base = baseline(batch)
    learned_output = learned(batch)
    assert torch.equal(learned_output["density"], base["density"])
    assert torch.equal(learned_output["destination_logits"], base["destination_logits"])
    with torch.no_grad():
        learned.route_logit_head.bias.fill_(1.0)
    changed = learned(batch)
    assert not torch.allclose(changed["transported_count"], base["transported_count"])
    loss = regional_field_loss(changed, batch)["loss"]
    loss.backward()
    assert learned.route_logit_head.weight.grad is not None
    assert torch.isfinite(learned.route_logit_head.weight.grad).all()
    assert learned.route_logit_head.weight.grad.abs().sum() > 0.0


def test_action_effect_loss_uses_unassigned_destination_truth():
    from station_rl.test_regional_field_model import _action_pair_data
    from station_rl.regional_field_model import (
        RegionalTransportFieldModel, collate_regional_groups, action_effect_loss,
        destination_action_effect_loss)

    data = _action_pair_data()
    data["group_current_unassigned_0"] = np.zeros(2, dtype=np.float32)
    data["group_current_unassigned_1"] = np.full(2, 0.5, dtype=np.float32)
    data["group_future_unassigned_0"] = np.zeros(2, dtype=np.float32)
    data["group_future_unassigned_1"] = np.full(2, 0.5, dtype=np.float32)
    data["group_future_1"][:, :2] = np.asarray([0.0, 1.0], dtype=np.float32)
    data["group_future_0"][:, :2] = np.asarray([1.0, 0.0], dtype=np.float32)
    data["group_current_0"][:, :2] = np.asarray([-20.0, 20.0], dtype=np.float32)
    data["group_current_1"][:, :2] = np.asarray([20.0, -20.0], dtype=np.float32)
    model = RegionalTransportFieldModel(
        hidden=8, evacuation_link="cdf", explicit_unassigned=True)
    intervention = collate_regional_groups(data, [1], "cpu")
    static = collate_regional_groups(data, [0], "cpu")
    intervention_output = model(intervention)
    static_output = model(static)
    intervention_output["destination_logits"] = intervention["current"][..., :2]
    static_output["destination_logits"] = static["current"][..., :2]
    intervention_output["unassigned"] = intervention["future_unassigned"]
    static_output["unassigned"] = static["future_unassigned"]
    intervention_output["density"] = intervention["future"][..., -1]
    static_output["density"] = static["future"][..., -1]
    assert torch.allclose(
        destination_action_effect_loss(
            intervention_output, intervention, static_output, static),
        torch.tensor(1.5), atol=1e-6)
    assert torch.allclose(
        action_effect_loss(intervention_output, intervention, static_output, static),
        torch.tensor(0.15), atol=1e-6)
