import json
from pathlib import Path

import numpy as np
import pytest
import torch

from station_rl.person_transition_data import (
    _invariant_base_features,
    _response_context,
    build_transition_samples,
    sign_feature_rows,
)
from station_rl.person_response_data import label_person_response
from station_rl.person_transition_model import (
    PersonTransitionMLP,
    person_transition_loss,
)
from station_rl.person_transition_eval import (
    _aggregate_density,
    _density_records,
    _event_phase,
    _person_layer_gates,
    _short_post_density_gate,
    _short_velocity_gate,
    predict_transition,
)
from station_rl.person_response_eval import evaluate_person
from tools.train_person_transition import _subset

REPO = Path(__file__).resolve().parents[2]


def test_transition_model_supports_variable_signs_and_exits():
    torch.manual_seed(4)
    model = PersonTransitionMLP(hidden=16)
    base = torch.randn(2, 57)
    current_velocity = torch.randn(2, 2) * 0.1
    output = model(base, torch.randn(2, 3, 11), torch.randn(2, 4, 7), current_velocity)
    assert output["destination_logits"].shape == (2, 6)
    assert output["velocity"].shape == (2, 2)
    assert output["response_logit"].shape == (2,)
    batch = {
        "destination": torch.tensor([1, 4]),
        "velocity": torch.zeros(2, 2),
        "response": torch.tensor([1.0, 0.0]),
        "response_known": torch.ones(2, dtype=torch.bool),
        "future_active": torch.ones(2, dtype=torch.bool),
    }
    loss = person_transition_loss(output, batch)["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert model.velocity_head.weight.grad is not None
    empty_signs = model(base, torch.empty(2, 0, 11), torch.randn(2, 3, 7), current_velocity)
    empty_exits = model(base, torch.randn(2, 2, 11), torch.empty(2, 0, 7), current_velocity)
    assert empty_signs["destination_logits"].shape == (2, 5)
    assert empty_exits["destination_logits"].shape == (2, 2)
    assert torch.isfinite(empty_signs["destination_logits"]).all()
    assert torch.isfinite(empty_exits["velocity"]).all()


def test_sign_features_do_not_include_future_action():
    person = {
        "x": 0.0, "z": 0.0, "target_exit": "exit_a", "readable_sign_ids": ["s1"],
        "cooldown_remaining": 0.0, "guidance_count": 0, "sign_compliant": True,
        "is_queued": False,
    }
    cells = {
        "sign_ids": ["s1"], "signs": [[1.0, 0.0, 0.0, 1.0, 0.0]],
        "exit_ids": ["exit_a", "exit_b"], "exits": [[1.0, 0.0, 4, 0, 0, 0], [3.0, 0.0, 4, 0, 0, 0]],
        "sign_targets": [0],
    }
    future = [{"sign_id": "s1", "effective_t": 20.0, "new_target": "exit_b"}]
    feature = sign_feature_rows(person, cells, future, 10.0)[0]
    assert feature[4] == pytest.approx(0.01)
    assert feature[10] == pytest.approx(1.0)
    current = dict(future[0], effective_t=8.0)
    feature = sign_feature_rows(person, cells, [current], 10.0)[0]
    assert feature[10] == pytest.approx(2.0 / 120.0)


def test_real_transition_samples_have_expected_schema_and_seed_filter():
    data = build_transition_samples(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(0.5,), frame_cap=1,
        person_cap=2, seeds=[0])
    assert data["base"].shape[1] == 57
    assert data["signs"].shape[1:] == (11, 11)
    assert data["exits"].shape[1:] == (4, 7)
    assert data["current_position"].shape == data["future_position"].shape == (len(data["base"]), 2)
    assert data["current_velocity"].shape == data["future_velocity"].shape == (len(data["base"]), 2)
    assert data["destination"].shape == (len(data["base"]),)
    assert data["switch"].shape == (len(data["base"]),)
    assert np.all(data["seed"] == 0)
    assert np.all(data["requested_horizon"] == 0.5)
    assert np.all((data["horizon"] >= 0.4) & (data["horizon"] <= 0.6))
    for group in np.unique(data["group"]):
        selected = data["group"] == group
        for key in ("source", "current_t", "requested_horizon"):
            assert len(np.unique(data[key][selected])) == 1
    for key in ("base", "signs", "exits", "current_velocity", "future_velocity", "current_position"):
        assert np.isfinite(data[key]).all(), key


def test_short_velocity_gate_checks_every_required_horizon():
    velocity = {
        "overall": {"model_mae": 0.1, "persistence_mae": 1.0, "ratio": 0.1},
        "h=0.5": {"model_mae": 0.11, "persistence_mae": 0.1, "ratio": 1.1},
        "h=1": {"model_mae": 0.1, "persistence_mae": 0.1, "ratio": 1.0},
        "h=2": {"model_mae": 0.09, "persistence_mae": 0.1, "ratio": 0.9},
    }
    short, passed = _short_velocity_gate(velocity)
    assert not passed
    assert short["h=0.5"]["model_mae"] == pytest.approx(0.11)
    assert short["h=0.5"]["persistence_mae"] == pytest.approx(0.1)
    assert not short["h=0.5"]["pass"]
    assert short["h=1"]["pass"]
    assert short["h=2"]["pass"]


def test_prediction_does_not_use_future_active():
    model = PersonTransitionMLP(hidden=16)
    data = {
        "base": np.zeros((1, 57), dtype=np.float32),
        "signs": np.zeros((1, 1, 11), dtype=np.float32),
        "exits": np.zeros((1, 4, 7), dtype=np.float32),
        "current_velocity": np.asarray([[0.2, 0.1]], dtype=np.float32),
        "current_position": np.zeros((1, 2), dtype=np.float32),
        "horizon": np.asarray([0.5], dtype=np.float32),
        "future_active": np.asarray([True]),
        "current_target": np.asarray([1]),
        "group": np.asarray([0]),
        "grid_nx": np.asarray([2]), "grid_nz": np.asarray([1]),
        "grid_cell": np.asarray([1.0]), "grid_ox": np.asarray([0.0]), "grid_oz": np.asarray([0.0]),
    }
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    first = predict_transition(model, data, mean, std)
    data["future_active"][:] = False
    second = predict_transition(model, data, mean, std)
    assert "switch" in first
    assert 0.0 <= first["switch"][0] <= 1.0
    np.testing.assert_array_equal(first["active_weight"], second["active_weight"])
    np.testing.assert_array_equal(first["position"], second["position"])


def test_prediction_respects_physical_floor_boundary():
    model = PersonTransitionMLP(hidden=16)
    model.velocity_head.bias.data.copy_(torch.tensor([10.0, 0.0]))
    data = {
        "base": np.zeros((1, 57), dtype=np.float32),
        "signs": np.zeros((1, 1, 11), dtype=np.float32),
        "exits": np.zeros((1, 4, 7), dtype=np.float32),
        "current_velocity": np.zeros((1, 2), dtype=np.float32),
        "current_position": np.zeros((1, 2), dtype=np.float32),
        "current_target": np.asarray([1]),
        "group": np.asarray([0]),
        "horizon": np.asarray([0.5], dtype=np.float32),
        "grid_nx": np.asarray([1]), "grid_nz": np.asarray([1]),
        "grid_cell": np.asarray([1.0]), "grid_ox": np.asarray([0.0]), "grid_oz": np.asarray([0.0]),
    }
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    prediction = predict_transition(model, data, mean, std)
    assert prediction["position"][0, 0] == pytest.approx(0.55)
    assert prediction["boundary_clamped"][0]


def test_density_evaluation_uses_self_contained_group_truth(monkeypatch):
    data = build_transition_samples(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(0.5,), frame_cap=1,
        person_cap=2, seeds=[0])
    data = _subset(data, "train")
    prediction = {"position": data["current_position"],
                  "active_weight": np.ones(len(data["base"]), dtype=np.float32)}
    model = PersonTransitionMLP(hidden=16)
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    def fail_if_raw_read(_):
        raise AssertionError("raw trajectory read during cached evaluation")
    monkeypatch.setattr("station_rl.person_transition_eval.load_rows", fail_if_raw_read, raising=False)
    records = _density_records(data, prediction, model, mean, std)
    assert records
    assert all(record["all"]["evaluation_people"] > 2 for record in records)
    assert sum(record["all"]["count"] for record in records) > 0


def test_eval_only_records_cache_source_provenance(tmp_path, monkeypatch):
    from tools.train_person_transition import main

    cache = tmp_path / "samples.npz"
    np.savez_compressed(
        cache, base=np.zeros((1, 57), dtype=np.float32), seed=np.asarray([8]),
        destination=np.asarray([0]), current_target=np.asarray([0]),
        exits=np.zeros((1, 1, 7), dtype=np.float32),
        feature_names=[], family_names=[], arm_names=[], source_files=[], reason_names=[])
    actual_source = str(tmp_path / "actual_independent_source")
    cache.with_suffix(".meta.json").write_text(json.dumps({
        "schema_version": 2, "sources": [actual_source],
        "source_fingerprint": {"sha256": "source_digest", "files": []},
    }))
    model = PersonTransitionMLP(hidden=16)
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "state_dict": model.state_dict(), "config": {"hidden": 16},
        "mean": torch.zeros(57), "std": torch.ones(57),
        "sign_mean": torch.zeros(11), "sign_std": torch.ones(11),
        "exit_mean": torch.zeros(7), "exit_std": torch.ones(7),
        "epoch": 0, "best_val_loss": 0.0,
    }, checkpoint)
    out = tmp_path / "eval"
    monkeypatch.setattr(
        "tools.train_person_transition.evaluate_transition",
        lambda *args, **kwargs: {"verdict": {}})
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(out),
        "--eval-only", "--model", str(checkpoint), "--no-plot"])
    main()
    result = json.loads((out / "metrics.json").read_text())
    assert result["dataset"]["sources"] == [actual_source]
    assert result["dataset"]["source_fingerprint"]["sha256"] == "source_digest"


def test_density_evaluation_maps_nonzero_group_to_local_grid(monkeypatch):
    data = build_transition_samples(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(0.5,), frame_cap=1,
        person_cap=2, seeds=[0, 6])
    data = _subset(data, "val")
    assert len(data["base"]) > 0
    assert data["group"][0] > 0
    model = PersonTransitionMLP(hidden=16)
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    received_groups = []

    def capture_group(model, group_data, mean, std, device="cpu", batch_size=2048):
        received_groups.append(group_data["group"].copy())
        return predict_transition(model, group_data, mean, std, device, batch_size)

    monkeypatch.setattr("station_rl.person_transition_eval.predict_transition", capture_group)
    records = _density_records(data, {}, model, mean, std)
    assert received_groups
    assert all(np.all(group == 0) for group in received_groups)
    assert all(record["all"]["evaluation_people"] > 2 for record in records)
    assert sum(record["all"]["count"] for record in records) > 0


def test_density_counts_predicted_only_occupied_cells(monkeypatch):
    data = build_transition_samples(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(0.5,), frame_cap=1,
        person_cap=2, seeds=[0])
    data = _subset(data, "train")
    group = int(data["group"][0])
    current = data[f"group_current_{group}"]
    future = data[f"group_future_{group}"]
    area = data[f"group_area_{group}"]
    empty = np.flatnonzero(
        ((current[:, -1] + future[:, -1]) <= 1e-6) & (area > 0.0))
    assert len(empty) > 0
    target_cell = int(empty[0])
    nx = int(data["grid_nx"][group])

    def move_one_person_to_empty(model, full_data, mean, std, device="cpu", batch_size=2048):
        positions = full_data["current_position"].copy()
        positions[0] = [
            data["grid_ox"][group] + (target_cell % nx + 0.5) * data["grid_cell"][group],
            data["grid_oz"][group] + (target_cell // nx + 0.5) * data["grid_cell"][group],
        ]
        return {"position": positions,
                "active_weight": np.ones(len(positions), dtype=np.float32),
                "boundary_clamped": np.zeros(len(positions), dtype=bool),
                "boundary_clamp_distance": np.zeros(len(positions), dtype=np.float32)}

    monkeypatch.setattr("station_rl.person_transition_eval.predict_transition", move_one_person_to_empty)
    row = _density_records(data, {}, None, {}, {})[0]
    assert row["all"]["predicted_only_count"] == 1
    assert row["all"]["predicted_only_absolute"] == pytest.approx(1.0 / area[target_cell])
    assert row["all"]["persistence_predicted_only_absolute"] == 0.0
    common = _aggregate_density([row], lambda _: True)
    assert common["all"]["all_walkable"]["count"] == int((area > 0.0).sum())
    assert common["all"]["all_walkable"]["predicted_only_absolute"] == pytest.approx(
        1.0 / area[target_cell])
    row["all"]["common_absolute"] = 12.0
    row["all"]["persistence_common_absolute"] = 3.0
    row["all"]["common_count"] = 6
    baseline = _aggregate_density([row], lambda _: True, persistence=True)
    assert baseline["all"]["all_walkable"]["density_mae"] == pytest.approx(0.5)
    assert baseline["all"]["predicted_only_count"] == 0
    assert baseline["all"]["all_walkable"]["predicted_only_count"] == 0


def test_event_phase_distinguishes_pre_event_post_event_and_static():
    data = {"event_index": np.asarray([-1, 0, -1, -1]),
            "event_count": np.asarray([1, 1, 0, 0]),
            "arm": np.asarray([0, 0, 1, 0]),
            "arm_names": np.asarray(["intervention", "static"])}
    assert [_event_phase(data, index) for index in range(4)] == [
        "pre", "post", "static", "static"]


def test_person_layer_gates_reject_stratified_failures():
    def row(macro, f1, positives=2):
        return {"count": 10, "destination_macro_f1": macro,
                "direct_f1": f1, "direct_count": 10, "direct_positives": positives,
                "known_coverage": 1.0, "no_contact_fpr": 0.0, "no_contact_count": 2}

    person = {"overall": row(1.0, 1.0), "h=0.5": row(0.7, 0.9),
              "family=a": row(0.9, 0.0), "seed=8": row(0.9, 0.9),
              "h=1": row(0.9, 0.0, positives=0)}
    persistence = {key: row(0.8, 0.1) for key in person}
    eligible = {key: row(0.8, 0.1) for key in person}
    always_no = {key: row(0.8, 0.0) for key in person}
    layers, destination_ok, direct_ok, no_contact_ok = _person_layer_gates(
        person, persistence, eligible, always_no)
    assert not destination_ok
    assert not direct_ok
    assert no_contact_ok
    assert not layers["h=0.5"]["destination_ok"]
    assert not layers["family=a"]["direct_ok"]
    assert layers["seed=8"]["direct_ok"]
    assert not layers["h=1"]["direct_evaluated"]
    assert layers["h=1"]["direct_ok"] is None
    empty = {"h=1": row(0.9, 0.0, positives=0)}
    _, _, direct_ok, _ = _person_layer_gates(empty, empty, empty, empty)
    assert not direct_ok


def test_post_event_density_gate_does_not_use_overall_average():
    density = {"model": {"by_phase_horizon": {}}, "persistence": {"by_phase_horizon": {}}}
    for horizon, model, baseline in ((0.5, 0.11, 0.1), (1.0, 0.09, 0.1), (2.0, 0.1, 0.1)):
        key = f"post|h={horizon:g}"
        for name, value in (("model", model), ("persistence", baseline)):
            density[name]["by_phase_horizon"][key] = {
                "all": {"density_mae": value, "count": 10,
                        "all_walkable": {"density_mae": value, "count": 20}}}
    short, passed = _short_post_density_gate(density)
    assert not passed
    assert not short["h=0.5"]["pass"]
    assert short["h=1"]["pass"]
    assert short["h=2"]["pass"]


def test_person_metrics_include_seed_strata():
    samples = {
        "seed": np.asarray([0, 8]), "family": np.zeros(2, dtype=int),
        "family_names": ["single"], "requested_horizon": np.ones(2),
        "destination": np.asarray([0, 1]), "switch": np.zeros(2),
        "direct": np.asarray([0.0, 1.0]), "direct_known": np.ones(2, dtype=bool),
        "eligible": np.asarray([False, True]), "no_contact": np.zeros(2, dtype=bool),
        "remaining_delay": np.zeros(2), "event_delay": np.zeros(2),
    }
    scores = {"destination": np.asarray([[1.0, 0.0], [0.0, 1.0]]),
              "switch": np.zeros(2), "direct": np.asarray([0.0, 1.0]),
              "remaining_delay": np.zeros(2)}
    metrics = evaluate_person(samples, scores)
    assert metrics["seed=8"]["count"] == 1
    assert metrics["seed=8"]["direct_positives"] == 1
    assert metrics["seed=0"]["direct_f1"] == 0.0


def test_person_metrics_separate_current_and_delayed_response():
    samples = {
        "seed": np.zeros(4, dtype=int), "family": np.zeros(4, dtype=int),
        "family_names": ["single"], "requested_horizon": np.ones(4),
        "destination": np.asarray([1, 1, 0, 0]), "switch": np.asarray([1, 1, 0, 0]),
        "direct": np.asarray([1.0, 1.0, 0.0, 0.0]), "direct_known": np.ones(4, dtype=bool),
        "eligible": np.asarray([True, True, False, False]), "no_contact": np.zeros(4, dtype=bool),
        "remaining_delay": np.zeros(4), "event_delay": np.zeros(4),
        "action_conditioned": np.asarray([True, False, False, True]),
        "action_time": np.asarray([20.0, 20.0, 20.0, -1.0]),
        "current_t": np.asarray([20.0, 21.0, 24.0, 0.0]),
    }
    scores = {"destination": np.eye(2)[samples["destination"]], "switch": samples["switch"],
              "direct": samples["direct"], "remaining_delay": np.zeros(4)}
    metrics = evaluate_person(samples, scores)
    assert metrics["action-current"]["count"] == 2
    assert metrics["action-current"]["direct_positives"] == 1
    assert metrics["action-current"]["direct_predicted"] == 1
    assert metrics["post-delayed"]["count"] == 2
    assert metrics["post-delayed"]["direct_positives"] == 1
    assert metrics["event_elapsed=0-2"]["count"] == 2
    assert metrics["event_elapsed=2-6"]["count"] == 1
    layers, _, _, _ = _person_layer_gates(metrics, metrics, metrics, metrics)
    assert layers["post-delayed"]["direct_evaluated"]
    assert layers["event_elapsed=0-2"]["direct_evaluated"]


def test_response_context_uses_all_past_events():
    person = {"id": 19, "target_exit": "exit_s0", "readable_sign_ids": ["sign_16"],
              "cooldown_remaining": 0.0, "guidance_count": 1, "sign_compliant": True,
              "is_queued": False, "last_read_sign_id": "sign_16",
              "last_sign_read_sim_time": 36.2, "last_destination_change_sim_time": -1.0,
              "target_is_fallback": False}
    events = [
        {"effective_t": 20.0, "sign_id": "sign_13", "old_target": "exit_s0", "new_target": "exit_e1"},
        {"effective_t": 36.0, "sign_id": "sign_16", "old_target": "exit_s0", "new_target": "exit_e1"},
        {"effective_t": 50.0, "sign_id": "sign_19", "old_target": "exit_s0", "new_target": "exit_e1"},
    ]
    cells = {"sign_ids": ["sign_13", "sign_16", "sign_19"],
             "sign_targets": [0, 0, 1], "exit_ids": ["exit_e1", "exit_s0"]}
    strata = [{"no_contact": []}, {"no_contact": []}, {"no_contact": [19]}]
    context = _response_context(person, cells, events, strata, 51.0)
    assert context["event_indices"] == [0, 1, 2]
    assert context["eligible"]
    assert not context["no_contact"]
    future = dict(person, target_exit="exit_e1", last_sign_read_sim_time=51.2,
                  last_destination_change_sim_time=51.4)
    label = label_person_response(person, [{"t": 51.4, "persons": [future]}], events, 51.0)
    assert label["direct"]
    assert label["response_sign_id"] == "sign_16"
    assert label["response_event_index"] == 1


def test_action_current_eligibility_uses_conditioned_target():
    person = {"id": 1, "target_exit": "exit_a", "readable_sign_ids": ["sign_1"],
              "cooldown_remaining": 0.0, "guidance_count": 0, "sign_compliant": True,
              "is_queued": False}
    cells = {"sign_ids": ["sign_1"], "sign_targets": [0], "exit_ids": ["exit_a", "exit_b"]}
    events = [{"effective_t": 20.0, "sign_id": "sign_1",
               "old_target": "exit_a", "new_target": "exit_b"}]
    strata = [{"no_contact": []}]
    assert not _response_context(person, cells, events, strata, 20.0)["eligible"]
    assert _response_context(
        person, cells, events, strata, 20.0, condition_on_current=True)["eligible"]
    assert not _response_context(
        person, cells, events, strata, 19.5, condition_on_current=True)["eligible"]


def test_invariant_base_features_use_geometry_not_exit_ids():
    person = {"x": 1.0, "z": 1.0, "vx": 1.0, "vz": 0.0, "target_exit": "exit_a"}
    cells = {"exit_ids": ["exit_a", "exit_b"],
             "exits": [[4.0, 1.0, 4, 0, 0, 0], [1.0, 5.0, 4, 0, 0, 0]]}
    event = {"old_target": "exit_a", "new_target": "exit_b"}
    base = list(range(48))
    actual = _invariant_base_features(base, person, cells, event)
    assert actual[6:11] == pytest.approx([0.03, 0.0, 0.03, 1.0, 1.0])
    assert actual[24:28] == pytest.approx([0.03, 0.0, 0.03, 1.0])
    assert actual[28:32] == pytest.approx([0.0, 0.04, 0.04, 1.0])
    renamed = _invariant_base_features(
        base, dict(person, target_exit="renamed_a"),
        {"exit_ids": ["renamed_a", "renamed_b"], "exits": cells["exits"]},
        {"old_target": "renamed_a", "new_target": "renamed_b"})
    assert actual == renamed


def test_masked_padding_cannot_be_selected_and_loss_backpropagates():
    model = PersonTransitionMLP(hidden=16)
    signs = torch.randn(2, 3, 11)
    exits = torch.randn(2, 3, 7)
    sign_mask = torch.tensor([[True, True, False], [True, False, False]])
    exit_mask = torch.tensor([[True, True, False], [True, True, True]])
    output = model(torch.randn(2, 57), signs, exits, torch.zeros(2, 2),
                   sign_mask=sign_mask, exit_mask=exit_mask)
    assert output["destination_logits"].shape == (2, 5)
    assert torch.isneginf(output["destination_logits"][0, 2])
    assert torch.softmax(output["destination_logits"], dim=1)[0, 2] == 0.0
    all_empty = model(torch.randn(1, 57), signs[:1], exits[:1], torch.zeros(1, 2),
                      sign_mask=torch.zeros(1, 3, dtype=torch.bool),
                      exit_mask=torch.zeros(1, 3, dtype=torch.bool))
    assert torch.isneginf(all_empty["destination_logits"][0, :3]).all()
    assert torch.isfinite(all_empty["destination_logits"][0, 3:]).all()
    loss = person_transition_loss(output, {
        "destination": torch.tensor([1, 4]), "velocity": torch.zeros(2, 2),
        "response": torch.tensor([1.0, 0.0]), "response_known": torch.ones(2, dtype=torch.bool),
        "future_active": torch.ones(2, dtype=torch.bool)})["loss"]
    loss.backward()
    assert torch.isfinite(loss)


def test_sign_exit_permutation_is_equivariant():
    torch.manual_seed(12)
    model = PersonTransitionMLP(hidden=16).eval()
    base = torch.randn(1, 57)
    signs = torch.randn(1, 3, 11)
    exits = torch.randn(1, 3, 7)
    velocity = torch.randn(1, 2)
    first = model(base, signs, exits, velocity)
    sign_order = torch.tensor([2, 0, 1])
    exit_order = torch.tensor([1, 2, 0])
    second = model(base, signs[:, sign_order], exits[:, exit_order], velocity)
    torch.testing.assert_close(second["destination_logits"][0, :3],
                               first["destination_logits"][0, exit_order])
    torch.testing.assert_close(second["destination_logits"][0, 3:],
                               first["destination_logits"][0, 3:])
    torch.testing.assert_close(second["velocity"], first["velocity"])
    torch.testing.assert_close(second["response_logit"], first["response_logit"])
