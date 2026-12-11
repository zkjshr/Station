import numpy as np
import pytest
import torch

from station_rl.paired_field import build_pair_index, paired_metrics, paired_verdict
from station_rl.paired_field_model import paired_delta_loss, train_paired_model


def _state(intent, speed=0.0, density=0.1):
    return np.asarray([*intent, speed, 0.0, 0.0, density], dtype=np.float32)


def _pair_data():
    static_source = "/data/static_c0/seed0_rep0_t120.jsonl"
    intervention_source = "/data/single_c0/seed0_rep0_t120.jsonl"
    current = np.stack([_state([1, 0]), _state([1, 0])] * 2)
    static_future = np.stack([_state([1, 0], speed=0.1), _state([1, 0], speed=0.1)])
    intervention_future = np.stack([_state([0, 1], speed=0.3, density=0.2), _state([1, 0], speed=0.1)])
    return {
        "source_files": np.asarray([static_source, intervention_source]),
        "source": np.asarray([0, 0, 1, 1]), "group": np.asarray([0, 0, 1, 1]),
        "cell_index": np.asarray([0, 1, 0, 1]), "seed": np.zeros(4, dtype=int),
        "current_t": np.full(4, 20.2), "requested_horizon": np.ones(4),
        "horizon": np.full(4, 0.9), "current": current,
        "future": np.concatenate([static_future, intervention_future]),
        "family": np.asarray([0, 0, 1, 1]), "family_names": np.asarray(["static_c0", "single_c0"]),
        "arm": np.asarray([0, 0, 1, 1]), "arm_names": np.asarray(["static_c0", "intervention"]),
        "event_index": np.asarray([-1, -1, 0, 0]),
    }


def _perfect_prediction(data):
    return {
        "destination": data["future"][:, :2].copy(), "speed": data["future"][:, 2].copy(),
        "vx": data["future"][:, 3].copy(), "vz": data["future"][:, 4].copy(),
        "density": data["future"][:, 5].copy(),
    }


def _persistence_prediction(data):
    return {
        "destination": data["current"][:, :2].copy(), "speed": data["current"][:, 2].copy(),
        "vx": data["current"][:, 3].copy(), "vz": data["current"][:, 4].copy(),
        "density": data["current"][:, 5].copy(),
    }


def test_pair_index_matches_v2_static_and_evaluates_schedule_effect():
    data = _pair_data()
    assert build_pair_index(data) == {1: 0}
    metrics = paired_metrics(data, _perfect_prediction(data))
    baseline = paired_metrics(data, _persistence_prediction(data))
    assert metrics["overall"]["pair_count"] == 1
    assert metrics["overall"]["destination_mae"] == 0.0
    assert metrics["active"]["destination_mae"] == 0.0
    assert metrics["active"]["candidate_intervention_groups"] == 1
    assert metrics["active"]["unmatched_intervention_groups"] == 0
    assert metrics["active"]["pair_coverage"] == 1.0
    assert metrics["h=1"]["pair_count"] == 1
    assert metrics["family=single_c0"]["schedule_effect"] == "cumulative"
    assert baseline["overall"]["destination_mae"] > 0.0
    metrics["overall"]["zero_effect_pairs"] = 1
    metrics["overall"]["zero_effect_predicted_tv"] = 0.0
    baseline["overall"]["zero_effect_pairs"] = 1
    assert paired_verdict(metrics, baseline)["pass"]
    without_zero = paired_metrics(data, _perfect_prediction(data))
    assert paired_verdict(without_zero, baseline)["pass"] is False


def test_pair_index_supports_v3_and_rejects_missing_or_mismatched_static():
    data = _pair_data()
    data["source_files"] = np.asarray([
        "/data/v3/time10_single19/static/seed0_rep0_t120.jsonl",
        "/data/v3/time10_single19/intervention/seed0_rep0_t120.jsonl",
    ])
    data["family_names"] = np.asarray(["time10_single19", "time10_single19"])
    assert build_pair_index(data) == {1: 0}
    data["source_files"][0] = "/data/v3/time10_single19/static/missing.jsonl"
    with pytest.raises(ValueError, match="static"):
        build_pair_index(data)
    data = _pair_data()
    data["horizon"][2:] = 1.1
    assert build_pair_index(data) == {}
    with pytest.raises(ValueError, match="horizon"):
        build_pair_index(data, strict=True)


def test_zero_true_effect_still_detects_predicted_effect():
    data = _pair_data()
    data["future"][2:] = data["future"][:2]
    prediction = _perfect_prediction(data)
    prediction["destination"][2] = np.asarray([0.0, 1.0])
    metrics = paired_metrics(data, prediction)
    assert metrics["overall"]["zero_effect_pairs"] == 1
    assert metrics["overall"]["zero_effect_predicted_tv"] == 0.5


def test_missing_paired_support_is_not_evaluable():
    assert paired_verdict({}, {})["pass"] is False
    assert "overall" in paired_verdict({}, {})["not_evaluable"]


def _output(destination, speed, vx, vz, density):
    return {
        "destination_logits": torch.log(torch.tensor([[destination]], dtype=torch.float32)),
        "speed": torch.tensor([speed]), "vx": torch.tensor([vx]),
        "vz": torch.tensor([vz]), "density": torch.tensor([density]),
    }


def test_paired_delta_loss_uses_softmax_and_both_future_fields():
    intervention = _output([0.5, 0.5], 2.0, 0.0, 0.0, 0.4)
    static = _output([0.5, 0.5], 1.0, 0.0, 0.0, 0.2)
    intervention_future = torch.tensor([[1.0, 0.0, 3.0, 0.0, 0.0, 0.7]])
    static_future = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.1]])
    losses = paired_delta_loss(intervention, static, intervention_future, static_future)
    assert losses["destination"].item() == 1.0
    assert losses["velocity"].item() == pytest.approx(2.0 / 3.0)
    assert losses["density"].item() == pytest.approx(0.4)
    static_future[:] = intervention_future
    zero = paired_delta_loss(intervention, static, intervention_future, static_future)
    assert zero["destination"].item() == 0.0
    assert zero["density"].item() > 0.0


def _training_data_with_shared_static():
    data = _pair_data()
    data["group"] = np.asarray([10, 10, 20, 20])
    extra = {key: np.asarray(value).copy() for key, value in data.items()}
    numeric_keys = [key for key in data if key not in {"source_files", "family_names", "arm_names"}]
    for key in numeric_keys:
        value = np.asarray(data[key])
        extra[key] = np.concatenate([value, value[:2]])
    extra["group"][-2:] = 30
    extra["source"][-2:] = 2
    extra["family"][-2:] = 2
    extra["arm"][-2:] = 1
    extra["source_files"] = np.asarray([*data["source_files"], "/data/multi_c0/seed0_rep0_t120.jsonl"])
    extra["family_names"] = np.asarray(["static_c0", "single_c0", "multi_c0"])
    extra["X"] = np.random.default_rng(2).normal(size=(6, 5)).astype(np.float32)
    extra["walkable_area"] = np.ones(6, dtype=np.float32)
    extra["responded"] = np.zeros(6, dtype=np.float32)
    return extra


def test_paired_training_deduplicates_absolute_static_and_restores_best():
    data = _training_data_with_shared_static()
    assert build_pair_index(data) == {20: 10, 30: 10}
    result = train_paired_model(data, data, {
        "epochs": 4, "hidden": 8, "batch_groups": 1, "batch_pairs": 1,
        "learning_rate": 0.001, "seed": 0,
    })
    assert result["absolute_group_count"] == 3
    assert result["pair_count"] == 2
    assert result["epoch"] == int(np.argmin([row["val_loss"] for row in result["history"]]))
    for key, value in result["model"].state_dict().items():
        assert torch.equal(value, result["state_dict"][key])


def test_delta_weight_changes_training_and_absolute_config_is_preserved():
    data = _training_data_with_shared_static()
    common = {
        "epochs": 1, "hidden": 8, "batch_groups": 1, "batch_pairs": 1,
        "learning_rate": 0.001, "seed": 0, "responded_weight": 4.0,
    }
    without_delta = train_paired_model(data, data, {**common, "delta_weight": 0.0})
    with_delta = train_paired_model(data, data, {**common, "delta_weight": 2.0})
    assert without_delta["config"]["responded_weight"] == 4.0
    assert any(not torch.equal(without_delta["state_dict"][key], with_delta["state_dict"][key])
               for key in without_delta["state_dict"])
