import numpy as np
import pytest
import torch

from station_rl.person_response_data import label_person_response, summarise_labels
from station_rl.person_response_model import PersonResponseMLP, person_loss, train_person_model
from station_rl.person_response_eval import eligible_rule_scores, evaluate_person


def _person(target="exit_s0", sign="sign_19", read=20.1, change=20.2, fallback=False):
    return {
        "id": 0, "target_exit": target, "last_read_sign_id": sign,
        "last_sign_read_sim_time": read, "last_destination_change_sim_time": change,
        "target_is_fallback": fallback,
    }


def _row(t, person=None):
    return {"t": t, "persons": [] if person is None else [person]}


def test_direct_response_has_two_delay_conventions():
    events = [{"effective_t": 20.0, "sign_id": "sign_19",
               "old_target": "exit_s0", "new_target": "exit_e1"}]
    result = label_person_response(_person(read=-1, change=-1), [_row(20.2, _person(target="exit_e1"))], events, 20.0)
    assert result["direct"] is True
    assert result["direct_known"] is True
    assert result["remaining_response_delay"] == pytest.approx(0.2)
    assert result["event_response_delay"] == pytest.approx(0.2)


@pytest.mark.parametrize("read,fallback", [(19.0, False), (20.1, True)])
def test_stale_read_and_fallback_are_known_nonresponses(read, fallback):
    events = [{"effective_t": 20.0, "sign_id": "sign_19",
               "old_target": "exit_s0", "new_target": "exit_e1"}]
    result = label_person_response(
        _person(read=-1, change=-1), [_row(20.2, _person(target="exit_e1", read=read, fallback=fallback))],
        events, 20.0)
    assert result["direct"] is False
    assert result["direct_known"] is True


def test_response_before_evacuation_remains_positive_but_evidence_free_exit_is_unknown():
    events = [{"effective_t": 20.0, "sign_id": "sign_19",
               "old_target": "exit_s0", "new_target": "exit_e1"}]
    current = _person(read=-1, change=-1)
    responded = label_person_response(current, [_row(20.2, _person(target="exit_e1")), _row(30.0)], events, 20.0)
    assert responded["direct"] is True
    missing = label_person_response(current, [_row(30.0)], events, 20.0)
    assert missing["direct"] is False
    assert missing["direct_known"] is False
    assert missing["reason"] == "left_observation_before_evidence"


def test_same_sign_multiple_events_are_distinguished_by_event_time():
    events = [
        {"effective_t": 20.0, "sign_id": "sign_19", "old_target": "exit_s0", "new_target": "exit_e1"},
        {"effective_t": 40.0, "sign_id": "sign_19", "old_target": "exit_e1", "new_target": "exit_s0"},
    ]
    current = _person(target="exit_e1", read=-1, change=-1)
    future = _person(target="exit_s0", read=40.1, change=41.0)
    result = label_person_response(current, [_row(41.0, future)], events, 41.0)
    assert result["direct"] is True
    assert result["remaining_response_delay"] == 0.0
    assert result["event_response_delay"] == 1.0


def test_missing_change_evidence_is_unknown_but_stable_person_is_negative():
    events = [{"effective_t": 20.0, "sign_id": "sign_19",
               "old_target": "exit_s0", "new_target": "exit_e1"}]
    current = _person(read=-1, change=-1)
    changed = _person(target="exit_e1", read=-1, change=-1)
    result = label_person_response(current, [_row(20.2, changed)], events, 20.0)
    assert result["direct_known"] is False
    stable = label_person_response(current, [_row(20.2, current)], events, 20.0)
    assert stable["direct_known"] is True
    assert stable["direct"] is False


def test_label_summary_reports_censoring_coverage():
    import numpy as np
    samples = {
        "seed": np.asarray([0, 0, 0]), "family": np.asarray([0, 0, 0]),
        "family_names": ["single"], "direct": np.asarray([1, 0, 0]),
        "direct_known": np.asarray([True, True, False]),
        "eligible": np.asarray([True, False, False]),
        "no_contact": np.asarray([False, True, False]),
    }
    summary = summarise_labels(samples)
    row = summary["seed=0|family=single"]
    assert row["count"] == 3
    assert row["direct_known"] == 2
    assert row["unknown_direct"] == 1
    assert row["direct"] == 1
    assert row["known_coverage"] == pytest.approx(2.0 / 3.0)


def _loss_batch():
    return {
        "destination": torch.zeros(2, dtype=torch.long),
        "switch": torch.zeros(2), "direct": torch.zeros(2),
        "direct_known": torch.tensor([True, False]),
        "remaining_delay": torch.tensor([0.5, 100.0]),
    }


def test_unknown_direct_is_censored_and_nonresponder_delay_is_masked():
    output = {
        "destination_logits": torch.zeros(2, 6), "switch_logits": torch.zeros(2),
        "direct_logits": torch.zeros(2), "remaining_delay": torch.tensor([1.0, 3.0]),
    }
    batch = _loss_batch()
    batch["direct"][0] = 1.0
    losses = person_loss(output, batch, response_weight=0.0)
    assert losses["direct"].item() == pytest.approx(-np.log(0.5), rel=1e-5)
    assert losses["delay"].item() == pytest.approx((1.0 - 0.5 / 30.0) ** 2, rel=1e-5)


def test_horizon_changes_person_prediction_and_best_state_is_restored():
    model = PersonResponseMLP(input_dim=48, hidden=8)
    x = torch.zeros(1, 48)
    horizon_index = 33
    with torch.no_grad():
        first = model(x)["direct_logits"]
        x[0, horizon_index] = 1.0
        second = model(x)["direct_logits"]
    assert not torch.equal(first, second)
    rng = np.random.default_rng(3)
    data = {
        "X": rng.normal(size=(8, 48)).astype(np.float32),
        "destination": np.zeros(8, dtype=np.int64), "switch": np.zeros(8),
        "direct": np.asarray([1, 0, 0, 0, 1, 0, 0, 0]),
        "direct_known": np.ones(8, dtype=bool),
        "remaining_delay": np.asarray([1, 0, 0, 0, 2, 0, 0, 0]),
    }
    result = train_person_model(data, data, {"epochs": 3, "hidden": 8, "batch_size": 4, "seed": 0})
    assert result["epoch"] == int(np.argmin([row["val_loss"] for row in result["history"]]))
    for key, value in result["model"].state_dict().items():
        assert torch.equal(value, result["state_dict"][key])


def test_eligible_baseline_and_unknown_excluded_from_person_metrics():
    samples = {
        "destination": np.zeros(2, dtype=int), "switch": np.zeros(2),
        "direct": np.asarray([1, 0]), "direct_known": np.asarray([True, False]),
        "eligible": np.asarray([True, False]), "no_contact": np.asarray([False, True]),
        "remaining_delay": np.asarray([1.0, 0.0]), "event_delay": np.asarray([2.0, 0.0]),
        "seed": np.zeros(2, dtype=int), "family": np.zeros(2, dtype=int),
        "family_names": ["single"], "requested_horizon": np.ones(2),
    }
    scores = {
        "destination": np.tile([1, 0, 0, 0, 0, 0], (2, 1)),
        "switch": np.zeros(2), "direct": np.asarray([0.9, 1.0]),
        "remaining_delay": np.asarray([1.0, 50.0]),
    }
    metrics = evaluate_person(samples, scores)
    assert metrics["overall"]["direct_f1"] == 1.0
    assert metrics["overall"]["direct_count"] == 1
    assert metrics["overall"]["delay_mae"] == 0.0
    baseline = evaluate_person(samples, eligible_rule_scores(samples))
    assert baseline["overall"]["direct_f1"] == 1.0


def test_person_metrics_expose_destination_response_mechanisms():
    samples = {
        "destination": np.asarray([1, 1]), "current_target": np.zeros(2, dtype=int),
        "switch": np.ones(2), "direct": np.ones(2),
        "direct_known": np.ones(2, dtype=bool), "future_active": np.asarray([True, False]),
        "eligible": np.asarray([True, False]), "no_contact": np.zeros(2, dtype=bool),
        "remaining_delay": np.asarray([1.0, 3.0]), "event_delay": np.asarray([2.0, 4.0]),
        "seed": np.zeros(2, dtype=int), "family": np.zeros(2, dtype=int),
        "family_names": ["event"], "requested_horizon": np.full(2, 0.5),
    }
    destination = np.zeros((2, 6)); destination[0, 1] = 1.0; destination[1, 4] = 1.0
    scores = {
        "destination": destination, "switch": np.asarray([1.0, 0.0]),
        "direct": np.asarray([0.9, 0.8]), "remaining_delay": np.asarray([0.5, 2.0]),
    }
    metrics = evaluate_person(samples, scores)
    result = metrics["overall"]
    assert result["responder_destination_accuracy"] == 0.5
    assert result["responder_destination_count"] == 2
    assert result["direct_destination_consistency"] == 0.5
    assert result["direct_destination_consistency_count"] == 2
    assert result["delay_count"] == 2
    assert result["delay_mae"] == pytest.approx(0.75)
    assert result["active_delay_count"] == 1
    assert result["active_delay_mae"] == pytest.approx(0.5)
    assert metrics["not_eligible"]["count"] == 1
    assert metrics["not_eligible"]["direct_positives"] == 1
