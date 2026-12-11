import numpy as np

from station_rl.intent_response_eval import (
    evaluate_predictions,
    mechanism_verdict,
    persistence_scores,
)


def _samples():
    return {
        "destination": np.array([1, 2, 3, 4]),
        "switch": np.array([0, 1, 1, 0], dtype=np.float32),
        "current_target": np.array([1, 2, 2, 4]),
        "arm": np.array(["single_c0", "single_c0", "multi_c0", "multi_c0"]),
        "responded": np.array([False, True, True, False]),
        "horizon": np.array([0.5, 0.5, 0.5, 0.5]),
    }


def test_persistence_has_zero_switch_f1():
    samples = _samples()
    destination_scores, switch_scores = persistence_scores(samples)
    assert np.allclose(switch_scores, 0.0)
    metrics = evaluate_predictions(samples, destination_scores, switch_scores)
    assert metrics["overall"]["switch_f1"] == 0.0
    assert metrics["overall"]["accuracy"] == 0.75


def test_mechanism_requires_better_than_persistence_not_zero_switch():
    samples = _samples()
    perfect = np.eye(6)[samples["destination"]]
    switch = samples["switch"]
    metrics = evaluate_predictions(samples, perfect, switch)
    persistence = evaluate_predictions(samples, *persistence_scores(samples))
    verdict = mechanism_verdict(metrics, persistence)
    assert verdict["pass"]
    no_switch = evaluate_predictions(samples, perfect, np.zeros_like(switch))
    assert not mechanism_verdict(no_switch, persistence)["pass"]
    partial = evaluate_predictions(samples, perfect, np.array([0.0, 1.0, 1.0, 0.0]))
    assert mechanism_verdict(partial, persistence)["pass"]
    assert "multi_c0" in metrics
    assert "responded" in metrics
