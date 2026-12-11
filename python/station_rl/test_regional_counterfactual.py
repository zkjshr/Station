import numpy as np
import pytest

from tools.eval_regional_counterfactual import evaluation_provenance, summarize_effect_records


def test_effect_summary_compares_against_zero_action_effect():
    records = [{
        "true_count": np.asarray([1.0, -1.0]), "predicted_count": np.asarray([0.5, -0.5]),
        "true_density": np.asarray([0.2, -0.2]), "predicted_density": np.asarray([0.1, -0.1]),
        "true_destination": np.asarray([[1.0, 0.0], [0.0, 1.0]]),
        "predicted_destination": np.asarray([[0.5, 0.0], [0.0, 0.5]]),
        "horizon": 0.5, "source": 0,
    }]
    result = summarize_effect_records(records)["overall"]
    assert result["count_effect_error_ratio"] == pytest.approx(0.5)
    assert result["density_effect_error_ratio"] == pytest.approx(0.5)
    assert result["destination_effect_error_ratio"] == pytest.approx(0.5)
    assert result["effect_magnitude_ratio"] == pytest.approx(0.5)
    assert result["pairs"] == 1


def test_counterfactual_provenance_contains_code_hashes_and_command():
    result = evaluation_provenance()
    assert result["command"]
    assert len(result["code_sha256"]["tools/eval_regional_counterfactual.py"]) == 64
    assert len(result["code_sha256"]["python/station_rl/test_regional_counterfactual.py"]) == 64


def test_effect_records_remove_unassigned_people_from_destination_truth():
    from tools.eval_regional_counterfactual import _records

    data = {"group_exit_count": np.asarray([2, 2]), "group_requested_horizon": np.asarray([0.5, 0.5]),
            "group_source": np.asarray([0, 1]), "group_grid_nx": np.ones(2, dtype=int),
            "group_grid_cell": np.ones(2), "group_grid_ox": np.zeros(2), "group_grid_oz": np.zeros(2)}
    for group, unassigned in [(0, 0.0), (1, 0.5)]:
        data[f"group_area_{group}"] = np.asarray([25.0], dtype=np.float32)
        data[f"group_future_{group}"] = np.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.08]], dtype=np.float32)
        data[f"group_future_unassigned_{group}"] = np.asarray([unassigned], dtype=np.float32)
        data[f"group_signs_{group}"] = np.zeros((1, 4), dtype=np.float32)
        data[f"group_exits_{group}"] = np.zeros((2, 2), dtype=np.float32)
    predictions = {0: data["group_future_0"], 1: data["group_future_1"]}
    record = _records(data, [(0, 1)], predictions)[0]
    assert np.array_equal(record["true_destination"], np.asarray([[1.0, 0.0]]))


def test_second_event_pairs_include_source_scenario_and_exact_state():
    from tools.eval_second_event_source_eligible import second_event_pairs

    data = {"source_files": np.asarray([
        "root/sequential_different/multi_seq/first_only/seed17_rep0_t120.jsonl",
        "root/sequential_different/multi_seq/intervention/seed17_rep0_t120.jsonl",
        "root/sequential_reverse/multi_seq/first_only/seed17_rep0_t120.jsonl",
        "root/sequential_reverse/multi_seq/intervention/seed17_rep0_t120.jsonl"]),
        "group_source": np.arange(4), "group_seed": np.full(4, 17),
        "group_family": np.zeros(4, dtype=int), "group_current_t": np.full(4, 36.0),
        "group_requested_horizon": np.full(4, 0.5), "group_layout_id": np.zeros(4, dtype=int),
        "group_spawn_id": np.zeros(4, dtype=int), "group_replica": np.zeros(4, dtype=int),
        "group_arm": np.arange(4), "arm_names": np.asarray(["first_only", "intervention", "first_only", "intervention"])}
    for group in range(4):
        data[f"group_current_{group}"] = np.asarray([[float(group >= 2)]], dtype=np.float32)
    assert second_event_pairs(data) == [(1, 0), (3, 2)]


def test_static_pairs_include_normalized_episode_path_for_multi_scenarios():
    from station_rl.regional_field_eval import static_pair_indices

    data = {"source_files": np.asarray([
        "root/scenario_a/multi_seq/static/seed7_rep0.jsonl",
        "root/scenario_a/multi_seq/intervention/seed7_rep0.jsonl",
        "root/scenario_b/multi_seq/static/seed7_rep0.jsonl",
        "root/scenario_b/multi_seq/intervention/seed7_rep0.jsonl"]),
        "group_source": np.arange(4), "group_seed": np.full(4, 7),
        "group_family": np.zeros(4, dtype=int), "group_current_t": np.full(4, 10.0),
        "group_requested_horizon": np.full(4, 1.0), "group_horizon": np.ones(4),
        "group_layout_id": np.zeros(4, dtype=int), "group_spawn_id": np.zeros(4, dtype=int),
        "group_replica": np.zeros(4, dtype=int), "group_arm": np.arange(4),
        "arm_names": np.asarray(["static", "intervention", "static", "intervention"])}
    assert static_pair_indices(data) == {1: 0, 3: 2}
