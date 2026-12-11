import math
import statistics

import pytest

from station_rl.tierp_summary import summarize_evaluations


def _evaluation(h_value, h1=0.1, alpha=0.25, tiers=("p3000",)):
    return {
        "protocol": {"alpha": alpha, "k": 10, "n_windows": 4,
                     "n_rows": 0, "seed": 0},
        "tiers": {tier: {"exit_H": h_value, "exit_h1_rel": h1}
                  for tier in tiers},
    }


def test_summary_recomputes_seed_statistics_in_input_order():
    evaluations = {
        42: _evaluation(5, 0.081),
        0: _evaluation(5, 0.153),
        5: _evaluation(0, 0.397),
        17: _evaluation(0, 0.304),
        888: _evaluation(5, 0.173),
    }

    out = summarize_evaluations(evaluations)

    row = out["p3000"]
    assert out["_meta"]["seed_order"] == [42, 0, 5, 17, 888]
    assert out["_meta"]["n_windows"] == 4
    assert out["_meta"]["n_rows"] == 0
    assert out["_meta"]["evaluation_seed"] == 0
    assert row["exit_H_per_seed"] == [5, 5, 0, 0, 5]
    assert row["exit_H_median"] == 5
    assert row["exit_H_mean"] == 3
    half_width = 2.7764451051977987 * statistics.stdev([5, 5, 0, 0, 5]) / math.sqrt(5)
    assert row["exit_H_ci95"] == pytest.approx([3 - half_width, 3 + half_width])
    assert row["h1_rel_per_seed"] == [0.081, 0.153, 0.397, 0.304, 0.173]
    assert row["h1_rel_median"] == 0.173
    assert row["gate_pass"] is False


def test_summary_requires_exactly_five_seeds():
    with pytest.raises(ValueError, match="五个种子"):
        summarize_evaluations({seed: _evaluation(5) for seed in (42, 0, 5, 17)})


def test_summary_rejects_mixed_evaluation_protocols():
    evaluations = {seed: _evaluation(5) for seed in (42, 0, 5, 17)}
    evaluations[888] = _evaluation(5, alpha=0.1)

    with pytest.raises(ValueError, match="协议不一致"):
        summarize_evaluations(evaluations)


def test_summary_rejects_non_target_seed_set():
    evaluations = {seed: _evaluation(10) for seed in (0, 5, 17, 42, 999)}

    with pytest.raises(ValueError, match="0/5/17/42/888"):
        summarize_evaluations(evaluations)


@pytest.mark.parametrize("field,bad_value", [
    ("alpha", 0.1), ("k", 5), ("n_windows", 3), ("n_rows", 16), ("seed", 1),
])
def test_summary_rejects_non_goal_protocol(field, bad_value):
    evaluations = {seed: _evaluation(10) for seed in (0, 5, 17, 42, 888)}
    evaluations[42]["protocol"][field] = bad_value

    with pytest.raises(ValueError, match="协议"):
        summarize_evaluations(evaluations)


def test_summary_rejects_uniform_but_wrong_alpha():
    evaluations = {seed: _evaluation(10, alpha=0.1)
                   for seed in (0, 5, 17, 42, 888)}

    with pytest.raises(ValueError, match="成功门协议"):
        summarize_evaluations(evaluations)
