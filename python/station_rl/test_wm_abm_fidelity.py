import numpy as np
import pytest

from station_rl.wm_abm_fidelity import (abm_exit_metrics, apply_cohort_conservation,
    assess_fidelity, error_summary, predicted_exit_metrics, rank_groups)


def test_predicted_metrics_align_throughput_to_next_state():
    queue = np.array([[0, 0], [2, 1], [4, 0], [3, 2]], dtype=float)
    throughput = np.array([[10, 5], [20, 5], [10, 10]], dtype=float)
    out = predicted_exit_metrics(queue, throughput, max_ped=50, macro_seconds=6)
    assert out["curve"]["evac_people"] == [0.0, 15.0, 40.0, 60.0]
    assert out["curve"]["time_s"] == [0, 6, 12, 18]
    assert out["time_to_50"] == 12
    assert out["time_to_80"] == 12
    assert out["time_to_90"] == 18
    assert out["final_people"] == 60.0
    assert out["final_ratio"] == pytest.approx(1.2)
    assert out["max_queue_people"] == 4.0
    assert out["exit_hhi"] == pytest.approx(5.0 / 9.0)
    assert out["reached_90"] is True
    assert out["physical_violations"]["negative_queue"] is False
    assert out["physical_violations"]["overevac_people"] == 10.0


def test_predicted_metrics_preserves_censoring_and_negative_queue():
    queue = np.array([[0], [-2], [3]], dtype=float)
    throughput = np.array([[10.0], [30.0]])
    out = predicted_exit_metrics(queue, throughput, max_ped=100, macro_seconds=6)
    assert out["final_people"] == 40.0
    assert out["time_to_50"] == ">12s"
    assert out["time_to_90"] == ">12s"
    assert out["reached_50"] is False and out["reached_90"] is False
    assert out["physical_violations"]["negative_queue"] is True
    assert out["physical_violations"]["max_negative_queue_people"] == 2.0


def test_predicted_metrics_rejects_misaligned_arrays():
    with pytest.raises(ValueError, match="queue/throughput"):
        predicted_exit_metrics(np.zeros((3, 1)), np.zeros((3, 1)))


def _rank_records(scale=1.1):
    records = []
    arms = ["static", "balanced", "rule", "wm", "reverse"]
    true_t90 = [60, 120, 180, 240, ">900s"]
    pred_t90 = [66, 132, 198, 264, ">900s"]
    for i, arm in enumerate(arms):
        truth_q = 10.0 * (i + 1)
        records.append({
            "scenario": "uniform", "seed": 0, "arm": arm,
            "truth": {"time_to_90": true_t90[i], "reached_90": i < 4,
                      "max_queue_people": truth_q,
                      "final_people": 500.0 - 10 * i},
            "pred": {"time_to_90": pred_t90[i], "reached_90": i < 4,
                     "max_queue_people": truth_q * scale,
                     "final_people": 500.0 - 10 * i},
        })
    return records


def test_rank_groups_and_errors_use_within_seed_policy_order():
    records = _rank_records()
    ranking = rank_groups(records)["overall"]
    assert ranking["time_to_90"]["pair_accuracy"] == 1.0
    assert ranking["time_to_90"]["pair_total"] == 10
    assert ranking["time_to_90"]["median_spearman"] == pytest.approx(1.0)
    assert ranking["max_queue_people"]["best_hit_rate"] == 1.0
    errors = error_summary(records)
    assert errors["time_to_90"]["mae"] == pytest.approx(15.0)
    assert errors["time_to_90"]["relative_mae"] == pytest.approx(0.1)
    assert errors["time_to_90"]["censor_agreement"] == 1.0
    assert errors["max_queue_people"]["relative_mae"] == pytest.approx(0.1)
    summary = {"scenarios": {"uniform": {"ranking": ranking, "errors": errors}}}
    assert assess_fidelity(summary)["scenarios"]["uniform"]["gate_pass"] is True


def test_constant_prediction_and_truth_ties_cannot_fake_rank_success():
    records = _rank_records()
    for row in records:
        row["pred"]["max_queue_people"] = 20.0
    records[1]["truth"]["max_queue_people"] = records[0]["truth"]["max_queue_people"]
    ranking = rank_groups(records)["overall"]["max_queue_people"]
    assert ranking["pair_total"] == 9
    assert ranking["pair_accuracy"] == 0.0
    assert ranking["median_spearman"] is None
    errors = error_summary(records)
    summary = {"scenarios": {"uniform": {
        "ranking": {"time_to_90": rank_groups(records)["overall"]["time_to_90"],
                    "max_queue_people": ranking},
        "errors": errors}}}
    assert assess_fidelity(summary)["scenarios"]["uniform"]["gate_pass"] is False


def test_double_censored_truth_pairs_are_not_comparable():
    records = []
    for i in range(5):
        reached = i < 2
        t90 = [60, 120][i] if reached else ">900s"
        records.append({"scenario": "uniform", "seed": 0, "arm": str(i),
                        "truth": {"time_to_90": t90, "reached_90": reached,
                                  "max_queue_people": float(i + 1),
                                  "final_people": 500.0},
                        "pred": {"time_to_90": t90, "reached_90": reached,
                                 "max_queue_people": float(i + 1),
                                 "final_people": 500.0}})
    out = rank_groups(records)["overall"]["time_to_90"]
    assert out["pair_total"] == 7
    assert out["pair_accuracy"] == 1.0


def test_assessment_requires_complete_new_distribution_protocol():
    assert assess_fidelity({"scenarios": {}})["overall_gate_pass"] is False
    records = _rank_records()
    local = {"ranking": rank_groups(records)["overall"],
             "errors": error_summary(records)}
    out = assess_fidelity({"scenarios": {"uniform": local}})
    assert out["scenarios"]["uniform"]["gate_pass"] is True
    assert out["new_distributions_gate_pass"] is False
    assert out["protocol_complete"] is False


def test_all_tied_prediction_cannot_claim_best_or_worst_hit():
    records = _rank_records()
    for row in records:
        row["pred"]["max_queue_people"] = 20.0
    out = rank_groups(records)["overall"]["max_queue_people"]
    assert out["best_hit_rate"] == 0.0
    assert out["worst_hit_rate"] == 0.0


def test_t90_numeric_gate_requires_censor_agreement():
    records = _rank_records()
    for i in (3, 4):
        records[i]["truth"]["time_to_90"] = 240 + 60 * (i - 3)
        records[i]["truth"]["reached_90"] = True
        records[i]["pred"]["time_to_90"] = ">900s"
        records[i]["pred"]["reached_90"] = False
    local = {"ranking": rank_groups(records)["overall"],
             "errors": error_summary(records)}
    assert local["errors"]["time_to_90"]["censor_agreement"] == 0.6
    out = assess_fidelity({"scenarios": {"uniform": local}})
    assert out["scenarios"]["uniform"]["gates"]["t90_censor"] is False
    assert out["scenarios"]["uniform"]["gate_pass"] is False


def test_abm_metrics_exclude_terminal_zero_frame():
    raster = np.zeros((1, 3, 6, 1, 1), dtype=np.float32)
    raster[..., 4, :, :] = 1.0
    exits = np.zeros((1, 3, 16, 6), dtype=np.float32)
    exits[..., 0, 2] = 1.0
    exits[0, 1, 0, 4] = 0.3
    npz = {"length": np.array([2]), "cells_raster": raster,
           "cells_exits": exits}
    out = abm_exit_metrics(npz, max_ped=100)
    assert out["metrics"]["final_people"] == pytest.approx(30.0)
    assert out["metrics"]["last_valid_index"] == 1
    assert out["queue"].shape[0] == 2


def test_cohort_conservation_stops_flow_and_late_ghost_queues():
    queue = np.array([[0.0], [5.0], [100.0], [200.0], [300.0]])
    throughput = np.array([[10.0], [30.0], [20.0], [10.0]])
    q, thr, info = apply_cohort_conservation(queue, throughput, max_ped=50)
    assert thr[:, 0].tolist() == [10.0, 30.0, 10.0, 0.0]
    assert q[:, 0].tolist() == [0.0, 5.0, 10.0, 0.0, 0.0]
    assert info["stopped_step"] == 3
    assert queue[-1, 0] == 300.0 and throughput[-1, 0] == 10.0
    metrics = predicted_exit_metrics(q, thr, max_ped=50)
    assert metrics["final_people"] == 50.0
    assert metrics["physical_violations"]["overevac_people"] == 0.0
    assert metrics["physical_violations"]["negative_queue"] is False


def test_cohort_conservation_clips_and_rescales_queue_to_remaining_people():
    queue = np.array([[0.0, 0.0], [-5.0, 80.0]])
    throughput = np.array([[35.0, 35.0]])
    q, _, info = apply_cohort_conservation(queue, throughput, max_ped=100)
    assert q[1].sum() == pytest.approx(30.0)
    assert q[1, 0] == 0.0 and q[1, 1] == pytest.approx(30.0)
    assert info["queue_rescaled_steps"] == 1


def test_rollout_supports_cohort_arrival_service_on_real_npz():
    from pathlib import Path
    from station_rl.cell_world_model import CellWorldModel
    from station_rl.wm_abm_fidelity import rollout_episode
    path = Path(__file__).resolve().parents[2] / "runs/sign_content_comparison/schemes/static_nearest_s42.npz"
    wm = CellWorldModel(z_dim=64, c_dim=64, exit_head=True,
                        exit_arrivals=True, cohort_dynamics=True)
    wm.max_ped.fill_(500.0)
    out = rollout_episode(wm, path)
    assert np.isfinite(out["throughput"]).all()
    assert out["metrics"]["final_people"] <= 500.001
    assert not out["metrics"]["physical_violations"]["negative_queue"]
    assert out["queue"].shape == (30, 4)
