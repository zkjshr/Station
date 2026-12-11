import importlib

import pytest

from station_rl import mainline_metrics as mm

CELLS = ("train", "P", "L_geom", "L_scale", "LP")
SEEDS = (0, 5, 17, 42, 888)


def _module():
    try:
        return importlib.import_module("station_rl.ch3_evidence")
    except ImportError as exc:
        pytest.fail(f"缺少证据校验模块: {exc}")


def _efficiency():
    return {"batches": [1, 8, 32],
            "data_cost": {"bytes": 1, "collection_wall_s": None,
                          "wall_s_note": "历史采集未记录统一墙钟",
                          "logs": ["collect.log"]},
            "training_cost": {"wall_s": 1, "hardware": "mini M4",
                              "log": "train.log"},
            "inference": {
                "hardware": "test-hardware", "macro_step_s": 6.0,
                "npz": "data_P.npz", "npz_sha256": "x",
                "dyn_steps_per_s": 100.0,
                "memory_by_batch": {"1": 1, "8": 2, "32": 3},
                "memory_source": "benchmark_memory_summary.json",
                "episode_equivalent": "matched_rollout_horizon",
                "results": [
                    {"batch": batch, "full_steps_per_s": 10.0,
                     "dyn_steps_per_s": 100.0,
                     "readout_channels": ["density", "exits"],
                     "workload": [{"episode": 0, "layout": "a.json", "length": 42}],
                     "macro_steps_per_episode": 42}
                    for batch in (1, 8, 32)
                ],
                "sim_baseline": {"hardware": "test-hardware",
                                 "macro_step_s": 6.0,
                                 "macro_steps_per_s": 0.2,
                                 "macro_steps_per_episode": 42,
                                 "reset_s": 0.1, "rollout_wall_s": 1.0,
                                 "time_l_peak_rss_bytes": 1,
                                 "memory_source": "godot_memory_b1000.json"},
            }}


def _model_manifest():
    return {"model_prefix": "wm_m4_s", "seeds": list(SEEDS),
            "source_models_dir": "models", "derived_models_dir": "models",
            "per_seed": {str(seed): {
                "checkpoint_sha256": f"checkpoint-{seed}",
                "source_metrics_sha256": f"source-{seed}",
                "conservative_metrics_sha256": f"conservative-{seed}",
                "provenance": {"seed": seed, "steps": 10000},
            } for seed in SEEDS}}


def _auxiliary_evidence():
    layout_split = {"seen": ["a.json", "b.json"],
                    "heldout_geom": ["c.json"], "heldout_scale": ["d.json"]}
    baselines = {cell: {"persistence": {
        "horizon_macro_steps": [1, 3, 9], "horizon_sim_s": [6, 18, 54],
    }, "sfpe": {"rmse": 1.0}} for cell in CELLS}
    layouts = {"train": ["a.json", "b.json"], "P": ["a.json", "b.json"],
               "L_geom": ["c.json"], "L_scale": ["d.json"],
               "LP": ["c.json", "d.json"]}
    state, state_stats = {}, {"per_cell": {}}
    for seed in SEEDS:
        cells = {}
        for cell in CELLS:
            rows = [{"layout": layout} for layout in layouts[cell]]
            cells[cell] = {
                "density_r2_h9_median": 0.2, "density_rmse_h9_median": 0.1,
                "queue_rmse_h9_median": 1.0, "evac_corr_median": 0.5,
                "evac_rel_dev_median_pct": 1.0, "mass_resid_median_pct": 2.0,
                "n_layouts": len(rows), "layout_metrics": rows,
                "source_npz": f"{cell}.npz",
            }
        state[str(seed)] = {"cells": cells, "failures": []}
    for cell in CELLS:
        state_stats["per_cell"][cell] = {
            key + "_stats": mm.seed_stats([state["0"]["cells"][cell][key]] * 5)
            for key in ("density_r2_h9_median", "density_rmse_h9_median",
                        "queue_rmse_h9_median", "evac_corr_median",
                        "evac_rel_dev_median_pct", "mass_resid_median_pct")
        }
    return baselines, state, state_stats, layout_split


def _manifest():
    baselines, state, state_stats, _ = _auxiliary_evidence()
    return {"data_sha256": {cell: {"sha256": "x"} for cell in CELLS},
            "baselines": baselines, "state_metrics": state,
            "state_stats": state_stats, "model_manifest": _model_manifest(),
            "obs_contract_declared": [341, 310],
            "obs_contract_source": "tests/test_scene_contract.gd"}


def _counterfactual_evidence():
    pairs = []
    for pair in ("conc@2::conc@6", "conc@6::random", "conc@2::static_nearest"):
        pairs.append({"pair": pair, "layout": "a.json", "e": 0, "replica": 0,
                      "replica_key": "sourceA|a.json|0|0",
                      "horizon": 9, "initial_state_equal": True,
                      "direction_match_stats": mm.seed_stats([1.0] * 5),
                      "delta_pred_stats": mm.seed_stats([10.0] * 5),
                      "delta_true_stats": mm.seed_stats([20.0] * 5),
                      "n_valid": 5, "indeterminate": 0})
    return {"seeds": list(SEEDS), "pairs": pairs,
            "sources": ["train.npz", "P.npz"], "failures": []}


def _summary():
    baselines, state, state_stats, layout_split = _auxiliary_evidence()
    per_cell = {}
    for cell in CELLS:
        h = [5, 5, 5, 5, 5]
        inv = [0.5, 0.5, 0.5, 0.5, 0.5]
        rel = [0.1] * 5
        rho = [0.5] * 5
        per_cell[cell] = {
            "h_star": h, "h_star_stats": mm.seed_stats(h),
            "inv_acc": inv, "inv_acc_stats": mm.seed_stats(inv),
            "h_star_exit": h, "h_star_exit_stats": mm.seed_stats(h),
            "reward_per_h": [{"h": horizon, "cum_mse": rel, "cum_var": [1.0] * 5,
                              "relative_mse": rel, "alpha": 0.25, "ok": True,
                              "noise_floor": None,
                              "relative_mse_stats": mm.seed_stats(rel)}
                             for horizon in range(1, 6)],
            "exit_per_h": [{"h": horizon, "cum_mse": rel, "cum_var": [1.0] * 5,
                            "relative_mse": rel, "alpha": 0.25, "ok": True,
                            "noise_floor": None,
                            "relative_mse_stats": mm.seed_stats(rel),
                            "rho_all": rho, "rho_all_stats": mm.seed_stats(rho)}
                           for horizon in range(1, 6)],
        }
    return {"seeds": list(SEEDS), "per_cell": per_cell,
            "model_prefix": "wm_m4_s", "source_dir": "models",
            "model_flags": {"dens_recon": 1.0, "exit_head": 1.0,
                            "evaluation_alpha": 0.25,
                            "evaluation_protocol": "fixed_conservative_lower_bound",
                            "noise_floor_estimated": False},
            "baselines": baselines, "state_metrics": state, "state_stats": state_stats,
            "model_manifest": _model_manifest(), "artifact_verified": True,
            "layout_split": layout_split,
            "acceptance": {"mode": "acceptance", "targets_met": True},
            "heldout_leak": False,
            "obs_contract": [{"declared": 10, "actual": 10}],
            "teleports": 0, "failures": [],
            "counterfactual": _counterfactual_evidence(),
            "efficiency": _efficiency()}


def test_complete_mainline_evidence_is_accepted():
    ce = _module()
    result = ce.validate_evidence(_manifest(), _summary())
    assert result["ok"] is True
    assert result["seeds"] == list(SEEDS)


def test_missing_seed_is_rejected():
    ce = _module()
    summary = _summary()
    summary["seeds"].pop()
    with pytest.raises(ValueError, match="种子"):
        ce.validate_evidence(_manifest(), summary)


def test_missing_data_hash_is_rejected():
    ce = _module()
    manifest = _manifest()
    del manifest["data_sha256"]["P"]
    with pytest.raises(ValueError, match="哈希"):
        ce.validate_evidence(manifest, _summary())


def test_nonfinite_value_is_rejected():
    ce = _module()
    summary = _summary()
    summary["per_cell"]["P"]["inv_acc"][0] = float("nan")
    with pytest.raises(ValueError, match="有限"):
        ce.validate_evidence(_manifest(), summary)


def test_heldout_leakage_is_rejected():
    ce = _module()
    summary = _summary()
    summary["heldout_leak"] = True
    with pytest.raises(ValueError, match="泄漏"):
        ce.validate_evidence(_manifest(), summary)


def test_nonzero_teleport_is_rejected():
    ce = _module()
    summary = _summary()
    summary["teleports"] = 1
    with pytest.raises(ValueError, match="位移|传送"):
        ce.validate_evidence(_manifest(), summary)


def test_failure_without_explanation_is_rejected():
    ce = _module()
    summary = _summary()
    summary["failures"] = [{"seed": 0, "cell": "train", "h_star": 0}]
    with pytest.raises(ValueError, match="失败说明"):
        ce.validate_evidence(_manifest(), summary, require_targets=False)


def test_independent_mesh_case_is_rejected():
    ce = _module()
    summary = _summary()
    summary["per_cell"]["hongqiao"] = {}
    with pytest.raises(ValueError, match="独立案例"):
        ce.validate_evidence(_manifest(), summary)


def test_compliance_or_optimal_search_is_rejected_as_mainline():
    ce = _module()
    summary = _summary()
    summary["compliance"] = {}
    with pytest.raises(ValueError, match="服从率|调度"):
        ce.validate_evidence(_manifest(), summary)
    summary = _summary()
    summary["optimal_search"] = {}
    with pytest.raises(ValueError, match="服从率|调度"):
        ce.validate_evidence(_manifest(), summary)


def test_h_star_target_is_enforced_not_merely_recorded():
    ce = _module()
    summary = _summary()
    # 主门(2026-10-28 换读出)在累计出口吞吐上;篡改出口读数必须被拒
    summary["per_cell"]["train"]["h_star_exit"] = [4, 4, 4, 4, 4]
    summary["per_cell"]["train"]["h_star_exit_stats"] = mm.seed_stats([4] * 5)
    summary["per_cell"]["train"]["exit_per_h"][-1].update(
        cum_mse=[0.5] * 5, relative_mse=[0.5] * 5, ok=False,
        relative_mse_stats=mm.seed_stats([0.5] * 5))
    with pytest.raises(ValueError, match=r"H\*|h_star_exit|失败说明"):
        ce.validate_evidence(_manifest(), summary)


def test_obs_contract_mismatch_is_rejected():
    ce = _module()
    summary = _summary()
    summary["obs_contract"][0]["actual"] = 11
    with pytest.raises(ValueError, match="观测"):
        ce.validate_evidence(_manifest(), summary)


def test_counterfactual_is_required():
    ce = _module()
    summary = _summary()
    summary["counterfactual"]["pairs"] = [1]
    with pytest.raises(ValueError, match="反事实"):
        ce.validate_evidence(_manifest(), summary)


def test_only_train_and_p_enforce_h_star_target():
    ce = _module()
    summary = _summary()
    # 留出格(L_scale)的读数失败只要带失败说明即接受,不进门
    summary["per_cell"]["L_scale"]["h_star"] = [4] * 5
    summary["per_cell"]["L_scale"]["h_star_stats"] = mm.seed_stats([4] * 5)
    summary["per_cell"]["L_scale"]["reward_per_h"][-1].update(
        cum_mse=[0.5] * 5, relative_mse=[0.5] * 5, ok=False,
        relative_mse_stats=mm.seed_stats([0.5] * 5))
    summary["failures"] = [
        {"seed": seed, "cell": "L_scale", "h_star": 4, "reason": "H*<5"}
        for seed in SEEDS
    ]

    assert ce.validate_evidence(_manifest(), summary)["ok"] is True

    # 但 P 格(门格)的出口读数失败缺说明必须被拒
    summary["per_cell"]["P"]["h_star_exit"] = [4] * 5
    summary["per_cell"]["P"]["h_star_exit_stats"] = mm.seed_stats([4] * 5)
    summary["per_cell"]["P"]["exit_per_h"][-1].update(
        cum_mse=[0.5] * 5, relative_mse=[0.5] * 5, ok=False,
        relative_mse_stats=mm.seed_stats([0.5] * 5))
    with pytest.raises(ValueError, match=r"H\*|失败说明"):
        ce.validate_evidence(_manifest(), summary)


def test_final_model_requires_density_exit_and_horizon_readouts():
    ce = _module()
    for flag, match in (("dens_recon", "密度"), ("exit_head", "出口")):
        summary = _summary()
        summary["model_flags"][flag] = 0.0
        with pytest.raises(ValueError, match=match):
            ce.validate_evidence(_manifest(), summary)
    for key, match in (("reward_per_h", "多步"), ("exit_per_h", "出口")):
        summary = _summary()
        del summary["per_cell"]["train"][key]
        with pytest.raises(ValueError, match=match):
            ce.validate_evidence(_manifest(), summary)


def test_baselines_and_state_metrics_are_required():
    ce = _module()
    summary = _summary()
    del summary["baselines"]["P"]
    with pytest.raises(ValueError, match="基线"):
        ce.validate_evidence(_manifest(), summary)
    summary = _summary()
    del summary["state_metrics"]["0"]
    with pytest.raises(ValueError, match="态势"):
        ce.validate_evidence(_manifest(), summary)


def test_efficiency_requires_matching_inference_and_godot():
    ce = _module()
    summary = _summary()
    del summary["efficiency"]["inference"]["sim_baseline"]
    with pytest.raises(ValueError, match="Godot"):
        ce.validate_evidence(_manifest(), summary)
    summary = _summary()
    summary["efficiency"]["inference"]["hardware"] = "different-hardware"
    with pytest.raises(ValueError, match="硬件"):
        ce.validate_evidence(_manifest(), summary)


def test_h_star_must_match_horizon_errors():
    ce = _module()
    summary = _summary()
    summary["per_cell"]["train"]["reward_per_h"][0].update(
        cum_mse=[0.5, 0.1, 0.1, 0.1, 0.1],
        relative_mse=[0.5, 0.1, 0.1, 0.1, 0.1],
        relative_mse_stats=mm.seed_stats([0.5, 0.1, 0.1, 0.1, 0.1]),
    )
    with pytest.raises(ValueError, match=r"H\*|不一致"):
        ce.validate_evidence(_manifest(), summary)


def test_legacy_protocol_is_rejected():
    ce = _module()
    summary = _summary()
    summary["model_flags"]["evaluation_protocol"] = "legacy_coarse"
    with pytest.raises(ValueError, match="协议"):
        ce.validate_evidence(_manifest(), summary)


def test_negative_acceptance_must_match_actual_metrics():
    ce = _module()
    summary = _summary()
    summary["acceptance"] = {"mode": "negative_diagnostic", "targets_met": False}
    with pytest.raises(ValueError, match="验收|acceptance|不一致"):
        ce.validate_evidence(_manifest(), summary, require_targets=False)


def test_artifact_manifest_and_verification_are_required():
    ce = _module()
    summary = _summary()
    summary["model_manifest"] = "eval/mainline_model_manifest.json"
    with pytest.raises(ValueError, match="清单|哈希|artifact"):
        ce.validate_evidence(_manifest(), summary)
    summary = _summary()
    summary["artifact_verified"] = False
    with pytest.raises(ValueError, match="哈希|校验|artifact"):
        ce.validate_evidence(_manifest(), summary)


def test_counterfactual_requires_three_distinct_types():
    ce = _module()
    summary = _summary()
    summary["counterfactual"]["pairs"] = [summary["counterfactual"]["pairs"][0]] * 3
    with pytest.raises(ValueError, match="三类|反事实"):
        ce.validate_evidence(_manifest(), summary)


def test_sfpe_and_state_stats_are_required():
    ce = _module()
    summary = _summary()
    del summary["baselines"]["train"]["sfpe"]
    with pytest.raises(ValueError, match="SFPE"):
        ce.validate_evidence(_manifest(), summary)
    summary = _summary()
    del summary["state_stats"]
    with pytest.raises(ValueError, match="统计|态势"):
        ce.validate_evidence(_manifest(), summary)


def test_efficiency_requires_workload_and_memory():
    ce = _module()
    summary = _summary()
    del summary["efficiency"]["inference"]["results"][0]["workload"]
    with pytest.raises(ValueError, match="工作负载|episode"):
        ce.validate_evidence(_manifest(), summary)
    summary = _summary()
    del summary["efficiency"]["inference"]["memory_by_batch"]
    with pytest.raises(ValueError, match="内存"):
        ce.validate_evidence(_manifest(), summary)
