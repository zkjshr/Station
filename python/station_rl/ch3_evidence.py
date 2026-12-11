"""第三章主线证据的机器校验，不把归档变量当成主创新证据。"""
from __future__ import annotations

import math

from station_rl.mainline_metrics import CELLS, SEEDS, seed_stats

_FORBIDDEN = {"compliance", "behavior_inheritance", "model_search",
              "optimal_search", "dynamic_scheduling"}


def _finite_tree(value, path="root"):
    if isinstance(value, dict):
        for key, item in value.items():
            _finite_tree(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _finite_tree(item, f"{path}[{i}]")
    elif isinstance(value, (float, int)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ValueError(f"{path} 含非有限值")


def _check_stats(metrics, key):
    values = metrics[key]
    expected = seed_stats(values)
    actual = metrics.get(key + "_stats")
    if not actual:
        raise ValueError(f"{key} 缺少逐种子统计")
    for field in ("n", "mean", "median", "sd"):
        if actual[field] != expected[field] and not math.isclose(
                actual[field], expected[field], abs_tol=1e-9):
            raise ValueError(f"{key} 的 {field} 与逐种子原始值不一致")
    if len(actual["ci95"]) != 2 or any(
            not math.isclose(a, b, abs_tol=1e-9)
            for a, b in zip(actual["ci95"], expected["ci95"])):
        raise ValueError(f"{key} 的 95% CI 与逐种子原始值不一致")


def _finite_number(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 缺失或不是数值") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} 不是有限数")
    return value


def _horizon_h_star(rows, alpha=0.25):
    """rows 为按 h 升序的逐视界记录，每行含五种子 cum_mse/cum_var/relative_mse 数组。

    返回每个种子的保守前缀 H*：cum_mse < alpha·cum_var 的最长前缀步数，
    与 mainline_metrics.conservative_cell_metrics 同口径，验收时不信任自报 H*。
    """
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("缺少逐 h 误差，无法重算 H*")
    h_star = [0] * len(SEEDS)
    passing = [True] * len(SEEDS)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("逐 h 误差记录必须是对象")
        arrays = {}
        for key in ("cum_mse", "cum_var", "relative_mse"):
            values = row.get(key)
            if not isinstance(values, (list, tuple)) or len(values) != len(SEEDS):
                raise ValueError(f"逐 h {key} 必须是五种子数组")
            arrays[key] = values
        for i in range(len(SEEDS)):
            mse = _finite_number(arrays["cum_mse"][i], "逐 h cum_mse")
            var = _finite_number(arrays["cum_var"][i], "逐 h cum_var")
            reported = _finite_number(arrays["relative_mse"][i], "逐 h 自报相对误差")
            expected = mse / max(var, 1e-12)
            if not math.isclose(expected, reported, rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError("相对误差与 cum_mse/cum_var 不一致")
            if passing[i]:
                if mse < alpha * max(var, 1e-12):
                    h_star[i] += 1
                else:
                    passing[i] = False
    return h_star


def targets_met(summary):
    """主门(2026-10-28 用户批准换读出): train/P 的**累计出口吞吐**保守 H*
    五种子中位数 ≥5 且 95% CI 下界 >0,另保留 P 的 inv_acc 机制检查 ≥0.45。
    出口吞吐是论文与反事实实际消费的态势读数;reward 读出按
    reward_gate_feasibility.json 的信息地板结论只作附加诊断,不进门。"""
    for cell in ("train", "P"):
        rows = summary["per_cell"][cell].get("exit_per_h")
        if not rows:
            return False
        values = _horizon_h_star(rows)
        stats = seed_stats(values)
        if stats["median"] < 5 or stats["ci95"][0] <= 0:
            return False
    return summary["per_cell"]["P"]["inv_acc_stats"]["mean"] >= 0.45


def _check_acceptance(summary):
    actual = targets_met(summary)
    acceptance = summary.get("acceptance")
    if not isinstance(acceptance, dict):
        raise ValueError("缺少 acceptance 验收状态")
    expected_mode = "acceptance" if actual else "negative_diagnostic"
    if acceptance.get("targets_met") is not actual or acceptance.get("mode") != expected_mode:
        raise ValueError("acceptance 与实际指标不一致")
    return actual


def _check_model_manifest(summary):
    manifest = summary.get("model_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("模型清单必须为对象，不能只给路径字符串")
    if summary.get("artifact_verified") is not True:
        raise ValueError("checkpoint/metrics 的 artifact 哈希尚未完成校验")
    if manifest.get("model_prefix") != summary.get("model_prefix"):
        raise ValueError("模型清单 prefix 与汇总不一致")
    per_seed = manifest.get("per_seed", {})
    if set(per_seed) != {str(seed) for seed in SEEDS}:
        raise ValueError("模型清单缺少指定训练种子")
    checkpoint_hashes = []
    for seed in SEEDS:
        row = per_seed[str(seed)]
        provenance = row.get("provenance", {})
        if provenance.get("seed") != seed or int(provenance.get("steps", 0)) <= 0:
            raise ValueError(f"seed {seed} 的训练溯源不完整")
        for key in ("checkpoint_sha256", "source_metrics_sha256",
                    "conservative_metrics_sha256"):
            if not row.get(key):
                raise ValueError(f"seed {seed} 缺少 {key}")
        checkpoint_hashes.append(row["checkpoint_sha256"])
    if len(set(checkpoint_hashes)) != len(SEEDS):
        raise ValueError("checkpoint 哈希不能证明是五个不同训练模型")


def _check_required_outputs(summary):
    flags = summary.get("model_flags", {})
    if not flags.get("dens_recon"):
        raise ValueError("最终模型缺少密度读出头")
    if not flags.get("exit_head"):
        raise ValueError("最终模型缺少出口读出头")
    if flags.get("evaluation_protocol") != "fixed_conservative_lower_bound":
        raise ValueError("最终证据未使用保守协议")
    if not math.isclose(float(flags.get("evaluation_alpha", -1)), 0.25, abs_tol=1e-12):
        raise ValueError("保守协议 alpha 必须为 0.25")
    if flags.get("noise_floor_estimated") is not False:
        raise ValueError("不得把不可估的噪声下界写成已测")
    baselines = summary.get("baselines", {})
    if set(baselines) != set(CELLS):
        raise ValueError("train/P/L_geom/L_scale/LP 基线不完整")
    for cell in CELLS:
        persistence = baselines[cell].get("persistence", {})
        if (persistence.get("horizon_macro_steps") != [1, 3, 9]
                or persistence.get("horizon_sim_s") != [6, 18, 54]):
            raise ValueError(f"{cell} 基线缺少 1/3/9 宏步同口径结果")
        if _finite_number(baselines[cell].get("sfpe", {}).get("rmse"),
                          f"{cell} SFPE") < 0:
            raise ValueError(f"{cell} SFPE 不能为负")
    state = summary.get("state_metrics", {})
    if set(state) != {str(seed) for seed in SEEDS}:
        raise ValueError("五种子态势读数不完整")
    state_stats = summary.get("state_stats", {}).get("per_cell")
    if not state_stats:
        raise ValueError("缺少五种子态势统计")
    split = summary.get("layout_split", {})
    seen = set(split.get("seen", []))
    geom = set(split.get("heldout_geom", []))
    scale = set(split.get("heldout_scale", []))
    if seen & (geom | scale):
        raise ValueError("训练与留出布局泄漏")
    expected = {"train": seen, "P": seen, "L_geom": geom,
                "L_scale": scale, "LP": geom | scale}
    from pathlib import Path
    for seed in SEEDS:
        cells = state[str(seed)].get("cells", {})
        if set(cells) != set(CELLS):
            raise ValueError(f"seed {seed} 的态势读数缺少评估格")
        for cell, metrics in cells.items():
            for key in ("density_r2_h9_median", "density_rmse_h9_median",
                        "queue_rmse_h9_median", "evac_corr_median",
                        "evac_rel_dev_median_pct", "mass_resid_median_pct"):
                _finite_number(metrics.get(key), f"seed {seed} {cell} {key}")
            rows = metrics.get("layout_metrics", [])
            names = [Path(row["layout"]).name for row in rows]
            if len(names) != len(set(names)) or set(names) != expected[cell]:
                raise ValueError(f"seed {seed} {cell} 的实际布局与 split 不一致")
            if metrics.get("n_layouts") != len(names):
                raise ValueError(f"seed {seed} {cell} 的布局数量不一致")
            stats = state_stats[cell]
            for key in ("density_r2_h9_median", "density_rmse_h9_median",
                        "queue_rmse_h9_median", "evac_corr_median",
                        "evac_rel_dev_median_pct", "mass_resid_median_pct"):
                values = [state[str(s)]["cells"][cell][key] for s in SEEDS]
                _check_stats({"values": values,
                              "values_stats": stats.get(key + "_stats")}, "values")
    _check_model_manifest(summary)


def _check_counterfactual(counterfactual):
    if counterfactual.get("seeds") != list(SEEDS):
        raise ValueError("反事实复核必须包含指定五种子")
    pairs = counterfactual.get("pairs", [])
    if any(not isinstance(row, dict) for row in pairs):
        raise ValueError("反事实配对必须是对象记录")
    required = {"conc@2::conc@6", "conc@6::random", "conc@2::static_nearest"}
    if {row.get("pair") for row in pairs} != required:
        raise ValueError("反事实必须包含三类指定改向")
    if not counterfactual.get("sources"):
        raise ValueError("反事实缺少原始 NPZ 来源")
    for row in pairs:
        if row.get("horizon") != 9 or row.get("initial_state_equal") is not True:
            raise ValueError("反事实视界或初始状态证据不完整")
        if not row.get("replica_key"):
            raise ValueError("反事实缺少 replica 身份")
        if not row.get("layout") or "e" not in row or "replica" not in row:
            raise ValueError("反事实缺少布局/e/replica")
        if row.get("n_valid", 0) + row.get("indeterminate", 0) != len(SEEDS):
            raise ValueError("反事实每个配对必须有五种子记录")
        stats = row.get("direction_match_stats", {})
        if stats.get("n") != row["n_valid"]:
            raise ValueError("反事实方向统计与可判别数量不一致")
        if row["n_valid"] and not 0.0 <= float(stats.get("mean", -1)) <= 1.0:
            raise ValueError("反事实方向一致率无效")
        for key in ("delta_pred_stats", "delta_true_stats"):
            if row.get(key, {}).get("n") != len(SEEDS):
                raise ValueError("反事实流量差缺少五种子统计")


def _check_efficiency(efficiency):
    inference = efficiency.get("inference", {})
    if not inference.get("npz") or not inference.get("npz_sha256"):
        raise ValueError("推理缺少 NPZ 或哈希")
    rows = inference.get("results", [])
    if sorted(int(row.get("batch", 0)) for row in rows) != [1, 8, 32]:
        raise ValueError("实际推理必须包含 batch 1/8/32")
    if _finite_number(inference.get("dyn_steps_per_s"), "动力学吞吐") <= 0:
        raise ValueError("动力学吞吐必须为正")
    for row in rows:
        if not {"density", "exits"}.issubset(row.get("readout_channels", [])):
            raise ValueError("推理读数缺少密度或出口")
        if _finite_number(row.get("full_steps_per_s"), "全读数推理吞吐") <= 0:
            raise ValueError("全读数推理吞吐必须为正")
        if _finite_number(row.get("dyn_steps_per_s"), "逐批动力学吞吐") <= 0:
            raise ValueError("逐批动力学吞吐必须为正")
        workload = row.get("workload")
        if not workload:
            raise ValueError("缺少逐批 episode 工作负载")
        for episode in workload:
            if not episode.get("layout") or _finite_number(
                    episode.get("length"), "episode 长度") <= 0:
                raise ValueError("episode 工作负载不完整")
        if _finite_number(row.get("macro_steps_per_episode"), "episode 宏步数") <= 0:
            raise ValueError("episode 宏步数无效")
    memory = inference.get("memory_by_batch", {})
    if set(memory) != {"1", "8", "32"}:
        raise ValueError("缺少 batch 1/8/32 内存")
    for value in memory.values():
        if _finite_number(value, "峰值内存") <= 0:
            raise ValueError("峰值内存必须为正")
    if not inference.get("memory_source"):
        raise ValueError("缺少内存测量来源")
    baseline = inference.get("sim_baseline")
    if not isinstance(baseline, dict):
        raise ValueError("缺少 Godot 同口径基线")
    if not inference.get("hardware") or inference.get("hardware") != baseline.get("hardware"):
        raise ValueError("推理与 Godot 的硬件口径不一致")
    model_step = _finite_number(inference.get("macro_step_s"), "模型宏步秒数")
    godot_step = _finite_number(baseline.get("macro_step_s"), "Godot 宏步秒数")
    if not math.isclose(model_step, godot_step, abs_tol=1e-9):
        raise ValueError("推理与 Godot 的预测时域口径不一致")
    if _finite_number(baseline.get("macro_steps_per_s"), "Godot 宏步吞吐") <= 0:
        raise ValueError("Godot 宏步吞吐必须为正")
    reset = baseline.get("reset_s")
    if reset is None:
        if not str(baseline.get("reset_note", "")).strip():
            raise ValueError("缺少 Godot 重置耗时或其缺失说明")
    elif _finite_number(reset, "Godot 起点重置耗时") < 0:
        raise ValueError("Godot 起点重置耗时无效")
    if _finite_number(baseline.get("rollout_wall_s"), "Godot 滚动耗时") <= 0:
        raise ValueError("Godot 滚动耗时必须为正")
    if _finite_number(baseline.get("time_l_peak_rss_bytes"), "Godot 峰值内存") <= 0:
        raise ValueError("Godot 峰值内存必须为正")
    if not baseline.get("memory_source"):
        raise ValueError("缺少 Godot 内存来源")
    baseline_horizon = _finite_number(
        baseline.get("macro_steps_per_episode"), "Godot episode 宏步数")
    if inference.get("episode_equivalent") == "matched_rollout_horizon":
        for row in rows:
            if not math.isclose(row["macro_steps_per_episode"], baseline_horizon):
                raise ValueError("episode 工作负载与 Godot 宏步数不一致")
    if _finite_number(efficiency["training_cost"].get("wall_s"), "训练墙钟") <= 0:
        raise ValueError("训练墙钟必须为正")
    if not efficiency["training_cost"].get("log"):
        raise ValueError("缺少训练日志来源")
    data_cost = efficiency["data_cost"]
    if data_cost.get("collection_wall_s") is None and not str(
            data_cost.get("wall_s_note", "")).strip():
        raise ValueError("采集墙钟缺失时必须说明原因")
    if not data_cost.get("logs"):
        raise ValueError("缺少采集日志来源")


def validate_evidence(manifest: dict, summary: dict, require_targets=True) -> dict:
    hashes = manifest.get("data_sha256", {})
    if set(hashes) != set(CELLS) or any(not v.get("sha256") for v in hashes.values()):
        raise ValueError("缺少五格数据哈希")
    if summary.get("seeds") != list(SEEDS):
        raise ValueError("主要证据必须包含 0,5,17,42,888 五种子且顺序一致")
    unknown = set(summary.get("per_cell", {})) - set(CELLS)
    if unknown:
        raise ValueError(f"独立案例不得混入未见布局统计: {sorted(unknown)}")
    if set(summary.get("per_cell", {})) != set(CELLS):
        raise ValueError("缺少 train/P/L_geom/L_scale/LP 评估格")
    forbidden = _FORBIDDEN & set(summary)
    if forbidden:
        raise ValueError(f"服从率/动态调度不得作为第三章主证据: {sorted(forbidden)}")
    if summary.get("heldout_leak") is not False:
        raise ValueError("heldout 泄漏或缺少未泄漏证明")
    if summary.get("teleports") != 0:
        raise ValueError("异常位移/冻结传送必须为零")
    if not summary.get("obs_contract") or any(
            row.get("declared") != row.get("actual")
            for row in summary["obs_contract"]):
        raise ValueError("观测长度声明与实际不一致")
    failures = summary.get("failures")
    if failures is None:
        raise ValueError("缺少失败说明列表")
    for row in failures:
        if not str(row.get("reason", "")).strip():
            raise ValueError("每条失败都必须有失败说明")
    _check_counterfactual(summary.get("counterfactual", {}))
    efficiency = summary.get("efficiency", {})
    if set(efficiency.get("batches", [])) != {1, 8, 32}:
        raise ValueError("效率证据必须含 batch 1/8/32")
    if not isinstance(efficiency.get("data_cost"), dict) or not isinstance(
            efficiency.get("training_cost"), dict):
        raise ValueError("缺少数据采集或训练成本")
    _check_efficiency(efficiency)
    _check_required_outputs(summary)
    for cell in CELLS:
        metrics = summary["per_cell"][cell]
        _check_stats(metrics, "h_star")
        _check_stats(metrics, "inv_acc")
        for key in ("reward_per_h", "exit_per_h"):
            rows = metrics.get(key)
            if not rows:
                raise ValueError(f"{cell} 缺少多步或出口读数")
            for index, row in enumerate(rows):
                _check_stats(row, "relative_mse")
                if key == "exit_per_h":
                    _check_stats(row, "rho_all")
            expected = _horizon_h_star(rows)
            reported = metrics["h_star" if key == "reward_per_h" else "h_star_exit"]
            if expected != reported:
                raise ValueError(f"{cell} 的 H* 与逐 h 误差不一致")
        for key in ("h_star", "h_star_exit"):
            values = metrics.get(key)
            if not isinstance(values, list):
                continue
            for seed, h in zip(SEEDS, values):
                if h < 5 and not any(row.get("seed") == seed and row.get("cell") == cell
                                     and row.get("reason") for row in failures):
                    raise ValueError(f"seed {seed} {cell} 的 {key}<5 缺失败说明")
    actual = _check_acceptance(summary)
    if require_targets and not actual:
        raise ValueError("train/P 的 H* 中位数或 95% CI 下界未达门槛")
    _finite_tree(summary)
    return {"ok": True, "seeds": list(SEEDS), "cells": list(CELLS)}
