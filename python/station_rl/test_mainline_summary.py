import copy
import hashlib
import importlib
import json

import numpy as np
import pytest

from station_rl.test_ch3_evidence import (CELLS, SEEDS, _efficiency, _manifest,
                                         _summary as valid_summary)


def _module():
    try:
        return importlib.import_module("station_rl.mainline_summary")
    except ImportError as exc:
        pytest.fail(f"缺少主线汇总模块: {exc}")


def _raw_cell(metrics, index):
    result = {"h_star": metrics["h_star"][index],
              "h_star_exit": metrics["h_star_exit"][index],
              "exit_rho_final": metrics["exit_per_h"][-1]["rho_all"][index],
              "inv_acc": metrics["inv_acc"][index],
              "action_sensitivity": 0.01, "value_mse": 0.2, "value_var": 0.4}
    for source, target in (("reward_per_h", "per_h"),
                           ("exit_per_h", "exit_per_h")):
        rows = []
        for row in metrics[source]:
            row = dict(row)
            for key in ("cum_mse", "cum_var", "relative_mse", "rho_all"):
                if key in row:
                    row[key] = row[key][index]
            rows.append(row)
        result[target] = rows
    return result


def _models_and_manifest(tmp_path):
    root = tmp_path / "models"
    manifest = _manifest()
    valid = valid_summary()
    for index, seed in enumerate(SEEDS):
        directory = root / f"wm_m4_s{seed}"
        directory.mkdir(parents=True)
        checkpoint = directory / "cell_wm.pt"
        checkpoint.write_bytes(f"checkpoint-{seed}".encode())
        payload = {"flags": copy.deepcopy(valid["model_flags"]),
                   "hist": [{"it": 9999}],
                   "per_cell": {cell: _raw_cell(valid["per_cell"][cell], index)
                                for cell in CELLS}}
        metrics = directory / "metrics.json"
        metrics.write_text(json.dumps(payload))
        provenance = manifest["model_manifest"]["per_seed"][str(seed)]
        provenance["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        provenance["source_metrics_sha256"] = hashlib.sha256(metrics.read_bytes()).hexdigest()
        provenance["conservative_metrics_sha256"] = provenance["source_metrics_sha256"]
    return root, manifest


def _counterfactual():
    pairs = []
    for pair in ("conc@2::conc@6", "conc@6::random", "conc@2::static_nearest"):
        pairs.append({"pair": pair, "layout": "layout_v2.json", "e": 0,
                      "replica": 0, "horizon": 9, "initial_state_equal": True,
                      "replica_key": "sourceA|layout_v2.json|0|0",
                      "direction_match": True,
                      "delta_pred": 10.0, "delta_true": 20.0, "status": "match"})
    return {"horizon_macro_steps": 9, "horizon_sim_s": 54,
            "source_npz": ["train.npz", "P.npz"], "pairs": pairs}


def test_build_summary_produces_machine_validated_evidence(tmp_path):
    ms = _module()
    models, manifest = _models_and_manifest(tmp_path)
    cf = {seed: _counterfactual() for seed in SEEDS}
    split = {"seen": ["a.json", "b.json"], "heldout_geom": ["c.json"], "heldout_scale": ["d.json"]}
    log = tmp_path / "scene.log"
    log.write_text("SCENE_CONTRACT exits=4 signs=13 obs=341\n"
                   "SCENE_CONTRACT exits=9 signs=9 obs=310\n"
                   "RESULT natural_evac teleports=0 failed=false\n")

    result = ms.build_summary(manifest, models, "wm_m4_s", cf, _efficiency(), log, split)

    assert result["seeds"] == list(SEEDS)
    assert result["heldout_leak"] is False
    assert result["teleports"] == 0
    assert result["obs_contract"][0]["declared"] == 341
    assert result["obs_contract"][0]["actual"] == 341
    assert result["counterfactual"]["seeds"] == list(SEEDS)
    assert result["efficiency"]["batches"] == [1, 8, 32]


def test_build_summary_rejects_layout_leakage(tmp_path):
    ms = _module()
    models, manifest = _models_and_manifest(tmp_path)
    cf = {seed: _counterfactual() for seed in SEEDS}
    split = {"seen": ["a.json"], "heldout_geom": ["a.json"], "heldout_scale": []}
    log = tmp_path / "scene.log"
    log.write_text("SCENE_CONTRACT exits=4 signs=13 obs=341\n"
                   "SCENE_CONTRACT exits=9 signs=9 obs=310\n"
                   "RESULT natural_evac teleports=0 failed=false\n")

    with pytest.raises(ValueError, match="泄漏"):
        ms.build_summary(manifest, models, "wm_m4_s", cf, _efficiency(), log, split)


def test_build_summary_loads_evidence_files(tmp_path):
    ms = _module()
    models, manifest = _models_and_manifest(tmp_path)
    baselines = manifest.pop("baselines")
    state = manifest.pop("state_metrics")
    stats = manifest.pop("state_stats")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    for name, payload in (("baselines", baselines), ("state_metrics", state),
                          ("state_stats", stats)):
        (eval_dir / f"{name}.json").write_text(json.dumps(payload))
    manifest["evidence_files"] = {
        key: f"eval/{key}.json" for key in ("baselines", "state_metrics", "state_stats")
    }
    cf = {seed: _counterfactual() for seed in SEEDS}
    split = {"seen": ["a.json", "b.json"], "heldout_geom": ["c.json"],
             "heldout_scale": ["d.json"]}
    log = tmp_path / "scene.log"
    log.write_text("SCENE_CONTRACT exits=4 signs=13 obs=341\n"
                   "SCENE_CONTRACT exits=9 signs=9 obs=310\n"
                   "RESULT natural_evac teleports=0 failed=false\n")

    result = ms.build_summary(manifest, models, "wm_m4_s", cf, _efficiency(), log, split)

    assert result["state_stats"] == stats
    assert result["baselines"] == baselines


def test_build_summary_preserves_state_failures(tmp_path):
    ms = _module()
    models, manifest = _models_and_manifest(tmp_path)
    manifest["state_metrics"]["0"]["failures"] = [
        {"seed": 0, "cell": "train", "layout": "layout_v0.json",
         "reason": "密度无有效有限值"}
    ]
    cf = {seed: _counterfactual() for seed in SEEDS}
    split = {"seen": ["a.json", "b.json"], "heldout_geom": ["c.json"],
             "heldout_scale": ["d.json"]}
    log = tmp_path / "scene.log"
    log.write_text("SCENE_CONTRACT exits=4 signs=13 obs=341\n"
                   "SCENE_CONTRACT exits=9 signs=9 obs=310\n"
                   "RESULT natural_evac teleports=0 failed=false\n")

    result = ms.build_summary(manifest, models, "wm_m4_s", cf, _efficiency(), log, split)

    assert any(row["reason"] == "密度无有效有限值" for row in result["failures"])


def test_build_summary_marks_negative_evidence_without_relaxing_targets(tmp_path):
    ms = _module()
    models, manifest = _models_and_manifest(tmp_path)
    # 三种子 train 的**出口读数**(主门读出)失败使中位数不过门;单种子失败仍应通过。
    for seed in (0, 5, 17):
        path = models / f"wm_m4_s{seed}" / "metrics.json"
        payload = json.loads(path.read_text())
        payload["per_cell"]["train"]["h_star_exit"] = 0
        payload["per_cell"]["train"]["exit_per_h"][0].update(
            cum_mse=0.5, relative_mse=0.5, ok=False)
        path.write_text(json.dumps(payload))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance = manifest["model_manifest"]["per_seed"][str(seed)]
        provenance["source_metrics_sha256"] = digest
        provenance["conservative_metrics_sha256"] = digest
    cf = {seed: _counterfactual() for seed in SEEDS}
    split = {"seen": ["a.json", "b.json"], "heldout_geom": ["c.json"],
             "heldout_scale": ["d.json"]}
    log = _scene_log(tmp_path)

    result = ms.build_summary(manifest, models, "wm_m4_s", cf, _efficiency(),
                              log, split, require_targets=False)

    assert result["acceptance"]["targets_met"] is False
    assert result["acceptance"]["mode"] == "negative_diagnostic"
    assert result["acceptance"]["protocol"]["h_star_min"] == 5
    assert result["acceptance"]["protocol"]["gate_readout"] == "cumulative_exit_throughput"
    assert any(row["seed"] == 0 and row["cell"] == "train"
               for row in result["failures"])


def _scene_log(tmp_path):
    log = tmp_path / "scene.log"
    log.write_text("SCENE_CONTRACT exits=4 signs=13 obs=341\n"
                   "SCENE_CONTRACT exits=9 signs=9 obs=310\n"
                   "RESULT natural_evac teleports=0 failed=false\n")
    return log


def test_build_summary_rejects_checkpoint_hash_mismatch(tmp_path):
    ms = _module()
    models, manifest = _models_and_manifest(tmp_path)
    (models / "wm_m4_s42" / "cell_wm.pt").write_bytes(b"tampered")
    cf = {seed: _counterfactual() for seed in SEEDS}
    split = {"seen": ["a.json", "b.json"], "heldout_geom": ["c.json"],
             "heldout_scale": ["d.json"]}

    with pytest.raises(ValueError, match="哈希"):
        ms.build_summary(manifest, models, "wm_m4_s", cf, _efficiency(),
                         _scene_log(tmp_path), split)


def test_build_model_manifest_hashes_artifacts_and_provenance(tmp_path):
    ms = _module()
    models, manifest = _models_and_manifest(tmp_path)
    out = tmp_path / "model_manifest.json"

    built = ms.build_model_manifest(models, models, "wm_m4_s", out,
                                    training_hardware="test-hw")

    row = built["per_seed"]["42"]
    assert row["provenance"] == {"seed": 42, "steps": 10000}
    assert row["checkpoint_sha256"] == hashlib.sha256(
        (models / "wm_m4_s42" / "cell_wm.pt").read_bytes()).hexdigest()
    assert json.loads(out.read_text(encoding="utf-8"))["seeds"] == list(SEEDS)
    ms.verify_model_artifacts(built, models, "wm_m4_s")


def test_bind_efficiency_pins_npz_and_adds_workload(tmp_path):
    ms = _module()
    # sel 规则与 wm_benchmark 一致(length >= k+1, k=10)：匹配文件 [12, 130]，
    # 干扰文件 [12, 40] 均值不同，必须唯一钉死前者。
    match = tmp_path / "data_P.npz"
    other = tmp_path / "data_train.npz"
    np.savez(match, length=np.array([12, 130]),
             layout_file_per_episode=np.array(["a.json", "b.json"]))
    np.savez(other, length=np.array([12, 40]),
             layout_file_per_episode=np.array(["c.json", "d.json"]))
    efficiency = _efficiency()
    mean_macro = 71.0  # mean([12, 130])
    for row in efficiency["inference"]["results"]:
        row["macro_steps_per_episode"] = mean_macro
    efficiency["inference"]["sim_baseline"] = {
        "hardware": "test-hardware", "macro_step_s": 6.0, "peds": 1000,
        "steps": 126, "wall_s": 152.1, "macro_steps_per_s": 0.2,
        "time_l_peak_rss_bytes": 1, "memory_source": "godot.json"}
    efficiency["data_cost"]["files"] = {
        cell: {"path": f"../runs/{name}", "sha256": f"sha-{cell}"}
        for cell, name in zip(CELLS, ("data_train.npz", "data_P.npz",
                                      "data_L_geom.npz", "data_L_scale.npz",
                                      "data_LP.npz"))}

    bound = ms.bind_efficiency(efficiency, [str(match), str(other)])

    inference = bound["inference"]
    assert inference["npz"].endswith("data_P.npz")
    assert inference["npz_sha256"] == "sha-P"
    batch1 = next(r for r in inference["results"] if r["batch"] == 1)
    assert batch1["workload"] == [{"episode": 0, "layout": "a.json", "length": 12}]
    batch32 = next(r for r in inference["results"] if r["batch"] == 32)
    assert len(batch32["workload"]) == 2
    assert inference["dyn_steps_per_s"] == batch1["dyn_steps_per_s"]
    baseline = inference["sim_baseline"]
    assert baseline["macro_steps_per_episode"] == pytest.approx(42.0)
    assert baseline["rollout_wall_s"] == pytest.approx(152.1)
    assert baseline["reset_s"] is None and baseline["reset_note"]


def test_bind_efficiency_rejects_ambiguous_npz(tmp_path):
    ms = _module()
    a = tmp_path / "a.npz"
    b = tmp_path / "b.npz"
    np.savez(a, length=np.array([12, 130]),
             layout_file_per_episode=np.array(["a.json", "b.json"]))
    np.savez(b, length=np.array([130, 12]),
             layout_file_per_episode=np.array(["c.json", "d.json"]))
    efficiency = _efficiency()
    efficiency["data_cost"]["files"] = {
        "P": {"path": "../runs/a.npz", "sha256": "sha"}}

    with pytest.raises(ValueError, match="钉死"):
        ms.bind_efficiency(efficiency, [str(a), str(b)])
