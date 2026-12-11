import json
from pathlib import Path

import numpy as np
import pytest
import torch

from station_rl.person_transition_data import build_transition_samples
from station_rl.person_transition_eval import _person_layer_gates, evaluate_transition, predict_transition
from station_rl.person_transition_model import PersonTransitionMLP, train_transition_model
import station_rl.person_transition_model as transition_model
from tools.train_person_transition import load_frozen_transition, main

REPO = Path(__file__).resolve().parents[2]


def _mixed_dimension_cache(path, schema_version=3):
    max_signs, max_exits = 3, 3
    sign_counts = [1, 0, 2]
    exit_counts = [2, 3, 0]
    full_people = [2, 1, 2]
    current_targets = [0, 1, -1]
    signs = np.zeros((3, max_signs, 11), dtype=np.float32)
    exits = np.zeros((3, max_exits, 7), dtype=np.float32)
    sign_mask = np.zeros((3, max_signs), dtype=bool)
    exit_mask = np.zeros((3, max_exits), dtype=bool)
    for index, (sign_count, exit_count) in enumerate(zip(sign_counts, exit_counts)):
        sign_mask[index, :sign_count] = True
        exit_mask[index, :exit_count] = True
        if current_targets[index] >= 0:
            exits[index, current_targets[index], 5] = 1.0
    signs[0, 1:] = 1000.0
    exits[0, 2:] = 1000.0
    data = {
        "base": np.zeros((3, 57), dtype=np.float32),
        "signs": signs, "exits": exits, "sign_mask": sign_mask, "exit_mask": exit_mask,
        "sign_count": np.asarray(sign_counts), "exit_count": np.asarray(exit_counts),
        "current_velocity": np.zeros((3, 2), dtype=np.float32),
        "future_velocity": np.zeros((3, 2), dtype=np.float32),
        "current_position": np.asarray([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], dtype=np.float32),
        "future_position": np.asarray([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], dtype=np.float32),
        "destination": np.asarray([0, 2, 3]), "current_target": np.asarray(current_targets),
        "direct": np.asarray([0.0, 1.0, 0.0]), "direct_known": np.ones(3, dtype=bool),
        "future_active": np.ones(3, dtype=bool), "switch": np.asarray([0.0, 1.0, 0.0]),
        "remaining_delay": np.asarray([0.0, 0.5, 0.0]),
        "event_delay": np.asarray([0.0, 1.0, 0.0]),
        "horizon": np.full(3, 0.5, dtype=np.float32),
        "requested_horizon": np.full(3, 0.5, dtype=np.float32),
        "seed": np.asarray([0, 6, 7]), "family": np.zeros(3, dtype=int),
        "arm": np.asarray([1, 0, 1]), "eligible": np.asarray([False, True, False]),
        "no_contact": np.asarray([True, False, True]),
        "person_id": np.zeros(3, dtype=int), "current_t": np.asarray([19.5, 0.0, 20.2]),
        "action_time": np.asarray([-1.0, -1.0, 20.0]),
        "event_index": np.asarray([-1, -1, 0]), "event_count": np.asarray([1, 0, 1]),
        "reason": np.zeros(3, dtype=int), "source": np.asarray([0, 1, 2]),
        "group": np.arange(3, dtype=np.int32), "direction": np.zeros(3, dtype=int),
        "response_event_index": np.asarray([-1, 0, -1]),
        "response_direction": np.asarray([-1, 0, -1]),
        "response_sign_id": np.asarray(["", "sign_16", ""]),
        "feature_names": [f"base_{i}" for i in range(57)],
        "family_names": ["mixed"], "arm_names": ["static", "intervention"],
        "direction_names": ["exit_s0->exit_e1"],
        "source_files": ["synthetic_0", "synthetic_6", "synthetic_7"],
        "reason_names": ["observed_nonresponse"],
        "grid_nx": np.full(3, 2), "grid_nz": np.ones(3),
        "grid_cell": np.full(3, 2.0), "grid_ox": np.zeros(3), "grid_oz": np.zeros(3),
    }
    for group, (sign_count, exit_count, count, target) in enumerate(
            zip(sign_counts, exit_counts, full_people, current_targets)):
        positions = np.asarray([[0.5, 0.5]] * count, dtype=np.float32)
        if count == 2:
            positions[1, 0] = 1.5
        cells = np.zeros((2, exit_count + 4), dtype=np.float32)
        for person in range(count):
            cell = person if count == 2 else 0
            cells[cell, -1] = 0.25
            if 0 <= target < exit_count:
                cells[cell, target] = 1.0
        data[f"group_current_{group}"] = cells
        data[f"group_future_{group}"] = cells.copy()
        data[f"group_area_{group}"] = np.full(2, 4.0, dtype=np.float32)
        data[f"group_exits_{group}"] = np.asarray(
            [[0.5 + 0.5 * exit_index, 0.5] for exit_index in range(exit_count)], dtype=np.float32)
        data[f"group_eval_base_{group}"] = np.zeros((count, 57), dtype=np.float32)
        data[f"group_eval_signs_{group}"] = np.zeros((count, sign_count, 11), dtype=np.float32)
        group_exits = np.zeros((count, exit_count, 7), dtype=np.float32)
        if target >= 0:
            group_exits[:, target, 5] = 1.0
        data[f"group_eval_exits_{group}"] = group_exits
        data[f"group_eval_velocity_{group}"] = np.zeros((count, 2), dtype=np.float32)
        data[f"group_eval_position_{group}"] = positions
        data[f"group_eval_target_{group}"] = np.full(count, target, dtype=np.int32)
    if schema_version == 4:
        data["action_conditioned"] = np.zeros(3, dtype=bool)
    np.savez_compressed(path, **data)
    path.with_suffix(".meta.json").write_text(json.dumps({
        "schema_version": schema_version, "sources": ["synthetic_cache_source"],
        "source_fingerprint": {"sha256": "synthetic_raw", "files": []},
        "horizons": [0.5], "frame_cap": 1, "person_cap": 40,
    }))
    return data


@pytest.mark.parametrize("feature_mode,schema_version", [
    ("person_transition_v2", 3), ("person_transition_event_v1", 4)])
def test_mixed_dimension_cache_trains_reloads_and_evaluates(
        tmp_path, monkeypatch, feature_mode, schema_version):
    cache = tmp_path / "samples.npz"
    data = _mixed_dimension_cache(cache, schema_version=schema_version)
    config = {"epochs": 1, "batch_size": 2, "hidden": 8, "seed": 0}
    checkpoint = train_transition_model(data, data, config)
    assert np.isfinite(checkpoint["best_val_loss"])
    saved = {
        "state_dict": checkpoint["state_dict"],
        "mean": torch.from_numpy(checkpoint["mean"]["base"]),
        "std": torch.from_numpy(checkpoint["std"]["base"]),
        "sign_mean": torch.from_numpy(checkpoint["mean"]["signs"]),
        "sign_std": torch.from_numpy(checkpoint["std"]["signs"]),
        "exit_mean": torch.from_numpy(checkpoint["mean"]["exits"]),
        "exit_std": torch.from_numpy(checkpoint["std"]["exits"]),
        "config": {"hidden": 8, "feature_mode": feature_mode},
        "epoch": checkpoint["epoch"], "best_val_loss": checkpoint["best_val_loss"],
    }
    model_path = tmp_path / "model.pt"
    torch.save(saved, model_path)
    reloaded = PersonTransitionMLP(hidden=8)
    reloaded.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True)["state_dict"])
    first = predict_transition(checkpoint["model"], data, checkpoint["mean"], checkpoint["std"])
    second = predict_transition(reloaded, data, checkpoint["mean"], checkpoint["std"])
    for key in ("destination", "velocity", "position", "active_weight"):
        np.testing.assert_array_equal(first[key], second[key])
    assert first["destination"].shape == (3, 5)
    assert np.all(first["destination"][[0, 2], 2] == 0.0)
    result = evaluate_transition(reloaded, data, checkpoint["mean"], checkpoint["std"])
    assert result["person"]["seed=6"]["count"] == 1
    assert result["person"]["seed=7"]["count"] == 1
    assert result["density"]["model"]["by_phase"]["post"]["all"]["count"] > 0
    assert result["density"]["model"]["by_phase"]["static"]["all"]["count"] > 0
    assert not result["verdict"]["pass"]

    out = tmp_path / "eval"
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(out),
        "--eval-only", "--model", str(model_path), "--no-plot"])
    main()
    written = json.loads((out / "metrics.json").read_text())
    assert written["dataset"]["sources"] == ["synthetic_cache_source"]
    assert written["val"]["person"]["seed=6"]["count"] == 1
    assert written["test"]["person"]["seed=7"]["count"] == 1


def test_multi_event_response_and_contact_share_event_semantics():
    data = build_transition_samples(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(2.0,),
        frame_cap=12, person_cap=40, seeds=[0])
    family = data["family_names"].index("multi_seq")
    positive = (data["family"] == family) & (data["direct"] > 0.5) & data["direct_known"]
    assert positive.any()
    assert not np.any(positive & data["no_contact"])
    assert np.any(data["response_event_index"][positive] < data["event_index"][positive])
    assert "sign_16" in set(data["response_sign_id"][positive])


def test_full_group_boundary_counts_are_separate_from_sampled_counts(tmp_path):
    data = _mixed_dimension_cache(tmp_path / "samples.npz")
    data = {key: (value[:1] if isinstance(value, np.ndarray) and value.ndim > 0
                  and len(value) == 3 else value) for key, value in data.items()}
    data["grid_nx"][0] = 1
    data["grid_nz"][0] = 1
    data["current_velocity"][0] = [3.0, 0.0]
    data["future_velocity"][0] = [3.0, 0.0]
    data["group_eval_velocity_0"][:] = [3.0, 0.0]
    cells = data["group_current_0"][:1].copy()
    cells[0, :2] = data["group_current_0"][:, :2].mean(axis=0)
    cells[0, -1] = 0.5
    data["group_current_0"] = cells
    data["group_future_0"] = cells.copy()
    data["group_area_0"] = np.asarray([4.0], dtype=np.float32)
    model = PersonTransitionMLP(hidden=16)
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    result = evaluate_transition(model, data, mean, std)
    sampled = result["boundary_constraint"]
    full = result["full_group_boundary_constraint"]["overall"]
    assert sampled["scope"] == "sampled_training_people"
    assert sampled["clamped_people"] == len(data["base"])
    assert full["clamped_people"] > sampled["clamped_people"]
    assert full["evaluation_people"] > len(data["base"])
    assert full["max_clamp_distance_m"] >= sampled["max_clamp_distance_m"]


def test_summary_reproduces_frozen_evaluation_and_provenance(tmp_path, monkeypatch):
    from tools.summarize_person_transition import main as summarize_main

    cache = tmp_path / "samples.npz"
    _mixed_dimension_cache(cache)
    model = PersonTransitionMLP(hidden=8)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    torch.save({
        "state_dict": model.state_dict(), "mean": torch.zeros(57), "std": torch.ones(57),
        "sign_mean": torch.zeros(11), "sign_std": torch.ones(11),
        "exit_mean": torch.zeros(7), "exit_std": torch.ones(7),
        "config": {"hidden": 8, "feature_mode": "person_transition_v2"},
        "epoch": 0, "best_val_loss": 0.0,
    }, candidate / "model.pt")
    regression = tmp_path / "regression.log"
    regression.write_text("2 passed, 1 skipped\n")
    out = tmp_path / "summary"
    monkeypatch.setattr("sys.argv", [
        "summarize_person_transition.py", "--data", str(cache),
        "--candidate", f"synthetic={candidate}", "--out", str(out),
        "--original-data", str(cache), "--regression-log", str(regression)])
    summarize_main()
    summary = json.loads((out / "independent_metrics.json").read_text())
    record = summary["candidates"]["synthetic"]
    assert record["independent"]["person"]["seed=6"]["count"] == 1
    assert record["development_val"]["person"]["seed=6"]["count"] == 1
    assert record["development_test"]["person"]["seed=7"]["count"] == 1
    assert "original_val" not in record
    assert record["seed13_targeted_val"] is None
    assert record["evaluation_device"] == "cpu"
    assert record["full_group_boundary"]["overall"]["evaluation_people"] == 5
    assert summary["regression"]["passed"] == 2
    assert summary["regression"]["skipped"] == 1
    assert summary["reproduction"]["mode"] == "frozen_eval_only"
    assert summary["data"]["evaluation_revision"] == 1
    assert "intent_response_data.py" in " ".join(summary["code_sha256"])
    assert "person_response_data.py" in " ".join(summary["code_sha256"])
    assert "person_transition_cache.py" in " ".join(summary["code_sha256"])
    assert "merge_transition_caches.py" in " ".join(summary["code_sha256"])
    assert "response_coverage.py" in " ".join(summary["code_sha256"])
    assert "revise_event_evaluation.py" in " ".join(summary["code_sha256"])
    assert (candidate / "independent_full_eval/metrics.json").is_file()


def test_build_only_writes_cache_without_training_or_model(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    samples = {
        "base": np.zeros((1, 57), dtype=np.float32),
        "signs": np.zeros((1, 0, 11), dtype=np.float32),
        "exits": np.zeros((1, 0, 7), dtype=np.float32),
    }
    monkeypatch.setattr(
        "tools.train_person_transition.build_transition_samples", lambda *args, **kwargs: samples)
    cache = tmp_path / "cache/samples.npz"
    out = tmp_path / "training_output"
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(out),
        "--sources", str(source), "--rebuild", "--build-only"])
    main()
    assert cache.is_file()
    assert json.loads(cache.with_suffix(".meta.json").read_text())["schema_version"] == 3
    assert not out.exists()
    assert not (tmp_path / "model.pt").exists()
    with np.load(cache, allow_pickle=False) as written:
        assert written["signs"].shape == (1, 0, 11)


def test_validation_uses_training_response_weight(tmp_path, monkeypatch):
    import station_rl.person_transition_model as transition_model

    data = _mixed_dimension_cache(tmp_path / "samples.npz")
    actual_loss = transition_model.person_transition_loss
    weights = []

    def observed_loss(output, batch, response_weight=4.0, responded_destination_weight=1.0):
        weights.append(float(response_weight))
        return actual_loss(output, batch, response_weight=response_weight,
                           responded_destination_weight=responded_destination_weight)

    monkeypatch.setattr(transition_model, "person_transition_loss", observed_loss)
    transition_model.train_transition_model(data, data, {
        "epochs": 1, "batch_size": 4, "hidden": 8, "seed": 0,
        "device": "cpu", "responded_weight": 4.0})
    assert weights == [4.0, 4.0]


def test_transition_delay_loss_excludes_unknown_nonresponders_and_inactive():
    output = {
        "destination_logits": torch.zeros(4, 5), "velocity": torch.zeros(4, 2),
        "response_logit": torch.zeros(4),
        "remaining_delay": torch.tensor([1.0, 3.0, 5.0, 7.0]),
    }
    batch = {
        "destination": torch.zeros(4, dtype=torch.long), "velocity": torch.zeros(4, 2),
        "future_active": torch.tensor([True, True, True, False]),
        "response": torch.tensor([1.0, 0.0, 1.0, 1.0]),
        "response_known": torch.tensor([True, True, False, True]),
        "remaining_delay": torch.tensor([0.5, 100.0, 100.0, 100.0]),
    }
    losses = transition_model.person_transition_loss(output, batch, response_weight=0.0)
    assert losses["delay"].item() == pytest.approx(((1.0 - 0.5) / 30.0) ** 2)


def test_transition_delay_prediction_reaches_layered_metrics(tmp_path):
    data = _mixed_dimension_cache(tmp_path / "samples.npz", schema_version=4)
    model = transition_model.PersonTransitionDelayMLP(hidden=8)
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    prediction = predict_transition(model, data, mean, std)
    assert prediction["remaining_delay"].shape == (3,)
    assert np.all(prediction["remaining_delay"] > 0.0)
    result = evaluate_transition(model, data, mean, std)
    assert result["verdict"]["response_delay_modelled"]
    assert result["person"]["overall"]["delay_count"] == 1
    assert result["person"]["overall"]["delay_mae"] == pytest.approx(
        abs(float(prediction["remaining_delay"][1]) - 0.5))


def test_delay_head_cli_trains_saves_and_strictly_reloads(tmp_path, monkeypatch):
    cache = tmp_path / "samples.npz"
    data = _mixed_dimension_cache(cache, schema_version=4)
    data["direct"][:] = 1.0
    data["remaining_delay"][:] = 0.5
    np.savez_compressed(cache, **data)
    out = tmp_path / "delay_model"
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(out),
        "--delay-head", "--epochs", "1", "--batch-size", "4", "--no-plot"])
    main()
    saved, model, mean, std = load_frozen_transition(out / "model.pt")
    assert saved["config"]["feature_mode"] == "person_transition_event_delay_v1"
    assert isinstance(model, transition_model.PersonTransitionDelayMLP)
    with np.load(cache, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    result = evaluate_transition(model, data, mean, std)
    assert result["verdict"]["response_delay_modelled"]
    assert np.isfinite(result["person"]["overall"]["delay_mae"])


def test_delay_head_rejects_non_event_cache(tmp_path, monkeypatch):
    cache = tmp_path / "samples.npz"
    data = _mixed_dimension_cache(cache, schema_version=3)
    data["direct"][:] = 1.0
    np.savez_compressed(cache, **data)
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(tmp_path / "out"),
        "--delay-head", "--epochs", "1", "--no-plot"])
    with pytest.raises(ValueError, match="event-conditioned"):
        main()


def test_ceiling_tie_is_diagnostic_without_relaxing_strict_gate():
    row = {
        "count": 1, "direct_count": 1, "direct_positives": 1, "known_coverage": 1.0,
        "direct_f1": 1.0, "no_contact_count": 0, "no_contact_fpr": 0.0,
        "destination_macro_f1": 0.9,
    }
    person = {"h=1": row}
    persistence = {"h=1": {**row, "destination_macro_f1": 0.8}}
    eligible = {"h=1": {**row}}
    always_no = {"h=1": {**row, "direct_f1": 0.0}}
    layers, _, direct_ok, _ = _person_layer_gates(person, persistence, eligible, always_no)
    assert layers["h=1"]["ceiling_tie"]
    assert not layers["h=1"]["direct_ok"]
    assert not direct_ok


def test_velocity_metrics_split_direct_and_non_direct(tmp_path):
    data = _mixed_dimension_cache(tmp_path / "samples.npz", schema_version=4)
    model = PersonTransitionMLP(hidden=8)
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    result = evaluate_transition(model, data, mean, std)
    assert result["velocity"]["response=direct"]["count"] == 1
    assert result["velocity"]["response=direct|h=0.5"]["count"] == 1
    assert result["velocity"]["response=non_direct"]["count"] == 2
    assert result["velocity"]["response=non_direct|h=0.5"]["count"] == 2


def test_responder_destination_weight_is_masked_and_default_is_legacy():
    output = {
        "destination_logits": torch.tensor([
            [1.0, 2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 2.0, 0.0, 0.0],
            [2.0, 0.0, 1.0, 0.0, 0.0]]),
        "velocity": torch.zeros(3, 2), "response_logit": torch.zeros(3),
    }
    batch = {
        "destination": torch.tensor([1, 2, 0]), "velocity": torch.zeros(3, 2),
        "future_active": torch.ones(3, dtype=torch.bool),
        "response": torch.tensor([1.0, 1.0, 0.0]),
        "response_known": torch.tensor([True, False, True]),
    }
    default = transition_model.person_transition_loss(output, batch, response_weight=0.0)
    weighted = transition_model.person_transition_loss(
        output, batch, response_weight=0.0, responded_destination_weight=8.0)
    values = torch.nn.functional.cross_entropy(
        output["destination_logits"], batch["destination"], reduction="none")
    assert default["destination"].item() == pytest.approx(values.mean().item())
    assert weighted["destination"].item() == pytest.approx(
        ((values * torch.tensor([8.0, 1.0, 1.0])).sum() / 10.0).item())
    assert weighted["response"].item() == pytest.approx(default["response"].item())
    assert weighted["velocity"].item() == pytest.approx(default["velocity"].item())
    assert weighted["delay"].item() == pytest.approx(default["delay"].item())


def test_cli_threads_responder_destination_weight_to_train_and_validation(
        tmp_path, monkeypatch):
    cache = tmp_path / "samples.npz"
    data = _mixed_dimension_cache(cache, schema_version=4)
    data["direct"][:] = 1.0
    np.savez_compressed(cache, **data)
    actual_loss = transition_model.person_transition_loss
    observed = []

    def observed_loss(output, batch, response_weight=4.0, responded_destination_weight=1.0):
        observed.append(float(responded_destination_weight))
        return actual_loss(output, batch, response_weight,
                           responded_destination_weight=responded_destination_weight)

    monkeypatch.setattr(transition_model, "person_transition_loss", observed_loss)
    out = tmp_path / "weighted"
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(out),
        "--responded-destination-weight", "32", "--epochs", "1",
        "--batch-size", "4", "--no-plot"])
    main()
    assert json.loads((out / "config.json").read_text())["responded_destination_weight"] == 32.0
    assert observed == [32.0, 32.0]


def test_coupled_response_probability_uses_destination_switch():
    probabilities = torch.tensor([[0.90, 0.05, 0.03, 0.02]])
    logits = torch.log(probabilities)
    gate = torch.zeros(1)
    with_current = torch.sigmoid(transition_model.coupled_response_logit(
        logits, torch.tensor([[1.0, 0.0]]), gate))
    assert with_current.item() == pytest.approx(0.025)
    without_current = torch.sigmoid(transition_model.coupled_response_logit(
        logits, torch.tensor([[0.0, 0.0]]), gate))
    assert without_current.item() == pytest.approx(0.475)


def test_coupled_response_loss_backpropagates_into_destination():
    logits = torch.log(torch.tensor([[0.80, 0.10, 0.05, 0.05]])).requires_grad_(True)
    response_logit = transition_model.coupled_response_logit(
        logits, torch.tensor([[1.0, 0.0]]), torch.zeros(1))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        response_logit, torch.ones(1))
    loss.backward()
    assert logits.grad[0, 1].item() < 0.0
    assert logits.grad[0, 0].item() > 0.0


def test_coupled_cli_trains_reloads_and_bounds_response_by_switch(tmp_path, monkeypatch):
    cache = tmp_path / "samples.npz"
    data = _mixed_dimension_cache(cache, schema_version=4)
    data["direct"][:] = 1.0
    np.savez_compressed(cache, **data)
    out = tmp_path / "coupled"
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(out),
        "--coupled-response", "--epochs", "1", "--batch-size", "4", "--no-plot"])
    main()
    saved, model, mean, std = load_frozen_transition(out / "model.pt")
    assert saved["config"]["feature_mode"] == "person_transition_event_coupled_v2"
    assert isinstance(model, transition_model.PersonTransitionCoupledMLP)
    assert float(saved["exit_mean"][5]) == 0.0
    assert float(saved["exit_std"][5]) == 1.0
    with np.load(cache, allow_pickle=False) as raw:
        data = {key: raw[key] for key in raw.files}
    prediction = predict_transition(model, data, mean, std)
    flags = data["exits"][..., 5]
    current_stay = (prediction["destination"][:, :-2] * flags).sum(axis=1)
    switch = prediction["destination"][:, :-2].sum(axis=1) - current_stay
    assert np.all(prediction["direct"] <= switch + 1e-5)
    assert not evaluate_transition(model, data, mean, std)["verdict"]["response_delay_modelled"]


def test_coupled_response_and_delay_head_are_mutually_exclusive(tmp_path, monkeypatch):
    cache = tmp_path / "samples.npz"
    _mixed_dimension_cache(cache, schema_version=4)
    monkeypatch.setattr("sys.argv", [
        "train_person_transition.py", "--data", str(cache), "--out", str(tmp_path / "out"),
        "--coupled-response", "--delay-head"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        main()


def test_coupled_v1_checkpoint_retains_legacy_forward_semantics(tmp_path):
    model = transition_model.PersonTransitionCoupledMLP(hidden=8)
    path = tmp_path / "legacy.pt"
    torch.save({
        "state_dict": model.state_dict(), "mean": torch.zeros(57), "std": torch.ones(57),
        "sign_mean": torch.zeros(11), "sign_std": torch.ones(11),
        "exit_mean": torch.zeros(7), "exit_std": torch.ones(7),
        "config": {"hidden": 8, "feature_mode": "person_transition_event_coupled_v1"},
        "epoch": 0, "best_val_loss": 0.0,
    }, path)
    _, loaded, _, _ = load_frozen_transition(path)
    assert isinstance(loaded, transition_model.PersonTransitionCoupledV1MLP)
    logits = torch.log(torch.tensor([[0.90, 0.05, 0.03, 0.02]]))
    legacy = torch.sigmoid(transition_model.legacy_coupled_response_logit(
        logits, torch.tensor([[1.0, 0.0]]), torch.zeros(1)))
    assert legacy.item() == pytest.approx(0.04)
