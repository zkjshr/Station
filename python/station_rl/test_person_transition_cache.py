import json
from pathlib import Path

import numpy as np
import pytest

from station_rl.person_transition_cache import (
    merge_transition_caches,
    revise_event_evaluation_cache,
    transition_cache_content_digests,
    transition_cache_content_sha256,
)
from station_rl.person_transition_data import _response_context, build_transition_samples
from station_rl.intervention_events import response_strata
from station_rl.sign_response import load_rows
from station_rl.person_transition_eval import evaluate_transition
from station_rl.person_transition_model import PersonTransitionMLP
from station_rl.test_person_transition_sets import _mixed_dimension_cache
from tools.merge_transition_caches import main
from tools.train_person_transition import _load_cache, _subset

REPO = Path(__file__).resolve().parents[2]


def test_merge_preserves_per_seed_evaluation_and_explicit_event_split(tmp_path, monkeypatch):
    left_path = tmp_path / "left/samples.npz"
    right_path = tmp_path / "right/samples.npz"
    left_path.parent.mkdir()
    right_path.parent.mkdir()
    left = _mixed_dimension_cache(left_path, schema_version=4)
    right = _mixed_dimension_cache(right_path, schema_version=4)
    right["seed"] = np.asarray([10, 13, 14])
    right["source_files"] = ["synthetic_right_0", "synthetic_right_1", "synthetic_right_2"]
    right["direction_names"] = ["new_direction", "exit_s0->exit_e1"]
    right["direction"] = 1 - right["direction"]
    right["response_direction"] = np.where(
        right["response_direction"] >= 0, 1 - right["response_direction"], -1)
    right["arm_names"] = ["intervention", "static"]
    right["arm"] = 1 - right["arm"]
    roles_path = tmp_path / "roles.json"
    roles_path.write_text(json.dumps({"train": [10, 11, 12], "val": [13], "test": [14]}))
    np.savez_compressed(right_path, **right)
    out = tmp_path / "merged/samples.npz"
    monkeypatch.setattr("sys.argv", [
        "merge_transition_caches.py", "--inputs", str(left_path), str(right_path),
        "--out", str(out), "--seed-roles", str(roles_path)])
    main()
    data = _load_cache(out)
    assert len(data["base"]) == 6
    assert len(np.unique(data["group"])) == 6
    assert np.array_equal(data["seed"], [0, 6, 7, 10, 13, 14])
    assert np.array_equal(data["split"], [0, 1, 2, 0, 1, 2])
    assert np.asarray(data["source_files"])[data["source"]].tolist() == [
        "synthetic_0", "synthetic_6", "synthetic_7",
        "synthetic_right_0", "synthetic_right_1", "synthetic_right_2"]
    assert _subset(data, "train")["seed"].tolist() == [0, 10]
    assert _subset(data, "val")["seed"].tolist() == [6, 13]
    assert _subset(data, "test")["seed"].tolist() == [7, 14]
    model = PersonTransitionMLP(hidden=16)
    mean = {key: np.zeros(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    std = {key: np.ones(data[key].shape[-1]) for key in ("base", "signs", "exits")}
    combined = evaluate_transition(model, data, mean, std)
    separate = evaluate_transition(model, right, mean, std)
    for seed in (10, 13, 14):
        assert combined["person"][f"seed={seed}"] == separate["person"][f"seed={seed}"]
        assert combined["velocity"][f"seed={seed}"] == separate["velocity"][f"seed={seed}"]
        assert combined["density"]["model"]["by_seed"][str(seed)] == separate["density"]["model"]["by_seed"][str(seed)]
        assert combined["full_group_boundary_constraint"]["by_seed"][str(seed)] == separate["full_group_boundary_constraint"]["by_seed"][str(seed)]
    metadata = json.loads(out.with_suffix(".meta.json").read_text())
    assert metadata["schema_version"] == 4
    assert metadata["seed_roles"]["val"] == [13]
    assert len(metadata["input_caches"]) == 2
    assert metadata["rows"] == len(data["base"])


def test_merge_preserves_existing_custom_split_without_new_roles(tmp_path, monkeypatch):
    left_path = tmp_path / "left/samples.npz"
    right_path = tmp_path / "right/samples.npz"
    left_path.parent.mkdir()
    right_path.parent.mkdir()
    left = _mixed_dimension_cache(left_path, schema_version=4)
    right = _mixed_dimension_cache(right_path, schema_version=4)
    left["seed"] = np.full(3, 10)
    left["split"] = np.ones(3, dtype=np.int32)
    np.savez_compressed(left_path, **left)
    right["source_files"] = ["synthetic_right_0", "synthetic_right_1", "synthetic_right_2"]
    np.savez_compressed(right_path, **right)
    out = tmp_path / "merged/samples.npz"
    monkeypatch.setattr("sys.argv", [
        "merge_transition_caches.py", "--inputs", str(left_path), str(right_path),
        "--out", str(out)])
    main()
    merged = _load_cache(out)
    assert merged["split"].tolist() == [1, 1, 1, 0, 1, 2]


def test_merge_rejects_trajectory_split_leakage(tmp_path, monkeypatch):
    left_path = tmp_path / "left/samples.npz"
    right_path = tmp_path / "right/samples.npz"
    left_path.parent.mkdir()
    right_path.parent.mkdir()
    left = _mixed_dimension_cache(left_path, schema_version=4)
    right = _mixed_dimension_cache(right_path, schema_version=4)
    left["split"] = np.asarray([2, 1, 0])
    left["source"] = np.zeros(3, dtype=np.int32)
    left["source_files"] = ["same_trajectory"]
    np.savez_compressed(left_path, **left)
    right["source_files"] = ["synthetic_right_0", "synthetic_right_1", "synthetic_right_2"]
    np.savez_compressed(right_path, **right)
    monkeypatch.setattr("sys.argv", [
        "merge_transition_caches.py", "--inputs", str(left_path), str(right_path),
        "--out", str(tmp_path / "merged/samples.npz")])
    with pytest.raises(ValueError, match="split"):
        main()


def test_seed_roles_cannot_rewrite_original_seed_split(tmp_path):
    left_path = tmp_path / "left/samples.npz"
    right_path = tmp_path / "right/samples.npz"
    left_path.parent.mkdir()
    right_path.parent.mkdir()
    left = _mixed_dimension_cache(left_path, schema_version=4)
    right = _mixed_dimension_cache(right_path, schema_version=4)
    right["source_files"] = ["synthetic_right_0", "synthetic_right_1", "synthetic_right_2"]
    caches = [(data, json.loads(path.with_suffix(".meta.json").read_text()))
              for data, path in ((left, left_path), (right, right_path))]
    with pytest.raises(ValueError, match="seed 6"):
        merge_transition_caches(caches, seed_roles={"train": [6]})


def test_cache_content_digest_is_semantic_and_detects_array_changes(tmp_path):
    first_path = tmp_path / "first/samples.npz"
    second_path = tmp_path / "second/samples.npz"
    first_path.parent.mkdir()
    second_path.parent.mkdir()
    first = _mixed_dimension_cache(first_path, schema_version=4)
    second = _mixed_dimension_cache(second_path, schema_version=4)
    for path, operational_path in ((first_path, "local"), (second_path, "remote")):
        metadata_path = path.with_suffix(".meta.json")
        metadata = json.loads(metadata_path.read_text())
        metadata["input_caches"] = [{"path": operational_path, "sha256": "same_input"}]
        metadata["code_sha256"] = {"operational_path": operational_path}
        metadata["input_cache"] = {"path": operational_path, "content_sha256": "same_input"}
        metadata_path.write_text(json.dumps(metadata))
    assert transition_cache_content_sha256(first_path) == transition_cache_content_sha256(second_path)
    second["current_velocity"][0, 0] = 1.0
    np.savez_compressed(second_path, **second)
    assert transition_cache_content_sha256(first_path) != transition_cache_content_sha256(second_path)
    first_parts = transition_cache_content_digests(first_path)
    second_parts = transition_cache_content_digests(second_path)
    assert first_parts["arrays"] != second_parts["arrays"]
    assert first_parts["metadata"] == second_parts["metadata"]


def test_event_evaluation_revision_only_changes_eligible(tmp_path, monkeypatch):
    data = build_transition_samples(
        [str(REPO / "runs/intervention_matrix_v3")], horizons=(0.5,),
        frame_cap=12, person_cap=10, seeds=[0], event_offsets=(0.0, 0.2),
        allow_event_at_current=True)
    family = data["family_names"].index("time10_single19")
    current_positive = ((data["family"] == family) & data["action_conditioned"]
                        & (data["direct"] > 0.5) & data["direct_known"])
    assert current_positive.any()
    data["eligible"][current_positive] = False
    index = int(np.flatnonzero(current_positive)[0])
    path = str(data["source_files"][int(data["source"][index])])
    rows = load_rows(path)
    current_t = float(data["current_t"][index])
    current = min(rows, key=lambda row: abs(float(row["t"]) - current_t))
    events = current["action_events"]
    person = next(p for p in current["persons"] if int(p["id"]) == int(data["person_id"][index]))
    strata = [response_strata(rows, float(event.get("effective_t", event["t"])),
                              [event["sign_id"]], event["old_target"], event["new_target"])
              for event in events]
    expected = _response_context(person, current["cells"], events, strata, current_t,
                                 condition_on_current=True)["eligible"]
    assert expected
    metadata = {"schema_version": 4, "horizons": [0.5], "event_offsets": [0.0, 0.2],
                "allow_current_event": True,
                "source_fingerprint": {"sha256": "raw", "files": []}}
    revised, revised_metadata = revise_event_evaluation_cache(data, metadata)
    assert revised["eligible"][index]
    for key in ("base", "signs", "exits", "current_velocity", "current_position",
                "destination", "direct", "direct_known", "no_contact", "current_target",
                "response_sign_id", "response_event_index", "action_conditioned", "action_time"):
        np.testing.assert_array_equal(revised[key], data[key], err_msg=key)
    for key in data:
        if key.startswith(("group_current_", "group_future_", "group_eval_")):
            np.testing.assert_array_equal(revised[key], data[key], err_msg=key)
    assert revised_metadata["evaluation_revision"] == 2
    assert revised_metadata["rows"] == len(data["base"])
    assert revised_metadata["source_sign_ids"]
    from tools.revise_event_evaluation import main as revise_main

    input_path = tmp_path / "input/samples.npz"
    input_path.parent.mkdir()
    np.savez_compressed(input_path, **data)
    metadata["sources"] = [str(REPO / "runs/intervention_matrix_v3")]
    input_path.with_suffix(".meta.json").write_text(json.dumps(metadata))
    output_path = tmp_path / "output/samples.npz"
    monkeypatch.setattr("sys.argv", ["revise_event_evaluation.py", "--input", str(input_path),
                                    "--out", str(output_path)])
    revise_main()
    written = _load_cache(output_path)
    np.testing.assert_array_equal(written["eligible"], revised["eligible"])
    assert json.loads(output_path.with_suffix(".meta.json").read_text())["evaluation_revision"] == 2
