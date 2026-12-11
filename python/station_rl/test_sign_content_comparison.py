import json
import os
from pathlib import Path

import numpy as np
import pytest

import tools.run_sign_content_comparison as comparison
from station_rl.layout_encoder import layout_meta, load_layout
from tools.run_sign_content_comparison import (DEFAULT_LAYOUT, DEFAULT_SCENE, ROOT,
                                               assert_matches_expected, ci95,
                                               summarize_schemes, threshold_statistics)


def test_default_scene_is_an_existing_project_resource():
    assert (ROOT / DEFAULT_SCENE).is_file()


def test_ci95_uses_sample_sd_and_df4():
    out = ci95([10, 10, 7, 7, 7])
    assert out["mean"] == pytest.approx(8.2)
    assert out["median"] == 7
    assert out["sample_sd"] == pytest.approx(1.6431676725)
    assert out["df"] == 4
    assert out["t_critical"] == pytest.approx(2.7764451052)
    assert out["ci95"][0] == pytest.approx(6.1597378580)
    assert out["ci95"][1] == pytest.approx(10.2402621420)


def test_ci95_does_not_invent_precision_for_small_samples():
    one = ci95([42])
    assert one["ci95"] is None
    assert one["sample_sd"] is None
    two = ci95([42, 48])
    assert two["df"] == 1
    assert two["t_critical"] == pytest.approx(12.706204736)
    assert two["ci95"][0] < two["mean"] < two["ci95"][1]


def test_expected_meta_rejects_stale_source(tmp_path):
    layout = str(DEFAULT_LAYOUT)
    expected = {"layouts": [layout],
                "metas": [layout_meta(load_layout(layout))],
                "policies": ["rule"],
                "config": {"layouts": [layout], "seed": 42,
                "max_pedestrians": 500, "policies": ["rule"],
                "episodes_per": 1, "T": 200, "action_repeat": 3},
                "cell": "eval_only",
                "comparison_protocol": comparison.comparison_protocol(
                    layout, DEFAULT_SCENE, "rule", 42, 500)}
    path = tmp_path / "scheme_s42.meta.json"
    path.write_text(json.dumps(expected))
    assert_matches_expected(path, layout, "rule", 42, 500)
    expected["config"]["seed"] = 0
    path.write_text(json.dumps(expected))
    with pytest.raises(ValueError, match="meta"):
        assert_matches_expected(path, layout, "rule", 42, 500)


def _write_episode(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    raster = np.zeros((1, 2, 6, 1, 1), dtype=np.float32)
    raster[..., 4, :, :] = 1.0
    raster[0, 1, 0, 0, 0] = seed / 100.0
    exits = np.zeros((1, 2, 16, 5), dtype=np.float32)
    exits[..., :4, 2] = 1.0
    exits[..., :4, 4] = 0.25
    np.savez(path, cells_raster=raster, cells_exits=exits,
             length=np.array([1], dtype=np.int64))
    scheme = path.name.rsplit("_s", 1)[0]
    path.with_suffix(".meta.json").write_text(json.dumps(
        comparison.expected_meta(DEFAULT_LAYOUT, scheme, seed, 500)))


def test_summary_pairs_each_scheme_with_static_baseline_for_same_seed(tmp_path):
    for scheme in ("static_nearest", "balanced"):
        for seed in (0, 5):
            _write_episode(tmp_path / "schemes" / f"{scheme}_s{seed}.npz", seed)
    out = summarize_schemes(tmp_path, ["static_nearest", "balanced"], [0, 5])
    pairing = json.loads((tmp_path / "pairing.json").read_text())
    assert set(pairing) == {
        f"{scheme}:seed{seed}"
        for scheme in ("static_nearest", "balanced") for seed in (0, 5)
    }
    for seed in (0, 5):
        expected = str((tmp_path / "schemes" / f"static_nearest_s{seed}.npz").resolve())
        assert pairing[f"static_nearest:seed{seed}"]["baseline"] == expected
        assert pairing[f"balanced:seed{seed}"]["baseline"] == expected
        assert pairing[f"balanced:seed{seed}"]["other"] == str(
            (tmp_path / "schemes" / f"balanced_s{seed}.npz").resolve())
        assert pairing[f"balanced:seed{seed}"]["same_initial_state"] is True
    assert out["schemes"]["balanced"]["statistics"]["final_people"]["raw"] == [500.0, 500.0]


def test_collect_scheme_normalizes_layout_path_for_metadata(monkeypatch, tmp_path):
    seen = {}

    def fake_collect(out_path, **kwargs):
        seen["layout_paths"] = kwargs["layout_paths"]
        layout = kwargs["layout_paths"][0]
        np.savez(out_path)
        meta = comparison.expected_meta(layout, kwargs["policies"][0],
                                       kwargs["seed"], kwargs["max_pedestrians"])
        (tmp_path / "static_nearest_s0.meta.json").write_text(json.dumps(meta))

    monkeypatch.setattr(comparison, "collect", fake_collect)
    layout = Path(os.path.relpath(DEFAULT_LAYOUT, Path.cwd()))
    comparison.collect_scheme(tmp_path, layout, DEFAULT_SCENE, "static_nearest",
                              0, 500, 4.0, 900.0, 11600)
    assert seen["layout_paths"] == [os.path.abspath(os.fspath(layout))]


def test_threshold_statistics_preserves_right_censoring():
    out = threshold_statistics([42, ">900s", 66, 72, 84])
    assert out["raw"] == [42, ">900s", 66, 72, 84]
    assert out["n_complete"] == 4
    assert out["n_censored"] == 1
    assert out["mean"] is None
    assert out["ci95"] is None
    complete = threshold_statistics([10, 10, 7, 7, 7])
    assert complete["df"] == 4
    assert complete["n_censored"] == 0
    assert complete["ci95"] is not None


def test_summary_requires_protocol_metadata(tmp_path):
    _write_episode(tmp_path / "schemes" / "static_nearest_s0.npz", 0)
    (tmp_path / "schemes" / "static_nearest_s0.meta.json").write_text("{}")
    (tmp_path / "schemes" / "static_nearest_s0.meta.json").unlink()
    with pytest.raises(FileNotFoundError):
        summarize_schemes(tmp_path, ["static_nearest"], [0])


def test_wm_trace_rejects_wrong_seed(tmp_path):
    path = tmp_path / "schemes" / "wm_dynamic_s0.wm_choices.json"
    path.parent.mkdir()
    path.write_text(json.dumps([{"scheme": "wm_dynamic@checkpoint", "seed": 5,
                                 "choices": [{"macro_step": 0}]}]))
    with pytest.raises(ValueError, match="seed"):
        comparison.load_wm_traces(tmp_path, ["wm_dynamic@checkpoint"], [0])


def test_summary_uses_episode_length_for_unreached_thresholds(tmp_path):
    (tmp_path / "schemes").mkdir()
    raster = np.zeros((1, 201, 6, 1, 1), dtype=np.float32)
    raster[..., 4, :, :] = 1.0
    exits = np.zeros((1, 201, 16, 6), dtype=np.float32)
    exits[..., :4, 2] = 1.0
    np.savez(tmp_path / "schemes" / "static_nearest_s0.npz",
             cells_raster=raster, cells_exits=exits,
             length=np.array([150], dtype=np.int64))
    (tmp_path / "schemes" / "static_nearest_s0.meta.json").write_text(json.dumps(
        comparison.expected_meta(DEFAULT_LAYOUT, "static_nearest", 0, 500)))
    out = summarize_schemes(tmp_path, ["static_nearest"], [0])
    metrics = out["schemes"]["static_nearest"]["per_seed"][0]["metrics"]
    assert metrics["time_to_90"] == ">900s"
    assert metrics["curve"]["time_s"][-1] == 900
