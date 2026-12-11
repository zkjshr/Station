import json

import numpy as np
import pytest

from station_rl import wm_benchmark as wb


def test_current_godot_baseline_selects_animation_off_and_requested_peds(tmp_path):
    fn = getattr(wb, "current_godot_baseline", None)
    if fn is None:
        pytest.fail("缺少当前 Godot 基准读取接口")
    path = tmp_path / "godot.json"
    path.write_text(json.dumps([
        {"anim_on": False, "peds": 500, "steps": 126, "wall_s": 55.2},
        {"anim_on": True, "peds": 1000, "steps": 126, "wall_s": 296.7},
        {"anim_on": False, "peds": 1000, "steps": 126, "wall_s": 151.8},
    ]))

    result = fn(str(path), peds=1000)

    assert result["steps_per_s"] == pytest.approx(126 / 151.8)
    assert result["macro_steps_per_s"] == pytest.approx(126 / 151.8 / 3)
    assert result["episodes_per_s"] == pytest.approx(1 / 151.8)
    assert result["sim_seconds_per_s"] == pytest.approx(126 * 2 / 151.8)
    assert result["anim_on"] is False
    assert result["peds"] == 1000


def test_episode_macro_steps_uses_selected_episode_lengths(tmp_path):
    fn = getattr(wb, "episode_macro_steps", None)
    if fn is None:
        pytest.fail("缺少按真实 length 计算 episode 当量的接口")
    path = tmp_path / "lengths.npz"
    np.savez(path, length=np.array([36, 40, 200, 4]))

    result = fn(str(path), [0, 1, 2])

    assert result == pytest.approx(92.0)


def test_bench_without_optional_heads_reports_full_readout_as_unavailable(monkeypatch):
    class DynamicsOnlyWM:
        dens_recon = False
        exit_head = False
        kin_recon = False
        geo_feat = False

        def encode_state(self, sb):
            return object()

        def encode_ctx(self, cb):
            return object(), object()

        def dynamics_step(self, z, c):
            return object()

        def step(self, z, c):
            return z, None, None, None

    monkeypatch.setattr(wb, "load_cells_data", lambda *args, **kwargs: {
        "sel": [0], "actions": np.zeros((1, 1, 1), dtype=np.int64),
    })
    monkeypatch.setattr(wb, "_CellsView", lambda data: lambda row, t: {})
    monkeypatch.setattr(wb, "build_batch", lambda cells, actions, geo=False: ({}, {}))
    monkeypatch.setattr(wb, "episode_macro_steps", lambda *args: 10.0)

    try:
        result = wb.bench(DynamicsOnlyWM(), "unused.npz", batch=1, steps=2, k=1)
    except AttributeError as exc:
        pytest.fail(f"无附加解码头的模型无法测量: {exc}")

    assert result["readout_channels"] == []
    assert result["full_steps_per_s"] is None
    assert result["full_episodes_per_s"] is None
    assert result["dyn_steps_per_s"] > 0
    assert result["dyn_episodes_per_s"] == pytest.approx(result["dyn_steps_per_s"] / 10)
