import copy
import json
from pathlib import Path

import numpy as np
import pytest

from station_rl.spawn_distribution import (build_spawn_layout,
    initial_distribution_metrics, validate_components, write_spawn_layouts)

BASE_PATH = Path(__file__).resolve().parents[2] / "runs/collection_v2/mesh_layout.json"
DOMAIN = [-26.06753, -53.13462, 26.06753, 53.13458]


def _base():
    return json.loads(BASE_PATH.read_text())


def test_spawn_scenarios_preserve_geometry_and_exact_components():
    base = _base()
    original = copy.deepcopy(base)
    expected = {
        "uniform": [("rect", 1.0)],
        "single_peak": [("circle", 0.75), ("rect", 0.25)],
        "dual_peak": [("circle", 0.55), ("circle", 0.30), ("rect", 0.15)],
    }
    for scenario, kinds_weights in expected.items():
        layout = build_spawn_layout(base, scenario)
        assert base == original
        for key in ("floor", "exits", "signs"):
            assert layout[key] == original[key]
        for key in ("hotspot_region", "hotspot_fraction", "hotspot_radius", "background_zone"):
            assert key not in layout
        override = layout["spawn_override"]
        assert override["zones"] == [{"rect": DOMAIN, "weight": 1.0}]
        components = override["components"]
        assert [(c["kind"], c["weight"]) for c in components] == kinds_weights
        for component in components:
            if component["kind"] == "rect":
                assert component["rect"] == DOMAIN
    single = build_spawn_layout(base, "single_peak")["spawn_override"]["components"][0]
    assert single["center"] == [-10.0, -35.0] and single["radius"] == 10.0
    dual = build_spawn_layout(base, "dual_peak")["spawn_override"]["components"]
    assert dual[0]["center"] == [-10.0, -35.0] and dual[0]["radius"] == 9.0
    assert dual[1]["center"] == [10.0, 30.0] and dual[1]["radius"] == 9.0


def test_component_validation_rejects_bad_weights_and_geometry():
    with pytest.raises(ValueError, match="scenario"):
        build_spawn_layout(_base(), "unknown")
    with pytest.raises(ValueError, match="权重"):
        validate_components([{"kind": "rect", "rect": DOMAIN, "weight": 0.5}])
    with pytest.raises(ValueError, match="kind"):
        validate_components([{"kind": "triangle", "weight": 1.0}])
    with pytest.raises(ValueError, match="rect"):
        validate_components([{"kind": "rect", "rect": [0, 0, 0, 1], "weight": 1.0}])
    with pytest.raises(ValueError, match="bounds"):
        validate_components([{"kind": "rect", "rect": [0, 0, 100, 1], "weight": 1.0}],
                            bounds=[-42, -67.5, 42, 67.5])


def test_build_layout_rejects_circle_outside_actual_spawn_domain(monkeypatch):
    monkeypatch.setattr("station_rl.spawn_distribution._components", lambda _: [
        {"kind": "circle", "center": [-20.0, -35.0], "radius": 10.0,
         "weight": 1.0}])
    with pytest.raises(ValueError, match="bounds"):
        build_spawn_layout(_base(), "single_peak")


def test_initial_distribution_metrics_uses_people_and_walkable_cells():
    counts = np.array([[400.0, 50.0], [25.0, 25.0]])
    frame = np.zeros((6, 2, 2), dtype=np.float32)
    frame[0] = counts / (5.0 * 25.0)
    frame[4] = 1.0
    out = initial_distribution_metrics(frame)
    assert out["total_people"] == pytest.approx(500.0)
    assert out["peak_density"] == pytest.approx(16.0)
    assert out["top10_share"] == pytest.approx(0.8)
    assert out["population_hhi"] == pytest.approx(0.655)
    assert out["valid_cells"] == 4
    assert out["occupied_cells"] == 4


def test_distribution_hhi_and_density_use_consistent_valid_mask():
    walkable = np.array([1.0, 0.8, 0.5, 0.5])
    counts = np.array([80.0, 20.0, 100.0, 300.0])
    density = counts / (25.0 * walkable)
    frame = np.zeros((6, 1, 4), dtype=np.float32)
    frame[0, 0] = density / 5.0
    frame[4, 0] = walkable
    out = initial_distribution_metrics(frame)
    assert out["total_people"] == pytest.approx(500.0)
    assert out["valid_total_people"] == pytest.approx(100.0)
    assert out["population_hhi"] == pytest.approx(0.68)
    assert out["effective_cells"] == pytest.approx(1.0 / 0.68)
    assert out["mean_density"] == pytest.approx(2.1)
    assert out["area_weighted_density"] == pytest.approx(100.0 / 45.0)
    assert out["top10_share"] == pytest.approx(0.16)


def test_distribution_metrics_reject_zero_people():
    frame = np.zeros((6, 1, 2), dtype=np.float32)
    frame[4] = 1.0
    with pytest.raises(ValueError, match="total"):
        initial_distribution_metrics(frame)


def test_write_spawn_layouts_creates_three_auditable_files(tmp_path):
    paths = write_spawn_layouts(str(BASE_PATH), str(tmp_path))
    assert set(paths) == {"uniform", "single_peak", "dual_peak"}
    for scenario, path in paths.items():
        assert Path(path).is_file()
        assert json.loads(Path(path).read_text())["name"].endswith(scenario)
