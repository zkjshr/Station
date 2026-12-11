import copy
import json
from pathlib import Path

import pytest

from station_rl.spawn_distribution import (
    HOT_ZONE_RECT, build_spawn_layout, validate_components, write_spawn_layouts)

BASE_PATH = Path(__file__).resolve().parents[2] / "runs/collection_sight/layouts_v11s/base.json"
DOMAIN = [-26.06753, -53.13462, 26.06753, 53.13458]


def _base():
    return json.loads(BASE_PATH.read_text())


def test_spawn_scenarios_preserve_geometry_and_exact_components():
    base = _base()
    original = copy.deepcopy(base)
    expected = {
        "uniform": [("rect", 1.0)],
        "single_peak": [("circle", 0.75), ("rect", 0.25)],
        "hot_block": [("hot_block", 0.6), ("rect", 0.4)],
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
    hb = build_spawn_layout(base, "hot_block")["spawn_override"]["components"][0]
    assert (hb["rows"], hb["cols"], hb["block_rows"], hb["block_cols"]) == (5, 3, 2, 2)


def test_component_validation_rejects_bad_weights_and_geometry():
    with pytest.raises(ValueError, match="scenario"):
        build_spawn_layout(_base(), "dual_peak")
    with pytest.raises(ValueError, match="权重"):
        validate_components([{"kind": "rect", "rect": DOMAIN, "weight": 0.5}])
    with pytest.raises(ValueError, match="kind"):
        validate_components([{"kind": "triangle", "weight": 1.0}])
    with pytest.raises(ValueError, match="rect"):
        validate_components([{"kind": "rect", "rect": [0, 0, 0, 1], "weight": 1.0}])
    with pytest.raises(ValueError, match="hot_block"):
        validate_components([{"kind": "hot_block", "rows": 3, "cols": 3,
                              "block_rows": 4, "block_cols": 2, "weight": 1.0}])
    with pytest.raises(ValueError, match="bounds"):
        validate_components([{"kind": "rect", "rect": [0, 0, 100, 1], "weight": 1.0}],
                            bounds=[-42, -67.5, 42, 67.5])


def test_build_layout_rejects_circle_outside_actual_spawn_domain(monkeypatch):
    monkeypatch.setattr("station_rl.spawn_distribution._components", lambda _: [
        {"kind": "circle", "center": [-20.0, -35.0], "radius": 10.0,
         "weight": 1.0}])
    with pytest.raises(ValueError, match="bounds"):
        build_spawn_layout(_base(), "single_peak")


def test_write_spawn_layouts_creates_three_auditable_files(tmp_path):
    paths = write_spawn_layouts(str(BASE_PATH), str(tmp_path))
    assert set(paths) == {"uniform", "single_peak", "hot_block"}
    for scenario, path in paths.items():
        assert Path(path).is_file()
        assert json.loads(Path(path).read_text())["name"].endswith(scenario)
