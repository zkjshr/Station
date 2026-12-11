# python/station_rl/test_collect_cache.py
import json
from station_rl.collect_data import (collect_config, config_hash,
                                     data_cache_path, _write_meta)

LAYOUTS = ["a/layout_v0.json", "a/layout_v1.json"]
BASE = dict(layout_paths=LAYOUTS, episodes_per=4, seed=0,
            max_pedestrians=1000, policies=("random", "rule"), action_repeat=1)

def test_same_config_same_path():
    p1 = data_cache_path("runs/x", "data_seed", collect_config(**BASE))
    p2 = data_cache_path("runs/x", "data_seed", collect_config(**BASE))
    assert p1 == p2 and p1.endswith(".npz")

def test_config_change_changes_path():
    base = data_cache_path("runs/x", "data_seed", collect_config(**BASE))
    for key, val in [("max_pedestrians", 500), ("episodes_per", 8),
                     ("policies", ("random",)), ("seed", 1),
                     ("layout_paths", ["a/layout_v0.json"]),
                     ("action_repeat", 3)]:
        cfg = dict(BASE, **{key: val})
        assert data_cache_path("runs/x", "data_seed", collect_config(**cfg)) != base

def test_layout_order_irrelevant():
    c1 = collect_config(**BASE)
    c2 = collect_config(**dict(BASE, layout_paths=list(reversed(LAYOUTS))))
    assert config_hash(c1) == config_hash(c2)

def test_write_meta_includes_config(tmp_path):
    out = tmp_path / "d.npz"
    cfg = collect_config(**BASE)
    _write_meta(str(out), LAYOUTS, [{"n_exits": 4}], ("random", "rule"), cfg)
    meta = json.loads((tmp_path / "d.meta.json").read_text())
    assert meta["config"] == cfg and meta["policies"] == ["random", "rule"]
