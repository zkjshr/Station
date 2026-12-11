# python/station_rl/test_layout_gen.py
import json, os
import numpy as np
from station_rl.layout_gen import _split_space, generate_variants, split_heldout

BASE = "../stages/station/station_layout.json"

def test_variants_differ_and_are_valid(tmp_path):
    paths = generate_variants(BASE, n=4, seed=0, out_dir=str(tmp_path))
    assert len(paths) == 4
    layouts = [json.load(open(p)) for p in paths]
    for L in layouts:  # 每个变体仍是合法布局(关键字段齐全)
        for key in ("floor", "exits", "signs", "spaces"):
            assert key in L
    # 同 seed 可复现;不同变体的 sign/exit 位置不完全相同
    sigs = [json.dumps([s["pos"] for s in L["signs"]]) for L in layouts]
    assert len(set(sigs)) > 1

def test_generate_variants_reproducible(tmp_path):
    a = generate_variants(BASE, n=2, seed=7, out_dir=str(tmp_path / "a"))
    b = generate_variants(BASE, n=2, seed=7, out_dir=str(tmp_path / "b"))
    assert json.load(open(a[0])) == json.load(open(b[0]))

def test_split_heldout_disjoint():
    tr, ho = split_heldout([f"l{i}" for i in range(10)], k_heldout=3)
    assert len(ho) == 3 and len(tr) == 7 and not set(tr) & set(ho)

RECT = {"id": "space_platform", "name": "站台",
        "polygon": [[-40, -30], [40, -30], [40, -10], [-40, -10]]}

def _area(poly):
    xs = [p[0] for p in poly]; zs = [p[1] for p in poly]
    return 0.5 * abs(sum(xs[i] * zs[(i + 1) % len(poly)] -
                         xs[(i + 1) % len(poly)] * zs[i]
                         for i in range(len(poly))))

def test_split_space_partitions_rectangle():
    rng = np.random.default_rng(0)
    a, b = _split_space(rng, RECT)
    assert a["id"] == "space_platform_a" and b["id"] == "space_platform_b"
    total = _area(a["polygon"]) + _area(b["polygon"])
    assert abs(total - _area(RECT["polygon"])) < 1e-6
    for sp in (a, b):  # 顶点不越出原矩形
        for x, z in sp["polygon"]:
            assert -40 - 1e-9 <= x <= 40 + 1e-9
            assert -30 - 1e-9 <= z <= -10 + 1e-9

def test_split_space_non_rectangle_returns_none():
    weird = {"id": "s", "polygon": [[0, 0], [10, 0], [10, 5], [5, 7], [0, 5]]}
    assert _split_space(np.random.default_rng(0), weird) is None

def test_generate_variants_topo_adds_space(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({
        "floor": {"size": [80, 60]}, "spaces": [RECT],
        "exits": [{"id": "e1", "pos": [-39, 10]}],
        "signs": [{"id": "s1", "pos": [0, 0], "yaw_deg": 0}]}))
    paths = generate_variants(str(base), 2, 0, str(tmp_path / "out"),
                              topo=True)
    for p in paths:
        L = json.load(open(p))
        assert len(L["spaces"]) == 2          # 1 split -> +1
        assert len(L["exits"]) == 1           # 出口不动
        ids = [s["id"] for s in L["spaces"]]
        assert "space_platform_a" in ids and "space_platform_b" in ids

def test_generate_variants_topo_off_unchanged(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({
        "floor": {"size": [80, 60]}, "spaces": [RECT],
        "exits": [{"id": "e1", "pos": [-39, 10]}],
        "signs": [{"id": "s1", "pos": [0, 0], "yaw_deg": 0}]}))
    paths = generate_variants(str(base), 2, 0, str(tmp_path / "out"))
    for p in paths:
        assert len(json.load(open(p))["spaces"]) == 1
