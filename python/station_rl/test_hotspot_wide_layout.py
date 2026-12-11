"""hotspot_wide 布局单测(无 Godot):几何 x×2、8 牌两排、8 柱位/厚度、
柱与出口/牌不重叠、hotspot 键、圆心 hash 落 region;旧 hotspot 布局回归守卫。
对照 spec 2026-08-10 §2 / 验收 #1。"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(__file__)
WIDE = os.path.abspath(os.path.join(
    HERE, "..", "..", "stages", "station", "station_layout_hotspot_wide.json"))
OLD = os.path.abspath(os.path.join(
    HERE, "..", "..", "stages", "station", "station_layout_hotspot.json"))

PILLAR_XS = (-50.0, -20.0, 20.0, 50.0)
PILLAR_ZS = (-5.0, 15.0)


def hotspot_center(seed, region):
    x0, z0, w, h = region
    return (x0 + ((seed * 0.61803398875) % 1.0) * w,
            z0 + ((seed * 0.41421356237) % 1.0) * h)


def _load():
    return json.load(open(WIDE))


def test_geometry_x_doubled():
    d = _load()
    assert d["floor"]["size"] == [160, 60]
    exits = {e["id"]: e for e in d["exits"]}
    assert exits["exit_east"]["pos"] == [79, 10]
    assert exits["exit_west"]["pos"] == [-79, 10]
    assert exits["exit_north"]["pos"] == [0, -29]
    assert exits["exit_south"]["pos"] == [0, 29]
    # 宽度不变(spec §5)
    assert exits["exit_east"]["width"] == 1.5
    assert exits["exit_north"]["width"] == 0.8
    assert exits["exit_south"]["width"] == 2.0
    assert exits["exit_west"]["width"] == 1.0
    # exits 文件序字母序(双保险,spec Global Constraints)
    assert [e["id"] for e in d["exits"]] == [
        "exit_east", "exit_north", "exit_south", "exit_west"]
    for sp in d["spaces"]:
        xs = [p[0] for p in sp["polygon"]]
        assert min(xs) == -80 and max(xs) == 80
    assert d["gate_line"]["from_x"] == -40 and d["gate_line"]["to_x"] == 40


def test_eight_signs_two_rows():
    d = _load()
    assert len(d["signs"]) == 8
    by_id = {s["id"]: s for s in d["signs"]}
    assert [s["id"] for s in d["signs"]] == [f"sign_{i}" for i in range(1, 9)]
    for i in range(1, 5):
        assert by_id[f"sign_{i}"]["pos"][1] == -20  # 站台排
        assert by_id[f"sign_{i}"]["pos"][0] in (-60, -20, 20, 60)
    for i in range(5, 9):
        assert by_id[f"sign_{i}"]["pos"][1] == 8  # 大厅排
        assert by_id[f"sign_{i}"]["pos"][0] in (-60, -20, 20, 60)
    xs = sorted(s["pos"][0] for s in d["signs"])
    assert xs == [-60, -60, -20, -20, 20, 20, 60, 60]


def test_eight_pillars_placed_and_clear():
    d = _load()
    pillars = [w for w in d["walls"] if w.get("thickness") == 1.5]
    assert len(pillars) == 8, "8 根柱,每根一段 thickness=1.5 的 wall"
    centers = []
    for w in pillars:
        cx = (w["from"][0] + w["to"][0]) / 2.0
        cz = (w["from"][1] + w["to"][1]) / 2.0
        assert abs(w["from"][0] - w["to"][0]) == 1.5  # 段长 1.5
        assert w["from"][1] == w["to"][1]  # 水平段
        centers.append((cx, cz))
    assert sorted(centers) == sorted(
        [(x, z) for x in PILLAR_XS for z in PILLAR_ZS])
    # 柱不与出口/牌重叠(最近距离检查)
    for e in d["exits"]:
        for cx, cz in centers:
            d2 = (cx - e["pos"][0]) ** 2 + (cz - e["pos"][1]) ** 2
            assert d2 > 9.0, f"柱 ({cx},{cz}) 离出口 {e['id']} 太近"
    for s in d["signs"]:
        for cx, cz in centers:
            d2 = (cx - s["pos"][0]) ** 2 + (cz - s["pos"][1]) ** 2
            assert d2 > 2.25, f"柱 ({cx},{cz}) 离牌 {s['id']} 太近"


def test_hotspot_keys_and_center_hash():
    d = _load()
    assert d["spawn_mode"] == "burst"
    assert abs(d["hotspot_fraction"] - 0.65) < 1e-9
    assert d["hotspot_radius"] == 4.0
    r = d["hotspot_region"]
    assert r == [-70, -25, 140, 50], "hotspot_region x 全区拉长"
    assert d["background_zone"] == [-75, -5, 150, 30]
    assert "spawn_zones" not in d and "spawn_zone_weights" not in d
    centers = {hotspot_center(s, r) for s in range(5)}
    assert len(centers) == 5
    for cx, cz in centers:
        assert r[0] <= cx <= r[0] + r[2] and r[1] <= cz <= r[1] + r[3]


def test_old_hotspot_layout_untouched():
    d = json.load(open(OLD))
    assert d["floor"]["size"] == [80, 60]
    assert len(d["signs"]) == 4
    assert d["hotspot_region"] == [-30, -25, 60, 50]
