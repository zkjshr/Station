"""Hotspot 布局/圆心 hash 单测(无 Godot):①hotspot_center 公式确定、落 region、
跨 seed 不同;②hotspot 布局 JSON 含必需键且几何键与 burst 一致。对照 spec §2。"""
from __future__ import annotations

import json
import os

import pytest

LAYOUT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_hotspot.json"))
BURST = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_burst.json"))

# 与 crowd_manager._hotspot_center / hotspot_policies.hotspot_center 同源(spec §2.2)。
def hotspot_center(seed: int, region):
    x0, z0, w, h = region
    cx = x0 + ((seed * 0.61803398875) % 1.0) * w
    cz = z0 + ((seed * 0.41421356237) % 1.0) * h
    return (cx, cz)


def _region(d):
    r = d["hotspot_region"]
    return (r[0], r[1], r[2], r[3])


def test_center_deterministic_and_in_region():
    d = json.load(open(LAYOUT))
    region = _region(d)
    for seed in range(5):
        c1 = hotspot_center(seed, region)
        c2 = hotspot_center(seed, region)
        assert c1 == c2, "同 seed 必须同圆心"
        x0, z0, w, h = region
        assert x0 <= c1[0] <= x0 + w and z0 <= c1[1] <= z0 + h, \
            f"圆心 {c1} 超出 region {region}"


def test_center_varies_across_seeds():
    d = json.load(open(LAYOUT))
    region = _region(d)
    centers = {hotspot_center(s, region) for s in range(5)}
    assert len(centers) == 5, "5 个 seed 应产生 5 个不同圆心"


def test_layout_has_hotspot_keys_and_burst_geometry():
    d = json.load(open(LAYOUT))
    b = json.load(open(BURST))
    for key in ("hotspot_region", "hotspot_radius", "background_zone",
                "hotspot_fraction"):
        assert key in d, f"布局缺键 {key}"
    assert d["spawn_mode"] == "burst"
    assert abs(d["hotspot_fraction"] - 0.65) < 1e-9
    # 几何键与 burst 逐字节一致(floor/walls/gate_line/exits/signs/spaces)
    for key in ("floor", "walls", "gate_line", "exits", "signs", "spaces"):
        assert d[key] == b[key], f"几何键 {key} 必须与 burst 一致"
    # 移除旧静态 spawn 键
    assert "spawn_zones" not in d and "spawn_zone_weights" not in d
