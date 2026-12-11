"""房间块(room blocks)单测(纯 JSON,无 Godot)。

用户 2026-08-29 需求:几个房间大小的实心矩形块在平面内随机摆放,彼此不撞、
与平面图墙体不撞,单块面积 = 场地面积 × 10%;场景**无闸机线**(它本来也只是
障碍物);障碍物**不挂语义名称**(块就是块)。

锁三件事:
- `room_blocks=False`(含完全不开 structural)时,输出与 2026-08-29 一切改动前
  **逐位一致**(金样本 sha256 在改动前采集,硬编码在下)——实验纪律 #3;
- `room_blocks=True` 时房间块合规:每块面积 ≈ 10% 场地,与一切墙段和彼此的
  净距不变量成立,出口仍被避开,牌不在块内,同 seed 确定性;
- 入库的 station_layout_rooms.json(训练族 160×60 基座、无闸机线 + 房间块)合规。

块不靠标签识别,靠几何:面积 ≈ ROOM_AREA_FRAC × 场地面积(既有障碍最大
8×8=64 m²,隔断 ≤ 32×2=64 m²,与 10% 块(≥540 m²)差一个量级,不会误认)。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile

import pytest

from station_rl import layout_gen as lg

BASE = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout.json"))
# 房间块版基座 = 训练族基座(160×60,v3cal 家族同款),不是 80×60 的 station_layout.json
SEATS_BASE = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_hotspot_wide.json"))
ROOMS = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_rooms.json"))

# 2026-08-29 一切改动前生成,键 = 生成参数组。flag 关闭逐位不变的锁。
# 2026-10-06 起改哈希浮点规范化口径(见 _canon):原始字节哈希在 macOS/Windows
# 上因 libm 末位 ULP 差异约半数失配(实测 Windows 复跑 3 case 各 5-12/16 失配,
# 本地同 seed 逐位确定),金样本值同步换成规范化口径重采。
GOLDEN = {
    "plain_base": [
        "6b4f28dd7a121bfc", "f0f20cdbb79f164c", "fd5c5041f96a8cc3",
        "adb8f66d89d4c8a0", "673ceefc672c91d4", "324871c604649652",
        "819c62e72e09593d", "b4af8fff50eefb7b"],
    "structural_wide": [
        "f1347d6c46d4e2ae", "f380adb3eca5c827", "1a321b89f31bcb46",
        "f405204d6f1eee79", "c4e40e1860aad861", "92b62a1eac66e488",
        "d9bf89c18872826c", "4da9a968bfa27866"],
    "structural_wide_16": [
        "cdd5c889bf0e6f51", "38d5c3ca560f911d", "0d15e85bc26d8fff",
        "f3e01c3f77aabe26", "edaa1c77d9993465", "afd878a3ca07574d",
        "a982415cb4d20878", "e2f5617918f90d88", "5847c90268f1fcb1",
        "c3a586d34d587faa", "7cda3e67c2f7617a", "e8485763c5623f12",
        "127ff728eb0d80f7", "69a156e995d81d48", "a4e4f01f130d59bb",
        "8f6c562982c1e8d2"],
}

GOLDEN_SPECS = [
    ("plain_base", "station_layout.json", 8, 3, {}),
    ("structural_wide", "station_layout_hotspot_wide.json", 8, 3,
     {"structural": True}),
    ("structural_wide_16", "station_layout_hotspot_wide.json", 16, 7,
     {"structural": True}),
]


def _canon(obj):
    """浮点规范成 6 位小数定宽串(米制坐标,微米粒度),吸收跨平台 libm 末位
    ULP 噪声;同平台真回归(几何/命名/结构变化)仍会改哈希,锁不失真。"""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return format(obj, ".6f")
    if isinstance(obj, dict):
        return {k: _canon(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    return obj


def _hash_variants(base, n, seed, td, **kw):
    paths = lg.generate_variants(base, n, seed, td, **kw)
    return [hashlib.sha256(
                os.path.basename(p).encode() +
                json.dumps(_canon(json.load(open(p, encoding="utf-8"))),
                           sort_keys=True).encode())
            .hexdigest()[:16] for p in paths]


def _room_rects(L):
    """按几何识别房间块:面积 ≈ ROOM_AREA_FRAC × 场地面积(不靠语义标签)。"""
    fw, fh = L["floor"]["size"]
    target = lg.ROOM_AREA_FRAC * fw * fh
    out = []
    for w in L.get("walls", []):
        r = lg._wall_rect(w, float(L.get("wall_thickness", 0.4)))
        if abs(r[2] * r[3] - target) <= 0.01 * target:
            out.append(r)
    return out


@pytest.mark.parametrize("tag,base_name,n,seed,kw", GOLDEN_SPECS)
def test_flag_off_bitwise_identical(tag, base_name, n, seed, kw):
    """flag 关闭(默认)时输出与改动前金样本逐位一致。"""
    base = os.path.join(os.path.dirname(BASE), base_name)
    with tempfile.TemporaryDirectory() as td:
        assert _hash_variants(base, n, seed, td, **kw) == GOLDEN[tag]


def test_wall_rect_helper():
    """_wall_rect 外接矩形:水平段厚在 z,垂直段厚在 x,与挤出语义一致。"""
    horiz = {"from": [-10, 5], "to": [10, 5], "thickness": 2.0}
    assert lg._wall_rect(horiz) == (-10, 4.0, 20, 2.0)
    vert = {"from": [3, -20], "to": [3, 20], "thickness": 1.0}
    assert lg._wall_rect(vert) == (2.5, -20, 1.0, 40)
    # 缺 thickness 用全局 wall_thickness
    assert lg._wall_rect({"from": [0, 0], "to": [4, 0]}, 0.4) == (0, -0.2, 4, 0.4)


def test_room_flag_off_no_room_blocks():
    """不开 flag 时任何输出里都没有 10% 面积级的墙(旧数据不受污染)。"""
    for kw in ({}, {"structural": True}, {"structural": True,
                                          "room_blocks": False}):
        with tempfile.TemporaryDirectory() as td:
            for p in lg.generate_variants(BASE, 4, 3, td, **kw):
                assert _room_rects(json.load(open(p, encoding="utf-8"))) == []


def test_room_flag_on_invariants():
    """房间块:每块 ≈10% 场地,与一切墙段和彼此净距合规,出口避开,牌不在块内。"""
    with tempfile.TemporaryDirectory() as td:
        paths = lg.generate_variants(BASE, 12, 11, td, structural=True,
                                     room_blocks=True)
        layouts = [json.load(open(p, encoding="utf-8")) for p in paths]
    n_with_rooms = 0
    for L in layouts:
        rects = _room_rects(L)
        if not rects:
            continue
        n_with_rooms += 1
        assert L["name"].endswith("R"), f"name 未标 R: {L['name']}"
        assert not L["name"].endswith("nR"), f"room 模式不该有切角: {L['name']}"
        assert not any(w.get("kind") for w in L["walls"]), "墙记录不该有语义标签"
        # 无切角:thickness 缺省的墙只能贴场地边界(外墙),不允许内部封墙
        fw0, fh0 = L["floor"]["size"]
        for w in L["walls"]:
            if "thickness" in w:
                continue
            interior = (min(abs(w["from"][0] - fw0 / 2), abs(w["from"][0] + fw0 / 2)) > 1.0
                        and min(abs(w["from"][1] - fh0 / 2), abs(w["from"][1] + fh0 / 2)) > 1.0)
            assert not interior, f"room 模式出现内部墙(疑似切角封墙): {w}"
        fw, fh = L["floor"]["size"]
        area_target = lg.ROOM_AREA_FRAC * fw * fh
        for (x0, z0, w, h) in rects:
            assert abs(w * h - area_target) < 0.01 * area_target, (w, h)
            assert w <= fw - 2 * lg.ROOM_WALL_PAD + 1e-6, "块比场地还宽"
            assert h <= fh - 2 * lg.ROOM_WALL_PAD + 1e-6, "块比场地还高"
            assert (-fw / 2 + lg.ROOM_WALL_PAD <= x0
                    and x0 + w <= fw / 2 - lg.ROOM_WALL_PAD), "贴外墙"
            assert (-fh / 2 + lg.ROOM_WALL_PAD <= z0
                    and z0 + h <= fh / 2 - lg.ROOM_WALL_PAD), "贴外墙"
        # 与一切非块墙段净距 ≥ ROOM_WALL_PAD(含外墙/既有障碍/切角封墙);
        # 出口仍避让(闸机线已随场景退役,布局里没有该键就不存在该约束)
        others = [lg._wall_rect(w, float(L.get("wall_thickness", 0.4)))
                  for w in L["walls"] if lg._wall_rect(
                      w, float(L.get("wall_thickness", 0.4))) not in rects]
        for r in rects:
            for f in lg._forbidden_rects(L, include_signs=False) + others:
                assert not lg._rects_overlap(r, f, pad=lg.ROOM_WALL_PAD), (r, f)
        # 块与块之间走廊 ≥ ROOM_PAD
        for i, r in enumerate(rects):
            for q in rects[i + 1:]:
                assert not lg._rects_overlap(r, q, pad=lg.ROOM_PAD), (r, q)
        # 牌不得落在任何块内(放好后被挪出)
        for s in L.get("signs", []):
            px, pz = s["pos"]
            for (x0, z0, w, h) in rects:
                assert not (x0 <= px <= x0 + w and z0 <= pz <= z0 + h), \
                    f"牌 {s['id']} 落在块里"
    assert n_with_rooms >= 10, f"12 个变体只有 {n_with_rooms} 个拿到房间块"


def test_room_blocks_change_walkable_fraction():
    """房间块必须真的吃掉可观的可行走面积,否则'丰富空间变化'只是声称。"""
    with tempfile.TemporaryDirectory() as td:
        paths = lg.generate_variants(SEATS_BASE, 8, 9, td, structural=True,
                                     room_blocks=True)
        layouts = [json.load(open(p, encoding="utf-8")) for p in paths]
    fracs = []
    for L in layouts:
        fw, fh = L["floor"]["size"]
        rects = _room_rects(L)
        fracs.append(sum(w * h for (x0, z0, w, h) in rects) / (fw * fh))
    # 2–4 块 × 10% = 20–40%(个别块可能被拒绝采样放弃,取最大值验收)
    assert max(fracs) > 0.15, f"最大房间块占比 {max(fracs):.3f} 未过 15%"


def test_room_base_idempotent():
    """拿自带房间块的 station_layout_rooms.json 当基座再生成,不叠块。"""
    with tempfile.TemporaryDirectory() as td:
        paths = lg.generate_variants(ROOMS, 6, 3, td, structural=True,
                                     room_blocks=True)
        layouts = [json.load(open(p, encoding="utf-8")) for p in paths]
    counts = [len(_room_rects(L)) for L in layouts]
    assert all(lg.ROOM_COUNT_RANGE[0] <= c <= lg.ROOM_COUNT_RANGE[1]
               for c in counts), f"块基座上再生成叠块了: {counts}"


def test_same_seed_deterministic():
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        h1 = _hash_variants(BASE, 4, 42, td1, structural=True, room_blocks=True)
        h2 = _hash_variants(BASE, 4, 42, td2, structural=True, room_blocks=True)
    assert h1 == h2


def test_station_layout_rooms_file():
    """入库的房间块版布局:训练族基座去掉闸机线/柱子 + 房间块。

    `signs` 不逐位比:落在块内的牌会被**有意挪出**(切角同口径),只比
    id 集合与朝向目标,并逐个断言牌不在任何块内。
    """
    base = json.load(open(SEATS_BASE, encoding="utf-8"))
    L = json.load(open(ROOMS, encoding="utf-8"))
    assert "gate_line" not in L, "新场景不该有闸机线(用户 2026-08-29)"
    for k in base:
        if k in ("walls", "name", "gate_line", "signs"):
            continue
        assert L.get(k) == base[k], k
    assert [s["id"] for s in L["signs"]] == [s["id"] for s in base["signs"]]
    assert ([s.get("target_exit") for s in L["signs"]]
            == [s.get("target_exit") for s in base["signs"]])
    # 柱子级短墙段已被块取代
    for w in L["walls"]:
        assert max(abs(w["to"][0] - w["from"][0]),
                   abs(w["to"][1] - w["from"][1])) > lg.ROOM_ABSORB_MAX_LEN
    rects = _room_rects(L)
    assert lg.ROOM_COUNT_RANGE[0] <= len(rects) <= lg.ROOM_COUNT_RANGE[1]
    fw, fh = L["floor"]["size"]
    area_target = lg.ROOM_AREA_FRAC * fw * fh
    for (x0, z0, w, h) in rects:
        assert abs(w * h - area_target) < 0.01 * area_target, "单块未占 10%"
    for s in L["signs"]:
        px, pz = s["pos"]
        for (x0, z0, w, h) in rects:
            assert not (x0 <= px <= x0 + w and z0 <= pz <= z0 + h), \
                f"牌 {s['id']} 落在块里"
    others = [lg._wall_rect(w, float(L.get("wall_thickness", 0.4)))
              for w in L["walls"]
              if lg._wall_rect(w, float(L.get("wall_thickness", 0.4)))
              not in rects]
    for r in rects:
        for f in lg._forbidden_rects(L, include_signs=False) + others:
            assert not lg._rects_overlap(r, f, pad=lg.ROOM_WALL_PAD), (r, f)
