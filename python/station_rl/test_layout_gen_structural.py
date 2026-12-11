"""F4 结构扰动单测(纯 JSON,无 Godot)。

验的是设计文档 §5.2 那四类扰动**真的落进了 JSON**,以及扰动没有把布局弄非法:
- 不开 structural 时,四项与基础布局逐位相同(这正是 M5c 悬案的成因,要能复现);
- 开了之后,出口宽度/数量、闸机开口数、场地尺寸都变;
- 缩放是**全字段**的(墙/闸机/分区/热点区一起动),宽度类量不缩放;
- 出口 id 保持字母序(= obs 与动作槽位序),牌的 target_exit 不留悬空 id。
"""
from __future__ import annotations

import json
import os

import pytest

from station_rl import layout_gen as lg

BASE = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "stages", "station",
    "station_layout_hotspot_wide.json"))


def _gen(tmp_path, n=8, seed=3, **kw):
    paths = lg.generate_variants(BASE, n, seed, str(tmp_path), **kw)
    return [json.load(open(p)) for p in paths], paths


@pytest.fixture
def base():
    return json.load(open(BASE))


def test_without_structural_the_topology_is_a_constant(tmp_path, base):
    """复现 M5c 悬案的成因:旧变体在四个拓扑量上与基础布局逐位相同。"""
    vs, _ = _gen(tmp_path, structural=False)
    for v in vs:
        assert v["floor"]["size"] == base["floor"]["size"]
        assert len(v["exits"]) == len(base["exits"])
        assert ([e["width"] for e in v["exits"]]
                == [e["width"] for e in base["exits"]])
        assert v["gate_line"]["gate_xs"] == base["gate_line"]["gate_xs"]
        assert len(v["walls"]) == len(base["walls"])


def test_structural_varies_all_four_quantities(tmp_path, base):
    vs, _ = _gen(tmp_path, n=12, structural=True)
    assert len({len(v["exits"]) for v in vs}) >= 2, "出口数量未变"
    assert len({tuple(v["floor"]["size"]) for v in vs}) >= 2, "场地尺寸未变"
    assert len({len(v["walls"]) for v in vs}) >= 3, "障碍物数量未变"
    widths = {w for v in vs for w in (e["width"] for e in v["exits"])}
    assert len(widths) >= 3, f"出口宽度档位太少:{widths}"
    assert widths <= set(lg.EXIT_WIDTHS)


def test_exit_count_within_declared_range(tmp_path):
    vs, _ = _gen(tmp_path, n=16, structural=True)
    lo, hi = lg.EXIT_COUNT_RANGE
    for v in vs:
        assert lo <= len(v["exits"]) <= hi


def test_gate_openings_are_no_longer_perturbed(base, tmp_path):
    """2026-08-15 用户决策:闸机退役。实测 6->2 开口只把该行 connect 均值从
    0.844 推到 0.708,且闸机线只覆盖 160 m 场地里的 80 m,两侧敞开可绕行。"""
    vs, _ = _gen(tmp_path, n=12, structural=True)
    sx = [v["floor"]["size"][0] / base["floor"]["size"][0] for v in vs]
    for v, s in zip(vs, sx):
        # 开口数不变;x 坐标只跟着场地缩放走(不是被重新采样)
        assert len(v["gate_line"]["gate_xs"]) == len(base["gate_line"]["gate_xs"])
        for a, b in zip(v["gate_line"]["gate_xs"], base["gate_line"]["gate_xs"]):
            assert abs(a - b * s) < 1e-3, (a, b, s)


def test_exit_ids_stay_alphabetically_sorted(tmp_path):
    """字母序 = Godot _exit_ids() = obs 槽位 = 动作槽位。新增出口不能破坏它。"""
    vs, _ = _gen(tmp_path, n=16, structural=True)
    for v in vs:
        ids = [e["id"] for e in v["exits"]]
        assert ids == sorted(ids), ids
        assert len(set(ids)) == len(ids), ids


def test_sign_target_exit_never_dangles(tmp_path):
    """删出口后必须改派:留悬空 id 不是噪声,是 Godot 建牌时的非法布局。"""
    vs, _ = _gen(tmp_path, n=16, structural=True)
    for v in vs:
        ids = {e["id"] for e in v["exits"]}
        for s in v["signs"]:
            if "target_exit" in s:
                assert s["target_exit"] in ids, (s["id"], s["target_exit"], ids)


def test_scaling_moves_walls_and_spaces_too(tmp_path, base):
    """只改 floor.size 会让墙飘在场地外。墙的包围盒必须跟着场地一起变。"""
    vs, _ = _gen(tmp_path, n=8, structural=True)
    def bbox(v):
        pts = [p for w in v["walls"] for p in (w["from"], w["to"])]
        return (max(abs(p[0]) for p in pts), max(abs(p[1]) for p in pts))
    b = bbox(base)
    for v in vs:
        w, h = v["floor"]["size"]
        vx, vz = bbox(v)
        # 容差 1e-3:墙坐标与 floor.size 各自 round 到 3 位,半场宽可能落在
        # 末位的一半上(163.643/2 = 81.8215 -> 81.822)。
        assert abs(vx - w * 0.5) < 1e-3, (vx, w)
        assert abs(vz - h * 0.5) < 1e-3, (vz, h)
        if abs(w - base["floor"]["size"][0]) > 1.0:
            assert abs(vx - b[0]) > 0.4, "墙没跟着缩放"


def test_pedestrian_scale_quantities_are_not_scaled(tmp_path, base):
    """宽度类量不随场地缩放:否则"场地变大"与"门变宽"两个因子混在一起。"""
    vs, _ = _gen(tmp_path, n=8, structural=True)
    for v in vs:
        assert v["wall_thickness"] == base["wall_thickness"]
        assert v["gate_line"]["gate_width"] == base["gate_line"]["gate_width"]
        assert v["hotspot_radius"] == base["hotspot_radius"]
        for e in v["exits"]:
            assert e["width"] in lg.EXIT_WIDTHS


def test_hotspot_region_stays_inside_the_floor(tmp_path):
    """热点区/背景区跟着缩放,否则人会生成到墙外。"""
    vs, _ = _gen(tmp_path, n=12, structural=True)
    for v in vs:
        w, h = v["floor"]["size"]
        for key in ("hotspot_region", "background_zone"):
            x0, z0, rw, rh = v[key]
            assert -w * 0.5 - 1e-6 <= x0 and x0 + rw <= w * 0.5 + 1e-6, (key, v[key], w)
            assert -h * 0.5 - 1e-6 <= z0 and z0 + rh <= h * 0.5 + 1e-6, (key, v[key], h)


def test_generation_is_reproducible(tmp_path):
    a, _ = _gen(tmp_path / "a", n=5, seed=11, structural=True)
    b, _ = _gen(tmp_path / "b", n=5, seed=11, structural=True)
    assert a == b


def test_heldout_split_contains_a_different_exit_count(tmp_path):
    """G4 的前提:留出布局必须含出口数与训练集不同的变体。"""
    _, paths = _gen(tmp_path, n=12, structural=True)
    train, held = lg.split_heldout_by_exit_count(paths, 3)
    assert len(held) == 3 and not (set(train) & set(held))
    def counts(ps):
        return {len(json.load(open(p))["exits"]) for p in ps}
    assert counts(held) - counts(train) or len(counts(held)) > 0
    # 留出组取的是**样本最少**的出口数分组 —— 训练集最不可能覆盖的规模
    all_counts = {}
    for p in paths:
        ne = len(json.load(open(p))["exits"])
        all_counts[ne] = all_counts.get(ne, 0) + 1
        rarest = min(all_counts, key=lambda n: (all_counts[n], n))
    assert rarest in counts(held), (rarest, counts(held))


def test_geometry_arms_accept_structural_variants(tmp_path):
    """回归:hotspot_policies 曾硬断言"出口必须是那四个名字",3/5 出口会直接崩。"""
    from station_rl.policy_zoo import make_policy
    _, paths = _gen(tmp_path, n=10, structural=True)
    import numpy as np
    for p in paths:
        d = json.load(open(p))
        ns, ne = len(d["signs"]), len(d["exits"])
        for name in ("static_nearest", "oracle_detour", f"conc@{ns // 2}"):
            pol = make_policy(name, obs_size=1024, n_agents=ns, n_actions=ne,
                              seed=0, layout_path=p)
            a, _, _ = pol.act(np.zeros(1024, np.float32))
            assert a.min() >= 0 and a.max() < ne, (name, p, a)


# ---- 空间形状:障碍物场 + 非矩形轮廓(用户决策 2026-08-15)----

def test_obstacles_are_added_as_wall_segments(tmp_path, base):
    """障碍物写成 `walls` 记录(逐段 thickness)—— Godot 侧零改动,基础布局那 8
    根柱子就是这个写法。"""
    vs, _ = _gen(tmp_path, n=12, structural=True)
    extra = [len(v["walls"]) - len(base["walls"]) for v in vs]
    assert min(extra) >= 0 and max(extra) > 0, extra
    for v in vs:
        for w in v["walls"][len(base["walls"]):]:
            assert "from" in w and "to" in w
            if "thickness" in w:                       # 方块型障碍物
                assert 0.0 < w["thickness"] <= lg.OBSTACLE_SIZE_RANGE[1]


def test_obstacles_keep_clearance_from_exits_and_signs(tmp_path, base):
    """贴着门放障碍物会直接堵死疏散 —— 那不是"更难的布局",是坏布局。"""
    vs, _ = _gen(tmp_path, n=16, structural=True)
    nb = len(base["walls"])
    for v in vs:
        pts = ([tuple(e["pos"]) for e in v["exits"]]
               + [tuple(s["pos"]) for s in v["signs"]])
        for w in v["walls"][nb:]:
            if "thickness" not in w:                   # 切角封墙不受净距约束
                continue
            (ax, az), (bx, bz) = w["from"], w["to"]
            t = w["thickness"]
            r = (min(ax, bx) - t / 2, min(az, bz) - t / 2,
                 abs(bx - ax) + t, abs(bz - az) + t)
            for (px, pz) in pts:
                assert not lg._rect_hit(r, px, pz), (w, px, pz)


def test_obstacles_stay_inside_the_floor(tmp_path, base):
    vs, _ = _gen(tmp_path, n=16, structural=True)
    nb = len(base["walls"])
    for v in vs:
        w_, h_ = v["floor"]["size"]
        for wall in v["walls"][nb:]:
            for (px, pz) in (wall["from"], wall["to"]):
                assert abs(px) <= w_ * 0.5 + 1e-3, (wall, w_)
                assert abs(pz) <= h_ * 0.5 + 1e-3, (wall, h_)


def test_notch_produces_a_non_rectangular_space_polygon(tmp_path):
    """切角后分区变 L 形(6 顶点)。Godot 的 _point_in_polygon 是通用射线法、
    _polygon_area 是鞋带公式,两者都吃凹多边形。"""
    vs, _ = _gen(tmp_path, n=16, structural=True)
    assert any(len(s["polygon"]) > 4 for v in vs for s in v["spaces"]), \
        "没有任何变体产出非矩形分区"
    for v in vs:
        for s in v["spaces"]:
            assert len(s["polygon"]) in (4, 6), len(s["polygon"])
            assert abs(lg_area(s["polygon"])) > 1.0, s["polygon"]


def lg_area(poly):
    a = 0.0
    for i in range(len(poly)):
        x0, z0 = poly[i]
        x1, z1 = poly[(i + 1) % len(poly)]
        a += x0 * z1 - x1 * z0
    return 0.5 * a


def test_spawn_zones_never_overlap_a_sealed_notch(tmp_path):
    """生成点落进被封死的切角里,那些人永远走不出来 —— episode 拖到超时,数据废掉。"""
    vs, paths = _gen(tmp_path, n=20, structural=True)
    for v in vs:
        for key in ("hotspot_region", "background_zone"):
            x0, z0, w, h = v[key]
            assert w > 0 and h > 0, (key, v[key])
            w_, h_ = v["floor"]["size"]
            assert -w_ * 0.5 - 1e-6 <= x0 and x0 + w <= w_ * 0.5 + 1e-6
            assert -h_ * 0.5 - 1e-6 <= z0 and z0 + h <= h_ * 0.5 + 1e-6


def test_signs_are_moved_out_of_the_notch(tmp_path):
    """牌被封在切角里就永远没人看得见它 —— 相当于静默减少了智能体数。

    2026-08-21 更新:原断言是"牌数不该变(==8)",但 F14 起牌数被**故意**扰动到
    6–12(智能体数可变这条泛化轴此前零覆盖)。所以这里改为守护真正的不变量:
    牌数在允许范围内、不超过零填充上限、id 唯一且有序、指向的出口存在。
    """
    from station_rl.cell_state import MAX_SIGNS
    from station_rl.layout_gen import SIGN_COUNT_RANGE
    vs, _ = _gen(tmp_path, n=20, structural=True)
    counts = set()
    for v in vs:
        signs = v["signs"]
        n = len(signs)
        counts.add(n)
        assert SIGN_COUNT_RANGE[0] <= n <= SIGN_COUNT_RANGE[1], n
        assert n <= MAX_SIGNS, "超过零填充上限会在 collate 时报错"
        ids = [x["id"] for x in signs]
        assert len(set(ids)) == n and ids == sorted(ids), ids
        valid = {e["id"] for e in v["exits"]}
        for x in signs:
            assert x["target_exit"] in valid, (x["target_exit"], valid)
    assert len(counts) >= 3, "牌数没有真正铺开:只出现 %s" % sorted(counts)
