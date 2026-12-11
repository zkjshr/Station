#!/usr/bin/env python3
"""Round05: 在 G8 的 8 个 train 布局之外,确定性地再生成 8 个更多样的训练布局。

只产出新目录 runs/bim_layout_family_v2/,不改动 G8 的 runs/bim_layout_family/。
布局原语与 generate_bim_layout_family.py 完全一致(复用其 make_graph/convert/validate),
差异只在尺寸/出口数/牌数/障碍密度,用于检验"训练布局多样性"对 hub 泛化的因果效应。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bim_graph_to_layout import convert  # noqa: E402
from validate_bim_graph import validate  # noqa: E402
from generate_bim_layout_family import make_graph  # noqa: E402

# 约定(与 G8 family 一致): west/east 出口在 x=±(sx/2-1),z=0;
# north 出口在 z=+(sz/2-1);south 在 z=-(sz/2-1)。内墙均为中部短墙,不封边界。
NEW: dict[str, dict[str, Any]] = {
    # 极宽扁候车厅: 3 出口, 6 牌, 1 道中轴短墙
    "train_008_wide_flat": {
        "name": "Wide Flat Concourse", "size_x": 92, "size_z": 26,
        "exits": [{"id": "exit_west", "x": -45, "z": 0, "width": 1.8},
                  {"id": "exit_east", "x": 45, "z": 0, "width": 2.0},
                  {"id": "exit_north", "x": 0, "z": 12, "width": 1.6}],
        "signs": [(-34, -6, 0, "exit_west"), (-14, -6, 0, "exit_north"),
                  (10, -6, 0, "exit_north"), (30, -6, 0, "exit_east"),
                  (-20, 6, 180, "exit_west"), (18, 6, 180, "exit_east")],
        "walls": [(-8, -2, 8, -2, 0.7)],
        "spawns": [(-42, -10, -2, -4), (2, -10, 42, -4)], "max_pedestrians": 200},
    # 纵向深厅(南北向): 3 出口(2 北 1 南), 6 牌
    "train_009_deep": {
        "name": "Deep North-South Hall", "size_x": 42, "size_z": 72,
        "exits": [{"id": "exit_north_w", "x": -10, "z": 35, "width": 1.7},
                  {"id": "exit_north_e", "x": 10, "z": 35, "width": 1.7},
                  {"id": "exit_south", "x": 0, "z": -35, "width": 2.0}],
        "signs": [(-12, -26, 0, "exit_south"), (0, -26, 0, "exit_south"),
                  (12, -26, 0, "exit_south"), (-10, 6, 180, "exit_north_w"),
                  (10, 6, 180, "exit_north_e"), (0, 22, 180, "exit_north_e")],
        "walls": [(-14, -6, 2, -6, 0.8), (6, 4, 18, 4, 0.8)],
        "spawns": [(-18, -30, 18, -20), (-18, -18, 18, -8)], "max_pedestrians": 210},
    # 中央大岛台 + 4 出口, 8 牌
    "train_010_central_island": {
        "name": "Central Island Hall", "size_x": 72, "size_z": 48,
        "exits": [{"id": "exit_west", "x": -35, "z": 0, "width": 1.8},
                  {"id": "exit_east", "x": 35, "z": 0, "width": 1.8},
                  {"id": "exit_north", "x": 0, "z": 23, "width": 1.8},
                  {"id": "exit_south", "x": 0, "z": -23, "width": 1.8}],
        "signs": [(-24, -14, 0, "exit_south"), (-8, -14, 0, "exit_south"),
                  (8, -14, 0, "exit_east"), (24, -14, 0, "exit_east"),
                  (-24, 14, 180, "exit_west"), (24, 14, 180, "exit_north"),
                  (-8, 18, 180, "exit_north"), (8, 18, 180, "exit_north")],
        "boxes": [(-8, -8, 8, 8)],
        "spawns": [(-32, -20, -14, -12), (14, -20, 32, -12)], "max_pedestrians": 230},
    # 五出口大厅(缩到 76m, 长条形出生带贴近中线, 避免大尺度死区), 10 牌, 双岛台
    "train_011_five_exit": {
        "name": "Five Exit Hall", "size_x": 76, "size_z": 42,
        "exits": [{"id": "exit_west", "x": -37, "z": 0, "width": 1.9},
                  {"id": "exit_east", "x": 37, "z": 0, "width": 1.9},
                  {"id": "exit_north_w", "x": -18, "z": 20, "width": 1.6},
                  {"id": "exit_north_e", "x": 18, "z": 20, "width": 1.6},
                  {"id": "exit_south", "x": 0, "z": -20, "width": 1.7}],
        "signs": [(-28, -13, 0, "exit_south"), (-10, -13, 0, "exit_south"),
                  (10, -13, 0, "exit_south"), (28, -13, 0, "exit_east"),
                  (-26, 9, 180, "exit_west"), (-10, 9, 180, "exit_north_w"),
                  (10, 9, 180, "exit_north_e"), (26, 9, 180, "exit_east"),
                  (-18, 0, 90, "exit_north_w"), (18, 0, -90, "exit_south")],
        "boxes": [(-24, -2, -15, 6), (15, -2, 24, 6)],
        "spawns": [(-35, -17, -6, -9), (6, -17, 35, -9)], "max_pedestrians": 230},
    # 多挡板曲折通道, 3 出口, 6 牌
    "train_012_baffles": {
        "name": "Baffle Corridor", "size_x": 76, "size_z": 34,
        "exits": [{"id": "exit_west", "x": -37, "z": 0, "width": 1.7},
                  {"id": "exit_east", "x": 37, "z": 0, "width": 1.9},
                  {"id": "exit_north", "x": 0, "z": 16, "width": 1.5}],
        "signs": [(-26, -9, 0, "exit_north"), (-10, -9, 0, "exit_north"),
                  (8, -9, 0, "exit_north"), (24, -9, 0, "exit_east"),
                  (-20, 9, 180, "exit_west"), (16, 9, 180, "exit_east")],
        "walls": [(-30, -3, -14, -3, 0.8), (-2, 3, 14, 3, 0.8), (20, -3, 32, -3, 0.8)],
        "spawns": [(-34, -13, 0, -7), (0, -13, 34, -7)], "max_pedestrians": 190},
    # 小而密的紧凑厅, 3 出口, 6 牌(高密度压力)
    "train_013_small_dense": {
        "name": "Small Dense Hall", "size_x": 44, "size_z": 28,
        "exits": [{"id": "exit_west", "x": -21, "z": 0, "width": 1.6},
                  {"id": "exit_east", "x": 21, "z": 0, "width": 1.6},
                  {"id": "exit_south", "x": 0, "z": -13, "width": 1.5}],
        "signs": [(-13, -7, 0, "exit_south"), (0, -7, 0, "exit_south"),
                  (13, -7, 0, "exit_east"), (-10, 7, 180, "exit_west"),
                  (0, 7, 180, "exit_south"), (10, 7, 180, "exit_east")],
        "boxes": [(-4, 0, 4, 5)],
        "spawns": [(-19, -11, 19, -3)], "max_pedestrians": 170},
    # 大尺度稀疏厅(缩到 80m, 长条出生带), 5 出口, 10 牌, 中轴短墙
    "train_014_huge_sparse": {
        "name": "Large Sparse Hall", "size_x": 80, "size_z": 44,
        "exits": [{"id": "exit_west", "x": -39, "z": 0, "width": 2.0},
                  {"id": "exit_east", "x": 39, "z": 0, "width": 2.0},
                  {"id": "exit_north_w", "x": -19, "z": 21, "width": 1.7},
                  {"id": "exit_north_e", "x": 19, "z": 21, "width": 1.7},
                  {"id": "exit_south", "x": 0, "z": -21, "width": 1.8}],
        "signs": [(-30, -14, 0, "exit_south"), (-11, -14, 0, "exit_south"),
                  (11, -14, 0, "exit_south"), (30, -14, 0, "exit_east"),
                  (-28, 10, 180, "exit_west"), (-10, 10, 180, "exit_north_w"),
                  (10, 10, 180, "exit_north_e"), (28, 10, 180, "exit_east"),
                  (-19, 0, 90, "exit_north_w"), (19, 0, -90, "exit_south")],
        "walls": [(-10, -3, 10, -3, 0.9)],
        "spawns": [(-36, -18, -8, -9), (8, -18, 36, -9)], "max_pedestrians": 240},
    # 非对称偏置出口厅, 4 出口, 8 牌
    "train_015_asymmetric": {
        "name": "Asymmetric Exits Hall", "size_x": 68, "size_z": 40,
        "exits": [{"id": "exit_west", "x": -33, "z": -8, "width": 1.7},
                  {"id": "exit_east", "x": 33, "z": 8, "width": 2.0},
                  {"id": "exit_north", "x": -14, "z": 19, "width": 1.6},
                  {"id": "exit_south", "x": 16, "z": -19, "width": 1.6}],
        "signs": [(-22, -12, 0, "exit_south"), (-4, -12, 0, "exit_south"),
                  (14, -12, 0, "exit_east"), (26, -6, 0, "exit_east"),
                  (-24, 8, 180, "exit_west"), (-6, 8, 180, "exit_north"),
                  (12, 8, 180, "exit_north"), (24, 12, 180, "exit_east")],
        "walls": [(-16, -2, 2, -2, 0.8), (10, 2, 26, 2, 0.8)],
        "boxes": [(4, -16, 12, -10)],
        "spawns": [(-30, -16, 0, -6), (0, -16, 30, -6)], "max_pedestrians": 220},
}


def main() -> int:
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--out", default="runs/bim_layout_family_v2")
    args = ap.parse_args()
    out_root = Path(args.out)
    manifest = {"scene": "stages/bim/bim_hub.tscn", "layouts": []}
    for layout_id, cfg in NEW.items():
        d = out_root / layout_id
        d.mkdir(parents=True, exist_ok=True)
        graph = make_graph(layout_id, cfg)
        errors = validate(graph)
        if errors:
            raise ValueError(f"{layout_id} validation failed: {errors}")
        (d / "bim_evac_graph.json").write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "godot_layout.json").write_text(json.dumps(convert(graph), indent=2, ensure_ascii=False), encoding="utf-8")
        manifest["layouts"].append({"id": layout_id, "split": "train", "name": cfg["name"],
                                    "godot_layout": str((d / "godot_layout.json").resolve()),
                                    "n_exits": len(cfg["exits"]), "n_signs": len(cfg["signs"]),
                                    "max_pedestrians": cfg["max_pedestrians"],
                                    "size_m": [cfg["size_x"], cfg["size_z"]]})
    (out_root / "family_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(NEW)} layouts to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
