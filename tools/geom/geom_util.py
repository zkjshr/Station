"""画图共用的几何数据。优先读引擎导出的 scene_geom_*.json（runs/collection_sight/geom/dump_geom.gd 生成，
含 exits / signs / hot_rect / floor_size / obstacle_polys）；若给的是旧的 scene_diag.json（只有障碍脚印），
则退回 2026-11-28 15:50 那版硬编码的出口数据（模型挪动之前，现在只用于核对旧图）。"""
import json
def load_geom(path):
    d = json.load(open(path))
    if "exits" in d:
        ZONE, DOOR, ELAB, EXITS = {}, {}, {}, {}
        for e in d["exits"]:
            z = e["zone_rect"]; a, b = e["door_span"]; cx = 0.5 * (z[0] + z[2]); north = z[1] < 0
            ZONE[e["id"]] = list(z); EXITS[e["id"]] = e
            if e["axis"] == "x":      # 上/下出口：门线沿 x，墙在绿区外侧
                DOOR[e["id"]] = [a, b, z[1] - 2.0, z[1]] if north else [a, b, z[3], z[3] + 2.0]
                ELAB[e["id"]] = (cx + 7.5, z[3] + 3.4) if north else (cx + 7.5, z[1] - 1.6)
            else:                     # 左/右出口：门线沿 z
                east = z[0] > 0
                DOOR[e["id"]] = [z[2], z[2] + 2.0, a, b] if east else [z[0] - 2.0, z[0], a, b]
                ELAB[e["id"]] = (z[0] - 4.8, z[3] + 3.1) if east else (z[0] - 4.2, z[3] + 3.1)
        # 场景 mesh 的绿色 footprint（2026-11-29 用户裁定吸收区=场景绿区,RGB 51,191,87）
        GREEN = []
        for k, boxes in d.get("mesh_colors", {}).items():
            try:
                rgb = [int(x) for x in k.split(",")]
            except Exception:
                continue
            if abs(rgb[0] - 51) <= 5 and abs(rgb[1] - 191) <= 5 and abs(rgb[2] - 87) <= 5:
                GREEN += boxes          # [x0, z0, x1, z1] x n
        return dict(polys=d["obstacle_polys"], ZONE=ZONE, DOOR=DOOR, ELAB=ELAB, exits=d["exits"], EIDS=[e["id"] for e in d["exits"]],
                    GREEN=GREEN,
                    signs=d.get("signs"), hot_rect=d.get("hot_rect"), floor=d.get("floor_size"), spawn_domain=d.get("spawn_domain"), source="engine")
    ZONE = {"exit_e1": [37.80, -17.23, 39.80, 15.92], "exit_n3": [-19.39, 62.62, 19.37, 64.62],
            "exit_s0": [-19.39, -65.93, 19.37, -63.93], "exit_w2": [-39.82, -17.23, -37.82, 15.92]}
    DOOR = {"exit_e1": [39.80, 41.9, -5.97, 5.21], "exit_n3": [-5.60, 5.59, 64.62, 66.6],
            "exit_s0": [-5.60, 5.59, -67.9, -65.93], "exit_w2": [-41.9, -39.82, -5.97, 5.21]}
    ELAB = {"exit_e1": (33.0, 19.0), "exit_n3": (7.5, 61.0), "exit_s0": (7.5, -60.5), "exit_w2": (-38.0, 19.0)}
    return dict(polys=d["obstacle_polys"], ZONE=ZONE, DOOR=DOOR, ELAB=ELAB, exits=None, EIDS=["exit_e1", "exit_n3", "exit_s0", "exit_w2"],
                signs=None, hot_rect=d.get("hot_rect"), floor=None, spawn_domain=None, source="legacy")
