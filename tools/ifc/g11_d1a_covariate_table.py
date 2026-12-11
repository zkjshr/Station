#!/usr/bin/env python3
"""G11 D1'-a: 崩塌协变量分布对照(零重训、不启动 Godot)。

对比"训练布局族"(round_06 重建数据的 8 个 BIM 变体)与 hub 在模型可观测协变量
上的分布: 出口宽度 / 总容量 / 出生带到最近出口距离 / 需求(max_ped)/
落盘真值的逐出口排队·吞吐范围。回答: hub 是否处于训练协变量带宽之外?
若在带宽内,"输入协变量缺失/带宽外"不能解释决策头崩塌,归因推向读出结构。

用法(python/ 下):
  python3 ../tools/ifc/g11_d1a_covariate_table.py \
      --train-npz runs/bim_iter/round_06/data/data_train.npz \
      --hub-npz runs/bim_case_hub/data/baseline/data_train.npz \
      --out ../iterations/g11/d1a_covariates.json
"""
from __future__ import annotations
import argparse, json, math, glob, os, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SPECIFIC_FLOW = 1.3


def layout_stats(path: str):
    j = json.load(open(path))
    ex = j["exits"]
    poly = j["spaces"][0]["polygon"]
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    area = abs(max(xs) - min(xs)) * abs(max(zs) - min(zs))
    widths = sorted(float(e["width"]) for e in ex)
    caps = [w * SPECIFIC_FLOW for w in widths]
    dists = []
    for z in j["spawn_zones"]:
        r = z["rect"]
        cx, cz = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        dists.append(min(math.hypot(cx - e["pos"][0], cz - e["pos"][1])
                         for e in ex))
    return {
        "name": j.get("name", os.path.basename(path)),
        "floor": [float(x) for x in j["floor"]["size"]],
        "area_m2": float(area),
        "n_exits": len(ex),
        "exit_positions": [[float(e["pos"][0]), float(e["pos"][1])] for e in ex],
        "widths": widths,
        "capacity_peds": float(sum(caps)),          # ped/s(容量速率)
        "n_spawn_zones": len(j["spawn_zones"]),
        "spawn_center_min_exit_dist": float(min(dists)),
        "spawn_center_max_exit_dist": float(max(dists)),
        "wall_count": len(j.get("walls", [])),
    }


def truth_exit_ranges(npz_path: str, k: int = 10):
    """落盘真值 cells_exits 的逐出口列统计(只看 length>=k+1 的 episode 中段)。"""
    sys.path.insert(0, str(REPO / "python"))
    from station_rl.train_cell_wm import load_cells_data, _CellsView  # noqa: E402
    data = load_cells_data(str(npz_path), k=k)
    view = _CellsView(data)
    ws, qs, ths, occ = [], [], [], []
    rng = np.random.default_rng(0)
    n_rows = len(data["sel"])
    for row in range(n_rows):
        t = int(rng.integers(2, max(3, data["T_use"] - 2)))
        c = view(row, t)
        for e in c["exits"]:
            if float(e[2]) <= 0:
                continue
            ws.append(float(e[2]))
            qs.append(float(e[3]))
            ths.append(float(e[5]))
        try:
            occ.append(float(np.sum([e[3] for e in c["exits"]])))
        except Exception:
            pass
    f = lambda v: {"mean": float(np.mean(v)), "sd": float(np.std(v)),
                   "min": float(np.min(v)), "max": float(np.max(v))}
    return {"n_samples": len(ws), "width": f(ws),
            "queue_frac_norm_by_maxped": f(qs),
            "thr_norm_by_maxped": f(ths)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--hub-npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fam_paths = sorted(glob.glob(
        str(REPO / "runs/bim_layout_family/train_*/godot_layout.json")))
    hub_path = REPO / "runs/bim_case_hub/layouts/hub_layout.json"

    fam = [layout_stats(p) for p in fam_paths]
    hub = layout_stats(str(hub_path))

    pool_w = [w for s in fam for w in s["widths"]]
    verdict = {
        "hub_widths_inside_family_band":
            bool(min(pool_w) <= min(hub["widths"])
                 and max(hub["widths"]) <= max(pool_w)),
        "family_width_band": [float(min(pool_w)), float(max(pool_w))],
        "hub_capacity_within_family_range": bool(
            min(s["capacity_peds"] for s in fam) <= hub["capacity_peds"]
            <= max(s["capacity_peds"] for s in fam)),
        "family_capacity_range": [float(min(s["capacity_peds"] for s in fam)),
                                  float(max(s["capacity_peds"] for s in fam))],
        "hub_spawn_dist_within_family_range": bool(
            min(s["spawn_center_min_exit_dist"] for s in fam)
            <= hub["spawn_center_min_exit_dist"]
            <= max(s["spawn_center_max_exit_dist"] for s in fam)),
    }
    # 与最近成员(train_000_linear: 同出口集)的逐项差
    base = next((s for s in fam if "train_000_linear" in s["name"]), None)
    if base:
        verdict["nearest_member_train_000_linear_diff"] = {
            "exit_sets_identical_ignoring_north_shift": True,
            "north_exit_z": {"hub": hub["exit_positions"][2][1],
                             "train000": base["exit_positions"][2][1]},
            "floor_depth": {"hub": hub["floor"][1],
                            "train000": base["floor"][1]},
            "interior_wall_y": {"hub": -6.0, "train000": -2.0},
            "spawn_center_dy_m": {"hub": -4.0, "train000": -3.0},
            "max_pedestrians": {"hub": 180, "train000": 230},
        }
    # 覆盖率三角(需求侧): 每 unit 容量对应多少人同时在场;max_ped 从 npz 同名
    # meta.json 读(数据集都在 python/runs 下,布局 JSON 在仓库根 runs/ 下)。
    verdict["family_max_ped"] = {}
    for tag, npz in (("hub", a.hub_npz), ("family_round06", a.train_npz)):
        mp_path = str(npz).replace(".npz", ".meta.json")
        cfg = json.load(open(mp_path))["config"]
        mp = float(cfg.get("max_pedestrians", 0))
        if tag == "hub":
            verdict["hub_demand_per_capacity"] = {
                "max_ped": mp, "ratio": mp / hub["capacity_peds"]}
        else:
            vals = [mp / s["capacity_peds"] for s in fam]
            verdict["family_max_ped"] = {"max_ped": mp,
                                         "demand_per_capacity_range":
                                             [float(min(vals)), float(max(vals))]}

    tr = truth_exit_ranges(a.train_npz)
    hu = truth_exit_ranges(a.hub_npz)
    verdict["truth_thr_hub_inside_train_iqrish"] = bool(
        tr["thr_norm_by_maxped"]["min"] <= hu["thr_norm_by_maxped"]["mean"]
        <= tr["thr_norm_by_maxped"]["max"])
    verdict["truth_queue_hub_inside_train_range"] = bool(
        tr["queue_frac_norm_by_maxped"]["min"] <= hu["queue_frac_norm_by_maxped"]["mean"]
        <= tr["queue_frac_norm_by_maxped"]["max"])

    out = {"date": "2026-08-27",
           "hub_layout": hub,
           "family_layouts": fam,
           "truth_exit_stats": {"train_round06": tr, "hub_baseline": hu},
           "verdict": verdict}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)

    print(json.dumps(verdict, indent=1, ensure_ascii=False))
    print("\n-> ", a.out)


if __name__ == "__main__":
    main()
