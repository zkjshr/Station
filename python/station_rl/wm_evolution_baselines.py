# 演化图集的三个对照基线测量（一次性产出 JSON,与 wm_field_evolution 同口径）
#
#   python3 -m station_rl.wm_evolution_baselines --out runs/figs_evolution
#
# 产出:
#   persistence_baseline.json   持续性基线(零模型:t0 真值场直接当预测)的逐布局 R²
#   openloop_two_domains.json   训练几何(heldout_sign) vs 留出几何(L_geom)的开环
#                               R² 对照,含 h=0 纯重建 R²(encode/decode 保真度)
#   h0_mass_ratio.json          h=0 纯重建的场内总质量/真值,逐布局 [min, 中位, max]
#
# 三个测量回答的问题:模型的开环场 R² 有多少是"场变得慢"白送的(持续性)、
# 跨未见几何有没有额外劣化(两域对照)、开环偏差的初始条件来源(h0 质量比)。
from __future__ import annotations

import argparse
import json

import numpy as np

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import load_cells_data
from station_rl.wm_field_evolution import (
    OCC_DENS,
    _layout_names,
    _pooled_r2,
    field_mass,
    layout_metrics,
    rollout_rows,
    truth_rows,
)


def _per_layout_rows(data):
    """-> [(layout_idx, rows)] 按布局分组(truth_rows 要求同组同出口数)。"""
    groups = []
    for li in sorted({int(data["layout_idx"][i]) for i in data["sel"]}):
        rows = [r for r in range(len(data["sel"]))
                if int(data["layout_idx"][data["sel"][r]]) == li]
        groups.append((li, rows))
    return groups


def persistence(data, horizon: int = 9, hs=(1, 3, 9)):
    """持续性基线:pred(t) = truth(t0),与模型评测完全同口径同掩码。"""
    out = {}
    for li, rows in _per_layout_rows(data):
        truth = truth_rows(data, rows, horizon)
        wm2 = truth["walk"] > 0
        per = {"dens": {}, "speed": {}}
        for h in hs:
            per["dens"][h] = _pooled_r2(truth["dens"][:, 0], truth["dens"][:, h], wm2)
            occ = wm2 & (truth["dens"][:, h] > OCC_DENS)
            per["speed"][h] = _pooled_r2(truth["speed"][:, 0], truth["speed"][:, h], occ)
        out[f"layout_idx_{li}"] = per
    return out


def openloop_two_domains(wm, domains, horizon: int = 9, eps_per_layout: int = 32):
    """两域开环对照:逐布局 h0 纯重建 R² + h9 开环 R²(密度/速度)。"""
    out = {}
    for tag, path in domains.items():
        data = load_cells_data(path, k=1, eps_per_layout=eps_per_layout)
        per = {}
        for li, rows in _per_layout_rows(data):
            pred = rollout_rows(wm, data, rows, horizon)
            truth = truth_rows(data, rows, horizon)
            wm2 = truth["walk"] > 0
            occ0 = wm2 & (truth["dens"][:, 0] > OCC_DENS)
            m = layout_metrics(pred, truth, horizon, 1000.0)
            per[f"layout_idx_{li}"] = {
                # t=0 全场速度为 0(刚生成),方差 0 -> speed_r2_h0 恒 nan,不记录
                "dens_r2_h0": _pooled_r2(pred["dens"][:, 0], truth["dens"][:, 0], wm2),
                "speed_r2_h0_nan": bool(np.isnan(_pooled_r2(
                    np.nan_to_num(pred["speed"][:, 0], nan=0.0),
                    truth["speed"][:, 0], occ0))),
                "dens_r2_h9": m["dens_r2"][horizon],
                "speed_r2_h9": m["speed_r2"][horizon],
            }
        out[tag] = per
    return out


def h0_mass_ratio(wm, domains, eps_per_layout: int = 6):
    """h=0 纯重建的场内总质量/真值,逐布局 [min, 中位, max]。"""
    out = {}
    for tag, path in domains.items():
        data = load_cells_data(path, k=1, eps_per_layout=eps_per_layout)
        data["npz_path"] = path  # _layout_names 要从原文件读布局名
        names = _layout_names(data)
        per = {}
        for li, rows in _per_layout_rows(data):
            pred = rollout_rows(wm, data, rows, 0)
            truth = truth_rows(data, rows, 0)
            mp = field_mass(pred["dens"], truth["walk"], truth["gp"]["cell"])[:, 0]
            mt = field_mass(truth["dens"], truth["walk"], truth["gp"]["cell"])[:, 0]
            r = mp / np.maximum(mt, 1e-9)
            per[names[li].replace(".json", "")] = [
                round(float(x), 3) for x in (r.min(), np.median(r), r.max())]
        out[tag] = per
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", default="runs/v4final/wm_s0/cell_wm.pt")
    ap.add_argument("--heldout-sign", default="runs/v3cal/data_heldout_sign.npz")
    ap.add_argument("--l-geom", default="runs/v3cal/data_L_geom.npz")
    ap.add_argument("--horizon", type=int, default=9)
    ap.add_argument("--out", default="runs/figs_evolution")
    a = ap.parse_args()

    import os
    os.makedirs(a.out, exist_ok=True)
    domains = {"heldout_sign": a.heldout_sign, "L_geom": a.l_geom}

    data_lg = load_cells_data(a.l_geom, k=1)
    pers = persistence(data_lg, a.horizon)
    json.dump(pers, open(f"{a.out}/persistence_baseline.json", "w"), indent=2)
    print("[persistence]", flush=True)
    for k, v in pers.items():
        print(f"  {k}: dens {v['dens']}  speed {v['speed']}", flush=True)

    wm = load_cell_wm(a.wm)
    two = openloop_two_domains(wm, domains, a.horizon)
    json.dump(two, open(f"{a.out}/openloop_two_domains.json", "w"), indent=2)
    print("[openloop_two_domains]", flush=True)
    for tag, per in two.items():
        for k, v in per.items():
            print(f"  {tag} {k}: h0 dens {v['dens_r2_h0']:.3f}  "
                  f"h9 dens {v['dens_r2_h9']:.3f}  h9 speed {v['speed_r2_h9']:.3f}",
                  flush=True)

    mass = h0_mass_ratio(wm, domains)
    json.dump(mass, open(f"{a.out}/h0_mass_ratio.json", "w"), indent=2,
              ensure_ascii=False)
    print("[h0_mass_ratio]", flush=True)
    for tag, per in mass.items():
        print(f"  {tag}: {json.dumps(per, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
