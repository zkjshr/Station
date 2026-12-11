"""WM 推理吞吐 benchmark(2026-08-23,T1:「高效」主张的定量证据)。

测什么:
1. 动力学步进速率(step/s):GRU 滚动 —— 模型内搜索的内层循环
2. 全读数速率(step/s):step + decode_density/kinematics/exits —— 完整预测
3. 起点编码速率(encode_state+encode_ctx)/episode —— 搜索外层的一次性成本
4. 按所选 episode 的真实平均 length 换算 episode 当量(不含起点编码)

仿真器对照通过 --godot-benchmark 读取当前实测 JSON,固定选择动画关闭记录;
不在脚本内复用历史 ep/s 或固定 episode 长度。
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import (DEFAULT_K, MACRO_ACTION_REPEAT,
    _CellsView, load_cells_data)

SIM_STEP_S = 2.0


def current_godot_baseline(path: str, peds: int = 1000) -> dict:
    rows = json.load(open(path))
    matches = [r for r in rows if not r.get("anim_on", True)
               and int(r.get("peds", -1)) == peds]
    if len(matches) != 1:
        raise ValueError(f"Godot 基准应有且仅有一条动画关闭、peds={peds} 的记录")
    r = matches[0]
    steps, wall = int(r["steps"]), float(r["wall_s"])
    if steps <= 0 or wall <= 0:
        raise ValueError("Godot 基准的 steps 与 wall_s 必须为正")
    steps_per_s = steps / wall
    return {"source": path, "anim_on": False, "peds": peds,
            "instances": int(r.get("instances", 1)),
            "steps": steps, "wall_s": wall,
            "steps_per_s": steps_per_s,
            "macro_steps_per_s": steps_per_s / MACRO_ACTION_REPEAT,
            "episodes_per_s": 1.0 / wall,
            "sim_seconds_per_s": steps * SIM_STEP_S / wall}


def episode_macro_steps(npz_path: str, sel) -> float:
    with np.load(npz_path) as d:
        lengths = np.asarray(d["length"])[list(sel)]
    if not len(lengths):
        raise ValueError("没有用于 episode 当量换算的有效 length")
    return float(lengths.mean())


@torch.no_grad()
def bench(wm, npz_path: str, batch: int, steps: int, k: int = DEFAULT_K) -> dict:
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    geo = bool(getattr(wm, "geo_feat", False))
    rows = list(range(min(batch, len(d["sel"]))))
    # 真实图(含批内牌数/出口数混合,代表实际负载)
    sb, cb = build_batch([view(r, 0) for r in rows],
                         [d["actions"][r, 0] for r in rows], geo=geo)

    t0 = time.perf_counter()
    z = wm.encode_state(sb)
    c, h = wm.encode_ctx(cb)
    t_enc = time.perf_counter() - t0

    # 1) 纯动力学滚动
    torch.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    for _ in range(steps):
        z = wm.dynamics_step(z, c)
    t_dyn = time.perf_counter() - t0

    # 2) 全读数只测 checkpoint 实际拥有的头;无附加头时如实记 N/A。
    channels = [name for name, flag in (
        ("density", getattr(wm, "dens_recon", False)),
        ("exits", getattr(wm, "exit_head", False)),
        ("kinematics", getattr(wm, "kin_recon", False))) if flag]
    t_full = None
    if channels:
        z = wm.encode_state(sb)
        t0 = time.perf_counter()
        for _ in range(steps):
            z = wm.dynamics_step(z, c)
            if getattr(wm, "dens_recon", False):
                _ = wm.decode_density(z, h, cb)
            if getattr(wm, "exit_head", False):
                _ = wm.decode_exits(z, h, cb)
            if getattr(wm, "kin_recon", False):
                _ = wm.decode_kinematics(z, h, cb)
        t_full = time.perf_counter() - t0

    # 3) ctx 编码(换动作序列 = 换 c,模型内搜索的候选侧成本)
    t0 = time.perf_counter()
    for _ in range(max(1, steps // 10)):
        _, _ = wm.encode_ctx(cb)
    t_ctx = (time.perf_counter() - t0) / max(1, steps // 10)

    n = len(rows)
    ep_macro_steps = episode_macro_steps(npz_path, d["sel"])
    dyn_steps_per_s = steps * n / t_dyn
    full_steps_per_s = steps * n / t_full if t_full is not None else None
    return {"batch": n, "steps": steps,
            "enc_s_per_ep_batch": t_enc / max(1, 1),
            "dyn_steps_per_s": dyn_steps_per_s,
            "full_steps_per_s": full_steps_per_s,
            "readout_channels": channels,
            "macro_steps_per_episode": ep_macro_steps,
            "dyn_episodes_per_s": dyn_steps_per_s / ep_macro_steps,
            "full_episodes_per_s": (full_steps_per_s / ep_macro_steps
                                    if full_steps_per_s is not None else None),
            "ctx_enc_s_per_candidate": t_ctx / n,
            "dyn_ms_per_step_single": 1000.0 * t_dyn / steps,
            "full_ms_per_step_single": (1000.0 * t_full / steps
                                        if t_full is not None else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--out", default="")
    ap.add_argument("--godot-benchmark", default="",
                    help="当前 godot_benchmark.json;提供后使用其实测基线")
    ap.add_argument("--godot-peds", type=int, default=1000)
    a = ap.parse_args()

    wm = load_cell_wm(a.wm)
    wm.eval()
    sim_baseline = (current_godot_baseline(a.godot_benchmark, a.godot_peds)
                    if a.godot_benchmark else None)
    print("WM 推理吞吐(CPU,torch 线程默认);1 宏步 = %.0f 仿真秒"
          % (MACRO_ACTION_REPEAT * SIM_STEP_S))
    if sim_baseline:
        print("当前 Godot 基线: peds=%d 动画关 %.4f ep/s, %.4f 宏步/s"
              % (a.godot_peds, sim_baseline["episodes_per_s"],
                 sim_baseline["macro_steps_per_s"]))
    res = []
    for b in a.batches:
        r = bench(wm, a.npz, b, a.steps, a.k)
        res.append(r)
        print("batch=%-3d  动力学 %8.0f 步/s  ctx编码 %.2f ms/候选"
              % (r["batch"], r["dyn_steps_per_s"],
                 1000 * r["ctx_enc_s_per_candidate"]))
        if r["full_steps_per_s"] is not None:
            print("           全读数 %8.0f 步/s(单条 %.2f ms/步),episode %.2f ep/s"
                  % (r["full_steps_per_s"], r["full_ms_per_step_single"],
                     r["full_episodes_per_s"]))
        else:
            print("           全读数 N/A(checkpoint 无 density/exits/kinematics 头)")
        print("           动力学 episode 当量: %.2f ep/s(平均 %.2f 宏步/ep)"
              % (r["dyn_episodes_per_s"], r["macro_steps_per_episode"]))
        if sim_baseline:
            rate = r["full_steps_per_s"] or r["dyn_steps_per_s"]
            kind = "全读数" if r["full_steps_per_s"] is not None else "动力学"
            print("           %s宏步加速比(不含起点编码): %.1f×当前 Godot 单实例"
                  % (kind, rate / sim_baseline["macro_steps_per_s"]))
    if a.out:
        json.dump({"wm": a.wm, "results": res,
                   "macro_step_s": MACRO_ACTION_REPEAT * SIM_STEP_S,
                   "episode_equivalent": "mean selected length; rollout only",
                   "sim_baseline": sim_baseline},
                  open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
