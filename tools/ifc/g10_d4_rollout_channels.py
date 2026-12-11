#!/usr/bin/env python3
"""G10 D4: H*=0 失败通道分解(零重训)。

对每个 checkpoint 在 hub(未见) 与训练集上,逐 h=1..k 比较两条链的四通道误差:
- teacher-forced: 每步用真值 z_t = encode_state(真实观测) 解码;
- closed-loop:    从 z_0 滚动,解码用想象 z。
通道: reward(单步) / density(密度场) / kin(速度场) / exit([排队,吞吐])。
定位**第一个退化的通道**与起始 h,并报 hub vs 训练集的 reward 方差/尺度比。
纯 torch 读数,不重训、不启动 Godot。
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from station_rl.cell_state import (DENS_COL, KIN_COLS, EXIT_QUEUE_COL,  # noqa: E402
                                   EXIT_THR_COL)
from station_rl.cell_world_model import load_cell_wm  # noqa: E402
from station_rl.train_cell_wm import (_CellsView, load_cells_data,  # noqa: E402
                                      make_batch)

CHANNELS = ["reward", "density", "kin", "exit_queue", "exit_thr"]


@torch.no_grad()
def diagnose(wm, data, k, n_windows=4, seed=0):
    geo = bool(getattr(wm, "geo_feat", False))
    rng = np.random.default_rng(seed)
    view = _CellsView(data, geo=geo)
    N = len(data["sel"])
    # 每通道每 h 累计 (teacher_se, closed_se, norm) ;reward 用残差和计数
    acc = {ch: {h: {"t_se": 0.0, "c_se": 0.0, "n": 0.0, "t_sum": 0.0, "t_sq": 0.0}
                for h in range(k)} for ch in CHANNELS}

    def add(ch, h, pred_t, pred_c, true, mask):
        mask = mask.to(pred_t.dtype)
        norm = float(mask.sum())
        if norm <= 0:
            return
        acc[ch][h]["t_se"] += float(((pred_t - true) ** 2 * mask).sum())
        acc[ch][h]["c_se"] += float(((pred_c - true) ** 2 * mask).sum())
        acc[ch][h]["n"] += norm
        acc[ch][h]["t_sum"] += float((true * mask).sum())
        acc[ch][h]["t_sq"] += float(((true ** 2) * mask).sum())

    for _ in range(n_windows):
        t0 = int(rng.integers(0, max(1, data["T_use"] - k)))
        rows = np.arange(N)
        batch = make_batch(view, data, rows, t0, k, geo=geo)
        # teacher 真值 z
        z_true = [wm.encode_state(batch["steps"][t][0]) for t in range(k + 1)]
        z_roll = [z_true[0]]
        for t in range(k):
            sb_t, ctx_t = batch["steps"][t]
            c_t, h_t = wm.encode_ctx(ctx_t)
            zt = z_true[t]
            zc = z_roll[t]
            # reward(单步)
            _, rt, _, _ = wm.step(zt, c_t)
            _, rc, _, _ = wm.step(zc, c_t)
            r_true = torch.as_tensor(batch["rewards"][:, t], dtype=rt.dtype)
            ones = torch.ones_like(rt)
            add("reward", t, rt, rc, r_true, ones)
            # density
            if getattr(wm, "dens_recon", False):
                nodes = torch.as_tensor(sb_t["nodes"])
                cm = torch.as_tensor(sb_t["cell_mask"])
                pd_t = wm.decode_density(zt, h_t, ctx_t)
                pd_c = wm.decode_density(zc, h_t, ctx_t)
                add("density", t, pd_t, pd_c, nodes[:, :, DENS_COL], cm)
            # kin
            if getattr(wm, "kin_recon", False):
                nodes = torch.as_tensor(sb_t["nodes"])
                cm3 = torch.as_tensor(sb_t["cell_mask"]).unsqueeze(-1)
                pk_t = wm.decode_kinematics(zt, h_t, ctx_t)
                pk_c = wm.decode_kinematics(zc, h_t, ctx_t)
                tk = nodes[:, :, list(KIN_COLS)]
                add("kin", t, pk_t, pk_c, tk, cm3.expand_as(pk_t))
            # exit [queue, thr]
            if getattr(wm, "exit_head", False):
                nodes = torch.as_tensor(sb_t["nodes"])
                ei = torch.as_tensor(ctx_t["exit_idx"])
                em = torch.as_tensor(ctx_t["exit_mask"]).to(torch.float32)
                flat = nodes.reshape(-1, nodes.shape[-1])
                tgt_q = flat.index_select(0, ei.reshape(-1))[:, EXIT_QUEUE_COL].reshape(*ei.shape)
                tgt_t = flat.index_select(0, ei.reshape(-1))[:, EXIT_THR_COL].reshape(*ei.shape)
                pe_t = wm.decode_exits(zt, h_t, ctx_t)
                pe_c = wm.decode_exits(zc, h_t, ctx_t)
                add("exit_queue", t, pe_t[..., 0], pe_c[..., 0], tgt_q, em)
                add("exit_thr", t, pe_t[..., 1], pe_c[..., 1], tgt_t, em)
            # 推进 closed 链
            with torch.no_grad():
                z_next, _, _, _ = wm.step(zc, c_t)
            z_roll.append(z_next)

    per_h = []
    for h in range(k):
        row = {"h": h + 1}
        for ch in CHANNELS:
            a = acc[ch][h]
            if a["n"] <= 0:
                continue
            tmse = a["t_se"] / a["n"]
            cmse = a["c_se"] / a["n"]
            mean = a["t_sum"] / a["n"]
            var = max(a["t_sq"] / a["n"] - mean ** 2, 1e-12)
            row[ch] = {"teacher_mse": float(tmse), "closed_mse": float(cmse),
                       "truth_var": float(var),
                       "closed_R2": float(1.0 - cmse / var),
                       "teacher_R2": float(1.0 - tmse / var),
                       "closed_over_teacher": float(cmse / max(tmse, 1e-12))}
        per_h.append(row)
    return per_h


def reward_stats(data):
    # load_cells_data 已把 sel episode 截断到共同 T_use,rewards 全部有效(无填充)
    r = data["rewards"].detach().cpu().numpy()
    maxped = None
    try:
        with np.load(data["npz_path"]) as d0:
            if "max_pedestrians" in d0.files:
                maxped = float(np.asarray(d0["max_pedestrians"]).mean())
    except Exception:
        pass
    return {"reward_mean": float(r.mean()), "reward_var": float(r.var()),
            "n_episodes": int(len(data["sel"])), "T_use": int(data["T_use"]),
            "max_ped": maxped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-list", required=True)
    ap.add_argument("--hub-npz", required=True)
    ap.add_argument("--train-npz", default="")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--reward-scale", type=float, default=9.163860321044922)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    jobs = []
    for line in open(a.ckpt_list):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tag, path = line.split("\t") if "\t" in line else (line, line)
        jobs.append((tag.strip(), path.strip()))

    hub = load_cells_data(a.hub_npz, k=a.k, reward_scale=a.reward_scale)
    datasets = {"hub": hub}
    if a.train_npz:
        datasets["train"] = load_cells_data(a.train_npz, k=a.k, reward_scale=a.reward_scale)
    rstats = {name: reward_stats(d) for name, d in datasets.items()}

    out = {"k": a.k, "reward_scale": a.reward_scale, "reward_stats": rstats, "per_ckpt": {}}
    for tag, path in jobs:
        if not os.path.exists(path) or os.path.islink(path) and not os.path.exists(os.path.realpath(path)):
            out["per_ckpt"][tag] = {"error": f"missing/broken {path}"}
            print(f"[skip] {tag}")
            continue
        wm = load_cell_wm(path)
        res = {}
        for name, d in datasets.items():
            per_h = diagnose(wm, d, a.k)
            res[name] = per_h
            # 摘要: 每通道第一个 closed_R2<0 的 h
            first_fail = {}
            for ch in CHANNELS:
                for row in per_h:
                    if ch in row and row[ch]["closed_R2"] < 0.0:
                        first_fail[ch] = row["h"]
                        break
                else:
                    first_fail[ch] = None
            res[name + "_first_fail_h"] = first_fail
        out["per_ckpt"][tag] = res
        print(f"[ok] {tag}")
        for name in datasets:
            ff = res[name + "_first_fail_h"]
            print(f"   {name:5s} 首个 closed_R2<0 的 h: {ff}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\nreward_stats: {json.dumps(rstats, ensure_ascii=False)}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
