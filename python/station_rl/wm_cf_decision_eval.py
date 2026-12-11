#!/usr/bin/env python3
"""cf 决策任务评测（预注册:docs/superpowers/plans/2026-09-02-rooms-cf-decision-eval.md）。

同初始状态(副本组)、不同臂(牌→出口策略)的候选排序:
从 t0=0 闭门滚动 k 步,在同一滚动链上并排读三个读数臂——
  thr    = 出口头累积吞吐(主,第五章程读数)
  value  = value 头 h=0 整窗读数(what-if 官方口径)
  reward = reward 头滚动累计(阴性对照,已知弱传感器)
真值 = episode_exit_throughput[:, :k] 累计。
配对准确率按 |真值差| 加权(与 cf_rank_loss 同口径)。

用法:
  python3 -m station_rl.wm_cf_decision_eval --wm runs/rooms_v1/ra08_s0/cell_wm.pt \
      --npz runs/rooms_v1/data_L_geom.npz --out runs/rooms_v1/cf_decision_s0_L_geom.json
"""
import argparse
import itertools
import json

import numpy as np
import torch

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import (_CellsView, _spearman, build_cf_groups,
                                      episode_exit_throughput, load_cells_data,
                                      make_batch)

ARMS = ("thr", "value", "reward")


@torch.no_grad()
def evaluate(wm, data, k):
    if not bool(getattr(wm, "exit_head", False)):
        raise SystemExit("模型没开 exit_head,无法读 thr 臂")
    groups = build_cf_groups(data)
    thr_total = episode_exit_throughput(data)                # [N_sel, T]
    view = _CellsView(data)
    n_pairs = 0
    w_sum = {a: 0.0 for a in ARMS}
    w_hit = {a: 0.0 for a in ARMS}
    u_hit = {a: 0.0 for a in ARMS}
    top1 = {a: [] for a in ARMS}
    rho = {a: [] for a in ARMS}
    pair_dt, pair_hit = [], {a: [] for a in ARMS}   # L2: 分辨曲线原始对
    for rows in groups:
        if len(rows) < 2:
            continue
        batch = make_batch(view, data, rows, 0, k,
                           geo=getattr(wm, "geo_feat", False))
        n0 = np.asarray(batch["steps"][0][0]["nodes"])
        for i in range(1, len(rows)):
            if not np.allclose(n0[0:1], n0[i:i + 1], atol=1e-5):
                raise RuntimeError("cf 组初始状态不一致(分组键错)")
        z = wm.encode_state(batch["steps"][0][0])
        pred = {a: torch.zeros(len(rows)) for a in ("thr", "reward")}
        pred["value"] = None
        for h in range(k):
            c, hctx = wm.encode_ctx(batch["steps"][h][1])
            z, r, v, _ = wm.step(z, c)
            if h == 0:
                pred["value"] = v.clone()
            pred["reward"] += r
            em = torch.as_tensor(batch["steps"][h][1]["exit_mask"])
            e = wm.decode_exits(z, hctx, batch["steps"][h][1])
            pred["thr"] += (e[..., 1] * em).sum(-1)
        true = torch.as_tensor(thr_total[rows, :k].sum(axis=1),
                               dtype=torch.float32)
        for a in ARMS:
            rho[a].append(_spearman(pred[a].numpy(), true.numpy()))
            top1[a].append(float(int(torch.argmax(pred[a]).item())
                                 == int(torch.argmax(true).item())))
        for i, j in itertools.combinations(range(len(rows)), 2):
            dt = float(true[i] - true[j])
            if abs(dt) < 1e-12:
                continue
            n_pairs += 1
            w = abs(dt)
            pair_dt.append(w)
            for a in ARMS:
                dp = float(pred[a][i] - pred[a][j])
                ok = float(np.sign(dp) == np.sign(dt))
                w_hit[a] += w * ok
                w_sum[a] += w
                u_hit[a] += ok
                pair_hit[a].append(ok)
    out = {"k": k, "n_groups": len(groups), "n_pairs": n_pairs,
           "pair_dt": pair_dt,
           "pair_hit": {a: pair_hit[a] for a in ARMS}}
    for a in ARMS:
        out[a] = {
            "acc_w": w_hit[a] / max(w_sum[a], 1e-12),
            "acc_uw": u_hit[a] / max(n_pairs, 1),
            "spearman": float(np.mean(rho[a])) if rho[a] else float("nan"),
            "top1": float(np.mean(top1[a])) if top1[a] else float("nan"),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    wm = load_cell_wm(a.wm)
    data = load_cells_data(a.npz, k=a.k)
    print("episodes=%d cell=%s" % (len(data["sel"]), data["cell"]))
    rep = evaluate(wm, data, a.k)
    print("groups=%d pairs=%d" % (rep["n_groups"], rep["n_pairs"]))
    for arm in ARMS:
        r = rep[arm]
        print("%-6s 加权 %.3f  非加权 %.3f  Spearman %.3f  Top-1 %.3f"
              % (arm, r["acc_w"], r["acc_uw"], r["spearman"], r["top1"]))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print("写入 %s" % a.out)


if __name__ == "__main__":
    main()
