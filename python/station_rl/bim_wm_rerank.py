"""G10 D1: 物理分数重排(零重训,纯新增读数,不改模型权重)。

G9 的 what-if 排序只用 value 头(塑形 reward)。本模块在同一条闭环想象链上,
每一步额外用 ``wm.decode_exits(z, h, ctx)`` 读逐出口 [排队, 吞吐](exit 头在
G9 训练中已拟合 EXIT_QUEUE_COL/EXIT_THR_COL,但从未用于候选排序),累计 k 步得:

- score_thr   = 累计总吞吐(归一化人数,越大越好)
- score_queue = -累计排队(排队缓解,越大越好)
- score_combo = z(thr) - z(queue)(跨候选标准化)

并与现有 value / roll-reward 口径并列,对 120s 微观真值的 reward 排序与疏散人数
排序两版分别算 Spearman / rank-1 / Top-3 overlap。

只读:加载已有 checkpoint + npz,不训练、不启动 Godot。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from station_rl.cell_state import cells_to_graph, collate_cell_graphs, set_action_edges
from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import _CellsView, load_cells_data
from station_rl.bim_wm_case_eval import DEFAULT_CANDIDATES


# --- 纯函数(单元测试覆盖) -------------------------------------------------

def avg_ranks(x) -> np.ndarray:
    """降序排名(1=最大),并列取平均名次。与 aggregate_seed_bands 同口径。"""
    x = np.asarray(x, dtype=float)
    order = np.argsort(-x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(score_by_id: dict, truth_by_id: dict) -> float:
    keys = sorted(set(score_by_id) & set(truth_by_id))
    if len(keys) < 2:
        return float("nan")
    ra = avg_ranks([score_by_id[k] for k in keys])
    rb = avg_ranks([truth_by_id[k] for k in keys])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_ids(score_by_id: dict, k: int = 3) -> list:
    return [i for i, _ in sorted(score_by_id.items(), key=lambda x: -x[1])[:k]]


def rank_metrics(score_by_id: dict, truth_by_id: dict, k: int = 3) -> dict:
    """一种分数对一版真值的排序指标。分数/真值都按"越大越好"。"""
    pred_top = topk_ids(score_by_id, k)
    true_top = topk_ids(truth_by_id, k)
    return {
        "spearman": spearman(score_by_id, truth_by_id),
        "rank1_correct": bool(pred_top[0] == true_top[0]) if pred_top else False,
        "topk_overlap": len(set(pred_top) & set(true_top)) / float(k),
        "pred_topk": pred_top,
        "true_topk": true_top,
        "pred_rank1": pred_top[0] if pred_top else None,
        "true_rank1": true_top[0] if true_top else None,
    }


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=0)
    if sd < 1e-12:
        return np.zeros_like(x)
    return (x - x.mean()) / sd


# --- 闭环想象 + 物理读数 ---------------------------------------------------

@torch.no_grad()
def physical_whatif(ckpt: str, npz_path: str,
                    candidates: Iterable[tuple] | None = None,
                    k: int = 10, rows: int = 6, t0: int = 0, seed: int = 0,
                    reward_scale: float | None = None) -> dict:
    """与 whatif_rank 同一条想象链,额外累计 exit 头的吞吐/排队。"""
    wm = load_cell_wm(ckpt)
    if not getattr(wm, "exit_head", False):
        raise RuntimeError("该 checkpoint 未开启 exit_head,无法读物理分数")
    geo = bool(getattr(wm, "geo_feat", False))
    data = load_cells_data(npz_path, k=k, reward_scale=reward_scale)
    rng = np.random.default_rng(seed)
    all_rows = np.arange(len(data["sel"]))
    use_rows = (all_rows if rows <= 0 else
                rng.choice(all_rows, size=min(rows, len(all_rows)), replace=False))
    view = _CellsView(data)
    cells0 = [view(int(r), int(t0)) for r in use_rows]
    state_graphs = [set_action_edges(cells_to_graph(c, geo=geo), None) for c in cells0]
    state_batch = collate_cell_graphs(state_graphs, "nodes")
    z0 = wm.encode_state(state_batch)
    n = len(use_rows)
    cands = [(cid, list(a)) for cid, a in (candidates or DEFAULT_CANDIDATES)]

    per_cand = []
    total_ms = 0.0
    for cid, acts in cands:
        acts = [int(x) for x in acts]
        t_start = time.perf_counter()
        _, ctx_batch = build_batch(cells0, [acts] * n, geo=geo)
        z = z0
        cum_r = torch.zeros(n)
        cum_thr = torch.zeros(n)
        cum_queue = torch.zeros(n)
        occ_series = []
        # t=0 初始总占据(由 z0 解码密度,所有候选共享)
        def total_occ(zz, hh, cbt):
            c_, hh_ = wm.encode_ctx(cbt) if hh is None else (None, hh)
            dens = wm.decode_density(zz, hh_, cbt)       # [B,N] 归一化密度
            cm = torch.as_tensor(cbt["cell_mask"]).to(dens.dtype)
            return (dens * cm).sum(-1)
        occ0 = None
        val = None
        for hi in range(k):
            c, h = wm.encode_ctx(ctx_batch)
            z, r, v, _done = wm.step(z, c)
            e = wm.decode_exits(z, h, ctx_batch)          # [B,E,2] = [queue, thr]
            em = torch.as_tensor(ctx_batch["exit_mask"]).to(e.dtype)
            cum_thr = cum_thr + (e[..., 1] * em).sum(-1)
            cum_queue = cum_queue + (e[..., 0] * em).sum(-1)
            cum_r = cum_r + r
            if getattr(wm, "dens_recon", False):
                occ = total_occ(z, h, ctx_batch)
                if hi == 0:
                    occ0 = total_occ(z0, wm.encode_ctx(ctx_batch)[1], ctx_batch)
                occ_series.append(occ)
            if val is None:
                val = v
        total_ms += (time.perf_counter() - t_start) * 1000.0
        rs = float(data["reward_scale"])
        entry = {
            "id": cid, "actions": acts,
            "value": float(val.detach().cpu().numpy().mean() * rs),
            "roll_reward": float(cum_r.detach().cpu().numpy().mean() * rs),
            "thr_norm": float(cum_thr.detach().cpu().numpy().mean()),
            "queue_norm": float(cum_queue.detach().cpu().numpy().mean()),
            "thr_std": float(cum_thr.detach().cpu().numpy().std(ddof=0)),
            "queue_std": float(cum_queue.detach().cpu().numpy().std(ddof=0)),
        }
        if occ_series:
            occ0_m = float(occ0.detach().cpu().numpy().mean())
            occ_end = float(occ_series[-1].detach().cpu().numpy().mean())
            occ_mean = float(torch.stack(occ_series).mean().detach().cpu().numpy().mean())
            entry["dens_evac"] = occ0_m - occ_end      # 净撤离(密度下降),越大越好
            entry["dens_rem"] = -occ_mean             # 负的全程平均剩余占据,越大越好
        per_cand.append(entry)
    # 跨候选标准化组合分(queue 越大越差 -> 负号)
    thr_v = np.array([c["thr_norm"] for c in per_cand])
    que_v = np.array([c["queue_norm"] for c in per_cand])
    z_thr = zscore(thr_v)
    z_que = zscore(que_v)
    ev_v = np.array([c.get("dens_evac", 0.0) for c in per_cand])
    rm_v = np.array([c.get("dens_rem", 0.0) for c in per_cand])
    for i, c in enumerate(per_cand):
        c["score_thr"] = float(thr_v[i])
        c["score_queue"] = float(-que_v[i])     # 排队缓解,越大越好
        c["score_combo"] = float(z_thr[i] - z_que[i])
        c["score_value"] = c["value"]
        c["score_roll"] = c["roll_reward"]
        c["score_dens_evac"] = float(ev_v[i])
        c["score_dens_rem"] = float(rm_v[i])
    return {"checkpoint": os.path.abspath(ckpt), "npz": os.path.abspath(npz_path),
            "n_initial_states": int(n), "t0_macro": int(t0), "k_macro": int(k),
            "reward_scale": float(data["reward_scale"]),
            "candidate_ms_mean": total_ms / len(cands),
            "candidates": per_cand}


SCORE_KEYS = ["value", "roll", "thr", "queue", "combo", "dens_evac", "dens_rem"]


def scores_of(phys: dict, score: str) -> dict:
    keymap = {"value": "score_value", "roll": "score_roll", "thr": "score_thr",
              "queue": "score_queue", "combo": "score_combo",
              "dens_evac": "score_dens_evac", "dens_rem": "score_dens_rem"}
    return {c["id"]: c[keymap[score]] for c in phys["candidates"]}


def evaluate_ranking(phys: dict, truth: dict) -> dict:
    """truth: {id: {'r120':..,'evac':..}}; 返回每种分数 x 每版真值的指标。"""
    t_reward = {k: v["r120"] for k, v in truth.items()}
    t_evac = {k: v["evac"] for k, v in truth.items()}
    out = {}
    for s in SCORE_KEYS:
        sc = scores_of(phys, s)
        out[s] = {
            "vs_reward120": rank_metrics(sc, t_reward),
            "vs_evac": rank_metrics(sc, t_evac),
        }
    return out


def load_truth_from_micro(micro_npz: str) -> dict:
    """复用 aggregate_seed_bands.load_micro,把 arm 键映射成候选 id。"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ifc"))
    from aggregate_seed_bands import load_micro  # type: ignore
    micro = load_micro(micro_npz)
    arm2id = {"fixed@" + "+".join(str(int(x)) for x in a): cid
              for cid, a in DEFAULT_CANDIDATES}
    truth = {}
    for arm, v in micro.items():
        cid = arm2id.get(arm)
        if cid is None:
            continue
        truth[cid] = {"r60": v["r60"], "r120": v["r120"], "evac": v["evac"],
                      "r120_sd": v.get("r120_sd"), "n": v.get("n")}
    if len(truth) < 10:
        raise ValueError(f"微观真值只覆盖 {len(truth)}/10 候选")
    return truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--ckpt-list", default="", help="每行 <tag><TAB><ckpt 路径>")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--micro", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--t0", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward-scale", type=float, default=9.163860321044922)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    truth = load_truth_from_micro(a.micro)
    if a.ckpt_list:
        jobs = []
        for line in open(a.ckpt_list):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tag, path = line.split("\t") if "\t" in line else (line, line)
            jobs.append((tag.strip(), path.strip()))
    else:
        jobs = [(Path(a.ckpt).parent.name, a.ckpt)]

    per_ckpt = {}
    for tag, path in jobs:
        if not os.path.exists(path):
            per_ckpt[tag] = {"error": f"missing ckpt: {path}"}
            print(f"[skip] {tag}: {path} 不存在")
            continue
        t0 = time.perf_counter()
        phys = physical_whatif(path, a.npz, k=a.k, rows=a.rows, t0=a.t0,
                               seed=a.seed, reward_scale=a.reward_scale)
        metrics = evaluate_ranking(phys, truth)
        per_ckpt[tag] = {"path": os.path.abspath(path), "metrics": metrics,
                         "candidates": phys["candidates"],
                         "candidate_ms_mean": phys["candidate_ms_mean"]}
        ov = {s: round(metrics[s]["vs_reward120"]["topk_overlap"], 2) for s in SCORE_KEYS}
        sp = {s: round(metrics[s]["vs_reward120"]["spearman"], 2) for s in SCORE_KEYS}
        print(f"[ok] {tag:22s} overlap(r120)={ov} spearman={sp} "
              f"({time.perf_counter()-t0:.1f}s)")
    out = {"npz": os.path.abspath(a.npz), "micro": os.path.abspath(a.micro),
           "k": a.k, "rows": a.rows, "seed": a.seed,
           "reward_scale": a.reward_scale, "truth": truth,
           "score_keys": SCORE_KEYS, "per_ckpt": per_ckpt}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
