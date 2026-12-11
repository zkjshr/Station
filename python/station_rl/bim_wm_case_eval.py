"""BIM + WM case-study evaluation utilities.

This module does not change the world model. It loads an existing checkpoint and
provides two read-only protocols used by G7:

1. heldout metrics on an unseen BIM npz;
2. static sign-target what-if ranking from the same initial cell states.

All output numbers are written to JSON so paper tables can cite source files.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Iterable

import numpy as np
import torch

from station_rl.cell_state import cells_to_graph, collate_cell_graphs, set_action_edges
from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import (_CellsView, cumulative_metrics,
                                      load_cells_data, stage0_metrics)

DEFAULT_CANDIDATES = [
    ("all_north", [1, 1, 1, 1, 1, 1]),
    ("static_nearest", [2, 2, 0, 0, 1, 1]),
    ("all_west", [2, 2, 2, 2, 2, 2]),
    ("all_east", [0, 0, 0, 0, 0, 0]),
    ("north_outer_split", [2, 2, 0, 0, 2, 0]),
    ("west_bias", [2, 2, 1, 1, 2, 1]),
    ("east_bias", [1, 1, 0, 0, 1, 0]),
    ("balanced_three_exits", [2, 1, 1, 0, 2, 0]),
    ("avoid_north", [2, 2, 0, 0, 0, 2]),
    ("cross_detour", [0, 0, 2, 2, 0, 2]),
]


def _load_candidates(path: str | None) -> list[tuple[str, list[int]]]:
    if not path:
        return [(n, list(a)) for n, a in DEFAULT_CANDIDATES]
    raw = json.load(open(path))
    out = []
    for row in raw:
        out.append((str(row["id"]), [int(x) for x in row["actions"]]))
    if len(out) < 10:
        raise ValueError("G7 requires at least 10 candidates, got %d" % len(out))
    return out


@torch.no_grad()
def heldout_metrics(ckpt: str, train_npz: str, eval_npz: str, k: int,
                    seed: int = 0) -> dict:
    """Evaluate one checkpoint against one heldout BIM without retraining."""
    train = load_cells_data(train_npz, k=k)
    wm = load_cell_wm(ckpt)
    edata = load_cells_data(eval_npz, k=k, reward_scale=train["reward_scale"])
    name = edata["cell"] or os.path.basename(eval_npz)
    t0 = time.perf_counter()
    post = stage0_metrics(wm, edata, k=k, seed=seed)
    cum = cumulative_metrics(wm, edata, k=k, seed=seed)
    elapsed = time.perf_counter() - t0
    return {"checkpoint": os.path.abspath(ckpt), "train_npz": os.path.abspath(train_npz),
            "eval_npz": os.path.abspath(eval_npz), "eval_cell": name,
            "n_episodes": len(edata["sel"]), "k_macro": int(k),
            "reward_scale": float(train["reward_scale"]), "elapsed_s": elapsed,
            "stage0": post, "cumulative": cum,
            "report": {"h_star": int(cum["h_star"]),
                       "inv_acc": float(post.get("inv_acc", float("nan"))),
                       "action_sensitivity": float(post["action_sensitivity"]),
                       "value_mse": float(cum["value_mse"]),
                       "value_var": float(cum["value_var"])}}


@torch.no_grad()
def whatif_rank(ckpt: str, npz_path: str, candidates: Iterable[tuple[str, list[int]]],
                k: int = 10, rows: int = 0, t0: int = 0, seed: int = 0,
                reward_scale: float | None = None) -> dict:
    """Rank fixed sign->exit configurations from identical initial states.

    The initial state encoder is made action-free: design candidates are injected
    only through context edges. Otherwise a candidate would change the observed
    initial state and the comparison would be circular.
    """
    wm = load_cell_wm(ckpt)
    geo = bool(getattr(wm, "geo_feat", False))
    data = load_cells_data(npz_path, k=k, reward_scale=reward_scale)
    rng = np.random.default_rng(seed)
    all_rows = np.arange(len(data["sel"]))
    use_rows = (all_rows if rows <= 0 else
                rng.choice(all_rows, size=min(rows, len(all_rows)), replace=False))
    view = _CellsView(data)
    cells0 = [view(int(r), int(t0)) for r in use_rows]
    # State at t0 without the current sign edges. This is the common pre-design
    # state. Candidate edges enter c_t, not z_t.
    state_graphs = [set_action_edges(cells_to_graph(c, geo=geo), None)
                    for c in cells0]
    state_batch = collate_cell_graphs(state_graphs, "nodes")
    z0 = wm.encode_state(state_batch)
    results = []
    total_ctx_ms = 0.0
    total_roll_ms = 0.0
    for cid, acts in candidates:
        acts = [int(x) for x in acts]
        t_start = time.perf_counter()
        _, ctx_batch = build_batch(cells0, [acts] * len(cells0), geo=geo)
        t_ctx = time.perf_counter()
        z = z0
        cum = torch.zeros(len(use_rows))
        val = None
        for _h in range(k):
            c, _ = wm.encode_ctx(ctx_batch)
            z, r, v, _done = wm.step(z, c)
            cum = cum + r
            if val is None:
                val = v
        t_end = time.perf_counter()
        total_ctx_ms += (t_ctx - t_start) * 1000.0
        total_roll_ms += (t_end - t_ctx) * 1000.0
        cum_unscaled = cum.detach().cpu().numpy() * float(data["reward_scale"])
        val_unscaled = val.detach().cpu().numpy() * float(data["reward_scale"])
        results.append({"id": cid, "actions": acts,
                        "wm_value_mean": float(val_unscaled.mean()),
                        "wm_value_std": float(val_unscaled.std(ddof=0)),
                        "wm_roll_reward_mean": float(cum_unscaled.mean()),
                        "wm_roll_reward_std": float(cum_unscaled.std(ddof=0))})
    results.sort(key=lambda x: x["wm_value_mean"], reverse=True)
    for rank, row in enumerate(results, start=1):
        row["wm_rank_by_value"] = rank
    order = sorted(range(len(results)),
                   key=lambda i: results[i]["wm_roll_reward_mean"], reverse=True)
    for rank, idx in enumerate(order, start=1):
        results[idx]["wm_rank_by_roll_reward"] = rank
    return {"checkpoint": os.path.abspath(ckpt),
            "npz": os.path.abspath(npz_path),
            "n_initial_states": int(len(use_rows)), "t0_macro": int(t0),
            "k_macro": int(k), "reward_scale": float(data["reward_scale"]),
            "ctx_encode_total_ms": total_ctx_ms,
            "rollout_total_ms": total_roll_ms,
            "candidate_count": len(results),
            "candidate_ms_mean": (total_ctx_ms + total_roll_ms) / len(results),
            "candidates": results}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    hm = sub.add_parser("heldout")
    hm.add_argument("--ckpt", required=True)
    hm.add_argument("--train-npz", required=True)
    hm.add_argument("--eval-npz", required=True)
    hm.add_argument("--k", type=int, default=10)
    hm.add_argument("--seed", type=int, default=0)
    hm.add_argument("--out", required=True)
    wr = sub.add_parser("whatif")
    wr.add_argument("--ckpt", required=True)
    wr.add_argument("--npz", required=True)
    wr.add_argument("--candidates", default="")
    wr.add_argument("--k", type=int, default=10)
    wr.add_argument("--rows", type=int, default=0)
    wr.add_argument("--t0", type=int, default=0)
    wr.add_argument("--seed", type=int, default=0)
    wr.add_argument("--reward-scale", type=float, default=0.0)
    wr.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.cmd == "heldout":
        out = heldout_metrics(a.ckpt, a.train_npz, a.eval_npz, k=a.k, seed=a.seed)
    else:
        cands = _load_candidates(a.candidates or None)
        out = whatif_rank(a.ckpt, a.npz, cands, k=a.k, rows=a.rows, t0=a.t0,
                          seed=a.seed,
                          reward_scale=a.reward_scale if a.reward_scale > 0 else None)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out.get("report", out), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
