#!/usr/bin/env python3
"""G11 D1'-b: 宽度敏感性单调性检验(零重训、不启动 Godot、只用训练族状态)。

问题: 决策头在未见布局上 teacher 即崩(D4)。归因分支——
  (i) 头看不见关键协变量(宽度/容量没进读出通路);
  (ii) 看见了但读出函数是逐布局捷径,对协变量不变态。
做法: 对同一批训练族状态,把某个出口的宽度在图输入里改掉,扫一条宽度带,
看 exit 头输出是否随之单调合理变化。两条隔离路径:
  e2e     : 宽度进观测图**和**上下文图(z 与 h 都重建);
  decoOnly: z 固定为原始编码,只改上下文图的出口宽度列(EXIT_WIDTH_COL,
            static_only_nodes 本就不清零它 —— 这正是设计假设"ctx 携带几何")。
判读:
  - 两路都不动(Spearman≈0、相对幅度<5%) -> 读出忽略宽度 => 支持 (ii)/(i);
  - 单调饱和方向正确 -> 宽度通道完好,崩塌另有原因;
  - ecap ckpt 作为阳性对照(decode 内显式乘 cap,必然单调),同时展示其
    "几何捷径"风险(E-exitcap 已证伪其排序价值)。

用法(python/ 下):
  python3 ../tools/ifc/g11_d1b_width_sensitivity.py \
      --train-npz runs/bim_iter/round_06/data/data_train.npz \
      --ckpts cf0_seed0=runs/bim_iter/round_06/cf0_seed0/cell_wm.pt,... \
      --out ../iterations/g11/d1b_width_sensitivity.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys_path = str(REPO / "python")

WIDTH_SWEEP = [0.75, 1.125, 1.5, 2.25, 3.0, 4.5]   # 米(含带宽外插值)


def avg_ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(-x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(x, y):
    ra, rb = avg_ranks(x), avg_ranks(y)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def with_exit_width(cells: dict, j: int, w_m: float) -> dict:
    """cells 的浅拷贝,出口 j 行的宽度列(下标 2)改成 w_m。"""
    out = dict(cells)
    ex = [list(r) for r in cells["exits"]]
    ex[j][2] = float(w_m)
    out["exits"] = ex
    return out


@torch.no_grad()
def decode_preds(wm, cells_batch, acts_batch, geo=False):
    """同构于 whatif 的 teacher 单步读数(z 来自动作无关状态编码)。"""
    from station_rl.cell_state import (cells_to_graph, set_action_edges,
                                       static_only_nodes)
    from station_rl.cell_world_model import build_batch
    sgs = [set_action_edges(cells_to_graph(c, geo=geo), None)
           for c in cells_batch]
    sb = _collate(sgs, "nodes")
    z = wm.encode_state(sb)
    _, ctx_batch = build_batch(cells_batch, acts_batch, geo=geo)
    c_, h_ = wm.encode_ctx(ctx_batch)
    e = wm.decode_exits(z, h_, ctx_batch)          # [B,E,2]
    em = torch.as_tensor(ctx_batch["exit_mask"]).to(e.dtype)
    return e, em


def _collate(graphs, key):
    from station_rl.cell_state import collate_cell_graphs
    return collate_cell_graphs(graphs, key)


@torch.no_grad()
def decode_preds_dec_only(wm, base_cells_batch, mod_cells_batch, acts_batch,
                          geo=False):
    """decoder-only 路径: z 用原始 cells 编码,h 用改宽度的 ctx。"""
    from station_rl.cell_state import cells_to_graph, set_action_edges
    from station_rl.cell_world_model import build_batch
    sgs = [set_action_edges(cells_to_graph(c, geo=geo), None)
           for c in base_cells_batch]
    z = wm.encode_state(_collate(sgs, "nodes"))
    _, ctx_batch = build_batch(mod_cells_batch, acts_batch, geo=geo)
    c_, h_ = wm.encode_ctx(ctx_batch)
    e = wm.decode_exits(z, h_, ctx_batch)
    em = torch.as_tensor(ctx_batch["exit_mask"]).to(e.dtype)
    return e, em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--ckpts", required=True,
                    help="逗号分隔 tag=path")
    ap.add_argument("--rows", default="auto",
                    help="'auto' 取每布局前 1 条;或逗号列表")
    ap.add_argument("--t", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import sys
    sys.path.insert(0, sys_path)
    from station_rl.train_cell_wm import load_cells_data, _CellsView
    from station_rl.cell_world_model import load_cell_wm

    data = load_cells_data(a.train_npz, k=10)
    li = np.asarray(data["layout_idx"])[data["sel"]]
    if a.rows == "auto":
        chosen = {}
        for i, L in enumerate(li):
            L = int(L)
            if L not in chosen:
                chosen[L] = i
        rows = sorted(chosen.values())
    else:
        rows = [int(x) for x in a.rows.split(",")]
    view = _CellsView(data)

    results = {}
    for spec in a.ckpts.split(","):
        tag, path = spec.split("=")
        wm = load_cell_wm(path)
        geo = bool(getattr(wm, "geo_feat", False))
        per_case = []
        for row in rows:
            cells0 = view(row, a.t)
            ne = len(cells0["exits"])
            nsg = len(cells0["signs"])
            cases = []
            for j in range(ne):
                w_orig = float(cells0["exits"][j][2])
                cells_mod = []
                for w in WIDTH_SWEEP:
                    cells_mod.append(with_exit_width(cells0, j, w))
                acts = [[int(j)] * nsg] * len(WIDTH_SWEEP)
                e_dec, em = decode_preds_dec_only(
                    wm, [cells0] * len(WIDTH_SWEEP), cells_mod, acts, geo=geo)
                e_e2e, _ = decode_preds(wm, cells_mod, acts, geo=geo)
                # 位相同性护栏: 恢复原宽度必须复现基线(浮点级)
                back, _ = decode_preds_dec_only(
                    wm, [cells0], [with_exit_width(cells0, j, w_orig)],
                    [[[int(j)] * nsg]], geo=geo)
                base_e, base_em = decode_preds(
                    wm, [cells0], [[[int(j)] * nsg]], geo=geo)
                resid = float((back[0] - base_e[0]).abs().max())
                for jj in range(ne):
                    thr_d = e_dec[:, jj, 1].cpu().numpy()
                    que_d = e_dec[:, jj, 0].cpu().numpy()
                    thr_e = e_e2e[:, jj, 1].cpu().numpy()
                    que_e = e_e2e[:, jj, 0].cpu().numpy()
                    valid = bool(em[0][jj]) and True

                    def stats(arr_thr, arr_que, mask_on):
                        if not mask_on:
                            return None
                        return {
                            "sp_w_thr": spearman(WIDTH_SWEEP, arr_thr),
                            "sp_w_queue": spearman(WIDTH_SWEEP, arr_que),
                            "rel_range_thr": float(
                                (arr_thr.max() - arr_thr.min())
                                / max(abs(arr_thr).mean(), 1e-9)),
                            "rel_range_queue": float(
                                (arr_que.max() - arr_que.min())
                                / max(abs(arr_que).mean(), 1e-9)),
                        }
                    per_case.append({
                        "row": int(row), "layout": int(li[row]),
                        "exit_j": int(jj), "exit_j_is_swept": jj == j,
                        "w_swept": w_orig, "roundtrip_resid": resid,
                        "dec_only": stats(thr_d, que_d, valid),
                        "e2e": stats(thr_e, que_e, valid)})
        agg = {"dec_only": {}, "e2e": {}}
        for pth in agg:
            self_sp = [c[pth]["sp_w_thr"] for c in per_case
                       if c["exit_j_is_swept"] and c[pth]]
            other_sp = [c[pth]["sp_w_thr"] for c in per_case
                        if not c["exit_j_is_swept"] and c[pth]]
            rr = [c[pth]["rel_range_thr"] for c in per_case
                  if c["exit_j_is_swept"] and c[pth]]
            sp_o = [c[pth]["sp_w_queue"] for c in per_case
                    if c["exit_j_is_swept"] and c[pth]]
            agg[pth] = {
                "n_cases": len(self_sp),
                "swept_exit_sp_mean": float(np.nanmean(self_sp)),
                "swept_exit_rel_range_thr_median": float(np.nanmedian(rr)),
                "other_exit_leak_sp_mean": float(np.nanmean(other_sp)),
                "swept_exit_queue_sp_mean": float(np.nanmean(sp_o)),
            }
        agg["max_roundtrip_resid"] = max(c["roundtrip_resid"] for c in per_case)
        results[tag] = {"ckpt": path, "per_case": per_case, "agg": agg}
        print(f"[{tag}] dec_only: swept Sp={agg['dec_only']['swept_exit_sp_mean']:+.2f} "
              f"relRange={agg['dec_only']['swept_exit_rel_range_thr_median']:.3f} | "
              f"e2e: Sp={agg['e2e']['swept_exit_sp_mean']:+.2f} "
              f"relRange={agg['e2e']['swept_exit_rel_range_thr_median']:.3f} | "
              f"roundtrip_resid={agg['max_roundtrip_resid']:.2e}")

    out = {"date": "2026-08-27", "train_npz": a.train_npz,
           "t": a.t, "rows": [int(r) for r in rows],
           "width_sweep": WIDTH_SWEEP, "per_ckpt": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("-> ", a.out)


if __name__ == "__main__":
    main()
