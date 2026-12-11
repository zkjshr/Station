"""人群状态保留率 —— 编码器的机制指标。

「副本组内方差 / 总方差」：同一副本组内只有人群实现不同（布局、动作序列逐位相同），
所以组内方差**只能**来自人群状态实现。沿编码链逐级测这个比例，就知道人群信息在
哪一步被丢掉。

为什么要有这个指标（spec §14.3）：正式指标（份额目标 R²）掉下来时无法区分
「编码器没留住人群」与「解码器读不出来」。这个量在编码器内部测，与下游目标无关，
而且有天然参照：节点输入侧的比例是上界，随机初始化的比例是「不学也有」的地板。

同布局内计算 —— 跨布局的方差不属于人群实现，混进总方差会把比例系统性压低。
"""
from __future__ import annotations

import json

import numpy as np
import torch

from .cell_world_model import build_batch, load_cell_wm, CellWorldModel
from .train_cell_wm import load_cells_data, _CellsView

CHUNK = 64
#: 随机初始化编码器的 z 保留率（2026-08-15 实测，L_geom 副本集）。
#: 3b 的事前门槛：训练后必须 >= 这个值，否则「学了不如不学」。
RANDOM_INIT_FLOOR = 0.086


def within_group_ratio(M: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """-> (组内方差, 总方差)，都是逐列平均。M: [n, d]。

    返回两个数而不是直接返回比值：调用方要按布局分别算再合计，
    先除会让小布局的比值和大布局等权（每格样本数不同）。
    """
    M = np.asarray(M, np.float64)
    _, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    mu = np.zeros((cnt.size, M.shape[1]))
    np.add.at(mu, inv, M)
    mu /= cnt[:, None]
    return float(((M - mu[inv]) ** 2).mean()), float(M.var(0).mean())


def retention(npz_path: str, wm, k: int = 15, t: int = 2,
              levels: tuple[str, ...] = ("input", "node", "z")) -> dict:
    """沿编码链测保留率。levels: input=节点输入特征, node=GNN 逐格输出, z=最终潜状态。

    t 是宏步下标。t=0 时人群刚生成、还没走动，副本间差异尚未展开（实测 z 上
    只有 0.0%），所以默认取 t=2。
    """
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    raw = np.load(npz_path, allow_pickle=True)
    if "replica_group_per_episode" not in raw.files:
        raise SystemExit(
            "npz 里没有 replica_group_per_episode —— 这不是副本采集出来的数据。"
            "在非副本数据上算这个指标会把「不同 episode」当成「同组」，"
            "得到一个混淆的数字还以为是保留率。用 collect_cells --replicas 重采。")
    sel = np.asarray(d["sel"], np.int64)
    rg = raw["replica_group_per_episode"][sel]
    lf = np.asarray(d["layout_idx"], np.int64)
    geo = bool(getattr(wm, "geo_feat", False))
    wm.eval()

    acc = {lv: [0.0, 0.0] for lv in levels}
    for L in np.unique(lf):
        rows = np.where(lf == L)[0]
        buf = {lv: [] for lv in levels}
        for i0 in range(0, len(rows), CHUNK):
            rr = rows[i0:i0 + CHUNK]
            sb, _ = build_batch([view(int(r), t) for r in rr],
                                [d["actions"][int(r), t] for r in rr], geo=geo)
            B = len(rr)
            if "input" in buf:
                buf["input"].append(torch.as_tensor(sb["nodes"]).reshape(B, -1))
            if "node" in buf or "z" in buf:
                with torch.no_grad():
                    h, B2, Nn = wm.state_enc.nodes(sb)
                    hn = h.reshape(B2, Nn, -1)
                    m = torch.as_tensor(sb["mask"]).unsqueeze(-1).to(hn.dtype)
                    if "node" in buf:
                        buf["node"].append(hn.reshape(B2, -1))
                    if "z" in buf:
                        buf["z"].append(wm.z_norm(wm.state_enc._readout(hn, m)))
        for lv in levels:
            M = torch.cat(buf[lv]).numpy()
            w, tot = within_group_ratio(M, rg[rows])
            acc[lv][0] += w
            acc[lv][1] += tot
    return {lv: (acc[lv][0] / max(1e-12, acc[lv][1])) for lv in levels}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True, help="副本采集出来的 npz（须含 replica_group_per_episode）")
    p.add_argument("--ckpt", default="", help="留空 = 随机初始化（测地板）")
    p.add_argument("--z-dim", type=int, default=64)
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--t", type=int, default=2)
    p.add_argument("--geo", action="store_true", help="随机初始化时是否开 geo 特征")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    a = p.parse_args()

    if a.ckpt:
        wm = load_cell_wm(a.ckpt, z_dim=a.z_dim)
    else:
        torch.manual_seed(a.seed)
        wm = CellWorldModel(z_dim=a.z_dim, geo_feat=a.geo)
    r = retention(a.npz, wm, k=a.k, t=a.t)
    lab = {"input": "节点输入特征(上界)", "node": "GNN 逐格输出(池化前)", "z": "最终 z"}
    print("人群状态保留率 = 副本组内方差 / 总方差（同布局内，t=%d）" % a.t)
    for lv in ("input", "node", "z"):
        if lv in r:
            print("  %-22s %5.1f%%" % (lab[lv], 100 * r[lv]))
    print("  参照: 随机初始化地板 %.1f%%（3b 事前门槛）" % (100 * RANDOM_INIT_FLOOR))
    if a.ckpt:
        verdict = "过" if r.get("z", 0.0) >= RANDOM_INIT_FLOOR else "不过"
        print("  判读: z %.1f%% vs 门槛 %.1f%% -> **%s**"
              % (100 * r["z"], 100 * RANDOM_INIT_FLOOR, verdict))
    if a.out:
        json.dump({"retention": r, "floor": RANDOM_INIT_FLOOR, "ckpt": a.ckpt,
                   "npz": a.npz, "t": a.t}, open(a.out, "w"), indent=1)
        print("写出", a.out)


if __name__ == "__main__":
    main()
