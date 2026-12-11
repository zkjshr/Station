"""世界模型表征诊断:有效秩 + 打乱动作消融 —— 文献标准诊断,我们此前缺失。

为什么补这两项（文献对标，见 docs 引用清单）
------------------------------------------
1. **有效秩 / RankMe**（Garrido et al., ICML 2023，Zotero `IWIMZRJI`）：
   表征坍缩不只表现为"方差趋零"，也表现为**维度坍缩**（方差集中在少数方向、
   秩下降）。我们此前只用 VICReg 式方差铰链盯总方差，而恰好栽在
   「z 留几何、丢人群」这种**选择性**坍缩上 —— 方差没掉、信息掉了。
   秩指标能看见这一层。
2. **打乱动作标签消融**（自预测表征文献常用对照）：把动作标签随机打乱后重新评测，
   若下游指标不掉，说明模型其实没在用动作。这是"动作敏感性"的最直接判据，
   比 action_sensitivity 这个自造量更硬。

RankMe 的定义（原文口径）
-----------------------
对表征矩阵 Z 做奇异值分解得 σ_1..σ_k，令 p_i = σ_i / Σσ_j + ε，
RankMe(Z) = exp(−Σ p_i log p_i)。即奇异值分布的**熵指数**，
取值 1（全部方差在一个方向）到 k（各方向均匀）。
"""
from __future__ import annotations

import numpy as np
import torch

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import _CellsView, load_cells_data

CHUNK = 64


def rankme(Z: np.ndarray, eps: float = 1e-7) -> float:
    """RankMe 有效秩（奇异值分布的熵指数）。Z: [n, d]。"""
    Z = np.asarray(Z, np.float64)
    if Z.ndim != 2 or min(Z.shape) < 2:
        return float("nan")
    s = np.linalg.svd(Z - Z.mean(0, keepdims=True), compute_uv=False)
    if s.sum() <= 0:
        return 1.0
    p = s / s.sum() + eps
    return float(np.exp(-(p * np.log(p)).sum()))


def participation_ratio(Z: np.ndarray) -> float:
    """参与比 = (Σλ)² / Σλ²，λ 为协方差特征值。另一个常用的维度坍缩量。"""
    Z = np.asarray(Z, np.float64)
    lam = np.linalg.eigvalsh(np.cov(Z, rowvar=False))
    lam = np.clip(lam, 0, None)
    if lam.sum() <= 0:
        return 1.0
    return float(lam.sum() ** 2 / (lam ** 2).sum())


@torch.no_grad()
def encode_z(wm, npz_path: str, k: int = 15, t: int = 2, max_rows: int = 512,
             shuffle_actions: bool = False, seed: int = 0) -> np.ndarray:
    """-> [n, z_dim]。shuffle_actions=True 时把每行的动作换成别行的动作。

    注意:打乱动作只影响 **ctx 图**（动作即图边），状态图不变 —— 所以这个消融
    测的正是"动作通道有没有被用上"，不会顺带破坏状态信息。
    """
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    n = min(max_rows, len(d["sel"]))
    geo = bool(getattr(wm, "geo_feat", False))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n) if shuffle_actions else np.arange(n)
    out = []
    for i0 in range(0, n, CHUNK):
        rows = list(range(i0, min(i0 + CHUNK, n)))
        cl = [view(r, t) for r in rows]
        acts = [d["actions"][perm[r], t] for r in rows]
        sb, cb = build_batch(cl, acts, geo=geo)
        z = wm.encode_state(sb)
        c, _ = wm.encode_ctx(cb)
        z1, _, _, _ = wm.step(z, c)
        out.append(torch.cat([z1, c], dim=-1).numpy())
    return np.concatenate(out)


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--t", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    wm = load_cell_wm(a.ckpt, z_dim=a.z_dim)
    wm.eval()
    Z = encode_z(wm, a.npz, k=a.k, t=a.t)
    Zs = encode_z(wm, a.npz, k=a.k, t=a.t, shuffle_actions=True)
    zd = Z.shape[1]
    res = {
        "dim": zd,
        "rankme": rankme(Z), "rankme_frac": rankme(Z) / zd,
        "participation_ratio": participation_ratio(Z),
        "rankme_shuffled": rankme(Zs),
        # 打乱动作后 z' 的变化幅度:动作真被用上时应显著非零
        "shuffle_l2_shift": float(np.linalg.norm(Z - Zs, axis=1).mean()),
        "z_l2_scale": float(np.linalg.norm(Z, axis=1).mean()),
    }
    res["shuffle_rel_shift"] = res["shuffle_l2_shift"] / max(1e-9, res["z_l2_scale"])
    print("样本 %d,拼接维度 %d(z' ‖ c)" % (len(Z), zd))
    print("  RankMe 有效秩      %.1f / %d  (占比 %.0f%%)"
          % (res["rankme"], zd, 100 * res["rankme_frac"]))
    print("  参与比             %.1f" % res["participation_ratio"])
    print("  打乱动作后相对位移 %.3f  (≈0 说明动作没被用上)"
          % res["shuffle_rel_shift"])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        print("->", a.out)


if __name__ == "__main__":
    main()
