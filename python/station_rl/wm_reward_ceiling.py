# python/station_rl/wm_reward_ceiling.py
"""F6 第一步:回报到底是"没信息"还是"没拟合上"?

见 docs/superpowers/plans/2026-08-15-wm-layout-channel-fixpack.md §6 追加(F6)。

为什么先做这个、且**不训练**
----------------------------
观察到两件事:(1) train 格(训练用过的布局)h=1 的去偏相对误差是 0.79,即样本内就
只比猜均值好 21%;(2) loss 里 `r` 项(0.002–0.03)比 `inv` 项(0.7–1.3)小两个数量级,
而最终判定指标考的正是回报。很容易顺手就去调 λ_r —— 但 loss 小也可能只是回报量纲
小,调权重就成了在错的地方加料(台账 A 类失败)。

所以先做三路分解,全部**教师强制**(z 直接由真实状态编码得到,不走 dynamics):

  A 上界    岭回归 [z_enc(t+1) ‖ c] -> r_t 的 R²
            = "如果动力学完美、读出头随便换成线性最优,回报最多能预测到多少"
  B 现头    模型自己的 reward_head([z_enc(t+1) ‖ c]) 的 R²
            = "在同样的真值输入下,现在这个头做到了多少"
  C 现全链  模型 step(z_enc(t), c) 出来的回报的 R²
            = 训练/评测实际走的路径,应当≈train 格 h=1 的 0.21

读法(预注册,免得看到数字再编解释):
  A ≈ 0.2  -> 信息不在 z 里。F6 作废,该修表征,不是权重。
  A ≫ B    -> 头欠拟合。F6 成立,调 λ_r / 加头容量。
  A ≈ B ≫ C-> 头没问题,是 dynamics 一步就把 z 走丢了。F6 作废,该修转移。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

np.seterr(all="ignore")   # macOS Accelerate BLAS 的假 divide-by-zero,见 wm_ceiling_probe

from station_rl.cell_world_model import build_batch, load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data


def collect(wm, npz_path, k, per_ep_stride=1, max_t=None):
    """-> (Z_next, C, R_true, R_head, R_chain, layout)。逐 (episode, t) 教师强制一次。

    Z_next 是**真实** t+1 状态的编码,不是 dynamics 推出来的 —— 这是"上界"的定义。
    """
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    geo = getattr(wm, "geo_feat", False)
    T = d["T_use"] - 1 if max_t is None else min(max_t, d["T_use"] - 1)
    Zn, C, Rt, Rh, Rc, lay = [], [], [], [], [], []
    for r in range(0, len(d["sel"]), per_ep_stride):
        for t in range(T):
            cells_t, cells_n = view(r, t), view(r, t + 1)
            sb_t, cb = build_batch([cells_t], [d["actions"][r, t]], geo=geo)
            sb_n, _ = build_batch([cells_n], [d["actions"][r, t]], geo=geo)
            with torch.no_grad():
                c, _ = wm.encode_ctx(cb)
                z_t = wm.encode_state(sb_t)
                z_n = wm.encode_state(sb_n)
                hc = torch.cat([z_n, c], dim=-1)
                r_head = wm.reward_head(hc).squeeze(-1)
                _, r_chain, _, _ = wm.step(z_t, c)
            Zn.append(z_n[0].numpy()); C.append(c[0].numpy())
            Rh.append(float(r_head[0])); Rc.append(float(r_chain[0]))
            Rt.append(float(d["rewards"][r, t]))
            lay.append(int(d["layout_idx"][d["sel"][r]]))
    return (np.asarray(Zn), np.asarray(C), np.asarray(Rt, np.float64),
            np.asarray(Rh, np.float64), np.asarray(Rc, np.float64),
            np.asarray(lay))


def _r2(pred, y):
    y = np.asarray(y, np.float64)
    return float(1.0 - ((np.asarray(pred, np.float64) - y) ** 2).sum()
                 / ((y - y.mean()) ** 2).sum())


def ridge_r2(X, y, lam=1.0, seed=0):
    """按样本对半切的岭回归 R²。

    这里**故意**按样本切而不按布局切:F6 问的是"样本内欠拟合吗",考的就是训练用过
    的布局。跨布局迁移是另一个问题(那才要 wm_probe_c 的按布局分折)。
    """
    y = np.asarray(y, np.float64).reshape(-1, 1)
    idx = np.random.default_rng(seed).permutation(len(X))
    tr, te = idx[:len(X) // 2], idx[len(X) // 2:]
    Xt = np.hstack([np.asarray(X, np.float64), np.ones((len(X), 1))])
    A = Xt[tr].T @ Xt[tr] + lam * np.eye(Xt.shape[1])
    W = np.linalg.solve(A, Xt[tr].T @ y[tr])
    return _r2((Xt[te] @ W).ravel(), y[te].ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--npz", required=True, help="训练用过的那份(train 格)")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-t", type=int, default=8)
    ap.add_argument("--lam-sweep", default="0.1,1,10,100")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    Zn, C, Rt, Rh, Rc, lay = collect(wm, a.npz, a.k, a.stride, a.max_t)
    print("样本 %d,布局 %d,z %d 维,c %d 维,回报 std=%.4g"
          % (len(Rt), len(set(lay.tolist())), Zn.shape[1], C.shape[1], Rt.std()))

    lams = [float(x) for x in a.lam_sweep.split(",")]
    X = np.hstack([Zn, C])
    per_lam = {lm: ridge_r2(X, Rt, lm) for lm in lams}
    A_all = max(per_lam.values())
    A_z = max(ridge_r2(Zn, Rt, lm) for lm in lams)
    A_c = max(ridge_r2(C, Rt, lm) for lm in lams)
    B, Cc = _r2(Rh, Rt), _r2(Rc, Rt)

    print("\nA 上界  ridge[z_next‖c] R² = %.3f   (只 z %.3f, 只 c %.3f)"
          % (A_all, A_z, A_c))
    print("   λ 扫描:", {k: round(v, 3) for k, v in per_lam.items()})
    print("B 现头  reward_head(真值 z_next,c) R² = %.3f" % B)
    print("C 现链  step(z_t,c) 出来的回报    R² = %.3f" % Cc)

    if A_all < 0.30:
        verd = "A 太低 -> 信息不在 z 里,F6 作废(该修表征)"
    elif A_all - B > 0.20:
        verd = "A 远高于 B -> 头欠拟合,F6 成立(调 λ_r / 加头容量)"
    elif B - Cc > 0.20:
        verd = "B 远高于 C -> 头没问题,dynamics 一步走丢,F6 作废(该修转移)"
    else:
        verd = "A≈B≈C -> 三处都不是瓶颈,回报本身就这么难,需另找解释"
    print("\n预注册读法判定:", verd)

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"A_ceiling": A_all, "A_z_only": A_z, "A_c_only": A_c,
                   "A_per_lam": {str(k): v for k, v in per_lam.items()},
                   "B_head_teacher_forced": B, "C_full_chain": Cc,
                   "n_samples": int(len(Rt)), "reward_std": float(Rt.std()),
                   "verdict": verd}, open(a.out, "w"), indent=2,
                  ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------- 原始特征上界(诊断 z)
def raw_ceiling(npz_path, k, stride=4, max_t=6, lams=(0.1, 1, 10, 100)):
    """绕开学到的编码器,直接用**原始**单元特征+几何真值拟合 r_t。

    为什么必需:A=0.288 只说明"从学到的 z 里读不出回报",两种截然不同的原因都能
    造成它 —— (a) 编码器把信息丢了,(b) 回报本身大部分是不可约噪声。原始特征给出
    与编码器无关的上界:若也≈0.29,则 train 格 0.79 是接近噪声下界而非欠拟合,
    整个"欠拟合"叙事作废。
    """
    from station_rl.geodesic import geodesic_features
    from station_rl.wm_ceiling_probe import _state_feats
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    T = min(max_t, d["T_use"] - 1)
    Xs, Xg, Y, grp = [], [], [], []
    cache: dict[int, np.ndarray] = {}
    for r in range(0, len(d["sel"]), stride):
        li = int(d["layout_idx"][d["sel"][r]])
        for t in range(T):
            cells = view(r, t)
            Xs.append(_state_feats(cells, d["actions"][r, t]))
            if li not in cache:
                f = geodesic_features(cells)
                cache[li] = np.asarray([f[kk] for kk in sorted(f)], np.float64)
            Xg.append(cache[li])
            Y.append(float(d["rewards"][r, t])); grp.append(li)
    Xs, Xg, Y = np.asarray(Xs, np.float64), np.asarray(Xg, np.float64), np.asarray(Y)
    Xs = np.nan_to_num(Xs); Xg = np.nan_to_num(Xg)
    sg = np.hstack([Xs, Xg])
    return {"S": max(ridge_r2(Xs, Y, lm) for lm in lams),
            "S+G": max(ridge_r2(sg, Y, lm) for lm in lams),
            "n": int(len(Y)), "reward_std": float(Y.std())}
