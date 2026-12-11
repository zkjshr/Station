# python/station_rl/wm_flow_head.py
"""Stage B-lite(spec 2026-08-15-wm-exit-flow-decoder §5):**冻结编码器** +
masked-softmax 解码头,直接跑终局门。

为什么先做冻结版而不是直接联合重训
--------------------------------
Stage A 的岭回归在 `[z ‖ c ‖ h_exit]` 上拿到 0.450(上界 0.523,持续性 0.182)。
岭回归本身就是"冻结编码器 + 线性头",所以换成 MLP 头就有望摸到上界附近,而
**编码器一个参数都不动**:`inv_acc` / `l_var` 两条护栏按构造不可能破,不存在
"为了流量牺牲既有能力"这种风险。只有冻结版明显打不到上界时,才值得付联合重训
(4-6 h)的代价。这也符合修复包的教训:先用最便宜的手段确认收益存在。

评测协议(与 spec §5 终局门一致)
  训练集 data_train -> 在留出网格 L_geom / L_scale / P / LP 上评
  主门:L_geom 上分配比例 @h=15,相对持续性基线的**成对**平方误差差值,
        按布局做 cluster bootstrap,门槛 max(W, 0.05),W = 三 seed 实测抖动带宽
  报数同时换成人/s(= share × 流量总量 × max_pedestrians / 6 s)

masked softmax 的意义:只在本布局真实存在的出口上归一,所以出口数可变 ——
L_scale(未见出口数)就是专门验这一点的。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

np.seterr(all="ignore")

from station_rl.cell_world_model import load_cell_wm
from station_rl.train_cell_wm import DEFAULT_K
from station_rl.wm_flow_ceiling import build_flow_table
from station_rl.wm_flow_probe_z import collect_z_c_hexit

MAX_PEDS = 1000.0   # data_train.meta.json -> config.max_pedestrians
MACRO_SECONDS = 6.0


def featurize(wm, npz_path: str, k: int, horizon: int, cache: str = ""):
    """-> dict(X, Y, cur, G, LF)。带 npz 缓存 —— 多 seed 训练不必重复编码。"""
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        print("    命中缓存", cache)
        return {kk: d[kk] for kk in ("X", "Y", "cur", "G", "LF")}
    T = build_flow_table(npz_path, k, 1, horizon)
    Z, C, HE, G = collect_z_c_hexit(wm, npz_path, k, horizon)
    if len(Z) != len(T["y_share"]):
        raise RuntimeError("行数不对齐:%d vs %d" % (len(Z), len(T["y_share"])))
    out = {"X": np.hstack([Z, C, HE]).astype(np.float32),
           "Y": T["y_share"].astype(np.float32).ravel(),
           "cur": T["cur_share"].astype(np.float32).ravel(),
           "G": G, "LF": T["lf"]}
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.savez_compressed(cache, **out)
        print("    缓存 ->", cache)
    return out


class FlowHead(nn.Module):
    """[z ‖ c ‖ h_exit] -> 每出口一个 logit;同组内 masked softmax 得分配比例。

    没有 n_exits 维的输出层 —— 与 inverse_logits 同构,换出口数不改张量形状。
    """

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        # hidden=0 -> 单层 Linear。§11.7 的 H-lin 臂:若非线性赢不过它,第三章就该
        # 直接声明"线性解码头足够",不留未证实的复杂度。
        self.net = (nn.Linear(in_dim, 1) if hidden <= 0 else
                    nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1)))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def group_softmax(logit: torch.Tensor, gidx: torch.Tensor, n_groups: int):
    """按组做 softmax(组内出口数可变)。用 scatter 而不是 reshape:每组出口数不同。"""
    m = torch.full((n_groups,), -1e30, device=logit.device)
    m = m.scatter_reduce(0, gidx, logit, reduce="amax", include_self=True)
    e = torch.exp(logit - m[gidx])
    s = torch.zeros(n_groups, device=logit.device).scatter_add_(0, gidx, e)
    return e / s[gidx].clamp(min=1e-30)


def train_head(tr, seed: int, steps: int = 3000, lr: float = 1e-3,
               hidden: int = 64, batch_groups: int = 256, log_every: int = 500,
               val_layouts: int = 4, weight_decay: float = 1e-4,
               eval_every: int = 100):
    """训练解码头,按**布局**留一部分做验证并取验证最优的参数。

    为什么必须留验证集:冻结编码器后这就是个 160 维输入的小回归,头有约 1.4 万参数,
    而训练样本只有几千 —— 冒烟时 train R²=0.969 / L_geom R²=0.243,过拟合到没法读数。
    验证集**按布局切**而不是按样本切:分配比例在同一布局内高度相关,按样本切出来的
    验证集会跟训练集共享布局,选出的"最优步"依然是过拟合的那一步(同一类错误在
    wm_probe_c 上已经栽过一次,见 obs-offset-drift-bugs 邻近教训)。
    """
    torch.manual_seed(seed)
    lays = np.unique(tr["LF"])
    rng = np.random.default_rng(seed)
    val_set = set(rng.permutation(lays)[:min(val_layouts, max(1, len(lays) - 1))])
    is_val = np.array([l in val_set for l in tr["LF"]])
    mu, sd = tr["X"][~is_val].mean(0), tr["X"][~is_val].std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xa = torch.as_tensor((tr["X"] - mu) / sd)
    Ya = torch.as_tensor(tr["Y"])
    Ga = np.unique(tr["G"], return_inverse=True)[1]
    head = FlowHead(Xa.shape[1], hidden)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    tr_groups = np.unique(Ga[~is_val])

    def _val_r2():
        with torch.no_grad():
            gi = torch.as_tensor(np.unique(Ga[is_val], return_inverse=True)[1])
            p = group_softmax(head(Xa[is_val]), gi, int(gi.max()) + 1).numpy()
        return r2_rel(p, tr["Y"][is_val])[0]

    best = (-1e9, None, -1)
    for it in range(steps):
        gs = rng.choice(tr_groups, size=min(batch_groups, len(tr_groups)),
                        replace=False)
        m = np.isin(Ga, gs)
        gi = torch.as_tensor(np.unique(Ga[m], return_inverse=True)[1])
        p = group_softmax(head(Xa[m]), gi, int(gi.max()) + 1)
        loss = ((p - Ya[m]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % eval_every == 0 or it == steps - 1:
            v = _val_r2()
            if v > best[0]:
                best = (v, {k: t.clone() for k, t in head.state_dict().items()}, it)
            if log_every and it % log_every == 0:
                print("      it%4d  loss %.5f  验证 R²=%.3f"
                      % (it, float(loss.detach()), v), flush=True)
    head.load_state_dict(best[1])
    print("      取验证最优:it%d  验证 R²=%.3f  (留出布局 %d/%d)"
          % (best[2], best[0], len(val_set), len(lays)))
    return head, (mu, sd)


@torch.no_grad()
def predict(head, norm, ds):
    mu, sd = norm
    X = torch.as_tensor((ds["X"] - mu) / sd)
    G = torch.as_tensor(np.unique(ds["G"], return_inverse=True)[1])
    return group_softmax(head(X), G, int(G.max()) + 1).numpy()


def calibrated_persistence(tr, ds):
    """标定后的持续性基线:在**训练集**上拟合 a·当前份额 + b,再套到留出集。

    为什么不能用裸的"未来份额 = 当前份额":那个基线明显偏弱(L_geom 上 R² 0.025,
    而标定后是 0.195)。拿弱化的基线比赢不算赢 —— wm_flow_ceiling 定义"空间"时
    用的就是标定版,两处必须一致,否则我们会给自己发一张假的通过证书。
    """
    x, y = tr["cur"].astype(np.float64), tr["Y"].astype(np.float64)
    A = np.stack([x, np.ones_like(x)], 1)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return (coef[0] * ds["cur"].astype(np.float64) + coef[1]).astype(np.float32)


def r2_rel(pred, Y):
    mse = float(((pred - Y) ** 2).mean())
    v = float(np.var(Y))
    return 1.0 - mse / max(1e-12, v), mse / max(1e-12, v)


def paired_bootstrap(pred, base, Y, LF, n_boot: int = 2000, seed: int = 0):
    """成对判定:逐样本 (base 误差² − 本模型 误差²),按**布局**做 cluster bootstrap。

    为什么按布局重采样:同一布局内的样本高度相关,按样本 bootstrap 会把置信区间
    压得过窄,做出"显著"的假结论。
    """
    d = (base - Y) ** 2 - (pred - Y) ** 2      # >0 = 本模型更好
    lays = np.unique(LF)
    per = {l: d[LF == l] for l in lays}
    rng = np.random.default_rng(seed)
    bs = [float(np.concatenate([per[l] for l in rng.choice(lays, len(lays))]).mean())
          for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wm", required=True)
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--eval-npz", action="append", default=[], metavar="TAG=PATH")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--z-dim", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--val-layouts", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    wm = load_cell_wm(a.wm, z_dim=a.z_dim)
    wm.eval()

    def cache_of(tag):
        return (os.path.join(a.cache_dir, f"flowfeat_{tag}_h{a.horizon}.npz")
                if a.cache_dir else "")

    print("[特征] train")
    tr = featurize(wm, a.train_npz, a.k, a.horizon, cache_of("train"))
    evs = {}
    for spec in a.eval_npz:
        tag, path = spec.split("=", 1)
        print("[特征]", tag)
        evs[tag] = featurize(wm, path, a.k, a.horizon, cache_of(tag))

    per_seed = {tag: [] for tag in evs}
    per_seed["train"] = []
    for s in range(a.seeds):
        print("[训练] seed %d" % s)
        head, norm = train_head(tr, s, steps=a.steps, hidden=a.hidden,
                                val_layouts=a.val_layouts,
                                weight_decay=a.weight_decay)
        for tag, ds in list(evs.items()) + [("train", tr)]:
            p = predict(head, norm, ds)
            r2, rel = r2_rel(p, ds["Y"])
            base = calibrated_persistence(tr, ds)
            diff, lo, hi = paired_bootstrap(p, base, ds["Y"], ds["LF"], seed=s)
            v = float(np.var(ds["Y"]))
            per_seed[tag].append({"r2": r2, "rel": rel, "paired": diff,
                                  "ci": [lo, hi], "var_y": v,
                                  "paired_norm": diff / max(1e-12, v),
                                  "base_r2": r2_rel(base, ds["Y"])[0],
                                  "base_raw_r2": r2_rel(ds["cur"], ds["Y"])[0]})
            print("    %-8s R²=%7.3f  标定基线=%7.3f  成对差=%+.4f "
                  "(归一 %+.3f) CI[%+.4f,%+.4f]"
                  % (tag, r2, per_seed[tag][-1]["base_r2"], diff,
                     per_seed[tag][-1]["paired_norm"], lo, hi))

    print("\n=== 汇总(分配比例 @h=%d 宏步 = %d 秒) ===" % (a.horizon, a.horizon * 6))
    report = {}
    for tag, rs in per_seed.items():
        r2s = np.array([r["r2"] for r in rs])
        pds = np.array([r["paired"] for r in rs])
        W = float(r2s.max() - r2s.min())
        pnorm = np.array([r["paired_norm"] for r in rs])
        report[tag] = {"r2_mean": float(r2s.mean()), "r2_seeds": r2s.tolist(),
                       "W": W, "persistence_r2_calibrated": rs[0]["base_r2"],
                       "persistence_r2_raw": rs[0]["base_raw_r2"],
                       "var_y": rs[0]["var_y"],
                       "paired_mean": float(pds.mean()),
                       "paired_norm_mean": float(pnorm.mean()),
                       "ci_all": [r["ci"] for r in rs]}
        print("  %-8s 本模型 R²=%.3f (W=%.3f)  标定持续性=%.3f  裸持续性=%.3f  "
              "成对差=%+.4f (归一 %+.3f)"
              % (tag, r2s.mean(), W, rs[0]["base_r2"], rs[0]["base_raw_r2"],
                 pds.mean(), pnorm.mean()))

    if "L_geom" in report:
        g = report["L_geom"]
        thr = max(g["W"], 0.05)
        ci_ok = all(lo > 0 for lo, _ in g["ci_all"])
        passed = g["paired_mean"] > thr and ci_ok
        print("\n主门(L_geom, 预注册字面版):成对差 %+.4f  门槛 max(W=%.3f, 0.05)=%.3f  "
              "CI 全部 >0: %s  ->  %s"
              % (g["paired_mean"], g["W"], thr, ci_ok, "通过" if passed else "未过"))
        # 单位不匹配的说明:0.05 这个门槛沿用自旧目标,那里的度量是**方差归一**的
        # 相对误差;而成对差是**原始平方误差**。Var(Y)=%.4f,所以 0.05 原始单位
        # 等价于要求归一后改善 0.05/Var(Y) —— 记录下来,但**不在事后改门槛**。
        print("     单位说明:Var(Y)=%.4f,故 0.05 原始单位 = 归一 %.3f;"
              "本轮归一成对差 %+.3f,W(归一)≈%.3f"
              % (g["var_y"], 0.05 / max(1e-12, g["var_y"]),
                 g["paired_norm_mean"], g["W"]))
        report["gate"] = {"threshold_literal": thr, "passed_literal": bool(passed),
                          "ci_all_positive": bool(ci_ok),
                          "threshold_in_normalized_units":
                              0.05 / max(1e-12, g["var_y"]),
                          "paired_norm_mean": g["paired_norm_mean"]}

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(report, open(a.out, "w"), indent=2, ensure_ascii=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
