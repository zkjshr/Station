"""RP3 预警器 v0:纯几何特征识别"就近规则长尾工况"(2026-09-28)。

问题:不跑任何仿真,只用布局 JSON 的几何量(出口位置/宽度/热点区域),
能否预测该 (布局,浓度) 工况下 static_nearest 的 regret_oracle(=换方案
可挽回的 6min 疏散率)?能识别 regret≥5% 的长尾工况吗?

特征(热点圆心在 region 内准均匀分布——与 crowd_manager._hotspot_center
的无理数旋转哈希同分布,故用 64 个准均匀采样点近似副本平均,解耦种子):
  d_near_norm    热点中心到最近出口距离 / 场地对角线
  w_near_share   最近出口宽度占全部门宽比例
  n_point_near   最近出口同时是几张牌的最近出口(static_nearest 会把
                 多少块牌的人群压向热点门)
  crowd_press    rho_hot × w_near_share(拥挤度×门宽占比交互项)
  rho_hot        热点出生密度(配置级)
标签:
  连续 regret_oracle(regret.csv);二值 long_tail = regret_oracle ≥ 0.05
评估:
  1. 逐特征 Spearman(与 regret_oracle)
  2. 留一底布局交叉验证(LOBO, 8 折)的逻辑回归 AUC/准确率
  3. 最优单特征/双特征简单规则(可解释优先)
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

from station_rl.hotspot_policies import (
    _dist, _load_geometry, _nearest_exit_idx)

LAYOUT_DIR = "runs/rp1_layouts"
REGRET_CSV = "runs/rp3_oracle/analysis/regret.csv"
OUT_DIR = "runs/rp3_oracle/analysis/warning_v0"
N_CENTER_SAMPLES = 64
TAIL_TAU = 0.05


def quasi_uniform_centers(region, n):
    """无理数旋转序列采样,逼近 _hotspot_center 哈希的准均匀分布。"""
    x, y, w, h = region
    pts = []
    for i in range(n):
        u = (i * 0.61803398875) % 1.0
        v = (i * 0.41421356237) % 1.0
        pts.append((x + u * w, y + v * h))
    return pts


def geometry_features(layout_path):
    d = json.load(open(layout_path))
    exits, signs = _load_geometry(layout_path)
    region = d.get("hotspot_region")
    if not region:
        return None
    floor = d.get("floor", {})
    fs = floor.get("size", [200, 80])
    diag = (fs[0] ** 2 + fs[1] ** 2) ** 0.5
    widths = np.array([max(float(e.get("width", 1.0)), 0.1) for e in exits])
    total_w = float(widths.sum())
    epos = [e["pos"] for e in exits]
    # static_nearest 指派(与 StaticNearestPolicy 同算法)
    sign_near = [_nearest_exit_idx(s["pos"], exits) for s in signs]

    feats = []
    for cx, cz in quasi_uniform_centers(region, N_CENTER_SAMPLES):
        near = min(range(len(exits)), key=lambda e: _dist((cx, cz), epos[e]))
        d_near = _dist((cx, cz), epos[near])
        feats.append({
            "d_near_norm": d_near / diag,
            "w_near_share": float(widths[near]) / total_w,
            "n_point_near": float(sum(1 for s in sign_near if s == near)),
            "crowd_press": 0.0,        # rho_hot 下面补
        })
    out = {}
    for k in ("d_near_norm", "w_near_share", "n_point_near"):
        out[k] = float(np.mean([f[k] for f in feats]))
    return out, total_w, len(exits)


def analytic_load_features(layout_path, radius, frac):
    """零仿真载荷模型:人群质量按"最近牌"势力范围归到各出口,除以门容量。

    质量 = 背景(1-frac)×N 全场均匀 + 热点 frac×N 半径 radius 圆(对 64 个
    准均匀圆心取期望)。牌 s 的势力范围 = 全场到 s 欧氏最近的区域(1 m 栅格);
    牌的目标出口 = static_nearest(牌到最近出口)。容量 = width×1.3×360。
    特征 = max_e 载荷/容量(就近分配下最挤门的过载比)。
    """
    d = json.load(open(layout_path))
    exits, signs = _load_geometry(layout_path)
    region = d.get("hotspot_region")
    if not region:
        return None
    fs = d.get("floor", {}).get("size", [200, 80])
    sx, sz = float(fs[0]), float(fs[1])
    widths = np.array([max(float(e.get("width", 1.0)), 0.1) for e in exits])
    cap = widths * 1.3 * 360.0                      # 人
    spos = np.array([s["pos"] for s in signs], float)
    epos = [e["pos"] for e in exits]
    target = np.array([_nearest_exit_idx(s["pos"], exits) for s in signs])
    # 1 m 栅格的牌势力范围(与圆心无关,布局级)
    gx = np.arange(-sx/2 + 0.5, sx/2, 1.0)
    gz = np.arange(-sz/2 + 0.5, sz/2, 1.0)
    GX, GZ = np.meshgrid(gx, gz)
    d2 = ((GX[..., None] - spos[:, 0]) ** 2
          + (GZ[..., None] - spos[:, 1]) ** 2)
    near_sign = d2.argmin(-1)                       # H×W
    area_share = np.array([(near_sign == s).mean() for s in range(len(signs))])
    # 热点圆内采样点的势力归属(对每个圆心)
    n_pts = 200
    ang = np.linspace(0, 2*np.pi, n_pts, endpoint=False)
    rad = radius * np.sqrt(np.linspace(0, 1, 20))   # 极坐标均匀
    AA, RR = np.meshgrid(ang, rad)
    ox, oy, ow, oh = region
    hot_frac_mass = []
    for cx, cz in quasi_uniform_centers(region, N_CENTER_SAMPLES):
        px = cx + (RR * np.cos(AA)).ravel()
        pz = cz + (RR * np.sin(AA)).ravel()
        d2h = ((px[:, None] - spos[:, 0]) ** 2
               + (pz[:, None] - spos[:, 1]) ** 2)
        hot_frac_mass.append(np.bincount(d2h.argmin(-1),
                                         minlength=len(signs)) / len(px))
    hot_share = np.mean(hot_frac_mass, axis=0)      # 各牌分到的热点质量比例
    N = 1000.0
    load_exit = np.zeros(len(exits))
    for s in range(len(signs)):
        mass = N * (1 - frac) * area_share[s] + N * frac * hot_share[s]
        load_exit[target[s]] += mass
    ratio = load_exit / cap
    return {
        "max_load_ratio": float(ratio.max()),
        "mean_load_ratio": float(ratio.mean()),
        "load_imbalance": float(ratio.max() / max(ratio.mean(), 1e-9)),
    }


def spearman(x, y):
    def ranks(a):
        a = np.asarray(a, float)
        order = np.argsort(a, kind="mergesort")
        r = np.empty(len(a))
        sa = a[order]
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and sa[j + 1] == sa[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 + 0.5
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx**2).sum() * (ry**2).sum()))


def logit_fit(X, y, l2=1.0, iters=300, lr=0.1):
    """numpy 逻辑回归(标准化特征,L2)。"""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        resid = p - y
        g = Z.T @ resid / len(y) + l2 * w / len(y)
        g[-1] = (Z[-1] * 0).sum() + resid.mean()      # 截距不惩罚
        w -= lr * g
    return w, mu, sd


def logit_pred(w, mu, sd, X):
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    return 1.0 / (1.0 + np.exp(-Z @ w))


def auc(y, s):
    pos, neg = [(i, s[i]) for i in range(len(y)) if y[i] == 1], \
               [(i, s[i]) for i in range(len(y)) if y[i] == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum(1 for _, sp in pos for _, sn in neg
               if sp > sn) + 0.5 * sum(1 for _, sp in pos for _, sn in neg
                                       if sp == sn)
    return wins / (len(pos) * len(neg))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = list(csv.DictReader(open(REGRET_CSV)))
    data = []
    for r in rows:
        lp = os.path.join(LAYOUT_DIR, "%s_r%d_f%.2f.json"
                          % (r["base"], int(r["radius"]), float(r["frac"])))
        gf = geometry_features(lp)
        if gf is None:
            continue
        feats, total_w, n_exits = gf
        rho = float(r["rho_hot"])
        lf_feats = analytic_load_features(lp, int(r["radius"]), rho and float(r["frac"]))
        data.append({
            "base": r["base"], "radius": int(r["radius"]),
            "frac": float(r["frac"]), "rho_hot": rho,
            **feats,
            **(lf_feats or {}),
            "crowd_press": rho * feats["w_near_share"],
            "total_w": total_w, "n_exits": n_exits,
            "regret_oracle": float(r["regret_oracle"]),
            "static_nearest": float(r["static_nearest"]),
        })
    FIELDS = ["d_near_norm", "w_near_share", "n_point_near", "crowd_press",
              "rho_hot", "max_load_ratio", "mean_load_ratio", "load_imbalance"]
    X = np.array([[d_[f] for f in FIELDS] for d_ in data])
    reg = np.array([d_["regret_oracle"] for d_ in data])
    y = (reg >= TAIL_TAU).astype(int)
    bases = [d_["base"] for d_ in data]

    print("n=%d 工况, 长尾(regret≥%.0f%%)=%d" % (len(data), 100*TAIL_TAU, y.sum()))
    print("\n== 逐特征 Spearman(与 regret_oracle)==")
    for j, f in enumerate(FIELDS):
        print("  %-14s %+.3f" % (f, spearman(X[:, j], reg)))
    print("  (参照)w_near_share×(-1) 与 static_nearest 水平的 Spearman: %+.3f"
          % spearman(X[:, 1], np.array([d_["static_nearest"] for d_ in data])))

    # LOBO-CV 逻辑回归(留布局:泛化到没见过的几何——最严苛)
    ub = sorted(set(bases))
    oof = np.zeros(len(data))
    for b in ub:
        tr = [i for i in range(len(data)) if bases[i] != b]
        te = [i for i in range(len(data)) if bases[i] == b]
        w, mu, sd = logit_fit(X[tr], y[tr].astype(float))
        oof[te] = logit_pred(w, mu, sd, X[te])
    print("\n== LOBO-CV(留一底布局, 8 折;泛化到未见几何)==")
    print("长尾识别 AUC=%.3f  acc@0.5=%.2f  (正例率 %.2f)"
          % (auc(y, oof), float(((oof > 0.5) == y).mean()), y.mean()))

    # LOCO-CV(留配置:布局已知,泛化到新人流状况——部署现实协议)
    cfgs = [(d_["radius"], d_["frac"]) for d_ in data]
    uc = sorted(set(cfgs))
    oof_c = np.zeros(len(data))
    for c in uc:
        tr = [i for i in range(len(data)) if cfgs[i] != c]
        te = [i for i in range(len(data)) if cfgs[i] == c]
        w, mu, sd = logit_fit(X[tr], y[tr].astype(float))
        oof_c[te] = logit_pred(w, mu, sd, X[te])
    print("== LOCO-CV(留一浓度配置, 10 折;布局已知新工况)==")
    print("长尾识别 AUC=%.3f  acc@0.5=%.2f" %
          (auc(y, oof_c), float(((oof_c > 0.5) == y).mean())))
    for j, f in enumerate(FIELDS):
        oof1 = np.zeros(len(data))
        for c in uc:
            tr = [i for i in range(len(data)) if cfgs[i] != c]
            te = [i for i in range(len(data)) if cfgs[i] == c]
            w, mu, sd = logit_fit(X[tr, j:j+1], y[tr].astype(float))
            oof1[te] = logit_pred(w, mu, sd, X[te, j:j+1])
        print("  单特征 %-14s AUC=%.3f" % (f, auc(y, oof1)))
    # 连续 regret 的秩预测(LOCO)
    reg_oof = np.zeros(len(data))
    for c in uc:
        tr = [i for i in range(len(data)) if cfgs[i] != c]
        te = [i for i in range(len(data)) if cfgs[i] == c]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = np.hstack([(X[tr]-mu)/sd, np.ones((len(tr), 1))])
        zt = np.hstack([(X[te]-mu)/sd, np.ones((len(te), 1))])
        wv = np.linalg.lstsq(Z, reg[tr], rcond=None)[0]
        reg_oof[te] = zt @ wv
    print("连续 regret LOCO Spearman = %+.3f" % spearman(reg_oof, reg))
    # 单特征 LOBO 对照
    for j, f in enumerate(FIELDS):
        oof1 = np.zeros(len(data))
        for b in ub:
            tr = [i for i in range(len(data)) if bases[i] != b]
            te = [i for i in range(len(data)) if bases[i] == b]
            w, mu, sd = logit_fit(X[tr, j:j+1], y[tr].astype(float))
            oof1[te] = logit_pred(w, mu, sd, X[te, j:j+1])
        print("  单特征 %-14s AUC=%.3f" % (f, auc(y, oof1)))

    # 逐工况落盘
    with open(os.path.join(OUT_DIR, "features.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w_.writeheader(); w_.writerows(data)
    json.dump({"tau": TAIL_TAU, "n": len(data), "n_tail": int(y.sum()),
               "lobo_auc": auc(y, oof),
               "lobo_acc": float(((oof > 0.5) == y).mean())},
              open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=1)
    print("\n-> %s" % OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())
