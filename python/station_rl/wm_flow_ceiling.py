# python/station_rl/wm_flow_ceiling.py
"""F13:出口流量的**上界**与**公式基线**——一次出两个数。

为什么两个数都要
----------------
上界只回答"这个目标能不能被预测",不回答"是不是已经被现成公式预测掉了"。2026-08-15
的教训:累计回报的上界不低(解析回归 0.704),但那 0.704 九成由出口宽度撑起来 ——
公式的地盘。只看上界就会把"公式已经吃掉的部分"当成世界模型的空间,白跑三轮。

所以本诊断同时给:
  上界        真值状态 + 出口特征 -> 下一宏步该出口流量,岭回归留一布局
  持续性基线  下一步流量 = 当前流量
  容量公式    流量 = 宽度 × 比流量(系数由回归拟合,对公式从宽)
  容量∩需求   min(宽度×c, 该出口的意图需求) —— 最强的解析基线
真实空间 = 上界 − 最强基线。

预注册读法(写在跑之前)
  上界 < 0.30                  -> 流量不可预测,整条线停(先查聚合窗口)
  上界 − 最强基线 < 0.15       -> 公式够用,世界模型不必要,改去做密度/队列
  两者都过                      -> 值得加解码头训练

样本单位是 (episode, 宏步, 出口),但**留一按布局**分折 —— 几何在布局内是常数,
按样本切会让"认出布局"冒充"学会几何"(2026-08-15 已在探针上踩过)。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

np.seterr(all="ignore")   # macOS Accelerate BLAS 的假 divide-by-zero,见 wm_ceiling_probe

from station_rl.train_cell_wm import DEFAULT_K, _CellsView, load_cells_data
from station_rl.wm_ceiling_probe import _ridge_fit, _ridge_pred, _zscore_fit

#: 出口行字段序(macro_observer.gd): [x, z, width, queue_frac, evac_frac, throughput]
EX_W, EX_Q, EX_EV, EX_TP = 2, 3, 4, 5


def build_flow_table(npz_path: str, k: int, agg: int = 1, horizon: int = 1):
    """-> dict of 特征块 + 目标。样本 = (episode, 宏步, 出口)。

    agg>1:把 agg 个宏步的流量加起来当一个目标(检验稀疏性是否压低了上界)。
    horizon>1:目标是 t+horizon 处的流量(而不是 t+1)。**这才是决策相关的问法**:
      h=1 时"下一步流量≈当前流量"的持续性基线能拿 0.86,题目太容易(2026-08-15 实测);
      拉长视界后持续性会衰减,而动作(牌指向哪个出口)只有在这里才可能显出价值。
    另外返回 y_delta = 流量变化量,以及 act 块(有几块牌指向该出口)——持续性基线
    在变化量上原理上无能为力,而这正是"改牌后流量怎么重分配"要预测的东西。
    """
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    raw = np.load(npz_path)
    lf = (raw["layout_file_per_episode"] if "layout_file_per_episode" in raw.files
          else np.array([""] * len(d["layout_idx"])))
    T = d["T_use"]
    rows = {kk: [] for kk in ("y", "y_delta", "y_share", "cur_share", "own",
                              "width", "demand", "cap_dem", "state", "act", "lf")}
    for r in range(len(d["sel"])):
        key = str(lf[d["sel"][r]])
        for t in range(T - agg - horizon):
            c_t = view(r, t)
            ex = np.asarray(c_t["exits"], np.float64)          # [ne, 6]
            ne = len(c_t["exit_ids"])
            if ne == 0:
                continue
            # t+horizon 起 agg 个宏步的流量(该出口)
            fut = np.zeros(ne)
            for dt in range(horizon, horizon + agg):
                fut += np.asarray(view(r, t + dt)["exits"], np.float64)[:ne, EX_TP]
            cur = ex[:ne, EX_TP] * agg            # 同量纲的"当前流量"参照
            # 每出口的意图需求:所有格对该出口的意图之和 × 该格人数
            dens = np.asarray(c_t["density"], np.float64).ravel()
            intent = np.asarray(c_t["intent"], np.float64).reshape(len(dens), ne)
            demand = (intent * dens[:, None]).sum(axis=0)
            # 全局状态(与出口无关,广播到每个出口样本)
            st = np.array([dens.sum(), dens.max(), float(np.asarray(
                c_t["speed"], np.float64).mean()), float(t) / max(1, T)])
            w = ex[:ne, EX_W]
            # 动作:t 时刻有几块牌指向出口 j(actions 是每块牌选的出口下标)
            av = np.asarray(d["actions"][r, min(t, T - 1)], np.int64).ravel()
            acnt = np.bincount(av[(av >= 0) & (av < ne)], minlength=ne).astype(float)
            fs, cs = fut.sum(), cur.sum()
            for j in range(ne):
                rows["y"].append(fut[j])
                # 分配比例:改牌影响的是"人往哪个口走"而不是总流量,所以份额
                # 比水平对动作更敏感 —— 动作通道到底有没有用,这个目标最能验。
                rows["y_share"].append(fut[j] / max(1e-9, fs))
                rows["cur_share"].append([cur[j] / max(1e-9, cs)])
                rows["y_delta"].append(fut[j] - cur[j])
                rows["act"].append([acnt[j], acnt.sum(),
                                    acnt[j] / max(1e-9, acnt.sum())])
                rows["own"].append(ex[j, [EX_TP, EX_Q, EX_EV]])
                rows["width"].append([w[j], w.sum(), w[j] / max(1e-9, w.sum())])
                rows["demand"].append([demand[j], demand.sum(),
                                       demand[j] / max(1e-9, demand.sum())])
                rows["cap_dem"].append([min(w[j] * 1.3, demand[j])])
                rows["state"].append(st)
                rows["lf"].append(key)
    out = {kk: np.asarray(v, np.float64) for kk, v in rows.items() if kk != "lf"}
    out["y"] = out["y"].reshape(-1, 1)
    out["y_delta"] = out["y_delta"].reshape(-1, 1)
    out["cur"] = out["own"][:, :1] * agg
    out["y_share"] = out["y_share"].reshape(-1, 1)
    out["lf"] = np.asarray(rows["lf"])
    return out


def collect_exit_flows(npz_path: str, k: int):
    """-> (TP[T, N, ne_max] 出口吞吐, ne_of[N], lf_per_row[N], T, N)。

    只取出口吞吐这一列,给曲线目标用。单独抽出来是为了**向量化**:曲线目标的行数
    是单点目标的 15 倍(13.5 万行),逐行 Python 循环建表要几分钟。
    """
    d = load_cells_data(npz_path, k=k)
    view = _CellsView(d)
    raw = np.load(npz_path)
    lf_ep = (raw["layout_file_per_episode"] if "layout_file_per_episode" in raw.files
             else np.array([""] * len(d["layout_idx"])))
    T, N = d["T_use"], len(d["sel"])
    ne_of = np.array([len(view(r, 0)["exit_ids"]) for r in range(N)], np.int64)
    ne_max = int(ne_of.max()) if N else 0
    TP = np.zeros((T, N, ne_max))
    for r in range(N):
        n = ne_of[r]
        for t in range(T):
            ex = np.asarray(view(r, t)["exits"], np.float64)
            TP[t, r, :n] = ex[:n, EX_TP]
    lf_row = np.array([str(lf_ep[d["sel"][r]]) for r in range(N)])
    return TP, ne_of, lf_row, T, N


def build_flow_curve_table(npz_path: str, k: int, horizon: int = 15, agg: int = 1,
                           drop_empty: bool = True):
    """**整条**流量曲线:h=1..horizon 每一步的出口分配比例。

    为什么从单点 h=15 改成整条曲线(spec §12.4 第 1 步)
    ----------------------------------------------
    单点 h=15 的目标被 z 消融证伪:潜状态置零(0.535)与完整 z(0.558)之差 0.023 远小于
    编码器抖动带宽 0.074 —— 90 秒后的出口分配几乎全由"几何 + 牌指向"决定,人群当前
    状态不进入答案,所以那个目标撑不起"世界模型"的主张。
    而 h=1 处持续性基线能拿 0.860,说明**短视界是强状态依赖**的。整条曲线同时含短、
    长视界:要预测 h=1..15 的形状,模型必须知道"现在人在哪、往哪走",而这只能来自潜
    状态;并且每一步的潜状态只能由动力学**逐步滚出来**,展开路径第一次成为必需品。

    drop_empty(默认 True):丢掉**目标窗口内一个人都没出去**的组。这种组的份额分母为
    0,y_share 全 0,而 masked softmax 的输出恒和为 1 —— 目标本身没定义,任何模型都
    只能吃这份误差。短视界尤其严重:h=1 有 513/1900 组(27%)是空窗,h=15 还有 118 组
    (6%)。**单点表 build_flow_table 保留了这些行**,所以此前报的 h=15 成绩里含这 6%
    的构造性噪声;此处不回改单点表(不动已报数字),只在曲线目标上按定义剔除,并且
    各臂与基线都在同一批行上评测,消融比较不受影响。

    行序固定为 t0 -> h -> episode -> 出口,下游特征装配按同一顺序向量化拼接,
    所以这个顺序是接口的一部分,不能改(改了要同步改 wm_flow_curve.build_curve_arms)。
    分组(masked softmax 的归一单位)是 (t0, h, episode):份额在**每个 h 上各自**归一。
    """
    if agg != 1:
        raise ValueError("曲线目标只支持 agg=1(逐宏步),要聚合请用 build_flow_table")
    TP, ne_of, lf_row, T, N = collect_exit_flows(npz_path, k)
    n_t0 = T - agg - horizon               # 与 build_flow_table 的窗口起点数一致
    if n_t0 <= 0:
        raise ValueError("horizon 太长:窗口起点数 %d" % n_t0)
    rep = np.repeat(np.arange(N), ne_of)                       # 每行属于哪个 episode
    jj = np.concatenate([np.arange(n) for n in ne_of])          # 每行是第几个出口
    n_blk = len(rep)
    ys, cs, hs, gs, r_i, t_i, j_i, ok = [], [], [], [], [], [], [], []
    gid = 0
    for t0 in range(n_t0):
        cur = TP[t0]                                           # [N, ne_max]
        cur_s = cur / np.maximum(1e-9, cur.sum(1, keepdims=True))
        for h in range(1, horizon + 1):
            fut = TP[t0 + h]
            fsum = fut.sum(1, keepdims=True)
            fut_s = fut / np.maximum(1e-9, fsum)
            ys.append(fut_s[rep, jj])
            cs.append(cur_s[rep, jj])
            hs.append(np.full(n_blk, h, np.int64))
            gs.append(gid + rep)
            r_i.append(rep); t_i.append(np.full(n_blk, t0, np.int64)); j_i.append(jj)
            ok.append(fsum.ravel()[rep] > 1e-9)                # 目标是否有定义
            gid += N
    cat = np.concatenate
    out = {"y_share": cat(ys).reshape(-1, 1), "cur_share": cat(cs).reshape(-1, 1),
           "H": cat(hs), "G": cat(gs), "lf": lf_row[cat(r_i)],
           "idx_r": cat(r_i), "idx_t0": cat(t_i), "idx_j": cat(j_i),
           "ne_of": ne_of, "T": T, "N": N, "n_t0": n_t0, "horizon": horizon}
    valid = cat(ok)
    out["n_dropped"] = int((~valid).sum())
    if drop_empty:
        for kk in ("y_share", "cur_share", "H", "G", "lf",
                   "idx_r", "idx_t0", "idx_j"):
            out[kk] = out[kk][valid]
    out["valid"] = valid
    return out


def loo(blocks, Y, LF, lams=(1.0, 10.0, 100.0, 1000.0)):
    """留一布局 CV -> (R², 相对误差)。相对误差 = MSE / Var(Y),1.0 = 猜均值。"""
    best = None
    for lam in lams:
        pred = np.zeros_like(Y)
        for l in np.unique(LF):
            te, tr = LF == l, LF != l
            Xtr, Xte = [], []
            for B in blocks:
                mu, sd = _zscore_fit(B[tr])
                Xtr.append((B[tr] - mu) / sd)
                Xte.append((B[te] - mu) / sd)
            W = _ridge_fit(np.hstack(Xtr), Y[tr], lam)
            pred[te] = _ridge_pred(W, np.hstack(Xte))
        mse = float(((pred - Y) ** 2).mean())
        v = float(Y.var())
        cand = (1.0 - mse / max(1e-12, v), mse / max(1e-12, v))
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--agg", type=int, action="append", default=[],
                    help="流量聚合的宏步数,可重复(默认 1,2,3)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    aggs = a.agg or [1, 2, 3]

    report = {}
    for hz in aggs:
        T = build_flow_table(a.npz, a.k, 1, hz)
        LF = T["lf"]
        print("\n=== 预测视界 h=%d 宏步(%d 秒后) ===" % (hz, hz * 6))
        for tname, Y in (("流量水平", T["y"]), ("流量变化量", T["y_delta"]),
                         ("分配比例", T["y_share"])):
            print("  [%s] 样本 %d, 布局 %d, std %.5f"
                  % (tname, len(Y), len(set(LF.tolist())), float(Y.std())))
            arms = {
                "上界(状态+出口+需求+动作)": [T["state"], T["own"], T["width"],
                                     T["demand"], T["act"]],
                "上界去掉动作": [T["state"], T["own"], T["width"], T["demand"]],
                "持续性(当前流量)": [T["cur"] if tname != "分配比例"
                               else T["cur_share"]],
                "容量公式(宽度)": [T["width"]],
                "容量∩需求": [T["cap_dem"]],
            }
            res = {}
            for name, blocks in arms.items():
                r2, rel = loo(blocks, Y, LF)
                res[name] = {"r2": r2, "rel": rel}
                print("    %-22s R²=%7.3f  相对误差=%6.3f" % (name, r2, rel))
            ceil = res["上界(状态+出口+需求+动作)"]["r2"]
            base = max(res[k]["r2"] for k in arms if not k.startswith("上界"))
            act_gain = ceil - res["上界去掉动作"]["r2"]
            gap = ceil - base
            if ceil < 0.30:
                v = "上界 < 0.30 -> 不可预测"
            elif gap < 0.15:
                v = "空间 < 0.15 -> 现成基线够用"
            else:
                v = "两门都过 -> 值得加解码头"
            print("    最强基线 R²=%.3f  空间=%.3f  动作贡献=%+.3f  -> %s"
                  % (base, gap, act_gain, v))
            report[f"h{hz}_{tname}"] = {
                "n": len(Y), "arms": res, "ceiling": ceil,
                "best_baseline": base, "gap": gap,
                "action_gain": act_gain, "verdict": v}

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(report, open(a.out, "w"), indent=2, ensure_ascii=False)
        print("\n->", a.out)


if __name__ == "__main__":
    main()
