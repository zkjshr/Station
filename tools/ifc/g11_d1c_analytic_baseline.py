#!/usr/bin/env python3
"""G11 D1'-c: 解析基线对照——"宽度 x 时长 x 拥堵"的简单模型能否超过
喂真值 z 的解码头?(零重训、不启动 Godot)

在**同一批样本**(episode×时刻×出口)上并排比:
  解析侧(只用 w,q 两个输入量纲已知的特征, 训练族内留一布局交叉验证拟合):
    M_const : 常数均值
    M_w     : ŷ ~ a+b·w                (纯宽度线性)
    M_q     : ŷ ~ a+b·q                (当前排队)
    M_wq    : ŷ ~ a+b·w+c·q            (可加结构)
    M_capQ  : ŷ = min(k·capn(w), l·q)  (物理容量 x 利用率 形状; 二维网格拟合)
  解码器侧(对照): 指定 ckpt 的 exit 头, teacher 口径
    z_t = encode_state(真实观测图), pred = decode_exits(z,h,ctx)[...,1]
目标 y = 该出口该步的真值瞬时吞吐(EXIT_THR_COL, max_ped 归一),
另报 k 步累计吞吐分布作排序尺度参考。R² 用**合并池方差**(教训 6)。

hub 数据只做最终读数(hard boundary 允许的阶段 0 定位用途), 记入 hub_ledger。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from station_rl.cell_state import (EXIT_QUEUE_COL, EXIT_THR_COL,  # noqa: E402
                                   EXIT_WIDTH_COL, SPECIFIC_FLOW,
                                   cells_to_graph, collate_cell_graphs,
                                   set_action_edges)
from station_rl.cell_world_model import load_cell_wm  # noqa: E402
from station_rl.train_cell_wm import _CellsView, load_cells_data  # noqa: E402

WINDOW_S = 6.0


def collect_samples(npz_path: str, k: int, reward_scale: float):
    """-> dict(rows=list, layout=list, W,Q,Y,CUM,K_eff)。只取 length>=k+1。"""
    data = load_cells_data(npz_path, k=k, reward_scale=reward_scale)
    view = _CellsView(data)
    li_all = np.asarray(data["layout_idx"])[data["sel"]]
    T_use = data["T_use"]
    W, Q, Y, CUM, LAY, ROWS_T, IDX_J = [], [], [], [], [], [], []
    for row in range(len(data["sel"])):
        ts = list(range(2, max(3, T_use - 1)))
        for t in ts:
            c = view(row, t)
            ne = len(c["exits"])
            future_thrs = []
            for hh in range(min(k, T_use - t)):
                try:
                    ch = view(row, t + hh)
                except Exception:
                    ch = None
                if ch is None or len(ch["exits"]) != ne:
                    continue
                future_thrs.append([float(e[5]) for e in ch["exits"]])
            if not future_thrs:
                continue
            ft = np.asarray(future_thrs)          # [H, ne]
            cum = ft.sum(axis=0)
            for j, e in enumerate(c["exits"]):
                w = float(e[2])
                if w <= 0:
                    continue
                W.append(w)
                Q.append(float(e[3]))
                Y.append(float(ft[0, j]))         # h=0 瞬时吞吐 == EXIT_THR_COL(t)
                CUM.append(float(cum[j]))
                LAY.append(int(li_all[row]))
                ROWS_T.append((row, t))
                IDX_J.append(j)
    return {"W": np.array(W), "Q": np.array(Q), "Y": np.array(Y),
            "CUM": np.array(CUM), "LAY": np.array(LAY), "rows_t": ROWS_T,
            "idx_j": IDX_J}


# --- 解析模型(训练族上拟合) -------------------------------------------------

def lolo_eval(smp, model_name):
    """训练族 leave-one-layout-out: 返回折外预测数组与每折参数摘要。"""
    W, Q, Y, L = smp["W"], smp["Q"], smp["Y"], smp["LAY"]
    oof = np.full(len(Y), np.nan)

    def feats(name, w, q):
        return {"M_const": np.zeros((len(w), 0)),
                "M_w": np.stack([w], 1),
                "M_q": np.stack([q], 1),
                "M_wq": np.stack([w, q], 1)}[name]

    folds = []
    for lay in sorted(set(L.tolist())):
        tr, te = L != lay, L == lay
        X1tr = np.concatenate([np.ones((int(tr.sum()), 1)),
                               feats(model_name, W[tr], Q[tr])], 1)
        beta, *_ = np.linalg.lstsq(X1tr, Y[tr], rcond=None)
        X1te = np.concatenate([np.ones((int(te.sum()), 1)),
                               feats(model_name, W[te], Q[te])], 1)
        oof[te] = X1te @ beta
        folds.append({"holdout_layout": int(lay), "beta": beta.tolist()})
    return oof, folds


def fit_capq(W, Q, Y):
    """min(k*capn(w), l*q): 物理容量 x 利用率形状, (k,l) 粗网格。"""
    capn = W * SPECIFIC_FLOW * WINDOW_S / 230.0   # 归一化人数/步 的物理上限(训练集 max_ped=230)

    best, bk, bl = None, 0, 0
    for kk in np.linspace(0.05, 1.5, 30):
        for ll in np.linspace(0.005, 0.60, 40):
            p = np.minimum(kk * capn, ll * Q)
            sse = float(((p - Y) ** 2).mean())
            if best is None or sse < best:
                best, bk, bl = sse, float(kk), float(ll)
    return {"kappa": bk, "lambda": bl}, \
        lambda w, q: np.minimum(bk * w * SPECIFIC_FLOW * WINDOW_S / 230.0,
                                bl * q)


def r2(pred, y):
    y = np.asarray(y, float)
    var = max(y.var(), 1e-12)
    return float(1.0 - ((np.asarray(pred) - y) ** 2).mean() / var)


@torch.no_grad()
def decoder_preds(ckpt, smp, npz_path: str, k: int,
                  reward_scale: float, batch_rows: int = 24):
    """与样本同网格的 exit 吞吐 teacher 读数(样本三元组 (row,t,j) 对齐)。"""
    data = load_cells_data(npz_path, k=k, reward_scale=reward_scale)
    wm = load_cell_wm(ckpt)
    geo = bool(getattr(wm, "geo_feat", False))
    view = _CellsView(data)
    rt = smp["rows_t"]
    jj = smp["idx_j"]
    preds = []
    for i0 in range(0, len(rt), batch_rows):
        chunk = rt[i0:i0 + batch_rows]
        jsub = jj[i0:i0 + batch_rows]
        cells = [view(r, t) for r, t in chunk]
        sg, cg = [], []
        from station_rl.cell_state import static_only_nodes
        for (r, t), c in zip(chunk, cells):
            acts = [int(x) for x in data["actions"][r, t]]
            g = set_action_edges(cells_to_graph(c, geo=geo), acts)
            sg.append(g)
            gg = dict(g)
            gg["static_nodes"] = static_only_nodes(gg)
            cg.append(gg)
        sb = collate_cell_graphs(sg, "nodes")
        cb = collate_cell_graphs(cg, "static_nodes")
        z = wm.encode_state(sb)
        _, h = wm.encode_ctx(cb)
        e = wm.decode_exits(z, h, cb)             # [B,E,2]
        for bi, j in enumerate(jsub):
            preds.append(float(e[bi, j, 1]))
    return np.asarray(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--hub-npz", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--reward-scale", type=float, default=9.163860321044922)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    print("collecting train samples...")
    tr = collect_samples(a.train_npz, a.k, a.reward_scale)
    print(f"train samples={len(tr['Y'])}")
    models = ["M_const", "M_w", "M_q", "M_wq"]

    # 折外(留一布局) R²
    lolo = {}
    for mn in models:
        oof, folds = lolo_eval(tr, mn)
        lolo[mn] = {"oof_R2": r2(oof, tr["Y"]), "n_folds": len(folds)}
    kappal, f_capq = fit_capq(tr["W"], tr["Q"], tr["Y"])
    # capQ 折外
    oof_cq = np.full(len(tr["Y"]), np.nan)
    for lay in sorted(set(tr["LAY"].tolist())):
        ms, te = tr["LAY"] != lay, tr["LAY"] == lay
        _, fcq = fit_capq(tr["W"][ms], tr["Q"][ms], tr["Y"][ms])
        oof_cq[te] = fcq(tr["W"][te], tr["Q"][te])
    lolo["M_capQ"] = {"oof_R2": r2(oof_cq, tr["Y"]),
                      "params_fullfit": kappal}

    print("collecting hub samples...")
    hu = collect_samples(a.hub_npz, a.k, a.reward_scale)
    print(f"hub samples={len(hu['Y'])}")

    # 全训练集拟合 -> hub 预测
    full_models = {}
    for mn in models:
        wq = {"M_const": np.zeros((len(tr["W"]), 0)),
              "M_w": np.stack([tr["W"]], 1),
              "M_q": np.stack([tr["Q"]], 1),
              "M_wq": np.stack([tr["W"], tr["Q"]], 1)}[mn]
        hw = np.zeros((len(hu["W"]), 0))
        if mn == "M_w":
            hw = np.stack([hu["W"]], 1)
        elif mn == "M_q":
            hw = np.stack([hu["Q"]], 1)
        elif mn == "M_wq":
            hw = np.stack([hu["W"], hu["Q"]], 1)
        X1 = np.concatenate([np.ones((len(tr["W"]), 1)), wq], 1)
        beta, *_ = np.linalg.lstsq(X1, tr["Y"], rcond=None)
        Xh = np.concatenate([np.ones((len(hw), 1)), hw], 1)
        full_models[mn] = {"coef": beta.tolist(),
                           "hub_R2": r2(Xh @ beta, hu["Y"])}
    _, fcq_full = fit_capq(tr["W"], tr["Q"], tr["Y"])
    full_models["M_capQ"] = {
        "params": kappal,
        "hub_R2": r2(fcq_full(hu["W"], hu["Q"]), hu["Y"])}

    print("decoder teacher readout on the same grids...")
    dec_tr = decoder_preds(a.ckpt, tr, a.train_npz, a.k, a.reward_scale)
    dec_hu = decoder_preds(a.ckpt, hu, a.hub_npz, a.k, a.reward_scale)

    out = {
        "date": "2026-08-27",
        "target": "单步真值出口吞吐(EXIT_THR_COL,max_ped 归一);同网格对照解码器",
        "corr": {
            "train": {"corr_y_w": float(np.corrcoef(tr["Y"], tr["W"])[0, 1]),
                      "corr_y_q": float(np.corrcoef(tr["Y"], tr["Q"])[0, 1])},
            "hub": {"corr_y_w": float(np.corrcoef(hu["Y"], hu["W"])[0, 1]),
                    "corr_y_q": float(np.corrcoef(hu["Y"], hu["Q"])[0, 1])}},
        "stats": {
            "train": {"y_mean": float(tr["Y"].mean()),
                      "y_var": float(tr["Y"].var()),
                      "cum10_p50": float(np.median(tr["CUM"]))},
            "hub": {"y_mean": float(hu["Y"].mean()),
                    "y_var": float(hu["Y"].var()),
                    "cum10_p50": float(np.median(hu["CUM"]))}},
        "analytic_family_lolo": lolo,
        "analytic_fitted_on_train__hub_eval": full_models,
        "decoder_same_grid": {
            "ckpt": a.ckpt,
            "train_R2": r2(dec_tr, tr["Y"]),
            "hub_R2": r2(dec_hu, hu["Y"])},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)

    print(json.dumps({kk: out[kk] for kk in
                      ("corr", "analytic_family_lolo",
                       "analytic_fitted_on_train__hub_eval",
                       "decoder_same_grid")}, indent=1)[:2500])
    print("-> ", a.out)


if __name__ == "__main__":
    main()
