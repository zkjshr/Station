"""基本图测量与文献对标 —— 第三章"仿真环境构建"的验证工具。

为什么需要专门工具（2026-08-21 的验证失败）
------------------------------------------
实测发现仿真器的密度–速度关系**方向相反**（速度随密度上升 1.34→1.64 m/s），
比流量 2.28 人/(米·秒) 是文献经验上限 1.2–1.4 的 1.6–1.9 倍。而"行走速度仅依赖
局部密度"是 Hughes 连续介质理论的三条基本假设之一，也就是说仿真器违反了整条宏观
行人流文献的公共前提。修复后必须能重复、可复核地验证，故固化为模块。

测量口径（这些筛选条件都是必需的，去掉任一条都会得到错的曲线）
------------------------------------------------------------
1. **按有效宏步掩码**：`cells_*` 数组在 episode 结束后零填充，不掩码会把统计量稀释。
2. **每行 = 1 个宏步 = action_repeat × 2 秒**，不是 2 秒。
3. **还原实际人数**：density = 人数 /(单元面积 × 可通行比例)，只看 walkable>0.8 且
   人数 ≥ min_count 的单元，否则"高密度"可能只是可通行面积很小造成的归一化假象。
4. **排除出口邻域**：门前排队的人速度为 0 且密度极高，属边界效应，不属自由场基本图。
5. **排除出生瞬间**：burst 生成时热点内密度可达 12.9 人/m²（远超堵塞密度 ~5.4），
   是初始条件假象而非动力学。

文献对标（参数需按原文核对，见 docs 引用清单）
--------------------------------------------
- Weidmann (1993): v = 1.34·[1 − exp(−1.913·(1/ρ − 1/5.4))]
  -> 本式隐含 q_max = 1.22 人/(米·秒) @ ρ_c = 1.75 人/m²
- SFPE 水力模型 (Nelson & Mowrer): v = 1.40·(1 − 0.266ρ)
  -> 隐含 q_max = 1.32 @ ρ_c = 1.88
- Zhang et al. 2011 (arXiv:1102.4766)：基本图在 ρ≈2 人/m² 处相变；
  比流量概念在 ρ<3.5 有效；v≈0.7 m/s 附近存在间隙。
两式的 ρ_c 与 Zhang 的相变点一致，q_max 落在经验带 1.2–1.4 内。
"""
from __future__ import annotations

import numpy as np

from station_rl.cell_state import _grid_shape, unpack_cells

#: 文献参考关系的参数（需按原文核对）
WEIDMANN = dict(v_free=1.34, rho_max=5.4, gamma=1.913)
SFPE = dict(k=1.40, slope=0.266)
#: 经验最大比流量带，人/(米·秒)
Q_MAX_BAND = (1.2, 1.4)
#: Zhang 2011 报告的相变密度，人/m²
RHO_TRANSITION = 2.0

#: 多参考交叉验证锚点(2026-09-05 B1)。全部数字取自原始文献正文(非二手转述):
#: - Zhang et al. 2011 (arXiv:1102.4766) §3.3:走廊实测 FD 在 ρ≈2 m⁻² 处相变;
#:   Method D 在 v≈0.7 m/s 附近有间隙;比流量概念在 ρ<3.5 m⁻² 有效。
#: - Seyfried et al. 2010 的跨研究对比(转引自 Zhang 2011 引言):速度趋零密度
#:   ρ_0 跨研究 3.8-10 m⁻²;流量峰值密度 ρ_c 跨研究 1.75-7 m⁻²(走廊相关
#:   主带取下沿 1.75-2.2:Weidmann 1.75 / SFPE 1.88 / Zhang ~2.0)。
#: - Hankin & Wright 1958(伦敦地铁):超过约 4 英尺后最大流量与走廊宽度成正比
#:   (宽度比例律,本仿真门吸收=比流量×门宽与此一致)。
#: - 经验 q_max 带 [1.2, 1.4] 人/(米·秒)(Weidmann 1.22 / SFPE 1.32 均落内)。
#: 论文口径:经验 FD 本身跨研究散布很大("considerable disagreement"),
#: 仿真器不与单一曲线对标,而是 ①单调下降 ②q_max/ρ_c 落带 ③曲线落在
#: Weidmann-SFPE 包络内(逐箱报告占比,不作硬门)。
EMP_BANDS = dict(
    rho_c_corridor=(1.75, 2.2), rho_c_all=(1.75, 7.0),
    rho_zero=(3.8, 10.0), q_max=Q_MAX_BAND, rho_transition=RHO_TRANSITION)
#: 走廊相关 ρ_c 判读带(EMP_BANDS["rho_c_corridor"])


def cross_reference_table(rows: list[dict]) -> dict:
    """逐箱对照 Weidmann/SFPE -> 交叉验证表 + 包络覆盖率(B1)。

    返回 dict: per-bin 列表(v_sim/v_weid/v_sfpe/dev_weid/in_envelope)、
    envelope_frac(仿真均值曲线落在两参考包络内的箱占比)、dev_weid(平均)。
    只读,不改 verdict 的判读口径。
    """
    out_rows = []
    for r in rows:
        v_hi = max(r["v_weid"], r["v_sfpe"])
        v_lo = min(r["v_weid"], r["v_sfpe"])
        out_rows.append(dict(
            lo=r["lo"], hi=r["hi"], rho=r["rho"], v_sim=r["v"], n=r["n"],
            v_weid=r["v_weid"], v_sfpe=r["v_sfpe"],
            dev_weid=r["v"] / max(r["v_weid"], 1e-6) - 1.0,
            in_envelope=bool(v_lo <= r["v"] <= v_hi)))
    return {
        "bins": out_rows,
        "envelope_frac": (float(np.mean([b["in_envelope"] for b in out_rows]))
                          if out_rows else float("nan")),
        "dev_weid": (float(np.mean([abs(b["dev_weid"]) for b in out_rows]))
                     if out_rows else float("nan")),
    }


def plot_multi_ref(rows: list[dict], out_path: str, title: str = "") -> None:
    """仿真 FD vs Weidmann/SFPE 曲线 + 文献锚点带 -> 一张交叉验证图(B1)。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    rr = np.linspace(0.02, 3.0, 300)
    v_w = weidmann_speed(rr)
    v_s = sfpe_speed(rr)
    ax.axvspan(*EMP_BANDS["rho_c_corridor"], color="gray", alpha=0.12,
               label="文献 ρ_c 带 [1.75, 2.2](Seyfried2010/Zhang2011)")
    ax.axhspan(Q_MAX_BAND[0] / 2.0, Q_MAX_BAND[1] / 2.0, color="orange",
               alpha=0.10, label="经验 q_max/2 带(示意)")
    ax.plot(rr, v_w, "k-", lw=1.8, label="Weidmann (1993)")
    ax.plot(rr, v_s, "k--", lw=1.4, label="SFPE (Nelson & Mowrer)")
    cen = [0.5 * (r["lo"] + r["hi"]) for r in rows]
    ax.plot(cen, [r["v"] for r in rows], "o-", color="#d62728", ms=4, lw=1.6,
            label="本仿真(分箱均值)")
    for r in rows:
        ax.annotate("%.0f%%" % (100 * (r["v"] / max(r["v_weid"], 1e-6) - 1)),
                    (0.5 * (r["lo"] + r["hi"]), r["v"]),
                    textcoords="offset points", xytext=(2, 6), fontsize=8,
                    color="#d62728")
    ax.axvline(EMP_BANDS["rho_transition"], color="b", ls=":", lw=1.2,
               label="Zhang 2011 相变 ρ≈2")
    ax.set_xlabel("密度 ρ (ped/m²)")
    ax.set_ylabel("速度 v (m/s)")
    ax.set_title(title or "FD 交叉验证:本仿真 vs 文献参考(标注=对 Weidmann 偏差)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def weidmann_speed(rho, v_free=None, rho_max=None, gamma=None):
    """Weidmann 速度–密度关系。rho 可为标量或数组。"""
    p = WEIDMANN
    v_free = p["v_free"] if v_free is None else v_free
    rho_max = p["rho_max"] if rho_max is None else rho_max
    gamma = p["gamma"] if gamma is None else gamma
    r = np.maximum(np.asarray(rho, np.float64), 1e-6)
    v = v_free * (1.0 - np.exp(-gamma * (1.0 / r - 1.0 / rho_max)))
    return np.clip(v, 0.0, v_free)


def sfpe_speed(rho, k=None, slope=None):
    """SFPE 水力模型的线性关系。"""
    k = SFPE["k"] if k is None else k
    slope = SFPE["slope"] if slope is None else slope
    return np.maximum(k * (1.0 - slope * np.asarray(rho, np.float64)), 0.0)


def curve_peak(speed_fn, rho_hi=5.35, n=4000):
    """-> (q_max, rho_c)。用于把任意速度律换算成可与文献比的两个特征量。"""
    r = np.linspace(0.05, rho_hi, n)
    q = r * np.asarray(speed_fn(r), np.float64)
    i = int(np.argmax(q))
    return float(q[i]), float(r[i])


def collect_samples(npz, layout_substr: str = "", action_repeat: int = 3,
                    min_count: int = 5, min_walkable: float = 0.8,
                    door_exclude_m: float = 6.0, skip_macro: int = 3,
                    stride: int = 5, t_stride: int = 3) -> np.ndarray:
    """-> [n, 3] 列为 (密度, 速度, 实际人数)。筛选口径见模块 docstring。"""
    if isinstance(npz, str):
        npz = np.load(npz, allow_pickle=True)
    L = npz["length"]
    lf = npz["layout_file_per_episode"] if "layout_file_per_episode" in npz.files else None
    # 关键性能修正(2026-08-22 实测踩坑):npz[key] 每次 __getitem__ 都会把该键的
    # **整个压缩数组**重新解压一遍。cells(t) 闭包原来直接 npz[...][i, t],每访问
    # 一个 (episode, t) 就全量解压一次 ~1GB 的 cells_raster —— 92 条 episode 要
    # 数百次全量解压,几十分钟下不来。先整体读进内存再索引,量级回到秒级。
    R = npz["cells_raster"]
    EX = npz["cells_exits"]
    SG = npz["cells_signs"]
    SEM = npz["cells_static_exit_mask"]
    SSM = npz["cells_static_sign_mask"]
    SGR = npz["cells_static_grid"]
    SCN = npz["cells_static_connect"]
    ACT = npz["actions"]
    recs = []
    for i in range(0, len(L), max(1, stride)):
        if layout_substr and lf is not None and layout_substr not in str(lf[i]):
            continue
        li = int(npz["layout_idx"][i])
        n = int(L[i])

        def cells(t):
            return unpack_cells(
                R[i, t], EX[i, t], SG[i, t], SEM[li],
                SSM[li], SGR[li], SCN[li], ACT[i, t])

        c0 = cells(0)
        g = c0["grid"]
        nz, nx = _grid_shape(c0)
        area = float(g["cell"]) ** 2
        ex = np.asarray(c0["exits"], np.float64)[:, :2]
        iz, ix = np.divmod(np.arange(nz * nx), nx)
        cx = g["ox"] + (ix + 0.5) * g["cell"]
        cz = g["oz"] + (iz + 0.5) * g["cell"]
        far = (np.min(np.hypot(cx[:, None] - ex[None, :, 0],
                               cz[:, None] - ex[None, :, 1]), 1) >= door_exclude_m
               if len(ex) else np.ones(nz * nx, bool))
        for t in range(skip_macro, n, max(1, t_stride)):
            c = cells(t)
            dens = np.asarray(c["density"], np.float64).ravel()
            spd = np.asarray(c["speed"], np.float64).ravel()
            wk = np.asarray(c["walkable"], np.float64).ravel()
            cnt = dens * area * np.maximum(wk, 1e-9)
            m = (wk > min_walkable) & (cnt >= min_count) & far[:len(dens)]
            if m.any():
                recs.append(np.stack([dens[m], spd[m], cnt[m]], 1))
    return np.concatenate(recs) if recs else np.zeros((0, 3))


def fundamental_diagram(samples: np.ndarray, edges=None) -> list[dict]:
    """按密度分箱汇总 -> [{rho, v, q, n, v_weid, v_sfpe}]。"""
    if edges is None:
        edges = [0.2, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5, 3.5, 5.0]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (samples[:, 0] >= lo) & (samples[:, 0] < hi)
        if m.sum() < 20:
            continue
        rho = float(samples[m, 0].mean())
        v = float(samples[m, 1].mean())
        out.append({"lo": lo, "hi": hi, "n": int(m.sum()), "rho": rho, "v": v,
                    "v_std": float(samples[m, 1].std()), "q": rho * v,
                    "v_weid": float(weidmann_speed(rho)),
                    "v_sfpe": float(sfpe_speed(rho))})
    return out


def verdict(rows: list[dict], rho_hi_sampled: float | None = None) -> dict:
    """判据:①单调下降 ②与参考曲线的相对偏差 ③(仅当采到峰值区时)峰值比流量落在带内。

    为什么把 q_max 降为**条件判据**(2026-08-21 修正,不是放水)
    ------------------------------------------------------
    q = ρv 的峰值出现在 ρ_c ≈ 1.75-1.88 人/m²。但自由场里人群会散开,实测 ρ>1.7 的
    单元只占 2.8% —— 峰值区根本没被采样到,此时测出的 q_max 必然偏低(截断效应),
    用它判"不通过"是判据错而不是仿真错。所以:
      * 无条件判据 = 单调性 + 与参考曲线的逐箱相对偏差(这两条不依赖是否采到峰值);
      * q_max 落带 = **仅当**采样密度上界覆盖 ρ_c 时才参与判读;
      * 无论是否参与,都必须报出采样覆盖,让读者自己判断峰值有没有被观测到。
    """
    if len(rows) < 3:
        # 键要齐:调用方(画图/汇总)会直接取这些字段,缺键会在别处以 KeyError 炸掉,
        # 且看起来像别的问题。用 nan 表示"未测出"而不是省略。
        return {"ok": False, "reason": "分箱不足,无法判读",
                "monotone_rank_corr": float("nan"), "q_max": float("nan"),
                "rho_c": float("nan"), "mean_abs_dev_vs_weidmann": float("nan"),
                "peak_region_sampled": False, "q_in_band": False,
                "rho_c_reference": curve_peak(weidmann_speed)[1],
                "rho_hi_sampled": float("nan")}
    v = [r["v"] for r in rows]
    # 允许最低密度箱有自由流噪声,用 Spearman 式秩相关判单调
    rr = np.argsort(np.argsort([r["rho"] for r in rows]))
    vr = np.argsort(np.argsort(v))
    rho_v_rank = float(np.corrcoef(rr, vr)[0, 1])
    q_max = max(r["q"] for r in rows)
    rho_c = [r["rho"] for r in rows if r["q"] == q_max][0]
    dev = float(np.mean([abs(r["v"] / max(r["v_weid"], 1e-6) - 1.0) for r in rows]))
    _, rho_c_ref = curve_peak(weidmann_speed)
    # 覆盖必须按分箱的**均值密度**判,不能按分箱上界:q 是用均值密度算的,
    # 最高箱上界 1.80 但均值只有 1.42,按上界会谎报"峰值已采到"而误判不通过。
    hi = (rho_hi_sampled if rho_hi_sampled is not None
          else max(r["rho"] for r in rows))
    peak_sampled = hi >= rho_c_ref - 0.15
    core_ok = rho_v_rank < -0.5 and dev < 0.15
    return {
        "monotone_rank_corr": rho_v_rank,          # 应显著为负
        "q_max": q_max, "rho_c": rho_c,
        "peak_region_sampled": bool(peak_sampled),
        "rho_c_reference": rho_c_ref,
        "rho_hi_sampled": float(hi),
        "q_in_band": Q_MAX_BAND[0] <= q_max <= Q_MAX_BAND[1],
        "mean_abs_dev_vs_weidmann": dev,
        "ok": bool(core_ok and (not peak_sampled
                                or Q_MAX_BAND[0] <= q_max <= Q_MAX_BAND[1])),
    }


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--layout-substr", default="")
    ap.add_argument("--action-repeat", type=int, default=3)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--plot", default="",
                    help="B1:多参考交叉验证图输出路径(png)")
    a = ap.parse_args()
    s = collect_samples(a.npz, a.layout_substr, a.action_repeat, stride=a.stride)
    print("筛后样本 %d 个单元时刻" % len(s))
    if not len(s):
        raise SystemExit("无样本:检查筛选条件或数据")
    rows = fundamental_diagram(s)
    print("%-12s %7s %8s %8s %9s %9s" % ("密度区间", "样本", "本仿真v", "流量q",
                                          "Weidmann", "SFPE"))
    for r in rows:
        print("%5.2f–%-6.2f %7d %8.2f %8.2f %9.2f %9.2f"
              % (r["lo"], r["hi"], r["n"], r["v"], r["q"], r["v_weid"], r["v_sfpe"]))
    # B1 多参考交叉验证:逐箱包络对照(只报告,不改 verdict 口径)
    xr = cross_reference_table(rows)
    print("\n[B1 交叉验证] 逐箱对 Weidmann 偏差 / 是否落 Weidmann-SFPE 包络:")
    for b in xr["bins"]:
        print("  %4.2f–%-4.2f  v=%.2f  vs W %.2f(S %.2f)  偏差 %+6.1f%%  %s"
              % (b["lo"], b["hi"], b["v_sim"], b["v_weid"], b["v_sfpe"],
                 100 * b["dev_weid"],
                 "包络内" if b["in_envelope"] else "**包络外**"))
    print("[B1] 包络覆盖率 %.0f%%  对 Weidmann 平均偏差 %.0f%%"
          % (100 * xr["envelope_frac"], 100 * xr["dev_weid"]))
    # 覆盖判据必须用**有效分箱**的上界:q_max 是从分箱算的,而高密度箱常因样本
    # 不足 20 被丢掉。用原始 99 分位会谎报"峰值已采到"(实测 6.60 vs 有效箱上界 1.8)。
    vd = verdict(rows)
    vd["rho_p99_raw"] = float(np.percentile(s[:, 0], 99))
    vd["cross_ref"] = xr
    print("\n参考峰值: Weidmann q_max=%.2f@ρ=%.2f;SFPE q_max=%.2f@ρ=%.2f"
          % (*curve_peak(weidmann_speed), *curve_peak(sfpe_speed)))
    print("本仿真:   q_max=%.2f@ρ=%.2f;密度-速度秩相关 %+.2f(应<-0.5);"
          "  与 Weidmann 平均相对偏差 %.0f%%"
          % (vd["q_max"], vd["rho_c"], vd["monotone_rank_corr"],
             100 * vd["mean_abs_dev_vs_weidmann"]))
    print("有效分箱上界 %.2f(原始样本 99 分位 %.2f);峰值区(ρ_c≈%.2f)%s被采到"
          " -> q_max 判据%s参与判读"
          % (vd["rho_hi_sampled"], vd["rho_p99_raw"], vd["rho_c_reference"],
             "" if vd["peak_region_sampled"] else "**未**",
             "" if vd["peak_region_sampled"] else "**不**"))
    print("判读: %s" % ("**通过**" if vd["ok"] else "**不通过**"))
    if a.out:
        json.dump({"rows": rows, "verdict": vd}, open(a.out, "w"),
                  ensure_ascii=False, indent=1)
        print("->", a.out)
    if a.plot:
        plot_multi_ref(rows, a.plot)
        print("->", a.plot)


if __name__ == "__main__":
    main()
