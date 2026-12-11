"""画第三章的基本图验证图 —— 仿真数据 vs Weidmann / SFPE 参考曲线。

这张图是第三章"仿真环境构建"的核心验证物:它把"我们的数据源符合客观规律"
从一句声称变成一张可核对的图。
"""
from __future__ import annotations

import argparse

import numpy as np

from station_rl.fundamental_diagram import (collect_samples, curve_peak,
                                            fundamental_diagram, sfpe_speed,
                                            verdict, weidmann_speed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, action="append",
                    help="可重复:多份数据叠在同一张图上")
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", default="runs/fd_validation.png")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    r = np.linspace(0.1, 5.2, 300)
    for ax, ylab in zip(axes, ("walking speed v (m/s)",
                               "specific flow q = rho*v (ped/(m s))")):
        ax.set_xlabel("density rho (ped/m^2)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=.3)
    axes[0].plot(r, weidmann_speed(r), "k-", lw=2, label="Weidmann 1993")
    axes[0].plot(r, sfpe_speed(r), "k--", lw=1.5, label="SFPE hydraulic")
    axes[1].plot(r, r * np.asarray(weidmann_speed(r)), "k-", lw=2, label="Weidmann 1993")
    axes[1].plot(r, r * np.asarray(sfpe_speed(r)), "k--", lw=1.5, label="SFPE hydraulic")
    axes[1].axhspan(1.2, 1.4, color="0.85", zorder=0, label="empirical q_max band")
    cols = ["tab:red", "tab:blue", "tab:green", "tab:orange"]
    for i, npz in enumerate(a.npz):
        lab = a.label[i] if i < len(a.label) else npz.split("/")[-2]
        s = collect_samples(npz, stride=a.stride)
        rows = fundamental_diagram(s)
        vd = verdict(rows)
        x = [q["rho"] for q in rows]
        axes[0].errorbar(x, [q["v"] for q in rows],
                         yerr=[q["v_std"] for q in rows], fmt="o-", color=cols[i % 4],
                         capsize=3, label="%s (dev %.0f%%)"
                         % (lab, 100 * vd["mean_abs_dev_vs_weidmann"]))
        axes[1].plot(x, [q["q"] for q in rows], "o-", color=cols[i % 4], label=lab)
    qw, rw = curve_peak(weidmann_speed)
    axes[1].plot([rw], [qw], "k*", ms=13, label="Weidmann peak %.2f@%.2f" % (qw, rw))
    for ax in axes:
        ax.legend(fontsize=7.5)
    axes[0].set_title("Fundamental diagram: speed-density")
    axes[1].set_title("Fundamental diagram: flow-density")
    fig.tight_layout()
    fig.savefig(a.out, dpi=160)
    print("写出", a.out)


if __name__ == "__main__":
    main()
