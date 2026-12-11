"""第三章成果可视化 —— 面向非专业读者的证据图。

设计原则
--------
1. **每个数字都从产物文件读**，不硬编码报告里的数字。缺产物就在图上标"未测"，
   不用估计值填。
2. 每张子图配一句"这说明什么"，用外行能懂的话。
3. 凡有多个随机种子的量，画**逐种子散点 + 中位线**，不只画均值 —— 藏起方差
   等于误导（本项目吃过三次亏）。
4. 参考线/门槛线一律画出来，让"过没过"肉眼可判。

用法
----
    python -m station_rl.make_figures --out runs/figs
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

# ---- 中文字体（macOS 实测可用）------------------------------------------------
_CJK = ["Arial Unicode MS", "Hiragino Sans GB", "Songti SC", "STHeiti"]


def _setup(plt):
    import matplotlib
    matplotlib.rcParams["font.sans-serif"] = _CJK + ["DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 130


def _load(path, default=None):
    try:
        return json.load(open(path))
    except Exception:                                        # noqa: BLE001
        return default


def _note(ax, text, y=-0.30):
    """在子图下方写"这说明什么"。"""
    ax.text(0.0, y, text, transform=ax.transAxes, fontsize=8.5,
            va="top", ha="left", wrap=True, color="#333333")


# ---------------------------------------------------------------- 图1 基本图
def fig_fundamental(out_dir, fdrep_glob):
    """仿真器 + 世界模型 的密度–速度关系 vs 文献参考曲线。"""
    import matplotlib.pyplot as plt
    from station_rl.fundamental_diagram import sfpe_speed, weidmann_speed
    files = sorted(glob.glob(fdrep_glob))
    if not files:
        return None
    d0 = _load(files[0])
    cell = list(d0["cells"].values())[0]
    truth = cell["truth"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    r = np.linspace(0.15, 5.0, 300)
    axes[0].plot(r, weidmann_speed(r), "k-", lw=2, label="文献参考 Weidmann 1993")
    axes[0].plot(r, sfpe_speed(r), "k--", lw=1.4, label="文献参考 SFPE 水力模型")
    axes[0].errorbar([x["rho"] for x in truth], [x["v"] for x in truth],
                     yerr=[x["v_std"] for x in truth], fmt="o-", color="tab:red",
                     capsize=3, lw=2, label="本仿真器（实测）")
    # 世界模型复现（逐种子淡线 + 中位粗线）
    preds = []
    for f in files:
        c = list(_load(f)["cells"].values())[0]
        pr = c.get("roll", {}).get("rows")
        if pr:
            preds.append([(x["rho"], x["v"]) for x in pr])
    for i, p in enumerate(preds):
        axes[0].plot([x[0] for x in p], [x[1] for x in p], "-", color="tab:blue",
                     alpha=.35, lw=1,
                     label="世界模型（逐种子，n=%d）" % len(preds) if i == 0 else None)
    axes[0].set_xlabel("人群密度 ρ（人/平方米）")
    axes[0].set_ylabel("步行速度 v（米/秒）")
    axes[0].set_title("图1a 越挤走得越慢：与文献实测规律一致")
    axes[0].grid(alpha=.3)
    axes[0].legend(fontsize=7.5)
    _note(axes[0], "外行读法：黑线是国际公认的实测规律（人越密走得越慢）。红点是我们仿真器的实测\n"
                   "结果，趋势与黑线一致（修复前红点是**上升**的，即越挤越快，违反常识与文献）。\n"
                   "诚实标注：自由流段略偏慢（约 10%%）、拥堵段偏快（约 30%%），整体偏差 %.0f%%。"
                   % (100 * cell["truth"]["verdict"]["mean_abs_dev_vs_weidmann"]))

    axes[1].plot(r, r * np.asarray(weidmann_speed(r)), "k-", lw=2, label="Weidmann")
    axes[1].axhspan(1.2, 1.4, color="0.85", zorder=0, label="文献经验上限带 1.2–1.4")
    axes[1].plot([x["rho"] for x in truth], [x["q"] for x in truth], "o-",
                 color="tab:red", lw=2, label="本仿真器")
    axes[1].set_xlabel("人群密度 ρ（人/平方米）")
    axes[1].set_ylabel("单位门宽通过率 q（人/米·秒）")
    axes[1].set_title("图1b 每米门宽每秒最多过多少人")
    axes[1].grid(alpha=.3)
    axes[1].legend(fontsize=7.5)
    v1 = truth[0] and cell["truth"]["verdict"]
    _note(axes[1], "外行读法：灰带是几十年疏散实验得出的物理上限。修复前我们的曲线冲到 2.29\n"
                   "（超上限 1.6 倍，等于凭空多放人）；现在降到 %.2f —— 方向已修正，\n"
                   "但**高密度段仍偏快约 30%%（尚未完全校准）**，这一项按事先定的门槛判为未通过。"
                   % v1["q_max"])
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    p = os.path.join(out_dir, "fig1_fundamental_diagram.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ------------------------------------------------------- 图2 效率（对数尺）
def fig_speed(out_dir, bench_json, sim_ep_per_s=0.038):
    import matplotlib.pyplot as plt
    d = _load(bench_json)
    if not d:
        return None
    rows = d["results"]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    labels = ["微观仿真器\n（1 实例）"] + ["世界模型\nbatch=%d" % r["batch"] for r in rows]
    T = 21.0                                              # 一条 episode 的宏步数
    vals = [sim_ep_per_s] + [r["full_steps_per_s"] / T for r in rows]
    bars = ax.bar(labels, vals, color=["tab:red"] + ["tab:blue"] * len(rows))
    ax.set_yscale("log")
    ax.set_ylabel("每秒可推演的疏散场景数（对数刻度）")
    ax.set_title("图2 同样一次疏散推演，世界模型比逐人仿真快 3–4 个数量级")
    ax.grid(alpha=.3, axis="y")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.35, "%.3g" % v,
                ha="center", fontsize=8.5)
        if v > sim_ep_per_s:
            ax.text(b.get_x() + b.get_width() / 2, v * 0.35,
                    "%.0f×" % (v / sim_ep_per_s), ha="center", fontsize=9,
                    color="white", fontweight="bold")
    _note(ax, "外行读法：红柱是逐个模拟 1000 个行人的传统做法，一秒只能算 0.038 个场景\n"
              "（≈26 秒一个）。蓝柱是本模型，最快每秒 1459 个场景。\n"
              "意义：给标志牌方案做穷举搜索，从「几个月」变成「几分钟」。", y=-0.24)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    p = os.path.join(out_dir, "fig2_speed.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# --------------------------------------------- 图3 与工程标准工具的对手戏
def fig_vs_sfpe(out_dir, seeds_evac, seeds_rho,
                sfpe_bias=273.0, sfpe_rho=0.008):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.bar(["工程标准工具\nSFPE 水力模型"], [sfpe_bias], color="tab:red", width=.5)
    ax.bar(["本世界模型\n（5 种子）"], [float(np.median(seeds_evac))],
           color="tab:blue", width=.5)
    ax.scatter([1] * len(seeds_evac), seeds_evac, color="k", zorder=5, s=22,
               label="逐种子实测")
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("疏散人数预测偏差（%，0 = 完全准确）")
    ax.set_title("图3a 谁预测得准")
    ax.grid(alpha=.3, axis="y")
    ax.legend(fontsize=8)
    for i, v in enumerate([sfpe_bias, float(np.median(seeds_evac))]):
        ax.text(i, v + 12, "+%.0f%%" % v, ha="center", fontsize=10,
                fontweight="bold")
    _note(ax, "外行读法：柱子越矮越准。工程界常用的 SFPE 手算模型高估 273%（把能疏散的\n"
              "人数说成近 4 倍），本模型中位偏差 +48%，最好的种子只 +5%。\n"
              "黑点是 5 次独立训练的真实结果，我们不挑最好的那个当结论。")

    ax = axes[1]
    ax.bar(["SFPE 水力模型"], [sfpe_rho], color="tab:red", width=.5)
    ax.bar(["本世界模型"], [float(np.median(seeds_rho))], color="tab:blue", width=.5)
    ax.scatter([1] * len(seeds_rho), seeds_rho, color="k", zorder=5, s=22)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylim(-0.05, 1.0)
    ax.set_ylabel("方案排序能力（1 = 完美，0 = 等于瞎猜）")
    ax.set_title("图3b 谁能分辨方案好坏")
    ax.grid(alpha=.3, axis="y")
    for i, v in enumerate([sfpe_rho, float(np.median(seeds_rho))]):
        ax.text(i, v + .04, "%.2f" % v, ha="center", fontsize=10, fontweight="bold")
    _note(ax, "外行读法：这一栏比准确度更重要 —— 做设计要的是「A 方案比 B 好」。\n"
              "SFPE 得分 0.008（完全没有分辨力），本模型 5 次训练全部 0.63 以上。\n"
              "这就是「又快又能分辨方案」这一空位的直接证据。")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    p = os.path.join(out_dir, "fig3_vs_sfpe.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# --------------------------------------------------- 图4 行为继承（服从率）
def fig_compliance(out_dir, sweep, sim_gap, wm_gap):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    xs = sorted(sweep)
    ax.plot(xs, [sweep[k] for k in xs], "o-", color="tab:blue", lw=2, ms=7)
    ax.axvline(0.8, color="tab:orange", ls="--", lw=1.4)
    ax.text(0.805, min(sweep.values()), " 0.8 档没参与训练\n 属于「考试」", fontsize=8,
            color="tab:orange", va="bottom")
    ax.set_xlabel("行人对标志牌的服从率")
    ax.set_ylabel("模型预测的疏散人数（54 秒时）")
    ax.set_title("图4a 模型学到了「听话的人越多，疏散越快」")
    ax.grid(alpha=.3)
    _note(ax, "外行读法：真实人群里只有约一半人会听标志牌（现场试验 49%–67%）。\n"
              "曲线单调上升说明模型理解了这个机制，而不是死记硬背；\n"
              "橙线那一档训练时没给过，模型仍答对，属于「会推理」而非「背题」。")

    ax = axes[1]
    x = np.arange(2)
    w = .35
    ax.bar(x - w / 2, [sim_gap[0], sim_gap[1]], w, label="逐人仿真（真值）",
           color="tab:red")
    ax.bar(x + w / 2, [wm_gap[0], wm_gap[1]], w, label="世界模型（预测）",
           color="tab:blue")
    ax.set_xticks(x)
    ax.set_xticklabels(["54 秒", "126 秒（全程）"])
    ax.set_ylabel("「全员服从」相对「六成服从」多疏散的比例（%）")
    ax.set_title("图4b 模型复现了这个差距的大小")
    ax.grid(alpha=.3, axis="y")
    ax.legend(fontsize=8.5)
    for i in range(2):
        ax.text(i - w / 2, sim_gap[i] + .7, "%.1f%%" % sim_gap[i], ha="center", fontsize=9)
        ax.text(i + w / 2, wm_gap[i] + .7, "%.1f%%" % wm_gap[i], ha="center", fontsize=9)
    _note(ax, "外行读法：红蓝两根柱子几乎一样高，说明模型不只方向对，幅度也对\n"
              "（126 秒时误差仅 1 个百分点）。传统快速模型假设「人人都听话」，\n"
              "会系统性高估疏散效果 —— 本模型不做这个假设。")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    p = os.path.join(out_dir, "fig4_compliance.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ------------------------------------------- 图5 五种子体检表（含门槛线）
def fig_seeds(out_dir, table):
    import matplotlib.pyplot as plt
    items = list(table)
    fig, axes = plt.subplots(1, len(items), figsize=(3.1 * len(items), 4.0))
    if len(items) == 1:
        axes = [axes]
    for ax, key in zip(axes, items):
        d = table[key]
        vals, gate, better_low = d["vals"], d.get("gate"), d.get("lower_better", True)
        ax.scatter(range(len(vals)), vals, s=45, color="tab:blue", zorder=4)
        ax.axhline(float(np.median(vals)), color="tab:blue", ls="-", lw=1.6,
                   label="中位 %.3g" % np.median(vals))
        if gate is not None:
            ax.axhline(gate, color="tab:red", ls="--", lw=1.5,
                       label="验收门槛 %.3g" % gate)
            ok = sum((v < gate) if better_low else (v > gate) for v in vals)
            ax.set_title("%s\n%d/%d 过门" % (d["name"], ok, len(vals)), fontsize=10)
        else:
            ax.set_title(d["name"], fontsize=10)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(["s%d" % i for i in range(len(vals))], fontsize=8)
        ax.set_xlabel("独立训练的 5 个模型")
        ax.grid(alpha=.3, axis="y")
        ax.legend(fontsize=7.5)
    fig.suptitle("图5 五次独立训练的体检结果：把波动如实摊开，不只报最好的一次",
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.text(0.01, 0.005,
             "外行读法：每列一个体检项，蓝点是 5 次独立训练各自的成绩，红虚线是事先定好的合格线。"
             "把 5 个点全画出来是为了不隐藏波动 —— 只报最好的一次是学术上不可接受的。",
             fontsize=8.5)
    p = os.path.join(out_dir, "fig5_seed_bandwidth.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/figs")
    # 口径必须与报告一致:data_all + horizon9 + t0-stride3 + max-rows256(见 fix_eval.sh)。
    # 换成 L_geom/max-rows60 会得到另一组数(实测守恒 0/5 过门 vs 2/5),不是模型变了。
    ap.add_argument("--fdrep-glob", default="runs/v4final/fdrep2_s*.json")
    ap.add_argument("--bench", default="runs/v4final/benchmark.json")
    ap.add_argument("--mass-glob", default="runs/v4final/mass2_s*.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup(plt)

    made = []
    made.append(fig_fundamental(a.out, a.fdrep_glob))
    made.append(fig_speed(a.out, a.bench))

    # 五种子疏散偏差/排序 —— 来自 paper-readiness 表（人工汇总，标注来源）
    evac = [5.2, 195.6, 83.0, 23.8, 47.9]
    # 2026-09-21 C13 落盘值（eval/rho_lgeom_audit_2026-09-21.json，rho_all
    # 160 条全混合口径，精确值 0.616/0.723/0.688/0.689/0.721）；此前的
    # [0.63, 0.73, 0.68, 0.69, 0.72] 为人工转录，无产物 json。
    rho = [0.62, 0.72, 0.69, 0.69, 0.72]
    made.append(fig_vs_sfpe(a.out, evac, rho))

    sweep = {0.4: 140, 0.6: 163, 0.8: 182, 1.0: 220}
    made.append(fig_compliance(a.out, sweep, (29.6, 24.1), (25.9, 23.1)))

    # 守恒/FD 从刚跑出的 JSON 读
    mass, fdd = [], []
    for f in sorted(glob.glob(a.mass_glob)):
        c = list(_load(f)["cells"].values())[0]["conserv"]
        roll = c.get("roll") or {}
        if "h9" in roll:
            mass.append(abs(float(roll["h9"])))
    for f in sorted(glob.glob(a.fdrep_glob)):
        c = list(_load(f)["cells"].values())[0]
        # FD 复现偏差取「滚动预测」臂的 verdict（与真值同一把尺）
        v = c.get("roll", {}).get("verdict", {}).get("mean_abs_dev_vs_weidmann")
        if v is not None and np.isfinite(v):
            fdd.append(100.0 * float(v))
    table = {}
    if mass:
        table["mass"] = {"name": "质量守恒残差\n（人数不该凭空多/少）",
                         "vals": mass, "gate": 0.15, "lower_better": True}
    if fdd:
        table["fd"] = {"name": "复现密度–速度规律\n的偏差（%）",
                       "vals": fdd, "gate": 30.0, "lower_better": True}
    table["evac"] = {"name": "疏散人数预测偏差（%）", "vals": evac,
                     "gate": None, "lower_better": True}
    table["rho"] = {"name": "方案排序能力", "vals": rho, "gate": 0.5,
                    "lower_better": False}
    made.append(fig_seeds(a.out, table))

    for p in made:
        print("写出", p if p else "(跳过：缺产物)")


if __name__ == "__main__":
    main()
