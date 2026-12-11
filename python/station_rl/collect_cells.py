"""场景通用世界模型的数据采集入口(设计文档 §9.1/§9.5)。

与旧的临时脚本相比,这里把三件"设计参数"写死成默认值,而不是每次调用现敲:

- `action_repeat=3` —— 宏步 = 3 × 2 sim-s = 6 s,20 宏步/episode(§9.1)。
- 策略臂三分:训练集 / 留出策略(测试 P) / 仅评测(§9.5)。
- `dispatch` 只出现在"仅评测"一栏,**永不进训练集**:它的动作不经牌通道,落盘
  的是"全部牌→出口 0"这个假标签(§9.4)。
- F6:留出集是**二维**的(策略 × 布局)。四格 train / P / L / LP 各出一份 npz,
  布局划分由 `split_manifest.json` 固定,逐 episode 盖上格名与臂名。

用法(四格,同一个 --out 共享一份 manifest):
    for c in train P L LP; do
      python -m station_rl.collect_cells --out runs/wm_grid --cell $c \\
        --base-layout ../stages/station/station_layout_hotspot_wide.json \\
        --episodes-per 3 --n-instances 4
    done
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from station_rl.collect_data import collect
from station_rl.layout_encoder import load_layout
from station_rl.policy_zoo import concentration_arms
from station_rl.train_cell_wm import MACRO_ACTION_REPEAT

#: §9.5 训练集臂:集中度轴铺满(conc@m 的 m 取奇偶混合,留出 2/6 做内插测试)。
TRAIN_ARMS = ("random", "probe", "rule", "static_nearest",
              "conc@1", "conc@3", "conc@4", "conc@5", "conc@7", "conc@8",
              # A2(2026-08-20):按步行时间尺度切换。`random` 每 6 s 就换,效果互相
              # 抵消无法归因;人走到备选门要 43–62 s = 7–10 宏步,所以要 24/48 s。
              "switch@4", "switch@8")
#: 留出策略(测试 P):集中度轴上的内插点 + 一个几何感知臂。
HELDOUT_ARMS = ("conc@2", "conc@6", "oracle_detour")
#: 仅评测:机制与"动作即图边"不一致(dispatch)或属于第四章(mappo)。
EVAL_ONLY_ARMS = ("dispatch",)

SPLITS = {"train": TRAIN_ARMS, "heldout_policy": HELDOUT_ARMS,
          "eval_only": EVAL_ONLY_ARMS}

#: §5.3 留出网格。格名 -> (策略臂, 布局侧)。
#:
#:                    见过的策略          未见过的策略
#:   见过的布局      │ train            │ P（策略外推）→ 第四章
#:   没见过的几何    │ L_geom           │ LP（双外推）
#:   没见过的出口数  │ L_scale          │ LP
#:
#: 为什么 L 要拆成两格(2026-08-15 归因实验,§9.12):原来 L = 整组 3 出口布局,
#: 于是"几何变了"与"出口数变了"绑死,回报量级落差也跟着来 —— 实测 L 相对误差
#: 1.13,去偏后 0.91,大头是"从没见过这个效率量级"。拆开之后 L_geom 只变形状
#: (出口数与训练集相同)、L_scale 只变规模,两者才能分别归因。
#:
#: `eval_only` 不属于这个网格:dispatch 的动作不经牌通道,落盘的是假标签
#: (§9.4),它只作评测基线。
#:
#: `heldout_sign`(2026-08-22, ch3 P1):牌数轴留出格 —— 训练侧只放 6–10 牌,
#: 本格放 11–12 牌、出口数与 seen 相同。只检验"换牌数(=智能体数)还准吗",
#: 对标 Graph Dreamer 声称的可变执行器数量。与其他 heldout 格一样拒绝 --layouts,
#: 必须走 manifest,保证训练侧确实没见过这些布局。
CELLS = {
    "train": (TRAIN_ARMS, "seen"),
    "P": (HELDOUT_ARMS, "seen"),
    "L_geom": (TRAIN_ARMS, "heldout_geom"),
    "L_scale": (TRAIN_ARMS, "heldout_scale"),
    "heldout_sign": (TRAIN_ARMS, "heldout_sign"),
    "LP": (HELDOUT_ARMS, "heldout_all"),
    "eval_only": (EVAL_ONLY_ARMS, "seen"),
}

#: 布局侧名 -> manifest 里的键。
LAYOUT_SIDES = {"seen": "seen", "heldout_geom": "heldout_geom",
                "heldout_scale": "heldout_scale",
                "heldout_sign": "heldout_sign",
                "heldout_all": ("heldout_geom", "heldout_scale")}

MANIFEST = "split_manifest.json"


def plan_layout_split(base_layout, out_dir, n_variants, k_geom, seed,
                      k_scale=5):
    """划分布局轴 -> (manifest dict, 路径)。三组**互斥**:

    - `seen`:基准布局 + 大部分变体。基准永远在这一侧(唯一有既往实测的布局)。
    - `heldout_geom`:出口数与 seen 相同、几何(障碍物/切角/尺寸/宽度)没见过。
      → 只检验"换形状还准吗"。
    - `heldout_scale`:**整组**出口数不在 seen 里出现。→ 只检验"换规模还准吗"(G4)。

    为什么必须落盘 manifest:布局是 launch 期注入的,每个格是一次独立进程。两次
    各自 `default_rng(seed)` 看似同解,但只要变体数、k、甚至 layout_gen 的采样
    顺序动过一行,两个进程就得到不同划分,而"训练集与留出集共用同一个变体文件"
    这种污染在指标上完全看不出来 —— M5c 那个"GNN 对拓扑不敏感"就是这个形状。

    为什么 seen 要尽量多:实测 6 个训练布局时,把 episode 数翻 4 倍对布局外推几乎
    没有改善(去偏误差 0.95 → 0.91),因为 (布局 -> 疏散效率量级) 这个映射只有 6 个
    样本。吃紧的是**布局数**,不是每个布局的 episode 数(§9.12)。
    """
    from station_rl import layout_gen as lg
    os.makedirs(out_dir, exist_ok=True)
    mpath = os.path.join(out_dir, MANIFEST)
    key = {"base": os.path.abspath(base_layout), "n_variants": int(n_variants),
           "k_geom": int(k_geom), "k_scale": int(k_scale), "seed": int(seed),
           "version": 2}
    if os.path.exists(mpath):
        man = json.load(open(mpath))
        if man.get("key") != key:
            raise SystemExit(
                f"{mpath} 已存在但参数不同:\n  已有 {man.get('key')}\n  本次 {key}\n"
                f"同一个 out 目录下混用两种划分会让训练集与留出集共用布局。"
                f"换 --out 目录,或删掉 manifest 重采全部格。")
        return man, mpath
    vdir = os.path.join(out_dir, "layouts")
    paths = [os.path.abspath(p) for p in
             lg.generate_variants(os.path.abspath(base_layout), int(n_variants),
                                  int(seed), vdir, structural=True)]
    base_ne = len(load_layout(base_layout)["exits"])
    # 先切"规模"轴:整组拿走一个出口数(不能是基准的)。
    rest, scale, disjoint, scale_counts = lg.split_heldout_whole_exit_groups(
        paths, k_heldout=1, exclude_count=base_ne)
    if not scale:
        raise SystemExit(f"没有出口数 != {base_ne} 的变体组,加大 --n-variants。")
    # 整组可能有十几个,全采一遍纯属浪费。抽 k_scale 个,**其余整个弃用**(既不进
    # seen 也不进留出集)—— 放回 seen 会让这个出口数两侧都有,规模外推就不成立了。
    scale_all = sorted(scale)
    scale = scale_all[:int(max(k_scale, 1))]
    unused = scale_all[len(scale):]
    if unused:
        print("· heldout_scale 整组 %d 个,取 %d 个;其余 %d 个**弃用**(放回 seen 会"
              "让该出口数两侧都有)" % (len(scale_all), len(scale), len(unused)))
    # 再从剩下的切"几何"轴:出口数与 seen 相同,只有形状没见过。
    rng = np.random.default_rng(int(seed) + 7717)
    order = list(np.asarray(sorted(rest))[rng.permutation(len(rest))])
    k_geom = int(min(max(k_geom, 1), max(len(rest) - 2, 1)))
    geom = sorted(str(p) for p in order[:k_geom])
    seen = [os.path.abspath(base_layout)] + sorted(str(p) for p in order[k_geom:])
    ne = lambda p: len(load_layout(p)["exits"])            # noqa: E731
    seen_counts = sorted({ne(p) for p in seen})
    man = {"key": key, "seen": seen, "heldout_geom": geom,
           "heldout_scale": list(scale),
           "base_exit_count": base_ne,
           "seen_exit_counts": seen_counts,
           "geom_exit_counts": sorted({ne(p) for p in geom}),
           "scale_exit_counts": scale_counts,
           "unused_same_scale": unused,
           "scale_counts_disjoint": disjoint,
           "exit_counts": {os.path.basename(p): ne(p)
                           for p in seen + geom + list(scale) + unused}}
    if not set(man["geom_exit_counts"]) <= set(seen_counts):
        raise SystemExit("heldout_geom 的出口数不在 seen 里 —— 那就变成规模外推了,"
                         "两个轴又混在一起。")
    if not disjoint:
        print("⚠ heldout_scale 的出口数在 seen 里也出现(%s):G4 规模无关性不能用"
              "这份划分论证,加大 --n-variants。" % (scale_counts,))
    with open(mpath, "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    return man, mpath


def check_arm_coverage(layout_path, arms=TRAIN_ARMS):
    """训练集臂在集中度轴上是否真的铺满(§9.5)。返回每臂的 max_share。

    旧的四选一只有 0.29/0.32/0.50/1.00 四个点,中间整段空白;这个函数让"铺满"
    成为可检查的事实而不是声称。
    """
    import numpy as np

    from station_rl.policy_zoo import action_concentration, make_policy
    layout = load_layout(layout_path)
    n_signs, n_exits = len(layout["signs"]), len(layout["exits"])
    out = {}
    for name in arms:
        try:
            pol = make_policy(name, obs_size=1024, n_agents=n_signs,
                              n_actions=n_exits, seed=0,
                              meta={"exit_queue_lo": 0}, layout_path=layout_path)
        except Exception as exc:                     # noqa: BLE001
            out[name] = f"ERR:{exc}"
            continue
        a, _, _ = pol.act(np.zeros(1024, np.float32))
        out[name] = round(action_concentration(a, n_exits), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--cell", default="train", choices=sorted(CELLS),
                   help="留出网格的格:train / P / L_geom / L_scale / LP / eval_only")
    ap.add_argument("--base-layout", default="",
                   help="布局轴的基准布局;给了它就自动生成变体并按 manifest 划分")
    ap.add_argument("--layouts", nargs="+", default=[],
                   help="手工指定布局(只允许 seen 侧的格:train / P / eval_only)")
    ap.add_argument("--n-variants", type=int, default=40)
    ap.add_argument("--k-scale", type=int, default=5,
                   help="heldout_scale 的布局数(整组里抽这么多,其余弃用)")
    ap.add_argument("--k-geom", type=int, default=5,
                   help="heldout_geom 的布局数(出口数与训练集相同、只有形状没见过)")
    ap.add_argument("--layout-seed", type=int, default=101)
    ap.add_argument("--episodes-per", type=int, default=3)
    ap.add_argument("--replicas", type=int, default=1,
                    help="每个 (布局,臂,e) 跑几个副本;副本只换环境种子(人群实现+"
                         "热点),策略种子不变 -> 开环臂动作序列逐位相同。"
                         "spec §13.5 第 2a 步:这是测量潜状态可得空间的前提")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-port", type=int, default=11600)
    ap.add_argument("--max-pedestrians", type=int, default=1000)
    ap.add_argument("--n-instances", type=int, default=1)
    ap.add_argument("--action-repeat", type=int, default=MACRO_ACTION_REPEAT)
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="wall-clock 压缩倍率(Godot Engine.time_scale);1=旧行为逐位不变")
    ap.add_argument("--max-episode-time", type=float, default=0.0,
                    help="物理秒预算覆盖(>0 启用 wall 压缩语义,如 360=6min 规范上限);0=平台缺省")
    ap.add_argument("--conc-arms", type=int, default=0,
                    help=">0 时把训练集臂换成 conc@1..conc@N 全扫(调试用)")
    ap.add_argument("--arms", default="",
                    help="逗号分隔,只采这些臂(探针用)。必须是本格臂集的**子集** ——"
                         "否则会把留出策略混进训练集。2a 副本探针只要开环臂")
    ap.add_argument("--scene-path", default="",
                    help="Godot scene path relative to project root. Empty = legacy station scene; use stages/bim/bim_hub.tscn for BIM cases.")
    ap.add_argument("--stress-arms", default="",
                    help="受控压力工况用:逗号分隔的**任意**臂名(可含 fixed@...)。"
                         "只在 --cell eval_only 下接受 —— 那一格本来就不进世界模型"
                         "训练/留出网格,所以放开不会污染策略外推那一格的语义。"
                         "不要用它绕过 --arms 的子集检查。**分号**分隔,"
                         "因为 fixed@ 的规格里可以带逗号(也可写成 fixed@n+n+2)")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印格/臂/布局划分,不启动 Godot")
    a = ap.parse_args()

    arms, side = CELLS[a.cell]
    if a.stress_arms:
        if a.cell != "eval_only":
            raise SystemExit("--stress-arms 只允许 --cell eval_only"
                             "(否则会把没登记的臂混进世界模型的格里)")
        # 用分号分隔:臂名里可能含逗号(fixed@n,n,...),逗号分隔会把它切碎
        arms = tuple(s2.strip() for s2 in a.stress_arms.split(";") if s2.strip())
    if a.conc_arms:
        arms = concentration_arms(a.conc_arms)
    if a.arms:
        want = tuple(s.strip() for s in a.arms.split(",") if s.strip())
        bad = [w for w in want if w not in arms]
        if bad:
            # 子集检查不是形式主义:把 conc@2(留出策略)混进 train,策略外推那一格
            # 就失去意义,而指标上完全看不出来。
            raise SystemExit("--arms %s 不在 cell=%s 的臂集里(本格臂集 %s)"
                             % (bad, a.cell, list(arms)))
        arms = want
    layouts, mpath = resolve_layouts(a, side)
    print("cell=%s 策略侧=%s 布局侧=%s" % (a.cell, "heldout" if
          arms is HELDOUT_ARMS else "train/eval", side))
    print("arms=%s" % (list(arms),))
    print("layouts(%d):" % len(layouts),
          json.dumps([os.path.basename(p) for p in layouts], ensure_ascii=False))
    if mpath:
        print("manifest:", mpath)
    print("集中度覆盖:", json.dumps(check_arm_coverage(layouts[0], arms),
                                    ensure_ascii=False))
    print("宏步 = %d × 2 sim-s = %d s" % (a.action_repeat, a.action_repeat * 2))
    if a.replicas > 1:
        print("副本 = %d(每个 布局×臂×e 再跑 %d 次,只换环境种子)-> 共 %d episode"
              % (a.replicas, a.replicas,
                 len(layouts) * len(arms) * a.episodes_per * a.replicas))
    if a.dry_run:
        return
    os.makedirs(a.out, exist_ok=True)
    path = collect(os.path.join(a.out, "data_%s.npz" % a.cell), layouts,
                   a.episodes_per, a.seed, max_pedestrians=a.max_pedestrians,
                   base_port=a.base_port, policies=tuple(arms), T=200,
                   n_instances=a.n_instances, action_repeat=a.action_repeat,
                   record_cells=True, cell=a.cell, replicas=a.replicas,
                   scene_path=a.scene_path or None, time_scale=a.time_scale,
                   max_episode_time=a.max_episode_time)
    print("wrote", path)


def resolve_layouts(a, side):
    """-> (布局路径列表, manifest 路径或 "")。

    L / LP 两格拒绝 `--layouts`:手工传一串路径的话,"这些布局训练时没见过"这句
    话没有任何东西保证它 —— 而这正是第五章选址结论的全部依据。
    """
    if a.layouts and not a.base_layout:
        if side.startswith("heldout"):
            raise SystemExit(
                f"--cell {a.cell} 是布局外推格,必须用 --base-layout 走 manifest "
                f"划分;手工 --layouts 无法保证这些布局不在训练集里。")
        return [os.path.abspath(p) for p in a.layouts], ""
    if not a.base_layout:
        raise SystemExit("需要 --base-layout(推荐)或 --layouts")
    man, mpath = plan_layout_split(a.base_layout, a.out, a.n_variants,
                                   a.k_geom, a.layout_seed, k_scale=a.k_scale)
    keys = LAYOUT_SIDES[side]
    keys = (keys,) if isinstance(keys, str) else keys
    paths = [p for kk in keys for p in man[kk]]
    if not paths:
        raise SystemExit(f"布局侧 {side} 为空:检查 {mpath}")
    return paths, mpath


if __name__ == "__main__":
    main()
