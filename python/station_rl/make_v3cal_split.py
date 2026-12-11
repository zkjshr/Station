"""v3cal 标定后重采的布局族与牌数感知拆分(2026-08-22, ch3 P1)。

与 plan_layout_split 的自动划分的差别:**牌数轴受控** ——
训练侧(seen/heldout_geom/heldout_scale)只放 6–10 牌,11–12 牌整组留给
`heldout_sign` 格(出口数与 seen 相同,只变牌数),供 P5 跨牌数泛化评测。

拆分由本脚本**手写** manifest(plan_layout_split 对同 key 的既有 manifest
原样复用,test_collect_cells.py::test_same_key_manifest_is_reused_verbatim
锁住这条依赖)。布局族是全新生成(seed=202, n=60, structural=True),与
v2main 的 seed=101 族相互独立。

regime 三档配方从 v2main regime 文件反解(diff 实证):
  R1uniform : hotspot_fraction 0.65->0.05 + background_zone 扩为全厅
  R2diffuse : hotspot_radius 4.0->20.0
  R4extreme : hotspot_radius 4.0->2.0, hotspot_fraction 0.65->0.95
regime 派生自 **v3cal 的 seen 布局**(不是 v2main 的),保证几何分布内;
seen 全部 6–10 牌,regime 也就天然无 11–12 牌泄漏。

用法:
    python3 -m station_rl.make_v3cal_split --out runs/v3cal \
        --base-layout ../stages/station/station_layout_hotspot_wide.json
"""
from __future__ import annotations

import argparse
import json
import os

from station_rl import layout_gen as lg
from station_rl.layout_encoder import load_layout

TRAIN_SIGN_RANGE = (6, 10)      # 训练侧牌数(含端点)
HELDOUT_SIGN_RANGE = (11, 12)   # heldout_sign 牌数
SEEN_EXITS = (4, 5)             # seen/heldout_geom/heldout_sign 的出口数域
SCALE_EXIT = 3                  # heldout_scale 的出口数(整组)
K_GEOM = 5
K_SCALE = 5
K_SIGN = 4
N_REGIME_GEOMS = 8

REGIME_TIERS = {
    "R1uniform": {"hotspot_fraction": 0.05,
                  "background_zone": [-80.7005, -22.306, 161.401, 44.612]},
    "R2diffuse": {"hotspot_radius": 20.0},
    "R4extreme": {"hotspot_radius": 2.0, "hotspot_fraction": 0.95},
}


def _facts(path: str) -> tuple[int, int]:
    lay = load_layout(path)
    return len(lay["signs"]), len(lay["exits"])


def allocate(paths: list[str], base: str):
    """按 (牌数, 出口数) 把变体分进四侧。确定性:同输入同输出。"""
    n_signs, n_exits = zip(*map(_facts, paths))
    idx = {"scale": [], "sign": [], "geom": [], "seen": [], "unused": []}
    for i, (ns, ne) in enumerate(zip(n_signs, n_exits)):
        in_train_signs = TRAIN_SIGN_RANGE[0] <= ns <= TRAIN_SIGN_RANGE[1]
        if in_train_signs and ne == SCALE_EXIT:
            idx["scale"].append(i)
        elif in_train_signs and ne in SEEN_EXITS:
            idx["seen"].append(i)
        elif ns >= HELDOUT_SIGN_RANGE[0] and ne in SEEN_EXITS:
            idx["sign"].append(i)
        else:  # 3 出口的 11-12 牌 / 其他组合:两侧都不放,弃用
            idx["unused"].append(i)
    return idx, list(n_signs), list(n_exits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/v3cal")
    ap.add_argument("--base-layout", required=True)
    ap.add_argument("--n-variants", type=int, default=60)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--room-blocks", action="store_true",
                    help="房间块场景(2026-08-29):变体生成走 room_blocks=True,"
                         "基座应为 station_layout_rooms.json;regime 的"
                         "background_zone 按各自场地重算(硬编码坐标只对旧族成立)")
    a = ap.parse_args()

    out = a.out
    vdir = os.path.join(out, "layouts")
    paths = lg.generate_variants(os.path.abspath(a.base_layout),
                                 a.n_variants, a.seed, vdir, structural=True,
                                 room_blocks=a.room_blocks)
    idx, n_signs, n_exits = allocate(paths, a.base_layout)

    need = {"scale": K_SCALE, "sign": K_SIGN, "geom": K_GEOM}
    # heldout 优先挑,剩下全进 seen(布局数是吃紧项,不截断)。
    # geom 与 seen 同池(4/5 出口、6–10 牌):先从池里拿走 5 个做 heldout_geom,
    # 其余留在 seen —— "几何没见过"由互斥性保证。
    source = {"sign": idx["sign"], "scale": idx["scale"], "geom": idx["seen"]}
    order = ["sign", "scale", "geom"]
    take: dict[str, list[int]] = {}
    remaining = set(range(len(paths)))
    for side in order:
        pool = sorted(set(source[side]) & remaining)
        if len(pool) < need[side]:
            raise SystemExit(
                f"{side} 候选不足: 需 {need[side]} 有 {len(pool)};"
                f"加大 --n-variants 重跑")
        # heldout_sign 优先牌数混合(11/12 各半),其余侧取字典序前 k
        if side == "sign":
            by_n = {}
            for i in pool:
                by_n.setdefault(n_signs[i], []).append(i)
            pick: list[int] = []
            for ns in sorted(by_n):
                pick += by_n[ns][:max(1, need[side] // len(by_n))]
            pick = sorted(set(pick))[:need[side]]
        else:
            pick = pool[:need[side]]
        take[side] = pick
        remaining -= set(pick)

    seen_extra = sorted(i for i in remaining if i in set(idx["seen"]))
    unused = sorted(i for i in remaining if i not in set(idx["seen"]))

    ab = lambda i: os.path.abspath(paths[i])            # noqa: E731
    base_abs = os.path.abspath(a.base_layout)
    base_ns, base_ne = _facts(base_abs)
    man = {
        "key": {"base": base_abs, "n_variants": int(a.n_variants),
                "k_geom": K_GEOM, "k_scale": K_SCALE, "seed": int(a.seed),
                "version": 2},
        "made_by": "station_rl.make_v3cal_split (牌数感知手写拆分;"
                   "plan_layout_split 见同 key manifest 直接复用;"
                   + ("房间块场景 room_blocks=True" if a.room_blocks else "旧障碍场")
                   + ")",
        "seen": [base_abs] + [ab(i) for i in seen_extra],
        "heldout_geom": [ab(i) for i in take["geom"]],
        "heldout_scale": [ab(i) for i in take["scale"]],
        "heldout_sign": [ab(i) for i in take["sign"]],
        "base_exit_count": base_ne,
        "seen_exit_counts": sorted({base_ne} | {n_exits[i] for i in seen_extra}),
        "geom_exit_counts": sorted({n_exits[i] for i in take["geom"]}),
        "scale_exit_counts": sorted({n_exits[i] for i in take["scale"]}),
        "sign_exit_counts": sorted({n_exits[i] for i in take["sign"]}),
        "unused_same_scale": [ab(i) for i in unused],
        "scale_counts_disjoint":
            not ({n_exits[i] for i in seen_extra} | {base_ne}) & {SCALE_EXIT},
        "train_sign_range": list(TRAIN_SIGN_RANGE),
        "heldout_sign_range": list(HELDOUT_SIGN_RANGE),
        "sign_counts": {os.path.basename(base_abs): base_ns,
                        **{os.path.basename(ab(i)): n_signs[i]
                           for i in seen_extra + unused
                           + take["geom"] + take["scale"] + take["sign"]}},
        "exit_counts": {os.path.basename(base_abs): base_ne,
                        **{os.path.basename(ab(i)): n_exits[i]
                           for i in seen_extra + unused
                           + take["geom"] + take["scale"] + take["sign"]}},
    }
    mpath = os.path.join(out, "split_manifest.json")
    with open(mpath, "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)

    # regime:从 seen(不含 base)均匀取 8 个几何 × 3 档
    rdir = os.path.join(out, "regimes")
    os.makedirs(rdir, exist_ok=True)
    geoms = man["seen"][1:]
    step = max(1, len(geoms) // N_REGIME_GEOMS)
    picked = [geoms[i] for i in range(0, len(geoms), step)][:N_REGIME_GEOMS]
    reg_paths = []
    for g in picked:
        stem = os.path.splitext(os.path.basename(g))[0]
        for tier, edits in REGIME_TIERS.items():
            lay = json.load(open(g))
            edits = dict(edits)
            if a.room_blocks and "background_zone" in edits:
                # 房间块族的场地尺寸与旧族不同,硬编码的"全厅"矩形会越界/错位;
                # 按各自场地重算(R2/R4 只改半径,场地无关,原样保留)。
                W, H = lay["floor"]["size"]
                edits["background_zone"] = [-W / 2, -H / 2 + 2.0, W, H - 4.0]
            lay.update(edits)
            lay["name"] = f"{stem}_{tier}"
            rp = os.path.join(rdir, f"{stem}_{tier}.json")
            with open(rp, "w") as f:
                json.dump(lay, f, indent=1, ensure_ascii=False)
            # 相对路径(相对 python/ 运行目录):绝对路径含空格("Unreal Projects"),
            # 夜间脚本的 $(...) 无引号展开会把它拆碎(v2main 即用相对路径)。
            reg_paths.append(os.path.relpath(rp))
    with open(os.path.join(out, "regime_layouts.json"), "w") as f:
        json.dump(reg_paths, f, indent=1)

    from collections import Counter
    print("seen: %d 个布局(含 base), 牌数分布 %s"
          % (len(man["seen"]),
             dict(sorted(Counter(man["sign_counts"][os.path.basename(p)]
                                 for p in man["seen"]).items()))))
    print("heldout_geom: %d, heldout_scale: %d, heldout_sign: %d, 弃用 %d"
          % (len(man["heldout_geom"]), len(man["heldout_scale"]),
             len(man["heldout_sign"]), len(man["unused_same_scale"])))
    print("heldout_sign 牌数: %s"
          % [man["sign_counts"][os.path.basename(p)]
             for p in man["heldout_sign"]])
    print("regimes: %d 个文件(8 几何 × 3 档), 牌数全部在 %s"
          % (len(reg_paths), TRAIN_SIGN_RANGE))
    print("manifest:", mpath)


if __name__ == "__main__":
    main()
