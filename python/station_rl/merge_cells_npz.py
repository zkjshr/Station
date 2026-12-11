"""把多次 cells 采集合并成一个训练集。

为什么需要专门的工具而不是 np.concatenate
--------------------------------------
两个坑会**静默**损坏数据：

1. **副本组编号会撞车。** `replica_group_per_episode` 是 `"布局序|臂序|e"`，而臂序是
   「该次采集自己的臂列表下标」—— A2 里 0 = switch@4，主数据里 0 = random。
   直接拼接会把两个不同臂的 episode 归进同一个副本组，于是「同布局同动作、只换
   人群」的对照组里混进了动作不同的样本，方差分解与反事实判据全部失效，而且
   指标上完全看不出来。这里给每个来源加前缀。
2. **逐布局的静态数组必须逐字节相同。** `cells_static_grid/connect/exit_mask/sign_mask`
   是按 `layout_idx` 索引的。若两次采集的布局清单顺序不同，索引就会错位到别的
   布局上 —— 拼出来的图是「A 的人群 + B 的几何」。这里强制比对，不同就拒绝。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os

import numpy as np

#: 逐 episode 的字段（沿 axis 0 拼接）
_PER_EP_PREFIX = ("obs", "actions", "rewards", "dones", "length", "layout_idx",
                  "policy_idx", "obs_size_per_episode", "cell_per_episode",
                  "arm_per_episode", "layout_file_per_episode",
                  "replica_group_per_episode", "replica_idx_per_episode",
                  "cells_raster", "cells_exits", "cells_signs")
#: 逐布局的静态字段（必须逐字节相同）
_PER_LAYOUT = ("cells_static_grid", "cells_static_connect",
               "cells_static_exit_mask", "cells_static_sign_mask")


def _pad_to(a: np.ndarray, shape_tail: tuple) -> np.ndarray:
    """把数组的尾部维度零填充到 shape_tail(前导维不动)。

    不同批采集的栅格宽高可能不同(布局包围盒不同 -> 5 m 网格数不同,实测 38 vs 39)。
    零填充是安全的:canvas/walkable 通道在填充区为 0,`cells_to_graph` 会把
    walkable==0 的单元丢掉,所以填充不会变成"可通行的空地"。
    """
    if a.shape[1:] == tuple(shape_tail):
        return a
    out = np.zeros((a.shape[0],) + tuple(shape_tail), a.dtype)
    idx = (slice(None),) + tuple(slice(0, min(x, y))
                                 for x, y in zip(a.shape[1:], shape_tail))
    out[idx] = a[idx]
    return out


def merge(paths: list[str], out: str, union_layouts: bool = False,
          cell_label: str = "") -> dict:
    # NpzFile 懒加载(逐字段现读现解压,峰值内存 = 单字段×批数,不是整块源文件),
    # 所以不能"先读全再关";用 ExitStack 在返回/抛错前确定性关闭 —— Windows 上
    # 不关会把源文件锁到 GC,TemporaryDirectory 清理直接 WinError 32。
    with contextlib.ExitStack() as _stack:
        ds = [_stack.enter_context(np.load(p, allow_pickle=True)) for p in paths]
        return _merge_loaded(ds, paths, out, union_layouts, cell_label)


def _merge_loaded(ds, paths: list[str], out: str,
                  union_layouts: bool, cell_label: str) -> dict:
    fields = set(ds[0].files)
    for p, d in zip(paths[1:], ds[1:]):
        if set(d.files) != fields:
            raise SystemExit("字段集不一致:%s 与 %s" % (paths[0], p))
    if not union_layouts:
        for key in _PER_LAYOUT:
            if key not in fields:
                continue
            for p, d in zip(paths[1:], ds[1:]):
                if not np.array_equal(np.asarray(d[key]), np.asarray(ds[0][key])):
                    raise SystemExit(
                        "%s 的 %s 与 %s 不同 —— 两次采集的布局清单顺序不一致,"
                        "layout_idx 会索引到别的布局上,拒绝合并。若两批**本就是不同**"
                        "布局(如人群形态变体),用 union_layouts=True" % (p, key, paths[0]))
    n_ep = [len(d["length"]) for d in ds]
    # 布局集求并:逐布局数组沿 axis 0 拼接,并把每一批的 layout_idx 平移偏移量。
    n_lay = [int(np.asarray(d["cells_static_grid"]).shape[0]) for d in ds] \
        if union_layouts and "cells_static_grid" in fields else None
    offs = np.cumsum([0] + n_lay[:-1]).tolist() if n_lay else None
    # 栅格等数组的尾部维度取各批最大值,不足的零填充
    tails = {}
    for key in fields:
        if key in _PER_LAYOUT and not union_layouts:
            continue
        arrs = [np.asarray(d[key]) for d in ds]
        if all(a.ndim >= 2 for a in arrs) and len({a.shape[1:] for a in arrs}) > 1:
            tails[key] = tuple(max(a.shape[i] for a in arrs)
                               for i in range(1, arrs[0].ndim))
    out_arrays = {}
    for key in fields:
        if key in _PER_LAYOUT:
            if not union_layouts:
                out_arrays[key] = np.asarray(ds[0][key])
            else:
                arrs = [np.asarray(d[key]) for d in ds]
                if key in tails:
                    arrs = [_pad_to(a, tails[key]) for a in arrs]
                out_arrays[key] = np.concatenate(arrs, axis=0)
            continue
        if union_layouts and key == "layout_idx":
            out_arrays[key] = np.concatenate(
                [np.asarray(d[key], np.int64) + o for d, o in zip(ds, offs)])
            continue
        if key == "replica_group_per_episode":
            parts = []
            for si, d in enumerate(ds):
                parts.append(np.array(["s%d|%s" % (si, str(v)) for v in d[key]]))
            out_arrays[key] = np.concatenate(parts)
            continue
        arrs = [np.asarray(d[key]) for d in ds]
        if key in tails:
            arrs = [_pad_to(a, tails[key]) for a in arrs]
        if all(a.ndim >= 1 and a.shape[0] == n for a, n in zip(arrs, n_ep)):
            out_arrays[key] = np.concatenate(arrs, axis=0)
        elif all(np.array_equal(a, arrs[0]) for a in arrs[1:]):
            out_arrays[key] = arrs[0]                      # 全局标量/共享字段
        elif key == "obs_size" and all(a.ndim == 0 for a in arrs):
            # 两批的 obs 维度可以不同(牌数/出口数不同 -> obs 长度不同,实测 369 vs 330)。
            # `obs` 本身已按尾维零填充到最大值,而 `obs_size` 是**全局标量**,
            # 合并后应取最大值;每条 episode 的真实长度在 obs_size_per_episode 里,
            # 下游要用的是后者(取 max 只为让形状自描述一致)。
            out_arrays[key] = np.max([int(a) for a in arrs])
        else:
            raise SystemExit("字段 %s 既不是逐 episode 也不是共享,不知如何合并" % key)
    if cell_label and "cell_per_episode" in out_arrays:
        out_arrays["cell_per_episode"] = np.full(sum(n_ep), cell_label)
    np.savez(out, **out_arrays)
    _write_meta(paths, out, cell_label)
    info = {"sources": paths, "n_ep": n_ep, "n_total": int(sum(n_ep)),
            "arms": sorted({str(a) for d in ds for a in d["arm_per_episode"]}),
            "n_replica_groups": int(len(set(out_arrays["replica_group_per_episode"])))}
    return info


def _write_meta(paths: list[str], out: str, cell_label: str = "") -> None:
    """合并后的 `.meta.json` 必须一起产出 —— `load_cells_data` 会去读它,
    少了就直接 FileNotFoundError(2026-08-20 手工补 meta 时漏了一次)。

    布局清单沿用第一份(静态数组已逐字节比对通过;各份 meta 里的 `layouts` 只在
    **绝对路径前缀**上不同,内容相同,所以不能拿它做一致性判据 —— 判据是静态数组)。
    policies 取并集。
    """
    metas = []
    for p in paths:
        mp = p.replace(".npz", "") + ".meta.json"
        if not os.path.exists(mp):
            raise SystemExit("缺少 %s,无法产出合并后的 meta" % mp)
        metas.append(json.load(open(mp)))
    m = dict(metas[0])
    m["config"] = dict(metas[0].get("config", {}))
    if cell_label:
        m["cell"] = cell_label
    pol = set()
    for x in metas:
        pol |= set(x.get("config", {}).get("policies", []))
    if pol:
        m["config"]["policies"] = sorted(pol)
    m["merged_from"] = list(paths)
    json.dump(m, open(out.replace(".npz", "") + ".meta.json", "w"),
              ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--union-layouts", action="store_true",
                    help="两批本就是不同布局(如人群形态变体):逐布局数组拼接 + "
                         "layout_idx 平移 + 栅格尾维零填充。默认关闭,因为同布局两批"
                         "若顺序不一致必须报错而不是悄悄拼起来")
    ap.add_argument("--cell-label", default="",
                    help="重写合并后的 cell_per_episode 与 meta.cell;"
                         "留空则保留原标签")
    a = ap.parse_args()
    info = merge(a.npz, a.out, union_layouts=a.union_layouts,
                 cell_label=a.cell_label)
    print("合并 %d 份 -> %s" % (len(info["sources"]), a.out))
    print("  每份条数 %s,合计 %d" % (info["n_ep"], info["n_total"]))
    print("  臂(%d): %s" % (len(info["arms"]), info["arms"]))
    print("  副本组数 %d(已按来源加前缀,不会撞车)" % info["n_replica_groups"])


if __name__ == "__main__":
    main()
