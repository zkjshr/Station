"""把现行采集的 cells npz 转换到 v4final(a90b47a)兼容结构。

背景:2026-09-16 起 cell_state 的零填充上限扩大(MAX_EXITS 6→16、MAX_SIGNS
12→40),新增 compliance_per_episode 键;v4final ckpt 与 a90b47a 工作树按旧
上限(12 通道 / 6 出口槽 / 12 牌槽、无 compliance)工作。本脚本把新采集 npz
的尾部维度切片回旧上限并删除 compliance 键,使其可与 v3cal 语料 merge 后供
工作树训练/评测。切片安全性:实际出口数 <=5、牌数 <=10 时信息无损失
(意图通道按实际出口数填充,多余槽恒空)。

用法:
    python3 -m station_rl.convert_npz_legacy \
        --npz runs/ch4_branch_train/data_eval_only.npz \
        --out runs/ch4_branch_train/data_eval_only_v4.npz
"""
from __future__ import annotations

import argparse

import numpy as np

#: 与 a90b47a cell_state 常量对齐(MAX_EXITS=6, MAX_SIGNS=12)。
CH = 12       # 6 基础通道 + 6 意图槽
EX = 6
SG = 12
DROP_KEYS = ("compliance_per_episode",)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell-label", default="",
                    help="重写 cell_per_episode(如重训语料要求单值 train;"
                         "留空则保留原标签)")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    out = {}
    for k in z.files:
        if k in DROP_KEYS:
            continue
        a = z[k]
        if k == "cells_raster":
            a = a[..., :CH, :, :]
        elif k == "cells_exits":
            a = a[..., :EX, :]
        elif k == "cells_signs":
            a = a[..., :SG, :]
        elif k == "cells_static_exit_mask":
            a = a[:, :EX]
        elif k == "cells_static_sign_mask":
            a = a[:, :SG]
        out[k] = a
    if args.cell_label:
        out["cell_per_episode"] = np.full(len(out["length"]), args.cell_label)
    # 实际出口/牌数不得超上限(超了切片会静默丢语义,必须显式失败)
    ne = int(np.asarray(out["cells_static_exit_mask"]).sum(axis=1).max())
    ns = int(np.asarray(out["cells_static_sign_mask"]).sum(axis=1).max())
    if ne > EX or ns > SG:
        raise SystemExit(f"出口数 {ne} 或牌数 {ns} 超旧上限({EX}/{SG}),"
                         f"该布局族不能这样转换")
    np.savez(args.out, **out)
    print(f"[convert] {args.npz} -> {args.out}  "
          f"raster{out['cells_raster'].shape} exits{out['cells_exits'].shape} "
          f"signs{out['cells_signs'].shape}  dropped={DROP_KEYS}",
          flush=True)


if __name__ == "__main__":
    main()
