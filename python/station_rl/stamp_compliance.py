"""给「盖章代码落盘前」采集的服从率网格补 compliance_per_episode 列。

背景:c0.4/c0.6 两档在 collect_data.py 加列之前采集,Godot 侧的
STATION_SIGN_COMPLIANCE 确实生效了(人群行为是真的按该档跑的),
只是 npz 里没记这个元数据。本脚本按**目录名对应的档位值**补列 ——
补的是 provenance,不改任何数据数组。补完与原生带列的 c0.8/c1.0
字段集一致,可 merge。

用法: python3 -m station_rl.stamp_compliance runs/compgrid/c0.4 0.4
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def stamp(path: str, level: float) -> None:
    d = dict(np.load(path, allow_pickle=True))
    if "compliance_per_episode" in d:
        cur = float(np.unique(d["compliance_per_episode"])[0])
        if abs(cur - level) < 1e-6:
            print("%s 已带正确列(%.2f),跳过" % (path, cur))
            return
        raise SystemExit("%s 已带列但值 %.2f != 传入 %.2f" % (path, cur, level))
    n = len(d["length"])
    d["compliance_per_episode"] = np.full(n, float(level), np.float32)
    # meta 也补一笔(带原值与补盖时间戳说明)
    meta_path = path.replace(".npz", "") + ".meta.json"
    import json
    import time
    meta = {}
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
    meta["compliance"] = float(level)
    meta["compliance_stamped_posthoc"] = time.strftime("%F %T")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    with open(path, "wb") as f:
        np.savez(f, **d)
    print("%s 补列 %.2f × %d 条" % (path, level, n))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("level", type=float)
    a = ap.parse_args()
    stamp(a.path, a.level)


if __name__ == "__main__":
    main()
