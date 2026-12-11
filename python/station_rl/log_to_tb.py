# python/station_rl/log_to_tb.py
"""把 train_cell_wm 的 train.log 反解成 TensorBoard event 文件。

为什么不是直接在训练器里写 event:正在跑的任务不能中途补挂 writer,重启会丢
进度。日志行本身已经带全部标量,解析它是**只读**的旁路 —— 训练进程完全不受
影响,想看就看,不想看就不跑。

新起的训练请直接用 train_cell_wm 的 --tb(见该文件),这个脚本是给已在跑的用的。

用法
----
    python3 -m station_rl.log_to_tb --watch runs/seed_base_s1 runs/seed_f1_s1 ...
    tensorboard --logdir runs/_tb --port 6006

--watch 每 20 s 增量重扫一次(只解析新增行),Ctrl-C 退出。
"""
from __future__ import annotations

import argparse
import os
import re
import time

# it3620 loss 1.0351  c 0.0399  r 0.0025  v 0.0149  inv 0.9983  var 0.0018
_IT = re.compile(
    r"it\s*(\d+)\s+loss\s+([\d.eE+-]+)\s+c\s+([\d.eE+-]+)\s+r\s+([\d.eE+-]+)"
    r"\s+v\s+([\d.eE+-]+)\s+inv\s+([\d.eE+-]+)\s+var\s+([\d.eE+-]+)")
_KEYS = ("loss", "consistency", "reward", "value", "inverse", "var_hinge")
# PRE  {'latent_var_min': 0.00013, 'action_sensitivity': ...}
_DICT = re.compile(r"^(PRE|POST)\s+(\{.*\})\s*$")


def _writer(log_dir: str):
    from torch.utils.tensorboard import SummaryWriter
    return SummaryWriter(log_dir=log_dir)


def sync_one(run_dir: str, tb_root: str, state: dict) -> int:
    """增量解析 run_dir/train.log -> tb_root/<name>。返回本次新写的点数。"""
    log = os.path.join(run_dir, "train.log")
    if not os.path.exists(log):
        return 0
    name = os.path.basename(os.path.normpath(run_dir))
    st = state.setdefault(name, {"pos": 0, "w": None, "seen": set()})
    if st["w"] is None:
        st["w"] = _writer(os.path.join(tb_root, name))
    n = 0
    with open(log, errors="replace") as f:
        f.seek(st["pos"])
        for line in f:
            if not line.endswith("\n"):        # 半行:留给下一轮,别解析残缺数字
                break
            st["pos"] += len(line.encode())
            m = _IT.search(line)
            if m:
                it = int(m.group(1))
                if it in st["seen"]:
                    continue
                st["seen"].add(it)
                for k, v in zip(_KEYS, m.groups()[1:]):
                    st["w"].add_scalar(f"train/{k}", float(v), it)
                n += 1
                continue
            m = _DICT.match(line.strip())
            if m:
                import ast
                tag, d = m.group(1), ast.literal_eval(m.group(2))
                # PRE/POST 是训练前后各一次的门控指标,画成 step 0 / 1 两点
                step = 0 if tag == "PRE" else 1
                for k, v in d.items():
                    if isinstance(v, (int, float)):
                        st["w"].add_scalar(f"gate/{k}", float(v), step)
                n += 1
    st["w"].flush()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="含 train.log 的运行目录")
    ap.add_argument("--tb-root", default="runs/_tb")
    ap.add_argument("--watch", action="store_true", help="持续增量同步")
    ap.add_argument("--interval", type=float, default=20.0)
    a = ap.parse_args()
    os.makedirs(a.tb_root, exist_ok=True)
    state: dict = {}
    while True:
        total = sum(sync_one(r, a.tb_root, state) for r in a.runs)
        print(f"[log_to_tb] +{total} 点  -> {a.tb_root}", flush=True)
        if not a.watch:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
