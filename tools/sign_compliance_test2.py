# -*- coding: utf-8
"""标识遵从性实验 v3:关南口排除"出生即出门"混淆。

出生带在南墙(原南口脚下)。reset 后立即 close_exit(exit_s0)。
全牌指北 exit_n3 跑 24 步(48 sim 秒)。
判别:
  - 北口 exit_n3 增量显著 > 东/西口 -> 行人读牌遵从(北上 130m 舍近)
  - 仅东/西均分 -> 没读牌,纯 B6 就近几何兜底(东/西 ~75m)
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from station_rl.client import GodotRPCClient  # noqa: E402

GODOT = r"D:\Program Files\Godot_v4.7-stable_win64.exe\Godot_v4.7-stable_win64.exe"
PORT = 11081
env = dict(os.environ, STATION_DISABLE_ANIM="1")

proc = subprocess.Popen(
    [GODOT, "--path", os.getcwd(), "stages/station/station_train.tscn",
     "--", "--rpc-port", str(PORT), "--exit-closure"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
print("game pid", proc.pid, flush=True)

cli = None
for _ in range(180):
    try:
        cli = GodotRPCClient(port=PORT, timeout=60)
        break
    except OSError:
        time.sleep(1.0)
info = None
for _ in range(60):
    try:
        info = cli.call("describe")
        if info.get("agents"):
            break
    except Exception:
        pass
    time.sleep(2.0)
agents = info["agents"]
exits_sorted = sorted(info["exit_ids"])
print("signs:", agents, "| exits:", exits_sorted, flush=True)

cli.call("reset", {"seed": 11, "max_pedestrians": 300})
r = cli.call("close_exit", {"exit_id": "exit_s0", "open": False})
print("close exit_s0:", r, flush=True)
NORTH = exits_sorted.index("exit_n3")

last = {}
for i in range(24):
    last = cli.call("step", {"actions": {s: NORTH for s in agents}})
    if i in (3, 11, 23):
        pe = {k: int(v) for k, v in last.get("evacuated_per_exit", {}).items()}
        print(f"step{i+1}: per_exit {pe} alive={last.get('done')} "
              f"evac={last.get('evacuated')} t={last.get('sim_time')}", flush=True)

pe = {k: int(v) for k, v in last.get("evacuated_per_exit", {}).items()}
tot = sum(pe.values()) or 1
print(f"\n最终 per_exit: {pe} | 北口占比 {pe.get('exit_n3',0)/tot:.0%} "
      f"东 {pe.get('exit_e1',0)} 西 {pe.get('exit_w2',0)}", flush=True)
n3, e1, w2 = pe.get("exit_n3", 0), pe.get("exit_e1", 0), pe.get("exit_w2", 0)
print("VERDICT:", "PASS 读牌遵从(北上显著)" if n3 > max(e1, w2) else
      "FAIL 未读牌(就近几何分流)", flush=True)
proc.kill()
