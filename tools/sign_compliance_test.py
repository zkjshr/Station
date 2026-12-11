# -*- coding: utf-8 -*-
"""标识遵从性实验 v2(2026-10-23):行人是否读牌内容并遵从引导。

场景 station_train(3dm 直驱),默认南出生带(脚下=南口 exit_s0 最近诱惑)。
Phase A(14 步): 各牌指就近口 —— 预期多数走南口。
Phase B(14 步): 四牌全部改指北口 exit_n3(RL step 动作) —— 若行人读牌
  遵从,应舍近求远横穿 ~120m 去北口,北口增量占比应大幅上升。
判据: step 返回的 evacuated_per_exit 两阶段快照差。
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from station_rl.client import GodotRPCClient  # noqa: E402

GODOT = r"D:\Program Files\Godot_v4.7-stable_win64.exe\Godot_v4.7-stable_win64.exe"
PORT = 11079
env = dict(os.environ, STATION_DISABLE_ANIM="1")

proc = subprocess.Popen(
    [GODOT, "--path", os.getcwd(), "stages/station/station_train.tscn",
     "--", "--rpc-port", str(PORT)],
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
print("signs:", agents, "| exit order:", exits_sorted, flush=True)

r = cli.call("reset", {"seed": 7, "max_pedestrians": 300})
print("reset ok; result keys:", sorted(r.keys())[:12], flush=True)

NEAR = {"sign_e1": "exit_e1", "sign_n3": "exit_n3",
        "sign_s0": "exit_s0", "sign_w2": "exit_w2"}

def run_phase(name, target_of, steps):
    last = {}
    for i in range(steps):
        acts = {s: exits_sorted.index(target_of(s)) for s in agents}
        last = cli.call("step", {"actions": acts})
        if i == 0:
            print(f"[{name}] step返回键:", sorted(last.keys()), flush=True)
    pe = {k: int(v) for k, v in last.get("evacuated_per_exit", {}).items()}
    alive = last.get("alive_count", last.get("alive", -1))
    evac = last.get("evacuated", -1)
    print(f"[{name}] per_exit快照 {pe} | evacuated={evac} alive={alive}", flush=True)
    return pe

pa = run_phase("A 就近引导", lambda s: NEAR.get(s, exits_sorted[0]), 14)
pb = run_phase("B 全牌指北", lambda s: "exit_n3", 14)

deltaB = {k: pb.get(k, 0) - pa.get(k, 0) for k in set(pa) | set(pb)}
totB = sum(max(0, v) for v in deltaB.values()) or 1
totA = sum(pa.values()) or 1
north_B = max(0, deltaB.get("exit_n3", 0)) / totB
south_A = pa.get("exit_s0", 0) / totA
print(f"\nA 段累计: 南口占比 {south_A:.0%}(就近基线)", flush=True)
print(f"B 段增量: {deltaB} -> 北口占比 {north_B:.0%}(全牌指北)", flush=True)
print("VERDICT:", "PASS 行人读牌并遵从(舍近求远)" if north_B > 0.5
      else "WEAK 需查视距/服从率(默认 ideal 全服从)", flush=True)

proc.kill()
