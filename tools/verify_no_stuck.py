# -*- coding: utf-8 -*-
"""无人卡死验证器(2026-10-24):station_train(3dm 直驱)多 seed 全流程。

判据:episode 到 done 且 alive=0(300/300 疏散,无残留)。
瞬时 stuck_scan 卡点簇(≥2 人静止聚簇)记录用于诊断,不单独判定失败。
退出码非 0 = 存在卡死。用法:python tools/verify_no_stuck.py [seeds...]
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from station_rl.client import GodotRPCClient  # noqa: E402

GODOT = os.environ.get("GODOT_BIN", r"D:\Program Files\Godot_v4.7-stable_win64.exe\Godot_v4.7-stable_win64.exe")
PORT = 11110
SEEDS = [int(s) for s in sys.argv[1:]] or [5, 17, 42]

env = dict(os.environ, STATION_DISABLE_ANIM="1")
proc = subprocess.Popen(
    [GODOT, "--headless", "--fixed-fps", "60", "--path", os.getcwd(),
     "stages/station/station_train.tscn", "--", "--rpc-port", str(PORT)],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
try:
    cli = None
    for _ in range(180):
        try:
            cli = GodotRPCClient(port=PORT, timeout=60)
            break
        except OSError:
            time.sleep(1.0)
    info = None
    for _ in range(90):
        try:
            info = cli.call("describe")
            if info.get("agents"):
                break
        except Exception:
            pass
        time.sleep(2.0)
    acts = {}

    failed = False
    for seed in SEEDS:
        cli.call("reset", {"seed": seed, "max_pedestrians": 300})
        base = cli.call("stuck_scan")   # 第一次=baseline 快照
        cli.call("stuck_scan")          # 第二次起才有比对结果
        worst = []
        steps = 0
        r = {}
        d = {"alive": -1}
        while steps < 160:
            r = cli.call("step", {"actions": acts})
            steps += 1
            if steps % 8 == 0:
                d = cli.call("stuck_scan")
                if d.get("stuck_clusters"):
                    worst = d["stuck_clusters"][:3]
                if d.get("alive") == 0:
                    break
        if d.get("alive", -1) != 0:
            d = cli.call("stuck_scan") if False else d
        done = r.get("done")
        evac = r.get("evacuated", -1)
        # 硬标准:终局无残留(300/300 自然出清);瞬时挤压簇只记录用于诊断。
        ok = d.get("alive") == 0 and evac == 300
        print(f"seed{seed}: steps={steps} evac={evac} alive={d.get('alive')} "
              f"done={done} 瞬时挤压簇={len(worst)} -> {'PASS' if ok else 'FAIL'}",
              flush=True)
        if not ok:
            failed = True
            print("   残留:", d.get("residue", []), flush=True)
            for c in worst:
                print("   卡点:", c, flush=True)
    sys.exit(1 if failed else 0)
finally:
    proc.kill()
