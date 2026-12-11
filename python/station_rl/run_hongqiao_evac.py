"""虹桥布局疏散试跑(仪器化):随机策略 + 存活数估算 + 末端热力图。

用法:cd python && python -m station_rl.run_hongqiao_evac
"""
import numpy as np

from station_rl.env import StationParallelEnv

LAYOUT = "res://stages/rhino/hongqiao_layout.json"
CURVE = r"D:/GodotProject/WordModel/runs/hongqiao_evac_curve.txt"
HEAT = r"D:/GodotProject/WordModel/paper_assets/hongqiao_evac_heat.png"
CELL_AREA = 25.0     # 5m x 5m


def run(max_pedestrians: int = 500, max_episode_time: float = 900.0) -> None:
    env = StationParallelEnv(
        port=11033,
        launch=False,                 # 连接已烘焙好的 Godot(另行启动)
        connect_timeout=300.0,
    )
    curve = []
    per_exit = {}
    heat_last = None
    try:
        # 大场景烘焙期间 agent 未注册:轮询 describe 直到就绪(env.__init__
        # 只 describe 一次,连接即得,大 navmesh 烘焙时会拿到空表)
        import time as _time
        deadline = _time.time() + 1800.0
        while _time.time() < deadline:
            info = env._client.call("describe")
            if info.get("agents"):
                env.possible_agents = list(info["agents"])
                print("agents ready:", len(env.possible_agents), flush=True)
                break
            if int(_time.time()) % 10 == 0:
                print('waiting agents...', int(deadline - _time.time()), 's left', flush=True)
            _time.sleep(2.0)
        else:
            raise RuntimeError("agents never registered")
        obs, _ = env.reset(seed=7, options={"max_pedestrians": max_pedestrians})
        agents = list(env.agents)
        print("agents:", len(agents), flush=True)
        from station_rl.policy_zoo import make_policy
        policy = make_policy("static_nearest", layout_path=r"D:/GodotProject/WordModel/stages/rhino/hongqiao_layout.json",
                             n_agents=len(agents), n_actions=9)
        step = 0
        while env.agents:
            acts = policy.act(obs)
            if isinstance(acts, tuple):        # policy_zoo: (actions, logp, value)
                acts = acts[0]
            arr = np.asarray(acts).ravel()
            actions = {a: int(arr[i]) for i, a in enumerate(agents)}
            obs, rewards, terms, truncs, infos = env.step(actions)
            step += 1
            info = infos[agents[0]]
            curve.append((step, float(info.get("sim_time", 0.0)),
                          int(info.get("evacuated", 0)),
                          float(sum(rewards.values()))))
            per_exit = info.get("evacuated_per_exit", per_exit)
            alive = None
            if step % 10 == 0:
                oc = env._client.call("observe_cells")
                dens = np.asarray(oc["density"], dtype=np.float32)
                alive = float(dens.sum()) * CELL_AREA
                if step % 50 == 0:
                    heat_last = (dens.copy(), dict(oc["grid"]))
            if step % 5 == 0 or not env.agents:
                alive_s = ("| alive~%5.0f" % alive) if alive is not None else ""
                print("step %4d | sim_t %6.1f | evacuated %4d %s | reward %.2f"
                      % (step, info.get("sim_time", 0.0), info.get("evacuated", 0),
                         alive_s, sum(rewards.values())), flush=True)
        print("EPISODE END: steps =", step, flush=True)
    finally:
        env.close()
    with open(CURVE, "w", encoding="utf-8") as f:
        f.write("step sim_time evacuated reward\n")
        for s, t, e, r in curve:
            f.write("%d %.2f %d %.4f\n" % (s, t, e, r))
    print("curve saved:", len(curve), "->", CURVE, flush=True)
    print("final per_exit:", per_exit, flush=True)
    if heat_last:
        dens, grid = heat_last
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            nz, nx = int(grid["nz"]), int(grid["nx"])
            ox, oz = float(grid["ox"]), float(grid["oz"])
            cell = float(grid["cell"])
            img = np.zeros((nz, nx), dtype=np.float32)
            # 密度数组按 walkable 枚举顺序铺回格子(先到先得,walkable 格
            # 的枚举顺序 = 行主序),配合 walkable 掩码
            img.flat[:len(dens)] = dens[:nx * nz]
            img = np.flipud(img)
            plt.figure(figsize=(14, 6))
            plt.imshow(img, origin="upper", cmap="hot",
                       extent=[ox, ox + nx * cell, oz + nz * cell, oz])
            plt.colorbar(label="density (ped/m2)")
            plt.title("remaining pedestrians at episode end (t=900s)")
            plt.savefig(HEAT, dpi=130, bbox_inches="tight")
            print("heatmap saved ->", HEAT, flush=True)
        except Exception as e:
            print("heatmap fail:", repr(e), flush=True)


if __name__ == "__main__":
    run()
