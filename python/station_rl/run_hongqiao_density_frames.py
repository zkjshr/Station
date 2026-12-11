"""虹桥疏散密度序列帧:定期采样密度场,渲染帧序列 + 概览拼图 + GIF。

用法:cd python && python -m station_rl.run_hongqiao_density_frames
输出:runs/hongqiao_density_frames/frame_XXX.png + overview.png + anim.gif
"""
import json
import os

import numpy as np

from station_rl.env import StationParallelEnv
from station_rl.policy_zoo import make_policy

LAYOUT = r"D:/GodotProject/WordModel/stages/rhino/hongqiao_layout.json"
OUT_DIR = r"D:/GodotProject/WordModel/runs/hongqiao_density_frames"
CELL_AREA = 25.0


def run(max_pedestrians: int = 500, max_episode_time: float = 900.0,
        sample_every: int = 10) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    env = StationParallelEnv(port=11033, launch=False, connect_timeout=300.0)
    frames = []          # (sim_t, evacuated, grid_img)
    try:
        import time as _time
        deadline = _time.time() + 1800.0
        while _time.time() < deadline:
            info = env._client.call("describe")
            if info.get("agents"):
                env.possible_agents = list(info["agents"])
                break
            _time.sleep(2.0)
        else:
            raise RuntimeError("agents never registered")
        obs, _ = env.reset(seed=7, options={"max_pedestrians": max_pedestrians})
        agents = list(env.agents)
        policy = make_policy("static_nearest", layout_path=LAYOUT,
                             n_agents=len(agents), n_actions=9)
        step = 0
        while env.agents:
            acts = policy.act(obs)
            if isinstance(acts, tuple):
                acts = acts[0]
            arr = np.asarray(acts).ravel()
            actions = {a: int(arr[i]) for i, a in enumerate(agents)}
            obs, rewards, terms, truncs, infos = env.step(actions)
            step += 1
            info = infos[agents[0]]
            if step % sample_every == 0 or not env.agents:
                oc = env._client.call("observe_cells")
                frames.append((float(info.get("sim_time", 0.0)),
                               int(info.get("evacuated", 0)),
                               oc))
        print("episode done, frames:", len(frames), flush=True)
    finally:
        env.close()
    # 原始密度数据落盘(可反复重渲染)
    np.savez_compressed(
        os.path.join(OUT_DIR, "density_seq.npz"),
        sim_t=np.array([f[0] for f in frames]),
        evacuated=np.array([f[1] for f in frames]),
        density=np.stack([np.asarray(f[2]["density"], np.float32) for f in frames]),
        walkable=np.stack([np.asarray(f[2]["walkable"], np.float32) for f in frames]),
        grid_json=json.dumps(frames[0][2]["grid"]))
    print("npz saved", flush=True)

    # ---------- 渲染 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    L = json.load(open(LAYOUT.replace("D:/GodotProject/WordModel/", ""),
                       encoding="utf-8")) if False else json.load(
        open(r"D:/GodotProject/WordModel/stages/rhino/hongqiao_layout.json",
             encoding="utf-8"))
    walls = L["walls"]
    exits = L["exits"]

    def render(ax, oc, t, evac, vmax):
        g = oc["grid"]
        nz, nx = int(g["nz"]), int(g["nx"])
        ox, oz, cell = float(g["ox"]), float(g["oz"]), float(g["cell"])
        dens = np.asarray(oc["density"], dtype=np.float32)
        walk = np.asarray(oc["walkable"], dtype=np.float32)
        img = np.zeros((nz, nx), dtype=np.float32)
        n = min(len(dens), nz * nx)
        # walkable 枚举顺序 = 行主序;只在 walkable>0 的前 n 格铺密度
        mask = np.zeros(nz * nx, dtype=np.float32)
        mask[:len(walk)] = walk[:nz * nx]
        vals = np.zeros(nz * nx, dtype=np.float32)
        vals[:n] = dens[:nz * nx]
        img = (vals * (mask > 0)).reshape(nz, nx)
        # 布局底图:墙
        for w in walls:
            if abs(w["from"][0] - w["to"][0]) < 1e-6:
                x0, x1 = w["from"][0] - w["thickness"] / 2, w["from"][0] + w["thickness"] / 2
                z0, z1 = sorted((w["from"][1], w["to"][1]))
            else:
                z0, z1 = w["from"][1] - w["thickness"] / 2, w["from"][1] + w["thickness"] / 2
                x0, x1 = sorted((w["from"][0], w["to"][0]))
            ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0,
                         facecolor="#b0b0b0", edgecolor="none", zorder=2))
        im = ax.imshow(img, origin="upper", cmap="inferno", vmin=0, vmax=vmax,
                       extent=[ox, ox + nx * cell, oz + nz * cell, oz],
                       zorder=3)
        for e in exits:
            ax.plot(e["pos"][0], e["pos"][1], marker="s", ms=5, color="cyan",
                    mec="black", mew=0.4, zorder=5)
        ax.set_title("t = %.0f s   evacuated = %d / 500" % (t, evac),
                     fontsize=9)
        ax.set_xlim(ox, ox + nx * cell)
        ax.set_ylim(oz + nz * cell, oz)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return im

    all_d = np.concatenate([np.asarray(oc["density"], np.float32) for _, _, oc in frames])
    vmax = float(np.percentile(all_d[all_d > 0], 95)) if np.any(all_d > 0) else 1.0
    print("density vmax (p95):", round(vmax, 2), flush=True)

    for i, (t, evac, oc) in enumerate(frames):
        fig, ax = plt.subplots(figsize=(9, 4.4))
        im = render(ax, oc, t, evac, vmax)
        fig.colorbar(im, ax=ax, label="density (ped/m$^2$)", shrink=0.85)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "frame_%03d.png" % i), dpi=110)
        plt.close(fig)
        if i % 5 == 0:
            print("rendered", i, flush=True)

    # 概览:取 12 个时刻拼 3x4
    idxs = np.linspace(0, len(frames) - 1, min(12, len(frames))).astype(int)
    fig, axes = plt.subplots(3, 4, figsize=(16, 8))
    for k, fi in enumerate(idxs):
        t, evac, oc = frames[fi]
        im = render(axes.flat[k], oc, t, evac, vmax)
    fig.suptitle("Hongqiao evacuation density sequence (static_nearest, 500 peds)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT_DIR, "overview.png"), dpi=120)
    plt.close(fig)
    print("overview saved", flush=True)

    # GIF
    try:
        from PIL import Image
        files = sorted(f for f in os.listdir(OUT_DIR) if f.startswith("frame_"))
        ims = [Image.open(os.path.join(OUT_DIR, f)) for f in files]
        ims[0].save(os.path.join(OUT_DIR, "anim.gif"), save_all=True,
                    append_images=ims[1:], duration=350, loop=0)
        print("gif saved,", len(ims), "frames", flush=True)
    except Exception as e:
        print("gif fail:", repr(e), flush=True)


if __name__ == "__main__":
    run()
