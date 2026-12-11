"""从 density_seq.npz 重渲染密度序列帧(墙底图置顶修复)。

用法:cd python && python -m station_rl.render_hongqiao_frames
"""
import json
import os

import numpy as np

OUT_DIR = r"D:/GodotProject/WordModel/runs/hongqiao_density_frames"
LAYOUT = r"D:/GodotProject/WordModel/stages/rhino/hongqiao_layout.json"


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    z = np.load(os.path.join(OUT_DIR, "density_seq.npz"), allow_pickle=False)
    sim_t = z["sim_t"]
    evac = z["evacuated"]
    dens = z["density"]
    walk = z["walkable"]
    g = json.loads(str(z["grid_json"]))
    nz, nx = int(g["nz"]), int(g["nx"])
    ox, oz, cell = float(g["ox"]), float(g["oz"]), float(g["cell"])

    L = json.load(open(LAYOUT, encoding="utf-8"))
    walls, exits = L["walls"], L["exits"]

    all_d = dens.ravel()
    vmax = float(np.percentile(all_d[all_d > 0], 95)) if np.any(all_d > 0) else 1.0
    print("vmax(p95):", round(vmax, 3), "| frames:", len(sim_t), flush=True)

    def render(ax, d, w, t, e):
        mask = np.zeros(nz * nx, dtype=np.float32)
        mask[:len(w)] = w[:nz * nx]
        vals = np.zeros(nz * nx, dtype=np.float32)
        vals[:len(d)] = d[:nz * nx]
        img = (vals * (mask > 0)).reshape(nz, nx)
        # 密度层在底(zorder=1,黑底),墙置顶(2),出口最顶(3)
        im = ax.imshow(img, origin="upper", cmap="inferno", vmin=0, vmax=vmax,
                       extent=[ox, ox + nx * cell, oz + nz * cell, oz], zorder=1)
        for wl in walls:
            if abs(wl["from"][0] - wl["to"][0]) < 1e-6:
                x0, x1 = wl["from"][0] - wl["thickness"] / 2, wl["from"][0] + wl["thickness"] / 2
                z0, z1 = sorted((wl["from"][1], wl["to"][1]))
            else:
                z0, z1 = wl["from"][1] - wl["thickness"] / 2, wl["from"][1] + wl["thickness"] / 2
                x0, x1 = sorted((wl["from"][0], wl["to"][0]))
            ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0,
                         facecolor="#9a9a9a", edgecolor="none", zorder=2))
        for ex in exits:
            ax.plot(ex["pos"][0], ex["pos"][1], marker="s", ms=5, color="cyan",
                    mec="black", mew=0.4, zorder=3)
        ax.set_title("t = %.0f s   evacuated = %d / 500" % (t, e), fontsize=9)
        ax.set_xlim(ox, ox + nx * cell)
        ax.set_ylim(oz + nz * cell, oz)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return im

    for i in range(len(sim_t)):
        fig, ax = plt.subplots(figsize=(9, 4.4))
        im = render(ax, dens[i], walk[i], sim_t[i], evac[i])
        fig.colorbar(im, ax=ax, label="density (ped/m$^2$)", shrink=0.85)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "frame_%03d.png" % i), dpi=110)
        plt.close(fig)
        if i % 10 == 0:
            print("rendered", i, flush=True)

    idxs = np.linspace(0, len(sim_t) - 1, min(12, len(sim_t))).astype(int)
    fig, axes = plt.subplots(3, 4, figsize=(16, 8))
    for k, fi in enumerate(idxs):
        render(axes.flat[k], dens[fi], walk[fi], sim_t[fi], evac[fi])
    fig.suptitle("Hongqiao evacuation density sequence (static_nearest, 500 peds)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(OUT_DIR, "overview.png"), dpi=120)
    plt.close(fig)
    print("overview saved", flush=True)

    from PIL import Image
    files = sorted(f for f in os.listdir(OUT_DIR) if f.startswith("frame_"))
    ims = [Image.open(os.path.join(OUT_DIR, f)) for f in files]
    ims[0].save(os.path.join(OUT_DIR, "anim.gif"), save_all=True,
                append_images=ims[1:], duration=350, loop=0)
    print("gif saved,", len(ims), "frames", flush=True)


if __name__ == "__main__":
    main()
