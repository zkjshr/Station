"""区域世界模型训练结果视频:确认集上 预测 vs 真值 密度场演化 MP4。

用途(2026-12-09,对应 2026-12-06 计划"区域热力图和项目既有样式 MP4")
----------------------------------------------------------------------
用最新训练的 regional_field_responder_v3 模型,在 first_touch 确认集
(种子 15/16,seed16 热点位置未见过)上逐时刻渲染:

- 列:当前真值 t | 模型预测 t+h | 真值 t+h | 绝对误差
- 行:seed 15 / seed 16(同一当前时刻对齐)
- 只取模型支持域(static_and_single_event_only)内的单事件干预臂,
  默认 h=2 s(diagnostic 门上 h=0.5 未过,h>=1 通过,见
  runs/regional_field_responder_v3_macmini/first_touch_hotblock_eval/metrics.json)

全部帧来自缓存真实采样时刻,不插值;色标按场景内真值+预测 p95 固定。
零新增训练、零新增采集。

用法
----
    python tools/render_regional_field_video.py \
        --data runs/regional_world_model_v1/cache/first_touch_hotblock_response_v1.npz \
        --model runs/regional_field_responder_v3_macmini/model.pt \
        --events-dir runs/first_touch_hotblock_v1/events \
        --layout runs/collection_sight/layouts_v11s/hot_block.json \
        --out runs/regional_field_responder_v3_macmini/field_evolution_first_touch_hotblock_h2.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))

from station_rl.regional_field_model import predict_regional_fields
from tools.train_regional_field import load_regional_model

FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
EXIT_COLORS = {"exit_e1": "#d62728", "exit_n3": "#1f77b4",
               "exit_s0": "#2ca02c", "exit_w2": "#9467bd"}
FAMILY_TITLES = {
    "time10_single19": "time10_single19(t=10 改 sign_19)",
    "time35_single19": "time35_single19(t=35 改 sign_19)",
    "reverse_single5": "reverse_single5(t=20 改 sign_5)",
    "reverse_covered": "reverse_covered(t=20 改 sign_4)",
    "reverse_w2_n3": "reverse_w2_n3(t=20 改 sign_4)",
    "multi_seq": "multi_seq(t=20/35/50 三牌)",
}


def _setup_font() -> None:
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.family"] = "Hiragino Sans GB"
    plt.rcParams["axes.unicode_minus"] = False


def _load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in raw.files}


def _select_groups(data: dict, families: list[str], horizon: float) -> dict:
    """{(family, seed): {current_t: group}} 仅干预臂、指定期望时域。"""
    selected = {}
    for group in range(len(data["group_source"])):
        family = str(data["family_names"][int(data["group_family"][group])])
        arm = str(data["arm_names"][int(data["group_arm"][group])])
        if family not in families or arm != "intervention":
            continue
        if abs(float(data["group_requested_horizon"][group]) - horizon) > 1e-6:
            continue
        seed = int(data["group_seed"][group])
        t = round(float(data["group_current_t"][group]), 6)
        selected.setdefault((family, seed), {})[t] = group
    return selected


def _grid(data: dict, group: int) -> tuple[int, int, float, float, float]:
    return (int(data["group_grid_nz"][group]), int(data["group_grid_nx"][group]),
            float(data["group_grid_cell"][group]),
            float(data["group_grid_ox"][group]), float(data["group_grid_oz"][group]))


def _density_grid(values: np.ndarray, area: np.ndarray, nz: int, nx: int) -> np.ndarray:
    grid = np.full(nz * nx, np.nan, dtype=np.float64)
    valid = area > 0
    grid[: len(values)][valid[: len(values)]] = values[valid[: len(values)]]
    return grid.reshape(nz, nx)


def _draw_scene(ax, layout: dict, event: dict | None, t: float) -> None:
    for ex in layout["exits"]:
        x0, z0, x1, z1 = ex["zone_rect"]
        color = EXIT_COLORS.get(ex["id"], "#2ca02c")
        ax.add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0,
                                   color=color, alpha=0.45, zorder=3))
        ax.text(ex["pos"][0], ex["pos"][1], ex["id"].replace("exit_", ""),
                ha="center", va="center", fontsize=8, color="#0b3d19", zorder=4)
    hb = layout.get("hot_block")
    if hb:
        x0, z0, x1, z1 = hb["rect"]
        ax.add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False,
                                   edgecolor="#e86a11", lw=1.2, ls="--", zorder=3))
    for sign in layout["signs"]:
        x, z = sign["pos"]
        target = sign["target_exit"]
        if event and sign["id"] == event["sign_id"] and t >= float(event["t"]) - 1e-6:
            target = event["target_exit"]
        color = EXIT_COLORS.get(target, "#7f7f7f")
        is_event = event and sign["id"] == event["sign_id"]
        ax.scatter([x], [z], marker="s", s=90 if is_event else 45,
                   facecolor=color, edgecolor="#ff7f0e" if is_event else "#202020",
                   linewidth=2.2 if is_event else 0.8, zorder=5)


def _frame(data, layout, predictions, family, event, seed_rows, t, horizon,
           model_name, vmax, emax, out_path):
    nz, nx, cell, ox, oz = _grid(data, seed_rows[0][1])
    extent = [ox, ox + nx * cell, oz, oz + nz * cell]
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 10.4))
    fig.subplots_adjust(left=0.07, right=0.90, top=0.86, bottom=0.10,
                        wspace=0.08, hspace=0.16)
    col_titles = [f"当前真值 t", f"模型预测 t+{horizon:g}s",
                  f"真值 t+{horizon:g}s", "绝对误差"]
    stats = []
    for row, (seed, group) in enumerate(seed_rows):
        area = data[f"group_area_{group}"]
        current = data[f"group_current_{group}"][:, -1]
        future = data[f"group_future_{group}"][:, -1]
        pred = predictions[group][:, -1]
        err = np.abs(pred - future)
        panels = [current, pred, future, err]
        for col, values in enumerate(panels):
            ax = axes[row][col]
            grid = _density_grid(values, area, nz, nx)
            cmap = "Reds" if col == 3 else "inferno"
            lim = emax if col == 3 else vmax
            im = ax.imshow(grid, origin="lower", extent=extent, cmap=cmap,
                           vmin=0.0, vmax=lim, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            _draw_scene(ax, layout, event, t)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=13)
        cur_n = float((current * area).sum())
        pred_n = float((pred * area).sum())
        true_n = float((future * area).sum())
        mae = float(err.mean())
        stats.append((seed, cur_n, pred_n, true_n, mae))
        axes[row][0].set_ylabel(f"seed {seed}", fontsize=13)
    event_text = ""
    if event:
        event_text = (f" | 事件 t={float(event['t']):g}s {event['sign_id']} → "
                      f"{event['target_exit']}")
    fig.suptitle(f"{FAMILY_TITLES.get(family, family)} | 干预臂 | h={horizon:g}s | "
                 f"当前 t={t:g}s{event_text}\n模型 {model_name}", fontsize=14)
    for row, (seed, cur_n, pred_n, true_n, mae) in enumerate(stats):
        fig.text(0.015, 0.62 - row * 0.42,
                 f"全场人数\n当前 {cur_n:.0f}\n预测 {pred_n:.0f}\n真值 {true_n:.0f}\n"
                 f"密度MAE {mae:.3f}", fontsize=10, va="center")
    cax1 = fig.add_axes([0.92, 0.30, 0.012, 0.45])
    fig.colorbar(plt.cm.ScalarMappable(cmap="inferno",
                 norm=plt.Normalize(0, vmax)), cax=cax1, label="密度 人/m²")
    cax2 = fig.add_axes([0.92, 0.12, 0.012, 0.14])
    fig.colorbar(plt.cm.ScalarMappable(cmap="Reds",
                 norm=plt.Normalize(0, emax)), cax=cax2, label="误差")
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def _title_card(text_lines, out_path):
    fig = plt.figure(figsize=(15.2, 10.4))
    fig.text(0.5, 0.5, "\n\n".join(text_lines), ha="center", va="center", fontsize=20)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--families", default="time10_single19,reverse_single5,"
                        "reverse_covered,reverse_w2_n3")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    _setup_font()
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    data = _load_cache(args.data)
    layout = json.loads(args.layout.read_text())
    _, model = load_regional_model(args.model)
    model_name = f"{args.model.parent.name}/{args.model.name}"
    selected = _select_groups(data, families, args.horizon)
    group_mask = np.zeros(len(data["group_source"]), dtype=bool)
    for pairs in selected.values():
        for group in pairs.values():
            group_mask[group] = True
    predictions = predict_regional_fields(model, data, group_mask=group_mask)
    print(f"predicted {len(predictions)} groups", flush=True)

    frames: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        counter = 0

        def emit(path: Path, repeat: int = 1) -> None:
            nonlocal counter
            for _ in range(repeat):
                target = tmpdir / f"f{counter:04d}.png"
                if not target.exists():
                    target.write_bytes(path.read_bytes())
                frames.append(target)
                counter += 1

        card = tmpdir / "card_head.png"
        _title_card(["regional_field_responder_v3 训练结果",
                     "first_touch_hotblock 确认集(种子15/16)",
                     f"密度场 预测 vs 真值 | h={args.horizon:g}s | 干预臂",
                     f"模型 {model_name}"], card)
        emit(card, repeat=args.fps)
        for family in families:
            seeds = sorted(seed for (fam, seed) in selected if fam == family)
            if not seeds:
                print(f"skip {family}: no groups", flush=True)
                continue
            event = None
            event_path = args.events_dir / f"{family}.json"
            if event_path.exists():
                events = json.loads(event_path.read_text())
                event = events[0] if events else None
            common_t = sorted(set.intersection(*[
                set(selected[(family, seed)]) for seed in seeds]))
            # 色标:该场景全部帧 真值+预测 的 p95
            dens_values, err_values = [], []
            for seed in seeds:
                for t in common_t:
                    group = selected[(family, seed)][t]
                    area = data[f"group_area_{group}"]
                    future = data[f"group_future_{group}"][:, -1]
                    pred = predictions[group][:, -1]
                    dens_values.append(np.concatenate([future, pred]))
                    err_values.append(np.abs(pred - future))
            vmax = float(np.percentile(np.concatenate(dens_values), 95)) or 1.0
            emax = float(np.percentile(np.concatenate(err_values), 95)) or 1e-3
            card = tmpdir / f"card_{family}.png"
            event_line = (f"事件 t={float(event['t']):g}s {event['sign_id']} → "
                          f"{event['target_exit']}" if event else "无事件")
            _title_card([FAMILY_TITLES.get(family, family), "干预臂 | 种子 "
                         + "/".join(str(s) for s in seeds),
                         event_line, f"帧时刻 {common_t[0]:g}–{common_t[-1]:g}s "
                         f"共 {len(common_t)} 帧(真实采样,不插值)"], card)
            emit(card, repeat=args.fps)
            for t in common_t:
                seed_rows = [(seed, selected[(family, seed)][t]) for seed in seeds]
                frame_path = tmpdir / f"frame_{family}_{t:g}.png"
                _frame(data, layout, predictions, family, event, seed_rows, t,
                       args.horizon, model_name, vmax, emax, frame_path)
                emit(frame_path)
                print(f"frame {family} t={t:g} done", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(args.fps), "-i",
            str(tmpdir / "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "18", "-movflags", "+faststart",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(args.out)],
            check=True, capture_output=True)
    print(f"VIDEO_DONE {args.out} frames={len(frames)}", flush=True)


if __name__ == "__main__":
    main()
