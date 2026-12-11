"""同训练布局的标识显示内容对照采集与汇总。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from station_rl.collect_data import collect
from station_rl.hongqiao_design import episode_metrics, same_initial_state
from station_rl.layout_encoder import layout_meta, load_layout

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT = ROOT / "runs/collection_v2/mesh_layout.json"
DEFAULT_SCENE = "stages/station/station_train.tscn"
DEFAULT_WM = ROOT / "runs/collection_v2/models_zs4aug_scalegate_s42/checkpoint_it20000.pt"
T_CRITICAL_BY_DF = {
    1: 12.706204736, 2: 4.302652730, 3: 3.182446305,
    4: 2.776445105, 5: 2.570577636, 6: 2.446911851,
    7: 2.364624252, 8: 2.306004135, 9: 2.262157163,
    10: 2.228138852, 11: 2.200985160, 12: 2.178812830,
    13: 2.160368656, 14: 2.144786688, 15: 2.131449546,
    16: 2.119905299, 17: 2.109815578, 18: 2.100922040,
    19: 2.093024054, 20: 2.085963447, 21: 2.079613845,
    22: 2.073873068, 23: 2.068657610, 24: 2.063898562,
    25: 2.059538553, 26: 2.055529439, 27: 2.051830516,
    28: 2.048407142, 29: 2.045229642, 30: 2.042272456,
}
T_CRITICAL = T_CRITICAL_BY_DF[4]


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def comparison_protocol(layout_path, scene, scheme, seed, max_ped,
                        time_scale=4.0, max_episode_time=900.0):
    layout = os.path.abspath(os.fspath(layout_path))
    scene = os.fspath(scene)
    scene_path = scene if os.path.isabs(scene) else str(ROOT / scene)
    dynamic = scheme.startswith("wm_dynamic@")
    checkpoint = os.path.abspath(scheme.split("@", 1)[1]) if dynamic else None
    return {
        "protocol_version": 1,
        "layout": layout, "layout_sha256": _file_sha256(layout),
        "scene": scene, "scene_sha256": _file_sha256(scene_path),
        "scheme": scheme, "seed": int(seed), "max_pedestrians": int(max_ped),
        "time_scale": float(time_scale),
        "max_episode_time": float(max_episode_time),
        "action_repeat": 3, "cell": "eval_only",
        "replan_macro_steps": 4 if dynamic else None,
        "wm_horizon_macro_steps": 10 if dynamic else None,
        "wm_checkpoint": checkpoint,
        "wm_checkpoint_sha256": _file_sha256(checkpoint) if dynamic else None,
    }


def _stamp_protocol(meta_path, layout_path, scene, scheme, seed, max_ped,
                    time_scale, max_episode_time):
    path = Path(meta_path)
    meta = json.loads(path.read_text())
    meta["comparison_protocol"] = comparison_protocol(
        layout_path, scene, scheme, seed, max_ped, time_scale, max_episode_time)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def ci95(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        raise ValueError("ci95 至少需要一个样本")
    mean = float(values.mean())
    if len(values) == 1:
        return {"mean": mean, "median": mean, "sample_sd": None,
                "df": 0, "t_critical": None, "ci95": None,
                "raw": values.tolist()}
    df = len(values) - 1
    if df not in T_CRITICAL_BY_DF:
        raise ValueError("ci95 暂支持 2–31 个样本")
    critical = T_CRITICAL_BY_DF[df]
    sd = float(values.std(ddof=1))
    half = critical * sd / np.sqrt(len(values))
    return {"mean": mean, "median": float(np.median(values)),
            "sample_sd": sd, "df": df, "t_critical": critical,
            "ci95": [mean - half, mean + half], "raw": values.tolist()}


def threshold_statistics(values):
    raw = list(values)
    numeric = [float(v) for v in raw if isinstance(v, (int, float))]
    if len(numeric) == len(raw):
        out = ci95(numeric)
    else:
        out = {"mean": None, "median": None, "sample_sd": None,
               "df": None, "t_critical": None, "ci95": None}
    out["raw"] = raw
    out["n_complete"] = len(numeric)
    out["n_censored"] = len(raw) - len(numeric)
    return out


def expected_meta(layout_path, scheme, seed, max_ped, scene=DEFAULT_SCENE,
                  time_scale=4.0, max_episode_time=900.0):
    layout = os.path.abspath(os.fspath(layout_path))
    return {"layouts": [layout],
            "metas": [layout_meta(load_layout(layout))],
            "policies": [scheme],
            "config": {"layouts": [layout], "episodes_per": 1, "seed": int(seed),
                       "max_pedestrians": int(max_ped), "policies": [scheme],
                       "T": 200, "action_repeat": 3},
            "cell": "eval_only",
            "comparison_protocol": comparison_protocol(
                layout, scene, scheme, seed, max_ped, time_scale, max_episode_time)}


def assert_matches_expected(meta_path, layout_path, scheme, seed, max_ped,
                            scene=DEFAULT_SCENE, time_scale=4.0,
                            max_episode_time=900.0):
    expected = expected_meta(layout_path, scheme, seed, max_ped, scene,
                             time_scale, max_episode_time)
    actual = json.loads(Path(meta_path).read_text())
    if actual != expected:
        raise ValueError(f"meta 与本次协议不一致: {meta_path}")


def collect_scheme(outdir, layout, scene, scheme, seed, max_ped, time_scale,
                   max_episode_time, base_port):
    layout = os.path.abspath(os.fspath(layout))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = scheme.split("@", 1)[0]
    npz = outdir / f"{name}_s{seed}.npz"
    if npz.exists():
        assert_matches_expected(npz.with_suffix(".meta.json"), layout, scheme, seed,
                                max_ped, scene, time_scale, max_episode_time)
        return npz
    collect(str(npz), layout_paths=[layout], episodes_per=1, seed=seed,
            max_pedestrians=max_ped, base_port=base_port, policies=[scheme], T=200,
            n_instances=1, action_repeat=3, record_cells=True, cell="eval_only",
            scene_path=scene, time_scale=time_scale,
            max_episode_time=max_episode_time)
    _stamp_protocol(npz.with_suffix(".meta.json"), layout, scene, scheme, seed,
                    max_ped, time_scale, max_episode_time)
    assert_matches_expected(npz.with_suffix(".meta.json"), layout, scheme, seed,
                            max_ped, scene, time_scale, max_episode_time)
    return npz


def summarize_schemes(outdir, schemes, seeds, layout=DEFAULT_LAYOUT,
                      scene=DEFAULT_SCENE, max_ped=500, time_scale=4.0,
                      max_episode_time=900.0):
    outdir = Path(outdir)
    output = {"schemes": {}}
    pairing = {}
    records_by_scheme = {}
    for scheme in schemes:
        records = []
        for seed in seeds:
            path = outdir / "schemes" / f"{scheme.split('@', 1)[0]}_s{seed}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            assert_matches_expected(path.with_suffix(".meta.json"), layout, scheme,
                                    seed, max_ped, scene, time_scale, max_episode_time)
            with np.load(path, allow_pickle=True) as data:
                length = int(data["length"][0])
                metrics = episode_metrics(data["cells_raster"][0, :length + 1],
                                          data["cells_exits"][0, :length + 1],
                                          max_ped=max_ped, macro_seconds=6)
            records.append({"seed": seed, "npz": str(path.resolve()), "metrics": metrics})
        records_by_scheme[scheme] = records
        output["schemes"][scheme] = {
            "per_seed": records,
            "statistics": {
                key: ci95([r["metrics"][key] for r in records])
                for key in ("final_people", "final_ratio", "max_queue_people",
                            "max_density", "exposure_gt2_people_seconds",
                            "exit_hhi", "remaining_people_estimate")
            },
        }
        output["schemes"][scheme]["thresholds"] = {
            key: threshold_statistics([r["metrics"][key] for r in records])
            for key in ("time_to_50", "time_to_80", "time_to_90")
        }
    reference = {
        row["seed"]: row for row in records_by_scheme["static_nearest"]
    }
    for scheme, records in records_by_scheme.items():
        for other in records:
            baseline = reference[other["seed"]]
            key = f"{scheme}:seed{other['seed']}"
            pairing[key] = {"baseline": baseline["npz"], "other": other["npz"],
                            "same_initial_state": same_initial_state(
                                [baseline["npz"], other["npz"]])}
    if not all(item["same_initial_state"] for item in pairing.values()):
        raise RuntimeError("方案间初始状态不一致，停止配对比较")
    (outdir / "pairing.json").write_text(
        json.dumps(pairing, ensure_ascii=False, indent=1))
    return output


def load_wm_traces(outdir, schemes, seeds):
    outdir = Path(outdir)
    traces = []
    for scheme in schemes:
        if not scheme.startswith("wm_dynamic@"):
            continue
        for seed in seeds:
            path = outdir / "schemes" / f"wm_dynamic_s{seed}.wm_choices.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            records = json.loads(path.read_text())
            if len(records) != 1:
                raise ValueError(f"WM trace 应恰好一条 episode: {path}")
            trace = records[0]
            if trace.get("scheme") != scheme:
                raise ValueError(f"WM trace scheme 不一致: {path}")
            if int(trace.get("seed", -1)) != int(seed):
                raise ValueError(f"WM trace seed 不一致: {path}")
            choices = trace.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"WM trace 缺少重选记录: {path}")
            steps = [int(choice["macro_step"]) for choice in choices]
            if steps != list(range(0, 4 * len(choices), 4)):
                raise ValueError(f"WM trace 重选宏步不连续: {path}")
            traces.append(trace)
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    parser.add_argument("--scene", default=DEFAULT_SCENE)
    parser.add_argument("--wm", default=str(DEFAULT_WM))
    parser.add_argument("--skip-wm", action="store_true")
    parser.add_argument("--seeds", default="0,5,17,42,888")
    parser.add_argument("--max-ped", type=int, default=500)
    parser.add_argument("--time-scale", type=float, default=4.0)
    parser.add_argument("--max-episode-time", type=float, default=900.0)
    parser.add_argument("--base-port", type=int, default=11600)
    parser.add_argument("--out", default=str(ROOT / "runs/sign_content_comparison/summary.json"))
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        raise SystemExit("至少一个环境种子")
    outdir = Path(args.out).parent
    schemes = ["static_nearest", "balanced", "rule"]
    if not args.skip_wm:
        schemes.append(f"wm_dynamic@{Path(args.wm).resolve()}")
    if not args.summarize_only:
        for scheme in schemes:
            for seed in seeds:
                path = collect_scheme(outdir / "schemes", args.layout, args.scene,
                                      scheme, seed, args.max_ped, args.time_scale,
                                      args.max_episode_time, args.base_port)
                print("COLLECTED", scheme, seed, path, flush=True)
    out = summarize_schemes(outdir, schemes, seeds, args.layout, args.scene,
                            args.max_ped, args.time_scale, args.max_episode_time)
    out["protocol"] = {
        "layout": str(Path(args.layout).resolve()), "scene": args.scene,
        "seeds": seeds, "max_pedestrians": args.max_ped,
        "time_scale": args.time_scale, "max_episode_time": args.max_episode_time,
        "action_repeat": 3, "cell": "eval_only",
        "wm": str(Path(args.wm).resolve()) if not args.skip_wm else None,
        "replan_macro_steps": 4, "wm_horizon_macro_steps": 10,
    }
    traces = load_wm_traces(outdir, schemes, seeds)
    (outdir / "wm_candidates.json").write_text(
        json.dumps(traces, ensure_ascii=False, indent=1))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("SUMMARY_DONE", args.out)


if __name__ == "__main__":
    main()
