import argparse
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SANDBOX = REPO / "runs/rvo_sfm_deterministic_20261130/_sandbox"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--out", type=Path, default=REPO / "runs/sign_response_pilot_20261130")
    parser.add_argument("--port", type=int, default=12901)
    parser.add_argument("--sandbox", type=Path, default=DEFAULT_SANDBOX)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.sandbox = args.sandbox.resolve()
    recorder = REPO / "scripts/rl/sign_response_recorder.gd"
    if not recorder.is_file():
        raise FileNotFoundError(f"response recorder missing: {recorder}")
    sys.path.insert(0, str(args.sandbox / "python"))
    import station_rl
    from station_rl import collect_data
    station_rl.__path__.insert(0, str(REPO / "python/station_rl"))
    from station_rl.sign_response import FLIP_ARM, FLIP_T, action_protocol_matches, load_rows
    if not Path(collect_data.__file__).resolve().is_relative_to(args.sandbox):
        raise RuntimeError("collect_data must come from the experimental sandbox")
    layout = args.sandbox / "runs/collection_sight/layouts_v11/hot_block.json"
    if not layout.is_file():
        raise FileNotFoundError(layout)
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    config = {
        "seeds": seeds, "reps": args.reps, "seconds": args.seconds,
        "sample_seconds": 0.5, "flip_t": FLIP_T, "flip_arm": FLIP_ARM,
        "static_arm": "static_nearest", "pedestrians": 500,
        "time_scale": 1.0, "rvo_single_thread": True,
        "sandbox": str(args.sandbox), "layout": str(layout),
        "record_cells": False,
    }
    (args.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    for key in list(os.environ):
        if key.startswith(("WM_", "STATION_")):
            os.environ.pop(key)
    os.environ.update({
        "STATION_GODOT_ARGS": "--script " + str(recorder),
        "STATION_DISABLE_ANIM": "1",
        "STATION_STUCK_REASSIGN": "0",
        "STATION_AVOID": "rvo",
        "WM_RESPONSE_EVERY": "0.5",
        "WM_RESPONSE_MAX_T": str(args.seconds),
    })
    for seed in seeds:
        for rep in range(args.reps):
            for arm, policy in (("static", "static_nearest"), ("flip", FLIP_ARM)):
                directory = args.out / arm
                directory.mkdir(parents=True, exist_ok=True)
                tag = f"seed{seed}_rep{rep}_t{args.seconds:g}"
                jsonl = directory / f"{tag}.jsonl"
                npz = directory / f"{tag}.npz"
                if jsonl.exists() and npz.exists():
                    print("skip", arm, tag, flush=True)
                    continue
                if jsonl.exists() or npz.exists():
                    raise RuntimeError(f"partial output exists: {tag}")
                os.environ["WM_RESPONSE_OUT"] = str(jsonl)
                os.environ["STATION_GODOT_LOG"] = str(directory / f"godot_{tag}.log")
                started = time.time()
                collect_data.collect(
                    str(npz), layout_paths=[str(layout)], episodes_per=1, seed=seed,
                    max_pedestrians=500, base_port=args.port, policies=[policy],
                    T=max(1, int(args.seconds / 2)), n_instances=1, action_repeat=1,
                    record_cells=False, cell="sign_response_pilot",
                    scene_path="stages/station/station_train.tscn", time_scale=1.0,
                    max_episode_time=args.seconds,
                )
                if not jsonl.is_file() or jsonl.stat().st_size == 0:
                    raise RuntimeError(f"response recorder produced no JSONL: {jsonl}")
                rows = load_rows(jsonl)
                print("done", arm, tag, f"rows={len(rows)}", f"{time.time() - started:.1f}s", flush=True)
    for seed in seeds:
        for rep in range(args.reps):
            tag = f"seed{seed}_rep{rep}_t{args.seconds:g}"
            if not action_protocol_matches(args.out / "static" / f"{tag}.npz", args.out / "flip" / f"{tag}.npz"):
                raise RuntimeError(f"invalid static/flip action protocol: {tag}")
    print("SIGN_RESPONSE_COLLECT_DONE", flush=True)


if __name__ == "__main__":
    main()
