import argparse
from pathlib import Path

from tools.run_sign_content_comparison import collect_scheme


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", required=True)
    parser.add_argument("--wm", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-port", type=int, required=True)
    parser.add_argument("--seeds", default="7,8,9,10,11")
    parser.add_argument("--max-episode-time", type=float, default=900.0)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    schemes = ["static_nearest", "balanced", "rule",
               f"wm_dynamic@{args.wm}", "fork@balanced>static_nearest>8"]
    for scheme in schemes:
        for seed in seeds:
            out = (Path(args.out) / "reverse8/schemes"
                   if scheme.startswith("fork@") else Path(args.out) / "schemes")
            collect_scheme(out, args.layout, "stages/station/station_train.tscn",
                           scheme, seed, 500, 4.0, args.max_episode_time,
                           args.base_port)
            print("COLLECTED_MORE", scheme, seed, flush=True)


if __name__ == "__main__":
    main()
