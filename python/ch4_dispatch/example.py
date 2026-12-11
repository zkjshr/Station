import argparse
import json
from pathlib import Path

from .baselines import make_policy
from .env import DynamicSchedulingEnv


def main():
    parser = argparse.ArgumentParser(description="Run a model-free Godot evacuation scheduling baseline")
    parser.add_argument("--policy", choices=("static", "random", "least_queue"), default="least_queue")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--people", type=int, default=500)
    parser.add_argument("--hot-block", type=int, choices=range(8))
    parser.add_argument("--steps", type=int, default=126)
    parser.add_argument("--layout")
    parser.add_argument("--max-episode-time", type=float, default=252.0)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--port", type=int, default=11008)
    parser.add_argument("--godot-bin")
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    policy = make_policy(args.policy, args.seed)
    with DynamicSchedulingEnv(
            port=args.port, godot_bin=args.godot_bin, layout_path=args.layout,
            max_episode_time=args.max_episode_time, time_scale=args.time_scale,
            headed=args.headed) as env:
        state = env.reset(seed=args.seed, max_pedestrians=args.people, hot_block=args.hot_block)
        total_reward = 0.0
        completed_steps = 0
        for _ in range(args.steps):
            state, reward, done, _ = env.step(policy(state))
            total_reward += reward
            completed_steps += 1
            if done:
                break
    result = {"policy": args.policy, "seed": args.seed, "people": args.people,
              "steps": completed_steps, "total_reward": total_reward, "final_state": state}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
