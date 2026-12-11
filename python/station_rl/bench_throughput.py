"""Throughput benchmark (M3 spec, extended in M5): RL-steps/sec, sim-sec/sec and
physics-frames/sec vs pedestrian count, for M5 cloud-GPU sizing.

Single instance (default, original behavior):
  cd python && python3 -m station_rl.bench_throughput
  cd python && python3 -m station_rl.bench_throughput --counts 200,500

Multi-instance aggregate throughput + speedup vs single (VecEnv, one headless
Godot per instance):
  cd python && python3 -m station_rl.bench_throughput --instances 4
"""
import argparse
import os
import time

import numpy as np

from station_rl.env import StationParallelEnv
from station_rl.vec_env import VecEnv

COUNTS = [200, 500, 1000]


def _time_single(env, count, warmup, steps_per_count):
    """Time steps_per_count RL steps on an already-running single env."""
    env.reset(seed=0, options={"max_pedestrians": count})
    for _ in range(warmup):  # let the cohort fill before timing
        if not env.agents:
            break
        env.step({a: env.action_space(a).sample() for a in env.agents})
    done_steps = 0
    t0 = time.perf_counter()
    for _ in range(steps_per_count):
        if not env.agents:
            break
        env.step({a: env.action_space(a).sample() for a in env.agents})
        done_steps += 1
    dt = time.perf_counter() - t0
    if done_steps == 0 or dt <= 0:
        return None
    return done_steps / dt


def bench(counts=COUNTS, warmup: int = 3, steps_per_count: int = 30,
          base_port: int = 11008) -> dict:
    """Single-instance benchmark. Returns {count: RL-steps/sec}."""
    rates = {}
    # 布局覆盖:STATION_BENCH_LAYOUT=res://...json。默认 None = 场景自带布局,
    # 但 station_train 的默认布局已被改为 model_3dm(0 块牌 → 无 agent 可等)。
    env = StationParallelEnv(
        port=base_port,
        layout_path=os.environ.get("STATION_BENCH_LAYOUT") or None)
    try:
        # 大场景首次烘焙 navmesh 期间 agent 未注册(env.__init__ 只 describe
        # 一次,连接即得)——统一走 env.wait_for_agents(与 VecEnv 共用)。
        env.wait_for_agents()
        print(f"agents ready: {len(env.possible_agents)}", flush=True)
        for n in counts:
            steps_s = _time_single(env, n, warmup, steps_per_count)
            if steps_s is None:
                print(f"n={n}: episode ended during warmup, no measurement")
                continue
            rates[n] = steps_s
            sim_s = steps_s * env.decision_period
            frames_s = sim_s * 60.0
            print(f"n={n}: {steps_s:.1f} RL-steps/s, {sim_s:.1f} sim-s/s, "
                  f"{frames_s:.0f} physics-frames/s")
    finally:
        env.close()
    return rates


def bench_multi(n_instances, counts=COUNTS, warmup: int = 3,
                steps_per_count: int = 30, base_port: int = 11008) -> None:
    """Multi-instance benchmark: single-instance reference, then N-instance
    aggregate throughput and speedup, per pedestrian count."""
    print(f"--- single-instance reference (port {base_port}) ---")
    single = bench(counts, warmup, steps_per_count, base_port)

    print(f"--- {n_instances} instances (ports {base_port}.."
          f"{base_port + n_instances - 1}) ---")
    rng = np.random.default_rng(0)
    venv = VecEnv(n_instances=n_instances, base_port=base_port)
    try:
        n_agents = len(venv.possible_agents)
        for n in counts:
            venv.reset(seed=0, max_pedestrians=n)
            for _ in range(warmup):
                venv.step(rng.integers(0, venv.n_actions,
                                       size=(n_instances, n_agents)))
            done_steps = 0
            t0 = time.perf_counter()
            for _ in range(steps_per_count):
                _, _, dones, _ = venv.step(
                    rng.integers(0, venv.n_actions,
                                 size=(n_instances, n_agents)))
                done_steps += 1
                if dones.any():  # count up to the first episode end, like single
                    break
            dt = time.perf_counter() - t0
            if done_steps == 0 or dt <= 0:
                print(f"n={n}: episode ended during warmup, no measurement")
                continue
            per_inst = done_steps / dt
            agg = per_inst * n_instances
            ref = single.get(n)
            speedup = f", speedup {agg / ref:.2f}x vs single" if ref else ""
            print(f"n={n}: {agg:.1f} aggregate RL-steps/s "
                  f"({per_inst:.1f}/instance x {n_instances}){speedup}")
    finally:
        venv.close()


def main() -> None:
    p = argparse.ArgumentParser(description="M-tier station throughput bench")
    p.add_argument("--instances", type=int, default=1,
                   help="1 = single-instance bench (default); N>1 also measures "
                        "the single-instance reference and reports speedup")
    p.add_argument("--counts", default=",".join(str(c) for c in COUNTS),
                   help="comma-separated pedestrian counts")
    p.add_argument("--steps", type=int, default=30, help="timed steps per count")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--base-port", type=int, default=11008)
    args = p.parse_args()

    counts = [int(c) for c in args.counts.split(",") if c.strip()]
    if args.instances <= 1:
        bench(counts, args.warmup, args.steps, args.base_port)
    else:
        bench_multi(args.instances, counts, args.warmup, args.steps,
                    args.base_port)


if __name__ == "__main__":
    main()
