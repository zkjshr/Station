# python/station_rl/train_wm.py
"""Stage A/B/C orchestration runner (spec §6). Stage A trains the world model
offline on the collected dataset; Stage B freezes it and trains MAPPO in
latent imagination (Task 6); Stage C periodically refreshes the model with a
little real data. The SAME MAPPO network class as model-free is reused — only
the data source differs (the headline-fairness invariant, spec §3)."""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch

from station_rl.collect_data import collect, collect_config, data_cache_path
from station_rl.imagine import imagine_collect
from station_rl.layout_encoder import (build_graph, collate_graphs, load_layout,
                                       layout_meta)
from station_rl.layout_gen import generate_variants, split_heldout
from station_rl.mappo import MAPPO
from station_rl.state_encoder import parse_obs
from station_rl.world_model import WorldModel, unroll_loss
from station_rl.validate_wm import (divergence_record, h_star, stage0_metrics,
                                    stage1_openloop, stage2_imagination_bias,
                                    stage2_matched_bias, stage2_ranking,
                                    stage4_layout_generalization)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_BASE_LAYOUT = os.path.join(REPO_ROOT, "stages/station/station_layout.json")
# 权重重配(plan 2026-08-15 §3 P1):v 降权(rtg 尺度大、易主导),c 降权(它是
# 坍缩的诱因),新增 inv(逆动力学)与 var(VICReg 方差铰链)。置 0 即回退旧行为。
LAMBDAS = {"r": 1.0, "v": 0.5, "d": 0.1, "c": 0.5, "inv": 1.0, "var": 1.0}



# ------------------------------------------------------------------ stage A
def _subset_batch(data, rows):
    """Row subset of a full wm batch, re-collating the graphs from the
    per-layout cache. Rows-indexing the pre-offset edge_index would point at
    the wrong nodes (see load_wm_batch docstring), so graphs are rebuilt."""
    rows = torch.as_tensor(rows)
    gs = [data["graphs"][int(li)] for li in data["layout_idx"][rows].tolist()]
    nodes, ei, et, ew, mask = collate_graphs(gs)
    if data.get("zero_layout"):
        mask = np.zeros_like(mask)
    return {"scalars": data["scalars"][rows],
            "entities": data["entities"][rows],
            "ent_mask": data["ent_mask"][rows],
            "actions": data["actions"][rows],
            "rewards": data["rewards"][rows],
            "dones": data["dones"][rows],
            "nodes": torch.as_tensor(nodes),
            "edge_index": torch.as_tensor(ei),
            "edge_type": torch.as_tensor(et),
            "edge_weight": torch.as_tensor(ew),
            "layout_mask": torch.as_tensor(mask)}


def train_world_model(wm, data, epochs, k, lambdas, lr, steps=None,
                      batch_rows=8, seed=0, log_every=None):
    """Stage A. Two modes:
      - legacy (steps=None): ONE full-batch gradient step per `epochs` — this
        is 30 total updates at the default, which is what collapsed the model
        to a constant predictor (plan 2026-08-15 §1).
      - minibatch (steps=N): N shuffled-minibatch updates. Gradient noise plus
        orders of magnitude more updates; this is the P0 diagnostic path.
    `hist` is subsampled to log_every to keep long runs' metrics small."""
    opt = torch.optim.Adam(wm.parameters(), lr=lr)
    hist = {"loss": [], "l_r": [], "l_c": [], "l_v": [], "l_d": [],
            "l_inv": [], "l_var": []}
    wm.train()
    if steps is None:
        n_iter, sampler = epochs, None
    else:
        n_iter = steps
        B = data["scalars"].shape[0]
        bs = min(batch_rows, B)
        rng = np.random.default_rng(seed)
        sampler = lambda: rng.choice(B, size=bs, replace=False)
    log_every = log_every or max(1, n_iter // 500)
    for it in range(n_iter):
        batch = data if sampler is None else _subset_batch(data, sampler())
        out = unroll_loss(wm, batch, k, lambdas)
        opt.zero_grad(); out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 10.0)
        opt.step()
        if it % log_every == 0 or it == n_iter - 1:
            for key in hist:
                v = out.get(key)
                hist[key].append(float(v.detach()) if torch.is_tensor(v) else float(v))
    return hist


# ------------------------------------------------------------ data loading
def load_wm_batch(npz_path, k, layout_filter=None, zero_layout=False):
    """npz episode dataset -> world-model batch dict (torch tensors), same keys
    as the Task-4 batch. Hard rules (ledger):
      - `length` is respected: padded steps never enter the batch — episodes
        with length < k+1 are dropped and every sequence is cut to the
        shortest selected episode (unroll_loss only reads the first k steps).
      - joint actions reduce to the agent-0 macro action when n_agents > 1.
    Graphs are per-layout (topo variants differ in node count/edges): the
    selected episodes' graphs are collated once here for the full batch, and
    the raw per-layout graphs ride along in "graphs" so minibatch consumers
    (_subset_init) can re-collate a row subset — rows-indexing a pre-batched
    edge_index would point at the wrong nodes."""
    d = np.load(npz_path)
    meta = json.load(open(npz_path.replace(".npz", "") + ".meta.json"))
    layouts, metas = meta["layouts"], meta["metas"]
    length, lidx = d["length"], d["layout_idx"]
    sel = [i for i in range(len(length))
           if (layout_filter is None or int(lidx[i]) in layout_filter)
           and int(length[i]) >= k + 1]
    if not sel:
        raise ValueError(f"no episodes with length >= {k + 1} in {npz_path}")
    T_use = int(min(int(length[i]) for i in sel))

    cache = {}

    def graph(li):
        if li not in cache:
            lay = load_layout(layouts[li])
            cache[li] = (lay, build_graph(lay))
        return cache[li]

    S, E, M, A, R, Dn, LI = [], [], [], [], [], [], []
    graphs = []
    for i in sel:
        li = int(lidx[i])
        lay, g = graph(li)
        s_ep, e_ep, m_ep = [], [], []
        for t in range(T_use + 1):
            s, e, m = parse_obs(d["obs"][i, t], metas[li], lay)
            s_ep.append(s); e_ep.append(e); m_ep.append(m)
        a = np.asarray(d["actions"][i])
        a = a[:, 0] if a.ndim == 2 else a  # joint -> agent-0 macro action
        S.append(np.stack(s_ep)); E.append(np.stack(e_ep)); M.append(np.stack(m_ep))
        A.append(a[:T_use].astype(np.int64))
        R.append(d["rewards"][i, :T_use]); Dn.append(d["dones"][i, :T_use])
        graphs.append(g)
        LI.append(li)
    nodes, ei, et, ew, mask = collate_graphs(graphs)
    if zero_layout:
        mask = np.zeros_like(mask)  # off -> c = 0 (masked sum-pool)
    R = np.stack(R)
    # Reward scaling (EfficientZero-style): at 1000 peds rewards hit ~24/step
    # and rtg ~800; unscaled, the value loss swamps consistency/reward losses
    # and the unroll diverges. Linear, so rtg scales along. Consumers that
    # need real units (stage-2 bias) multiply back by reward_scale.
    reward_scale = float(max(1.0, np.abs(R).max()))
    return {"scalars": torch.as_tensor(np.stack(S)),
            "entities": torch.as_tensor(np.stack(E)),
            "ent_mask": torch.as_tensor(np.stack(M)),
            "actions": torch.as_tensor(np.stack(A), dtype=torch.long),
            "rewards": torch.as_tensor(R / reward_scale, dtype=torch.float32),
            "dones": torch.as_tensor(np.stack(Dn), dtype=torch.float32),
            "nodes": torch.as_tensor(nodes),
            "edge_index": torch.as_tensor(ei),
            "edge_type": torch.as_tensor(et),
            "edge_weight": torch.as_tensor(ew),
            "layout_mask": torch.as_tensor(mask),
            "layout_idx": torch.as_tensor(np.array(LI), dtype=torch.long),
            "graphs": {li: cache[li][1] for li in cache},
            "zero_layout": zero_layout,
            "reward_scale": reward_scale}


def ensure_layouts(layouts_dir, base_layout, n_layouts, seed=0, topo=False):
    """Return n_layouts variant paths under layouts_dir, generating them from
    the base station layout on first use. A `.topo` marker records the
    topology mode; a mismatch (or too few variants) forces regeneration so
    topo and non-topo layouts are never silently mixed."""
    os.makedirs(layouts_dir, exist_ok=True)
    marker = os.path.join(layouts_dir, ".topo")
    want = "1" if topo else "0"
    have = open(marker).read().strip() if os.path.exists(marker) else None
    paths = sorted(glob.glob(os.path.join(layouts_dir, "layout_v*.json")))
    if have != want or len(paths) < n_layouts:
        for old in paths:
            os.remove(old)
        paths = generate_variants(base_layout, n_layouts, seed, layouts_dir,
                                  topo=topo)
        open(marker, "w").write(want)
    # absolute: the Godot process cwd is the repo root, so relative paths
    # would resolve wrong at launch and yield a zero-agent env.
    return [os.path.abspath(p) for p in paths[:n_layouts]]


# ------------------------------------------------------------------ stage B
class ZedPolicy:
    """One policy, two input spaces: a raw env obs is encoded to z and fed to
    the inner latent MAPPO; a z-dim obs (imagination) passes straight through.
    Lets run_proof.evaluate and imagine_collect share ONE object, so stage-2
    compares the same policy in both worlds. Size-based dispatch is safe while
    raw obs_size != z_dim (28 vs 64 on the M-tier layouts)."""

    def __init__(self, wm, meta, layout, raw_size, inner):
        self.__dict__.update(wm=wm, meta=meta, layout=layout,
                             raw_size=raw_size, inner=inner)

    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape[-1] == self.raw_size:
            s, e, m = parse_obs(obs, self.meta, self.layout)
            with torch.no_grad():
                z = self.wm.encode_state(torch.as_tensor(s).unsqueeze(0),
                                         torch.as_tensor(e).unsqueeze(0),
                                         torch.as_tensor(m).unsqueeze(0))
            obs = z[0].numpy()
        return self.inner.act(obs)

    def __getattr__(self, name):  # gamma/lam/compute_gae delegate to inner
        return getattr(self.__dict__["inner"], name)


def _subset_init(wm, data, rows):
    rows = torch.as_tensor(rows)
    init = {"scalars": data["scalars"][rows, 0],
            "entities": data["entities"][rows, 0],
            "ent_mask": data["ent_mask"][rows, 0]}
    # per-minibatch collate from the per-layout graph cache: rows-subsetting
    # the full batch's pre-offset edge_index would reference wrong nodes.
    gs = [data["graphs"][int(li)] for li in data["layout_idx"][rows].tolist()]
    nodes, ei, et, ew, mask = collate_graphs(gs)
    if data.get("zero_layout"):
        mask = np.zeros_like(mask)
    with torch.no_grad():
        c = wm.encode_layout(torch.as_tensor(nodes), torch.as_tensor(ei),
                             torch.as_tensor(et), torch.as_tensor(ew),
                             torch.as_tensor(mask))
    return init, c


def train_in_imagination(wm, data, n_agents, rounds, horizon, batch_rows=16,
                         seed=0, gamma=0.99, lam=0.95):
    """Stage B: frozen wm, MAPPO trained purely in latent imagination.
    The imagination MAPPO is a SEPARATE instance with obs_size = z_dim — never
    mix these (B,H,z) batches with real (T,obs) batches in one instance.
    Batches are flattened (B,H,X)->(B*H,X) instance-major before update."""
    policy = MAPPO(obs_size=wm.z_dim, n_agents=n_agents,
                   n_actions=wm.n_actions, seed=seed)
    rng = np.random.default_rng(seed)
    hist = []
    B = data["scalars"].shape[0]
    for _ in range(rounds):
        init, c = _subset_init(wm, data, rng.integers(0, B, size=batch_rows))
        batch = imagine_collect(wm, policy, init, c, horizon, gamma, lam)
        flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in batch.items()}
        hist.append(policy.update(flat))
    return policy, hist


# --------------------------------------------------------------------- CLI
def _meanstd(xs):
    return {"mean": float(np.mean(xs)), "std": float(np.std(xs))}


def run_seed(args, seed, paths, train_paths, heldout_paths):
    rec = {"seed": seed}
    cfg = collect_config(paths, args.episodes_per, seed, args.pedestrians,
                         tuple(args.policies.split(",")),
                         action_repeat=args.action_repeat)
    npz_path = data_cache_path(args.out, "data_seed", cfg)
    if args.collect or not os.path.exists(npz_path):
        collect(npz_path, paths, args.episodes_per, seed,
                max_pedestrians=args.pedestrians, base_port=args.base_port,
                policies=tuple(args.policies.split(",")),
                action_repeat=args.action_repeat)
    if not (args.train or args.imagine):
        return rec

    meta = json.load(open(npz_path.replace(".npz", "") + ".meta.json"))
    abs_train = {os.path.abspath(p) for p in train_paths}
    abs_held = {os.path.abspath(p) for p in heldout_paths}
    train_idx = {i for i, p in enumerate(meta["layouts"])
                 if os.path.abspath(p) in abs_train}
    held_idx = {i for i, p in enumerate(meta["layouts"])
                if os.path.abspath(p) in abs_held}
    n_actions = meta["metas"][0]["n_exits"]
    n_agents = max(1, meta["metas"][0]["n_signs"])
    zero_layout = args.layout == "off"
    lambdas = dict(LAMBDAS, c=LAMBDAS["c"] if args.consistency == "on" else 0.0)

    data = load_wm_batch(npz_path, k=args.k, layout_filter=train_idx,
                         zero_layout=zero_layout)
    torch.manual_seed(seed)
    wm = WorldModel(n_actions=n_actions)
    wm.reward_scale = float(data["reward_scale"])  # stage-2 un-scales with this
    ckpt = os.path.join(args.out, f"wm_seed{seed}.pt")
    rec["stage0_pre"] = stage0_metrics(wm, data)
    if args.train:
        hist = train_world_model(wm, data, args.epochs, args.k, lambdas, args.lr)
        torch.save(wm.state_dict(), ckpt)
        rec["wm_loss_first"], rec["wm_loss_last"] = hist["loss"][0], hist["loss"][-1]
    elif os.path.exists(ckpt):
        wm.load_state_dict(torch.load(ckpt, weights_only=True))
    rec["stage0_post"] = stage0_metrics(wm, data)
    div = divergence_record(wm, data, args.k)
    rec["divergence"] = div
    with open(os.path.join(args.out, f"divergence_seed{seed}.json"), "w") as f:
        json.dump(div, f)
    try:  # best-effort plot; matplotlib is optional
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(); plt.plot(div["curve"])
        plt.xlabel("macro step"); plt.ylabel("latent MSE (A vs B)")
        plt.title(f"dual-trajectory divergence seed={seed}")
        plt.savefig(os.path.join(args.out, f"divergence_seed{seed}.png"),
                    dpi=120, bbox_inches="tight")
        plt.close()
    except ImportError:
        rec["divergence_plot"] = "skipped: matplotlib unavailable"
    ol = stage1_openloop(wm, data)
    rec["stage1"] = {str(kk): v for kk, v in ol.items()}
    rec["h_star"] = h_star(ol)
    if held_idx:
        hb = load_wm_batch(npz_path, k=args.k, layout_filter=held_idx,
                           zero_layout=zero_layout)
        rec["stage4"] = stage4_layout_generalization(wm, {"heldout": hb})

    if args.imagine:
        policy, ihist = train_in_imagination(wm, data, n_agents, args.rounds,
                                             args.horizon,
                                             batch_rows=args.batch_rows,
                                             seed=seed)
        torch.save({"actor": policy.actor.state_dict(),
                    "critic": policy.critic.state_dict()},
                   os.path.join(args.out, f"policy_z_seed{seed}.pt"))
        rec["imagine_rounds"] = len(ihist)
        # Stage 2: same policy, real vs imagination, on the first train layout.
        from station_rl.vec_env import VecEnv  # deferred: launches Godot
        lay = train_paths[0]
        zed = ZedPolicy(wm, layout_meta(load_layout(lay)), load_layout(lay),
                        int(np.load(npz_path)["obs_size"]), policy)
        init, c = _subset_init(wm, data, range(min(8, data["scalars"].shape[0])))
        venv = VecEnv(n_instances=1, base_port=args.base_port, layout_path=lay)
        try:
            rec["stage2"] = stage2_imagination_bias(
                wm, zed, c, venv, init, args.eval_episodes, args.horizon,
                max_pedestrians=args.pedestrians)
            rec["stage2_matched"] = stage2_matched_bias(
                wm, zed, c, venv, init, args.eval_episodes, args.horizon,
                max_pedestrians=args.pedestrians)
            from station_rl.collect_data import ProbePolicy, RandomPolicy
            # mappo_z MUST be the ZedPolicy wrapper, not the raw latent MAPPO:
            # the real-env side feeds raw obs, which only zed encodes to z
            # (zed passes z straight through on the imagination side — same
            # inner policy both worlds).
            rank_pols = {"random": RandomPolicy(n_agents, wm.n_actions, seed),
                         "probe": ProbePolicy(n_agents, wm.n_actions, seed=seed),
                         "mappo_z": zed}
            rec["stage2_ranking"] = stage2_ranking(
                wm, rank_pols, c, venv, init, args.eval_episodes, args.horizon,
                max_pedestrians=args.pedestrians)
        finally:
            venv.close()

    if args.refresh:  # stage C: small real-data refresh of the frozen wm
        fresh = os.path.join(args.out, f"refresh_seed{seed}.npz")
        collect(fresh, train_paths, max(1, args.episodes_per // 2), seed + 777,
                max_pedestrians=args.pedestrians, base_port=args.base_port,
                action_repeat=args.action_repeat)  # 与 stage A 同窗口,不混
        d2 = load_wm_batch(fresh, k=args.k, zero_layout=zero_layout)
        h2 = train_world_model(wm, d2, max(1, args.epochs // 6), args.k,
                               lambdas, args.lr)
        rec["stage_c"] = {"loss_first": h2["loss"][0], "loss_last": h2["loss"][-1],
                          "stage0": stage0_metrics(wm, d2)}
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description="M5b stage A/B/C orchestration")
    p.add_argument("--layouts", default="runs/m5b_layouts",
                   help="dir of layout variants; generated if missing")
    p.add_argument("--base-layout", default=DEFAULT_BASE_LAYOUT)
    p.add_argument("--topo", action="store_true",
                   help="layout_gen 拓扑扰动(空间 split)")
    p.add_argument("--n-layouts", type=int, default=3)
    p.add_argument("--heldout", type=int, default=1)
    p.add_argument("--episodes-per", type=int, default=4)
    p.add_argument("--policies", default="random,rule",
                   help="comma-separated collect policies (spec §7: layouts x policies x seeds)")
    p.add_argument("--pedestrians", type=int, default=1000)
    p.add_argument("--action-repeat", type=int, default=1,
                   help="宏决策步:每 N 个 env 步一次决策(窗口修复,B1)")
    p.add_argument("--horizon", type=int, default=10, choices=(5, 10, 20, 50))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--k", type=int, default=8, help="unroll steps (stage A)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rounds", type=int, default=5, help="imagination rounds (stage B)")
    p.add_argument("--batch-rows", type=int, default=16)
    p.add_argument("--eval-episodes", type=int, default=2)
    p.add_argument("--out", default="runs/m5b")
    p.add_argument("--base-port", type=int, default=11008)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--imagine", action="store_true")
    p.add_argument("--refresh", action="store_true", help="stage C refresh")
    p.add_argument("--compare", action="store_true",
                   help="run compare_mb_mf afterwards (headline ablation)")
    # ablation switches (paper ablation chapter)
    p.add_argument("--layout", choices=("on", "off"), default="on",
                   help="off -> layout embedding c zeroed")
    p.add_argument("--consistency", choices=("on", "off"), default="on")
    p.add_argument("--decoder", choices=("none", "light"), default="none")
    args = p.parse_args()
    if args.decoder == "light":
        raise NotImplementedError(
            "M5b world model has no observation decoder by design (spec "
            "decision: low-dim structured state); 'light' reserved for M6+")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    paths = ensure_layouts(args.layouts, args.base_layout, args.n_layouts,
                           topo=args.topo)
    train_paths, heldout_paths = split_heldout(paths, args.heldout)
    print(f"layouts: train={train_paths} heldout={heldout_paths}")

    records = []
    metrics_path = os.path.join(args.out, "metrics.jsonl")
    with open(metrics_path, "a") as fh:
        for seed in range(args.seeds):
            rec = run_seed(args, seed, paths, train_paths, heldout_paths)
            records.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            s0 = rec.get("stage0_post", {})
            print(f"seed {seed}: stage0={s0} h_star={rec.get('h_star')}")

    if records and "stage0_post" in records[0]:
        summary = {
            "stage0_pre": {k: _meanstd([r["stage0_pre"][k] for r in records])
                           for k in records[0]["stage0_pre"]},
            "stage0_post": {k: _meanstd([r["stage0_post"][k] for r in records])
                            for k in records[0]["stage0_post"]},
            "h_star": _meanstd([r["h_star"] for r in records]),
            "n_seeds": len(records),
        }
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))

    if args.compare:
        from station_rl.compare_mb_mf import run_compare
        run_compare(args)
    print(f"metrics: {metrics_path}")


if __name__ == "__main__":
    main()
