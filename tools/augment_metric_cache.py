import argparse

import numpy as np
import torch

from station_rl.episode_metric_head import episode_aux_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--horizon", type=int, default=150)
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    with np.load(args.npz, allow_pickle=True) as archive:
        data = {key: archive[key] for key in archive.files}
    if len(cache["features"]) != len(data["length"]):
        raise ValueError("辅助特征扩展当前要求缓存包含NPZ全部episode")
    aux = np.stack([episode_aux_features(data, episode, args.horizon)
                    for episode in range(len(data["length"]))])
    cache["features"] = torch.cat([
        cache["features"], torch.as_tensor(aux, dtype=cache["features"].dtype)], dim=1)
    cache["aux_protocol"] = "density_grid_width_action_intent_v1"
    torch.save(cache, args.output)
    print("AUX_CACHE", args.output, cache["features"].shape, flush=True)


if __name__ == "__main__":
    main()
