from pathlib import Path

import torch


def average_state_dicts(first, second):
    if set(first) != set(second):
        raise ValueError("两个 checkpoint 的 state_dict 键集合不一致")
    return {
        key: ((first[key] + second[key]) * 0.5
              if first[key].is_floating_point() else second[key].clone())
        for key in first
    }


def average_checkpoint_files(first_path, second_path, output_path):
    first = torch.load(first_path, map_location="cpu", weights_only=False)
    second = torch.load(second_path, map_location="cpu", weights_only=False)
    out = dict(second)
    out["state_dict"] = average_state_dicts(first["state_dict"], second["state_dict"])
    out["weight_average"] = {
        "method": "two_files", "sources": [str(first_path), str(second_path)],
        "weights": [0.5, 0.5],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output_path)
    return out
