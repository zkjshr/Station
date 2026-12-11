import numpy as np
import torch

from station_rl.spatial_temporal_model import build_spatial_temporal_model
from station_rl.online_rollout import rollout_step


def least_squares_scale(predicted, actual, lower=0.25, upper=2.0):
    predicted = np.asarray(predicted, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    denominator = float(np.square(predicted).sum())
    if denominator <= 1e-12:
        return 1.0
    scale = float(np.dot(predicted, actual) / denominator)
    return float(np.clip(scale, lower, upper))


def fit_evacuation_scale(model, data, steps_data, mean, std, device="cpu"):
    model.eval()
    model.set_evac_scale(np.ones(model.n_exits))
    predicted, actual = [], []
    with torch.no_grad():
        for indices in _batch_groups(data["group"]):
            group = int(data["group"][indices[0]])
            initial = steps_data.get(group)
            if initial is None or int(initial["steps"]) != 4:
                continue
            targets = [*initial["intermediates"], {"evac_target": data["evac_target"][indices]}]
            state = initial
            for target in targets:
                previous = np.asarray(state["cells"]["exits"], dtype=np.float32)[:, 4].copy()
                state = rollout_step(model, state, mean, std, initial.get("events", ()), 0.5, device)
                predicted.append((np.asarray(state["cells"]["exits"])[:, 4] - previous) * 500.0)
                target_evac = np.asarray(target["evac_target"], dtype=np.float32)
                if target_evac.ndim > 1:
                    target_evac = target_evac[0]
                actual.append(target_evac * 500.0)
    if not predicted:
        raise ValueError("no complete four-step validation groups")
    predicted = np.stack(predicted)
    actual = np.stack(actual)
    return np.asarray([
        least_squares_scale(predicted[:, index], actual[:, index])
        for index in range(predicted.shape[1])
    ], dtype=np.float32)


def apply_checkpoint_evac_scale(model, saved):
    if "evac_scale" in saved:
        model.set_evac_scale(saved["evac_scale"])


def calibrate_checkpoint(model_path, out_path, data, steps_data, device="cpu"):
    saved = torch.load(model_path, map_location="cpu", weights_only=True)
    model = build_spatial_temporal_model(
        len(saved["feature_names"]), hidden=saved["config"]["hidden"],
        architecture=saved["config"].get("architecture", "spatial_temporal"))
    model.load_state_dict(saved["state_dict"])
    scale = fit_evacuation_scale(model, data, steps_data, saved["mean"].numpy(), saved["std"].numpy(), device)
    payload = dict(saved)
    payload["evac_scale"] = scale.tolist()
    payload["calibration"] = {
        "method": "per_exit_nonnegative_least_squares_v1", "clip": [0.25, 2.0],
        "split": "val", "source_model": str(model_path),
    }
    torch.save(payload, out_path)
    return scale


def _batch_groups(group):
    group = np.asarray(group)
    for value in np.unique(group):
        yield np.flatnonzero(group == value)
