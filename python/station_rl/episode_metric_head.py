from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from station_rl.cell_state import CELL_BASE_CHANNELS, unpack_cells
from station_rl.cell_world_model import build_batch, wm_step
from station_rl.hongqiao_design import _wm_training_max_ped
from station_rl.spawn_distribution import initial_distribution_metrics


def episode_targets(npz, episode=0, max_ped=500, horizon_macros=150,
                    values_are_fractions=False):
    if isinstance(npz, (str, Path)):
        with np.load(npz, allow_pickle=True) as data:
            return episode_targets(data, episode, max_ped, horizon_macros,
                                   values_are_fractions)
    data = npz
    if max_ped <= 0 or horizon_macros <= 0:
        raise ValueError("max_ped 和 horizon_macros 必须为正")
    n = min(int(data["length"][episode]), int(horizon_macros))
    if n <= 0:
        raise ValueError("episode length 必须为正")
    layout = int(data["layout_idx"][episode])
    mask = np.asarray(data["cells_static_exit_mask"][layout], dtype=bool)
    exits = np.asarray(data["cells_exits"][episode, :n + 1], dtype=np.float64)[:, mask, :]
    scale = float(max_ped) if values_are_fractions else 1.0
    queue = exits[:, :, 3] * scale
    evacuated_frac = exits[:, :, 4].sum(axis=1)
    reached_indices = np.flatnonzero(evacuated_frac >= 0.9 - 1e-6)
    censored = not bool(len(reached_indices))
    return {
        "t90_macro": int(reached_indices[0]) if not censored else int(horizon_macros) + 1,
        "t90_censored": censored,
        "max_queue_frac": float(queue.max() / float(max_ped)),
        "final_frac": float(evacuated_frac[n]),
    }


class EpisodeMetricHead(nn.Module):
    def __init__(self, input_dim=129, hidden_dim=64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.readout = nn.Linear(hidden_dim, 4)

    def forward(self, features):
        if features.shape[-1] != self.input_dim:
            raise ValueError("episode 指标头输入维度不匹配")
        raw = self.readout(self.trunk(features))
        return {
            "t90": F.softplus(raw[..., 0]),
            "max_queue": torch.sigmoid(raw[..., 1]),
            "final": torch.sigmoid(raw[..., 2]),
            "censor_logit": raw[..., 3],
        }


def metric_loss(outputs, targets, horizon_macros=150, queue_weight=1.0):
    observed = targets["censored"] < 0.5
    zero = outputs["t90"].sum() * 0.0
    if observed.any():
        t90_mse = (((outputs["t90"][observed] - targets["t90"][observed])
                    / float(horizon_macros)) ** 2).mean()
    else:
        t90_mse = zero
    queue_mse = F.mse_loss(outputs["max_queue"], targets["max_queue"])
    final_mse = F.mse_loss(outputs["final"], targets["final"])
    censor = F.binary_cross_entropy_with_logits(
        outputs["censor_logit"], targets["censored"])
    return {"loss": t90_mse + float(queue_weight) * queue_mse + final_mse + censor,
            "t90_mse": t90_mse, "queue_mse": queue_mse,
            "final_mse": final_mse, "censor_bce": censor}


def save_metric_artifact(head, path, source_wm_sha256, train_data_sha256,
                         train_sources, protocol, calibration=None, queue_head=None,
                         queue_heads_by_scenario=None, queue_head_transform="identity"):
    forbidden = ("sign_content_comparison", "spawn_distribution_comparison")
    if any(any(token in str(source) for token in forbidden)
           for source in train_sources):
        raise ValueError("训练源包含阶段测试数据，禁止写入指标头 artifact")
    metadata = {
        "state_dict": {key: value.detach().cpu()
                       for key, value in head.state_dict().items()
                       if not key.startswith(("queue_head.", "queue_heads_by_scenario."))},
        "input_dim": int(head.input_dim),
        "hidden_dim": int(head.trunk[0].out_features),
        "source_wm_sha256": str(source_wm_sha256),
        "train_data_sha256": str(train_data_sha256),
        "train_sources": list(train_sources),
        "protocol": dict(protocol),
        "calibration": calibration,
        "queue_head_state_dict": ({key: value.detach().cpu()
                                  for key, value in queue_head.state_dict().items()}
                                 if queue_head is not None else None),
        "queue_head_hidden_dim": (int(queue_head.trunk[0].out_features)
                                 if queue_head is not None else None),
        "queue_heads_by_scenario": ({
            scenario: {"hidden_dim": int(model.trunk[0].out_features),
                       "transform": getattr(model, "output_transform", "identity"),
                       "state_dict": {key: value.detach().cpu()
                                      for key, value in model.state_dict().items()}}
            for scenario, model in queue_heads_by_scenario.items()}
            if queue_heads_by_scenario else {}),
        "queue_head_transform": str(queue_head_transform),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(metadata, path)


def load_metric_artifact(path):
    metadata = torch.load(path, map_location="cpu", weights_only=False)
    required = {"state_dict", "input_dim", "source_wm_sha256",
                "train_data_sha256", "train_sources", "protocol"}
    missing = required - set(metadata)
    if missing:
        raise ValueError(f"指标头 artifact 缺少字段: {sorted(missing)}")
    head = EpisodeMetricHead(input_dim=int(metadata["input_dim"]),
                             hidden_dim=int(metadata.get("hidden_dim", 64)))
    head.load_state_dict(metadata["state_dict"])
    head.eval()
    head.calibration = metadata.get("calibration")
    if metadata.get("queue_head_state_dict") is not None:
        queue_head = EpisodeQueueHead(
            input_dim=int(metadata["input_dim"]),
            hidden_dim=int(metadata["queue_head_hidden_dim"]))
        queue_head.load_state_dict(metadata["queue_head_state_dict"])
        queue_head.eval()
        queue_head.output_transform = metadata.get("queue_head_transform", "identity")
        head.queue_head = queue_head
    scenario_heads = {}
    for scenario, item in metadata.get("queue_heads_by_scenario", {}).items():
        queue_head = EpisodeQueueHead(input_dim=int(metadata["input_dim"]),
                                      hidden_dim=int(item["hidden_dim"]))
        queue_head.load_state_dict(item["state_dict"])
        queue_head.output_transform = item.get("transform", "identity")
        queue_head.eval()
        scenario_heads[scenario] = queue_head
    if scenario_heads:
        head.queue_heads_by_scenario = scenario_heads
    return head, metadata


def _episode_cells(data, episode, t, max_ped, training_max_ped,
                   values_are_fractions):
    layout = int(data["layout_idx"][episode])
    cells = dict(unpack_cells(
        data["cells_raster"][episode, t], data["cells_exits"][episode, t],
        data["cells_signs"][episode, t], data["cells_static_exit_mask"][layout],
        data["cells_static_sign_mask"][layout], data["cells_static_grid"][layout],
        data["cells_static_connect"][layout], data["actions"][episode, t]))
    cells["exits"] = np.asarray(cells["exits"], dtype=np.float32).copy()
    if values_are_fractions:
        cells["exits"][:, [3, 5]] *= np.float32(max_ped / training_max_ped)
    return cells


@torch.no_grad()
def episode_feature(wm, data, episode, max_ped, horizon, values_are_fractions,
                    include_aux=False):
    training_max_ped = _wm_training_max_ped(wm)
    wm.set_scale(float(max_ped))
    n = min(int(data["length"][episode]), int(horizon))
    cells0 = _episode_cells(data, episode, 0, max_ped, training_max_ped,
                            values_are_fractions)
    state, _ = build_batch([cells0], [data["actions"][episode, 0]], geo=wm.geo_feat)
    z0 = wm.encode_state(state)
    z = z0
    remaining = torch.tensor(float(max_ped) / training_max_ped,
                             dtype=z.dtype, device=z.device).reshape(1)
    queue_service = None
    for t in range(n):
        action = data["actions"][episode, t]
        _, ctx = build_batch([cells0], [action], geo=wm.geo_feat)
        c, h_nodes = wm.encode_ctx(ctx)
        fraction = float(remaining.detach().item() * training_max_ped / max_ped)
        cohort_state = torch.tensor([[fraction, 1.0 - fraction]],
                                    dtype=z.dtype, device=z.device)
        z, _, _, _ = wm_step(wm, z, c, h_nodes, ctx, cohort_state=cohort_state)
        decoded = wm.decode_exits(z, h_nodes, ctx)
        if queue_service is None:
            queue_service = torch.as_tensor(
                cells0["exits"][:, 3], dtype=decoded.dtype,
                device=decoded.device).reshape(1, -1)
        throughput, queue_service = wm.service_step(
            queue_service, decoded[..., 1], ctx, remaining=remaining)
        remaining = (remaining - throughput.sum(dim=-1)).clamp(min=0.0)
    scale_log = torch.tensor([np.log(float(max_ped) / 1000.0)],
                             dtype=z.dtype, device=z.device)
    feature = torch.cat([z0.reshape(-1), z.reshape(-1), scale_log]).cpu().numpy()
    target = episode_targets(data, episode, max_ped=max_ped,
                             horizon_macros=horizon,
                             values_are_fractions=values_are_fractions)
    if include_aux:
        feature = np.concatenate([
            feature, episode_aux_features(data, episode, horizon)])
    return feature, target


@torch.no_grad()
def episode_head_prediction(head, features, max_ped=500, horizon_macros=150,
                            scenario=None):
    weight = head.readout.weight
    features = torch.as_tensor(features, dtype=weight.dtype,
                               device=weight.device).reshape(1, -1)
    outputs = head(features)
    t90 = float(outputs["t90"][0])
    queue_model = getattr(head, "queue_heads_by_scenario", {}).get(
        scenario, getattr(head, "queue_head", None))
    max_queue = (float(queue_model(features)[0]) if queue_model is not None
                 else float(outputs["max_queue"][0]))
    if queue_model is not None:
        transform = getattr(queue_model, "output_transform", "identity")
        if transform == "sqrt":
            max_queue = max_queue ** 2
        elif transform == "fourth":
            max_queue = max_queue ** 4
    calibration = getattr(head, "calibration", None)
    if calibration:
        scenario_calibration = calibration.get("by_scenario", {}).get(scenario, {})
        for key in ("t90", "max_queue"):
            config = scenario_calibration.get(key, calibration.get(key))
            if config is None:
                continue
            if key == "t90":
                t90 = max(0.0, config["scale"] * t90 + config["bias"])
            else:
                if "quantile" in config:
                    max_queue = float(apply_quantile_calibration(
                        np.array([max_queue]), config["quantile"])[0])
                else:
                    max_queue = float(np.clip(
                        config["scale"] * max_queue + config["bias"], 0.0, 1.0))
    censor_probability = float(torch.sigmoid(outputs["censor_logit"][0]))
    reached = bool(t90 <= horizon_macros and censor_probability < 0.5)
    return {
        "final_people": float(outputs["final"][0] * max_ped),
        "final_ratio": float(outputs["final"][0]),
        "time_to_50": None,
        "reached_50": None,
        "time_to_80": None,
        "reached_80": None,
        "time_to_90": int(round(t90 * 6)) if reached else f">{int(horizon_macros * 6)}s",
        "reached_90": reached,
        "max_queue_people": float(max_queue * max_ped),
        "censor_probability": censor_probability,
    }


def fit_affine_calibration(predicted, truth):
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    if predicted.shape != truth.shape or len(predicted) < 2:
        raise ValueError("仿射校准需要至少两个一一对应样本")
    design = np.column_stack([predicted, np.ones(len(predicted))])
    scale, bias = np.linalg.lstsq(design, truth, rcond=None)[0]
    if not np.isfinite(scale) or not np.isfinite(bias) or scale <= 0:
        raise ValueError("仿射校准必须得到有限正斜率")
    return {"scale": float(scale), "bias": float(bias)}


class EpisodeQueueHead(nn.Module):
    def __init__(self, input_dim=129, hidden_dim=64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.trunk = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        if features.shape[-1] != self.input_dim:
            raise ValueError("Q 指标头输入维度不匹配")
        return torch.sigmoid(self.readout(self.trunk(features))).squeeze(-1)


def episode_aux_features(data, episode=0, horizon_macros=150):
    raster = np.asarray(data["cells_raster"][episode, 0], dtype=np.float32)
    metrics = initial_distribution_metrics(raster)
    valid = max(int(metrics["valid_cells"]), 1)
    base = [metrics["peak_density"] / 5.0, metrics["top5_share"],
            metrics["top10_share"], metrics["top20_share"],
            metrics["population_hhi"] * 100.0, metrics["density_cv"] / 10.0,
            metrics["effective_cells"] / valid, metrics["occupied_cells"] / valid]
    grid = (np.asarray(metrics["grid_3x3_people"], dtype=np.float64).reshape(-1)
            / max(float(metrics["total_people"]), 1e-8)).tolist()
    layout = int(data["layout_idx"][episode])
    mask = np.asarray(data["cells_static_exit_mask"][layout], dtype=bool)
    raw_exits = np.asarray(data["cells_exits"][episode, 0], dtype=np.float32)
    exits = raw_exits[mask[:len(raw_exits)]]
    ne = len(exits)
    widths = np.zeros(4, dtype=np.float64)
    widths[:ne] = exits[:, 2] / 40.0
    n = min(int(data["length"][episode]), int(horizon_macros))
    actions = np.asarray(data["actions"][episode, :n], dtype=np.int64)
    hist = np.zeros(4, dtype=np.float64)
    if actions.size:
        hist[:ne] = np.bincount(actions.reshape(-1), minlength=ne)[:ne] / actions.size
    switches = (float(np.any(actions[1:] != actions[:-1], axis=1).mean())
                if len(actions) > 1 else 0.0)
    entropy = 0.0
    if ne > 1 and hist[:ne].sum() > 0:
        probabilities = hist[:ne] / hist[:ne].sum()
        entropy = float(-(probabilities[probabilities > 0]
                          * np.log(probabilities[probabilities > 0])).sum() / np.log(ne))
    counts = raster[0].reshape(-1) * 5.0 * 25.0 * raster[4].reshape(-1)
    intents = raster[CELL_BASE_CHANNELS:CELL_BASE_CHANNELS + ne].reshape(ne, -1)
    intent_counts = (intents * counts[None, :]).sum(axis=1)
    intent_features = np.zeros(4, dtype=np.float64)
    if counts.sum() > 0:
        intent_features[:ne] = intent_counts / counts.sum()
    values = np.asarray(base + grid + widths.tolist() + hist.tolist()
                        + intent_features.tolist() + [switches, entropy],
                        dtype=np.float32)
    if values.shape != (31,) or not np.isfinite(values).all():
        raise ValueError("episode辅助特征无效")
    return values


def fit_quantile_calibration(predicted, truth, n_quantiles=21):
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    if predicted.shape != truth.shape or len(predicted) < 2:
        raise ValueError("分位数校准需要一一对应样本")
    quantiles = np.linspace(0.0, 1.0, int(n_quantiles))
    x = np.quantile(predicted, quantiles)
    y = np.quantile(truth, quantiles)
    unique_x, unique_y = [], []
    for value in np.unique(x):
        unique_x.append(float(value))
        unique_y.append(float(np.max(y[x == value])))
    return {"x": unique_x, "y": unique_y}


def apply_quantile_calibration(values, calibration):
    values = np.asarray(values, dtype=np.float64)
    return np.clip(np.interp(values, calibration["x"], calibration["y"],
                             left=calibration["y"][0], right=calibration["y"][-1]),
                   0.0, 1.0)
