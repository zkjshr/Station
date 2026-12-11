import copy

import numpy as np
import torch
from torch import nn


class FieldResponseMLP(nn.Module):
    def __init__(self, input_dim, hidden=96, n_exits=4):
        super().__init__()
        self.n_exits = int(n_exits)
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.output_head = nn.Linear(hidden, self.n_exits + 4)
        nn.init.zeros_(self.output_head.weight)
        nn.init.zeros_(self.output_head.bias)

    def forward(self, x, current):
        delta = self.output_head(self.trunk(x))
        intent = current[:, :self.n_exits].clamp_min(1e-12)
        intent = intent / intent.sum(dim=1, keepdim=True).clamp_min(1e-6)
        destination_logits = torch.log(intent) + delta[:, :self.n_exits]
        speed = (current[:, self.n_exits] + delta[:, self.n_exits]).clamp(0.0, 3.0)
        vx = (current[:, self.n_exits + 1] + delta[:, self.n_exits + 1]).clamp(-3.0, 3.0)
        vz = (current[:, self.n_exits + 2] + delta[:, self.n_exits + 2]).clamp(-3.0, 3.0)
        density = (current[:, self.n_exits + 3] + delta[:, self.n_exits + 3]).clamp(0.0, 8.0)
        return {
            "destination_logits": destination_logits,
            "speed": speed, "vx": vx, "vz": vz, "density": density,
        }


def _masked_mean(values, mask, weights):
    if not mask.any():
        return values.sum() * 0.0
    return (values[mask] * weights[mask]).mean()


def field_loss(output, current, future, walkable_area, group, responded,
               response_weight=0.0, conservation_weight=0.1):
    n_exits = current.shape[1] - 4
    current_count = current[:, -1] * walkable_area
    future_count = future[:, -1] * walkable_area
    destination_mask = (future_count > 1e-6) & (future[:, :n_exits].sum(dim=1) > 0.5)
    density_mask = ((current_count + future_count) > 1e-6) & (walkable_area > 0.0)
    weights = 1.0 + float(response_weight) * responded
    target = future[:, :n_exits]
    destination_values = -(target * torch.log_softmax(output["destination_logits"], dim=1)).sum(dim=1)
    velocity_values = torch.stack([
        (output["speed"] - future[:, n_exits]) ** 2,
        (output["vx"] - future[:, n_exits + 1]) ** 2,
        (output["vz"] - future[:, n_exits + 2]) ** 2,
    ], dim=1).mean(dim=1)
    density_values = (output["density"] - future[:, -1]) ** 2
    destination = _masked_mean(destination_values, destination_mask, weights)
    velocity = _masked_mean(velocity_values, destination_mask, weights)
    density = _masked_mean(density_values, density_mask, weights)
    _, local_group = torch.unique(group, sorted=True, return_inverse=True)
    n_groups = int(local_group.max().item()) + 1 if local_group.numel() else 0
    predicted_totals = torch.zeros(n_groups, dtype=current.dtype, device=current.device)
    actual_totals = torch.zeros_like(predicted_totals)
    predicted_totals.index_add_(0, local_group, output["density"] * walkable_area)
    actual_totals.index_add_(0, local_group, future_count)
    conservation = (((predicted_totals - actual_totals) / (actual_totals + 1.0)) ** 2).mean()
    return {
        "loss": destination + 0.5 * velocity + density + float(conservation_weight) * conservation,
        "destination": destination, "velocity": velocity,
        "density": density, "conservation": conservation,
    }


def _group_slices(group):
    if len(group) and np.any(np.diff(group) < 0):
        raise ValueError("group must be sorted and contiguous")
    unique, starts, counts = np.unique(group, return_index=True, return_counts=True)
    return [(int(start), int(start + count)) for start, count in zip(starts, counts)]


def _batch_indices(group, batch_groups, rng=None):
    slices = _group_slices(group)
    order = np.arange(len(slices)) if rng is None else rng.permutation(len(slices))
    for start in range(0, len(order), batch_groups):
        chosen = [slices[int(index)] for index in order[start:start + batch_groups]]
        yield np.concatenate([np.arange(first, last) for first, last in chosen])


def _tensors(data, indices, mean, std, device=None):
    result = {
        "x": torch.from_numpy((data["X"][indices] - mean) / std).float(),
        "current": torch.from_numpy(data["current"][indices]).float(),
        "future": torch.from_numpy(data["future"][indices]).float(),
        "walkable_area": torch.from_numpy(data["walkable_area"][indices]).float(),
        "group": torch.from_numpy(data["group"][indices]).long(),
        "responded": torch.from_numpy(data["responded"][indices]).float(),
    }
    if device is not None:
        result = {key: value.to(device) for key, value in result.items()}
    return result


def train_model(train, val, config):
    torch.manual_seed(int(config.get("seed", 0)))
    mean = train["X"].mean(axis=0)
    std = np.maximum(train["X"].std(axis=0), 1e-6)
    device = torch.device(config.get("device", "cpu"))
    model = FieldResponseMLP(train["X"].shape[1], hidden=int(config.get("hidden", 96))).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    batch_groups = int(config.get("batch_groups", 8))
    response_weight = float(config.get("responded_weight", 0.0))
    conservation_weight = float(config.get("conservation_weight", 0.1))
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    history = []
    for epoch in range(int(config.get("epochs", 12))):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        train_losses = []
        for indices in _batch_indices(train["group"], batch_groups, rng):
            batch = _tensors(train, indices, mean, std, device=device)
            optimizer.zero_grad()
            output = model(batch["x"], batch["current"])
            losses = field_loss(
                output, batch["current"], batch["future"], batch["walkable_area"],
                batch["group"], batch["responded"], response_weight=response_weight,
                conservation_weight=conservation_weight)
            losses["loss"].backward()
            optimizer.step()
            train_losses.append(float(losses["loss"].detach()))
        model.eval()
        val_losses, val_counts = [], []
        with torch.no_grad():
            for indices in _batch_indices(val["group"], batch_groups):
                batch = _tensors(val, indices, mean, std, device=device)
                output = model(batch["x"], batch["current"])
                losses = field_loss(
                    output, batch["current"], batch["future"], batch["walkable_area"],
                    batch["group"], batch["responded"], response_weight=0.0,
                    conservation_weight=conservation_weight)
                val_losses.append(float(losses["loss"]))
                val_counts.append(len(indices))
        val_loss = float(np.average(val_losses, weights=val_counts))
        history.append({
            "epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
    model.load_state_dict(best_state)
    return {
        "model": model, "state_dict": best_state, "mean": mean, "std": std,
        "best_val_loss": best_val, "epoch": best_epoch, "history": history,
        "feature_dim": train["X"].shape[1], "config": dict(config),
    }
