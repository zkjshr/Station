import copy

import numpy as np
import torch
from torch import nn

from station_rl.field_response_model import FieldResponseMLP, _batch_indices


def conservation_projection(raw_density, current_density, predicted_evac, area, group):
    _, local_group = torch.unique(group, sorted=True, return_inverse=True)
    n_groups = int(local_group.max().item()) + 1
    current_total = torch.zeros(n_groups, dtype=current_density.dtype, device=current_density.device)
    raw_total = torch.zeros_like(current_total)
    current_total.index_add_(0, local_group, current_density * area)
    raw_total.index_add_(0, local_group, raw_density * area)
    if predicted_evac.shape != (n_groups, 4):
        raise ValueError(f"predicted_evac must be [{n_groups},4], got {tuple(predicted_evac.shape)}")
    alive = (current_total - predicted_evac.sum(dim=1) * 500.0).clamp_min(0.0)
    scale = alive / raw_total.clamp_min(1e-8)
    return raw_density * scale[local_group], alive


def exit_absorption_projection(raw_density, predicted_evac, area, group, exit_offsets):
    if exit_offsets is None:
        raise ValueError("local_absorption requires exit_offsets")
    _, local_group = torch.unique(group, sorted=True, return_inverse=True)
    n_groups = int(local_group.max().item()) + 1
    n_exits = predicted_evac.shape[1]
    distance = torch.linalg.vector_norm(exit_offsets, dim=2) * 100.0
    density = raw_density.clone()
    for group_index in range(n_groups):
        cells = torch.nonzero(local_group == group_index, as_tuple=True)[0]
        for exit_index in range(n_exits):
            exit_distance = distance[cells, exit_index]
            valid = (exit_distance <= 5.0) & (area[cells] > 1e-6)
            weights = torch.exp(-exit_distance / 5.0) * valid.to(raw_density.dtype)
            if float(weights.sum()) <= 1e-8:
                candidates = torch.nonzero(area[cells] > 1e-6, as_tuple=True)[0]
                if len(candidates):
                    nearest = candidates[torch.argmin(exit_distance[candidates])]
                    weights[nearest] = 1.0
            weights = weights / weights.sum().clamp_min(1e-8)
            density[cells] -= predicted_evac[group_index, exit_index] * 500.0 * weights / area[cells].clamp_min(1e-6)
    density = density.clamp_min(0.0)
    alive = torch.zeros(n_groups, dtype=raw_density.dtype, device=raw_density.device)
    alive.index_add_(0, local_group, density * area)
    return density, alive


class ConservativeFieldMLP(FieldResponseMLP):
    def __init__(self, input_dim, hidden=96, n_exits=4):
        super().__init__(input_dim, hidden=hidden, n_exits=n_exits)
        self.evac_head = nn.Linear(hidden + 16, n_exits)
        nn.init.zeros_(self.evac_head.weight)
        nn.init.zeros_(self.evac_head.bias)

    def predict_evacuation(self, hidden, current, exit_features, area, local_group, n_groups, exit_offsets):
        del current, area, exit_offsets
        pooled = torch.zeros(n_groups, hidden.shape[1], dtype=hidden.dtype, device=hidden.device)
        pooled.index_add_(0, local_group, hidden)
        counts = torch.zeros(n_groups, dtype=hidden.dtype, device=hidden.device)
        counts.index_add_(0, local_group, torch.ones_like(hidden[:, 0]))
        pooled = pooled / counts.clamp_min(1.0).unsqueeze(1)
        group_exit = torch.zeros(n_groups, exit_features.shape[1], dtype=exit_features.dtype, device=exit_features.device)
        group_exit.index_add_(0, local_group, exit_features)
        group_exit = group_exit / counts.clamp_min(1.0).unsqueeze(1)
        return nn.functional.softplus(self.evac_head(torch.cat([pooled, group_exit], dim=1)))

    def project_density(self, raw_density, current, vx, vz, predicted_evac, area, group,
                        exit_offsets, grid_neighbors, grid_connect, grid_cell, dt):
        del vx, vz, exit_offsets, grid_neighbors, grid_connect, grid_cell, dt
        return conservation_projection(raw_density, current[:, -1], predicted_evac, area, group)

    def forward(self, x, current, exit_features, area, group, exit_offsets=None,
                grid_neighbors=None, grid_connect=None, grid_cell=None, dt=None):
        hidden = self.trunk(x)
        delta = self.output_head(hidden)
        intent = current[:, :self.n_exits].clamp_min(1e-12)
        intent = intent / intent.sum(dim=1, keepdim=True).clamp_min(1e-6)
        destination_logits = torch.log(intent) + delta[:, :self.n_exits]
        speed = (current[:, self.n_exits] + delta[:, self.n_exits]).clamp(0.0, 3.0)
        vx = (current[:, self.n_exits + 1] + delta[:, self.n_exits + 1]).clamp(-3.0, 3.0)
        vz = (current[:, self.n_exits + 2] + delta[:, self.n_exits + 2]).clamp(-3.0, 3.0)
        raw_density = (current[:, -1] + delta[:, -1]).clamp(0.0, 8.0)
        _, local_group = torch.unique(group, sorted=True, return_inverse=True)
        n_groups = int(local_group.max().item()) + 1
        predicted_evac = self.predict_evacuation(
            hidden, current, exit_features, area, local_group, n_groups, exit_offsets)
        density, alive = self.project_density(
            raw_density, current, vx, vz, predicted_evac, area, group,
            exit_offsets, grid_neighbors, grid_connect, grid_cell, dt)
        occupied = (density > 1e-6).to(dtype=density.dtype)
        speed = speed * occupied
        vx = vx * occupied
        vz = vz * occupied
        return {
            "destination_logits": destination_logits, "speed": speed, "vx": vx, "vz": vz,
            "density": density, "raw_density": raw_density,
            "predicted_evac": predicted_evac, "alive": alive,
        }


def conservative_loss(output, current, future, area, group, responded, evac_target,
                      response_weight=4.0, evac_weight=1.0, alive_weight=0.1,
                      density_weight=1.0, density_change_weight=0.0):
    n_exits = current.shape[1] - 4
    current_count = current[:, -1] * area
    future_count = future[:, -1] * area
    destination_mask = (future_count > 1e-6) & (future[:, :n_exits].sum(dim=1) > 0.5)
    density_mask = (current_count + future_count) > 1e-6
    weights = 1.0 + float(response_weight) * responded
    destination_values = -(future[:, :n_exits] * torch.log_softmax(output["destination_logits"], dim=1)).sum(dim=1)
    velocity_values = torch.stack([
        (output["speed"] - future[:, n_exits]) ** 2,
        (output["vx"] - future[:, n_exits + 1]) ** 2,
        (output["vz"] - future[:, n_exits + 2]) ** 2,
    ], dim=1).mean(dim=1)
    density_values = (output["density"] - future[:, -1]) ** 2

    def masked(values, mask):
        return (values[mask] * weights[mask]).mean() if mask.any() else values.sum() * 0.0

    destination = masked(destination_values, destination_mask)
    velocity = masked(velocity_values, density_mask)
    density = masked(density_values, density_mask)
    density_change = masked(density_values, torch.abs(future_count - current_count) > 0.5)
    _, local_group = torch.unique(group, sorted=True, return_inverse=True)
    grouped_evac_target = torch.zeros_like(output["predicted_evac"])
    grouped_evac_target.index_add_(0, local_group, evac_target)
    group_counts = torch.zeros(output["alive"].shape, dtype=current.dtype, device=current.device)
    group_counts.index_add_(0, local_group, torch.ones_like(current_count))
    grouped_evac_target = grouped_evac_target / group_counts.clamp_min(1.0).unsqueeze(1)
    evac = ((output["predicted_evac"] - grouped_evac_target) ** 2).mean()
    future_total = torch.zeros_like(output["alive"])
    future_total.index_add_(0, local_group, future_count)
    alive = ((output["alive"] - future_total) / 100.0).pow(2).mean()
    conservation = (output["alive"] - future_total).abs().mean()
    return {
        "loss": destination + 0.5 * velocity + density_weight * density + density_change_weight * density_change + evac_weight * evac + alive_weight * alive,
        "destination": destination, "velocity": velocity, "density": density,
        "density_change": density_change,
        "evac": evac, "alive": alive, "conservation": conservation,
    }


def _tensors(data, indices, mean, std, device):
    return {
        "x": torch.from_numpy((data["X"][indices] - mean) / std).float().to(device),
        "current": torch.from_numpy(data["current"][indices]).float().to(device),
        "future": torch.from_numpy(data["future"][indices]).float().to(device),
        "exit_features": torch.from_numpy(data["exit_features"][indices]).float().to(device),
        "evac_target": torch.from_numpy(data["evac_target"][indices]).float().to(device),
        "area": torch.from_numpy(data["walkable_area"][indices]).float().to(device),
        "group": torch.from_numpy(data["group"][indices]).long().to(device),
        "responded": torch.from_numpy(data["responded"][indices]).float().to(device),
    }


def train_conservative_model(train, val, config):
    torch.manual_seed(int(config.get("seed", 0)))
    mean = train["X"].mean(axis=0)
    std = np.maximum(train["X"].std(axis=0), 1e-6)
    device = torch.device(config.get("device", "cpu"))
    model = ConservativeFieldMLP(train["X"].shape[1], hidden=int(config.get("hidden", 96))).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    batch_groups = int(config.get("batch_groups", 8))
    response_weight = float(config.get("responded_weight", 4.0))
    evac_weight = float(config.get("evac_weight", 1.0))
    alive_weight = float(config.get("alive_weight", 0.1))
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    history = []
    for epoch in range(int(config.get("epochs", 12))):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        train_losses = []
        for indices in _batch_indices(train["group"], batch_groups, rng):
            batch = _tensors(train, indices, mean, std, device)
            output = model(batch["x"], batch["current"], batch["exit_features"], batch["area"], batch["group"])
            loss = conservative_loss(
                output, batch["current"], batch["future"], batch["area"], batch["group"],
                batch["responded"], batch["evac_target"], response_weight=response_weight,
                evac_weight=evac_weight, alive_weight=alive_weight)["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        val_losses, val_counts = [], []
        with torch.no_grad():
            for indices in _batch_indices(val["group"], batch_groups):
                batch = _tensors(val, indices, mean, std, device)
                output = model(batch["x"], batch["current"], batch["exit_features"], batch["area"], batch["group"])
                loss = conservative_loss(
                    output, batch["current"], batch["future"], batch["area"], batch["group"],
                    batch["responded"], batch["evac_target"], response_weight=0.0,
                    evac_weight=evac_weight, alive_weight=alive_weight)["loss"]
                val_losses.append(float(loss))
                val_counts.append(len(indices))
        val_loss = float(np.average(val_losses, weights=val_counts))
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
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
