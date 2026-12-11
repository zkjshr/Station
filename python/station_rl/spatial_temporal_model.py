import copy

import numpy as np
import torch

from station_rl.conservative_field_model import ConservativeFieldMLP, conservative_loss, conservation_projection, exit_absorption_projection
from station_rl.online_rollout import rollout_step
from station_rl.field_response_model import _batch_indices
from station_rl.field_response_data import normalise_cells, transition_masks
from station_rl.gradient_audit import decoupled_evac_backward


class SpatialTemporalFieldMLP(ConservativeFieldMLP):
    def __init__(self, input_dim, hidden=96, n_exits=4):
        super().__init__(input_dim + 8 + hidden, hidden=hidden, n_exits=n_exits)
        self.history_gru = torch.nn.GRUCell(10, hidden)

    def forward(self, x, current, neighbor_features, history_features,
                exit_features, area, group, exit_offsets=None,
                grid_neighbors=None, grid_connect=None, grid_cell=None, dt=None):
        hidden = torch.zeros(
            x.shape[0], self.history_gru.hidden_size,
            dtype=x.dtype, device=x.device)
        for step in range(history_features.shape[1]):
            hidden = self.history_gru(history_features[:, step], hidden)
        return super().forward(
            torch.cat([x, neighbor_features, hidden], dim=1),
            current, exit_features, area, group, exit_offsets=exit_offsets,
            grid_neighbors=grid_neighbors, grid_connect=grid_connect, grid_cell=grid_cell, dt=dt)


class ExitConditionedSpatialTemporalFieldMLP(SpatialTemporalFieldMLP):
    requires_exit_offsets = True

    def __init__(self, input_dim, hidden=96, n_exits=4):
        super().__init__(input_dim, hidden=hidden, n_exits=n_exits)
        self.exit_evac_head = torch.nn.Linear(hidden + 12, 1)
        self.register_buffer("evac_scale", torch.ones(n_exits), persistent=False)
        torch.nn.init.zeros_(self.exit_evac_head.weight)
        torch.nn.init.constant_(self.exit_evac_head.bias, -2.0)

    def set_evac_scale(self, values):
        values = torch.as_tensor(values, dtype=self.evac_scale.dtype, device=self.evac_scale.device)
        if values.shape != self.evac_scale.shape:
            raise ValueError(f"evac_scale must have {self.n_exits} values")
        self.evac_scale.copy_(values)

    def predict_evacuation(self, hidden, current, exit_features, area, local_group, n_groups, exit_offsets):
        if exit_offsets is None:
            raise ValueError("exit_conditioned model requires exit_offsets")
        n_cells = current.shape[0]
        distance = torch.linalg.vector_norm(exit_offsets, dim=2) * 100.0
        occupied = ((current[:, -1] * area) > 1e-6).to(current.dtype)
        kernel = torch.exp(-distance / 10.0) * occupied.unsqueeze(1)
        local_hidden, local_current, available = [], [], []
        for exit_index in range(self.n_exits):
            weights = kernel[:, exit_index]
            denominator = torch.zeros(n_groups, dtype=current.dtype, device=current.device)
            denominator.index_add_(0, local_group, weights)
            pooled_hidden = torch.zeros(n_groups, hidden.shape[1], dtype=hidden.dtype, device=hidden.device)
            pooled_hidden.index_add_(0, local_group, hidden * weights.unsqueeze(1))
            pooled_current = torch.zeros(n_groups, current.shape[1], dtype=current.dtype, device=current.device)
            pooled_current.index_add_(0, local_group, current * weights.unsqueeze(1))
            count = torch.zeros(n_groups, dtype=current.dtype, device=current.device)
            count.index_add_(0, local_group, current[:, -1] * area * weights)
            local_hidden.append(pooled_hidden / denominator.clamp_min(1e-8).unsqueeze(1))
            local_current.append(pooled_current / denominator.clamp_min(1e-8).unsqueeze(1))
            available.append(count / 500.0)
        local_hidden = torch.stack(local_hidden, dim=1)
        local_current = torch.stack(local_current, dim=1)
        available = torch.stack(available, dim=1)
        group_exit = torch.zeros(
            n_groups, exit_features.shape[1], dtype=exit_features.dtype, device=exit_features.device)
        group_exit.index_add_(0, local_group, exit_features)
        counts = torch.zeros(n_groups, dtype=current.dtype, device=current.device)
        counts.index_add_(0, local_group, torch.ones(n_cells, dtype=current.dtype, device=current.device))
        group_exit = group_exit / counts.clamp_min(1.0).unsqueeze(1)
        group_exit = group_exit.reshape(n_groups, self.n_exits, 4)
        features = torch.cat([local_hidden, local_current, group_exit], dim=2)
        fraction = torch.sigmoid(self.exit_evac_head(features).squeeze(-1))
        return available * fraction * self.evac_scale


class LocalAbsorptionSpatialTemporalFieldMLP(ExitConditionedSpatialTemporalFieldMLP):
    def project_density(self, raw_density, current, vx, vz, predicted_evac, area, group,
                        exit_offsets, grid_neighbors, grid_connect, grid_cell, dt):
        del current, vx, vz, grid_neighbors, grid_connect, grid_cell, dt
        return exit_absorption_projection(raw_density, predicted_evac, area, group, exit_offsets)


class FluxSpatialTemporalFieldMLP(ExitConditionedSpatialTemporalFieldMLP):
    requires_grid_topology = True

    def project_density(self, raw_density, current, vx, vz, predicted_evac, area, group,
                        exit_offsets, grid_neighbors, grid_connect, grid_cell, dt):
        del raw_density
        if grid_neighbors is None or grid_connect is None or grid_cell is None:
            raise ValueError("flux_conditioned model requires grid topology")
        neighbor_current = current[grid_neighbors]
        neighbor_vx, neighbor_vz = vx[grid_neighbors], vz[grid_neighbors]
        flux = []
        for direction, (dx, dz) in enumerate(((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))):
            normal = 0.5 * ((vx * dx + vz * dz) +
                            (neighbor_vx[:, direction] * dx + neighbor_vz[:, direction] * dz))
            upwind = torch.where(
                normal >= 0.0, current[:, -1], neighbor_current[:, direction, -1])
            flux.append(normal * upwind * grid_connect[:, direction])
        divergence = torch.stack(flux, dim=1).sum(dim=1)
        dt = 0.5 if dt is None else dt
        transported = (current[:, -1] - dt * divergence / grid_cell.clamp_min(1e-6)).clamp(0.0, 8.0)
        return conservation_projection(transported, current[:, -1], predicted_evac, area, group)


def build_spatial_temporal_model(input_dim, hidden=96, architecture="spatial_temporal"):
    if architecture == "spatial_temporal":
        return SpatialTemporalFieldMLP(input_dim, hidden=hidden)
    if architecture == "exit_conditioned":
        return ExitConditionedSpatialTemporalFieldMLP(input_dim, hidden=hidden)
    if architecture == "flux_conditioned":
        return FluxSpatialTemporalFieldMLP(input_dim, hidden=hidden)
    if architecture == "local_absorption":
        return LocalAbsorptionSpatialTemporalFieldMLP(input_dim, hidden=hidden)
    raise ValueError(f"unknown architecture: {architecture}")


def _tensors(data, indices, mean, std, device):
    return {
        "x": torch.from_numpy((data["X"][indices] - mean) / std).float().to(device),
        "current": torch.from_numpy(data["current"][indices]).float().to(device),
        "future": torch.from_numpy(data["future"][indices]).float().to(device),
        "neighbor_features": torch.from_numpy(data["neighbor_features"][indices]).float().to(device),
        "history_features": torch.from_numpy(data["history_features"][indices]).float().to(device),
        "exit_features": torch.from_numpy(data["exit_features"][indices]).float().to(device),
        "evac_target": torch.from_numpy(data["evac_target"][indices]).float().to(device),
        "area": torch.from_numpy(data["walkable_area"][indices]).float().to(device),
        "group": torch.from_numpy(data["group"][indices]).long().to(device),
        "responded": torch.from_numpy(data["responded"][indices]).float().to(device),
        "exit_offsets": (torch.from_numpy(data["exit_offsets"][indices]).float().to(device)
                         if "exit_offsets" in data else None),
        "grid_neighbors": (torch.from_numpy(data["grid_neighbors"][indices]).long().to(device)
                           if "grid_neighbors" in data else None),
        "grid_connect": (torch.from_numpy(data["grid_connect"][indices]).float().to(device)
                         if "grid_connect" in data else None),
        "grid_cell": (torch.from_numpy(data["grid_cell"][indices]).float().to(device)
                      if "grid_cell" in data else None),
        "dt": (torch.from_numpy(data["horizon"][indices]).float().to(device)
               if "horizon" in data else None),
    }


def _tensor(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return torch.from_numpy(value).float().to(device)


def rollout_consistency_loss(model, data, indices, mean, std, steps_data, device, response_weight=4.0, density_weight=1.0, density_change_weight=0.0):
    indices = torch.as_tensor(indices, dtype=torch.long, device=device)
    group = int(data["group"].index_select(0, indices[:1]).item())
    if not bool(torch.all(data["group"].index_select(0, indices) == group)):
        raise ValueError("rollout loss expects one group per call")
    initial = steps_data[group]
    steps = int(initial["steps"])
    intermediates = initial.get("intermediates")
    if intermediates is None:
        intermediates = [] if steps == 1 else [{
            "state": initial["mid"], "evac_target": initial["mid_evac_target"],
        }]
    if len(intermediates) != steps - 1:
        raise ValueError(f"rollout group {group} has {len(intermediates)} intermediates for {steps} steps")
    targets = [*intermediates, {
        "state": data["future"][indices],
        "evac_target": data["evac_target"].index_select(0, indices),
    }]
    current = data["current"].index_select(0, indices)
    area = data["area"].index_select(0, indices)
    group_ids = data["group"].index_select(0, indices)
    responded = data["responded"].index_select(0, indices)
    losses = []
    state = initial
    for target in targets:
        state, output = rollout_step(
            model, state, mean, std, initial.get("events", ()), horizon=0.5,
            device=device, return_output=True)
        future = _tensor(target["state"], device)
        evac_target = _tensor(target["evac_target"], device)
        if evac_target.shape[0] != current.shape[0]:
            evac_target = evac_target.unsqueeze(0).repeat(current.shape[0], 1)
        losses.append(conservative_loss(
            output, current, future, area, group_ids, responded,
            evac_target, response_weight=response_weight, density_weight=density_weight,
            density_change_weight=density_change_weight))
    return {key: sum(loss[key] for loss in losses) / len(losses) for key in losses[0]}


class _PersistenceFieldModel(torch.nn.Module):
    def forward(self, x, current, neighbor_features, history_features,
                exit_features, area, group, exit_offsets=None,
                grid_neighbors=None, grid_connect=None, grid_cell=None, dt=None):
        del x, neighbor_features, history_features, exit_features, exit_offsets, grid_neighbors, grid_connect, grid_cell, dt
        intent = current[:, :4].clamp_min(1e-12)
        intent = intent / intent.sum(dim=1, keepdim=True).clamp_min(1e-6)
        _, local_group = torch.unique(group, sorted=True, return_inverse=True)
        n_groups = int(local_group.max().item()) + 1
        alive = torch.zeros(n_groups, dtype=current.dtype, device=current.device)
        alive.index_add_(0, local_group, current[:, -1] * area)
        return {
            "destination_logits": torch.log(intent), "speed": current[:, 4],
            "vx": current[:, 5], "vz": current[:, 6], "density": current[:, -1],
            "raw_density": current[:, -1], "predicted_evac": torch.zeros(n_groups, 4, device=current.device),
            "alive": alive,
        }


def persistence_selection_metrics(data, steps_data, mean, std, device):
    return rollout_selection_metrics(_PersistenceFieldModel(), data, steps_data, mean, std, device)


def selection_hard_gate(metrics, baseline, zero_exit_limit=0.5):
    checks = {}
    for metric, name in (("speed_mae", "speed_ok"), ("density_mae", "density_ok"),
                         ("destination_tv", "destination_ok"), ("alive_mae", "alive_ok"),
                         ("exit_evac_mae", "exit_evac_ok")):
        checks[name] = bool(metrics[metric] <= 1.05 * max(baseline[metric], 1e-8))
    checks["zero_exit_ok"] = bool(metrics["zero_exit_evac_mae"] <= float(zero_exit_limit))
    return {"pass": all(checks.values()), **checks}


def rollout_selection_metrics(model, data, steps_data, mean, std, device, exit_weight=0.0):
    rows = []
    metric_keys = (
        "score", "destination_tv", "speed_mae", "density_mae", "alive_mae",
        "alive_bias", "exit_evac_mae", "exit_evac_bias", "zero_exit_evac_mae",
    )
    for indices in _batch_indices(data["group"], 1):
        group = int(data["group"][indices[0]])
        initial = steps_data.get(group)
        if initial is None or int(initial["steps"]) != 4:
            continue
        targets = [*initial["intermediates"], {
            "state": data["future"][indices],
            "evac_target": data["evac_target"][indices],
        }]
        area = _tensor(data["walkable_area"][indices], "cpu").numpy()
        state = initial
        step_rows = []
        for target in targets:
            previous = normalise_cells(state["cells"])
            previous_evac = np.asarray(state["cells"]["exits"], dtype=np.float32)[:, 4].copy()
            state = rollout_step(
                model, state, mean, std, initial.get("events", ()), horizon=0.5,
                device=device)
            predicted = normalise_cells(state["cells"])
            future = _tensor(target["state"], "cpu").numpy()
            future_count = future[:, -1] * area
            mask = (future_count > 1e-6) & (future[:, :4].sum(axis=1) > 0.5)
            motion_mask = transition_masks(previous, future, area)["density"]
            destination = float(0.5 * np.abs(
                predicted[mask, :4] - future[mask, :4]).sum(axis=1).mean()) if mask.any() else 0.0
            speed = float(np.abs(predicted[motion_mask, 4] - future[motion_mask, 4]).mean()) if motion_mask.any() else 0.0
            density = float(np.abs(predicted[motion_mask, -1] - future[motion_mask, -1]).mean()) if motion_mask.any() else 0.0
            alive_signed = float(state["alive"]) - float(future_count.sum())
            predicted_evac = (np.asarray(state["cells"]["exits"])[:, 4] - previous_evac) * 500.0
            actual_evac = _tensor(target["evac_target"], "cpu").numpy()
            if actual_evac.ndim > 1:
                actual_evac = actual_evac[0]
            actual_evac = actual_evac * 500.0
            exit_bias = predicted_evac - actual_evac
            zero = np.abs(actual_evac) <= 1e-6
            step_rows.append({
                "destination_tv": destination, "speed_mae": speed,
                "density_mae": density, "alive_mae": abs(alive_signed),
                "alive_bias": alive_signed,
                "exit_evac_mae": float(np.abs(exit_bias).mean()),
                "exit_evac_bias": float(exit_bias.mean()),
                "zero_exit_evac_mae": float(np.abs(exit_bias[zero]).mean()) if zero.any() else 0.0,
                "score": destination + speed + density + abs(alive_signed) / 100.0,
            })
        rows.append(step_rows)
    if not rows:
        return None
    flat = [step for episode in rows for step in episode]
    by_step = [{
        key: float(np.mean([episode[step][key] for episode in rows]))
        for key in metric_keys
    } for step in range(4)]
    result = {
        key: float(np.mean([row[key] for row in flat])) for key in metric_keys
    } | {"count": len(rows), "by_step": by_step}
    result["selection_score"] = result["score"] + float(exit_weight) * result["exit_evac_mae"] / 100.0
    return result


def rollout_batch_loss(model, data, indices, mean, std, steps_data, device, response_weight=4.0, density_weight=1.0, density_change_weight=0.0, return_components=False):
    groups_all = data["group"].cpu().numpy()
    groups = [group for group in np.unique(groups_all[indices]) if int(group) in steps_data]
    losses = []
    for group in groups:
        group_indices = indices[groups_all[indices] == group]
        losses.append(rollout_consistency_loss(
            model, data, group_indices, mean, std, steps_data, device, response_weight, density_weight, density_change_weight))
    if not losses:
        return None
    if return_components:
        return {key: sum(loss[key] for loss in losses) / len(losses) for key in losses[0]}
    return sum(loss["loss"] for loss in losses) / len(losses)


def train_spatial_temporal_model(train, val, config, rollout_steps=None):
    torch.manual_seed(int(config.get("seed", 0)))
    mean = train["X"].mean(axis=0)
    std = np.maximum(train["X"].std(axis=0), 1e-6)
    device = torch.device(config.get("device", "cpu"))
    model = build_spatial_temporal_model(
        train["X"].shape[1], hidden=int(config.get("hidden", 96)),
        architecture=config.get("architecture", "spatial_temporal")).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    batch_groups = int(config.get("batch_groups", 8))
    response_weight = float(config.get("responded_weight", 4.0))
    evac_weight = float(config.get("evac_weight", 1.0))
    alive_weight = float(config.get("alive_weight", 0.1))
    density_weight = float(config.get("density_weight", 1.0))
    density_change_weight = float(config.get("density_change_weight", 0.0))
    rollout_weight = float(config.get("rollout_weight", 0.0))
    decoupled_evac = bool(config.get("decoupled_evac", False))
    best_val = float("inf")
    best_criterion = float("inf")
    best_state = None
    best_epoch = -1
    best_selection_score = None
    best_selection_metrics = None
    best_any_criterion = float("inf")
    best_any_state = None
    best_any_epoch = -1
    best_any_score = None
    best_any_metrics = None
    epoch_states = {}
    selection_baseline = None
    if config.get("hard_gate_selection", False) and rollout_steps is not None and rollout_weight > 0.0:
        with torch.no_grad():
            selection_baseline = persistence_selection_metrics(val, rollout_steps, mean, std, device)
    history = []
    for epoch in range(int(config.get("epochs", 12))):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        train_losses = []
        for indices in _batch_indices(train["group"], batch_groups, rng):
            batch = _tensors(train, indices, mean, std, device)
            output = model(
                batch["x"], batch["current"], batch["neighbor_features"],
                batch["history_features"], batch["exit_features"], batch["area"], batch["group"],
                batch["exit_offsets"], batch["grid_neighbors"], batch["grid_connect"], batch["grid_cell"], batch["dt"])
            losses = conservative_loss(
                output, batch["current"], batch["future"], batch["area"], batch["group"],
                batch["responded"], batch["evac_target"], response_weight=response_weight,
                evac_weight=evac_weight, alive_weight=alive_weight, density_weight=density_weight,
                density_change_weight=density_change_weight)
            loss = losses["loss"]
            optimizer.zero_grad()
            if decoupled_evac:
                decoupled_evac_backward(
                    model, losses, optimizer, evac_weight=evac_weight, alive_weight=alive_weight,
                    density_weight=density_weight, density_change_weight=density_change_weight)
            else:
                loss.backward()
                optimizer.step()
            train_losses.append(float(loss.detach()))
            if rollout_steps is not None and rollout_weight > 0.0:
                rollout_loss = rollout_batch_loss(
                    model, batch, np.arange(len(batch["group"])),
                    mean, std, rollout_steps, device, response_weight=response_weight,
                    density_weight=density_weight, density_change_weight=density_change_weight,
                    return_components=decoupled_evac)
                if rollout_loss is not None:
                    optimizer.zero_grad()
                    if decoupled_evac:
                        decoupled_evac_backward(
                            model, rollout_loss, optimizer, evac_weight=evac_weight,
                            alive_weight=alive_weight, density_weight=density_weight,
                            density_change_weight=density_change_weight, loss_scale=rollout_weight)
                    else:
                        (rollout_weight * rollout_loss).backward()
                        optimizer.step()
                    train_losses.append(float(rollout_weight * rollout_loss["loss"].detach() if decoupled_evac else rollout_weight * rollout_loss.detach()))
        model.eval()
        val_losses, val_counts = [], []
        with torch.no_grad():
            for indices in _batch_indices(val["group"], batch_groups):
                batch = _tensors(val, indices, mean, std, device)
                output = model(
                    batch["x"], batch["current"], batch["neighbor_features"],
                    batch["history_features"], batch["exit_features"], batch["area"], batch["group"],
                batch["exit_offsets"], batch["grid_neighbors"], batch["grid_connect"], batch["grid_cell"], batch["dt"])
                loss = conservative_loss(
                    output, batch["current"], batch["future"], batch["area"], batch["group"],
                    batch["responded"], batch["evac_target"], response_weight=0.0,
                    evac_weight=evac_weight, alive_weight=alive_weight, density_weight=density_weight,
                density_change_weight=density_change_weight)["loss"]
                if rollout_steps is not None and rollout_weight > 0.0:
                    rollout_loss = rollout_batch_loss(
                        model, batch, np.arange(len(batch["group"])), mean, std,
                        rollout_steps, device, response_weight=0.0, density_weight=density_weight,
                        density_change_weight=density_change_weight)
                    if rollout_loss is not None:
                        loss = loss + rollout_weight * rollout_loss
                val_losses.append(float(loss))
                val_counts.append(len(indices))
        val_loss = float(np.average(val_losses, weights=val_counts))
        selection = None
        if rollout_steps is not None and rollout_weight > 0.0:
            with torch.no_grad():
                selection = rollout_selection_metrics(
                    model, val, rollout_steps, mean, std, device,
                    exit_weight=float(config.get("selection_exit_weight", 0.0)))
        criterion = selection["selection_score"] if selection is not None else val_loss
        selection_gate = None
        if selection is not None and selection_baseline is not None:
            selection_gate = selection_hard_gate(selection, selection_baseline)
        if config.get("save_epoch_states", False):
            epoch_states[epoch] = copy.deepcopy(model.state_dict())
        history.append({
            "epoch": epoch, "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss, "selection_metrics": selection,
            "criterion": "four_step_online" if selection is not None else "val_loss",
            "hard_gate": selection_gate,
        })
        best_val = min(best_val, val_loss)
        if criterion < best_any_criterion:
            best_any_criterion = criterion
            best_any_state = copy.deepcopy(model.state_dict())
            best_any_epoch = epoch
            best_any_score = selection["selection_score"] if selection is not None else None
            best_any_metrics = selection
        eligible = not config.get("hard_gate_selection", False) or selection_gate is None or selection_gate["pass"]
        if eligible and criterion < best_criterion:
            best_criterion = criterion
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_selection_score = selection["selection_score"] if selection is not None else None
            best_selection_metrics = selection
    hard_gate_pass = None
    if config.get("hard_gate_selection", False):
        hard_gate_pass = best_state is not None
    if best_state is None:
        best_state, best_epoch = best_any_state, best_any_epoch
        best_selection_score, best_selection_metrics = best_any_score, best_any_metrics
    model.load_state_dict(best_state)
    return {
        "model": model, "state_dict": best_state, "mean": mean, "std": std,
        "best_val_loss": best_val, "epoch": best_epoch, "history": history,
        "best_selection_score": best_selection_score,
        "selection_metrics": best_selection_metrics,
        "hard_gate_pass": hard_gate_pass, "epoch_states": epoch_states,
        "selection_baseline": selection_baseline,
        "feature_dim": train["X"].shape[1], "config": dict(config),
    }
