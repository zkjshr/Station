import copy
import re

import numpy as np
import torch
from torch import nn


_GROUP_ARRAY = re.compile(r"^group_(?:current|future|area|exits|signs|connect|observed_sign_targets|route_directions|history_state|exit_state_current|exit_state_future|current_unassigned|future_unassigned|responder_eligible|responder_early|responder_late|action_eligible|action_eligible_set|action_eligible_source|action_eligible_unassigned|action_early_source|action_early_unassigned|action_readable|action_same_target|action_cooldown_blocked|action_guidance_blocked|action_noncompliant|action_queued)_(\d+)$")


def subset_regional_data(data, group_mask):
    group_mask = np.asarray(group_mask, dtype=bool)
    groups = len(data["group_current_t"])
    if group_mask.shape != (groups,):
        raise ValueError("group mask has wrong shape")
    selected = np.flatnonzero(group_mask)
    result = {}
    for key, value in data.items():
        match = _GROUP_ARRAY.match(key)
        if match:
            continue
        if key.startswith("group_") and isinstance(value, np.ndarray) and value.ndim > 0 and len(value) == groups:
            result[key] = value[group_mask]
        else:
            result[key] = value
    for new_group, old_group in enumerate(selected):
        for key, value in data.items():
            match = _GROUP_ARRAY.match(key)
            if match and int(match.group(1)) == int(old_group):
                result[f"{key[:-len(match.group(1))]}{new_group}"] = value
    return result


def collate_regional_groups(data, indices, device="cpu"):
    indices = [int(value) for value in indices]
    if not indices:
        raise ValueError("cannot collate an empty group batch")
    cells = [int(data["group_grid_nx"][group] * data["group_grid_nz"][group]) for group in indices]
    exits = [int(data["group_exit_count"][group]) for group in indices]
    signs = [int(data["group_sign_count"][group]) for group in indices]
    max_cells, max_exits, max_signs = max(cells), max(exits), max(signs)
    max_actions = int(data["group_action_mask"].shape[1])
    batch_size = len(indices)
    result = {
        "current": np.zeros((batch_size, max_cells, max_exits + 4), dtype=np.float32),
        "future": np.zeros((batch_size, max_cells, max_exits + 4), dtype=np.float32),
        "area": np.zeros((batch_size, max_cells), dtype=np.float32),
        "connect": np.zeros((batch_size, max_cells, 2), dtype=np.float32),
        "exit_positions": np.zeros((batch_size, max_exits, 2), dtype=np.float32),
        "signs": np.zeros((batch_size, max_signs, 4), dtype=np.float32),
        "sign_targets": np.zeros((batch_size, max_signs), dtype=np.int64),
        "cell_mask": np.zeros((batch_size, max_cells), dtype=bool),
        "exit_mask": np.zeros((batch_size, max_exits), dtype=bool),
        "sign_mask": np.zeros((batch_size, max_signs), dtype=bool),
        "action_mask": np.zeros((batch_size, max_actions), dtype=bool),
        "action_sign_index": np.zeros((batch_size, max_actions), dtype=np.int64),
        "action_old_target": np.zeros((batch_size, max_actions), dtype=np.int64),
        "action_new_target": np.zeros((batch_size, max_actions), dtype=np.int64),
        "action_relative_t": np.zeros((batch_size, max_actions), dtype=np.float32),
        "group_id": np.asarray(indices, dtype=np.int64),
        "responder_eligible": np.zeros((batch_size, max_cells), dtype=np.float32),
        "responder_early": np.zeros((batch_size, max_cells), dtype=np.float32),
        "responder_late": np.zeros((batch_size, max_cells), dtype=np.float32),
        "response_mask": np.zeros(batch_size, dtype=bool),
        "action_eligible": np.zeros((batch_size, max_cells), dtype=np.float32),
        "action_readable": np.zeros((batch_size, max_cells), dtype=np.float32),
        "action_same_target": np.zeros((batch_size, max_cells), dtype=np.float32),
        "action_cooldown_blocked": np.zeros((batch_size, max_cells), dtype=np.float32),
        "action_guidance_blocked": np.zeros((batch_size, max_cells), dtype=np.float32),
        "action_noncompliant": np.zeros((batch_size, max_cells), dtype=np.float32),
        "action_queued": np.zeros((batch_size, max_cells), dtype=np.float32),
        "action_eligible_set": np.zeros((batch_size, max_cells, max_actions), dtype=np.float32),
        "action_eligible_source": np.zeros((batch_size, max_cells, max_actions, max_exits), dtype=np.float32),
        "action_eligible_unassigned": np.zeros((batch_size, max_cells, max_actions), dtype=np.float32),
        "current_unassigned": np.zeros((batch_size, max_cells), dtype=np.float32),
        "future_unassigned": np.zeros((batch_size, max_cells), dtype=np.float32),
        "source_eligible": np.zeros(batch_size, dtype=bool),
        "route_directions": np.zeros((batch_size, max_cells, max_exits, 2), dtype=np.float32),
        "route_prior_available": np.zeros(batch_size, dtype=bool),
        "exit_state_current": np.zeros((batch_size, max_exits, 6), dtype=np.float32),
        "exit_state_future": np.zeros((batch_size, max_exits, 6), dtype=np.float32),
        "exit_state_available": np.zeros(batch_size, dtype=bool),
    }
    for key in ["grid_nx", "grid_nz", "grid_cell", "grid_ox", "grid_oz", "current_t",
                "horizon", "requested_horizon", "exit_count", "sign_count"]:
        result[key] = np.asarray([data[f"group_{key}"][group] for group in indices])
    for local, group in enumerate(indices):
        n_cells, n_exits, n_signs = cells[local], exits[local], signs[local]
        result["current"][local, :n_cells, :n_exits + 4] = data[f"group_current_{group}"]
        result["future"][local, :n_cells, :n_exits + 4] = data[f"group_future_{group}"]
        result["area"][local, :n_cells] = data[f"group_area_{group}"]
        result["connect"][local, :n_cells] = data[f"group_connect_{group}"]
        result["exit_positions"][local, :n_exits] = data[f"group_exits_{group}"]
        result["signs"][local, :n_signs] = data[f"group_signs_{group}"]
        result["sign_targets"][local, :n_signs] = data[f"group_observed_sign_targets_{group}"]
        for name in ["eligible", "early", "late"]:
            key = f"group_responder_{name}_{group}"
            if key in data:
                result[f"responder_{name}"][local, :n_cells] = data[key]
        if "group_response_mask" in data:
            result["response_mask"][local] = data["group_response_mask"][group]
        if f"group_action_eligible_set_{group}" in data:
            result["action_eligible_set"][local, :n_cells] = data[f"group_action_eligible_set_{group}"]
        if f"group_action_eligible_source_{group}" in data:
            result["source_eligible"][local] = True
            result["action_eligible_source"][local, :n_cells, :, :n_exits] = data[f"group_action_eligible_source_{group}"]
            result["action_eligible_unassigned"][local, :n_cells] = data[f"group_action_eligible_unassigned_{group}"]
        if f"group_route_directions_{group}" in data:
            result["route_prior_available"][local] = True
            result["route_directions"][local, :n_cells, :n_exits] = data[f"group_route_directions_{group}"]
        if f"group_exit_state_current_{group}" in data:
            result["exit_state_available"][local] = True
            result["exit_state_current"][local, :n_exits] = data[f"group_exit_state_current_{group}"]
            result["exit_state_future"][local, :n_exits] = data[f"group_exit_state_future_{group}"]
        for name in ["current_unassigned", "future_unassigned"]:
            if f"group_{name}_{group}" in data:
                result[name][local, :n_cells] = data[f"group_{name}_{group}"]
        for name in ["eligible", "readable", "same_target", "cooldown_blocked",
                     "guidance_blocked", "noncompliant", "queued"]:
            key = f"group_action_{name}_{group}"
            if key in data:
                result[f"action_{name}"][local, :n_cells] = data[key]
        result["cell_mask"][local, :n_cells] = True
        result["exit_mask"][local, :n_exits] = True
        result["sign_mask"][local, :n_signs] = True
        for key in ["action_mask", "action_sign_index", "action_old_target",
                    "action_new_target", "action_relative_t"]:
            result[key][local] = data[f"group_{key}"][group]
    tensor = {key: torch.from_numpy(value.astype(np.float32) if np.issubdtype(value.dtype, np.floating)
                                     else value).to(device)
              for key, value in result.items()}
    for key in ["cell_mask", "exit_mask", "sign_mask", "action_mask", "response_mask", "source_eligible", "route_prior_available", "exit_state_available"]:
        tensor[key] = tensor[key].bool()
    for key in ["sign_targets", "action_sign_index", "action_old_target", "action_new_target",
                "group_id", "grid_nx", "grid_nz", "exit_count", "sign_count"]:
        tensor[key] = tensor[key].long()
    return tensor


def _core(batch, key):
    state = batch[key]
    count = batch["exit_count"].view(-1, 1)
    speed_index = count[:, :, None].expand(-1, state.shape[1], 1)
    speed = state.gather(2, speed_index).squeeze(-1)
    vx = state.gather(2, speed_index + 1).squeeze(-1)
    vz = state.gather(2, speed_index + 2).squeeze(-1)
    density = state.gather(2, speed_index + 3).squeeze(-1)
    return torch.stack([density, speed, vx, vz], dim=-1)


def _centers(batch):
    max_cells = batch["cell_mask"].shape[1]
    indices = torch.arange(max_cells, device=batch["grid_nx"].device).view(1, -1)
    nx = batch["grid_nx"].view(-1, 1)
    cell = batch["grid_cell"].view(-1, 1)
    x = batch["grid_ox"].view(-1, 1) + (indices % nx + 0.5) * cell
    z = batch["grid_oz"].view(-1, 1) + (indices // nx + 0.5) * cell
    return torch.stack([x, z], dim=-1)


def _neighbor_features(batch, core, centers):
    batch_size, max_cells = core.shape[:2]
    indices = torch.arange(max_cells, device=core.device).view(1, -1).expand(batch_size, -1)
    nx, nz = batch["grid_nx"].view(-1, 1), batch["grid_nz"].view(-1, 1)
    ix, iz = indices % nx, indices // nx
    result = []
    batch_index = torch.arange(batch_size, device=core.device)[:, None]
    for dx, dz, connect_index, use_neighbor in [(1, 0, 0, False), (-1, 0, 0, True),
                                                (0, 1, 1, False), (0, -1, 1, True)]:
        neighbor = (indices + dx + dz * nx).clamp(0, max_cells - 1)
        valid = ((ix + dx >= 0) & (ix + dx < nx) & (iz + dz >= 0) & (iz + dz < nz)
                 & batch["cell_mask"])
        valid = valid & batch["cell_mask"][batch_index, neighbor]
        if use_neighbor:
            connect = batch["connect"][batch_index, neighbor, connect_index]
        else:
            connect = batch["connect"][..., connect_index]
        weight = connect * valid.to(core.dtype)
        result.append(core[batch_index, neighbor] * weight.unsqueeze(-1))
    return torch.cat(result, dim=-1)


def joint_eligible_transfer(base_destination, responders, old_targets, new_targets):
    if base_destination.ndim != 3 or responders.ndim != 3:
        raise ValueError("base_destination and responders must be [batch,cell,exit/action]")
    batch_size, cells, actions = responders.shape
    if base_destination.shape[:2] != (batch_size, cells):
        raise ValueError("base_destination and responders have incompatible shapes")
    if old_targets.shape != new_targets.shape or old_targets.shape != (batch_size, actions):
        raise ValueError("old/new target shapes must be [batch,action]")
    if torch.any(base_destination < 0.0) or torch.any(responders < 0.0):
        raise ValueError("destination counts and responders must be nonnegative")
    if actions == 0:
        return base_destination, responders
    old_targets = old_targets.clamp_min(0)
    new_targets = new_targets.clamp_min(0)
    index = old_targets[:, None, :].expand(-1, cells, -1)
    requested = torch.zeros_like(base_destination)
    requested.scatter_add_(2, index, responders)
    scale = (base_destination / (requested + 1e-12)).clamp(max=1.0)
    applied = responders * scale.gather(2, index)
    delta = torch.zeros_like(base_destination)
    delta.scatter_add_(2, index, -applied)
    delta.scatter_add_(2, new_targets[:, None, :].expand(-1, cells, -1), applied)
    return base_destination + delta, applied


def joint_source_eligible_transfer(base_destination, base_unassigned, responders_source,
                                   responders_unassigned, new_targets):
    if base_destination.ndim != 3 or responders_source.ndim != 4:
        raise ValueError("base_destination must be [batch,cell,exit] and responders_source [batch,cell,action,exit]")
    batch_size, cells, exits = base_destination.shape
    actions = responders_source.shape[2]
    if (responders_source.shape != (batch_size, cells, actions, exits)
            or responders_unassigned.shape != (batch_size, cells, actions)
            or base_unassigned.shape != (batch_size, cells)
            or new_targets.shape != (batch_size, actions)):
        raise ValueError("source-eligible transfer shapes are inconsistent")
    if (torch.any(base_destination < 0.0) or torch.any(base_unassigned < 0.0)
            or torch.any(responders_source < 0.0) or torch.any(responders_unassigned < 0.0)):
        raise ValueError("destination counts and responders must be nonnegative")
    if actions == 0:
        return base_destination, base_unassigned, responders_source, responders_unassigned
    new_targets = new_targets.clamp_min(0)
    requested = responders_source.sum(dim=2)
    scale = (base_destination / (requested + 1e-12)).clamp(max=1.0)
    applied = responders_source * scale.unsqueeze(2)
    adjusted = base_destination - applied.sum(dim=2)
    applied_by_action = applied.sum(dim=-1)
    adjusted.scatter_add_(2, new_targets[:, None, :].expand(-1, cells, -1), applied_by_action)
    requested_unassigned = responders_unassigned.sum(dim=2)
    unassigned_scale = (base_unassigned / (requested_unassigned + 1e-12)).clamp(max=1.0)
    applied_unassigned = responders_unassigned * unassigned_scale.unsqueeze(2)
    adjusted.scatter_add_(2, new_targets[:, None, :].expand(-1, cells, -1), applied_unassigned)
    adjusted_unassigned = base_unassigned - applied_unassigned.sum(dim=2)
    return adjusted, adjusted_unassigned, applied, applied_unassigned


def conservative_transport(count, raw_flux, donor, receiver, horizon):
    if raw_flux.shape != donor.shape or donor.shape != receiver.shape:
        raise ValueError("flux and edge indices must have matching shapes")
    h = torch.as_tensor(horizon, dtype=count.dtype, device=count.device)
    if h.ndim == 1:
        h = h[:, None]
    if h.ndim > 1 and h.shape[1] != 1:
        raise ValueError("horizon must be scalar or one value per batch")
    if torch.any(raw_flux < 0.0) or torch.any(h <= 0.0):
        raise ValueError("raw flux must be nonnegative and horizon positive")
    batch_size, cells = count.shape
    batch_index = torch.arange(batch_size, device=count.device)[:, None]
    outflow = torch.zeros_like(count)
    outflow.scatter_add_(1, donor, raw_flux)
    scale = (count / (h * outflow + 1e-12)).clamp(max=1.0)
    effective = raw_flux * scale[batch_index, donor]
    delta = torch.zeros_like(count)
    delta.scatter_add_(1, donor, -h * effective)
    delta.scatter_add_(1, receiver, h * effective)
    return (count + delta).clamp_min(0.0)


def conservative_cohort_transport(destination, unassigned, raw_flux, donor, receiver, horizon):
    if destination.ndim != 3 or unassigned.shape != destination.shape[:2]:
        raise ValueError("destination must be [batch,cell,exit] and unassigned [batch,cell]")
    if raw_flux.shape != donor.shape or donor.shape != receiver.shape:
        raise ValueError("flux and edge indices must have matching shapes")
    if (torch.any(destination < 0.0) or torch.any(unassigned < 0.0)
            or torch.any(raw_flux < 0.0)):
        raise ValueError("cohort counts and raw flux must be nonnegative")
    h = torch.as_tensor(horizon, dtype=destination.dtype, device=destination.device)
    if h.ndim == 1:
        h = h[:, None]
    if torch.any(h <= 0.0):
        raise ValueError("horizon must be positive")
    count = destination.sum(dim=-1) + unassigned
    batch_index = torch.arange(destination.shape[0], device=destination.device)[:, None]
    outflow = torch.zeros_like(count)
    outflow.scatter_add_(1, donor, raw_flux)
    scale = (count / (h * outflow + 1e-12)).clamp(max=1.0)
    flow = h * raw_flux * scale[batch_index, donor]
    donor_count = count[batch_index, donor]
    donor_destination = destination[batch_index, donor]
    donor_unassigned = unassigned[batch_index, donor]
    safe_count = donor_count.clamp_min(1e-12)
    destination_flow = flow.unsqueeze(-1) * donor_destination / safe_count.unsqueeze(-1)
    unassigned_flow = flow * donor_unassigned / safe_count
    destination_delta = torch.zeros_like(destination)
    edge_index = donor.unsqueeze(-1).expand(-1, -1, destination.shape[-1])
    destination_delta.scatter_add_(1, edge_index, -destination_flow)
    edge_index = receiver.unsqueeze(-1).expand(-1, -1, destination.shape[-1])
    destination_delta.scatter_add_(1, edge_index, destination_flow)
    unassigned_delta = torch.zeros_like(unassigned)
    unassigned_delta.scatter_add_(1, donor, -unassigned_flow)
    unassigned_delta.scatter_add_(1, receiver, unassigned_flow)
    return ((destination + destination_delta).clamp_min(0.0),
            (unassigned + unassigned_delta).clamp_min(0.0))


def conservative_receiver_cohort_transport(destination, unassigned, raw_flux, donor, receiver,
                                            horizon, area, receiver_density):
    if area.shape != unassigned.shape or receiver_density <= 0.0:
        raise ValueError("receiver area and density are invalid")
    count = destination.sum(dim=-1) + unassigned
    h = torch.as_tensor(horizon, dtype=destination.dtype, device=destination.device)
    if h.ndim == 1:
        h = h[:, None]
    batch_index = torch.arange(destination.shape[0], device=destination.device)[:, None]
    outflow = torch.zeros_like(count)
    outflow.scatter_add_(1, donor, raw_flux)
    donor_scale = (count / (h * outflow + 1e-12)).clamp(max=1.0)
    flow = h * raw_flux * donor_scale[batch_index, donor]
    inflow = torch.zeros_like(count)
    inflow.scatter_add_(1, receiver, flow)
    capacity = (float(receiver_density) * area - count).clamp_min(0.0)
    receiver_scale = (capacity / (inflow + 1e-12)).clamp(max=1.0)
    flow = flow * receiver_scale[batch_index, receiver]
    donor_count = count[batch_index, donor]
    safe_count = donor_count.clamp_min(1e-12)
    destination_flow = (flow.unsqueeze(-1) * destination[batch_index, donor]
                        / safe_count.unsqueeze(-1))
    unassigned_flow = flow * unassigned[batch_index, donor] / safe_count
    destination_delta = torch.zeros_like(destination)
    destination_delta.scatter_add_(
        1, donor.unsqueeze(-1).expand(-1, -1, destination.shape[-1]), -destination_flow)
    destination_delta.scatter_add_(
        1, receiver.unsqueeze(-1).expand(-1, -1, destination.shape[-1]), destination_flow)
    unassigned_delta = torch.zeros_like(unassigned)
    unassigned_delta.scatter_add_(1, donor, -unassigned_flow)
    unassigned_delta.scatter_add_(1, receiver, unassigned_flow)
    moved_destination = (destination + destination_delta).clamp_min(0.0)
    moved_unassigned = (unassigned + unassigned_delta).clamp_min(0.0)
    total = moved_destination.sum(dim=-1) + moved_unassigned
    return moved_destination, moved_unassigned, total


def route_cohort_transport(destination, unassigned, raw_destination, raw_unassigned,
                            donor, receiver, horizon, area=None, receiver_density=None):
    if (raw_destination.shape != (destination.shape[0], donor.shape[1], destination.shape[-1])
            or raw_unassigned.shape != donor.shape or donor.shape != receiver.shape):
        raise ValueError("route cohort flux shapes are inconsistent")
    if (torch.any(raw_destination < 0.0) or torch.any(raw_unassigned < 0.0)
            or torch.any(destination < 0.0) or torch.any(unassigned < 0.0)):
        raise ValueError("route cohort counts and flux must be nonnegative")
    h = torch.as_tensor(horizon, dtype=destination.dtype, device=destination.device)
    if h.ndim == 1:
        h = h[:, None]
    count = destination.sum(dim=-1) + unassigned
    batch_index = torch.arange(destination.shape[0], device=destination.device)[:, None]
    destination_out = torch.zeros_like(destination)
    destination_out.scatter_add_(
        1, donor.unsqueeze(-1).expand(-1, -1, destination.shape[-1]), raw_destination)
    destination_scale = (destination / (h.unsqueeze(-1) * destination_out + 1e-12)).clamp(max=1.0)
    raw_destination = raw_destination * destination_scale[batch_index, donor]
    unassigned_out = torch.zeros_like(unassigned)
    unassigned_out.scatter_add_(1, donor, raw_unassigned)
    unassigned_scale = (unassigned / (h * unassigned_out + 1e-12)).clamp(max=1.0)
    raw_unassigned = raw_unassigned * unassigned_scale[batch_index, donor]
    raw_total = raw_destination.sum(dim=-1) + raw_unassigned
    outflow = torch.zeros_like(count)
    outflow.scatter_add_(1, donor, raw_total)
    donor_scale = (count / (h * outflow + 1e-12)).clamp(max=1.0)
    edge_scale = donor_scale[batch_index, donor]
    destination_flow = h.unsqueeze(-1) * raw_destination * edge_scale.unsqueeze(-1)
    unassigned_flow = h * raw_unassigned * edge_scale
    if area is not None:
        inflow = torch.zeros_like(count)
        inflow.scatter_add_(1, receiver, destination_flow.sum(dim=-1) + unassigned_flow)
        capacity = (float(receiver_density) * area - count).clamp_min(0.0)
        receiver_scale = (capacity / (inflow + 1e-12)).clamp(max=1.0)
        edge_scale = receiver_scale[batch_index, receiver]
        destination_flow = destination_flow * edge_scale.unsqueeze(-1)
        unassigned_flow = unassigned_flow * edge_scale
    destination_delta = torch.zeros_like(destination)
    destination_delta.scatter_add_(
        1, donor.unsqueeze(-1).expand(-1, -1, destination.shape[-1]), -destination_flow)
    destination_delta.scatter_add_(
        1, receiver.unsqueeze(-1).expand(-1, -1, destination.shape[-1]), destination_flow)
    unassigned_delta = torch.zeros_like(unassigned)
    unassigned_delta.scatter_add_(1, donor, -unassigned_flow)
    unassigned_delta.scatter_add_(1, receiver, unassigned_flow)
    moved_destination = (destination + destination_delta).clamp_min(0.0)
    moved_unassigned = (unassigned + unassigned_delta).clamp_min(0.0)
    return moved_destination, moved_unassigned, moved_destination.sum(dim=-1) + moved_unassigned


def exit_capacity_sink(destination, unassigned, exit_positions, exit_width, centers,
                       cell_size, horizon, cell_mask, exit_mask,
                       specific_flow=1.3, zone_depth=2.0):
    if destination.ndim != 3 or unassigned.shape != destination.shape[:2]:
        raise ValueError("destination must be [batch,cell,exit] and unassigned [batch,cell]")
    if torch.any(destination < 0.0) or torch.any(unassigned < 0.0):
        raise ValueError("exit sink counts must be nonnegative")
    if torch.any(exit_width < 0.0) or torch.any(horizon <= 0.0):
        raise ValueError("exit width must be nonnegative and horizon positive")
    batch_size, cells, _ = destination.shape
    valid_centers = torch.where(cell_mask.unsqueeze(-1), centers,
                                torch.full_like(centers, float("inf")))
    lower = valid_centers.amin(dim=1) - 0.5 * cell_size[:, None]
    valid_centers = torch.where(cell_mask.unsqueeze(-1), centers,
                                torch.full_like(centers, float("-inf")))
    upper = valid_centers.amax(dim=1) + 0.5 * cell_size[:, None]
    offsets = exit_positions
    boundary_distances = torch.stack([
        offsets[..., 0] - lower[:, None, 0], upper[:, None, 0] - offsets[..., 0],
        offsets[..., 1] - lower[:, None, 1], upper[:, None, 1] - offsets[..., 1],
    ], dim=1)
    side = boundary_distances.argmin(dim=1)
    normal = side // 2
    tangent = 1 - normal
    normal_index = normal[:, None, :].expand(batch_size, cells, -1)
    tangent_index = tangent[:, None, :].expand(batch_size, cells, -1)
    cell_coordinates = centers[:, :, None, :].expand(-1, -1, destination.shape[2], -1)
    normal_distance = torch.abs(cell_coordinates.gather(
        -1, normal_index.unsqueeze(-1)).squeeze(-1) - exit_positions[:, None, :, :].gather(
        -1, normal[:, None, :, None]).squeeze(-1))
    tangent_distance = torch.abs(cell_coordinates.gather(
        -1, tangent_index.unsqueeze(-1)).squeeze(-1) - exit_positions[:, None, :, :].gather(
        -1, tangent[:, None, :, None]).squeeze(-1))
    in_zone = ((normal_distance <= float(zone_depth) + 0.5 * cell_size[:, None, None])
               & (tangent_distance <= 0.5 * (exit_width[:, None, :] + cell_size[:, None, None])))
    sink_mask = in_zone & cell_mask[..., None] & exit_mask[:, None, :]
    available = torch.where(sink_mask, destination, torch.zeros_like(destination))
    demand = available.sum(dim=1)
    capacity = exit_width * float(specific_flow) * horizon[:, None]
    fraction = (capacity / demand.clamp_min(1e-12)).clamp(max=1.0)
    removed = available * fraction[:, None, :]
    return destination - removed, unassigned, removed.sum(dim=1)


def evacuation_survival_fraction(rate_logits, horizon, mode):
    if mode == "sigmoid":
        return torch.sigmoid(rate_logits)
    if mode == "cdf":
        return torch.exp(-nn.functional.softplus(rate_logits) * horizon)
    raise ValueError(f"unknown evacuation link: {mode}")


def density_residual_scale(horizon, enabled, time_scale=1.5):
    if not enabled:
        return torch.ones_like(horizon)
    return 1.0 - torch.exp(-horizon / float(time_scale))


class RegionalFieldModel(nn.Module):
    def __init__(self, hidden=96, evacuation_link="sigmoid", density_time_gate=False,
                 local_action=False, local_destination_response=False, local_responder_mass=False,
                 eligible_conditioned_responder=False, deterministic_eligible_responder=False,
                 short_conservative_fallback=False, explicit_unassigned=False,
                 response_before_transport=False, destination_cohort_transport=False,
                 receiver_capacity=False, receiver_density=1.76,
                 route_conditioned_flux=False, route_sharpness=2.0,
                 learn_route_flux=False, nav_route_prior=False,
                 exit_sink=False, exit_specific_flow=1.3, exit_zone_depth=2.0,
                 action_invariant_alive=False):
        super().__init__()
        self.density_time_gate = bool(density_time_gate)
        self.local_action = bool(local_action)
        self.local_destination_response = bool(local_destination_response)
        self.local_responder_mass = bool(local_responder_mass)
        self.eligible_conditioned_responder = bool(eligible_conditioned_responder)
        self.deterministic_eligible_responder = bool(deterministic_eligible_responder)
        self.short_conservative_fallback = bool(short_conservative_fallback)
        self.explicit_unassigned = bool(explicit_unassigned)
        self.response_before_transport = bool(response_before_transport)
        self.destination_cohort_transport = bool(destination_cohort_transport)
        self.receiver_capacity = bool(receiver_capacity)
        self.receiver_density = float(receiver_density)
        self.route_conditioned_flux = bool(route_conditioned_flux)
        self.route_sharpness = float(route_sharpness)
        self.nav_route_prior = bool(nav_route_prior)
        self.exit_sink = bool(exit_sink)
        self.exit_specific_flow = float(exit_specific_flow)
        self.exit_zone_depth = float(exit_zone_depth)
        self.action_invariant_alive = bool(action_invariant_alive)
        if self.exit_sink and not self.destination_cohort_transport:
            raise ValueError("exit_sink requires destination_cohort_transport")
        if evacuation_link not in {"sigmoid", "cdf"}:
            raise ValueError(f"unknown evacuation link: {evacuation_link}")
        self.hidden_dim = hidden
        self.evacuation_link = evacuation_link
        self.exit_encoder = nn.Linear(5, hidden)
        self.action_encoder = nn.Linear(8, hidden)
        self.trunk = nn.Sequential(
            nn.Linear(11 + 16 + 2 * hidden + 5 + hidden + 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.density_head = nn.Linear(hidden, 1)
        self.velocity_head = nn.Linear(hidden, 3)
        self.destination_head = nn.Linear(hidden + 5, 1)
        self.alive_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.density_head.weight)
        nn.init.zeros_(self.density_head.bias)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)
        nn.init.zeros_(self.destination_head.weight)
        nn.init.zeros_(self.destination_head.bias)
        nn.init.zeros_(self.alive_head.weight)
        nn.init.constant_(self.alive_head.bias, -4.0 if evacuation_link == "cdf" else 4.0)
        if self.explicit_unassigned:
            self.unassigned_head = nn.Linear(hidden, 1)
            nn.init.zeros_(self.unassigned_head.weight)
            nn.init.zeros_(self.unassigned_head.bias)
        if self.local_destination_response:
            self.destination_response_head = nn.Linear(hidden + 9, 1)
            nn.init.zeros_(self.destination_response_head.weight)
            nn.init.zeros_(self.destination_response_head.bias)
        if self.local_responder_mass:
            self.responder_mass_head = nn.Linear(hidden + 9, 1)
            nn.init.zeros_(self.responder_mass_head.weight)
            nn.init.constant_(self.responder_mass_head.bias, -4.0)
        if self.eligible_conditioned_responder:
            self.eligible_responder_head = nn.Linear(hidden + 16, 1)
            nn.init.zeros_(self.eligible_responder_head.weight)
            nn.init.constant_(self.eligible_responder_head.bias, -4.0)

    def forward(self, batch):
        current = batch["current"]
        if (self.deterministic_eligible_responder and torch.any(batch["source_eligible"])
                and not torch.all(batch["source_eligible"])):
            raise ValueError("mixed legacy and source-eligible groups require separate batches")
        if ((self.local_responder_mass or self.eligible_conditioned_responder)
                and torch.any(batch["action_mask"].sum(dim=1) > 1)):
            raise ValueError("P1-R supports a single current action")
        cell_mask, exit_mask = batch["cell_mask"], batch["exit_mask"]
        centers = _centers(batch)
        core = _core(batch, "current")
        normalized_core = core / torch.tensor([4.0, 1.5, 1.5, 1.5], device=core.device)
        cell_features = torch.cat([
            normalized_core, batch["area"].unsqueeze(-1) / 25.0, batch["connect"],
            centers / 100.0, batch["current_t"].view(-1, 1, 1).expand(-1, centers.shape[1], 1) / 120.0,
            batch["horizon"].view(-1, 1, 1).expand(-1, centers.shape[1], 1) / 30.0,
        ], dim=-1)
        neighbor = _neighbor_features(batch, core, centers)
        exit_offsets = (batch["exit_positions"][:, None, :, :] - centers[:, :, None, :]) / 100.0
        exit_distance = torch.linalg.vector_norm(exit_offsets, dim=-1, keepdim=True)
        intent = current[..., :exit_mask.shape[1]]
        observed_intent = intent
        current_unassigned = batch["current_unassigned"]
        pre_response = bool(self.response_before_transport and self.deterministic_eligible_responder
                            and torch.any(batch["source_eligible"]))
        if pre_response:
            current_count = core[..., 0] * batch["area"]
            base_unassigned = current_unassigned * current_count
            base_destination = intent * (current_count - base_unassigned).unsqueeze(-1)
            adjusted, remaining, _, _ = joint_source_eligible_transfer(
                base_destination, base_unassigned, batch["action_eligible_source"],
                batch["action_eligible_unassigned"], batch["action_new_target"])
            assigned = current_count - remaining
            intent = torch.where(assigned.unsqueeze(-1) > 1e-8,
                                 adjusted / assigned.clamp_min(1e-8).unsqueeze(-1), intent)
            current_unassigned = torch.where(
                current_count > 1e-8, remaining / current_count.clamp_min(1e-8), current_unassigned)
        density = core[..., 0:1]
        exit_pair = torch.cat([
            exit_offsets, exit_distance, intent.unsqueeze(-1),
            density.unsqueeze(2).expand(-1, -1, exit_mask.shape[1], 1),
        ], dim=-1)
        pair_mask = cell_mask[..., None] & exit_mask[:, None, :]
        exit_encoded = self.exit_encoder(exit_pair) * pair_mask.unsqueeze(-1)
        exit_mean = exit_encoded.sum(dim=2) / pair_mask.sum(dim=2).clamp_min(1).unsqueeze(-1)
        intent_weighted = (exit_encoded * intent.unsqueeze(-1)).sum(dim=2)
        exit_context = torch.cat([exit_mean, intent_weighted], dim=-1)
        sign_positions = batch["signs"][..., :2]
        sign_offsets = (sign_positions[:, None, :, :] - centers[:, :, None, :]) / 100.0
        sign_distance = torch.linalg.vector_norm(sign_offsets, dim=-1) * 100.0
        sign_weights = torch.exp(-sign_distance / 10.0) * (cell_mask[..., None] & batch["sign_mask"][:, None, :])
        if self.local_action:
            sign_weights = sign_weights * (sign_distance <= 10.0)
        target = batch["sign_targets"].clamp(0, max(batch["exit_positions"].shape[1] - 1, 0))
        target_positions = batch["exit_positions"].gather(
            1, target.unsqueeze(-1).expand(-1, -1, 2))
        target_offsets = (target_positions[:, None, :, :] - centers[:, :, None, :]) / 100.0
        orientation = batch["signs"][..., 2:4][:, None, :, :].expand(-1, centers.shape[1], -1, -1)
        sign_pair = torch.cat([target_offsets, (sign_distance / 100.0).unsqueeze(-1), orientation], dim=-1)
        sign_context = ((sign_pair * sign_weights.unsqueeze(-1)).sum(dim=2)
                        / sign_weights.sum(dim=2, keepdim=True).clamp_min(1e-6))
        action_count = batch["action_mask"].sum(dim=1, keepdim=True).to(core.dtype)
        action_count = action_count[:, None, :].expand(-1, centers.shape[1], -1)
        destination_response_data = None
        if batch["action_mask"].shape[1]:
            action_sign = batch["action_sign_index"].clamp_min(0)
            action_sign_positions = sign_positions.gather(
                1, action_sign.unsqueeze(-1).expand(-1, -1, 2))
            action_new_positions = batch["exit_positions"].gather(
                1, batch["action_new_target"].clamp_min(0).unsqueeze(-1).expand(-1, -1, 2))
            action_old_positions = batch["exit_positions"].gather(
                1, batch["action_old_target"].clamp_min(0).unsqueeze(-1).expand(-1, -1, 2))
            action_offsets = (action_sign_positions[:, None, :, :] - centers[:, :, None, :]) / 100.0
            action_distance = torch.linalg.vector_norm(action_offsets, dim=-1) * 100.0
            new_offsets = (action_new_positions[:, None, :, :] - centers[:, :, None, :]) / 100.0
            old_offsets = (action_old_positions[:, None, :, :] - centers[:, :, None, :]) / 100.0
            coverage = torch.exp(-action_distance / 10.0).unsqueeze(-1)
            readable = (action_distance <= 10.0).to(core.dtype).unsqueeze(-1)
            relative = (batch["action_relative_t"][:, None, :, None] / 30.0).expand(
                -1, centers.shape[1], -1, -1)
            new_intent = intent.unsqueeze(-1).gather(2, batch["action_new_target"].clamp_min(0)[:, None, :, None].expand(
                -1, centers.shape[1], -1, 1))
            action_pair = torch.cat([
                new_offsets, old_offsets, coverage, readable, relative, new_intent,
            ], dim=-1)
            action_mask = cell_mask[..., None] & batch["action_mask"][:, None, :]
            response_mask = action_mask & (action_distance <= 10.0)
            cell_gap = (torch.abs(action_sign_positions[:, None, :, :] - centers[:, :, None, :])
                        - 0.5 * batch["grid_cell"].view(-1, 1, 1, 1)).clamp_min(0.0)
            responder_distance = torch.linalg.vector_norm(cell_gap, dim=-1)
            responder_mask = action_mask & (responder_distance <= 10.0)
            if (self.local_destination_response or self.local_responder_mass
                    or self.eligible_conditioned_responder or self.deterministic_eligible_responder):
                old_intent = intent.unsqueeze(-1).gather(
                    2, batch["action_old_target"].clamp_min(0)[:, None, :, None].expand(
                        -1, centers.shape[1], -1, 1))
                destination_response_data = action_pair, old_intent, response_mask, responder_mask
            if self.local_action:
                action_mask = response_mask
                action_count = action_mask.sum(dim=2, keepdim=True).to(core.dtype)
            action_context = (self.action_encoder(action_pair) * action_mask.unsqueeze(-1)).sum(dim=2)
        else:
            action_context = torch.zeros(
                centers.shape[0], centers.shape[1], self.hidden_dim, device=core.device, dtype=core.dtype)
        hidden = self.trunk(torch.cat([
            cell_features, neighbor, exit_context, sign_context, action_context, action_count,
        ], dim=-1))
        density_scale = density_residual_scale(batch["horizon"], self.density_time_gate)[:, None]
        raw_density = (core[..., 0] + 1.5 * density_scale
                       * self.density_head(hidden).squeeze(-1)).clamp(0.0, 8.0)
        velocity = core[..., 1:] + 1.5 * self.velocity_head(hidden)
        speed = velocity[..., 0].clamp(0.0, 3.0)
        vx, vz = velocity[..., 1].clamp(-3.0, 3.0), velocity[..., 2].clamp(-3.0, 3.0)
        destination_delta = self.destination_head(torch.cat([
            hidden[:, :, None, :].expand(-1, -1, exit_mask.shape[1], -1), exit_pair,
        ], dim=-1)).squeeze(-1)
        destination_logits = torch.log(intent.clamp_min(1e-12)) + destination_delta
        if self.local_destination_response and destination_response_data is not None:
            action_pair, old_intent, response_mask, _ = destination_response_data
            response_hidden = hidden[:, :, None, :].expand(-1, -1, action_pair.shape[2], -1)
            strength = self.destination_response_head(torch.cat([
                response_hidden, action_pair, old_intent,
            ], dim=-1)).squeeze(-1) * response_mask
            exit_indices = torch.arange(intent.shape[2], device=intent.device)
            new_mask = exit_indices.view(1, 1, -1) == batch["action_new_target"].unsqueeze(-1)
            old_mask = exit_indices.view(1, 1, -1) == batch["action_old_target"].unsqueeze(-1)
            direction = new_mask.to(destination_logits.dtype) - old_mask.to(destination_logits.dtype)
            destination_logits = destination_logits + (
                strength.unsqueeze(-1) * direction[:, None, :, :]).sum(dim=2)
        destination_logits = destination_logits.masked_fill(~pair_mask, -1e9)
        current_total = (core[..., 0] * batch["area"] * cell_mask).sum(dim=1)
        raw_total = (raw_density * batch["area"] * cell_mask).sum(dim=1)
        pooled = (hidden * cell_mask.unsqueeze(-1)).sum(dim=1) / cell_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        if self.action_invariant_alive:
            observed_exit_pair = torch.cat([
                exit_offsets, exit_distance, observed_intent.unsqueeze(-1),
                density.unsqueeze(2).expand(-1, -1, exit_mask.shape[1], 1),
            ], dim=-1)
            observed_encoded = self.exit_encoder(observed_exit_pair) * pair_mask.unsqueeze(-1)
            observed_mean = observed_encoded.sum(dim=2) / pair_mask.sum(dim=2).clamp_min(1).unsqueeze(-1)
            observed_weighted = (observed_encoded * observed_intent.unsqueeze(-1)).sum(dim=2)
            observed_context = torch.cat([observed_mean, observed_weighted], dim=-1)
            action_free_hidden = self.trunk(torch.cat([
                cell_features, neighbor, observed_context, sign_context,
                torch.zeros_like(action_context), torch.zeros_like(action_count),
            ], dim=-1))
            pooled = (action_free_hidden * cell_mask.unsqueeze(-1)).sum(dim=1) / cell_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        alive = current_total * evacuation_survival_fraction(
            self.alive_head(pooled).squeeze(-1), batch["horizon"], self.evacuation_link)
        safe_raw = torch.where(raw_total[:, None] > 1e-8, raw_density, core[..., 0])
        safe_total = (safe_raw * batch["area"] * cell_mask).sum(dim=1)
        scale = torch.where(safe_total > 1e-8, alive / safe_total.clamp_min(1e-8), torch.zeros_like(alive))
        density = safe_raw * scale[:, None]
        occupied = (density > 1e-6).to(core.dtype) * cell_mask.to(core.dtype)
        speed, vx, vz = speed * occupied, vx * occupied, vz * occupied
        density = density * cell_mask.to(core.dtype)
        if self.explicit_unassigned:
            unassigned = (current_unassigned + self.unassigned_head(hidden).squeeze(-1)).clamp(0.0, 1.0)
        else:
            unassigned = torch.zeros_like(density)
        responder_logits = density.new_zeros(
            density.shape[0], density.shape[1], batch["action_mask"].shape[1])
        responder_available = torch.zeros_like(responder_logits)
        responder_counts = torch.zeros_like(responder_logits)
        if ((self.local_responder_mass or self.eligible_conditioned_responder or self.deterministic_eligible_responder)
                and destination_response_data is not None):
            action_pair, old_intent, _, responder_mask = destination_response_data
            response_hidden = hidden[:, :, None, :].expand(-1, -1, action_pair.shape[2], -1)
            response_features = torch.cat([
                response_hidden, action_pair, old_intent,
            ], dim=-1)
            short = ((batch["requested_horizon"] <= 2.0 + 1e-6)
                     & (batch["horizon"] <= 2.0 + 1e-6)).view(-1, 1, 1)
            source_active = torch.where(
                batch["source_eligible"].view(-1, 1, 1), torch.ones_like(short), short)
            if self.deterministic_eligible_responder:
                if action_pair.shape[2] > 1 or torch.any(batch["source_eligible"]):
                    responder_available = batch["action_eligible_set"] * responder_mask * source_active
                else:
                    responder_available = (batch["action_eligible"].unsqueeze(-1)
                                           * responder_mask * short)
            elif self.eligible_conditioned_responder:
                eligibility = torch.stack([
                    batch["action_eligible"], batch["action_readable"],
                    batch["action_same_target"], batch["action_cooldown_blocked"],
                    batch["action_guidance_blocked"], batch["action_noncompliant"],
                    batch["action_queued"],
                ], dim=-1) / 25.0
                eligibility = eligibility[:, :, None, :].expand(
                    -1, -1, action_pair.shape[2], -1)
                responder_logits = self.eligible_responder_head(torch.cat([
                    response_features, eligibility,
                ], dim=-1)).squeeze(-1)
                responder_available = (batch["action_eligible"].unsqueeze(-1)
                                       * responder_mask * short)
            else:
                responder_logits = self.responder_mass_head(response_features).squeeze(-1)
                current_count = core[..., 0] * batch["area"]
                responder_available = (current_count.unsqueeze(-1) * old_intent.squeeze(-1)
                                       * responder_mask * short)
            if self.deterministic_eligible_responder:
                responder_counts = responder_available
            else:
                responder_counts = (responder_available * torch.sigmoid(responder_logits))
            responder_logits = responder_logits * responder_mask * short
        return {
            "density": density, "speed": speed, "vx": vx, "vz": vz,
            "destination_logits": destination_logits, "alive": alive, "unassigned": unassigned,
            "response_intent": intent, "response_unassigned": current_unassigned,
            "current_total": current_total, "predicted_evac": current_total - alive,
            "hidden": hidden,
            "responder_logits": responder_logits,
            "responder_available": responder_available,
            "responder_count_per_action": responder_counts,
        }


class RegionalTransportFieldModel(RegionalFieldModel):
    def __init__(self, *args, **kwargs):
        learn_route_flux = kwargs.pop("learn_route_flux", False)
        super().__init__(*args, **kwargs)
        self.flux_head = nn.Linear(self.hidden_dim, 1)
        self.learn_route_flux = bool(learn_route_flux)
        if self.learn_route_flux:
            self.route_logit_head = nn.Linear(self.hidden_dim, 1)
            nn.init.zeros_(self.route_logit_head.weight)
            nn.init.zeros_(self.route_logit_head.bias)
        nn.init.zeros_(self.flux_head.weight)
        nn.init.zeros_(self.flux_head.bias)

    def forward(self, batch):
        if batch["action_mask"].any() and torch.any(
                torch.abs(batch["action_relative_t"][batch["action_mask"]]) > 1e-6):
            raise ValueError("P1 transport does not support nonzero future actions; use event-split stepping")
        output = super().forward(batch)
        hidden = output.pop("hidden")
        core = _core(batch, "current")
        cell_mask = batch["cell_mask"]
        count = core[..., 0] * batch["area"]
        batch_size, max_cells = count.shape
        indices = torch.arange(max_cells, device=count.device).view(1, -1).expand(batch_size, -1)
        nx, nz = batch["grid_nx"].view(-1, 1), batch["grid_nz"].view(-1, 1)
        ix, iz = indices % nx, indices // nx
        batch_index = torch.arange(batch_size, device=count.device)[:, None]
        raw_fluxes, donors, receivers, edge_hiddens = [], [], [], []
        for dx, dz, connect_index in [(1, 0, 0), (0, 1, 1)]:
            neighbor = (indices + dx + dz * nx).clamp(0, max_cells - 1)
            valid = ((ix + dx < nx) & (iz + dz < nz) & cell_mask
                     & cell_mask[batch_index, neighbor])
            edge_hidden = 0.5 * (hidden + hidden[batch_index, neighbor])
            edge_hiddens.append(edge_hidden)
            velocity = self.flux_head(edge_hidden).squeeze(-1)
            positive = velocity >= 0.0
            donor = torch.where(positive, indices, neighbor)
            receiver = torch.where(positive, neighbor, indices)
            donor_density = core[..., 0][batch_index, donor]
            face_width = batch["grid_cell"].view(-1, 1)
            magnitude = torch.where(velocity >= 0.0, velocity, -velocity)
            raw = (magnitude * donor_density * batch["connect"][..., connect_index]
                   * face_width * valid.to(count.dtype))
            raw_fluxes.append(raw)
            donors.append(donor)
            receivers.append(receiver)
        raw = torch.cat(raw_fluxes, dim=1)
        donor_indices, receiver_indices = torch.cat(donors, dim=1), torch.cat(receivers, dim=1)
        short = ((batch["requested_horizon"] <= 0.5 + 1e-6)
                 & (batch["horizon"] <= 0.5 + 1e-6)
                 & self.short_conservative_fallback)
        receiver_moved = None
        route_moved = None
        if self.route_conditioned_flux:
            if self.nav_route_prior and not torch.any(batch["route_prior_available"]):
                raise ValueError("nav_route_prior requires route_directions")
            centers = _centers(batch)
            donor_centers = centers[batch_index, donor_indices]
            receiver_centers = centers[batch_index, receiver_indices]
            edge_direction = receiver_centers - donor_centers
            edge_direction = edge_direction / torch.linalg.vector_norm(
                edge_direction, dim=-1, keepdim=True).clamp_min(1e-8)
            exit_offsets = batch["exit_positions"][:, None, :, :] - donor_centers[:, :, None, :]
            exit_direction = exit_offsets / torch.linalg.vector_norm(
                exit_offsets, dim=-1, keepdim=True).clamp_min(1e-8)
            if self.nav_route_prior:
                exit_direction = batch["route_directions"][batch_index, donor_indices]
            alignment = (edge_direction[:, :, None, :] * exit_direction).sum(dim=-1)
            route_logits = self.route_sharpness * alignment
            if self.learn_route_flux:
                route_logits = route_logits + self.route_logit_head(
                    torch.cat(edge_hiddens, dim=1)).squeeze(-1).unsqueeze(-1)
            route_weight = 2.0 * torch.sigmoid(route_logits)
            response_unassigned = output["response_unassigned"]
            response_intent = output["response_intent"] * (1.0 - response_unassigned).unsqueeze(-1)
            raw_destination = (raw.unsqueeze(-1) * response_intent[batch_index, donor_indices]
                               * route_weight)
            raw_unassigned = raw * response_unassigned[batch_index, donor_indices]
            raw_destination = torch.where(
                short.view(-1, 1, 1), torch.zeros_like(raw_destination), raw_destination)
            raw_unassigned = torch.where(
                short.view(-1, 1), torch.zeros_like(raw_unassigned), raw_unassigned)
            base_unassigned = response_unassigned * count
            base_destination = output["response_intent"] * (count - base_unassigned).unsqueeze(-1)
            moved_destination, moved_unassigned, transported = route_cohort_transport(
                base_destination, base_unassigned, raw_destination, raw_unassigned,
                donor_indices, receiver_indices, batch["horizon"],
                batch["area"] if self.receiver_capacity else None, self.receiver_density)
            route_moved = moved_destination, moved_unassigned
        elif self.receiver_capacity:
            base_unassigned = output["response_unassigned"] * count
            base_destination = output["response_intent"] * (count - base_unassigned).unsqueeze(-1)
            limited_raw = torch.where(short.view(-1, 1), torch.zeros_like(raw), raw)
            moved_destination, moved_unassigned, transported = conservative_receiver_cohort_transport(
                base_destination, base_unassigned, limited_raw, donor_indices, receiver_indices,
                batch["horizon"], batch["area"], self.receiver_density)
            receiver_moved = moved_destination, moved_unassigned
        else:
            transported = conservative_transport(
                count, raw, donor_indices, receiver_indices, batch["horizon"])
        transported = torch.where(short.view(-1, 1), count, transported)
        transport_density = (transported / batch["area"].clamp_min(1e-8)) * cell_mask.to(count.dtype)
        transport_total = transported.sum(dim=1)
        alive = output["alive"]
        scale = torch.where(transport_total > 1e-8, alive / transport_total.clamp_min(1e-8),
                            torch.zeros_like(alive))
        density = transport_density * scale[:, None]
        exit_evac = count.new_zeros((batch_size, batch["exit_positions"].shape[1]))
        if self.destination_cohort_transport:
            if route_moved is not None:
                moved_destination, moved_unassigned = route_moved
            elif receiver_moved is None:
                cohort_raw = torch.where(short.view(-1, 1), torch.zeros_like(raw), raw)
                base_unassigned = output["response_unassigned"] * count
                base_destination = output["response_intent"] * (count - base_unassigned).unsqueeze(-1)
                moved_destination, moved_unassigned = conservative_cohort_transport(
                    base_destination, base_unassigned, cohort_raw, donor_indices,
                    receiver_indices, batch["horizon"])
            else:
                moved_destination, moved_unassigned = receiver_moved
            if self.exit_sink:
                if not torch.all(batch["exit_state_available"]):
                    raise ValueError("exit_sink requires current exit states for every group")
                moved_destination, moved_unassigned, exit_evac = exit_capacity_sink(
                    moved_destination, moved_unassigned, batch["exit_positions"],
                    batch["exit_state_current"][..., 2], _centers(batch), batch["grid_cell"],
                    batch["horizon"], cell_mask, batch["exit_mask"],
                    self.exit_specific_flow, self.exit_zone_depth)
                transported = moved_destination.sum(dim=-1) + moved_unassigned
                transport_density = (transported / batch["area"].clamp_min(1e-8)) * cell_mask.to(count.dtype)
                alive = transported.sum(dim=1)
                scale = torch.ones_like(alive)
                density = transport_density
            moved_destination = moved_destination * scale[:, None, None]
            moved_unassigned = moved_unassigned * scale[:, None]
            final_count = density * batch["area"]
            assigned = moved_destination.sum(dim=-1)
            destination_fraction = torch.where(
                assigned.unsqueeze(-1) > 1e-8,
                moved_destination / assigned.clamp_min(1e-8).unsqueeze(-1),
                output["response_intent"])
            output["destination_logits"] = torch.log(destination_fraction.clamp_min(1e-12))
            output["unassigned"] = torch.where(
                final_count > 1e-8, moved_unassigned / final_count.clamp_min(1e-8),
                output["response_unassigned"])
            pair_mask = cell_mask[..., None] & batch["exit_mask"][:, None, :]
            output["destination_logits"] = output["destination_logits"].masked_fill(~pair_mask, -1e9)
        velocity = core[..., 1:] + 1.5 * self.velocity_head(hidden)
        velocity = torch.where(short.view(-1, 1, 1), core[..., 1:], velocity)
        occupied = (density > 1e-6).to(count.dtype) * cell_mask.to(count.dtype)
        speed = velocity[..., 0].clamp(0.0, 3.0) * occupied
        vx = velocity[..., 1].clamp(-3.0, 3.0) * occupied
        vz = velocity[..., 2].clamp(-3.0, 3.0) * occupied
        responder_counts = output["responder_count_per_action"]
        source_response = (self.deterministic_eligible_responder and torch.any(batch["source_eligible"])
                           and (torch.any(batch["action_eligible_source"] > 0.0)
                                or torch.any(batch["action_eligible_unassigned"] > 0.0)))
        pre_source_response = bool(self.response_before_transport and self.deterministic_eligible_responder
                                   and torch.any(batch["source_eligible"]))
        if ((self.local_responder_mass or self.eligible_conditioned_responder or self.deterministic_eligible_responder)
                and (torch.any(responder_counts > 0.0) or source_response)
                and not pre_source_response):
            base_fraction = torch.softmax(output["destination_logits"], dim=-1)
            final_count = density * batch["area"]
            if self.deterministic_eligible_responder and torch.any(batch["source_eligible"]):
                base_unassigned = output["unassigned"] * final_count
                base_destination = (base_fraction * (final_count - base_unassigned).unsqueeze(-1))
                adjusted, remaining, applied_source, applied_unassigned = joint_source_eligible_transfer(
                    base_destination, base_unassigned, batch["action_eligible_source"],
                    batch["action_eligible_unassigned"], batch["action_new_target"])
                assigned = final_count - remaining
                adjusted_fraction = adjusted / assigned.clamp_min(1e-8).unsqueeze(-1)
                adjusted_fraction = torch.where(
                    assigned.unsqueeze(-1) > 1e-8, adjusted_fraction, base_fraction)
                output["unassigned"] = torch.where(
                    final_count > 1e-8, remaining / final_count.clamp_min(1e-8), output["unassigned"])
                active = (applied_source.sum(dim=-1) + applied_unassigned).sum(dim=-1) > 0.0
            else:
                base_destination = base_fraction * final_count.unsqueeze(-1)
                if (self.deterministic_eligible_responder
                        and batch["action_old_target"].shape[1] > 1):
                    adjusted, applied = joint_eligible_transfer(
                        base_destination, responder_counts,
                        batch["action_old_target"], batch["action_new_target"])
                else:
                    base_old = base_destination.gather(
                        2, batch["action_old_target"].clamp_min(0)[:, None, :].expand(
                            -1, final_count.shape[1], -1))
                    applied = torch.minimum(responder_counts, base_old)
                    exit_indices = torch.arange(base_destination.shape[-1], device=base_destination.device)
                    new_mask = exit_indices.view(1, 1, -1) == batch["action_new_target"].unsqueeze(-1)
                    old_mask = exit_indices.view(1, 1, -1) == batch["action_old_target"].unsqueeze(-1)
                    direction = new_mask.to(density.dtype) - old_mask.to(density.dtype)
                    adjusted = base_destination + (
                        applied.unsqueeze(-1) * direction[:, None, :, :]).sum(dim=2)
                adjusted_fraction = adjusted / final_count.clamp_min(1e-8).unsqueeze(-1)
                adjusted_fraction = torch.where(
                    final_count.unsqueeze(-1) > 1e-8, adjusted_fraction, base_fraction)
                active = applied.sum(dim=-1) > 0.0
            response_logits = torch.log(adjusted_fraction.clamp_min(1e-12))
            output["destination_logits"] = torch.where(
                active.unsqueeze(-1), response_logits, output["destination_logits"])
            pair_mask = cell_mask[..., None] & batch["exit_mask"][:, None, :]
            output["destination_logits"] = output["destination_logits"].masked_fill(~pair_mask, -1e9)
        output.update({
            "density": density, "speed": speed, "vx": vx, "vz": vz,
            "transported_count": transported, "current_total": transport_total,
            "alive": alive, "predicted_evac": transport_total - alive,
            "predicted_exit_evac": exit_evac,
        })
        return output


def make_regional_field_model(config):
    model_class = RegionalTransportFieldModel if config.get("transport", False) else RegionalFieldModel
    return model_class(
        hidden=int(config.get("hidden", 96)),
        evacuation_link=config.get("evacuation_link", "sigmoid"),
        density_time_gate=config.get("density_time_gate", False),
        local_action=config.get("local_action", False),
        local_destination_response=config.get("local_destination_response", False),
        local_responder_mass=config.get("local_responder_mass", False),
        eligible_conditioned_responder=config.get("eligible_conditioned_responder", False),
        deterministic_eligible_responder=config.get("deterministic_eligible_responder", False),
        short_conservative_fallback=config.get("short_conservative_fallback", False),
        explicit_unassigned=config.get("explicit_unassigned", False),
        response_before_transport=config.get("response_before_transport", False),
        destination_cohort_transport=config.get("destination_cohort_transport", False),
        receiver_capacity=config.get("receiver_capacity", False),
        receiver_density=config.get("receiver_density", 1.76),
        route_conditioned_flux=config.get("route_conditioned_flux", False),
        route_sharpness=config.get("route_sharpness", 2.0),
        learn_route_flux=config.get("learn_route_flux", False),
        nav_route_prior=config.get("nav_route_prior", False),
        exit_sink=config.get("exit_sink", False),
        exit_specific_flow=config.get("exit_specific_flow", 1.3),
        exit_zone_depth=config.get("exit_zone_depth", 2.0),
        action_invariant_alive=config.get("action_invariant_alive", False))


def same_state_action_pairs(data):
    from station_rl.regional_field_eval import static_pair_indices

    pairs = []
    for intervention, static in static_pair_indices(data).items():
        if not data["group_action_mask"][intervention].any():
            continue
        if np.array_equal(data[f"group_current_{intervention}"], data[f"group_current_{static}"]):
            pairs.append((int(intervention), int(static)))
    return sorted(pairs)


def responder_mass_loss(output, batch):
    logits = output["responder_logits"]
    available = output["responder_available"]
    if logits.shape[-1] == 0 or not batch["response_mask"].any():
        return logits.sum() * 0.0
    target = batch["responder_early"].unsqueeze(-1)
    valid = batch["response_mask"].view(-1, 1, 1) & (available > 1e-6)
    if not valid.any():
        return logits.sum() * 0.0
    nll = available * nn.functional.softplus(logits) - target * logits
    return nll[valid].sum() / available[valid].sum().clamp_min(1.0)


def eligible_responder_loss(output, batch):
    return responder_mass_loss(output, batch)


def destination_action_effect_loss(intervention_output, intervention_batch, static_output, static_batch):
    area = intervention_batch["area"]
    mask = intervention_batch["cell_mask"] & static_batch["cell_mask"]
    exits = intervention_batch["exit_mask"].shape[1]
    intervention_future_count = _core(intervention_batch, "future")[..., 0] * area
    static_future_count = _core(static_batch, "future")[..., 0] * area
    true_destination = (intervention_batch["future"][..., :exits] * intervention_future_count.unsqueeze(-1)
                        * (1.0 - intervention_batch["future_unassigned"]).unsqueeze(-1)
                        - static_batch["future"][..., :exits] * static_future_count.unsqueeze(-1)
                        * (1.0 - static_batch["future_unassigned"]).unsqueeze(-1))
    predicted_destination = (
        torch.softmax(intervention_output["destination_logits"], dim=-1)
        * intervention_output["density"].unsqueeze(-1) * area.unsqueeze(-1)
        * (1.0 - intervention_output["unassigned"]).unsqueeze(-1)
        - torch.softmax(static_output["destination_logits"], dim=-1)
        * static_output["density"].unsqueeze(-1) * area.unsqueeze(-1)
        * (1.0 - static_output["unassigned"]).unsqueeze(-1))
    return torch.abs(predicted_destination - true_destination)[mask].mean()


def action_effect_loss(intervention_output, intervention_batch, static_output, static_batch):
    area = intervention_batch["area"]
    mask = intervention_batch["cell_mask"] & static_batch["cell_mask"]
    predicted_count = (intervention_output["density"] - static_output["density"]) * area
    true_count = (_core(intervention_batch, "future")[..., 0]
                  - _core(static_batch, "future")[..., 0]) * area
    count = torch.abs(predicted_count - true_count)[mask].mean()
    predicted_density = intervention_output["density"] - static_output["density"]
    true_density = (_core(intervention_batch, "future")[..., 0]
                    - _core(static_batch, "future")[..., 0])
    density = torch.abs(predicted_density - true_density)[mask].mean()
    exits = intervention_batch["exit_mask"].shape[1]
    intervention_future_count = _core(intervention_batch, "future")[..., 0] * area
    static_future_count = _core(static_batch, "future")[..., 0] * area
    true_destination = (intervention_batch["future"][..., :exits] * intervention_future_count.unsqueeze(-1)
                        * (1.0 - intervention_batch["future_unassigned"]).unsqueeze(-1)
                        - static_batch["future"][..., :exits] * static_future_count.unsqueeze(-1)
                        * (1.0 - static_batch["future_unassigned"]).unsqueeze(-1))
    predicted_destination = (
        torch.softmax(intervention_output["destination_logits"], dim=-1)
        * intervention_output["density"].unsqueeze(-1) * area.unsqueeze(-1)
        * (1.0 - intervention_output["unassigned"]).unsqueeze(-1)
        - torch.softmax(static_output["destination_logits"], dim=-1)
        * static_output["density"].unsqueeze(-1) * area.unsqueeze(-1)
        * (1.0 - static_output["unassigned"]).unsqueeze(-1))
    destination = torch.abs(predicted_destination - true_destination)[mask].mean()
    return count + density + 0.1 * destination


def regional_field_loss(output, batch):
    area, mask = batch["area"], batch["cell_mask"]
    current_count = _core(batch, "current")[..., 0] * area
    future_count = _core(batch, "future")[..., 0] * area
    predicted_count = output["density"] * area
    count = torch.abs(predicted_count - future_count)[mask].mean()
    density = torch.abs(output["density"] - _core(batch, "future")[..., 0])[mask].mean()
    occupied = ((current_count + future_count) > 1e-6) & mask
    if occupied.any():
        future_core = _core(batch, "future")
        predicted_core = torch.stack([output["speed"], output["vx"], output["vz"]], dim=-1)
        velocity = torch.abs(predicted_core - future_core[..., 1:])[occupied].mean()
    else:
        velocity = output["density"].sum() * 0.0
    future_destination = (batch["future"][..., :batch["exit_mask"].shape[1]]
                          * future_count.unsqueeze(-1)
                          * (1.0 - batch["future_unassigned"]).unsqueeze(-1))
    predicted_destination = (torch.softmax(output["destination_logits"], dim=-1)
                             * predicted_count.unsqueeze(-1)
                             * (1.0 - output.get("unassigned", torch.zeros_like(output["density"]))).unsqueeze(-1))
    destination = torch.abs(predicted_destination - future_destination)[mask].mean()
    unassigned = torch.abs(
        output.get("unassigned", torch.zeros_like(output["density"]))
        - batch["future_unassigned"])[mask].mean()
    future_alive = future_count.sum(dim=1)
    alive = (torch.abs(output["alive"] - future_alive)
             / output["current_total"].clamp_min(1.0)).mean()
    return {
        "loss": count + density + 0.1 * velocity + 0.1 * destination + 0.1 * alive + 0.1 * unassigned,
        "count": count, "density": density, "velocity": velocity,
        "destination": destination, "alive": alive, "unassigned": unassigned,
    }


def rollout_target_pairs(data, target_horizons=(2.0, 4.0), step=1.0):
    groups = len(data["group_current_t"])
    targets = {}
    for group in range(groups):
        key = (int(data["group_source"][group]), round(float(data["group_current_t"][group]), 6),
               int(data["group_layout_id"][group]), int(data["group_spawn_id"][group]),
               int(data["group_replica"][group]), int(data["group_arm"][group]),
               round(float(data["group_requested_horizon"][group]), 6))
        if key in targets:
            raise ValueError(f"duplicate rollout target key: {key}")
        targets[key] = group
    result = []
    for anchor in range(groups):
        if not np.isclose(data["group_requested_horizon"][anchor], step):
            continue
        for horizon in target_horizons:
            steps = int(round(float(horizon) / float(step)))
            if not np.isclose(steps * float(step), float(horizon)):
                raise ValueError("rollout target horizon is not divisible by step")
            key = (int(data["group_source"][anchor]), round(float(data["group_current_t"][anchor]), 6),
                   int(data["group_layout_id"][anchor]), int(data["group_spawn_id"][anchor]),
                   int(data["group_replica"][anchor]), int(data["group_arm"][anchor]),
                   round(float(horizon), 6))
            if key not in targets:
                continue
            target = targets[key]
            if not np.array_equal(data[f"group_current_{anchor}"], data[f"group_current_{target}"]):
                raise ValueError(f"rollout anchor/target current differs: {anchor}, {target}")
            for name in ["action_mask", "action_sign_index", "action_old_target",
                         "action_new_target", "action_effective_t", "action_relative_t"]:
                if not np.array_equal(data[f"group_{name}"][anchor], data[f"group_{name}"][target]):
                    raise ValueError(f"rollout anchor/target {name} differs: {anchor}, {target}")
            result.append({"anchor": anchor, "target": target, "steps": steps})
    return sorted(result, key=lambda row: (row["anchor"], row["steps"]))


def rollout_model_batch(model, batch, steps, step=1.0):
    steps = int(steps)
    step = float(step)
    if steps < 1 or not np.isfinite(step) or step <= 0.0:
        raise ValueError("rollout steps and step must be positive")
    work = dict(batch)
    work["horizon"] = torch.full_like(work["horizon"], step)
    work["requested_horizon"] = torch.full_like(work["requested_horizon"], step)
    output = None
    for _ in range(steps):
        output = model(work)
        exits = work["exit_mask"].shape[1]
        destination = (torch.softmax(output["destination_logits"], dim=-1)
                       * (1.0 - output["unassigned"]).unsqueeze(-1))
        assigned = destination.sum(dim=-1, keepdim=True)
        feedback_destination = torch.where(
            assigned > 1e-8, destination / assigned.clamp_min(1e-8), torch.zeros_like(destination))
        work["current"] = torch.cat([
            feedback_destination, output["speed"].unsqueeze(-1), output["vx"].unsqueeze(-1),
            output["vz"].unsqueeze(-1), output["density"].unsqueeze(-1)], dim=-1)
        work["current_unassigned"] = (1.0 - assigned.squeeze(-1)).clamp(0.0, 1.0)
        targets = work["sign_targets"]
        for action in range(work["action_mask"].shape[1]):
            valid = work["action_mask"][:, action].unsqueeze(1)
            sign = work["action_sign_index"][:, action].clamp_min(0).unsqueeze(1)
            new_target = work["action_new_target"][:, action].clamp_min(0).unsqueeze(1)
            previous = targets.gather(1, sign)
            targets = targets.scatter(1, sign, torch.where(valid, new_target, previous))
        work["sign_targets"] = targets
        work["action_mask"] = torch.zeros_like(work["action_mask"])
        work["action_relative_t"] = torch.zeros_like(work["action_relative_t"])
        for name in ["action_eligible_set", "action_eligible_source",
                     "action_eligible_unassigned", "action_eligible"]:
            work[name] = torch.zeros_like(work[name])
        work["current_t"] = work["current_t"] + step
    return output, work


def train_regional_field_model(train, val, config, initial_model=None):
    torch.manual_seed(int(config.get("seed", 0)))
    device = torch.device(config.get("device", "cpu"))
    model = make_regional_field_model(config).to(device) if initial_model is None else initial_model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    epochs = int(config.get("epochs", 12))
    batch_groups = int(config.get("batch_groups", 16))
    effect_weight = float(config.get("action_effect_weight", 0.0))
    destination_effect_weight = float(config.get("destination_effect_weight", 0.0))
    use_effect = bool(effect_weight or destination_effect_weight)
    rollout_weight = float(config.get("rollout_weight", 0.0))
    rollout_step = float(config.get("rollout_step", 1.0))
    rollout_horizons = tuple(config.get("rollout_horizons", (2.0, 4.0)))
    train_rollout = rollout_target_pairs(train, rollout_horizons, rollout_step) if rollout_weight else []
    val_rollout = rollout_target_pairs(val, rollout_horizons, rollout_step) if rollout_weight else []
    if rollout_weight and (not train_rollout or not val_rollout):
        raise ValueError("rollout training requires train and validation anchor/target pairs")
    train_pairs = same_state_action_pairs(train) if use_effect else []
    val_pairs = same_state_action_pairs(val) if use_effect else []
    if use_effect and (not train_pairs or not val_pairs):
        raise ValueError("action-effect training requires same-state train and validation pairs")
    best_state, best_val, best_epoch, history = None, float("inf"), -1, []
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        order = rng.permutation(len(train["group_current_t"]))
        train_losses = []
        for start in range(0, len(order), batch_groups):
            batch = collate_regional_groups(train, order[start:start + batch_groups], device)
            loss = regional_field_loss(model(batch), batch)["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        train_effect_losses = []
        train_destination_effect_losses = []
        if use_effect:
            effect_order = rng.permutation(len(train_pairs))
            for start in range(0, len(effect_order), batch_groups):
                selected = effect_order[start:start + batch_groups]
                intervention_indices = [train_pairs[index][0] for index in selected]
                static_indices = [train_pairs[index][1] for index in selected]
                intervention = collate_regional_groups(train, intervention_indices, device)
                static = collate_regional_groups(train, static_indices, device)
                intervention_output = model(intervention)
                static_output = model(static)
                effect = action_effect_loss(intervention_output, intervention, static_output, static)
                destination_effect = destination_action_effect_loss(
                    intervention_output, intervention, static_output, static)
                combined = effect_weight * effect + destination_effect_weight * destination_effect
                optimizer.zero_grad()
                combined.backward()
                optimizer.step()
                train_effect_losses.append(float(effect.detach()))
                train_destination_effect_losses.append(float(destination_effect.detach()))
        train_rollout_losses, train_rollout_counts = [], []
        if rollout_weight:
            for steps in sorted({row["steps"] for row in train_rollout}):
                rows = [row for row in train_rollout if row["steps"] == steps]
                rollout_order = rng.permutation(len(rows))
                for start in range(0, len(rows), batch_groups):
                    selected = rollout_order[start:start + batch_groups]
                    batch = collate_regional_groups(
                        train, [rows[index]["anchor"] for index in selected], device)
                    target = collate_regional_groups(
                        train, [rows[index]["target"] for index in selected], device)
                    batch["future"] = target["future"]
                    batch["future_unassigned"] = target["future_unassigned"]
                    output, rolled = rollout_model_batch(model, batch, steps, rollout_step)
                    loss = regional_field_loss(output, rolled)["loss"]
                    optimizer.zero_grad()
                    (rollout_weight * loss).backward()
                    optimizer.step()
                    train_rollout_losses.append(float(loss.detach()))
                    train_rollout_counts.append(len(selected))
        model.eval()
        val_losses, val_counts = [], []
        with torch.no_grad():
            for start in range(0, len(val["group_current_t"]), batch_groups):
                indices = np.arange(start, min(start + batch_groups, len(val["group_current_t"])))
                batch = collate_regional_groups(val, indices, device)
                loss = regional_field_loss(model(batch), batch)["loss"]
                val_losses.append(float(loss))
                val_counts.append(len(indices))
        field_val_loss = float(np.average(val_losses, weights=val_counts))
        val_effect_loss = 0.0
        val_destination_effect_loss = 0.0
        if use_effect:
            effect_values, effect_counts = [], []
            destination_effect_values = []
            with torch.no_grad():
                for start in range(0, len(val_pairs), batch_groups):
                    pairs = val_pairs[start:start + batch_groups]
                    intervention = collate_regional_groups(val, [pair[0] for pair in pairs], device)
                    static = collate_regional_groups(val, [pair[1] for pair in pairs], device)
                    intervention_output = model(intervention)
                    static_output = model(static)
                    effect = action_effect_loss(intervention_output, intervention, static_output, static)
                    destination_effect = destination_action_effect_loss(
                        intervention_output, intervention, static_output, static)
                    effect_values.append(float(effect))
                    destination_effect_values.append(float(destination_effect))
                    effect_counts.append(len(pairs))
            val_effect_loss = float(np.average(effect_values, weights=effect_counts))
            val_destination_effect_loss = float(np.average(destination_effect_values, weights=effect_counts))
        val_rollout_loss = 0.0
        if rollout_weight:
            rollout_values, rollout_counts = [], []
            with torch.no_grad():
                for steps in sorted({row["steps"] for row in val_rollout}):
                    rows = [row for row in val_rollout if row["steps"] == steps]
                    for start in range(0, len(rows), batch_groups):
                        selected = rows[start:start + batch_groups]
                        batch = collate_regional_groups(
                            val, [row["anchor"] for row in selected], device)
                        target = collate_regional_groups(
                            val, [row["target"] for row in selected], device)
                        batch["future"] = target["future"]
                        batch["future_unassigned"] = target["future_unassigned"]
                        output, rolled = rollout_model_batch(model, batch, steps, rollout_step)
                        loss = regional_field_loss(output, rolled)["loss"]
                        rollout_values.append(float(loss))
                        rollout_counts.append(len(selected))
            val_rollout_loss = float(np.average(rollout_values, weights=rollout_counts))
        val_loss = (field_val_loss + effect_weight * val_effect_loss
                    + destination_effect_weight * val_destination_effect_loss
                    + rollout_weight * val_rollout_loss)
        train_loss = float(np.mean(train_losses))
        history_row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        if effect_weight:
            history_row.update({
                "train_loss": train_loss + effect_weight * float(np.mean(train_effect_losses)),
                "train_effect_loss": float(np.mean(train_effect_losses)),
                "val_field_loss": field_val_loss, "val_effect_loss": val_effect_loss,
            })
        if destination_effect_weight:
            history_row.update({
                "train_loss": history_row["train_loss"] + destination_effect_weight * float(
                    np.mean(train_destination_effect_losses)),
                "train_destination_effect_loss": float(np.mean(train_destination_effect_losses)),
                "val_field_loss": field_val_loss,
                "val_destination_effect_loss": val_destination_effect_loss,
            })
        if rollout_weight:
            train_rollout_loss = float(np.average(train_rollout_losses, weights=train_rollout_counts))
            history_row.update({
                "train_loss": history_row["train_loss"] + rollout_weight * train_rollout_loss,
                "train_rollout_loss": train_rollout_loss,
                "val_field_loss": field_val_loss,
                "val_rollout_loss": val_rollout_loss,
            })
        history.append(history_row)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"model": model, "state_dict": best_state, "history": history,
            "best_val_loss": best_val, "epoch": best_epoch}


def train_frozen_destination_response(base_saved, train, val, config):
    if any(key.startswith("destination_response_head") for key in base_saved["state_dict"]):
        raise ValueError("frozen destination training requires a base without an existing response head")
    torch.manual_seed(int(config.get("seed", 0)))
    device = torch.device(config.get("device", "cpu"))
    model_config = dict(base_saved["config"], local_destination_response=True)
    model = make_regional_field_model(model_config).to(device)
    incompatible = model.load_state_dict(base_saved["state_dict"], strict=False)
    expected_missing = {"destination_response_head.weight", "destination_response_head.bias"}
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError("base checkpoint is incompatible with the destination response head")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("destination_response_head."))
    optimizer = torch.optim.Adam(model.destination_response_head.parameters(),
                                 lr=float(config.get("learning_rate", 0.001)))
    epochs = int(config.get("epochs", 12))
    batch_groups = int(config.get("batch_groups", 16))
    weight = float(config.get("destination_effect_weight", 1.0))
    train_pairs, val_pairs = same_state_action_pairs(train), same_state_action_pairs(val)
    if not train_pairs or not val_pairs:
        raise ValueError("frozen destination training requires same-state train and validation pairs")
    best_state, best_val, best_epoch, history = None, float("inf"), -1, []
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        order = rng.permutation(len(train_pairs))
        train_values, train_counts = [], []
        for start in range(0, len(order), batch_groups):
            selected = order[start:start + batch_groups]
            intervention = collate_regional_groups(
                train, [train_pairs[index][0] for index in selected], device)
            static = collate_regional_groups(
                train, [train_pairs[index][1] for index in selected], device)
            loss = weight * destination_action_effect_loss(
                model(intervention), intervention, model(static), static)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_values.append(float(loss.detach()))
            train_counts.append(len(selected))
        model.eval()
        val_values, val_counts = [], []
        with torch.no_grad():
            for start in range(0, len(val_pairs), batch_groups):
                selected = val_pairs[start:start + batch_groups]
                intervention = collate_regional_groups(val, [pair[0] for pair in selected], device)
                static = collate_regional_groups(val, [pair[1] for pair in selected], device)
                loss = weight * destination_action_effect_loss(
                    model(intervention), intervention, model(static), static)
                val_values.append(float(loss))
                val_counts.append(len(selected))
        train_loss = float(np.average(train_values, weights=train_counts))
        val_loss = float(np.average(val_values, weights=val_counts))
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_destination_effect_loss": train_loss,
            "val_destination_effect_loss": val_loss,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"model": model, "state_dict": best_state, "history": history,
            "best_val_loss": best_val, "epoch": best_epoch}


def train_frozen_responder_mass(base_saved, train, val, config):
    eligible = bool(config.get("eligible_conditioned_responder", False))
    head_name = "eligible_responder_head" if eligible else "responder_mass_head"
    if any(key.startswith(("responder_mass_head", "eligible_responder_head"))
           for key in base_saved["state_dict"]):
        raise ValueError("frozen responder training requires a base without a responder head")
    torch.manual_seed(int(config.get("seed", 0)))
    device = torch.device(config.get("device", "cpu"))
    model = make_regional_field_model(dict(
        base_saved["config"], local_responder_mass=not eligible,
        eligible_conditioned_responder=eligible)).to(device)
    incompatible = model.load_state_dict(base_saved["state_dict"], strict=False)
    expected_missing = {f"{head_name}.weight", f"{head_name}.bias"}
    if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
        raise ValueError("base checkpoint is incompatible with the responder mass head")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(head_name + "."))
    head = getattr(model, head_name)
    optimizer = torch.optim.Adam(head.parameters(), lr=float(config.get("learning_rate", 0.001)))
    loss_function = eligible_responder_loss if eligible else responder_mass_loss
    epochs = int(config.get("epochs", 12))
    batch_groups = int(config.get("batch_groups", 16))
    train_indices = np.flatnonzero(train["group_response_mask"])
    val_indices = np.flatnonzero(val["group_response_mask"])
    if not len(train_indices) or not len(val_indices):
        raise ValueError("frozen responder training requires train and validation response groups")
    best_state, best_val, best_epoch, history = None, float("inf"), -1, []
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        order = rng.permutation(train_indices)
        train_values, train_counts = [], []
        for start in range(0, len(order), batch_groups):
            selected = order[start:start + batch_groups]
            batch = collate_regional_groups(train, selected, device)
            loss = loss_function(model(batch), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_values.append(float(loss.detach()))
            train_counts.append(len(selected))
        model.eval()
        val_values, val_counts = [], []
        with torch.no_grad():
            for start in range(0, len(val_indices), batch_groups):
                selected = val_indices[start:start + batch_groups]
                batch = collate_regional_groups(val, selected, device)
                loss = loss_function(model(batch), batch)
                val_values.append(float(loss))
                val_counts.append(len(selected))
        train_loss = float(np.average(train_values, weights=train_counts))
        val_loss = float(np.average(val_values, weights=val_counts))
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_responder_loss": train_loss, "val_responder_loss": val_loss,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"model": model, "state_dict": best_state, "history": history,
            "best_val_loss": best_val, "epoch": best_epoch}


def predict_regional_fields(model, data, batch_groups=16, device="cpu", group_mask=None):
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    groups = len(data["group_current_t"])
    selected = np.ones(groups, dtype=bool) if group_mask is None else np.asarray(group_mask, dtype=bool)
    indices = np.flatnonzero(selected)
    predictions = {}
    with torch.no_grad():
        for start in range(0, len(indices), batch_groups):
            group_indices = indices[start:start + batch_groups]
            batch = collate_regional_groups(data, group_indices, device)
            output = model(batch)
            for local, group in enumerate(group_indices):
                group = int(group)
                density_mass = (output["density"][local] * batch["area"][local]
                                * batch["cell_mask"][local]).sum()
                if not torch.isclose(output["alive"][local], density_mass, atol=1e-4, rtol=1e-5):
                    raise RuntimeError("regional alive and density mass are inconsistent")
                cells = int(data["group_grid_nx"][group] * data["group_grid_nz"][group])
                exits = int(data["group_exit_count"][group])
                destination = torch.softmax(output["destination_logits"][local, :cells, :exits], dim=-1)
                destination = destination * (1.0 - output["unassigned"][local, :cells, None])
                predictions[group] = np.column_stack([
                    destination.cpu().numpy(), output["speed"][local, :cells].cpu().numpy(),
                    output["vx"][local, :cells].cpu().numpy(), output["vz"][local, :cells].cpu().numpy(),
                    output["density"][local, :cells].cpu().numpy(),
                ]).astype(np.float32)
    return predictions


def rollout_regional_fields(model, data, step=1.0, group_mask=None, batch_groups=16, device="cpu"):
    step = float(step)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("rollout step must be finite and positive")
    groups = len(data["group_current_t"])
    selected = np.ones(groups, dtype=bool) if group_mask is None else np.asarray(group_mask, dtype=bool)
    if selected.shape != (groups,):
        raise ValueError("group mask has wrong shape")
    selected_indices = np.flatnonzero(selected)
    predictions = {}
    horizons = sorted({round(float(data["group_requested_horizon"][group]), 6)
                       for group in selected_indices})
    for horizon in horizons:
        original_groups = [int(group) for group in selected_indices
                           if np.isclose(data["group_requested_horizon"][group], horizon)]
        mask = np.zeros(groups, dtype=bool)
        mask[original_groups] = True
        work = subset_regional_data(data, mask)
        if horizon <= step + 1e-6:
            dt, steps = horizon, 1
        else:
            steps = int(round(horizon / step))
            if not np.isclose(steps * step, horizon):
                raise ValueError(f"horizon {horizon} is not divisible by rollout step {step}")
            dt = step
        for _ in range(steps):
            work["group_horizon"] = np.full(len(original_groups), dt, dtype=np.float32)
            work["group_requested_horizon"] = np.full(len(original_groups), dt, dtype=np.float32)
            work["group_future_t"] = work["group_current_t"] + dt
            current_predictions = predict_regional_fields(
                model, work, batch_groups=batch_groups, device=device)
            for local, original in enumerate(original_groups):
                targets = work[f"group_observed_sign_targets_{local}"].copy()
                for action in np.flatnonzero(work["group_action_mask"][local]):
                    sign = int(work["group_action_sign_index"][local, action])
                    targets[sign] = int(work["group_action_new_target"][local, action])
                work[f"group_observed_sign_targets_{local}"] = targets
                prediction = current_predictions[local]
                exits = int(work["group_exit_count"][local])
                feedback = prediction.copy()
                assigned = prediction[:, :exits].sum(axis=1, keepdims=True)
                np.divide(prediction[:, :exits], assigned, out=feedback[:, :exits],
                          where=assigned > 1e-8)
                work[f"group_current_{local}"] = feedback
                unassigned = np.clip(1.0 - assigned[:, 0], 0.0, 1.0)
                work[f"group_current_unassigned_{local}"] = unassigned.astype(np.float32)
                predictions[original] = prediction
            work["group_current_t"] = work["group_current_t"] + dt
            work["group_action_mask"][:] = False
            work["group_action_relative_t"][:] = 0.0
            for local in range(len(original_groups)):
                for name in ["eligible_set", "eligible_source", "eligible_unassigned", "eligible"]:
                    key = f"group_action_{name}_{local}"
                    if key in work:
                        work[key] = np.zeros_like(work[key])
    return predictions
