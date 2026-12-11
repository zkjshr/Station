import copy

import numpy as np
import torch

from station_rl.field_response_model import (
    FieldResponseMLP,
    _batch_indices,
    _tensors,
    field_loss,
)
from station_rl.paired_field import build_pair_index


def paired_delta_loss(intervention_output, static_output, intervention_future, static_future):
    n_exits = intervention_future.shape[1] - 4
    intervention_destination = torch.softmax(intervention_output["destination_logits"], dim=1)
    static_destination = torch.softmax(static_output["destination_logits"], dim=1)
    destination = torch.abs(
        intervention_destination - static_destination
        - (intervention_future[:, :n_exits] - static_future[:, :n_exits])).mean()
    velocity = torch.stack([
        torch.abs(intervention_output[key] - static_output[key]
                  - (intervention_future[:, n_exits + offset] - static_future[:, n_exits + offset]))
        for offset, key in enumerate(("speed", "vx", "vz"))
    ], dim=1).mean()
    density = torch.abs(
        intervention_output["density"] - static_output["density"]
        - (intervention_future[:, -1] - static_future[:, -1])).mean()
    return {
        "loss": destination + 0.5 * velocity + density,
        "destination": destination, "velocity": velocity, "density": density,
    }


def _pair_batches(pair_index, batch_pairs, rng=None):
    pairs = sorted(pair_index.items())
    order = np.arange(len(pairs)) if rng is None else rng.permutation(len(pairs))
    for start in range(0, len(order), batch_pairs):
        yield [pairs[int(index)] for index in order[start:start + batch_pairs]]


def _pair_forward(model, data, pairs, mean, std, device):
    intervention_indices = np.concatenate([
        np.flatnonzero(data["group"] == intervention) for intervention, _ in pairs])
    static_indices = np.concatenate([
        np.flatnonzero(data["group"] == static) for _, static in pairs])
    intervention = _tensors(data, intervention_indices, mean, std, device=device)
    static = _tensors(data, static_indices, mean, std, device=device)
    intervention_output = model(intervention["x"], intervention["current"])
    static_output = model(static["x"], static["current"])
    return paired_delta_loss(
        intervention_output, static_output, intervention["future"], static["future"])


def _absolute_loss(model, data, indices, mean, std, device, conservation_weight, response_weight):
    batch = _tensors(data, indices, mean, std, device=device)
    output = model(batch["x"], batch["current"])
    return field_loss(
        output, batch["current"], batch["future"], batch["walkable_area"],
        batch["group"], batch["responded"], response_weight=response_weight,
        conservation_weight=conservation_weight)["loss"]


def train_paired_model(train, val, config):
    torch.manual_seed(int(config.get("seed", 0)))
    mean = train["X"].mean(axis=0)
    std = np.maximum(train["X"].std(axis=0), 1e-6)
    device = torch.device(config.get("device", "cpu"))
    model = FieldResponseMLP(
        train["X"].shape[1], hidden=int(config.get("hidden", 96)),
        n_exits=train["current"].shape[1] - 4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    train_pairs, val_pairs = build_pair_index(train), build_pair_index(val)
    if not train_pairs or not val_pairs:
        raise ValueError("paired training requires train and val pairs")
    batch_groups = int(config.get("batch_groups", 8))
    batch_pairs = int(config.get("batch_pairs", batch_groups))
    delta_weight = float(config.get("delta_weight", 0.5))
    conservation_weight = float(config.get("conservation_weight", 0.1))
    response_weight = float(config.get("responded_weight", 4.0))
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    history = []
    for epoch in range(int(config.get("epochs", 12))):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        absolute_losses, delta_losses = [], []
        delta_components = []
        for indices in _batch_indices(train["group"], batch_groups, rng):
            loss = _absolute_loss(
                model, train, indices, mean, std, device, conservation_weight, response_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            absolute_losses.append(float(loss.detach()))
        for pairs in _pair_batches(train_pairs, batch_pairs, rng):
            losses = _pair_forward(model, train, pairs, mean, std, device)
            loss = delta_weight * losses["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            delta_losses.append(float(loss.detach()))
            delta_components.append([float(losses[key].detach()) for key in ("destination", "velocity", "density")])
        model.eval()
        val_absolute, val_delta = [], []
        with torch.no_grad():
            for indices in _batch_indices(val["group"], batch_groups):
                loss = _absolute_loss(
                    model, val, indices, mean, std, device, conservation_weight, 0.0)
                val_absolute.append((float(loss), len(indices)))
            for pairs in _pair_batches(val_pairs, batch_pairs):
                loss = _pair_forward(model, val, pairs, mean, std, device)["loss"]
                val_delta.append((float(loss), len(pairs)))
        absolute = float(np.average([item[0] for item in val_absolute],
                                    weights=[item[1] for item in val_absolute]))
        delta = float(np.average([item[0] for item in val_delta],
                                 weights=[item[1] for item in val_delta]))
        val_loss = absolute + delta_weight * delta
        train_loss = float(np.mean(absolute_losses)) + delta_weight * float(np.mean(delta_losses))
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("non-finite paired loss")
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_absolute_loss": absolute, "val_delta_loss": delta,
            "train_delta_destination": float(np.mean(delta_components, axis=0)[0]),
            "train_delta_velocity": float(np.mean(delta_components, axis=0)[1]),
            "train_delta_density": float(np.mean(delta_components, axis=0)[2]),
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
        "absolute_group_count": len(np.unique(train["group"])),
        "pair_count": len(train_pairs),
    }
