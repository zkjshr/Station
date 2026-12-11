import copy

import numpy as np
import torch
from torch import nn


class PersonTransitionMLP(nn.Module):
    def __init__(self, base_dim=57, sign_dim=11, exit_dim=7, hidden=96):
        super().__init__()
        self.sign_dim = sign_dim
        self.exit_dim = exit_dim
        self.sign_score = nn.Linear(sign_dim, 1)
        self.trunk = nn.Sequential(
            nn.Linear(base_dim + sign_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.exit_score = nn.Linear(hidden + exit_dim, 1)
        self.none_head = nn.Linear(hidden, 1)
        self.evac_head = nn.Linear(hidden, 1)
        self.velocity_head = nn.Linear(hidden, 2)
        self.response_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)

    def _forward_with_hidden(self, base, signs, exits, current_velocity, sign_mask=None, exit_mask=None):
        if signs.shape[1]:
            sign_logits = self.sign_score(signs).squeeze(-1)
            if sign_mask is not None:
                sign_logits = sign_logits.masked_fill(~sign_mask, -torch.inf)
            sign_weights = torch.softmax(sign_logits, dim=1)
            if sign_mask is not None:
                sign_weights = torch.where(sign_mask, sign_weights, torch.zeros_like(sign_weights))
            sign_context = (signs * sign_weights.unsqueeze(-1)).sum(dim=1)
        else:
            sign_context = base.new_zeros((base.shape[0], self.sign_dim))
        hidden = self.trunk(torch.cat([base, sign_context], dim=1))
        exit_hidden = hidden[:, None, :].expand(-1, exits.shape[1], -1)
        exit_logits = self.exit_score(torch.cat([exit_hidden, exits], dim=2)).squeeze(-1)
        exit_logits = exit_logits + 2.0 * exits[..., 5]
        if exit_mask is not None:
            exit_logits = exit_logits.masked_fill(~exit_mask, -torch.inf)
        destination_logits = torch.cat([
            exit_logits, self.none_head(hidden), self.evac_head(hidden)], dim=1)
        velocity = (current_velocity + 1.5 * self.velocity_head(hidden)).clamp(-3.0, 3.0)
        return {
            "destination_logits": destination_logits,
            "velocity": velocity,
            "response_logit": self.response_head(hidden).squeeze(-1),
        }, hidden

    def forward(self, base, signs, exits, current_velocity, sign_mask=None, exit_mask=None):
        return self._forward_with_hidden(
            base, signs, exits, current_velocity, sign_mask, exit_mask)[0]


class PersonTransitionCoupledV1MLP(PersonTransitionMLP):
    def forward(self, base, signs, exits, current_velocity, sign_mask=None, exit_mask=None):
        output, _ = self._forward_with_hidden(
            base, signs, exits, current_velocity, sign_mask, exit_mask)
        output["response_logit"] = legacy_coupled_response_logit(
            output["destination_logits"], exits[..., 5], output["response_logit"])
        return output


class PersonTransitionCoupledMLP(PersonTransitionMLP):
    def forward(self, base, signs, exits, current_velocity, sign_mask=None, exit_mask=None):
        output, _ = self._forward_with_hidden(
            base, signs, exits, current_velocity, sign_mask, exit_mask)
        output["response_logit"] = coupled_response_logit(
            output["destination_logits"], exits[..., 5], output["response_logit"])
        return output


def legacy_coupled_response_logit(destination_logits, current_target_flags, response_gate_logit):
    destination = torch.softmax(destination_logits, dim=1)
    has_current = current_target_flags.sum(dim=1, keepdim=True) > 0.0
    current_stay = (destination[:, :-2] * current_target_flags).sum(dim=1, keepdim=True)
    stay = torch.where(has_current, current_stay, destination[:, -2:-1])
    switch = (1.0 - stay - destination[:, -1:]).clamp(1e-6, 1.0 - 1e-6)
    direct = switch * torch.sigmoid(response_gate_logit).unsqueeze(-1)
    return torch.logit(direct.clamp(1e-6, 1.0 - 1e-6)).squeeze(-1)


def coupled_response_logit(destination_logits, current_target_flags, response_gate_logit):
    destination = torch.softmax(destination_logits, dim=1)
    current_stay = (destination[:, :-2] * current_target_flags).sum(dim=1, keepdim=True)
    switch = (destination[:, :-2].sum(dim=1, keepdim=True) - current_stay).clamp(1e-6, 1.0 - 1e-6)
    direct = switch * torch.sigmoid(response_gate_logit).unsqueeze(-1)
    return torch.logit(direct.clamp(1e-6, 1.0 - 1e-6)).squeeze(-1)


class PersonTransitionDelayMLP(PersonTransitionMLP):
    def __init__(self, base_dim=57, sign_dim=11, exit_dim=7, hidden=96):
        super().__init__(base_dim, sign_dim, exit_dim, hidden)
        self.delay_head = nn.Linear(hidden, 1)

    def forward(self, base, signs, exits, current_velocity, sign_mask=None, exit_mask=None):
        output, hidden = self._forward_with_hidden(
            base, signs, exits, current_velocity, sign_mask, exit_mask)
        output["remaining_delay"] = 30.0 * nn.functional.softplus(
            self.delay_head(hidden).squeeze(-1))
        return output


def make_transition_model(config):
    feature_mode = config.get("feature_mode")
    model_class = (PersonTransitionCoupledV1MLP if feature_mode == "person_transition_event_coupled_v1"
                   else PersonTransitionCoupledMLP if feature_mode == "person_transition_event_coupled_v2"
                   else PersonTransitionDelayMLP if feature_mode == "person_transition_event_delay_v1"
                   else PersonTransitionMLP)
    return model_class(hidden=int(config.get("hidden", 96)))


def person_transition_loss(output, batch, response_weight=4.0, responded_destination_weight=1.0):
    known = batch["response_known"]
    if float(responded_destination_weight) == 1.0:
        destination = nn.functional.cross_entropy(
            output["destination_logits"], batch["destination"])
    else:
        destination_values = nn.functional.cross_entropy(
            output["destination_logits"], batch["destination"], reduction="none")
        destination_weights = torch.where(
            known & (batch["response"] > 0.5),
            torch.full_like(destination_values, float(responded_destination_weight)),
            torch.ones_like(destination_values))
        destination = ((destination_values * destination_weights).sum()
                       / destination_weights.sum())
    active = batch["future_active"]
    if active.any():
        velocity = (((output["velocity"][active] - batch["velocity"][active]) / 1.5) ** 2).mean()
    else:
        velocity = output["velocity"].sum() * 0.0
    values = nn.functional.binary_cross_entropy_with_logits(
        output["response_logit"], batch["response"], reduction="none")
    if known.any():
        weights = 1.0 + float(response_weight) * batch["response"][known]
        response = (values[known] * weights).mean()
    else:
        response = values.sum() * 0.0
    delay = output["response_logit"].sum() * 0.0
    if "remaining_delay" in output:
        delay_mask = known & (batch["response"] > 0.5) & active
        if delay_mask.any():
            delay = (((output["remaining_delay"][delay_mask]
                       - batch["remaining_delay"][delay_mask]) / 30.0) ** 2).mean()
    return {
        "loss": destination + velocity + 0.5 * response + 0.2 * delay,
        "destination": destination, "velocity": velocity, "response": response, "delay": delay,
    }


def _normalization(data, key, mask_key=None):
    values = data[key]
    if values.shape[-1] == 0:
        return np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)
    if mask_key in data:
        values = values[data[mask_key]]
    else:
        values = values.reshape(-1, values.shape[-1])
    if len(values) == 0:
        return np.zeros(values.shape[-1], dtype=np.float32), np.ones(values.shape[-1], dtype=np.float32)
    return values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6)


def train_transition_model(train, val, config):
    torch.manual_seed(int(config.get("seed", 0)))
    device = torch.device(config.get("device", "cpu"))
    mean = {key: _normalization(train, key, {"signs": "sign_mask", "exits": "exit_mask"}.get(key))[0]
            for key in ("base", "signs", "exits")}
    std = {key: _normalization(train, key, {"signs": "sign_mask", "exits": "exit_mask"}.get(key))[1]
           for key in ("base", "signs", "exits")}
    if config.get("feature_mode") in {"person_transition_event_coupled_v1", "person_transition_event_coupled_v2"}:
        mean["exits"][5] = 0.0
        std["exits"][5] = 1.0
    model = make_transition_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    epochs = int(config.get("epochs", 12))
    batch_size = int(config.get("batch_size", 2048))
    response_weight = float(config.get("responded_weight", 4.0))
    responded_destination_weight = float(config.get("responded_destination_weight", 1.0))

    def batch(data, indices):
        result = {
            "base": torch.from_numpy((data["base"][indices] - mean["base"]) / std["base"]).float().to(device),
            "signs": torch.from_numpy((data["signs"][indices] - mean["signs"]) / std["signs"]).float().to(device),
            "exits": torch.from_numpy((data["exits"][indices] - mean["exits"]) / std["exits"]).float().to(device),
            "current_velocity": torch.from_numpy(data["current_velocity"][indices]).float().to(device),
            "destination": torch.from_numpy(data["destination"][indices]).long().to(device),
            "velocity": torch.from_numpy(data["future_velocity"][indices]).float().to(device),
            "response": torch.from_numpy(data["direct"][indices]).float().to(device),
            "response_known": torch.from_numpy(data["direct_known"][indices]).bool().to(device),
            "remaining_delay": torch.from_numpy(data["remaining_delay"][indices]).float().to(device),
            "future_active": torch.from_numpy(data["future_active"][indices]).bool().to(device),
        }
        for key in ("sign_mask", "exit_mask"):
            if key in data:
                result[key] = torch.from_numpy(data[key][indices]).bool().to(device)
        return result

    best_state = None
    best_val = float("inf")
    best_epoch = -1
    history = []
    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(int(config.get("seed", 0)) + epoch)
        order = rng.permutation(len(train["base"]))
        train_losses = []
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            inputs = batch(train, indices)
            output = model(inputs["base"], inputs["signs"], inputs["exits"], inputs["current_velocity"],
                           sign_mask=inputs.get("sign_mask"), exit_mask=inputs.get("exit_mask"))
            loss = person_transition_loss(
                output, inputs, response_weight=response_weight,
                responded_destination_weight=responded_destination_weight)["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        val_losses, val_counts = [], []
        with torch.no_grad():
            for start in range(0, len(val["base"]), batch_size):
                inputs = batch(val, np.arange(start, min(start + batch_size, len(val["base"]))))
                output = model(inputs["base"], inputs["signs"], inputs["exits"], inputs["current_velocity"],
                           sign_mask=inputs.get("sign_mask"), exit_mask=inputs.get("exit_mask"))
                loss = person_transition_loss(
                    output, inputs, response_weight=response_weight,
                    responded_destination_weight=responded_destination_weight)["loss"]
                val_losses.append(float(loss))
                val_counts.append(len(inputs["base"]))
        val_loss = float(np.average(val_losses, weights=val_counts))
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"model": model, "state_dict": best_state, "mean": mean, "std": std,
            "best_val_loss": best_val, "epoch": best_epoch, "history": history}
