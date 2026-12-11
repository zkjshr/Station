from __future__ import annotations

import torch


def project_people_to_grid(positions: torch.Tensor, grid: dict, walkable: torch.Tensor,
                           *, method: str = "bilinear", person_weights: torch.Tensor | None = None,
                           boundary_width: float | torch.Tensor = 0.5) -> dict[str, torch.Tensor]:
    """Project x/z positions to counts and density; straight_through keeps hard forward values with a local surrogate gradient."""
    if method not in {"hard", "bilinear", "straight_through"}:
        raise ValueError(f"unknown projection method: {method}")
    positions = torch.as_tensor(positions)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape [N,2]")
    if not positions.is_floating_point():
        positions = positions.float()
    nx, nz, cell = int(grid["nx"]), int(grid["nz"]), float(grid["cell"])
    ox, oz = float(grid["ox"]), float(grid["oz"])
    if nx <= 0 or nz <= 0 or cell <= 0.0:
        raise ValueError("grid dimensions and cell size must be positive")
    walkable = torch.as_tensor(walkable, dtype=positions.dtype, device=positions.device)
    if walkable.shape != (nx * nz,):
        raise ValueError("walkable must have shape [nx*nz]")
    if person_weights is None:
        person_weights = torch.ones(len(positions), dtype=positions.dtype, device=positions.device)
    else:
        person_weights = torch.as_tensor(person_weights, dtype=positions.dtype, device=positions.device)
        if person_weights.shape != (len(positions),):
            raise ValueError("person_weights must have shape [N]")
    if not torch.isfinite(positions).all():
        raise ValueError("positions must be finite")
    if not torch.isfinite(person_weights).all() or (person_weights < 0).any():
        raise ValueError("person_weights must be finite and nonnegative")
    if len(positions):
        x, z = positions[:, 0], positions[:, 1]
        if ((x < ox) | (x >= ox + nx * cell) | (z < oz) | (z >= oz + nz * cell)).any():
            raise ValueError("positions must lie inside the grid")
    count = torch.zeros(nx * nz, dtype=positions.dtype, device=positions.device)
    if len(positions) and method in {"hard", "straight_through"}:
        indices = torch.floor((positions - torch.tensor([ox, oz], dtype=positions.dtype, device=positions.device)) / cell).long()
        count = count.index_add(0, indices[:, 1] * nx + indices[:, 0], person_weights)
    if len(positions) and method == "bilinear":
        centered = (positions - torch.tensor([ox, oz], dtype=positions.dtype, device=positions.device)) / cell - 0.5
        lower = torch.floor(centered)
        fraction = centered - lower
        lower = lower.long()
        for dz in (0, 1):
            for dx in (0, 1):
                ix = (lower[:, 0] + dx).clamp(0, nx - 1)
                iz = (lower[:, 1] + dz).clamp(0, nz - 1)
                wx = fraction[:, 0] if dx else 1.0 - fraction[:, 0]
                wz = fraction[:, 1] if dz else 1.0 - fraction[:, 1]
                count = count.index_add(0, iz * nx + ix, person_weights * wx * wz)
    elif len(positions) and method == "straight_through":
        soft = _boundary_soft_count(positions, grid, person_weights, boundary_width)
        count = count + (soft - soft.detach())
    area = cell * cell * walkable.clamp_min(1.0 / 16.0)
    return {"count": count, "density": count / area}


def _boundary_soft_count(positions: torch.Tensor, grid: dict, person_weights: torch.Tensor,
                         boundary_width: float | torch.Tensor) -> torch.Tensor:
    nx, nz, cell = int(grid["nx"]), int(grid["nz"]), float(grid["cell"])
    width = torch.as_tensor(boundary_width, dtype=positions.dtype, device=positions.device)
    if width.ndim > 0 and width.shape != (len(positions),):
        raise ValueError("boundary_width must be scalar or have shape [N]")
    if not torch.isfinite(width).all() or (width <= 0).any():
        raise ValueError("boundary_width must be finite and positive")
    if width.ndim == 1:
        width = width.reshape(-1, 1)
    normalized = (positions - torch.tensor(
        [float(grid["ox"]), float(grid["oz"])], dtype=positions.dtype, device=positions.device)) / cell
    lower = torch.floor(normalized)
    fraction = normalized - lower
    current = lower.long()
    distance = torch.minimum(fraction, 1.0 - fraction) * cell
    amount = (0.5 * (1.0 - distance / width)).clamp(0.0, 1.0)
    offset = torch.where(fraction < 0.5, -1, 1)
    result = torch.zeros(nx * nz, dtype=positions.dtype, device=positions.device)
    for dz in (0, 1):
        for dx in (0, 1):
            ix = current[:, 0] if dx == 0 else (current[:, 0] + offset[:, 0]).clamp(0, nx - 1)
            iz = current[:, 1] if dz == 0 else (current[:, 1] + offset[:, 1]).clamp(0, nz - 1)
            wx = amount[:, 0] if dx else 1.0 - amount[:, 0]
            wz = amount[:, 1] if dz else 1.0 - amount[:, 1]
            result = result.index_add(0, iz * nx + ix, person_weights * wx * wz)
    return result
