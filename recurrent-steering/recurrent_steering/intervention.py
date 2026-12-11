"""Request-local control of one recurrent state boundary."""

from dataclasses import dataclass
import math
from typing import Callable

import torch
from torch import Tensor


def last_positions(input_ids: Tensor, pad_token_id: int | None) -> Tensor:
    """Select one non-padding position per row of the current model input."""
    indices = torch.arange(input_ids.shape[1], device=input_ids.device)
    if pad_token_id is None:
        return indices[-1:].expand(input_ids.shape[0])
    positions = torch.where(input_ids != pad_token_id, indices, -1).amax(dim=1)
    if (positions < 0).any():
        raise ValueError("Every row needs a non-padding token")
    return positions


@dataclass(frozen=True)
class BoundaryIntervention:
    boundary: int = 0
    direction: Tensor | None = None
    magnitude: float = 0.0
    observe: Callable[[int, Tensor, Tensor], None] | None = None

    def validate(self, steps: int, width: int) -> None:
        if type(steps) is not int or steps < 1:
            raise ValueError("Boundary experiments require a positive integer num_steps")
        if type(self.boundary) is not int or not 0 <= self.boundary <= steps:
            raise ValueError("Injection boundary must be an integer in [0, num_steps]")
        if not math.isfinite(self.magnitude):
            raise ValueError("Magnitude must be finite")
        if self.direction is not None:
            if self.direction.shape != (width,) or not torch.isclose(
                self.direction.float().norm(), self.direction.new_tensor(1.0).float(), atol=1e-5
            ):
                raise ValueError(f"Expected a unit direction of width {width}")
        elif self.magnitude:
            raise ValueError("A nonzero magnitude requires a direction")

    def apply(self, depth: int, state: Tensor, positions: Tensor) -> Tensor:
        inject = depth == self.boundary and self.magnitude != 0.0
        if not inject and self.observe is None:
            return state
        batch = torch.arange(state.shape[0], device=state.device)
        positions = positions.to(state.device)
        before = state[batch, positions]
        after = before
        if inject:
            delta = self.direction.to(device=state.device, dtype=torch.float32) * self.magnitude
            after = (before.float() + delta).to(state.dtype)
            state = state.clone()
            state[batch, positions] = after
        if self.observe is not None:
            self.observe(depth, before.detach(), after.detach())
        return state
