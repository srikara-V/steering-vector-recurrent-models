"""Request-local control of recurrent state boundaries.

Boundary ``k`` is the recurrent state after ``k`` applications of the shared block:
``0`` is the initial state and ``T`` (``num_steps``) is the state just before
``ln_f`` and the coda. The model calls :meth:`BoundaryIntervention.apply` once
per boundary, so a vector added at ``k < T`` is processed by the remaining
``T - k`` iterations.

The three modes in the alignment-tax proposal map onto boundary sets:

* reference: ``{T}``. The loop never acts on the vector.
* one-shot ``n`` iterations before the end: ``{T - n}``.
* persistent: ``{1, ..., T}``. The vector is added after every iteration.
"""

from dataclasses import dataclass
import math
from typing import Callable, Iterable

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
    """Add ``magnitude * direction`` at one or more boundaries.

    ``boundary`` is a single boundary or an iterable of boundaries.
    ``direction`` is a unit vector of shape ``(width,)`` shared by all boundaries,
    or a matrix of shape ``(rows, width)`` whose row ``k`` is used at boundary
    ``k``. Each row used must be a unit vector; unused rows are ignored.
    """

    boundary: int | Iterable[int] = 0
    direction: Tensor | None = None
    magnitude: float = 0.0
    observe: Callable[[int, Tensor, Tensor], None] | None = None

    @classmethod
    def reference(cls, steps: int, direction=None, magnitude=0.0, observe=None):
        """Inject once after the last iteration, just before the coda."""
        return cls(steps, direction, magnitude, observe)

    @classmethod
    def one_shot(cls, steps: int, before_end: int, direction=None, magnitude=0.0, observe=None):
        """Inject once, ``before_end`` iterations before the end of a ``steps`` run."""
        if type(before_end) is not int or not 0 <= before_end <= steps:
            raise ValueError("before_end must be an integer in [0, steps]")
        return cls(steps - before_end, direction, magnitude, observe)

    @classmethod
    def persistent(cls, steps: int, direction=None, magnitude=0.0, observe=None):
        """Inject after every iteration, boundaries 1 through ``steps``."""
        return cls(tuple(range(1, steps + 1)), direction, magnitude, observe)

    @property
    def boundaries(self) -> frozenset[int]:
        if isinstance(self.boundary, int):
            return frozenset((self.boundary,))
        return frozenset(self.boundary)

    def validate(self, steps: int, width: int) -> None:
        if type(steps) is not int or steps < 1:
            raise ValueError("Boundary experiments require a positive integer num_steps")
        boundaries = self.boundaries
        if not boundaries or any(type(k) is not int or not 0 <= k <= steps for k in boundaries):
            raise ValueError("Injection boundary must be an integer in [0, num_steps]")
        if not math.isfinite(self.magnitude):
            raise ValueError("Magnitude must be finite")
        if self.direction is None:
            if self.magnitude:
                raise ValueError("A nonzero magnitude requires a direction")
            return
        if self.direction.ndim == 1:
            rows = self.direction[None]
        elif self.direction.ndim == 2 and self.direction.shape[0] > max(boundaries):
            rows = self.direction[sorted(boundaries)]
        else:
            raise ValueError(f"Per-boundary directions need a row for each boundary up to {max(boundaries)}")
        if rows.shape[1] != width or not torch.allclose(
            rows.float().norm(dim=1), torch.ones(len(rows), device=rows.device), atol=1e-5
        ):
            raise ValueError(f"Expected unit directions of width {width}")

    def _direction_at(self, depth: int) -> Tensor:
        return self.direction if self.direction.ndim == 1 else self.direction[depth]

    def apply(self, depth: int, state: Tensor, positions: Tensor) -> Tensor:
        inject = depth in self.boundaries and self.magnitude != 0.0
        if not inject and self.observe is None:
            return state
        batch = torch.arange(state.shape[0], device=state.device)
        positions = positions.to(state.device)
        before = state[batch, positions]
        after = before
        if inject:
            delta = self._direction_at(depth).to(device=state.device, dtype=torch.float32) * self.magnitude
            after = (before.float() + delta).to(state.dtype)
            state = state.clone()
            state[batch, positions] = after
        if self.observe is not None:
            self.observe(depth, before.detach(), after.detach())
        return state
