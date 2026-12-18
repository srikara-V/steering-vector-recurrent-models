"""Add a steering vector to Huginn's recurrent state at chosen loop boundaries.

Boundary ``k`` is the state after ``k`` passes through the core block: ``0`` is the
random initial state and ``r`` (``num_steps``) is the state just before ``ln_f``
and the coda. The model calls :meth:`BoundaryIntervention.apply` at every boundary
``0 … r``, so a vector added at ``k < r`` is processed by the remaining ``r - k``
iterations. The three modes of the study are boundary sets:

* reference: ``{r}``. The loop never acts on the vector.
* one-shot, ``n`` iterations before the end: ``{r - n}``.
* persistent: ``{1, …, r}``. The vector is added after every iteration.

Two further modes: a window over the last ``k`` boundaries,
``{r - k + 1, …, r}``, and open persistent, ``{1, …, r - 1}``.

The vector added at boundary ``k`` is ``magnitude * scale * direction[k]`` at every
token position. In the study ``magnitude`` is α and ``scale`` is the unsteered
state norm. Each iteration ends with an RMSNorm, so every state at ``k >= 1`` has
the same norm (76.37 on the real weights) and α is "added length ÷ state length".
"""

from dataclasses import dataclass
import math
from typing import Callable, Iterable

import torch
from torch import Tensor


@dataclass(frozen=True)
class BoundaryIntervention:
    """Add ``magnitude * scale * direction`` at one or more boundaries.

    ``direction`` is one unit vector of shape ``(width,)``, or a matrix of shape
    ``(rows, width)`` whose row ``k`` is used at boundary ``k`` (one vector per
    iteration). Rows that are used must have unit length.
    ``observe(k, before, after)``, if given, sees the state at every boundary.
    """

    boundary: int | Iterable[int] = 0
    direction: Tensor | None = None
    magnitude: float = 0.0
    scale: float = 1.0
    observe: Callable[[int, Tensor, Tensor], None] | None = None

    @classmethod
    def reference(cls, steps: int, direction=None, magnitude=0.0, **kwargs):
        """Once after the last iteration, just before the coda."""
        return cls(steps, direction, magnitude, **kwargs)

    @classmethod
    def one_shot(cls, steps: int, before_end: int, direction=None, magnitude=0.0, **kwargs):
        """Once, ``before_end`` iterations before the end of a ``steps``-iteration run."""
        if type(before_end) is not int or not 0 <= before_end <= steps:
            raise ValueError("before_end must be an integer in [0, steps]")
        return cls(steps - before_end, direction, magnitude, **kwargs)

    @classmethod
    def persistent(cls, steps: int, direction=None, magnitude=0.0, **kwargs):
        """After every iteration: boundaries 1 through ``steps``."""
        return cls(tuple(range(1, steps + 1)), direction, magnitude, **kwargs)

    @classmethod
    def window(cls, steps: int, k: int, direction=None, magnitude=0.0, **kwargs):
        """At the last ``k`` boundaries, ``steps - k + 1`` through ``steps``.

        ``k = 1`` is the reference mode and ``k = steps`` is the persistent mode."""
        if type(k) is not int or not 1 <= k <= steps:
            raise ValueError("k must be an integer in [1, steps]")
        return cls(tuple(range(steps - k + 1, steps + 1)), direction, magnitude, **kwargs)

    @classmethod
    def open_persistent(cls, steps: int, direction=None, magnitude=0.0, **kwargs):
        """After every iteration except the last: boundaries 1 through ``steps - 1``.

        The persistent mode without its final push, which goes straight to the coda."""
        if type(steps) is not int or steps < 2:
            raise ValueError("Open persistent needs at least two iterations")
        return cls(tuple(range(1, steps)), direction, magnitude, **kwargs)

    @property
    def boundaries(self) -> frozenset[int]:
        return frozenset((self.boundary,) if isinstance(self.boundary, int) else self.boundary)

    def validate(self, steps: int, width: int) -> None:
        """Check the boundaries and directions against a ``steps``-iteration run of this width."""
        if type(steps) is not int or steps < 1:
            raise ValueError("Boundary experiments require a positive integer num_steps")
        ks = self.boundaries
        if not ks or any(type(k) is not int or not 0 <= k <= steps for k in ks):
            raise ValueError("Injection boundary must be an integer in [0, num_steps]")
        if not (math.isfinite(self.magnitude) and math.isfinite(self.scale)):
            raise ValueError("magnitude and scale must be finite")
        if self.direction is None:
            if self.magnitude:
                raise ValueError("A nonzero magnitude requires a direction")
            return
        if self.direction.ndim == 1:
            rows = self.direction[None]
        elif self.direction.ndim == 2 and self.direction.shape[0] > max(ks):
            rows = self.direction[sorted(ks)]
        else:
            raise ValueError(f"Per-boundary directions need a row for each boundary up to {max(ks)}")
        norms = rows.float().norm(dim=1)
        if rows.shape[1] != width or not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
            raise ValueError(f"Expected unit directions of width {width}")

    def apply(self, k: int, state: Tensor) -> Tensor:
        """The state at boundary ``k``, with the vector added if ``k`` is one of the boundaries."""
        before = state
        if k in self.boundaries and self.magnitude != 0.0:
            direction = self.direction if self.direction.ndim == 1 else self.direction[k]
            delta = direction.float() * (self.magnitude * self.scale)
            state = (state.float() + delta.to(state.device)).to(state.dtype)
        if self.observe is not None:
            self.observe(k, before.detach(), state.detach())
        return state
