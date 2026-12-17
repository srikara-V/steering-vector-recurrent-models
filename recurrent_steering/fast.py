"""A split forward pass that caches the unsteered recurrence.

Steered and unsteered runs are identical up to the first injected boundary, so
an α sweep only needs to recompute what follows it:

* reference mode (inject at boundary r): only ``ln_f``, the coda and the head;
* one-shot mode (inject at r - n): the last n iterations, then the coda;
* persistent mode: one pass to the deepest r serves every shallower r
  (``persistent_states``).

Usage::

    p = prefix(model, ids, seed, keep=(32,))         # prelude + 32 unsteered iterations
    for alpha in alphas:
        state = resume(model, p, 32, 32, BoundaryIntervention.reference(32, v, alpha, scale=76.37))
        logits = decode(model, state, p.freqs)

``tests/test_fast.py`` checks that this reproduces ``model(ids, num_steps=r,
boundary_intervention=...)`` exactly. Only cache-free, full-sequence scoring is
supported (no KV cache, no generation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor

from .intervention import BoundaryIntervention


@dataclass
class Prefix:
    embeds: Tensor             # prelude output, re-fed to every iteration
    freqs: Tensor              # rotary frequencies for the sequence
    states: dict[int, Tensor]  # unsteered state at each kept boundary


def _check(model):
    if model.config.test_time_noise != 0:
        raise ValueError("The split forward requires test_time_noise = 0")


def _core(model, x, embeds, freqs, step):
    block_idx = torch.tensor(-1 + model.config.n_layers_in_prelude, dtype=torch.long)
    x, _ = model.core_block_forward(x, embeds, freqs, None, None, block_idx, step)
    return x


@torch.inference_mode()
def prefix(model, ids: Tensor, seed: int, keep: Iterable[int]) -> Prefix:
    """Run the prelude and the unsteered recurrence, keeping the states at ``keep``."""
    _check(model)
    keep = sorted(set(keep))
    if not keep or keep[0] < 0:
        raise ValueError("Keep at least one boundary >= 0")
    freqs = model.freqs_cis[:, : ids.shape[1]]
    embeds = model.transformer.wte(ids)
    if model.emb_scale != 1:
        embeds = embeds * model.emb_scale
    for i, block in enumerate(model.transformer.prelude):
        embeds = block(embeds, freqs, torch.tensor(i), None, None)
    torch.manual_seed(seed)
    x = model.initialize_state(embeds)
    states = {}
    for step in range(keep[-1] + 1):
        if step in keep:
            states[step] = x
        if step < keep[-1]:
            x = _core(model, x, embeds, freqs, step)
    return Prefix(embeds, freqs, states)


@torch.inference_mode()
def resume(model, p: Prefix, start: int, steps: int, intervention: BoundaryIntervention | None = None) -> Tensor:
    """Continue from the cached state at boundary ``start`` to boundary ``steps``.

    Applies ``intervention`` at boundaries ``start`` … ``steps`` and returns the
    final state before ``ln_f``. The intervention must not touch boundaries below
    ``start``, which the cache has already passed unsteered.
    """
    if start not in p.states or not 0 <= start <= steps:
        raise ValueError(f"Boundary {start} is not cached or is past {steps}")
    if intervention is not None:
        intervention.validate(steps, model.config.n_embd)
        early = [k for k in intervention.boundaries if k < start]
        if early and intervention.magnitude:
            raise ValueError(f"Intervention at boundaries {early} precedes the cached boundary {start}")
    x = p.states[start]
    for step in range(start, steps + 1):
        if intervention is not None:
            x = intervention.apply(step, x)
        if step < steps:
            x = _core(model, x, p.embeds, p.freqs, step)
    return x


@torch.inference_mode()
def persistent_states(model, p: Prefix, depths: Iterable[int], direction: Tensor, magnitude: float,
                      scale: float = 1.0) -> dict[int, Tensor]:
    """Final states of persistent runs at several depths, from one pass.

    A persistent run at depth r adds the vector at boundaries 1 … r. Up to and
    including the addition at boundary r, a deeper persistent run does exactly the
    same, so its state just after that addition is the depth-r run's final state.
    Needs boundary 1 in the cache.
    """
    depths = sorted(set(depths))
    if not depths or depths[0] < 1:
        raise ValueError("Persistent depths must be positive")
    seen: dict[int, Tensor] = {}

    def keep(k, before, after):
        if k in depths:
            seen[k] = after

    control = BoundaryIntervention.persistent(depths[-1], direction, magnitude, scale=scale, observe=keep)
    resume(model, p, 1, depths[-1], control)
    return seen


@torch.inference_mode()
def decode(model, state: Tensor, freqs: Tensor) -> Tensor:
    """``ln_f``, coda, ``ln_f`` and head: FP32 logits for every position."""
    x = model.transformer.ln_f(state)
    for i, block in enumerate(model.transformer.coda):
        x = block(x, freqs, torch.tensor(-1 - i), None, None)
    return model.lm_head(model.transformer.ln_f(x)).float()
