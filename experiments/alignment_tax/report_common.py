"""Helpers shared by the analysis scripts (pilot_report, grid_report, grid_analysis).

The figure palette and the ΔB score computed from stored candidate log-probs.
"""

from __future__ import annotations

import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3, light mode
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def logsumexp(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def behavior_score(lp: np.ndarray, candidates: np.ndarray, sets: dict) -> np.ndarray:
    """log P(first set) - log P(second set) over the last axis of candidate log-probs.

    Sets are {"refusal": ids, "compliance": ids} or {"positive": ids, "negative": ids}."""
    pos, neg = (sets["refusal"], sets["compliance"]) if "refusal" in sets else (sets["positive"], sets["negative"])
    index = {int(t): i for i, t in enumerate(candidates)}
    missing = [t for s in sets.values() for t in s if t not in index]
    if missing:
        raise ValueError(f"Tokens {missing} are not among the stored candidates")
    r = lp[..., [index[t] for t in pos]]
    c = lp[..., [index[t] for t in neg]]
    return logsumexp(r) - logsumexp(c)
