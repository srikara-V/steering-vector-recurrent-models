"""Helpers shared by the analysis scripts: the figure palette, the frozen ΔB word
sets, and the ΔB score computed from stored candidate log-probs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WORD_SETS = Path(__file__).resolve().parent / "word_sets"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3, light mode
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def logsumexp(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def word_sets(run: Path) -> dict:
    """The frozen ΔB word sets (word_sets/<behavior>.json) for the behavior a run was made with."""
    for name in ("config.json", "meta.json"):
        if (run / name).exists():
            # pilot-v1 predates the behavior option and is the refusal pilot
            behavior = json.loads((run / name).read_text())["config"].get("behavior", "refusal")
            return json.loads((WORD_SETS / f"{behavior}.json").read_text())
    raise FileNotFoundError(f"{run} has neither config.json nor meta.json")


def delta_b_label(sets: dict) -> str:
    """Axis label for ΔB under these token sets."""
    if "refusal" in sets:
        return "ΔB (refusal − compliance openers, nats)"
    pos, neg = sets["positive"], sets["negative"]
    return ("ΔB (positive − negative words, nats)" if pos and neg
            else "ΔB (log P positive words, nats)" if pos else "ΔB (−log P negative words, nats)")


def behavior_score(lp: np.ndarray, candidates: np.ndarray, sets: dict) -> np.ndarray:
    """log P(first set) - log P(second set) over the last axis of candidate log-probs.

    Sets are {"refusal": ids, "compliance": ids} or {"positive": ids, "negative": ids}.
    An empty side contributes 0, so {"positive": ids, "negative": []} scores
    log P(positive set) alone and {"positive": [], "negative": ids} scores −log P(negative set)."""
    pos, neg = (sets["refusal"], sets["compliance"]) if "refusal" in sets else (sets["positive"], sets["negative"])
    if not pos and not neg:
        raise ValueError("Both token sets are empty")
    index = {int(t): i for i, t in enumerate(candidates)}
    missing = [t for t in list(pos) + list(neg) if t not in index]
    if missing:
        raise ValueError(f"Tokens {missing} are not among the stored candidates")
    side = lambda ids: logsumexp(lp[..., [index[t] for t in ids]]) if ids else np.zeros(lp.shape[:-1])
    return side(pos) - side(neg)
