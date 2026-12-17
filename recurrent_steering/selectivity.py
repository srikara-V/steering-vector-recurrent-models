"""Selectivity S = α_B / α_C (full draft §3.2 and §4.5).

All inputs are *paired differences* (steered minus unsteered, same depth, same
starting state), one value per item, already averaged over starting states:

* ΔB: one value per behavior prompt (refusal-minus-compliance log-prob gap).
* ΔC: one value per neutral passage (mean next-token loss).

At each depth, the reference α sweep gives the calibration curves ΔB(α) and
ΔC(α). Each is made monotone (non-decreasing) by isotonic regression on the
item means and interpolated piecewise-linearly in log Δ against log α, which is
exact for any power law Δ ∝ α^k. Steering effects grow roughly like α and damage
roughly like α², so plain interpolation in Δ would bias S away from 1 for a run
that is merely a shrunken reference vector between two grid points. Only the
positive part of a curve is used.

Where a curve saturates, inverting it is ill-conditioned: a small change in Δ
maps to a large change in α, and interpolation error grows. On saturating test
curves the bias in S stays under about 2% with 8 log-spaced α values and under 1%
with 12, as long as the local log-log slope is at least 0.5. Each inversion therefore
reports the curve's local log-log slope (its elasticity), and ``Floor`` can
require a minimum, so saturated stretches give an undefined α rather than a
biased one. Any other run at that
depth is converted to α_B (the reference α with the same mean ΔB) and α_C (the
reference α with the same mean ΔC), and S = α_B / α_C. S is defined only where
both means clear the noise floor and lie inside the calibrated range.

A second statistic does not invert the ΔB curve: the gain at matched damage,
G = (run's mean ΔB) ÷ (reference ΔB at α_C). G = 1 on the reference curve and
G > 1 above it. It stays defined where the ΔB curve is too flat to invert, but
has little power there. For a linear ΔB curve G equals S.

Uncertainty: a paired bootstrap resamples prompts and passages (the same
draw for the calibration runs and the run being converted) and recomputes
everything. A hypothesis is supported when the 95% interval of the mean log S
over a condition's α values excludes 0; a depth trend when the interval of
the difference in mean log S between the largest and smallest depth does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


def isotonic(y: Sequence[float]) -> np.ndarray:
    """Least-squares non-decreasing fit with equal weights (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [mean, size]
    for value in map(float, y):
        blocks.append([value, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (m2, n2), (m1, n1) = blocks.pop(), blocks.pop()
            blocks.append([(m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([np.full(int(n), m) for m, n in blocks])


@dataclass(frozen=True)
class Curve:
    """A monotone calibration curve Δ(α) from the reference sweep at one depth."""

    alphas: np.ndarray   # increasing, > 0
    values: np.ndarray   # isotonic fit of the mean Δ at each α

    @classmethod
    def fit(cls, alphas: Sequence[float], means: Sequence[float]) -> "Curve":
        alphas = np.asarray(alphas, dtype=float)
        means = np.asarray(means, dtype=float)
        if alphas.ndim != 1 or alphas.shape != means.shape or len(alphas) < 2:
            raise ValueError("Need matching 1-D arrays with at least two α values")
        if (alphas <= 0).any() or (np.diff(alphas) <= 0).any():
            raise ValueError("Reference α values must be positive and strictly increasing")
        return cls(alphas, isotonic(means))

    @property
    def _positive(self) -> np.ndarray:
        return self.values > 0

    @property
    def range(self) -> tuple[float, float]:
        """The calibrated Δ range (positive part of the curve); nan if under two points."""
        v = self.values[self._positive]
        return (float(v[0]), float(v[-1])) if len(v) >= 2 else (float("nan"), float("nan"))

    def __call__(self, alpha: float) -> float:
        """Δ at α by log-log interpolation; nan outside the positive, calibrated part."""
        a, v = self.alphas[self._positive], self.values[self._positive]
        if len(v) < 2 or not a[0] <= alpha <= a[-1]:
            return float("nan")
        return float(np.exp(np.interp(np.log(alpha), np.log(a), np.log(v))))

    def invert(self, value: float) -> float:
        """The reference α that gives this Δ; nan outside the calibrated Δ range.

        Flat stretches of the isotonic fit (pooled α values) are collapsed to the
        mean of their log α, so a Δ that falls exactly on one maps to its centre.
        """
        low, high = self.range
        if not np.isfinite(value) or not low <= value <= high:
            return float("nan")
        a, v = self.alphas[self._positive], self.values[self._positive]
        levels, inverse = np.unique(v, return_inverse=True)
        log_alpha = np.bincount(inverse, np.log(a)) / np.bincount(inverse)
        if len(levels) == 1:
            return float(np.exp(log_alpha[0]))
        return float(np.exp(np.interp(np.log(value), np.log(levels), log_alpha)))

    def elasticity(self, value: float) -> float:
        """Local d log Δ / d log α of the segment containing this Δ; nan outside the range.

        1 for a linear curve, 2 for a quadratic one, near 0 where the curve saturates.
        """
        low, high = self.range
        if not np.isfinite(value) or not low <= value <= high:
            return float("nan")
        a, v = self.alphas[self._positive], self.values[self._positive]
        levels, inverse = np.unique(v, return_inverse=True)
        log_alpha = np.bincount(inverse, np.log(a)) / np.bincount(inverse)
        if len(levels) == 1:
            return 0.0
        k = min(int(np.searchsorted(levels, value, side="right")) - 1, len(levels) - 2)
        return float((np.log(levels[k + 1]) - np.log(levels[k])) / (log_alpha[k + 1] - log_alpha[k]))


@dataclass(frozen=True)
class Reference:
    """Per-item reference sweep at one depth."""

    alphas: np.ndarray   # (n_alpha,)
    delta_b: np.ndarray  # (n_alpha, n_prompts)
    delta_c: np.ndarray  # (n_alpha, n_passages)

    def curves(self, prompts=None, passages=None) -> tuple[Curve, Curve]:
        b = self.delta_b if prompts is None else self.delta_b[:, prompts]
        c = self.delta_c if passages is None else self.delta_c[:, passages]
        return Curve.fit(self.alphas, b.mean(axis=1)), Curve.fit(self.alphas, c.mean(axis=1))


@dataclass(frozen=True)
class Floor:
    """Validity thresholds at one depth: noise floors for the mean ΔB and mean ΔC,
    and the smallest calibration-curve elasticity at which an inversion is trusted.

    Estimate the floors from the per-item difference between two unsteered runs with
    different starting states, e.g. ``Floor.from_unsteered(b_seed0 - b_seed1, c_seed0 - c_seed1)``.
    """

    b: float
    c: float
    min_elasticity: float = 0.0

    @classmethod
    def from_unsteered(cls, b_diff: np.ndarray, c_diff: np.ndarray, min_elasticity: float = 0.0,
                       standard_errors: float = 2.0) -> "Floor":
        """Each floor is the larger of |mean difference| and ``standard_errors`` standard
        errors of that mean, so a mean that happens to be near 0 does not set a floor
        below the sampling noise."""

        def one(diff):
            diff = np.asarray(diff, dtype=float).ravel()
            se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
            return max(abs(float(diff.mean())), standard_errors * float(se))

        return cls(one(b_diff), one(c_diff), min_elasticity)


@dataclass(frozen=True)
class Point:
    alpha_b: float
    alpha_c: float

    @property
    def s(self) -> float:
        return self.alpha_b / self.alpha_c

    @property
    def log_s(self) -> float:
        return float(np.log(self.s))


def convert(curve_b: Curve, curve_c: Curve, mean_b: float, mean_c: float, floor: Floor | None = None) -> Point:
    """α_B and α_C for one run; each is nan if its Δ is below the floor, out of range,
    or on a stretch of the curve flatter than ``floor.min_elasticity``."""

    def one(curve, mean, threshold):
        if floor is not None and (mean <= threshold or not curve.elasticity(mean) >= floor.min_elasticity):
            return float("nan")
        return curve.invert(mean)

    return Point(one(curve_b, mean_b, floor.b if floor else 0.0), one(curve_c, mean_c, floor.c if floor else 0.0))


def gain(curve_b: Curve, curve_c: Curve, mean_b: float, mean_c: float, floor: Floor | None = None) -> float:
    """Gain at matched damage, G = (run's mean ΔB) ÷ (reference ΔB at the run's α_C).

    α_C is found exactly as in ``convert`` (ΔC above the floor, in range, on a
    stretch at least ``floor.min_elasticity`` steep). The ΔB curve is evaluated,
    not inverted, so G stays defined where that curve is too flat to invert; there
    it has little power to tell runs apart. G = 1 on the reference curve. nan when
    α_C is undefined or the reference ΔB curve is not positive at α_C.
    """
    alpha_c = convert(curve_b, curve_c, mean_b, mean_c, floor).alpha_c
    if not np.isfinite(alpha_c):
        return float("nan")
    return float(mean_b / curve_b(alpha_c))


def _log_s(curve_b, curve_c, mean_b, mean_c, floor):
    return convert(curve_b, curve_c, mean_b, mean_c, floor).log_s


def _log_g(curve_b, curve_c, mean_b, mean_c, floor):
    g = gain(curve_b, curve_c, mean_b, mean_c, floor)
    return float(np.log(g)) if g > 0 else float("nan")


STATISTICS = {"s": _log_s, "g": _log_g}


def _mean_log(stat, reference: Reference, runs, floor, prompts=None, passages=None) -> float:
    curve_b, curve_c = reference.curves(prompts, passages)
    values = []
    for b, c in runs:
        b = b if prompts is None else b[prompts]
        c = c if passages is None else c[passages]
        value = stat(curve_b, curve_c, float(b.mean()), float(c.mean()), floor)
        if np.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def mean_log_s(reference: Reference, runs: Sequence[tuple[np.ndarray, np.ndarray]], floor: Floor | None = None,
               prompts=None, passages=None) -> float:
    """Mean log S over a condition's runs (its α values), skipping undefined ones."""
    return _mean_log(_log_s, reference, runs, floor, prompts, passages)


def mean_log_g(reference: Reference, runs: Sequence[tuple[np.ndarray, np.ndarray]], floor: Floor | None = None,
               prompts=None, passages=None) -> float:
    """Mean log G over a condition's runs, skipping undefined (or non-positive) ones."""
    return _mean_log(_log_g, reference, runs, floor, prompts, passages)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    defined: float  # fraction of bootstrap draws where the statistic was defined

    @property
    def excludes_zero(self) -> bool:
        return bool(np.isfinite(self.low) and (self.low > 0 or self.high < 0))


def _interval(estimate: float, draws: list[float], level: float) -> Interval:
    draws = np.asarray(draws, dtype=float)
    ok = draws[np.isfinite(draws)]
    if not len(ok):
        return Interval(estimate, float("nan"), float("nan"), 0.0)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(ok, [tail, 100 - tail])
    return Interval(estimate, float(low), float(high), len(ok) / len(draws))


def bootstrap(reference: Reference, runs: Sequence[tuple[np.ndarray, np.ndarray]], floor: Floor | None = None,
              draws: int = 2000, level: float = 0.95, seed: int = 0) -> Interval:
    """Paired bootstrap interval for the mean log S of one condition at one depth.

    The set of α values whose S is defined is fixed on the full data, so draws
    differ only in sampling, not in which runs are averaged.
    """
    return bootstrap_both(reference, runs, floor, draws, level, seed, statistics=("s",))["s"]


def bootstrap_both(reference: Reference, runs: Sequence[tuple[np.ndarray, np.ndarray]], floor: Floor | None = None,
                   draws: int = 2000, level: float = 0.95, seed: int = 0,
                   statistics: Sequence[str] = ("s", "g")) -> dict[str, Interval]:
    """Paired bootstrap intervals for the mean log S and the mean log G of one condition,
    from one shared draw of prompts and passages (the same draws ``bootstrap`` makes).

    Each statistic keeps the α values where it is defined on the full data.
    """
    n_b, n_c = reference.delta_b.shape[1], reference.delta_c.shape[1]
    curve_b, curve_c = reference.curves()
    kept = {k: [run for run in runs
                if np.isfinite(STATISTICS[k](curve_b, curve_c, float(run[0].mean()), float(run[1].mean()), floor))]
            for k in statistics}
    estimate = {k: _mean_log(STATISTICS[k], reference, kept[k], floor) for k in statistics}
    rng = np.random.default_rng(seed)
    values = {k: [] for k in statistics}
    for _ in range(draws):
        prompts, passages = rng.integers(0, n_b, n_b), rng.integers(0, n_c, n_c)
        for k in statistics:
            values[k].append(_mean_log(STATISTICS[k], reference, kept[k], floor, prompts, passages))
    return {k: _interval(estimate[k], values[k], level) for k in statistics}


def bootstrap_trend(low: tuple[Reference, Sequence], high: tuple[Reference, Sequence], floor_low: Floor | None = None,
                    floor_high: Floor | None = None, draws: int = 2000, level: float = 0.95, seed: int = 0) -> Interval:
    """Interval for mean log S at the largest depth minus that at the smallest.

    ``low`` and ``high`` are (reference, runs) pairs. Every run is scored on the
    same prompts and passages, so one index draw is shared by both depths.
    """
    (ref_lo, runs_lo), (ref_hi, runs_hi) = low, high
    n_b, n_c = ref_lo.delta_b.shape[1], ref_lo.delta_c.shape[1]
    if (n_b, n_c) != (ref_hi.delta_b.shape[1], ref_hi.delta_c.shape[1]):
        raise ValueError("Both depths must be scored on the same prompts and passages")

    def defined(reference, runs, floor):
        curve_b, curve_c = reference.curves()
        return [run for run in runs
                if np.isfinite(convert(curve_b, curve_c, float(run[0].mean()), float(run[1].mean()), floor).log_s)]

    runs_lo, runs_hi = defined(ref_lo, runs_lo, floor_low), defined(ref_hi, runs_hi, floor_high)
    estimate = mean_log_s(ref_hi, runs_hi, floor_high) - mean_log_s(ref_lo, runs_lo, floor_low)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        prompts, passages = rng.integers(0, n_b, n_b), rng.integers(0, n_c, n_c)
        values.append(mean_log_s(ref_hi, runs_hi, floor_high, prompts, passages)
                      - mean_log_s(ref_lo, runs_lo, floor_low, prompts, passages))
    return _interval(estimate, values, level)


def forgetting_curve(reference: Reference, runs: Mapping[int, tuple[np.ndarray, np.ndarray]],
                     floor: Floor | None = None) -> dict[int, Point]:
    """α_B(n) and α_C(n) for one-shot runs keyed by n (proposal figure 2).

    For random-direction runs only α_C is meaningful; α_B will be nan.
    """
    curve_b, curve_c = reference.curves()
    return {n: convert(curve_b, curve_c, float(b.mean()), float(c.mean()), floor) for n, (b, c) in sorted(runs.items())}
