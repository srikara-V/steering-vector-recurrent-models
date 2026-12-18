"""Selectivity S = α_B / α_C, the gain G, and their bootstrap intervals.

Inputs are paired per-item differences (steered minus unsteered, same depth and
starting state, averaged over starting states): ΔB per behavior prompt and ΔC per
neutral passage.

* Calibration. At each depth the reference α sweep gives the mean curves ΔB(α) and
  ΔC(α). Each is made non-decreasing (isotonic regression) and interpolated linearly
  in log Δ against log α, which is exact for any power law. Only the positive part
  of a curve is used.
* Conversion. A run's mean ΔB maps to α_B, the reference α with the same ΔB, and its
  mean ΔC to α_C; S = α_B / α_C. Each α is undefined (nan) below the noise floor,
  outside the calibrated range, or where the curve's log-log slope is below
  ``Floor.min_elasticity``: inverting a saturated curve is unreliable.
* Gain. G = run's mean ΔB ÷ reference ΔB at α_C. It does not invert the ΔB curve.
* Uncertainty. A paired bootstrap resamples prompts and passages, with one shared
  draw for the calibration and the runs, and reports the 95% interval of the mean
  log S over a condition's α values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

NAN = float("nan")
LEVEL = 0.95   # bootstrap interval coverage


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
    def fit(cls, alphas: Sequence[float], means: Sequence[float]) -> Curve:
        alphas, means = np.asarray(alphas, dtype=float), np.asarray(means, dtype=float)
        if alphas.ndim != 1 or alphas.shape != means.shape or len(alphas) < 2:
            raise ValueError("Need matching 1-D arrays with at least two α values")
        if (alphas <= 0).any() or (np.diff(alphas) <= 0).any():
            raise ValueError("Reference α values must be positive and strictly increasing")
        return cls(alphas, isotonic(means))

    def _positive(self) -> tuple[np.ndarray, np.ndarray]:
        keep = self.values > 0
        return self.alphas[keep], self.values[keep]

    def _levels(self) -> tuple[np.ndarray, np.ndarray]:
        """The distinct positive Δ levels and the mean log α of each.

        Flat stretches of the isotonic fit collapse to one level at the mean of their log α."""
        a, v = self._positive()
        levels, inverse = np.unique(v, return_inverse=True)
        return levels, np.bincount(inverse, np.log(a)) / np.bincount(inverse)

    @property
    def range(self) -> tuple[float, float]:
        """The calibrated Δ range (the positive part of the curve); nan under two points."""
        _, v = self._positive()
        return (float(v[0]), float(v[-1])) if len(v) >= 2 else (NAN, NAN)

    def _in_range(self, value: float) -> bool:
        low, high = self.range
        return bool(np.isfinite(value) and low <= value <= high)

    def __call__(self, alpha: float) -> float:
        """Δ at α by log-log interpolation; nan outside the positive, calibrated part."""
        a, v = self._positive()
        if len(v) < 2 or not a[0] <= alpha <= a[-1]:
            return NAN
        return float(np.exp(np.interp(np.log(alpha), np.log(a), np.log(v))))

    def invert(self, value: float) -> float:
        """The reference α that gives this Δ; nan outside the calibrated range."""
        if not self._in_range(value):
            return NAN
        levels, log_alpha = self._levels()
        if len(levels) == 1:
            return float(np.exp(log_alpha[0]))
        return float(np.exp(np.interp(np.log(value), np.log(levels), log_alpha)))

    def elasticity(self, value: float) -> float:
        """Local d log Δ / d log α at this Δ: 1 for a linear curve, 2 for a quadratic one,
        near 0 where the curve saturates; nan outside the calibrated range."""
        if not self._in_range(value):
            return NAN
        levels, log_alpha = self._levels()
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
        """The ΔB and ΔC curves, optionally on a resample of the prompts and passages."""
        b = self.delta_b if prompts is None else self.delta_b[:, prompts]
        c = self.delta_c if passages is None else self.delta_c[:, passages]
        return Curve.fit(self.alphas, b.mean(axis=1)), Curve.fit(self.alphas, c.mean(axis=1))


@dataclass(frozen=True)
class Floor:
    """Noise floors for the mean ΔB and ΔC at one depth, and the smallest curve
    elasticity at which an inversion is trusted."""

    b: float
    c: float
    min_elasticity: float = 0.0

    @classmethod
    def from_unsteered(cls, b_diff: np.ndarray, c_diff: np.ndarray, min_elasticity: float = 0.0) -> Floor:
        """From the per-item difference between two unsteered runs with different starting
        states. Each floor is the larger of |mean difference| and two standard errors of it."""

        def one(diff):
            diff = np.asarray(diff, dtype=float).ravel()
            se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
            return max(abs(float(diff.mean())), 2.0 * float(se))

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
    """α_B and α_C for one run; each is nan below the floor, out of range, or on a
    stretch of its curve flatter than ``floor.min_elasticity``."""

    def one(curve, mean, threshold):
        if floor is not None and (mean <= threshold or not curve.elasticity(mean) >= floor.min_elasticity):
            return NAN
        return curve.invert(mean)

    return Point(one(curve_b, mean_b, floor.b if floor else 0.0), one(curve_c, mean_c, floor.c if floor else 0.0))


def gain(curve_b: Curve, curve_c: Curve, mean_b: float, mean_c: float, floor: Floor | None = None) -> float:
    """G = (run's mean ΔB) ÷ (reference ΔB at the run's α_C); nan where α_C is undefined."""
    alpha_c = convert(curve_b, curve_c, mean_b, mean_c, floor).alpha_c
    return float(mean_b / curve_b(alpha_c)) if np.isfinite(alpha_c) else NAN


def _log_stat(stat: str, curve_b: Curve, curve_c: Curve, mean_b: float, mean_c: float, floor) -> float:
    """log S or log G of one run (nan where undefined)."""
    if stat == "s":
        return convert(curve_b, curve_c, mean_b, mean_c, floor).log_s
    g = gain(curve_b, curve_c, mean_b, mean_c, floor)
    return float(np.log(g)) if g > 0 else NAN


def mean_log(reference: Reference, runs: Sequence[tuple[np.ndarray, np.ndarray]], floor: Floor | None = None,
             stat: str = "s", prompts=None, passages=None) -> float:
    """Mean log S (or log G) over a condition's runs, one per α, skipping undefined ones.

    ``runs`` holds (ΔB per prompt, ΔC per passage) pairs; ``prompts`` and ``passages``
    optionally resample the items."""
    curve_b, curve_c = reference.curves(prompts, passages)
    values = []
    for b, c in runs:
        b = b if prompts is None else b[prompts]
        c = c if passages is None else c[passages]
        value = _log_stat(stat, curve_b, curve_c, float(b.mean()), float(c.mean()), floor)
        if np.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else NAN


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    defined: float  # fraction of bootstrap draws where the statistic was defined

    @property
    def excludes_zero(self) -> bool:
        return bool(np.isfinite(self.low) and (self.low > 0 or self.high < 0))


def _interval(estimate: float, draws: list[float]) -> Interval:
    draws = np.asarray(draws, dtype=float)
    ok = draws[np.isfinite(draws)]
    if not len(ok):
        return Interval(estimate, NAN, NAN, 0.0)
    tail = (1 - LEVEL) / 2 * 100
    low, high = np.percentile(ok, [tail, 100 - tail])
    return Interval(estimate, float(low), float(high), len(ok) / len(draws))


def _defined(stat: str, reference: Reference, runs, floor) -> list:
    """The runs whose statistic is defined on the full data. Draws average over these
    runs only, so they differ in sampling, not in which α values are included."""
    curve_b, curve_c = reference.curves()
    return [run for run in runs
            if np.isfinite(_log_stat(stat, curve_b, curve_c, float(run[0].mean()), float(run[1].mean()), floor))]


def bootstrap(reference: Reference, runs: Sequence[tuple[np.ndarray, np.ndarray]], floor: Floor | None = None,
              draws: int = 2000, seed: int = 0, stats: Sequence[str] = ("s", "g")) -> dict[str, Interval]:
    """Paired bootstrap intervals for the mean log S and mean log G of one condition at
    one depth. Every statistic uses the same draws of prompts and passages."""
    n_b, n_c = reference.delta_b.shape[1], reference.delta_c.shape[1]
    kept = {k: _defined(k, reference, runs, floor) for k in stats}
    rng = np.random.default_rng(seed)
    values = {k: [] for k in stats}
    for _ in range(draws):
        prompts, passages = rng.integers(0, n_b, n_b), rng.integers(0, n_c, n_c)
        for k in stats:
            values[k].append(mean_log(reference, kept[k], floor, k, prompts, passages))
    return {k: _interval(mean_log(reference, kept[k], floor, k), values[k]) for k in stats}


def bootstrap_trend(low: tuple[Reference, Sequence], high: tuple[Reference, Sequence], floor_low: Floor | None = None,
                    floor_high: Floor | None = None, draws: int = 2000, seed: int = 0) -> Interval:
    """Interval for mean log S at the larger depth minus that at the smaller one.

    ``low`` and ``high`` are (reference, runs) pairs scored on the same items, so one
    draw of prompts and passages is shared by both depths."""
    (ref_lo, runs_lo), (ref_hi, runs_hi) = low, high
    n_b, n_c = ref_lo.delta_b.shape[1], ref_lo.delta_c.shape[1]
    if (n_b, n_c) != (ref_hi.delta_b.shape[1], ref_hi.delta_c.shape[1]):
        raise ValueError("Both depths must be scored on the same prompts and passages")
    runs_lo, runs_hi = _defined("s", ref_lo, runs_lo, floor_low), _defined("s", ref_hi, runs_hi, floor_high)

    def difference(prompts=None, passages=None):
        return (mean_log(ref_hi, runs_hi, floor_high, "s", prompts, passages)
                - mean_log(ref_lo, runs_lo, floor_low, "s", prompts, passages))

    rng = np.random.default_rng(seed)
    values = [difference(rng.integers(0, n_b, n_b), rng.integers(0, n_c, n_c)) for _ in range(draws)]
    return _interval(difference(), values)


def forgetting_curve(reference: Reference, runs: Mapping[int, tuple[np.ndarray, np.ndarray]],
                     floor: Floor | None = None) -> dict[int, Point]:
    """α_B(n) and α_C(n) for one-shot runs keyed by n. For a random direction only α_C is meaningful."""
    curve_b, curve_c = reference.curves()
    return {n: convert(curve_b, curve_c, float(b.mean()), float(c.mean()), floor) for n, (b, c) in sorted(runs.items())}
