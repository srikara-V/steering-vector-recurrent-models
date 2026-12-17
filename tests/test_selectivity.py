"""Selectivity on synthetic curves where the right answer is known.

The reference vector at strength α gives per-item effects ΔB_i = b_i·α and
ΔC_i = c_i·α² (behavior roughly linear, damage roughly quadratic, full draft §3.2).
A run equivalent to a reference vector of strength α' must give S = 1; a run
that steers like α = 4 but damages like α = 2 must give S = 2.
"""

import unittest

import numpy as np

from recurrent_steering.selectivity import (
    Curve, Floor, Reference, bootstrap, bootstrap_both, bootstrap_trend, convert, forgetting_curve, gain, isotonic,
    mean_log_g,
)

ALPHAS = np.geomspace(0.5, 8, 8)


def make(n_b=200, n_c=200, noise=0.0, seed=0, b_power=1.0, c_power=2.0):
    """Item slopes, a reference sweep, and a function producing a run (ΔB, ΔC)."""
    rng = np.random.default_rng(seed)
    b_i, c_i = rng.gamma(4, 0.25, n_b), rng.gamma(4, 0.25, n_c)  # positive, mean 1

    def run(alpha_b, alpha_c):
        return (b_i * alpha_b ** b_power + noise * rng.standard_normal(n_b),
                c_i * alpha_c ** c_power + noise * rng.standard_normal(n_c))

    pairs = [run(a, a) for a in ALPHAS]
    reference = Reference(ALPHAS, np.stack([b for b, _ in pairs]), np.stack([c for _, c in pairs]))
    return reference, run


class CurveTests(unittest.TestCase):
    def test_isotonic(self):
        np.testing.assert_allclose(isotonic([1, 3, 2, 4]), [1, 2.5, 2.5, 4])
        np.testing.assert_allclose(isotonic([3, 2, 1]), [2, 2, 2])
        np.testing.assert_allclose(isotonic([1, 2, 3]), [1, 2, 3])

    def test_power_laws_round_trip_exactly_between_grid_points(self):
        for k in (1, 2, 3):
            curve = Curve.fit(ALPHAS, ALPHAS ** k)
            for alpha in (0.6, 1.3, 2.9, 7.7):
                self.assertAlmostEqual(curve.invert(alpha ** k), alpha, places=10)
                self.assertAlmostEqual(curve(alpha), alpha ** k, places=10)

    def test_out_of_range_and_non_positive(self):
        curve = Curve.fit(ALPHAS, ALPHAS)
        self.assertTrue(np.isnan(curve.invert(0.1)))
        self.assertTrue(np.isnan(curve.invert(100)))
        self.assertTrue(np.isnan(curve(20)))
        # Non-positive calibration points are dropped; the range starts at the first positive one.
        curve = Curve.fit(ALPHAS, [-0.1, 0.0, 1, 2, 4, 8, 16, 32])
        self.assertEqual(curve.range, (1.0, 32.0))
        self.assertAlmostEqual(curve.invert(1.0), ALPHAS[2])

    def test_flat_stretch_maps_to_its_centre(self):
        curve = Curve.fit([1, 2, 4, 8], [1, 3, 2, 4])  # isotonic pools the middle two to 2.5
        self.assertAlmostEqual(curve.invert(2.5), np.sqrt(2 * 4))

    def test_rejects_bad_alphas(self):
        with self.assertRaises(ValueError):
            Curve.fit([1, 1, 2], [1, 2, 3])
        with self.assertRaises(ValueError):
            Curve.fit([0, 1, 2], [1, 2, 3])


class SelectivityTests(unittest.TestCase):
    def test_shrinkage_gives_s_equal_one_where_the_raw_ratio_does_not(self):
        reference, run = make()
        curves = reference.curves()
        for alpha in (0.7, 1.9, 4.4):
            b, c = run(alpha, alpha)
            point = convert(*curves, b.mean(), c.mean())
            self.assertAlmostEqual(point.s, 1.0, places=9)
        # The raw ratio rewards mere shrinkage: halving α doubles ΔB/ΔC.
        (b1, c1), (b2, c2) = run(4, 4), run(2, 2)
        self.assertAlmostEqual((b2.mean() / c2.mean()) / (b1.mean() / c1.mean()), 2.0)

    def test_selective_run(self):
        reference, run = make()
        b, c = run(4, 2)
        point = convert(*reference.curves(), b.mean(), c.mean())
        self.assertAlmostEqual(point.alpha_b, 4, places=9)
        self.assertAlmostEqual(point.alpha_c, 2, places=9)
        self.assertAlmostEqual(point.s, 2, places=9)

    def test_floor_and_range_make_s_undefined(self):
        reference, run = make()
        b, c = run(1, 1)
        self.assertTrue(np.isnan(convert(*reference.curves(), b.mean(), c.mean(), Floor(b.mean() + 1, 0)).s))
        self.assertTrue(np.isnan(convert(*reference.curves(), b.mean(), c.mean(), Floor(0, c.mean() + 1)).s))
        b, c = run(20, 1)  # steers beyond the calibrated range
        self.assertTrue(np.isnan(convert(*reference.curves(), b.mean(), c.mean()).alpha_b))

    def test_saturating_curve_is_flagged_by_elasticity(self):
        """ΔB that saturates (tanh) is not a power law, so interpolation biases S slightly.

        With elasticity >= 0.5 the bias stays under 2.5% for 8 log-spaced α values and
        under 1% for 12. Where the curve flattens, elasticity is low and α_B is withheld.
        """
        rng = np.random.default_rng(1)
        b_i, c_i = rng.gamma(4, 0.25, 100), rng.gamma(4, 0.25, 100)
        f = lambda a: np.tanh(a / 3)
        for n_alpha, tolerance in ((8, 0.025), (12, 0.01)):
            alphas = np.geomspace(0.5, 8, n_alpha)
            reference = Reference(alphas, np.stack([b_i * f(a) for a in alphas]),
                                  np.stack([c_i * a ** 2 for a in alphas]))
            curve_b, curve_c = reference.curves()
            for alpha in np.geomspace(0.55, 7.8, 25):
                mean_b = (b_i * f(alpha)).mean()
                if curve_b.elasticity(mean_b) >= 0.5:
                    point = convert(curve_b, curve_c, mean_b, (c_i * alpha ** 2).mean())
                    self.assertAlmostEqual(point.s, 1.0, delta=tolerance, msg=f"{n_alpha} values, alpha={alpha:.2f}")
        saturated = (b_i * f(7.0)).mean()
        self.assertLess(curve_b.elasticity(saturated), 0.5)
        point = convert(curve_b, curve_c, saturated, (c_i * 49).mean(), Floor(0, 0, min_elasticity=0.5))
        self.assertTrue(np.isnan(point.alpha_b))
        self.assertAlmostEqual(point.alpha_c, 7.0, places=9)
        self.assertAlmostEqual(curve_c.elasticity((c_i * 9).mean()), 2.0, places=9)


class BootstrapTests(unittest.TestCase):
    def test_null_interval_covers_zero_and_selective_excludes_it(self):
        reference, run = make(noise=0.3, seed=2)
        floor = Floor(0.05, 0.05)
        null = bootstrap(reference, [run(a, a) for a in (1.5, 3, 5)], floor, draws=400)
        self.assertFalse(null.excludes_zero, null)
        self.assertAlmostEqual(null.defined, 1.0)
        selective = bootstrap(reference, [run(2 * a, a) for a in (1.5, 2, 3)], floor, draws=400)
        self.assertTrue(selective.excludes_zero, selective)
        self.assertLess(selective.low, np.log(2))
        self.assertGreater(selective.high, np.log(2))

    def test_depth_trend(self):
        ref_lo, run_lo = make(noise=0.3, seed=3)
        ref_hi, run_hi = make(noise=0.3, seed=4)
        flat = bootstrap_trend((ref_lo, [run_lo(a, a) for a in (1.5, 3)]),
                               (ref_hi, [run_hi(a, a) for a in (1.5, 3)]), draws=400)
        self.assertFalse(flat.excludes_zero, flat)
        rising = bootstrap_trend((ref_lo, [run_lo(a, a) for a in (1.5, 3)]),
                                 (ref_hi, [run_hi(2 * a, a) for a in (1.5, 3)]), draws=400)
        self.assertTrue(rising.excludes_zero, rising)
        self.assertGreater(rising.estimate, 0)

    def test_floor_is_at_least_two_standard_errors(self):
        rng = np.random.default_rng(6)
        noise = rng.standard_normal(400)
        centred = noise - noise.mean()                     # mean exactly 0
        floor = Floor.from_unsteered(centred, centred + 5)
        self.assertAlmostEqual(floor.b, 2 * centred.std(ddof=1) / 20, places=12)
        self.assertAlmostEqual(floor.c, 5.0, places=12)    # a large mean wins

    def test_forgetting_curve_with_random_direction(self):
        reference, run = make()
        rng = np.random.default_rng(5)
        runs = {n: (0.001 * rng.standard_normal(200), run(1, 4 / n)[1]) for n in (1, 2, 4)}
        curve = forgetting_curve(reference, runs, Floor(0.01, 0.01))
        self.assertEqual(list(curve), [1, 2, 4])
        for n, point in curve.items():
            self.assertTrue(np.isnan(point.alpha_b))  # a random direction does not steer
            self.assertAlmostEqual(point.alpha_c, 4 / n, places=9)


class GainTests(unittest.TestCase):
    """G = run's ΔB ÷ reference ΔB at the run's α_C (WP0b)."""

    def test_shrunken_reference_gives_g_equal_one(self):
        for b_power in (1.0, 0.7):
            reference, run = make(b_power=b_power)
            curves = reference.curves()
            for alpha in (0.7, 1.9, 4.4):
                b, c = run(alpha, alpha)
                self.assertAlmostEqual(gain(*curves, b.mean(), c.mean()), 1.0, places=9)

    def test_selective_run(self):
        # ΔB ∝ α_B^k, so the reference at α_C gives (α_C / α_B)^k of the run's ΔB.
        for b_power in (1.0, 0.7):
            reference, run = make(b_power=b_power)
            b, c = run(4, 2)
            self.assertAlmostEqual(gain(*reference.curves(), b.mean(), c.mean()), 2 ** b_power, places=9)

    def test_defined_where_b_curve_is_too_flat_to_invert(self):
        rng = np.random.default_rng(1)
        b_i, c_i = rng.gamma(4, 0.25, 100), rng.gamma(4, 0.25, 100)
        f = lambda a: np.tanh(a / 1.5)
        reference = Reference(ALPHAS, np.stack([b_i * f(a) for a in ALPHAS]), np.stack([c_i * a ** 2 for a in ALPHAS]))
        curves, floor = reference.curves(), Floor(0, 0, min_elasticity=0.5)
        b, c = b_i * f(6.0), c_i * 36
        self.assertTrue(np.isnan(convert(*curves, b.mean(), c.mean(), floor).alpha_b))
        # tanh is not a power law, so evaluating it between grid points is biased slightly.
        self.assertAlmostEqual(gain(*curves, b.mean(), c.mean(), floor), 1.0, delta=0.01)

    def test_undefined_when_damage_is_below_the_floor(self):
        reference, run = make()
        b, c = run(1, 1)
        self.assertTrue(np.isnan(gain(*reference.curves(), b.mean(), c.mean(), Floor(0, c.mean() + 1))))
        self.assertTrue(np.isnan(gain(*reference.curves(), b.mean(), 1e3)))   # out of the ΔC range

    def test_bootstrap_shares_the_draw_with_s(self):
        reference, run = make(noise=0.3, seed=2)
        floor = Floor(0.05, 0.05)
        runs = [run(a, a) for a in (1.5, 3, 5)]
        both = bootstrap_both(reference, runs, floor, draws=200)
        self.assertEqual(both["s"], bootstrap(reference, runs, floor, draws=200))
        self.assertFalse(both["g"].excludes_zero, both["g"])
        self.assertAlmostEqual(both["g"].estimate, mean_log_g(reference, runs, floor))
        selective = bootstrap_both(reference, [run(2 * a, a) for a in (1.5, 2, 3)], floor, draws=200)
        self.assertTrue(selective["g"].excludes_zero and selective["g"].low > 0, selective["g"])


if __name__ == "__main__":
    unittest.main()
