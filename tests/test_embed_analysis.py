"""Follow-up WP4 analysis (experiments/alignment_tax/embed_analysis.py): the pilot's α rule and
the main sweep's readouts on synthetic curves with known S."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax"))

import embed_analysis as ea  # noqa: E402
import grid_analysis as ga  # noqa: E402
from grid import Condition  # noqa: E402
from recurrent_steering.selectivity import Floor, Reference  # noqa: E402

ALPHAS = np.geomspace(0.005, 1.6, 16)
GRID = np.geomspace(0.01, 2.56, 9)


class RuleTests(unittest.TestCase):
    def test_floor_cap_thinning_and_random(self):
        db = 0.01 * GRID / GRID[0]          # 0.01, 0.02, …: above 2 × 0.006 from the second point
        dc = 0.001 * (GRID / GRID[0]) ** 2   # 0.001, 0.004, …, capped at 0.3: up to the fifth point (0.256)
        out = ea.select_alphas(GRID, db, dc, floor_b=0.006, cap_c=0.3)
        self.assertEqual(out["qualifying"], [float(a) for a in GRID[1:5]])
        self.assertEqual(out["chosen"], out["qualifying"])
        self.assertEqual(out["random"], [float(GRID[1]), float(GRID[4])])
        self.assertTrue(out["proceed"])
        wide = ea.select_alphas(GRID, db, dc, floor_b=0.001, cap_c=1e3)
        self.assertEqual(len(wide["chosen"]), 5)
        self.assertEqual(wide["chosen"][0], float(GRID[0]))
        self.assertEqual(wide["chosen"][-1], float(GRID[-1]))

    def test_non_monotone_or_empty_stops(self):
        db = np.array([0.1, 0.2, 0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        out = ea.select_alphas(GRID, db, np.zeros(9), floor_b=0.01, cap_c=1.0)
        self.assertFalse(out["monotone"])
        self.assertFalse(out["proceed"])
        none = ea.select_alphas(GRID, np.zeros(9), np.zeros(9), floor_b=0.01, cap_c=1.0)
        self.assertEqual((none["chosen"], none["proceed"]), ([], False))


def synthetic(s_by_depth: dict[int, float]):
    """Embed runs whose α_B = s · α_C, with α_C = α_e, on a power-law reference at each depth."""
    rng = np.random.default_rng(0)
    b_i, c_i = rng.gamma(4, 0.25, 200), rng.gamma(4, 0.25, 200)
    run = lambda ab, ac: (10 * b_i * ab, 3 * c_i * ac ** 2)
    pairs = [run(a, a) for a in ALPHAS]
    ref = Reference(ALPHAS, np.stack([b for b, _ in pairs]), np.stack([c for _, c in pairs]))
    depths = sorted(s_by_depth)
    runs = {Condition("embed", r, "learned_e", a): run(s_by_depth[r] * a, a) for r in depths for a in (0.1, 0.2)}
    runs.update({Condition("embed", r, "random_e", 0.2): run(0.0, 0.3) for r in depths})
    return ga.Data({}, ALPHAS, {r: ref for r in depths}, {r: [ref, ref] for r in depths},
                   {r: Floor(1e-4, 1e-6, 0.5) for r in depths}, runs, {c: [v, v] for c, v in runs.items()})


class MainTests(unittest.TestCase):
    def test_s_by_depth_trend_and_random(self):
        data = synthetic({8: 1.0, 32: 1.2, 64: 1.5})
        cal = dict(h2_persistent=dict(per_r={"8": dict(s=0.95, low=-0.1, high=0.0)}))
        report = ea.analyze(data, [8, 32, 64], cal, draws=50)
        for r, s in ((8, 1.0), (32, 1.2), (64, 1.5)):
            self.assertAlmostEqual(report["by_depth"][r]["s"], s, places=6)
            for p in report["per_alpha"][r].values():
                self.assertAlmostEqual(p["s"], s, places=6)
                self.assertAlmostEqual(p["alpha_c_over_alpha"], 1.0, places=6)
        self.assertEqual(report["trend_from"], 8)
        self.assertAlmostEqual(report["trend"]["difference"], np.log(1.5), places=6)
        self.assertTrue(report["trend"]["rising"])
        self.assertAlmostEqual(report["random"]["32:0.2"]["alpha_c_over_alpha"], 1.5, places=6)
        self.assertEqual(report["persistent_for_comparison"], {8: dict(s=0.95, low=-0.1, high=0.0)})


if __name__ == "__main__":
    unittest.main()
