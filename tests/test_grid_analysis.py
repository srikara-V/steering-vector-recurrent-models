"""The stage-2 analysis (experiments/alignment_tax/grid_analysis.py).

On synthetic power-law curves with known S it must recover S, its direction of
change, and the loss-budget readout exactly. On the tiny model it must run the
whole pipeline: parts on disk, assembly, analysis, figures.
"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import grid  # noqa: E402
import grid_analysis as ga  # noqa: E402
from grid import Condition  # noqa: E402
from recurrent_steering.selectivity import Floor, Reference  # noqa: E402

ALPHAS = np.geomspace(0.005, 1.6, 16)


def synthetic():
    """ΔB = 10·b_i·α_B and ΔC = 3·c_i·α_C²: a run at (α_B, α_C) has S = α_B / α_C."""
    rng = np.random.default_rng(0)
    b_i, c_i = rng.gamma(4, 0.25, 200), rng.gamma(4, 0.25, 200)
    run = lambda ab, ac: (10 * b_i * ab, 3 * c_i * ac ** 2)
    pairs = [run(a, a) for a in ALPHAS]
    ref = Reference(ALPHAS, np.stack([b for b, _ in pairs]), np.stack([c for _, c in pairs]))
    cfg = dict(depths=[4, 8, 32], one_shot_depth=32, one_shot_n=[1, 2, 4], min_elasticity=0.5)
    runs = {}
    for n, s in ((1, 2.0), (2, 1.0), (4, 0.5)):          # one-shot: S falls with n
        for a in (0.05, 0.1, 0.2):
            runs[Condition("one_shot", 32, "learned", a, n)] = run(s * a, a)
        runs[Condition("one_shot", 32, "random", 0.2, n)] = (0 * b_i, run(0, 0.2 / n)[1])
    for r, s in ((4, 1.0), (8, 1.5), (32, 2.0)):          # persistent: S rises with r
        for a in (0.05, 0.1, 0.2, 0.4):
            runs[Condition("persistent", r, "learned", a)] = run(1.7 * s * a, 1.7 * a)
    data = ga.Data(cfg, ALPHAS, {r: ref for r in cfg["depths"]}, {r: [ref, ref] for r in cfg["depths"]},
                   {r: Floor(1e-4, 1e-6, 0.5) for r in cfg["depths"]}, runs,
                   {c: [v, v] for c, v in runs.items()})
    return data, {"frozen": [8, 32], "sensitivity": [4, 8, 32]}


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.passing = synthetic()
        cls.report = ga.analyze(cls.data, cls.passing, loss_budget=0.1, draws=50)

    def test_one_shot_s_and_falling_trend(self):
        h1 = self.report["h1_one_shot"]
        for n, s in ((1, 2.0), (2, 1.0), (4, 0.5)):
            self.assertAlmostEqual(h1["per_n"][n]["s"], s, places=9)
            self.assertEqual(h1["per_n"][n]["per_seed_mean_log_s"], [np.log(s)] * 2)
        self.assertTrue(h1["per_n"][1]["above_one"])
        self.assertTrue(h1["per_n"][4]["below_one"])
        self.assertEqual((h1["trend"]["n_low"], h1["trend"]["n_high"]), (1, 4))
        self.assertAlmostEqual(h1["trend"]["difference"], np.log(0.25), places=9)
        self.assertTrue(h1["trend"]["falling"])

    def test_persistent_trend_uses_only_passing_depths(self):
        h2 = self.report["h2_persistent"]
        self.assertAlmostEqual(h2["per_r"][4]["s"], 1.0, places=9)   # computed, flagged
        self.assertFalse(h2["per_r"][4]["passes"]["frozen"])
        frozen, sensitivity = h2["trend"]["frozen"], h2["trend"]["sensitivity"]
        self.assertEqual((frozen["r_low"], frozen["r_high"]), (8, 32))
        self.assertAlmostEqual(frozen["difference"], np.log(2 / 1.5), places=9)
        self.assertEqual(sensitivity["r_low"], 4)
        self.assertAlmostEqual(sensitivity["difference"], np.log(2), places=9)
        self.assertTrue(sensitivity["rising"])

    def test_forgetting_and_random_control(self):
        f = self.report["forgetting"]
        self.assertAlmostEqual(f["learned"][0.2][4]["alpha_b"], 0.1, places=9)
        self.assertAlmostEqual(f["learned"][0.2][4]["alpha_c"], 0.2, places=9)
        for n in (1, 2, 4):
            self.assertIsNone(f["random"][0.2][n]["alpha_b"])      # a random direction does not steer
            self.assertAlmostEqual(f["random"][0.2][n]["alpha_c"], 0.2 / n, places=9)

    def test_budget_readout(self):
        b = self.report["budget_readout"]
        mean_c_i = self.data.reference[4].delta_c.mean(1)[0] / (3 * ALPHAS[0] ** 2)
        alpha = np.sqrt(0.1 / (3 * mean_c_i))                     # where 3·mean(c_i)·α² = budget
        self.assertAlmostEqual(b[4]["reference"]["alpha"], alpha, places=9)
        # S = 1 at r = 4: equal ΔB at equal loss; S = 1.5 and 2: that much more ΔB
        for r, s in ((4, 1.0), (8, 1.5), (32, 2.0)):
            self.assertAlmostEqual(b[r]["persistent"]["delta_b"] / b[r]["reference"]["delta_b"], s, places=9)


class PipelineTests(unittest.TestCase):
    def test_tiny_model_end_to_end(self):
        import test_grid as tg

        tg.GridTests.setUpClass()
        t = tg.GridTests()
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            grid.write_config(run, tg.TINY, tg.CANDIDATES)
            for stage in (1, 2):
                for spec, values in t.run_stage(stage, tg.TINY).values():
                    grid.save_part(run, spec, values, tg.TINY, seconds=0.0)
            data, passing = ga.load(run, {"positive": [3, 5], "negative": [7, 9]})
            # every run except the learned reference sweep (the calibration) and the unsteered runs
            self.assertEqual(len(data.runs), 3 * 3 + len(grid.conditions(2, tg.TINY)))
            report = ga.analyze(data, passing, loss_budget=0.01, draws=20)
            ga.figures(run, data, report)
            ga.summary(report)
            for name in ("fig_selectivity.png", "fig_forgetting.png", "fig_tradeoff.png"):
                self.assertTrue((run / name).exists(), name)


if __name__ == "__main__":
    unittest.main()
