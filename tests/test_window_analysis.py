"""Follow-up WP2 analysis (experiments/alignment_tax/window_analysis.py).

The predictions must sum the one-shot forgetting curve as documented, and the
whole pipeline must run on the tiny model with the exact reproduction checks at 0.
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
import window_analysis as wa  # noqa: E402


class PredictionTests(unittest.TestCase):
    def test_halving_kicks_sum_to_two(self):
        f = {n: 0.5 ** n for n in (1, 2, 3, 4, 6, 8, 16, 28)}
        filled = wa.fill(f, 32)
        self.assertAlmostEqual(filled[0], 1.0)
        self.assertAlmostEqual(filled[5], (0.5 ** 4 + 0.5 ** 6) / 2)   # gap: linear in j
        self.assertAlmostEqual(filled[:3].sum(), 1.75)

    def test_undefined_values(self):
        f = {1: 0.6, 2: None, 3: 0.4, 8: None}
        np.testing.assert_allclose(wa.fill(f, 6), [1, 0.6, 0.5, 0.4, 0, 0])           # interior: interpolated
        # tail: falls linearly from n = 3 to 0 at the next measured n, 8
        np.testing.assert_allclose(wa.fill(f, 6, decay_to=32), [1, 0.6, 0.5, 0.4, 0.32, 0.24])

    def test_predictions_from_a_report(self):
        report = {"forgetting": {"learned": {"0.2": {
            "1": {"alpha_b": 0.1, "alpha_c": 0.16}, "2": {"alpha_b": 0.04, "alpha_c": 0.12},
            "4": {"alpha_b": None, "alpha_c": 0.08}, "8": {"alpha_b": None, "alpha_c": None}}}}}
        p = wa.predictions(report, [1, 2, 4, 8])[0.2]
        self.assertAlmostEqual(p[1]["steering_sum"], 1.0)
        self.assertAlmostEqual(p[2]["steering_sum"], 1.5)
        self.assertAlmostEqual(p[8]["steering_sum"], 1.7)
        self.assertAlmostEqual(p[2]["damage_sum"][0], 1.8)
        self.assertAlmostEqual(p[2]["damage_rss"][0], np.sqrt(1 + 0.64))
        # f_C = 1, .8, .6, .5, .4; then 0 (low) or a decay to 0 at n = 8 (high)
        self.assertAlmostEqual(p[8]["damage_sum"][0], 3.3)
        self.assertAlmostEqual(p[8]["damage_sum"][1], 3.3 + 0.4 * (3 + 2 + 1) / 4)


class PipelineTests(unittest.TestCase):
    def test_tiny_model_end_to_end(self):
        import test_grid as tg

        tg.GridTests.setUpClass()
        t = tg.GridTests()
        sets = {"positive": [3, 5], "negative": [7, 9]}
        with tempfile.TemporaryDirectory() as tmp:
            calib, win = Path(tmp) / "calib", Path(tmp) / "window"
            grid.write_config(calib, tg.TINY, tg.CANDIDATES)
            for stage in (1, 2):
                for spec, values in t.run_stage(stage, tg.TINY).values():
                    grid.save_part(calib, spec, values, tg.TINY, seconds=0.0)
            cfg = dict(tg.TINY_WINDOW, window_alphas=[0.1, 0.3], window_random_alphas=[0.3],
                       check_reference_alphas=[0.3])
            grid.write_config(win, cfg, tg.CANDIDATES)
            for spec, values in t.run_stage(2, cfg).values():
                grid.save_part(win, spec, values, cfg, seconds=0.0)
            data, passing, checks = wa.load(win, calib, sets)
            # persistent α 0.1 and 0.3 are in the calibration run's stage 2: reproduced exactly
            self.assertEqual(checks["persistent_vs_stage2"]["runs"], 2 * 3 + 3)
            self.assertEqual((checks["persistent_vs_stage2"]["b"], checks["persistent_vs_stage2"]["c"]), (0.0, 0.0))
            self.assertEqual(checks["reference_vs_stage1"], {"b": 0.0, "c": 0.0})
            cal_data, cal_passing = ga.load(calib, sets)
            stage2 = ga.analyze(cal_data, cal_passing, loss_budget=0.01, draws=5)
            import json
            stage2 = json.loads(json.dumps(stage2, default=str))
            predicted = wa.predictions(stage2, cfg["window_k"])
            report = wa.analyze(data, passing, checks, predicted, draws=5)
            full = report["window"]["runs"]["learned"][0.3][4]
            closed = ga.gain_point(data, grid.Condition("persistent", 4, "learned", 0.3))
            self.assertEqual(full["mean_delta_b"], closed["mean_delta_b"])   # k = r is persistent
            self.assertEqual(sorted(report["open_persistent"]["per_r"]), [2, 4, 6])
            wa.figure(win, json.loads(json.dumps(report, default=str)))
            wa.summary(report)
            self.assertTrue((win / "fig_window.png").exists())


if __name__ == "__main__":
    unittest.main()
