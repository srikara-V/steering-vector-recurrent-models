"""Follow-up WP3b, the mean-δ control: config, frozen δ̄ and the analysis on synthetic curves."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import grid  # noqa: E402
import grid_analysis as ga  # noqa: E402
import meandelta_analysis as ma  # noqa: E402
from grid import Condition  # noqa: E402
from recurrent_steering.selectivity import Floor, Reference  # noqa: E402

ALPHAS = np.geomspace(0.005, 1.6, 16)


class ConfigTests(unittest.TestCase):
    def test_conditions_and_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            (results / "diag").mkdir()
            delta = torch.arange(1.0, 7.0)
            save_file({"delta_bar": delta}, results / "diag" / "meandelta.safetensors")
            sha = hashlib.sha256((results / "diag" / "meandelta.safetensors").read_bytes()).hexdigest()
            cfg = grid.meandelta_config(grid.CONFIG, "grid-v1", "diag", sha, float(delta.norm()), 76.37)
            conds = grid.conditions(2, cfg)
            self.assertEqual(len(conds), 5 + 3)
            self.assertAlmostEqual(conds[2].alpha, round(float(delta.norm()) / 76.37, 6))
            self.assertEqual({c.vector for c in conds}, {"meandelta", "learned"})
            d = grid.meandelta_direction(results, cfg)
            torch.testing.assert_close(d, delta / delta.norm())
            bad = dict(cfg, meandelta=dict(cfg["meandelta"], sha256="0" * 64))
            with self.assertRaisesRegex(ValueError, "sha256"):
                grid.meandelta_direction(results, bad)

    def test_refusal_config(self):
        cfg = grid.CONFIGS["refusal-meandelta"]
        self.assertEqual((cfg["behavior"], cfg["calibration_run"], cfg["meandelta"]["run"]),
                         ("refusal", "grid-refusal-v1", "diag-refusal-v1"))
        self.assertEqual(cfg["meandelta_alphas"], [0.168176, 0.252264, 0.336352, 0.42044, 0.504528])
        self.assertEqual(len(grid.conditions(2, cfg)), 5 + 3)


def synthetic(plain_gain: float):
    """A persistent run at (α_B, α_C) = (0.3, 0.25), and plain runs c·δ̄ that steer
    ``plain_gain`` times as much as the CAA reference at the same damage."""
    rng = np.random.default_rng(0)
    b_i, c_i = rng.gamma(4, 0.25, 200), rng.gamma(4, 0.25, 200)
    run = lambda ab, ac: (10 * b_i * ab, 3 * c_i * ac ** 2)
    pairs = [run(a, a) for a in ALPHAS]
    ref = Reference(ALPHAS, np.stack([b for b, _ in pairs]), np.stack([c for _, c in pairs]))
    cfg = dict(meandelta_depth=32, meandelta_c=[0.5, 1.0, 1.5], meandelta_alphas=[0.1, 0.2, 0.3])
    runs = {Condition("reference", 32, "meandelta", a): run(plain_gain * a, a) for a in cfg["meandelta_alphas"]}
    data = ga.Data(cfg, ALPHAS, {32: ref}, {32: [ref, ref]}, {32: Floor(1e-4, 1e-6, 0.5)}, runs,
                   {c: [v, v] for c, v in runs.items()})
    target = run(1.2 * 0.25, 0.25)
    cal = ga.Data(cfg, ALPHAS, {32: ref}, {32: [ref, ref]}, {32: Floor(1e-4, 1e-6, 0.5)},
                  {Condition("persistent", 32, "learned", 0.2): target}, {})
    return data, target, ga.gain_point(cal, Condition("persistent", 32, "learned", 0.2))


class AnalysisTests(unittest.TestCase):
    def test_plain_vector_that_matches_is_reshaping(self):
        data, target, point = synthetic(1.2)
        report = ma.analyze(data, target, point, draws=50)
        self.assertAlmostEqual(report["persistent"]["s"], 1.2, places=6)
        for row in report["meandelta"].values():
            self.assertAlmostEqual(row["g"], 1.2, places=6)
            self.assertTrue(row["g_ci_overlaps_persistent"])
            self.assertAlmostEqual(row["persistent_minus_plain"]["g"]["log_difference"], 0.0, places=6)
        self.assertTrue(report["reading"]["reshaping"])

    def test_plain_vector_that_falls_short_is_context_dependence(self):
        data, target, point = synthetic(1.0)
        report = ma.analyze(data, target, point, draws=50)
        for row in report["meandelta"].values():
            self.assertAlmostEqual(row["persistent_minus_plain"]["g"]["log_difference"], np.log(1.2), places=6)
            self.assertTrue(row["persistent_minus_plain"]["g"]["persistent_better"])
        self.assertTrue(report["reading"]["context_dependence"])


if __name__ == "__main__":
    unittest.main()
