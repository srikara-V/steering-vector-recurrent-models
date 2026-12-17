"""Follow-up WP3a state diagnostics (experiments/alignment_tax/diagnostics.py) on the tiny model."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagnostics as dg  # noqa: E402
from recurrent_steering.fast import prefix, resume  # noqa: E402
from recurrent_steering.intervention import BoundaryIntervention as BI  # noqa: E402

TINY = dict(dg.CONFIG, depth=4, reference_alphas=[0.2], one_shot_n=[1, 3], one_shot_alphas=[0.5],
            persistent_alphas=[0.2], sum_alpha=0.2, meandelta_alpha=0.2)
SCALE = 1.7


class StatisticsTests(unittest.TestCase):
    def test_split_and_rows(self):
        v, r = torch.eye(6)[0], torch.eye(6)[1]
        delta = torch.zeros(2, 3, 6)
        delta[..., 0], delta[..., 2] = 3.0, 4.0           # along v: 3, rest: 4, norm 5
        mask = torch.tensor([[True, True, False], [True, True, True]])
        delta[0, 2] = 100.0                                # masked out
        rows = dg.row_stats(delta, mask, torch.tensor([1, 2]), v, r, scale=5.0)
        np.testing.assert_allclose(rows["mean"].numpy(), [[1, 0.6, 0.8, 0, 1]] * 2, atol=1e-6)
        self.assertEqual(rows["count"], 5.0)
        np.testing.assert_allclose(rows["sum_delta"].numpy(), [15, 0, 20, 0, 0, 0])

    def test_orthogonal_kicks_add_as_root_sum_of_squares(self):
        v = torch.eye(8)[0]
        kicks = torch.zeros(3, 1, 2, 8)
        for n in range(3):
            kicks[n, ..., 0] = 0.5 ** n                    # along v: halving
            kicks[n, ..., n + 1] = 1.0                     # orthogonal parts at right angles
        persistent = kicks.sum(0)
        out = dg.sum_stats(kicks, persistent, torch.ones(1, 2, dtype=torch.bool), v, scale=1.0)
        cos = out["cos_matrix_sum"].numpy() / out["count"]
        np.testing.assert_allclose(cos, np.eye(3), atol=1e-6)
        item = dict(zip(dg.SUM_STATS, out["per_item"][0].tolist()))
        self.assertAlmostEqual(item["cos_sum"], 1.0, places=6)
        self.assertAlmostEqual(item["norm_ratio_sum"], 1.0, places=6)
        self.assertAlmostEqual(item["along_sum"], 1.75, places=6)
        self.assertAlmostEqual(item["orth_sum"], np.sqrt(3), places=6)
        self.assertAlmostEqual(item["orth_rss"], np.sqrt(3), places=6)


class TinyModelTests(unittest.TestCase):
    def test_diagnose_batch(self):
        import test_grid as tg

        model = tg.tiny_model()
        g = torch.Generator().manual_seed(3)
        learned = torch.nn.functional.normalize(torch.randn(7, 16, generator=g), dim=1)
        directions = {"learned": learned, "random": torch.nn.functional.normalize(torch.randn(7, 16, generator=g), dim=1)}
        ids = torch.tensor([[1, 5, 7, 9, 3], [1, 4, 4, 2, 0]])
        last = torch.tensor([4, 3])
        mask = torch.arange(5)[None] <= last[:, None]
        out = dg.diagnose_batch(model, ids, mask, last, 7, TINY, directions, SCALE)
        conds = dg.conditions(TINY)
        self.assertEqual(len(out["rows"]), len(conds))
        ref = dict(zip(dg.STATS, out["rows"][0]["mean"][0].tolist()))
        self.assertAlmostEqual(ref["along_v"], 0.2, places=5)       # the reference δ is α·scale·v̂_r
        self.assertAlmostEqual(ref["orth_v"], 0.0, places=3)
        # the n = 0 kick is the reference at sum_alpha
        torch.testing.assert_close(out["kick_rows"][0]["mean"], out["rows"][0]["mean"])
        # the persistent δ matches a direct computation
        p = prefix(model, ids, 7, keep=(1, 4))
        direct = resume(model, p, 1, 4, BI.persistent(4, learned, 0.2, scale=SCALE)) - p.states[4]
        i = next(k for k, c in enumerate(conds) if c["mode"] == "persistent" and c["vector"] == "learned")
        expected = dg.row_stats(direct, mask, last, learned[4], directions["random"][4], SCALE)
        torch.testing.assert_close(out["rows"][i]["mean"], expected["mean"])
        self.assertEqual(out["sum"]["cos_matrix_sum"].shape, (4, 4))
        self.assertEqual(len(dg.parts()), 6)


class ReportTests(unittest.TestCase):
    def test_assembly_and_readouts(self):
        import json
        import tempfile
        import diagnostics_report as dr

        conds = dg.conditions(TINY)
        C, W, N = len(conds), 6, 4
        rng = np.random.default_rng(0)

        def part(items, along_last, along_mean):
            mean = rng.random((C, items, 5))
            last = rng.random((C, items, 5))
            mean[:, :, 1], last[:, :, 1] = along_mean, along_last
            arrays = dict(rows_mean=mean, rows_last=last, rows_sum_delta=np.ones((C, W)), rows_sum_delta_last=np.ones((C, W)),
                          rows_count=np.full(C, 10.0), rows_count_last=np.full(C, float(items)),
                          kicks_mean=rng.random((N, items, 5)), kicks_last=rng.random((N, items, 5)),
                          kicks_sum_delta=np.ones((N, W)), kicks_sum_delta_last=np.ones((N, W)),
                          kicks_count=np.full(N, 10.0), kicks_count_last=np.full(N, float(items)),
                          sum_per_item=rng.random((items, 7)), sum_cos_matrix=np.eye(N) * 10, sum_count=np.array(10.0))
            return arrays

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "config.json").write_text(json.dumps(dict(config=TINY, conditions=conds)))
            np.savez(run / "prompts.npz", **part(5, along_last=0.4, along_mean=0.0))
            np.savez(run / "passages-0.npz", **part(3, along_last=0.0, along_mean=0.2))
            np.savez(run / "passages-1.npz", **part(2, along_last=0.0, along_mean=0.2))
            d = dr.assemble(run)
            self.assertEqual(d["passages"]["rows_mean"].shape, (C, 5, 5))
            self.assertEqual(d["passages"]["sum_per_item"].shape, (5, 7))
            np.testing.assert_array_equal(d["passages"]["rows_sum_delta"], 2 * np.ones((C, W)))
            ctx = dr.context(d, draws=50)
            for v in ctx.values():
                self.assertAlmostEqual(v["ratio"], 2.0)
                self.assertAlmostEqual(v["low"], 2.0)
            adds = dr.adds(d)
            self.assertAlmostEqual(adds["passages"]["mean_offdiagonal_cosine"], 0.0)
            report = dict(where=dr.where(d), adds=adds, context=ctx)
            dr.figure(run, report)
            self.assertTrue((run / "fig_diagnostics.png").exists())


if __name__ == "__main__":
    unittest.main()
