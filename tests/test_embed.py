"""Follow-up WP4 extraction helpers (experiments/alignment_tax/embed.py) on a tiny random Huginn."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embed  # noqa: E402
from test_grid import tiny_model  # noqa: E402


class EmbedTests(unittest.TestCase):
    def test_caa_is_a_difference_of_means(self):
        states = torch.tensor([[1.0, 0.0], [3.0, 2.0], [0.0, 1.0], [0.0, 3.0]])
        pos = torch.tensor([True, True, False, False])
        torch.testing.assert_close(embed.caa(states, pos), torch.tensor([2.0, -1.0]))

    def test_adapter_comparison(self):
        """A push u on e and v on the state reach the core as W_e u and W_s v (adapter on [s, e])."""
        model = tiny_model()
        g = torch.Generator().manual_seed(3)
        u = torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)
        v = torch.nn.functional.normalize(torch.randn(3, 16, generator=g), dim=1)
        out = embed.adapter_comparison(model, u, v)
        w = model.transformer.adapter.weight.float()
        s, e = torch.zeros(16), torch.zeros(16)
        direct_e = model.transformer.adapter(torch.cat([s, u])[None]).float()[0] - model.transformer.adapter(
            torch.cat([s, e])[None]).float()[0]
        self.assertAlmostEqual(out["gain_we_u"], float(direct_e.norm()), places=3)
        direct_s = model.transformer.adapter(torch.cat([v[1], e])[None]).float()[0] - model.transformer.adapter(
            torch.cat([s, e])[None]).float()[0]
        self.assertAlmostEqual(out["gain_ws_v"][1], float(direct_s.norm()), places=3)
        self.assertAlmostEqual(out["cosine_we_u_with_ws_v"][1],
                               float(torch.nn.functional.cosine_similarity(direct_e, direct_s, dim=0)), places=3)
        self.assertEqual(len(out["cosine_u_with_v"]), 3)
        self.assertEqual(w.shape, (16, 32))


if __name__ == "__main__":
    unittest.main()
