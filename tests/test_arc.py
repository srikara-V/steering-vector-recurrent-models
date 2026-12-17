"""The ARC sanity check (experiments/alignment_tax/arc.py) on a tiny random Huginn."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import arc  # noqa: E402
from common import prompt_batches, seed_for  # noqa: E402
from recurrent_steering.intervention import BoundaryIntervention as BI  # noqa: E402
from test_grid import tiny_model  # noqa: E402

CFG = dict(arc.CONFIG, depth=4, reference_alphas=[0.2, 0.6], persistent_alphas=[0.1], batch=3, parts=2)


class ArcTests(unittest.TestCase):
    def test_continuation_loglik_matches_full_forward(self):
        model = tiny_model()
        g = torch.Generator().manual_seed(3)
        seqs = [[1] + torch.randint(2, 30, (int(n),), generator=g).tolist() for n in torch.randint(3, 9, (7,), generator=g)]
        starts = [int(torch.randint(1, len(s), (1,), generator=g)) for s in seqs]
        v = torch.nn.functional.normalize(torch.randn(5, 16, generator=g), dim=1)
        directions = {"learned": v}
        values = np.concatenate([arc.score(model, seqs, starts, b, directions, 1.7, CFG, log=lambda s: None)
                                 for b in arc.parts(len(seqs), CFG)], axis=1)
        conds = arc.conditions(CFG)
        for i, c in enumerate(conds):
            control = {"none": None, "reference": BI.reference(4, v, c.alpha, scale=1.7),
                       "persistent": BI.persistent(4, v, c.alpha, scale=1.7)}[c.mode]
            for b, ids, last in prompt_batches(model, seqs, CFG["batch"]):
                torch.manual_seed(seed_for("arc", CFG["seed"], b))
                with torch.inference_mode():
                    lp = torch.log_softmax(model(ids, num_steps=4, boundary_intervention=control).logits.float(), -1)
                for j in range(ids.shape[0]):
                    k = b * CFG["batch"] + j
                    expected = sum(float(lp[j, t - 1, seqs[k][t]]) for t in range(starts[k], len(seqs[k])))
                    self.assertAlmostEqual(values[i, k], expected, places=4, msg=f"{c} sequence {k}")

    def test_accuracy(self):
        # two questions, three choices each; the correct choice is index 1, then index 0
        index = [dict(question=q, choice=k, bytes=b, correct=k == (1 - q))
                 for q in (0, 1) for k, b in zip(range(3), (2, 10, 3))]
        values = np.array([[-5, -4, -6, -1, -2, -3],          # acc: both right
                           [-1, -4, -6, -5, -2, -3]])         # acc: both wrong
        result = arc.accuracy(values, index, draws=50)
        self.assertEqual([r["accuracy"] for r in result["acc"]], [1.0, 0.0])
        self.assertEqual(result["acc"][1]["change"], -1.0)
        # per byte: question 0 scores -2.5, -0.4, -2 -> choice 1 (right)
        self.assertEqual(result["acc_norm"][1]["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
