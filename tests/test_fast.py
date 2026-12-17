import unittest

import torch

from recurrent_steering._huginn.raven_config_minimal import RavenConfig
from recurrent_steering._huginn.raven_modeling_minimal import RavenForCausalLM
from recurrent_steering.fast import decode, prefix, resume
from recurrent_steering.intervention import BoundaryIntervention as BI


class SplitForwardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = RavenForCausalLM(RavenConfig(
            n_embd=16, n_heads=2, n_layers=6, n_layers_in_prelude=2,
            n_layers_in_recurrent_block=2, n_layers_in_coda=2, intermediate_size=32,
            vocab_size=32, block_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=31,
        )).eval()
        self.ids = torch.tensor([[1, 5, 7, 9, 3], [1, 4, 4, 2, 8]])
        self.v = torch.nn.functional.normalize(torch.randn(7, 16), dim=1)  # per-boundary directions
        self.scale = torch.linspace(1, 2, 7)

    @torch.inference_mode()
    def full(self, steps, control):
        torch.manual_seed(11)
        return self.model(self.ids, num_steps=steps, boundary_intervention=control).logits

    def test_matches_full_forward(self):
        p = prefix(self.model, self.ids, 11, keep=(0, 2, 6))
        kw = dict(positions="all", boundary_scale=self.scale)
        cases = [
            (0, BI(0, positions="all")),                              # unsteered
            (6, BI.reference(6, self.v, 0.3, **kw)),
            (2, BI.one_shot(6, 4, self.v, 0.3, **kw)),
            (0, BI.persistent(6, self.v, 0.3, **kw)),
        ]
        for start, control in cases:
            with self.subTest(boundaries=sorted(control.boundaries)):
                expected = self.full(6, control)
                got = decode(self.model, resume(self.model, p, start, 6, control), p.freqs)
                torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def test_rejects_interventions_before_the_cache(self):
        p = prefix(self.model, self.ids, 11, keep=(4,))
        with self.assertRaisesRegex(ValueError, "precedes"):
            resume(self.model, p, 4, 6, BI.persistent(6, self.v, 0.3, positions="all"))
        with self.assertRaisesRegex(ValueError, "positions='all'"):
            resume(self.model, p, 4, 6, BI.reference(6, self.v, 0.3))


if __name__ == "__main__":
    unittest.main()
