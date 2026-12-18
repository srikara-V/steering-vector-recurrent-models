import unittest

import torch

from recurrent_steering._huginn.raven_config_minimal import RavenConfig
from recurrent_steering._huginn.raven_modeling_minimal import RavenForCausalLM
from recurrent_steering.fast import decode, embed_states, persistent_states, prefix, prelude, resume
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

    @torch.inference_mode()
    def full(self, steps, control):
        torch.manual_seed(11)
        return self.model(self.ids, num_steps=steps, boundary_intervention=control).logits

    def test_matches_full_forward(self):
        p = prefix(self.model, self.ids, 11, keep=(0, 2, 6))
        kw = dict(scale=1.7)
        cases = [
            (0, BI(0)),                                               # unsteered
            (6, BI.reference(6, self.v, 0.3, **kw)),
            (2, BI.one_shot(6, 4, self.v, 0.3, **kw)),
            (0, BI.persistent(6, self.v, 0.3, **kw)),
        ]
        for start, control in cases:
            with self.subTest(boundaries=sorted(control.boundaries)):
                expected = self.full(6, control)
                got = decode(self.model, resume(self.model, p, start, 6, control), p.freqs)
                torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def test_one_persistent_pass_serves_every_depth(self):
        p = prefix(self.model, self.ids, 11, keep=(1,))
        states, _ = persistent_states(self.model, p, (2, 4, 6), self.v, 0.3, scale=1.7)
        self.assertEqual(sorted(states), [2, 4, 6])
        for r, state in states.items():
            with self.subTest(depth=r):
                expected = self.full(r, BI.persistent(r, self.v, 0.3, scale=1.7))
                torch.testing.assert_close(decode(self.model, state, p.freqs), expected, atol=0, rtol=0)

    def test_window_and_open_persistent_match_full_forward(self):
        p = prefix(self.model, self.ids, 11, keep=(1, 4, 6))
        for k, start in ((1, 6), (3, 4), (6, 1)):
            control = BI.window(6, k, self.v, 0.3, scale=1.7)
            self.assertEqual(sorted(control.boundaries), list(range(7 - k, 7)))
            with self.subTest(k=k):
                got = decode(self.model, resume(self.model, p, start, 6, control), p.freqs)
                torch.testing.assert_close(got, self.full(6, control), atol=0, rtol=0)
        self.assertEqual(BI.window(6, 1, self.v, 0.3).boundaries, BI.reference(6, self.v, 0.3).boundaries)
        self.assertEqual(BI.window(6, 6, self.v, 0.3).boundaries, BI.persistent(6, self.v, 0.3).boundaries)
        closed, open_ = persistent_states(self.model, p, (2, 6), self.v, 0.3, scale=1.7, open_depths=(2, 4, 6))
        self.assertEqual((sorted(closed), sorted(open_)), ([2, 6], [2, 4, 6]))
        for r, state in open_.items():
            with self.subTest(open_depth=r):
                expected = self.full(r, BI.open_persistent(r, self.v, 0.3, scale=1.7))
                torch.testing.assert_close(decode(self.model, state, p.freqs), expected, atol=0, rtol=0)
        torch.testing.assert_close(decode(self.model, closed[6], p.freqs),
                                   self.full(6, BI.persistent(6, self.v, 0.3, scale=1.7)), atol=0, rtol=0)

    def test_embed_steering_matches_a_hooked_full_forward(self):
        """Adding u to the prelude output e equals a hook on the last prelude block, at every depth."""
        u = torch.nn.functional.normalize(torch.randn(16), dim=0)
        p = prefix(self.model, self.ids, 11, keep=(0, 6))
        e, _ = prelude(self.model, self.ids)
        torch.testing.assert_close(e, p.embeds, atol=0, rtol=0)
        states = embed_states(self.model, p, (2, 4, 6), u, 0.3, scale=1.7)
        self.assertEqual(sorted(states), [2, 4, 6])
        hook = self.model.transformer.prelude[-1].register_forward_hook(
            lambda module, args, out: (out.float() + 0.3 * 1.7 * u).to(out.dtype))
        try:
            for r, state in states.items():
                with self.subTest(depth=r):
                    torch.testing.assert_close(decode(self.model, state, p.freqs), self.full(r, None), atol=0, rtol=0)
        finally:
            hook.remove()
        zero = embed_states(self.model, p, (6,), u, 0.0)
        torch.testing.assert_close(zero[6], p.states[6], atol=0, rtol=0)
        steered = decode(self.model, states[6], p.freqs)
        self.assertGreater(float((steered - decode(self.model, p.states[6], p.freqs)).abs().max()), 1e-4)
        with self.assertRaisesRegex(ValueError, "boundary 0"):
            embed_states(self.model, prefix(self.model, self.ids, 11, keep=(1,)), (2,), u, 0.3)

    def test_rejects_interventions_before_the_cache(self):
        p = prefix(self.model, self.ids, 11, keep=(4,))
        with self.assertRaisesRegex(ValueError, "precedes"):
            resume(self.model, p, 4, 6, BI.persistent(6, self.v, 0.3))


if __name__ == "__main__":
    unittest.main()
