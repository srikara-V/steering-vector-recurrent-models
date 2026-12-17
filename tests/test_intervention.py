import unittest
from unittest.mock import patch

import torch

from recurrent_steering._huginn.raven_config_minimal import RavenConfig
from recurrent_steering._huginn.raven_modeling_minimal import HuginnDynamicCache, RavenForCausalLM
from recurrent_steering.intervention import BoundaryIntervention as BI


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = RavenForCausalLM(RavenConfig(
            n_embd=16, n_heads=2, n_layers=3, n_layers_in_prelude=1,
            n_layers_in_recurrent_block=1, n_layers_in_coda=1, intermediate_size=32,
            vocab_size=32, block_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=31,
        )).eval()
        self.ids = torch.tensor([[1, 2, 3, 4], [1, 3, 5, 7]])
        self.direction = torch.eye(16)[0]

    @torch.inference_mode()
    def _changes(self, control, steps=4):
        """The change made at each boundary, {k: [batch, positions, width]}."""
        trace = {}
        control = BI(control.boundary, control.direction, control.magnitude, control.scale,
                     lambda k, before, after: trace.__setitem__(k, after - before))
        torch.manual_seed(84)
        with patch.object(self.model, "core_block_forward", wraps=self.model.core_block_forward) as core:
            self.model(self.ids, num_steps=steps, boundary_intervention=control)
        self.assertEqual(core.call_count, steps)
        self.assertEqual(sorted(trace), list(range(steps + 1)))
        return trace

    @torch.inference_mode()
    def test_zero_steering_is_a_no_op(self):
        torch.manual_seed(84)
        baseline = self.model(self.ids, num_steps=4).logits
        rng = torch.random.get_rng_state()
        torch.manual_seed(84)
        noop = self.model(self.ids, num_steps=4, boundary_intervention=BI(4)).logits
        torch.testing.assert_close(baseline, noop, atol=0, rtol=0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))

    def test_modes_add_at_every_position(self):
        cases = {
            "reference": (BI.reference(4, self.direction, 0.5), {4}),
            "one_shot": (BI.one_shot(4, 3, self.direction, 0.5), {1}),
            "persistent": (BI.persistent(4, self.direction, 0.5), {1, 2, 3, 4}),
        }
        for name, (control, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(control.boundaries, expected)
                for k, change in self._changes(control).items():
                    want = self.direction.expand(2, 4, -1) * (0.5 if k in expected else 0)
                    torch.testing.assert_close(change, want)

    def test_scale_multiplies_magnitude(self):
        changes = self._changes(BI.reference(4, self.direction, 0.5, scale=3.0))
        torch.testing.assert_close(changes[4], (1.5 * self.direction).expand(2, 4, -1))

    def test_per_boundary_directions(self):
        directions = torch.eye(16)[:5]
        changes = self._changes(BI.persistent(4, directions, 0.5))
        torch.testing.assert_close(changes[0], torch.zeros(2, 4, 16))
        for k in range(1, 5):
            torch.testing.assert_close(changes[k], directions[k].expand(2, 4, -1) * 0.5)
        unused_row_zero = torch.eye(16)[:5].clone()
        unused_row_zero[0] = 0
        BI.persistent(4, unused_row_zero, 1).validate(4, 16)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "row for each boundary"):
            BI.persistent(4, torch.eye(16)[:4], 1).validate(4, 16)
        with self.assertRaisesRegex(ValueError, "unit directions"):
            BI.persistent(4, 2 * torch.eye(16)[:5], 1).validate(4, 16)
        with self.assertRaisesRegex(ValueError, "before_end"):
            BI.one_shot(4, 5, self.direction, 1)
        with self.assertRaisesRegex(ValueError, "requires a direction"):
            BI(4, None, 1).validate(4, 16)
        with self.assertRaisesRegex(ValueError, "Injection boundary"):
            self.model(self.ids, num_steps=4, boundary_intervention=BI(5))

    @torch.inference_mode()
    def test_state_is_depth_independent(self):
        """s_t is the same whether the run has 3 or 6 iterations, so one extraction pass serves every depth."""
        states = {}
        for steps in (3, 6):
            seen = {}
            torch.manual_seed(84)
            self.model(self.ids, num_steps=steps,
                       boundary_intervention=BI(0, observe=lambda k, before, _: seen.__setitem__(k, before.clone())))
            states[steps] = seen
        for k in range(4):
            torch.testing.assert_close(states[3][k], states[6][k], atol=0, rtol=0)

    def test_cached_generation(self):
        ids = self.ids[:1, :3]
        kwargs = dict(max_new_tokens=3, min_new_tokens=3, num_steps=4, return_dict_in_generate=True)
        torch.manual_seed(84)
        baseline = self.model.generate(ids, past_key_values=HuginnDynamicCache(), **kwargs)
        rng = torch.random.get_rng_state()
        trace = []
        torch.manual_seed(84)
        observed = self.model.generate(
            ids, past_key_values=HuginnDynamicCache(),
            boundary_intervention=BI(2, self.direction, observe=lambda k, *_: trace.append(k)), **kwargs,
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        torch.testing.assert_close(baseline.sequences, observed.sequences)
        self.assertEqual(trace, list(range(5)) * 3)
        cache = observed.past_key_values
        self.assertIsInstance(cache, HuginnDynamicCache)
        self.assertEqual(cache.get_seq_length(), 5)
        for name in ("key_cache", "value_cache"):
            torch.testing.assert_close(getattr(cache, name), getattr(baseline.past_key_values, name), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
