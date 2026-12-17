import unittest
from unittest.mock import patch

import torch

from recurrent_steering._huginn.raven_config_minimal import RavenConfig
from recurrent_steering._huginn.raven_modeling_minimal import HuginnDynamicCache, RavenForCausalLM
from recurrent_steering.intervention import BoundaryIntervention, last_positions


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = RavenForCausalLM(RavenConfig(
            n_embd=16, n_heads=2, n_layers=3, n_layers_in_prelude=1,
            n_layers_in_recurrent_block=1, n_layers_in_coda=1, intermediate_size=32,
            vocab_size=32, block_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=31,
        )).eval()
        self.ids = torch.tensor([[1, 2, 3, 0], [1, 3, 0, 0]])
        self.direction = torch.eye(16)[0]

    @torch.inference_mode()
    def test_all_boundaries_and_zero_steering(self):
        torch.manual_seed(84)
        baseline = self.model(self.ids, num_steps=4).logits
        baseline_rng = torch.random.get_rng_state()
        torch.manual_seed(84)
        noop = self.model(self.ids, num_steps=4, boundary_intervention=BoundaryIntervention(4)).logits
        torch.testing.assert_close(baseline, noop, atol=0, rtol=0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        for boundary in (0, 2, 4):
            trace = []
            control = BoundaryIntervention(
                boundary, self.direction, 0.25,
                lambda k, pre, post: trace.append((k, post - pre)),
            )
            torch.manual_seed(84)
            with patch.object(self.model, "core_block_forward", wraps=self.model.core_block_forward) as core:
                self.model(self.ids, num_steps=4, boundary_intervention=control)
            self.assertEqual(core.call_count, 4)
            self.assertEqual([k for k, _ in trace], list(range(5)))
            for k, change in trace:
                expected = self.direction.expand(2, -1) * (0.25 if k == boundary else 0)
                torch.testing.assert_close(change, expected)

    @torch.inference_mode()
    def _trace(self, control, steps=4):
        trace = []
        control = BoundaryIntervention(control.boundary, control.direction, control.magnitude,
                                       lambda k, pre, post: trace.append((k, post - pre)))
        torch.manual_seed(84)
        self.model(self.ids, num_steps=steps, boundary_intervention=control)
        self.assertEqual([k for k, _ in trace], list(range(steps + 1)))
        return dict(trace)

    def test_modes(self):
        cases = {
            "reference": (BoundaryIntervention.reference(4, self.direction, 0.5), {4}),
            "one_shot": (BoundaryIntervention.one_shot(4, 3, self.direction, 0.5), {1}),
            "persistent": (BoundaryIntervention.persistent(4, self.direction, 0.5), {1, 2, 3, 4}),
        }
        for name, (control, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(control.boundaries, expected)
                for k, change in self._trace(control).items():
                    torch.testing.assert_close(change, self.direction.expand(2, -1) * (0.5 if k in expected else 0))

    def test_per_boundary_directions(self):
        directions = torch.eye(16)[:5]
        changes = self._trace(BoundaryIntervention.persistent(4, directions, 0.5))
        torch.testing.assert_close(changes[0], torch.zeros(2, 16))
        for k in range(1, 5):
            torch.testing.assert_close(changes[k], directions[k].expand(2, -1) * 0.5)
        # Unused row 0 may be anything; a too-short or non-unit matrix is rejected.
        ok = torch.eye(16)[:5].clone()
        ok[0] = 0
        BoundaryIntervention.persistent(4, ok, 1).validate(4, 16)
        with self.assertRaisesRegex(ValueError, "row for each boundary"):
            BoundaryIntervention.persistent(4, torch.eye(16)[:4], 1).validate(4, 16)
        with self.assertRaisesRegex(ValueError, "unit directions"):
            BoundaryIntervention.persistent(4, 2 * torch.eye(16)[:5], 1).validate(4, 16)
        with self.assertRaisesRegex(ValueError, "before_end"):
            BoundaryIntervention.one_shot(4, 5, self.direction, 1)

    @torch.inference_mode()
    def test_all_positions_and_boundary_scale(self):
        scale = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
        trace = {}
        control = BoundaryIntervention.persistent(
            4, self.direction, 0.5, lambda k, pre, post: trace.__setitem__(k, post - pre),
            positions="all", boundary_scale=scale,
        )
        torch.manual_seed(84)
        self.model(self.ids, num_steps=4, boundary_intervention=control)
        self.assertEqual(trace[0].shape, (2, 4, 16))
        torch.testing.assert_close(trace[0], torch.zeros(2, 4, 16))
        for k in range(1, 5):
            torch.testing.assert_close(trace[k], (0.5 * k * self.direction).expand(2, 4, -1))
        with self.assertRaisesRegex(ValueError, "boundary_scale"):
            BoundaryIntervention.persistent(4, self.direction, 1, boundary_scale=scale[:4]).validate(4, 16)
        with self.assertRaisesRegex(ValueError, "positions"):
            BoundaryIntervention(1, self.direction, 1, positions="first").validate(4, 16)

    @torch.inference_mode()
    def test_state_is_depth_independent(self):
        """s_t is the same whether the run has 3 or 6 iterations (proposal open item 3)."""
        states = {}
        for steps in (3, 6):
            seen = {}
            control = BoundaryIntervention(0, observe=lambda k, pre, post: seen.__setitem__(k, pre.clone()),
                                           positions="all")
            torch.manual_seed(84)
            self.model(self.ids, num_steps=steps, boundary_intervention=control)
            states[steps] = seen
        for k in range(4):
            torch.testing.assert_close(states[3][k], states[6][k], atol=0, rtol=0)

    def test_padding_and_validation(self):
        positions = last_positions(self.ids, 0)
        torch.testing.assert_close(positions, torch.tensor([2, 1]))
        state = torch.zeros(2, 4, 16)
        changed = BoundaryIntervention(0, self.direction, 1).apply(0, state, positions)
        expected = state.clone()
        expected[0, 2, 0] = expected[1, 1, 0] = 1
        torch.testing.assert_close(expected, changed)
        with self.assertRaisesRegex(ValueError, "Injection boundary"):
            self.model(self.ids, num_steps=4, boundary_intervention=BoundaryIntervention(5))

    def test_cached_generation(self):
        ids = self.ids[:1, :3]
        kwargs = dict(max_new_tokens=3, min_new_tokens=3, num_steps=4, return_dict_in_generate=True)
        torch.manual_seed(84)
        baseline = self.model.generate(ids, past_key_values=HuginnDynamicCache(), **kwargs)
        baseline_rng = torch.random.get_rng_state()
        trace = []
        torch.manual_seed(84)
        observed = self.model.generate(
            ids, past_key_values=HuginnDynamicCache(),
            boundary_intervention=BoundaryIntervention(2, self.direction, observe=lambda k, *_: trace.append(k)),
            **kwargs,
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), baseline_rng))
        torch.testing.assert_close(baseline.sequences, observed.sequences)
        self.assertEqual(trace, list(range(5)) * 3)
        cache = observed.past_key_values
        self.assertIsInstance(cache, HuginnDynamicCache)
        self.assertEqual(cache.get_seq_length(), 5)
        self.assertEqual(set(cache.key_cache), {-1, 0, 1, 2, 3, 4})
        self.assertIsNot(cache, baseline.past_key_values)
        for name in ("key_cache", "value_cache"):
            torch.testing.assert_close(
                getattr(cache, name), getattr(baseline.past_key_values, name), atol=0, rtol=0
            )

    @torch.inference_mode()
    def test_cached_current_token_can_equal_pad_id(self):
        cache = HuginnDynamicCache()
        ids = self.ids[:1, :3]
        self.model(ids, num_steps=1, use_cache=True, past_key_values=cache)
        trace = []
        self.model(
            torch.zeros(1, 1, dtype=torch.long), num_steps=1, use_cache=True, past_key_values=cache,
            cache_position=torch.tensor([3]),
            boundary_intervention=BoundaryIntervention(1, self.direction, 1,
                                                       lambda k, pre, post: trace.append((k, post - pre))),
        )
        torch.testing.assert_close(trace[1][1], self.direction[None])


if __name__ == "__main__":
    unittest.main()
