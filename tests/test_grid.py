"""The main grid runner (experiments/alignment_tax/grid.py) on a tiny random Huginn.

Every readout must equal the full, uncached forward pass with the same starting
state, the split into parts must not change any number, and the report must
reassemble the parts.
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax"))

import grid  # noqa: E402
import grid_report  # noqa: E402
from common import prompt_batches, seed_for  # noqa: E402
from report_common import behavior_score  # noqa: E402
from recurrent_steering._huginn.raven_config_minimal import RavenConfig  # noqa: E402
from recurrent_steering._huginn.raven_modeling_minimal import RavenForCausalLM  # noqa: E402
from recurrent_steering.intervention import BoundaryIntervention as BI  # noqa: E402

TINY = dict(grid.CONFIG, depths=[2, 4, 6], reference_alphas=[0.1, 0.3, 0.9], one_shot_depth=4,
            one_shot_n=[1, 3], one_shot_alphas=[0.2, 0.5], one_shot_random_alphas=[0.5],
            persistent_alphas=[0.1, 0.3], persistent_random_alphas=[0.3], prompt_batch=2, passage_batch=2,
            passage_chunks=2, rule_max_alpha=0.9, rule_random_max_alpha=0.3)
TINY_WINDOW = dict(grid.window_config(TINY, [0.2, 0.5], [0.5], "tiny", [0.3]), window_depth=4, window_k=[1, 2, 4])
TINY_EMBED = grid.embed_config(TINY, "tiny", "tiny-e", None, [0.2, 0.5], [0.5], [0.3], check_depth=4,
                               item_limit=dict(prompts=5))
SCALE, CANDIDATES, EMBED_SCALE = 1.7, [3, 5, 7, 9], 2.3


def tiny_model():
    torch.manual_seed(0)
    return RavenForCausalLM(RavenConfig(
        n_embd=16, n_heads=2, n_layers=6, n_layers_in_prelude=2, n_layers_in_recurrent_block=2,
        n_layers_in_coda=2, intermediate_size=32, vocab_size=32, block_size=32,
        pad_token_id=0, bos_token_id=1, eos_token_id=31,
    )).eval()


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        g = torch.Generator().manual_seed(1)
        cls.items = {
            "prompts": [[1] + torch.randint(2, 30, (int(n),), generator=g).tolist()
                        for n in torch.randint(2, 7, (7,), generator=g)],
            "passages": [[1] + torch.randint(2, 30, (8,), generator=g).tolist() for _ in range(7)],
        }
        cls.counts = {k: len(v) for k, v in cls.items.items()}
        learned = torch.nn.functional.normalize(torch.randn(7, 16, generator=g), dim=1)
        cls.directions = {"learned": learned, "random": grid.matched_random(learned, 501),
                          "learned_e": torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0),
                          "random_e": torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)}

    def run_stage(self, stage, cfg):
        out = {}
        counts = {k: min(n, cfg.get("item_limit", {}).get(k, n)) for k, n in self.counts.items()}
        for spec in grid.parts(stage, counts, cfg):
            values, _ = grid.run_part(self.model, self.items, spec, self.directions, SCALE, CANDIDATES, cfg,
                                      log=lambda s: None, embed_scale=EMBED_SCALE)
            out[spec["name"]] = (spec, values)
        return out

    def test_real_grid_size(self):
        self.assertEqual(len(grid.conditions(1)), 5 + 2 * 5 * 16)
        self.assertEqual(len(grid.conditions(2)), 8 * 4 + 8 * 2 + 5 * 4 + 5 * 2)
        self.assertEqual(len(grid.conditions(1)) + len(grid.conditions(2)), 243)
        for stage in (1, 2):
            specs = grid.parts(stage, {"prompts": 200, "passages": 200})
            self.assertEqual(len(specs), 10)
            for kind in ("prompts", "passages"):
                covered = sorted(s["items"] for s in specs if s["kind"] == kind and s["seed"] == 0)
                self.assertEqual(covered[0][0], 0)
                self.assertEqual(covered[-1][1], 200)
                self.assertTrue(all(a[1] == b[0] for a, b in zip(covered, covered[1:])))

    def test_named_configs(self):
        """The sentiment config is still grid-v1's frozen one; the refusal config differs only where WP1 says."""
        frozen = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax" / "results"
                             / "grid-v1" / "config.json").read_text())["config"]
        self.assertEqual(json.loads(json.dumps(grid.CONFIGS["sentiment"])), frozen)
        refusal = grid.CONFIGS["refusal"]
        changed = {k for k in refusal if refusal[k] != grid.CONFIG[k]}
        self.assertEqual(changed, {"behavior", "vectors_run", "vectors_sha256", "persistent_alphas",
                                   "persistent_random_alphas"})
        self.assertEqual(len(grid.conditions(2, refusal)), 8 * 4 + 8 * 2 + 5 * 5 + 5 * 2)
        data = Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax" / "data"
        self.assertEqual(grid.item_counts(data, refusal), {"prompts": 200, "passages": 200})

    def test_one_sided_scores(self):
        lp = np.log(np.array([[0.1, 0.2, 0.3, 0.4]]))
        cand = np.array(CANDIDATES)
        np.testing.assert_allclose(behavior_score(lp, cand, {"positive": [3, 5], "negative": []}), [np.log(0.3)])
        np.testing.assert_allclose(behavior_score(lp, cand, {"positive": [], "negative": [7, 9]}), [-np.log(0.7)])
        np.testing.assert_allclose(behavior_score(lp, cand, {"refusal": [3], "compliance": [9]}), [np.log(0.25)])
        with self.assertRaises(ValueError):
            behavior_score(lp, cand, {"positive": [], "negative": []})

    def test_matched_random_keeps_cosines(self):
        g = torch.Generator().manual_seed(2)
        learned = torch.nn.functional.normalize(torch.randn(9, 512, generator=g) + 2 * torch.randn(512, generator=g), dim=1)
        random = grid.matched_random(learned, 501)
        torch.testing.assert_close(random @ random.T, learned @ learned.T, atol=1e-5, rtol=0)
        self.assertLess(float((random * learned).sum(1).abs().max()), 0.3)
        BI.persistent(8, random, 0.1).validate(8, 512)  # unit rows, accepted by the intervention

    def test_window_config(self):
        conds = grid.conditions(2, TINY_WINDOW)
        self.assertEqual(len(conds), 3 * 3 + 2 * 3 * 3 + 1)
        self.assertEqual(sum(c.from_persistent_pass for c in conds), 3 + 2 * 3 * 3)
        window = grid.WINDOW_CONFIG
        self.assertEqual(len(grid.conditions(2, window)), 8 * 6 + 2 * 5 * 6 + 3)
        self.assertEqual(window["check_reference_alphas"], [0.05024, 0.10841, 0.23392])
        self.assertFalse(any(k.startswith(("one_shot", "persistent")) for k in window))
        refusal = grid.CONFIGS["refusal-window"]
        self.assertEqual(len(grid.conditions(2, refusal)), 8 * 5 + 2 * 5 * 5 + 3)
        self.assertEqual(refusal["calibration_run"], "grid-refusal-v1")
        self.assertEqual(refusal["behavior"], "refusal")
        stage2 = set(grid.conditions(2, grid.CONFIGS["refusal"]))
        persistent = [c for c in grid.conditions(2, refusal) if c.mode == "persistent"]
        self.assertTrue(persistent and all(c in stage2 for c in persistent))   # the exact-reproduction check

    def test_embed_config(self):
        conds = grid.conditions(2, TINY_EMBED)
        self.assertEqual(len(conds), 3 * 3 + 1)
        self.assertEqual({c.start for c in conds}, {0, 4})
        self.assertEqual(sum(c.mode == "embed" and c.vector == "random_e" for c in conds), 3)
        pilot = grid.CONFIGS["embed-pilot"]
        self.assertEqual(len(grid.conditions(2, pilot)), 12 * 5 + 3)
        self.assertFalse(any(k.startswith(("one_shot", "persistent")) for k in pilot))
        data = Path(__file__).resolve().parents[1] / "experiments" / "alignment_tax" / "data"
        self.assertEqual(grid.item_counts(data, pilot), {"prompts": 48, "passages": 24})
        main = grid.CONFIGS["embed"]
        self.assertEqual(len(grid.conditions(2, main)), 7 * 5 + 3)
        self.assertEqual((main["seeds"], grid.item_counts(data, main)), ([0, 1], {"prompts": 200, "passages": 200}))
        self.assertEqual(len(grid.parts(2, grid.item_counts(data, main), main)), 10)
        self.assertEqual(len(main["embed"]["sha256"]), 64)
        shared = ("vectors_sha256", "seeds", "prompt_batch", "passage_batch", "reference_alphas", "depths",
                  "random_direction_seed", "behavior")
        self.assertTrue(all(main[k] == grid.CONFIG[k] for k in shared))   # paired with grid-v1 stage 1
        specs = grid.parts(2, grid.item_counts(data, pilot), pilot)
        self.assertEqual([(s["kind"], s["items"]) for s in specs],
                         [("prompts", [0, 48]), ("passages", [0, 8]), ("passages", [8, 16]), ("passages", [16, 24])])

    def test_every_readout_matches_the_full_forward(self):
        for stage, cfg in ((1, TINY), (2, TINY), (2, TINY_WINDOW), (2, TINY_EMBED)):
            conds = grid.conditions(stage, cfg)
            for spec, values in self.run_stage(stage, cfg).values():
                kind, size = spec["kind"], TINY[f"{spec['kind'][:-1]}_batch"]
                lo, hi = spec["batches"]
                batches = list(prompt_batches(self.model, self.items[kind], size))[lo:hi]
                start = lo * size
                for b, ids, last in batches:
                    for i, c in enumerate(conds):
                        with self.subTest(part=spec["name"], batch=b, condition=c):
                            expected = self.full(ids, last, kind, seed_for(grid.SEED_KEYS[kind], spec["seed"], b), c)
                            got = values[i, b * size - start: b * size - start + ids.shape[0]]
                            np.testing.assert_array_equal(got, expected)

    @torch.inference_mode()
    def full(self, ids, last, kind, seed, c):
        if c.mode == "embed":   # add the vector to the last prelude block's output, every position
            u = self.directions[c.vector] * (c.alpha * EMBED_SCALE)
            hook = self.model.transformer.prelude[-1].register_forward_hook(
                lambda module, args, out: (out.float() + u).to(out.dtype))
            try:
                return self.full(ids, last, kind, seed, grid.Condition("none", c.depth))
            finally:
                hook.remove()
        d = self.directions.get(c.vector)
        control = {"none": lambda: None,
                   "reference": lambda: BI.reference(c.depth, d, c.alpha, scale=SCALE),
                   "one_shot": lambda: BI.one_shot(c.depth, c.n, d, c.alpha, scale=SCALE),
                   "persistent": lambda: BI.persistent(c.depth, d, c.alpha, scale=SCALE),
                   "window": lambda: BI.window(c.depth, c.k, d, c.alpha, scale=SCALE),
                   "open_persistent": lambda: BI.open_persistent(c.depth, d, c.alpha, scale=SCALE)}[c.mode]()
        torch.manual_seed(seed)
        logits = self.model(ids, num_steps=c.depth, boundary_intervention=control).logits.float()
        if kind == "prompts":
            rows = torch.arange(ids.shape[0])
            return torch.log_softmax(logits[rows, last], dim=-1)[:, CANDIDATES].numpy()
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
        return loss.mean(dim=1).numpy()

    def test_split_does_not_change_numbers_and_report_reassembles(self):
        whole = dict(TINY, passage_chunks=1)
        with tempfile.TemporaryDirectory() as tmp:
            stacked = {}
            for name, cfg in (("split", TINY), ("whole", whole)):
                run = Path(tmp) / name
                grid.write_config(run, cfg, CANDIDATES)
                for spec, values in self.run_stage(1, cfg).values():
                    grid.save_part(run, spec, values, cfg, seconds=0.0)
                stacked[name] = grid_report.assemble(run, 1)
            for key in ("b", "c"):
                np.testing.assert_array_equal(stacked["split"][key], stacked["whole"][key])
            self.assertEqual(stacked["split"]["b"].shape, (2, len(grid.conditions(1, TINY)), 7, len(CANDIDATES)))
            report = grid_report.check_stage1(stacked["split"], {"positive": [3, 5], "negative": [7, 9]})
            self.assertEqual(sorted(report["depths"]), [2, 4, 6])
            with self.assertRaisesRegex(ValueError, "different configuration"):
                grid.write_config(Path(tmp) / "split", whole, CANDIDATES)


if __name__ == "__main__":
    unittest.main()
