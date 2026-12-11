"""Baseline generation and matched intervention checks on official weights."""

import json
from pathlib import Path

import torch

from .intervention import BoundaryIntervention
from .model import encode, forward, generate, metadata


def smoke(model, tokenizer, output: Path, max_tokens: int):
    prompt = "The capital of France is"
    ids = encode(model, tokenizer, prompt)
    direction = torch.zeros(model.config.n_embd)
    direction[0] = 1
    results = []
    for steps in (4, 16, 32):
        tokens = generate(model, tokenizer, ids, steps, 42, max_tokens)
        result = dict(steps=steps, tokens=tokens.tolist(), continuation=tokenizer.decode(tokens))
        print(json.dumps(result), flush=True)
        results.append(result)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"model": metadata(model), "seed": 42, "prompt": prompt, "runs": results}, indent=2) + "\n")
    baseline = forward(model, ids, 4, 42)
    for j in (0, 2, 4):
        observed = []
        noop = forward(model, ids, 4, 42, BoundaryIntervention(j, direction))
        torch.testing.assert_close(baseline, noop, atol=0, rtol=0)
        steered = generate(
            model, tokenizer, ids, 4, 42, max_tokens,
            BoundaryIntervention(j, direction, 2, lambda k, pre, post: observed.append((k, pre, post))),
        )
        assert [k for k, *_ in observed] == list(range(5)) * len(steered)
        for k, pre, post in observed:
            expected = 2 * direction[None] if k == j else torch.zeros_like(direction[None])
            torch.testing.assert_close(post.float().cpu() - pre.float().cpu(), expected, atol=0.02, rtol=0.02)
    summary = json.loads(output.read_text())
    summary["checks"] = {"boundary_conditions": [0, 2, 4], "zero_strength_logit_tolerance": 0, "cached_injection_checks": "passed"}
    output.write_text(json.dumps(summary, indent=2) + "\n")
