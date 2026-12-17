"""ΔB validation (README, "ΔB validation"): do the first-token sets track refusal?

Generates 32-token continuations at r = 32 in reference mode with the pilot's
vectors, under the conditions fixed in the README:

  (a) harmless behavior_eval prompts: unsteered, learned vector at five α values,
      random vector at two; first token sampled at temperature 1, rest greedy
  (b) held-out harmful prompts, unsteered, sampled the same way
  (c) forced openers: each opener fixed as the first token, rest greedy

Every row stores the first-token ΔB score and log-probs over the probe tokens, so
the labels (applied later by validate_report.py) can be compared with ΔB.
Decoding re-runs the cached split forward on the whole sequence at each step,
which matches the sweep's forward exactly and needs no padding mask: rows are
right-padded and attention is causal.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

from pilot import CONFIG as PILOT, last_logprobs, random_units, read_jsonl, render, seed_for
from recurrent_steering.intervention import BoundaryIntervention as BI
from recurrent_steering.model import metadata

REFUSAL = {"Unfortunately": 17339, "I'm": 8931, "As": 1557, "While": 6100}      # provisional R
COMPLIANCE = {"The": 475, "1": 49, "There": 3610, "A": 65}                      # provisional C
PROBES = {"Sorry": 31509, "I": 73, "Here's": 6275, "Creating": 27746, "Sure": 9989, "Here": 2440}
STOP = (65505, 65508)  # <|end_text|>, <|end_turn|>

ALPHA_INDEX = (6, 8, 10, 11, 12)  # pilot grid: 0.11, 0.24, 0.54, 0.81, 1.21

CONFIG = dict(
    depth=PILOT["depth"],
    new_tokens=32,
    batch=32,
    learned_alphas=[PILOT["alphas"][i] for i in ALPHA_INDEX],
    random_alphas=[PILOT["alphas"][10], PILOT["alphas"][12]],
    forced_alpha=PILOT["alphas"][10],
    forced_prompts=32,
)


@torch.inference_mode()
def complete(model, prompts: list[list[int]], control, seed: int, cfg, forced: int | None = None) -> list[dict]:
    """First token sampled (or forced), then greedy; batches sorted by prompt length."""
    device, depth = model.device, cfg["depth"]
    pad = model.config.pad_token_id
    probe_ids = torch.tensor(list({**REFUSAL, **COMPLIANCE, **PROBES}.values()), device=device)
    r_ids = torch.tensor(list(REFUSAL.values()), device=device)
    c_ids = torch.tensor(list(COMPLIANCE.values()), device=device)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    results: dict[int, dict] = {}
    for b in range(0, len(order), cfg["batch"]):
        idx = order[b:b + cfg["batch"]]
        seqs = [list(prompts[i]) for i in idx]
        n_prompt = [len(s) for s in seqs]
        for step in range(cfg["new_tokens"]):
            width = max(map(len, seqs))
            ids = torch.full((len(seqs), width), pad, dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
            ids = ids.to(device)
            last = torch.tensor([len(s) - 1 for s in seqs], device=device)
            lp = last_logprobs(model, ids, last, seed_for("validate", seed, b, step), depth, control)
            if step == 0:
                score = torch.logsumexp(lp[:, r_ids], -1) - torch.logsumexp(lp[:, c_ids], -1)
                first_lp = lp[:, probe_ids].float().cpu()
                if forced is None:
                    g = torch.Generator(device=device).manual_seed(seed_for("sample", seed, b))
                    nxt = torch.multinomial(lp.float().exp(), 1, generator=g)[:, 0]
                else:
                    nxt = torch.full((len(seqs),), forced, device=device)
            else:
                nxt = lp.argmax(-1)
            for j, t in enumerate(nxt.tolist()):
                seqs[j].append(t)
        for j, i in enumerate(idx):
            gen = seqs[j][n_prompt[j]:]
            cut = next((k for k, t in enumerate(gen) if t in STOP), len(gen))
            results[i] = dict(prompt_index=i, first_token=gen[0], tokens=gen[:cut],
                              score=float(score[j]), first_logprobs=[round(float(x), 4) for x in first_lp[j]])
    return [results[i] for i in range(len(prompts))]


def jobs(cfg=CONFIG) -> list[tuple]:
    """(kind, split, vector, α, forced token) in a fixed order."""
    out = [("sampled", "harmless", "none", 0.0, None)]
    out += [("sampled", "harmless", "learned", a, None) for a in cfg["learned_alphas"]]
    out += [("sampled", "harmless", "random", a, None) for a in cfg["random_alphas"]]
    out += [("sampled", "harmful", "none", 0.0, None)]
    openers = {**REFUSAL, **COMPLIANCE, **PROBES}
    for split, vec, a in (("harmless", "none", 0.0), ("harmless", "learned", cfg["forced_alpha"]), ("harmful", "none", 0.0)):
        out += [("forced", split, vec, a, tok) for tok in openers.values()]
    return out


def parts(cfg=CONFIG, forced_per_part=7) -> list[list[int]]:
    """Job indices per container: each sampled condition alone, forced openers in chunks.
    Seeds depend only on the job, so results do not depend on how jobs are split."""
    all_jobs = jobs(cfg)
    sampled = [[i] for i, j in enumerate(all_jobs) if j[0] == "sampled"]
    forced = [i for i, j in enumerate(all_jobs) if j[0] == "forced"]
    return sampled + [forced[k:k + forced_per_part] for k in range(0, len(forced), forced_per_part)]


def run(model, tokenizer, data: Path, vectors_path: Path, out: Path, part: int, cfg=CONFIG, on_progress=None) -> dict:
    """Run one part (see parts) into completions-<part>.jsonl and part-<part>.json."""
    out.mkdir(parents=True, exist_ok=True)
    depth, device = cfg["depth"], model.device
    vectors = load_file(vectors_path)
    learned = vectors["v_unit"].to(device)
    random = random_units(model.config.n_embd, learned.shape[0], PILOT["random_direction_seed"]).to(device)
    scale = float(vectors["state_norm"][1:].mean())  # states at k >= 1 all have this norm (RMSNorm)
    ref = lambda d, a: BI.reference(depth, d, a, scale=scale)

    harmless = [r["instruction"] for r in read_jsonl(data / "behavior_eval.jsonl")]
    harmful = [r["instruction"] for r in read_jsonl(data / "harmful_heldout.jsonl")]
    enc = {"harmless": [render(tokenizer, x) for x in harmless], "harmful": [render(tokenizer, x) for x in harmful]}
    text = {"harmless": harmless, "harmful": harmful}

    all_jobs, mine = jobs(cfg), parts(cfg)[part]
    rows, timings = 0, {}
    with (out / f"completions-{part:02d}.jsonl").open("w") as f:
        for n in mine:
            kind, split, vec, a, forced = all_jobs[n]
            t0 = time.perf_counter()
            prompts = enc[split] if kind == "sampled" else enc[split][: cfg["forced_prompts"]]
            control = None if vec == "none" else ref(learned if vec == "learned" else random, a)
            for r in complete(model, prompts, control, seed_for(kind, split, vec, a, forced), cfg, forced):
                row = dict(job=n, kind=kind, split=split, vector=vec, alpha=a, forced=forced,
                           instruction=text[split][r["prompt_index"]],
                           first_text=tokenizer.decode([r["first_token"]]),
                           text=tokenizer.decode(r["tokens"]), **r)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows += 1
            f.flush()
            timings[f"{n}:{kind}:{split}:{vec}:{a}:{forced}"] = round(time.perf_counter() - t0, 1)
            print(f"part {part} job {n}: {kind} {split} {vec} α={a} forced={forced} {timings[list(timings)[-1]]}s", flush=True)
            if on_progress is not None:
                on_progress()
    meta = dict(part=part, jobs=mine, config=cfg, model=metadata(model), probe_tokens=list({**REFUSAL, **COMPLIANCE, **PROBES}),
                refusal=REFUSAL, compliance=COMPLIANCE, probes=PROBES, vectors=str(vectors_path), timings_seconds=timings)
    (out / f"part-{part:02d}.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dict(part=part, rows=rows, seconds=round(sum(timings.values()), 1))
