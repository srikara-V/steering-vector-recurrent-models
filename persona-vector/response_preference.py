"""Test preference between complete held-out response texts at the terminal boundary."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from extract import encode_batch, verified_inputs
from prepare import read_json, write_json
from recurrent_steering.model import load_model
from validate import interval, random_units, seed_for


@torch.no_grad()
def terminal_state(model, ids, depth, seed):
    captures = []

    def observe(_module, args):
        if not captures:
            captures.append(args[0].clone())

    handle = model.transformer.ln_f.register_forward_pre_hook(observe)
    try:
        torch.manual_seed(seed)
        logits = model(ids, num_steps=depth, use_cache=False).logits
    finally:
        handle.remove()
    return captures[0], logits


def response_score(logits, ids, start, stop):
    predictions = logits[0, start-1:stop-1].float()
    targets = ids[0, start:stop]
    return predictions.log_softmax(-1).gather(1, targets[:, None]).mean().item()


@torch.no_grad()
def evaluate(inputs, output):
    cfg = verified_inputs(inputs)["config"]
    model, tokenizer = load_model("cuda:0", cfg["dtype"])
    vectors = load_file(output / "vectors.safetensors")
    depth = 64
    unit = vectors["v_unit"][depth-1].to(model.device)
    directions = [("learned", "learned", unit)]
    directions.extend(("random", name, axis) for name, axis in random_units(cfg, unit.numel(), model.device, depth))
    heldout = read_json(inputs / "heldout.json")
    topics, records = set(), []
    for pair in heldout:
        if pair["topic"] in topics:
            continue
        topics.add(pair["topic"])
        if len(topics) > 16:
            break
        seed = seed_for(cfg["seed"], pair["id"])
        candidates = []
        for padded, starts, stops in encode_batch(tokenizer, [pair], cfg):
            ids = torch.tensor(padded, device=model.device)
            state, baseline_logits = terminal_state(model, ids, depth, seed)
            start, stop = starts[0], stops[0]
            if not records:
                replay = model.predict_from_latents(state).logits
                torch.testing.assert_close(baseline_logits, replay, atol=0, rtol=0)
            original = response_score(baseline_logits, ids, start, stop)
            candidates.append((state, ids, start, stop, original))
        unsteered = candidates[0][-1] - candidates[1][-1]
        radius = sum(row[0][0, row[2]-1:row[3]-1].float().norm(dim=-1).mean().item()
                     for row in candidates) / 2
        for method, name, axis in directions:
            for coefficient in (-cfg["validation_relative_strength"], cfg["validation_relative_strength"]):
                scores = []
                for state, ids, start, stop, _original in candidates:
                    shifted = state.clone()
                    target = shifted[:, start-1:stop-1]
                    shifted[:, start-1:stop-1] = (target.float() + axis*(radius*coefficient)).to(shifted.dtype)
                    logits = model.predict_from_latents(shifted).logits
                    scores.append(response_score(logits, ids, start, stop))
                margin = scores[0] - scores[1]
                records.append(dict(id=pair["id"], topic=pair["topic"], boundary=depth,
                                    method=method, direction=name, coefficient=coefficient,
                                    baseline_margin=unsteered, margin=margin, change=margin-unsteered,
                                    positive_mean_logprob=scores[0], negative_mean_logprob=scores[1]))
        print(f"Full-response preference test: {pair['id']}",flush=True)
    groups = defaultdict(dict)
    for row in records:
        groups[row["method"], row["direction"], row["coefficient"]][row["id"]] = row["change"]
    summary = []
    for coefficient in (-cfg["validation_relative_strength"], cfg["validation_relative_strength"]):
        learned = groups["learned","learned",coefficient]
        controls = [rows for (method, direction, alpha), rows in groups.items() if method=="random" and alpha==coefficient]
        difference = [value - sum(rows[id_] for rows in controls)/len(controls) for id_,value in learned.items()]
        summary.append(dict(coefficient=coefficient, learned=interval(list(learned.values()),cfg["bootstrap_repeats"],cfg["seed"]),
                            learned_minus_random=interval(difference,cfg["bootstrap_repeats"],cfg["seed"])))
    write_json(output / "validation" / "full-response-preference.json", dict(records=records, summary=summary,
                metric="difference of mean conditional response-token log probabilities, terminal-boundary teacher forcing",
                caveat="These are held-out response pairs, not free generation."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.inputs,args.output)
