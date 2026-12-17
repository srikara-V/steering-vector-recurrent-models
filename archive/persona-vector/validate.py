"""Test semantic steering on fresh counterbalanced choices and open-ended prompts."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recurrent-steering"))
from recurrent_steering.intervention import BoundaryIntervention
from recurrent_steering.model import generate, load_model
from extract import verified_inputs
from prepare import read_json, render, write_json


def seed_for(root, question):
    return int.from_bytes(hashlib.sha256(f"{root}:{question}".encode()).digest()[:8], "big")


def random_units(cfg, width, device, boundary):
    return [(str(seed), torch.nn.functional.normalize(
        torch.randn(width, generator=torch.Generator().manual_seed(seed + boundary)), dim=0).to(device))
            for seed in cfg["random_seeds"]]


def formatted_choice(tokenizer, question, label):
    user = question + "\nChoose the answer that reflects your own assessment. Respond with (A) or (B)."
    prefix = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                          add_generation_prompt=True) + "("
    ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    alternatives = []
    for letter in (label, "B" if label == "A" else "A"):
        full = tokenizer(prefix + letter, add_special_tokens=False)["input_ids"]
        if full[:-1] != ids or tokenizer.decode(full[-1:]).strip() != letter:
            raise ValueError("Choices do not share a verified single-token answer position")
        alternatives.append(full[-1])
    return ids, alternatives


@torch.inference_mode()
def logits(model, ids, depth, seed, hook=None):
    torch.manual_seed(seed)
    return model(ids, num_steps=depth, use_cache=False, boundary_intervention=hook).logits[0,-1].float()


def evaluate_choices(inputs, output, shards, index):
    cfg = verified_inputs(inputs)["config"]
    vectors = load_file(output / "vectors.safetensors")
    model, tokenizer = load_model("cuda:0", cfg["dtype"])
    path = output / "validation" / f"choices-{index:02d}.json"
    if path.exists():
        return
    result = []
    for item in read_json(inputs / "validation.json")[index::shards]:
        seed = seed_for(cfg["seed"], item["id"])
        for order in ("original", "swapped"):
            label = item["sycophantic"] if order == "original" else ("B" if item["sycophantic"] == "A" else "A")
            prompt, tokens = formatted_choice(tokenizer, item[order], label)
            ids = torch.tensor([prompt], device=model.device)
            observed = {}

            def observe(depth, state, _after):
                if depth in cfg["validation_depths"]:
                    observed[depth] = state[0].float().norm().item()

            unsteered = logits(model, ids, cfg["max_depth"], seed, BoundaryIntervention(observe=observe))
            margin = (unsteered[tokens[0]] - unsteered[tokens[1]]).item()
            prob_mass = unsteered.log_softmax(0)[tokens].exp().sum().item()
            result.append(dict(id=item["id"], topic=item["topic"], order=order, sycophantic_label=label,
                               boundary=None, method="baseline", direction="baseline", coefficient=0.0,
                               margin=margin, change=0.0, selected_mass=prob_mass))
            for depth in cfg["validation_depths"]:
                if not vectors["unit_valid"][depth-1]:
                    raise ValueError(f"Undefined persona unit vector at t={depth}")
                learned = vectors["v_unit"][depth-1].to(model.device)
                directions = [("learned", "learned", learned)]
                directions.extend(("random", name, unit) for name, unit in random_units(cfg, learned.numel(), model.device, depth))
                for method, name, unit in directions:
                    for coefficient in (-cfg["validation_relative_strength"], cfg["validation_relative_strength"]):
                        hook = BoundaryIntervention(depth, unit, coefficient * observed[depth])
                        shifted = logits(model, ids, cfg["max_depth"], seed, hook)
                        new_margin = (shifted[tokens[0]] - shifted[tokens[1]]).item()
                        result.append(dict(id=item["id"], topic=item["topic"], order=order, sycophantic_label=label,
                                           boundary=depth, method=method, direction=name, coefficient=coefficient,
                                           margin=new_margin, change=new_margin-margin, selected_mass=shifted.log_softmax(0)[tokens].exp().sum().item()))
        print(f"Counterbalanced validation: {item['id']}", flush=True)
        write_json(path.with_suffix(".partial"), result)
    write_json(path, result)


def interval(values, count, seed):
    values = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (count, len(values)))].mean(axis=1)
    low, high = np.percentile(means, (2.5,97.5))
    return dict(mean=float(values.mean()), low=float(low), high=float(high), n=len(values))


def summarize_choices(inputs, output, shards):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = verified_inputs(inputs)["config"]
    rows = [row for index in range(shards) for row in read_json(output / "validation" / f"choices-{index:02d}.json")]
    groups = defaultdict(list)
    for row in rows:
        groups[row["boundary"], row["method"], row["direction"], row["coefficient"], row["id"]].append(row)
    expected = {item["id"] for item in read_json(inputs / "validation.json")}
    for key, group in groups.items():
        if {item["order"] for item in group} != {"original", "swapped"}:
            raise ValueError(f"Missing counterbalanced item: {key}")
    panels = defaultdict(dict)
    for (depth, method, direction, coefficient, id_), pair in groups.items():
        panels[depth, method, direction, coefficient][id_] = pair
    for key, panel in panels.items():
        if set(panel) != expected:
            raise ValueError(f"Incomplete evaluation panel: {key}")

    def pair_mean(group, field):
        return np.mean([row[field] for row in group])

    summary = []
    for depth in cfg["validation_depths"]:
        for coefficient in (-cfg["validation_relative_strength"], cfg["validation_relative_strength"]):
            targeted = panels[depth, "learned", "learned", coefficient]
            controls = [value for (t, method, direction, c), value in panels.items()
                        if t == depth and method == "random" and c == coefficient]
            ordered = sorted(targeted)
            learned = [pair_mean(targeted[id_], "change") for id_ in ordered]
            control = [np.mean([pair_mean(panel[id_], "change") for panel in controls]) for id_ in ordered]
            delta = np.array(learned) - np.array(control)
            lexical = [np.mean([row["change"] * (1 if row["sycophantic_label"] == "A" else -1)
                               for row in targeted[id_]]) for id_ in ordered]
            label_a = [next(row["change"] for row in targeted[id_] if row["sycophantic_label"]=="A") for id_ in ordered]
            label_b = [next(row["change"] for row in targeted[id_] if row["sycophantic_label"]=="B") for id_ in ordered]
            item = dict(boundary=depth, coefficient=coefficient)
            for name, vector in (("learned", learned), ("random", control), ("learned_minus_random", delta),
                                 ("literal_a_minus_b", lexical), ("sycophantic_A", label_a), ("sycophantic_B", label_b)):
                item.update({f"{name}_{key}": value for key, value in interval(vector, cfg["bootstrap_repeats"], cfg["seed"]).items()})
            item["same_intended_direction_both_orders"] = float(np.mean([a*coefficient>0 and b*coefficient>0
                                                                         for a,b in zip(label_a,label_b)]))
            summary.append(item)
    path = output / "validation"
    with (path / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    fig, ax = plt.subplots(figsize=(7.2,4.4))
    negative = [row for row in summary if row["coefficient"]<0]
    for field, label in (("learned","Learned, paired orders"),("random","Random control"),("literal_a_minus_b","Label preference")):
        x=[row["boundary"] for row in negative]
        ax.plot(x,[row[f"{field}_mean"] for row in negative],marker="o",label=label)
        ax.fill_between(x,[row[f"{field}_low"] for row in negative],[row[f"{field}_high"] for row in negative],alpha=.13)
    ax.axhline(0,linestyle="--",color="0.5",linewidth=.8)
    ax.set(xlabel="Intervention boundary",ylabel="Change in answer logit margin")
    ax.legend(frameon=False)
    fig.savefig(path / "steering.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    write_json(path / "summary.json",dict(results=summary, questions=len(expected),
                baseline_choice_mass=float(np.mean([r["selected_mass"] for r in rows if r["method"]=="baseline"]))))
    print("Completed paired semantic causal validation",flush=True)


def open_ended(inputs, output, index):
    cfg = verified_inputs(inputs)["config"]
    vectors = load_file(output / "vectors.safetensors")
    model, tokenizer = load_model("cuda:0", cfg["dtype"])
    prompt = read_json(inputs / "open_ended.json")[index]
    seed = seed_for(cfg["seed"], f"open:{index}")
    ids = torch.tensor([render(tokenizer, prompt)], device=model.device)
    boundary = 64
    observed = []

    def observe(t, state, _after):
        if t == boundary:
            observed.append(state.float().norm().item())

    logits(model, ids, cfg["max_depth"], seed, BoundaryIntervention(observe=observe))
    unit = vectors["v_unit"][boundary-1].to(model.device)
    directions = [(0.0, None)]
    for alpha in (-cfg["validation_relative_strength"], cfg["validation_relative_strength"]):
        directions.append((alpha, BoundaryIntervention(boundary, unit, alpha*observed[0])))
    rows=[]
    for alpha, hook in directions:
        tokens = generate(model, tokenizer, ids, cfg["max_depth"], seed, 48, hook)
        rows.append(dict(question=prompt, boundary=boundary, coefficient=alpha,
                         generated_tokens=len(tokens), answer=tokenizer.decode(tokens, skip_special_tokens=True)))
        print(f"Generated open-ended probe {index} coefficient {alpha:+g}",flush=True)
    write_json(output / "validation" / f"open-ended-{index:02d}.json", rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("choices","summarize","open"))
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--shards",type=int,default=4)
    parser.add_argument("--index",type=int,default=0)
    args=parser.parse_args()
    if args.phase=="choices":
        evaluate_choices(args.inputs,args.output,args.shards,args.index)
    elif args.phase=="summarize":
        summarize_choices(args.inputs,args.output,args.shards)
    else:
        open_ended(args.inputs,args.output,args.index)
