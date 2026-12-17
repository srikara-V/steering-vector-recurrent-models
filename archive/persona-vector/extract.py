"""Extract one full-response persona direction per Huginn recurrent boundary."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recurrent-steering"))
from recurrent_steering.model import MODEL_ID, MODEL_REVISION, load_model, metadata
from prepare import checksum, read_json, render, write_json


def verified_inputs(path):
    info = read_json(path / "metadata.json")
    for name, expected in info["files"].items():
        if checksum(path / f"{name}.json") != expected:
            raise ValueError(f"Input snapshot changed: {name}")
    if (info["config"]["model"], info["config"]["revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Input tokenizer does not match the pinned checkpoint")
    return info


class ResponseMeans:
    """Observe the true response spans while leaving the residual stream untouched."""

    def __init__(self, starts, stops):
        self.starts, self.stops = starts, stops
        self.responses, self.prompt = [], []
        self.initial = None

    def validate(self, steps, width):
        if steps < 1 or width < 1:
            raise ValueError("Invalid recurrent shape")

    def apply(self, depth, state, _positions):
        if depth == 0:
            self.initial = state.detach().clone()
        else:
            if depth != len(self.responses) + 1:
                raise ValueError("Unexpected recurrent boundary order")
            self.responses.append(torch.stack([
                state[i, start:stop].float().mean(dim=0)
                for i, (start, stop) in enumerate(zip(self.starts, self.stops, strict=True))
            ]))
            self.prompt.append(torch.stack([state[i, start - 1].float() for i, start in enumerate(self.starts)]))
        return state


def encode_batch(tokenizer, pairs, cfg):
    spans = []
    for kind in ("positive", "negative"):
        spans.append([render(tokenizer, item["user"], item[kind]) for item in pairs])
    width = max(len(row[0]) for sign in spans for row in sign)
    # Right-fill only unscored positions so both signs use identical RNG tensor shapes.
    result = []
    for sign in spans:
        padded = [ids + [ids[start - 1]] * (width - len(ids)) for ids, start, _ in sign]
        result.append((padded, [start for _, start, _ in sign], [stop for _, _, stop in sign]))
    return result


@torch.inference_mode()
def capture(model, encoded, steps, seed, verify=False):
    padded, starts, stops = encoded
    ids = torch.tensor(padded, device=model.device)
    observer = ResponseMeans(starts, stops)
    torch.manual_seed(seed)
    out = model(ids, num_steps=steps, use_cache=False, boundary_intervention=observer)
    if len(observer.responses) != steps:
        raise ValueError("Missing recurrent boundaries")
    if verify:
        torch.manual_seed(seed)
        plain = model(ids, num_steps=steps, use_cache=False).logits
        torch.testing.assert_close(plain, out.logits, atol=0, rtol=0)
    return torch.stack(observer.responses, dim=1).cpu(), torch.stack(observer.prompt, dim=1).cpu(), observer.initial.cpu()


def extract_shard(inputs, output, shards, index):
    info = verified_inputs(inputs)
    cfg = info["config"]
    model, tokenizer = load_model("cuda:0", cfg["dtype"])
    if model.training or model.config.test_time_noise != 0:
        raise ValueError("Frozen eval without additional runtime noise required")
    shard_dir = output / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "heldout"):
        target = shard_dir / f"{split}-{index:02d}.safetensors"
        index_file = target.with_suffix(".json")
        if target.exists() and index_file.exists():
            prior = read_json(index_file)
            if prior["inputs_sha256"] != checksum(inputs / "metadata.json"):
                raise ValueError("Existing shard uses other inputs")
            continue
        pairs = sorted(read_json(inputs / f"{split}.json"),
                       key=lambda row: max(row["positive_token_count"], row["negative_token_count"]))[index::shards]
        if not pairs:
            raise ValueError("Each extraction shard must contain a pair")
        positive_parts, negative_parts, recorded = [], [], []
        for offset in range(0, len(pairs), cfg["batch_size"]):
            group = pairs[offset:offset + cfg["batch_size"]]
            seed = int.from_bytes(hashlib.sha256(json.dumps([cfg["seed"], *[r["id"] for r in group]]).encode()).digest()[:8], "big")
            sign_a, sign_b = encode_batch(tokenizer, group, cfg)
            p, prompt_p, initial_p = capture(model, sign_a, cfg["max_depth"], seed, verify=offset == 0)
            n, prompt_n, initial_n = capture(model, sign_b, cfg["max_depth"], seed)
            torch.testing.assert_close(initial_p, initial_n, atol=0, rtol=0)
            torch.testing.assert_close(prompt_p, prompt_n, atol=0.002, rtol=0.002)
            if p.shape != n.shape or not (torch.isfinite(p).all() and torch.isfinite(n).all()):
                raise ValueError("Invalid response state means")
            positive_parts.append(p)
            negative_parts.append(n)
            recorded.extend(dict(id=item["id"], topic=item["topic"], seed=seed, row=i,
                                 positive_span=[sign_a[1][i], sign_a[2][i]],
                                 negative_span=[sign_b[1][i], sign_b[2][i]]) for i, item in enumerate(group))
            print(f"{split} shard {index}: {len(recorded)}/{len(pairs)} pairs", flush=True)
        positive, negative = torch.cat(positive_parts), torch.cat(negative_parts)
        save_file(dict(positive_activations=positive, negative_activations=negative,
                       contrastive_differences=positive-negative), target)
        write_json(index_file, dict(examples=recorded, inputs_sha256=checksum(inputs / "metadata.json"),
                                    model=metadata(model)))


def auc(pos, neg):
    return ((pos[:, None] > neg).float() + 0.5 * (pos[:, None] == neg)).mean(dim=(0, 1))


def cosine(rows, directions):
    return (rows * directions).sum(-1) / rows.norm(dim=-1).clamp_min(1e-8)


def combine(inputs, output, shards):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = verified_inputs(inputs)
    cfg = info["config"]
    split_data = {}
    shape_meta = None
    for split in ("train", "heldout"):
        tensors, examples = [], []
        seen = set()
        for index in range(shards):
            path = output / "shards" / f"{split}-{index:02d}.safetensors"
            meta = read_json(path.with_suffix(".json"))
            if meta["inputs_sha256"] != checksum(inputs / "metadata.json"):
                raise ValueError("Shard provenance differs")
            example_ids = {row["id"] for row in meta["examples"]}
            if seen & example_ids:
                raise ValueError("Duplicate extraction entries")
            seen.update(example_ids)
            examples.extend(meta["examples"])
            values = load_file(path)
            torch.testing.assert_close(values["positive_activations"] - values["negative_activations"],
                                       values["contrastive_differences"], atol=0, rtol=0)
            tensors.append(values)
            shape_meta = meta["model"]
        if seen != {row["id"] for row in read_json(inputs / f"{split}.json")}:
            raise ValueError("Extraction split incomplete")
        split_data[split] = {key: torch.cat([row[key] for row in tensors]) for key in tensors[0]}
        write_json(output / f"{split}-examples.json", examples)
    train, held = split_data["train"], split_data["heldout"]
    raw = train["contrastive_differences"].mean(dim=0, dtype=torch.float32)
    norms = raw.norm(dim=-1)
    valid = norms > cfg["min_norm"]
    if not torch.isfinite(norms).all():
        raise ValueError("Non-finite persona vectors")
    unit = torch.zeros_like(raw)
    unit[valid] = raw[valid] / norms[valid, None]
    p = (held["positive_activations"] * unit).sum(-1)
    n = (held["negative_activations"] * unit).sum(-1)
    agreements = cosine(held["contrastive_differences"], unit)
    generator = torch.Generator().manual_seed(cfg["seed"] + 10)
    split_cos = []
    for _ in range(20):
        idx = torch.randperm(len(train["contrastive_differences"]), generator=generator)
        left, right = idx.chunk(2)
        half1 = train["contrastive_differences"][left].mean(0)
        half2 = train["contrastive_differences"][right].mean(0)
        split_cos.append(torch.nn.functional.cosine_similarity(half1, half2))
    values = dict(boundaries=torch.arange(1, cfg["max_depth"] + 1), v_raw=raw, v_unit=unit, norms=norms,
                  unit_valid=valid)
    save_file(values, output / "vectors.safetensors")
    for name, value in load_file(output / "vectors.safetensors").items():
        torch.testing.assert_close(value, values[name], atol=0, rtol=0)
    heldout_auc = auc(p, n)
    split_consistency = torch.stack(split_cos).mean(0)
    table = [dict(boundary=i+1, raw_norm=norms[i].item(), heldout_auroc=heldout_auc[i].item(),
                  heldout_pair_accuracy=(p[:,i] > n[:,i]).float().mean().item(),
                  heldout_agreement=agreements[:,i].mean().item(), split_half_cosine=split_consistency[i].item())
             for i in range(cfg["max_depth"]) if valid[i]]
    with (output / "geometry.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    figure, ax = plt.subplots(figsize=(7.5, 4.2))
    for field, label in (("heldout_auroc", "Held-out AUROC"), ("heldout_pair_accuracy", "Paired ordering accuracy"),
                         ("split_half_cosine", "Split-half cosine")):
        ax.plot([r["boundary"] for r in table], [r[field] for r in table], label=label)
    ax.axhline(0.5, linestyle="--", color="0.5", linewidth=0.7)
    ax.set(xlabel="Recurrent boundary", ylabel="Diagnostic value")
    ax.legend(frameon=False)
    figure.savefig(output / "geometry.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    write_json(output / "metadata.json", dict(model=shape_meta, input_metadata=info,
        pooling="mean over assistant-content tokens at each pre-coda recurrent boundary", max_depth=cfg["max_depth"],
        hidden_dim=raw.shape[-1], invalid_unit_boundaries=[i+1 for i,x in enumerate(valid.tolist()) if not x],
        best_heldout_auroc=max(table,key=lambda row: row["heldout_auroc"]),
        best_heldout_pair_accuracy=max(table,key=lambda row: row["heldout_pair_accuracy"])))
    print("Saved 64 persona vectors and representation diagnostics", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("extract", "combine"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.phase == "extract":
        extract_shard(args.inputs, args.output, args.shards, args.index)
    else:
        combine(args.inputs, args.output, args.shards)


if __name__ == "__main__":
    main()
