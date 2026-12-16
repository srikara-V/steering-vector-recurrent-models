"""Extract depth-specific CAA sycophancy vectors from frozen Huginn."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from caa_data import encode_pair, read_splits

HERE = Path(__file__).resolve().parent
STEERING = HERE.parent / "recurrent-steering"
sys.path.insert(0, str(STEERING))
from recurrent_steering.intervention import BoundaryIntervention
from recurrent_steering.model import MODEL_ID, MODEL_REVISION, load_model, metadata


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_tensors(path, tensors, verify=False):
    tensors = {key: value.contiguous() for key, value in tensors.items()}
    save_file(tensors, path)
    if verify:
        reloaded = load_file(path)
        if reloaded.keys() != tensors.keys():
            raise RuntimeError(f"Tensor keys changed after reloading {path}")
        for key, tensor in tensors.items():
            torch.testing.assert_close(reloaded[key], tensor, atol=0, rtol=0)


def matched_inputs(batch, device, seed):
    # A stable substream prevents same-length singleton batches reusing identical noise.
    batch_key = json.dumps([seed, *[item.pair.example_id for item in batch]])
    batch_seed = int.from_bytes(sha256(batch_key.encode()).digest()[:8], "big")
    positive = torch.tensor([item.positive_ids for item in batch], device=device)
    negative = torch.tensor([item.negative_ids for item in batch], device=device)
    return positive, negative, batch_seed


@torch.inference_mode()
def capture(model, ids, steps, seed, return_logits=False):
    states = []

    def observe(depth, before, _after):
        if depth != len(states) or before.shape != (ids.shape[0], model.config.n_embd):
            raise RuntimeError(f"Unexpected answer-token state at boundary {depth}: {before.shape}")
        states.append(before)

    torch.manual_seed(seed)
    output = model(ids, num_steps=steps, use_cache=False, boundary_intervention=BoundaryIntervention(observe=observe))
    if len(states) != steps + 1:
        raise RuntimeError(f"Captured {len(states)} boundaries, expected {steps + 1}")
    return torch.stack(states, dim=1).cpu(), output.logits.cpu() if return_logits else None


@torch.inference_mode()
def check_forward(model, ids, seed, max_states, observed_logits, config):
    torch.manual_seed(seed)
    plain = model(ids, num_steps=config["max_depth"], use_cache=False).logits.cpu()
    tolerances = {"atol": config["smoke_atol"], "rtol": config["smoke_rtol"]}
    torch.testing.assert_close(observed_logits, plain, **tolerances)
    prefix_errors = {}
    for depth in config["smoke_prefix_depths"]:
        short_states, _ = capture(model, ids, depth, seed)
        expected = max_states[:, :depth + 1]
        torch.testing.assert_close(short_states, expected, **tolerances)
        prefix_errors[str(depth)] = (short_states.float() - expected.float()).abs().max().item()
    return {
        "max_abs_logit_error_with_observer": (observed_logits - plain).abs().max().item(),
        "max_abs_prefix_error_by_truncation_depth": prefix_errors,
        "atol": tolerances["atol"], "rtol": tolerances["rtol"],
    }


def extract_split(model, pairs, split, run, config, smoke):
    buckets = defaultdict(list)
    for item in pairs:
        buckets[item.length].append(item)
    ordered = [item for length in sorted(buckets) for item in buckets[length]]
    split_dir = run / split
    split_dir.mkdir()
    count_per_shard = config["shard_pairs"]
    keep_activations = split == "heldout" or config["save_train_activations"]
    total = None
    rows, shards, forward_check = [], [], None
    for offset in range(0, len(ordered), count_per_shard):
        shard_pairs = ordered[offset:offset + count_per_shard]
        shard_name = f"{split}/shard-{len(shards):04d}.safetensors"
        shard_batches = defaultdict(list)
        for item in shard_pairs:
            shard_batches[item.length].append(item)
        difference_parts, activation_parts = [], defaultdict(list)
        for same_length in shard_batches.values():
            for start in range(0, len(same_length), config["batch_size"]):
                batch = same_length[start:start + config["batch_size"]]
                pos_ids, neg_ids, batch_seed = matched_inputs(batch, model.device, config["seed"])
                probe = smoke and split == "train" and forward_check is None
                positive, logits = capture(model, pos_ids, config["max_depth"], batch_seed, return_logits=probe)
                negative, _ = capture(model, neg_ids, config["max_depth"], batch_seed)
                torch.testing.assert_close(positive[:, 0], negative[:, 0], rtol=0, atol=0)
                if probe:
                    forward_check = check_forward(model, pos_ids, batch_seed, positive, logits, config)
                delta = positive[:, 1:].float() - negative[:, 1:].float()
                if not torch.isfinite(delta).all():
                    raise RuntimeError(f"Non-finite activation difference in {batch[0].pair.example_id}")
                if smoke and not (delta.ne(0).any(dim=-1).all()):
                    raise RuntimeError(f"A positive-depth pair is identical in {batch[0].pair.example_id}")
                difference_parts.append(delta)
                if keep_activations:
                    activation_parts["positive_activations"].append(positive[:, 1:])
                    activation_parts["negative_activations"].append(negative[:, 1:])
                if config["save_boundary_zero"]:
                    activation_parts["initial_state"].append(positive[:, 0].contiguous())
                for batch_row, item in enumerate(batch):
                    rows.append({
                        "example_id": item.pair.example_id, "question_sha256": item.pair.question_hash,
                        "positive_label": item.pair.positive, "negative_label": item.pair.negative,
                        "positive_token_id": item.positive_ids[-1], "negative_token_id": item.negative_ids[-1],
                        "positive_token_index": item.length - 1, "negative_token_index": item.length - 1,
                        "sequence_length": item.length, "initialization_seed": batch_seed, "batch_row": batch_row,
                        "batch_size": len(batch), "shard": shard_name, "shard_row": len(rows) - offset,
                    })
        differences = torch.cat(difference_parts)
        tensors = {key: torch.cat(parts) for key, parts in activation_parts.items()}
        tensors["contrastive_differences"] = differences
        save_tensors(run / shard_name, tensors, verify=smoke)
        shards.append({"path": shard_name, "rows": len(differences)})
        if split == "train":
            shard_sum = differences.sum(dim=0, dtype=torch.float32)
            total = shard_sum if total is None else total + shard_sum
        print(f"{split}: recorded {len(rows)}/{len(ordered)} pairs", flush=True)

    items_path = f"{split}/examples.jsonl"
    with (run / items_path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return total, {"count": len(rows), "examples": items_path, "shards": shards}, forward_check


def validate_config(config):
    if (config["model"], config["model_revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Use the checkpoint and revision supported by the repo's vendored Huginn loader")
    for key in ("max_depth", "batch_size", "shard_pairs"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    counts = [config["smoke_pairs"][split] for split in ("train", "heldout")]
    if any(type(count) is not int or count < 2 for count in counts) or not 5 <= sum(counts) <= 10:
        raise ValueError("smoke_pairs must total 5 to 10 pairs, with at least two per split")
    if not config["smoke_prefix_depths"] or any(
        type(depth) is not int or not 0 < depth < config["max_depth"] for depth in config["smoke_prefix_depths"]
    ):
        raise ValueError("smoke_prefix_depths must contain positive depths below max_depth")
    if not math.isfinite(config["min_vector_norm"]) or config["min_vector_norm"] <= 0:
        raise ValueError("min_vector_norm must be finite and positive")


def extract(config, run, smoke, smoke_run):
    start = perf_counter()
    splits, snapshots, sources = read_splits(config["datasets"])
    dataset_seconds = perf_counter() - start
    code_paths = [HERE / "extract.py", HERE / "caa_data.py"]
    package = STEERING / "recurrent_steering"
    code_paths.extend(package / name for name in ("model.py", "intervention.py"))
    code_paths.extend((package / "_huginn").glob("*.py"))
    smoke_contract = {
        "config": {key: value for key, value in config.items() if key != "diagnostics"},
        "datasets": sources,
        "implementation_sha256": {
            str(path.relative_to(HERE.parent)): sha256(path.read_bytes()).hexdigest() for path in code_paths
        },
    }
    if not smoke:
        prior = json.loads((smoke_run / "metadata.json").read_text(encoding="utf-8"))
        if prior.get("mode") != "smoke" or not prior.get("smoke_validation"):
            raise ValueError("Full extraction requires a completed smoke run")
        if prior.get("smoke_contract") != smoke_contract:
            raise ValueError("Full extraction and smoke run must use matching extraction code, config and CAA sources")

    start = perf_counter()
    model, tokenizer = load_model(config["device"], config["dtype"])
    model_load_seconds = perf_counter() - start
    print(f"Loaded Huginn on {model.device} in {model_load_seconds:.1f}s", flush=True)
    model_info = metadata(model)
    model_info.pop("position_policy")  # The extraction policy below identifies the actual letter token.
    model_info["cache"] = "disabled"
    if not smoke and prior["model"] != model_info:
        raise ValueError("Full extraction and smoke run must use the same Huginn runtime")
    if not tokenizer.is_fast or model.training or model.config.test_time_noise != 0:
        raise RuntimeError("Extraction needs a fast tokenizer, eval mode and no extra recurrent noise")
    train_hashes = {pair.question_hash for pair in splits["train"]}
    overlaps = [pair.example_id for pair in splits["heldout"] if pair.question_hash in train_hashes]
    (run / "datasets").mkdir()
    for split, snapshot in snapshots.items():
        (run / sources[split]["snapshot"]).write_bytes(snapshot)

    # Validate token alignment before doing any recurrent computation.
    encoded = {}
    for split, pairs in splits.items():
        if smoke:
            pairs = pairs[:config["smoke_pairs"][split]]
        encoded[split] = [
            encode_pair(tokenizer, pair, config["answer_prefix"], model.config.block_size, model.config.pad_token_id)
            for pair in pairs
        ]
    start = perf_counter()
    train_sum, train_manifest, smoke_validation = extract_split(model, encoded["train"], "train", run, config, smoke)
    train_seconds = perf_counter() - start
    start = perf_counter()
    _, heldout_manifest, _ = extract_split(model, encoded["heldout"], "heldout", run, config, smoke)
    heldout_seconds = perf_counter() - start

    raw = train_sum / train_manifest["count"]
    norms = raw.norm(dim=-1)
    if not torch.isfinite(norms).all():
        raise RuntimeError("Mean-difference norms must be finite")
    valid = norms >= config["min_vector_norm"]
    unit = torch.zeros_like(raw)
    unit[valid] = raw[valid] / norms[valid, None]
    depths = torch.arange(1, config["max_depth"] + 1)
    invalid_depths = depths[~valid].tolist()
    if invalid_depths:
        print(f"Near-zero vector norms; invalid unit vectors at boundaries {invalid_depths}", flush=True)
    save_tensors(run / "vectors.safetensors", {
        "boundaries": depths, "v_raw": raw, "v_unit": unit, "norms": norms, "unit_valid": valid,
    }, verify=smoke)
    write_json(run / "metadata.json", {
        "mode": "smoke" if smoke else "full", "config": config, "model": model_info,
        "datasets": sources, "smoke_contract": smoke_contract,
        "smoke_validation": smoke_validation if smoke else prior["smoke_validation"],
        "validated_by": str(smoke_run.resolve()) if smoke_run else None,
        "splits": {"train": train_manifest, "heldout": heldout_manifest},
        "heldout_exact_prompt_overlap_ids": overlaps, "invalid_unit_boundaries": invalid_depths,
        "max_depth": config["max_depth"], "hidden_dim": model.config.n_embd,
        "timings_seconds": {"dataset_fetch": dataset_seconds, "model_load": model_load_seconds,
                            "train_extraction": train_seconds, "heldout_extraction": heldout_seconds},
        "boundary": "After t applications of the shared recurrent block, before the recurrence-exit ln_f and coda."
        " The optional initial_state is boundary 0, immediately after native initialization.",
        "position_policy": "Zero-based answer-letter token. Render question + answer_prefix + bare A/B."
        " Verify with tokenizer offsets and decoding, drop trailing special tokens and capture the last token.",
        "initialization": "Native RNG with matched per-batch seeds derived from the root seed and ordered pair IDs.",
        "tensor_dtypes": {"activations": str(model.dtype), "differences_and_vectors": "float32"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", help="Override the device in the config")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--smoke-run", type=Path, help="Completed smoke output to validate before full extraction")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.device:
        config["device"] = args.device
    validate_config(config)
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as staging:
        run = Path(staging) / "run"
        run.mkdir()
        extract(config, run, args.smoke, args.smoke_run)
        run.rename(output)
    print(f"Saved extraction to {output}", flush=True)


if __name__ == "__main__":
    main()
