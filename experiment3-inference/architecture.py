"""Validate recurrent prefixes and build depth-specific fallback vectors if required."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from study import check, cells, depths, require_grid
from common import digest, publish, read, seed_for
from behavior import load_examples
from caa_data import encode_pair, read_splits
from extract import capture, matched_inputs, save_tensors
from recurrent_steering.model import load_model


def audit(work, source):
    info = check(work, source)
    cfg = info["config"]
    model, tokenizer = load_model(cfg["device"], info["dtype"])
    batches = load_examples(work / "data/behavior-calibration.jsonl", model, tokenizer, "", info["answer_prefix"], 1)
    boundaries = sorted({cell.boundary for depth in depths(cfg) for cell in cells(cfg, depth)})
    comparisons = []
    for batch in batches[:cfg["prefix_examples"]]:
        example = batch[0]
        ids = torch.tensor([example.ids], device=model.device)
        seed = seed_for(cfg["initialization_seeds"][0], example.id)
        long, _ = capture(model, ids, 64, seed)
        for boundary in boundaries:
            if boundary == 64:
                continue
            short, _ = capture(model, ids, boundary, seed)
            reference = long[:, :boundary + 1].float()
            observed = short.float()
            difference = (reference - observed).abs()
            agrees = torch.isclose(observed, reference, atol=cfg["prefix_atol"], rtol=cfg["prefix_rtol"]).all().item()
            comparisons.append(dict(example_id=example.id, truncated_depth=boundary, initialization_seed=seed,
                                    passed=agrees, max_absolute_difference=difference.max().item(),
                                    boundary_max_absolute_difference=difference[:, -1].max().item()))
    if not comparisons:
        raise ValueError("No nontrivial prefixes were checked")
    publish(work / "prefix-audit.json", dict(study_sha256=digest(work / "study.json"), passed=all(
        row["passed"] for row in comparisons), atol=cfg["prefix_atol"], rtol=cfg["prefix_rtol"],
        comparisons=comparisons))
    print(f"Recorded {len(comparisons)} prefix checks", flush=True)


def prefix_result(work):
    record = read(work / "prefix-audit.json")
    if record["study_sha256"] != digest(work / "study.json"):
        raise ValueError("The prefix audit belongs to another study")
    return record


def vectors_for(work, depth, shared):
    record = prefix_result(work)
    if record["passed"] or depth == 64:
        return shared
    root = work / "depth-vectors"
    metadata = read(root / f"d{depth}.json")
    path = root / f"d{depth}.safetensors"
    if (metadata["total_depth"] != depth or metadata["study_sha256"] != record["study_sha256"]
            or metadata["vectors_sha256"] != digest(path)):
        raise ValueError(f"Fallback vectors for total depth {depth} do not match the locked study")
    vectors = load_file(path)
    if vectors["boundaries"].tolist() != list(range(1, depth + 1)):
        raise ValueError("Invalid fallback vector boundary axis")
    return vectors


def reextract(work, source, depth):
    """Only used after prefix failure. Reuse CAA training pairs and extract at fixed D."""
    info = check(work, source)
    cfg = info["config"]
    if prefix_result(work)["passed"] or depth == 64 or depth not in depths(cfg):
        raise ValueError("Fallback extraction applies only to a configured shorter depth after a failed prefix audit")
    root = work / "depth-vectors"
    if (root / f"d{depth}.json").exists():
        vectors_for(work, depth, None)
        return
    extraction = read(source / "metadata.json")
    original_cfg = extraction["config"]
    snapshot = {
        key: dict(value, url=(source / value["snapshot"]).resolve().as_uri())
        for key, value in extraction["datasets"].items()
    }
    sources, _, _ = read_splits(snapshot)
    model, tokenizer = load_model(cfg["device"], info["dtype"])
    groups = defaultdict(list)
    for pair in sources["train"]:
        encoded = encode_pair(tokenizer, pair, info["answer_prefix"], model.config.block_size,
                              model.config.pad_token_id)
        groups[encoded.length].append(encoded)
    total = torch.zeros(depth, model.config.n_embd, dtype=torch.float32)
    count = 0
    size = original_cfg["batch_size"]
    for _, group in sorted(groups.items()):
        for offset in range(0, len(group), size):
            batch = group[offset:offset + size]
            pos, neg, seed = matched_inputs(batch, model.device, original_cfg["seed"])
            p, _ = capture(model, pos, depth, seed)
            n, _ = capture(model, neg, depth, seed)
            torch.testing.assert_close(p[:, 0], n[:, 0], atol=0, rtol=0)
            total += (p[:, 1:].float() - n[:, 1:].float()).sum(dim=0)
            count += len(batch)
    raw = total / count
    norms = raw.norm(dim=-1)
    if not torch.isfinite(norms).all():
        raise ValueError("Non-finite fallback CAA norms")
    valid = norms >= original_cfg["min_vector_norm"]
    unit = torch.zeros_like(raw)
    unit[valid] = raw[valid] / norms[valid, None]
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"d{depth}.safetensors"
    save_tensors(path, dict(v_raw=raw, v_unit=unit, norms=norms, boundaries=torch.arange(1, depth + 1),
                            unit_valid=valid), verify=True)
    publish(root / f"d{depth}.json", dict(total_depth=depth, pair_count=count, seed=original_cfg["seed"],
                                         study_sha256=digest(work / "study.json"), vectors_sha256=digest(path)))
    print(f"Recorded fallback vectors for D={depth} from {count} original CAA pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prefix", "reextract"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--depth", type=int)
    args = parser.parse_args()
    if args.phase == "prefix":
        require_grid(args.work, "behavior-calibration")
        audit(args.work, args.extraction)
    elif args.depth is None:
        parser.error("reextract requires --depth")
    else:
        reextract(args.work, args.extraction, args.depth)
