"""Contrastive extraction and resumable, paired evaluation."""

import hashlib
import itertools
import json
from pathlib import Path
import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .intervention import BoundaryIntervention
from .model import encode, forward, generate, metadata


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_config(path):
    config = json.loads(path.read_text())
    return config, path.resolve().parent


def unit(vector):
    norm = vector.norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Cannot normalize a zero or non-finite direction")
    return vector / norm, norm.item()


def inputs(config_path):
    cfg, root = read_config(config_path)
    paths = {name: root / cfg[name] for name in ("contrast", "calibration", "evaluation")}
    splits = {name: read_jsonl(path) for name, path in paths.items()}
    ids = [item["id"] for split in splits.values() for item in split]
    prompts = {name: {item["prompt"].strip() for item in split} for name, split in splits.items()}
    if len(set(ids)) != len(ids) or any(a & b for a, b in itertools.combinations(prompts.values(), 2)):
        raise ValueError("Split IDs must be unique and prompt texts disjoint")
    if any(not split for split in splits.values()):
        raise ValueError("Empty dataset split")
    return cfg, root, splits, {name: digest(path) for name, path in paths.items()}


def measure(model, ids, steps, seed, intervention=None):
    states = {}

    def observe(k, before, after):
        states[k] = (before[0].float().cpu(), after[0].float().cpu())

    if intervention is None:
        intervention = BoundaryIntervention(observe=observe)
    else:
        intervention = BoundaryIntervention(
            intervention.boundary, intervention.direction, intervention.magnitude, observe
        )
    return forward(model, ids, steps, seed, intervention), states


def extract(model, tokenizer, config_path):
    cfg, root, splits, hashes = inputs(config_path)
    depths = sorted(set(cfg["extract_depths"]))
    if not depths or depths[0] < 1:
        raise ValueError("Extract only at positive depths")
    if not cfg["seeds"]:
        raise ValueError("At least one seed is required")
    sums = {depth: torch.zeros(model.config.n_embd) for depth in depths}
    count = 0
    for item, seed in itertools.product(splits["contrast"], cfg["seeds"]):
        ids = [encode(model, tokenizer, item["prompt"] + item[label]) for label in ("positive", "negative")]
        if any(row[0, -1].item() in tokenizer.all_special_ids for row in ids):
            raise ValueError("Contrast examples must end at a content token")
        positive, negative = [measure(model, row, max(depths), seed)[1] for row in ids]
        for d in depths:
            sums[d] += positive[d][0] - negative[d][0]
        count += 1
    directions, norms = {}, {}
    for depth, total in sums.items():
        directions[str(depth)], norms[str(depth)] = unit(total / count)

    max_depth = max(cfg["depths"])
    calibration = torch.zeros(max_depth + 1)
    samples = 0
    for item, seed in itertools.product(splits["calibration"], cfg["seeds"]):
        ids = encode(model, tokenizer, item["prompt"])
        _, states = measure(model, ids, max_depth, seed)
        calibration += torch.stack([states[d][0].norm() for d in range(max_depth + 1)])
        samples += 1
    calibration /= samples
    if not (torch.isfinite(calibration) & (calibration > 0)).all():
        raise ValueError("Calibration state norms must be finite and positive")

    path = root / cfg["vectors"]
    path.parent.mkdir(parents=True, exist_ok=True)
    details = dict(
        **metadata(model), hashes=hashes, seeds=cfg["seeds"], pair_count=len(splits["contrast"]),
        paired_samples=count, extraction_policy="prompt plus labeled answer; final answer token; raw state",
        normalization="L2 after FP32 mean of positive minus negative",
        raw_vector_norms=norms, calibration_prompts=len(splits["calibration"]),
        calibration_policy="mean unsteered last-token state L2 per boundary",
    )
    save_file({**directions, "calibration": calibration}, path, metadata={"experiment": json.dumps(details)})
    path.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Saved directions and calibration to {path}", flush=True)


def conditions(cfg, vectors):
    for steps in cfg["depths"]:
        yield dict(T=steps, j=None, alpha=0, method="baseline", scaling=None), None
        if steps not in cfg["steer_depths"]:
            continue
        fractions = cfg["boundary_fractions"]
        for j in sorted({round(steps * f) for f in fractions}):
            if not 0 <= j <= steps:
                raise ValueError("Boundary fractions must be in [0, 1]")
            for method, scale, alpha in itertools.product(cfg["methods"], cfg["scaling"], cfg["alphas"]):
                if not alpha:
                    continue
                if method.startswith("random:") and scale not in cfg.get("control_scaling", cfg["scaling"]):
                    continue
                if method == "fixed":
                    direction = vectors[str(cfg["reference_depth"])]
                elif method == "matched":
                    if j == 0:
                        continue
                    direction = vectors[str(j)]
                elif method.startswith("random:"):
                    g = torch.Generator().manual_seed(int(method.split(":")[1]))
                    width = vectors[str(cfg["reference_depth"])].numel()
                    direction, _ = unit(torch.randn(width, generator=g))
                else:
                    raise ValueError(f"Unknown method {method}")
                if scale == "relative":
                    norm = vectors["calibration"][j].item()
                elif scale == "absolute":
                    norm = vectors["calibration"][cfg["absolute_norm_depth"]].item()
                else:
                    raise ValueError(f"Unknown scaling policy {scale}")
                magnitude = alpha * norm
                condition = dict(
                    T=steps, j=j, alpha=alpha, method=method, scaling=scale,
                    signed_norm=magnitude, relative_norm=magnitude / vectors["calibration"][j].item(),
                )
                yield condition, BoundaryIntervention(j, direction, magnitude)


def choice_score(model, tokenizer, ids, item, steps, seed, control, trace=False):
    labels = item["labels"]
    token_ids = []
    for label in labels:
        full = encode(model, tokenizer, item["prompt"] + label)
        if full.shape[1] != ids.shape[1] + 1 or not torch.equal(full[:, :-1], ids):
            raise ValueError(f"{item['id']}: label {label!r} is not a one-token continuation")
        token_ids.append(full[0, -1].item())
    if len(set(token_ids)) != len(token_ids) or not 0 <= item["target"] < len(labels):
        raise ValueError(f"{item['id']}: invalid labels or target")

    if trace and control is not None:
        base, base_states = measure(model, ids, steps, seed)
        logits, steered_states = measure(model, ids, steps, seed, control)
        retention = []
        initial = (steered_states[control.boundary][1] - base_states[control.boundary][0]).norm()
        for k in range(control.boundary, steps + 1):
            before, after = steered_states[k]
            delta = after - base_states[k][0]
            norm = delta.norm()
            projection = delta.dot(control.direction)
            retention.append(dict(k=k, norm=norm.item(), pre_norm=(before - base_states[k][0]).norm().item(),
                                  retention_norm=(norm / initial).item() if initial else None,
                                  retention_direction=(projection / initial).item() if initial else None,
                                  cosine=(projection / norm).item() if norm else None))
        log_p, log_q = base.log_softmax(-1), logits.log_softmax(-1)
        details = dict(retention=retention, kl_base_to_steered=(log_p.exp() * (log_p - log_q)).sum().item())
    else:
        logits = forward(model, ids, steps, seed, control)
        details = {}
    scores = logits[token_ids].cpu()
    target = item["target"]
    others = torch.cat((scores[:target], scores[target + 1:]))
    return dict(**details, accuracy=int(scores.argmax().item() == target),
                margin=(scores[target] - others.logsumexp(0)).item(), label_logits=scores.tolist())


def numeric_answer(text, fallback=False):
    matches = re.findall(r"####\s*([+-]?\d[\d,]*(?:\.\d+)?)", text)
    if not matches and fallback:
        matches = re.findall(r"(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?", text)
    return matches[-1].replace(",", "") if matches else None


def shard_path(path, shards, index):
    if not 0 <= index < shards:
        raise ValueError("shard-index must be in [0, shards)")
    if shards == 1:
        return path
    return path.with_name(f"{path.stem}.shard-{index:03d}-of-{shards:03d}{path.suffix}")


def evaluate(model, tokenizer, config_path, shards=1, shard_index=0):
    cfg, root, splits, hashes = inputs(config_path)
    path = shard_path(root / cfg["output"], shards, shard_index)
    items = splits["evaluation"][shard_index::shards]
    if not items:
        raise ValueError("Each shard needs at least one evaluation item")
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors_path = root / cfg["vectors"]
    vectors = {}
    if cfg["steer_depths"]:
        with safe_open(vectors_path, framework="pt", device="cpu") as source:
            provenance = json.loads(source.metadata()["experiment"])
            environment = metadata(model)
            for field in ("model_revision", "dtype", "device"):
                if provenance[field] != environment[field]:
                    raise ValueError(f"Vector extraction and evaluation disagree on {field}")
            for split in ("contrast", "calibration"):
                if provenance["hashes"][split] != hashes[split]:
                    raise ValueError(f"Vector artifact does not match the {split} split")
            vectors = {key: source.get_tensor(key) for key in source.keys()}
    meta = dict(model=metadata(model), hashes=hashes, config=cfg, vectors=digest(vectors_path) if vectors else None)
    if shards > 1:
        meta["shard"] = dict(count=shards, index=shard_index)
    manifest = path.with_suffix(".manifest.json")
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Resume requires the original config, inputs, vectors, and environment")
    if path.exists() and not manifest.exists():
        raise ValueError("Missing manifest for existing results")
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    done = set()
    if path.exists():
        # Recover a trailing write interrupted before the full JSON record reached disk.
        with path.open("rb+") as source:
            while line := source.readline():
                if not line.endswith(b"\n"):
                    source.truncate(source.tell() - len(line))
                    break
                done.add(json.loads(line)["key"])
    with path.open("a", buffering=1) as sink:
        for condition, control in conditions(cfg, vectors):
            for item, seed in itertools.product(items, cfg["seeds"]):
                if control is not None and item["task"] not in cfg.get("steer_tasks", [item["task"]]):
                    continue
                key = json.dumps([condition, item["id"], seed], sort_keys=True)
                if key in done:
                    continue
                ids = encode(model, tokenizer, item["prompt"])
                if item["task"] == "gsm8k":
                    from decimal import Decimal
                    tokens = generate(model, tokenizer, ids, condition["T"], seed, cfg["max_new_tokens"], control)
                    completion = tokenizer.decode(tokens, skip_special_tokens=True)
                    guess = numeric_answer(completion, cfg.get("number_fallback", False))
                    metrics = dict(completion=completion, guess=guess, parse_failure=guess is None,
                                   accuracy=int(guess is not None and Decimal(guess) == Decimal(item["answer"])))
                else:
                    metrics = choice_score(model, tokenizer, ids, item, condition["T"], seed, control,
                                           item["id"] in cfg.get("trace_ids", []))
                row = dict(key=key, id=item["id"], task=item["task"], seed=seed, **condition, **metrics)
                sink.write(json.dumps(row, allow_nan=False) + "\n")
            print(condition, flush=True)
    if shards > 1:
        path.with_suffix(".done").touch()
