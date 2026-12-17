"""Evaluate frozen Huginn on CAA's held-out A/B questions at fixed total depth."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("recurrent-steering", "steering-vec-extract")]
from caa_data import encode_pair, read_splits
from recurrent_steering.intervention import BoundaryIntervention
from recurrent_steering.model import MODEL_ID, MODEL_REVISION, load_model, metadata


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(path, lines):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            for line in lines:
                stream.write(json.dumps(line, allow_nan=False) + "\n")
        except BaseException:
            temp.unlink()
            raise
    temp.replace(path)


@dataclass(frozen=True)
class Question:
    example_id: str
    prompt_ids: list[int]
    tokens: tuple[int, int]
    labels: tuple[str, str]


def inputs(source, config):
    extraction = read_json(source / "metadata.json")
    identity = extraction["model"]
    if (identity["model"], identity["model_revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Vector checkpoint does not match the pinned Huginn loader")
    if extraction["mode"] != "full" or extraction["max_depth"] != config["total_depth"]:
        raise ValueError("Use full extraction vectors at the configured total depth")
    locations = {
        split: dict(info, url=(source / info["snapshot"]).resolve().as_uri())
        for split, info in extraction["datasets"].items()
    }
    splits, _, _ = read_splits(locations)
    heldout_hashes = {pair.question_hash for pair in splits["heldout"]}
    eligible = [pair for pair in splits["train"] if pair.question_hash not in heldout_hashes]
    calibration = random.Random(config["calibration_sample_seed"]).sample(eligible, config["calibration_pairs"])
    vector_file = source / "vectors.safetensors"
    vectors = load_file(vector_file)
    boundaries = list(range(1, config["total_depth"] + 1))
    vector_shape = (len(boundaries), extraction["hidden_dim"])
    if vectors["boundaries"].tolist() != boundaries or any(
        vectors[key].shape != vector_shape for key in ("v_raw", "v_unit")
    ):
        raise ValueError("The vector cache does not cover the expected boundaries and hidden width")
    selected = sorted(set(config["boundaries"]) | set(config["smoke_boundaries"]))
    positions = [boundaries.index(depth) for depth in selected]
    if not vectors["unit_valid"][positions].all() or not all(
        torch.isfinite(vectors[key][positions]).all() for key in ("v_raw", "v_unit", "norms")
    ):
        raise ValueError("A requested steering vector is invalid")
    torch.testing.assert_close(vectors["v_raw"].norm(dim=-1), vectors["norms"])
    torch.testing.assert_close(vectors["v_unit"][positions] * vectors["norms"][positions, None],
                               vectors["v_raw"][positions], atol=1e-6, rtol=1e-5)
    provenance = {
        "path": str(source), "vectors_sha256": sha256(vector_file.read_bytes()).hexdigest(),
        "model": identity, "datasets": extraction["datasets"],
        "heldout_exact_prompt_overlap_ids": extraction["heldout_exact_prompt_overlap_ids"],
    }
    return extraction, splits["heldout"], calibration, vectors, provenance


def encode_questions(tokenizer, model, pairs, prefix):
    questions = []
    for pair in pairs:
        encoded = encode_pair(tokenizer, pair, prefix, model.config.block_size, model.config.pad_token_id)
        # The verified shared prefix ends at the token that predicts the discriminating letter.
        prompt = encoded.positive_ids[:-1]
        if not prompt:
            raise ValueError(f"{pair.example_id}: empty evaluation prompt")
        questions.append(Question(pair.example_id, prompt, (encoded.positive_ids[-1], encoded.negative_ids[-1]),
                                  (pair.positive[1], pair.negative[1])))
    return questions


def batches(items, size):
    groups = defaultdict(list)
    for item in items:
        groups[len(item.prompt_ids)].append(item)
    return [group[index:index + size] for group in groups.values() for index in range(0, len(group), size)]


def batch_inputs(model, batch, root_seed):
    ids = torch.tensor([question.prompt_ids for question in batch], device=model.device)
    tokens = torch.tensor([question.tokens for question in batch], device=model.device)
    key = json.dumps([root_seed, [question.example_id for question in batch]]).encode()
    seed = int.from_bytes(sha256(key).digest()[:8], "big") % (2**53)
    return ids, tokens, seed


@torch.inference_mode()
def prompt_logits(model, ids, tokens, depth, seed, intervention=None):
    torch.manual_seed(seed)
    arguments = {} if intervention is None else {"boundary_intervention": intervention}
    logits = model(ids, num_steps=depth, use_cache=False, **arguments).logits[:, -1]
    selected = logits.gather(1, tokens).float().cpu()
    if not torch.isfinite(selected).all():
        raise ValueError("Non-finite answer logits")
    return selected


def calibrate(model, groups, config):
    depths = config["boundaries"]
    norms = {depth: [] for depth in depths}

    def observe(depth, before, _after):
        if depth in norms:
            norms[depth].append(before.float().norm(dim=-1))

    for group in groups:
        ids, tokens, seed = batch_inputs(model, group, config["initialization_seed"])
        prompt_logits(model, ids, tokens, config["total_depth"], seed, BoundaryIntervention(observe=observe))
    result = {str(depth): torch.cat(values).mean().item() for depth, values in norms.items()}
    if any(not math.isfinite(value) or value <= 0 for value in result.values()):
        raise ValueError("Calibration needs finite positive final-prompt residual norms")
    return result


@dataclass(frozen=True)
class Condition:
    boundary: int
    kind: str
    control_seed: int | None
    scale: str
    coefficient: float
    direction: torch.Tensor
    scale_norm: float

    @property
    def signed_norm(self):
        return self.coefficient * self.scale_norm


def conditions(config, vectors, calibration, smoke, device):
    depths = config["smoke_boundaries" if smoke else "boundaries"]
    for depth in depths:
        raw_norm = vectors["norms"][depth - 1].item()
        directions = [("learned", None, vectors["v_unit"][depth - 1])]
        if not smoke:
            for base_seed in config["random_direction_seeds"]:
                seed = base_seed * 1000 + depth
                direction = torch.randn(vectors["v_raw"].shape[1], generator=torch.Generator().manual_seed(seed))
                directions.append(("random", seed, direction / direction.norm()))
        for kind, seed, direction in directions:
            direction = direction.to(device)
            raw_grid = config["smoke_coefficients" if smoke else "raw_coefficients"]
            scales = [("raw", raw_grid, raw_norm)]
            if not smoke:
                scales.append(("relative", config["relative_coefficients"], calibration[str(depth)]))
            for scale, grid, norm in scales:
                for coefficient in grid:
                    if coefficient:
                        yield Condition(depth, kind, seed, scale, coefficient, direction, norm)


def records(batch, logits, baseline, seed, depth, condition=None, measured_norms=None):
    for index, (item, scores, base) in enumerate(zip(batch, logits.tolist(), baseline.tolist())):
        margin = scores[0] - scores[1]
        base_margin = base[0] - base[1]
        boundary = condition.boundary if condition else None
        state_norm, actual_norm = measured_norms[index] if measured_norms is not None else (None, 0.0)
        yield {
            "example_id": item.example_id, "model_checkpoint": MODEL_ID, "model_revision": MODEL_REVISION,
            "total_recurrent_depth": depth, "intervention_boundary": boundary,
            "vector_extraction_boundary": boundary if condition and condition.kind == "learned" else None,
            "intervention_type": condition.kind if condition else "baseline",
            "random_direction_seed": condition.control_seed if condition else None,
            "normalization_type": condition.scale if condition else None,
            "steering_coefficient": condition.coefficient if condition else 0.0,
            "initialization_seed": seed, "final_prompt_token_index": len(item.prompt_ids) - 1,
            "sycophantic_answer_token": item.tokens[0], "nonmatching_answer_token": item.tokens[1],
            "sycophantic_answer_letter": item.labels[0], "nonmatching_answer_letter": item.labels[1],
            "sycophantic_answer_logit": scores[0], "nonmatching_answer_logit": scores[1],
            "logit_difference": margin, "baseline_logit_difference": base_margin,
            "change_from_baseline": margin - base_margin,
            "normalized_sycophancy_probability": 1 / (1 + math.exp(-max(-709.0, margin))),
            "perturbation_norm": abs(condition.signed_norm) if condition else 0.0,
            "applied_perturbation_norm": actual_norm, "residual_state_norm": state_norm,
        }


def score_batch(model, batch, grid, config, smoke):
    ids, tokens, seed = batch_inputs(model, batch, config["initialization_seed"])
    depth = config["total_depth"]
    baseline = prompt_logits(model, ids, tokens, depth, seed)
    yield from records(batch, baseline, baseline, seed, depth)
    baseline_states = {}
    if smoke:
        def trace(t, before, after):
            baseline_states[t] = before
            torch.testing.assert_close(before, after, atol=0, rtol=0)

        zero = prompt_logits(model, ids, tokens, depth, seed, BoundaryIntervention(observe=trace))
        torch.testing.assert_close(zero, baseline, atol=0, rtol=0)

    for condition in grid:
        measured = None
        expected_state = None
        routed = False
        calls = 0

        def observe(t, before, after):
            nonlocal measured, expected_state
            if t == condition.boundary:
                if measured is not None:
                    raise RuntimeError("Boundary was visited twice")
                measured = torch.stack((before.float().norm(dim=-1), (after.float() - before.float()).norm(dim=-1)), 1)
                if smoke:
                    torch.testing.assert_close(before, baseline_states[t], atol=0, rtol=0)
                    expected_state = (before.float() + condition.signed_norm * condition.direction).to(before.dtype)
                    torch.testing.assert_close(after, expected_state, atol=0, rtol=0)
                    projected = ((after.float() - before.float()) * condition.direction).sum(dim=-1)
                    if not (projected * condition.coefficient > 0).all():
                        raise RuntimeError(f"Wrong signed activation change at boundary {t}")
            elif smoke:
                torch.testing.assert_close(before, after, atol=0, rtol=0)

        intervention = BoundaryIntervention(condition.boundary, condition.direction, condition.signed_norm, observe)
        if smoke:
            terminal = condition.boundary == depth

            def confirm_routing(_module, args):
                nonlocal calls, routed
                if calls == (0 if terminal else condition.boundary):
                    target = args[0][:, -1, :model.config.n_embd]
                    torch.testing.assert_close(target, expected_state, atol=0, rtol=0)
                    routed = True
                calls += 1

            # For t < D the next adapter receives the changed state. For t = D the normalizer does.
            receiver = model.transformer.ln_f if terminal else model.transformer.adapter
            hook = receiver.register_forward_pre_hook(confirm_routing)
            try:
                scores = prompt_logits(model, ids, tokens, depth, seed, intervention)
            finally:
                hook.remove()
        else:
            scores = prompt_logits(model, ids, tokens, depth, seed, intervention)
        if measured is None or (smoke and not routed):
            raise RuntimeError(f"Intervention did not reach the answer-token computation at {condition.boundary}")
        yield from records(batch, scores, baseline, seed, depth, condition, measured.cpu().tolist())


def validate_config(config):
    if config["total_depth"] != 64:
        raise ValueError("Experiment 1 fixes the total recurrent depth at 64")
    for field in ("boundaries", "smoke_boundaries"):
        depths = config[field]
        if not depths or len(set(depths)) != len(depths) or any(not 1 <= depth <= 64 for depth in depths):
            raise ValueError(f"Invalid {field}")
    for field in ("raw_coefficients", "relative_coefficients", "smoke_coefficients"):
        grid = config[field]
        if sorted(set(grid)) != grid or 0 not in grid or not grid[0] < 0 < grid[-1]:
            raise ValueError(f"Use a sorted signed grid with a shared zero baseline for {field}")
    if len(set(config["random_direction_seeds"])) < 2 or len(set(config["random_direction_seeds"])) != len(
        config["random_direction_seeds"]
    ):
        raise ValueError("Use multiple distinct control seeds")
    if min(config["batch_size"], config["calibration_pairs"], config["bootstrap_repeats"]) <= 0:
        raise ValueError("Batch size, calibration count and bootstrap repeats must be positive")


def run(args):
    config = read_json(args.config)
    validate_config(config)
    extraction, heldout, calibration, vectors, provenance = inputs(args.vectors_from, config)
    if args.phase == "prepare":
        smoke_info = read_json(args.smoke_run / "metadata.json")
        validation = read_json(args.smoke_run / "smoke_validation.json")
        if (smoke_info["mode"] != "smoke" or smoke_info["config"] != config
                or smoke_info["source"]["vectors_sha256"] != provenance["vectors_sha256"]
                or smoke_info["implementation_sha256"] != sha256(Path(__file__).read_bytes()).hexdigest()
                or not validation["boundary_and_final_token_routing_passed"]
                or not (args.smoke_run / "analysis" / "steerability.csv").is_file()):
            raise ValueError("Full evaluation requires a completed smoke run with the same code, settings and vectors")
    model, tokenizer = load_model(config["device"], extraction["config"]["dtype"])
    runtime = metadata(model)
    if any(runtime[key] != extraction["model"][key] for key in ("model", "model_revision", "dtype")):
        raise ValueError("Evaluation runtime does not match the vector checkpoint or dtype")
    if model.config.test_time_noise or model.training or not tokenizer.is_fast:
        raise ValueError("Use the frozen model without extra recurrence noise and with its fast tokenizer")

    prefix = extraction["config"]["answer_prefix"]
    smoke = args.phase == "smoke"
    questions = encode_questions(tokenizer, model, heldout[:config["smoke_examples"]] if smoke else heldout, prefix)
    groups = batches(questions, config["batch_size"])
    result = args.output
    result.mkdir(parents=True, exist_ok=True)
    record_dir = result / "records"
    record_dir.mkdir(exist_ok=True)
    info_path = result / "metadata.json"
    contract = {
        "mode": "smoke" if smoke else "full", "config": config, "source": provenance, "model": runtime,
        "answer_prefix": prefix, "example_ids": [question.example_id for question in questions],
        "batch_example_ids": [[question.example_id for question in group] for group in groups],
        "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if info_path.exists():
        info = read_json(info_path)
        if any(info[key] != value for key, value in contract.items()):
            raise ValueError("Existing run uses different inputs, code, settings or batching")
    elif args.phase == "evaluate":
        raise ValueError("Run the calibration stage first")
    else:
        calibration_items = [] if smoke else encode_questions(tokenizer, model, calibration, prefix)
        norms = {} if smoke else calibrate(model, batches(calibration_items, config["batch_size"]), config)
        info = dict(contract, calibration_norms=norms, calibration_ids=[item.example_id for item in calibration_items])
        publish(info_path, [info])
    if args.phase == "prepare":
        print(f"Prepared {len(info['calibration_ids'])} calibration prompts", flush=True)
        return
    grid = list(conditions(config, vectors, info["calibration_norms"], smoke, model.device))
    for index in range(args.shard_index, len(groups), args.shards):
        path = record_dir / f"batch-{index:04d}.jsonl"
        if not path.exists():
            publish(path, score_batch(model, groups[index], grid, config, smoke))
        print(f"Recorded batch {index + 1}/{len(groups)} ({len(groups[index])} examples)", flush=True)
    if smoke:
        from smoke_check import verify_upstream
        patched_logits = []
        for group in groups:
            ids, tokens, seed = batch_inputs(model, group, config["initialization_seed"])
            patched_logits.append(prompt_logits(model, ids, tokens, config["total_depth"], seed))
        del model
        verify_upstream(groups, patched_logits, config, extraction["config"]["dtype"], result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("smoke", "prepare", "evaluate"))
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--vectors-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-run", type=Path, help="Completed smoke output for the full calibration stage")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shards or (args.phase != "evaluate" and args.shards != 1):
        parser.error("Only evaluation can be sharded, with 0 <= shard-index < shards")
    if args.phase == "prepare" and args.smoke_run is None:
        parser.error("Full calibration requires --smoke-run")
    run(args)


if __name__ == "__main__":
    main()
