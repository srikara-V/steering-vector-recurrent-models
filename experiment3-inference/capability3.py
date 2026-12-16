"""Lock operating points and measure paired capabilities across total depths."""

import argparse
from collections import Counter
import math
from pathlib import Path
from time import perf_counter

from study import baseline, check, depths, require_grid, vector_bank
from architecture import vectors_for
from behavior3 import record_path, registry, score_vectors, sync
from common import MODEL_ID, MODEL_REVISION, code_fingerprint, digest, jsonl, publish, read, seed_for
from protocols import score
from recurrent_steering.model import load_model


PANELS = dict(scaling="scaling", screen="screen", refinement="screen", confirmation="capability-confirmation")


def capability_conditions(work, stage, selected, cfg):
    if stage == "scaling":
        if selected:
            raise ValueError("The scaling stage uses only the unsteered depth axis")
        return [baseline(d) for d in depths(cfg)]
    available = registry(work, cfg)
    if not (work / "reports/scaling/metrics.csv").exists():
        raise ValueError("Complete and summarize unsteered capability scaling first")
    if len(set(selected)) != len(selected) or any(name not in available for name in selected):
        raise ValueError("Use unique intervention IDs from the locked behavioral registry")
    if stage in ("refinement", "confirmation") and not selected:
        raise ValueError(f"{stage} requires explicitly selected operating points")
    if stage in ("refinement", "confirmation") and not (work / "reports/screen/metrics.csv").exists():
        raise ValueError("Complete and summarize the capability screen first")
    if stage == "confirmation":
        prior = set()
        for previous in ("screen", "refinement"):
            path = work / "capability" / previous / "metadata.json"
            if path.exists() and (work / "reports" / previous / "metrics.csv").exists():
                prior.update(item["id"] for item in read(path)["conditions"])
        if not set(selected) <= prior:
            raise ValueError("Confirmation may use only operating points evaluated during discovery")
    counts = Counter((item["target_type"], item["target"]) for item in available.values()
                     if item["kind"] == "learned" and item["target"] is not None)
    if not selected:
        for depth in cfg["screen_depths"]:
            candidates = [item for item in available.values() if item["depth"] == depth and item["kind"] == "learned"]
            anchor = [item for item in candidates if item["family"] == "sweep"
                      and ((item["normalization"] == "raw" and item["coefficient"] == cfg["anchor_alpha"]
                            and (item["final"] or item["boundary"] in cfg["screen_fixed_boundaries"]))
                           or (item["normalization"] == "relative" and item["coefficient"] == cfg["anchor_rho"]
                               and 0.5 in item["relative_fractions"]))]
            selected.extend(item["id"] for item in anchor)
            for target in cfg["behavior_targets"]:
                matched = [item for item in candidates if item["target_type"] == "reduction" and item["target"] == target]
                if matched and counts["reduction", target] >= cfg["minimum_cells_per_target"]:
                    best = min(matched, key=lambda item: (abs(item["calibration_effect"] - target), abs(item["signed_norm"])))
                    selected.append(best["id"])
    chosen = {name for name in selected if available[name]["kind"] != "baseline"}
    for name in tuple(chosen):
        condition = available[name]
        if condition["kind"] == "transfer":
            matching = [item["id"] for item in available.values() if item["family"] == "sweep"
                        and item["depth"] == condition["depth"] and item["boundary"] == condition["boundary"]
                        and item["coefficient"] == condition["coefficient"] and item["normalization"] == condition["normalization"]]
            chosen.update(matching)
        if condition.get("parent_id"):
            chosen.add(condition["parent_id"])
        if condition["target"] is not None and counts[condition["target_type"], condition["target"]] < cfg["minimum_cells_per_target"]:
            raise ValueError(f"No shared calibration target for {name}")
    if not chosen:
        raise ValueError("No interventions were selected for this capability stage")
    if stage != "confirmation":
        chosen.update(item["id"] for item in available.values() if item.get("parent_id") in chosen)
    elif not chosen <= prior:
        raise ValueError("Any transfer reference also has to be evaluated during discovery")
    conditions = [available[name] for name in sorted(chosen)]
    return [*(baseline(d) for d in sorted({item["depth"] for item in conditions})), *conditions]


def lock(work, source, stage, selected):
    info = check(work, source)
    cfg = info["config"]
    conditions = capability_conditions(work, stage, list(selected), cfg)
    if stage != "scaling":
        for item in conditions:
            if not record_path(work, "discovery", item["id"]).is_file():
                raise ValueError(f"Discovery behavior results are missing: {item['id']}")
    path = work / "capability" / stage / "metadata.json"
    roots = cfg["initialization_seeds"] if stage == "confirmation" else cfg["initialization_seeds"][:1]
    meta = dict(stage=stage, study_sha256=digest(work / "study.json"), conditions=conditions, root_seeds=roots,
                panel=PANELS[stage], count=info["panels"][PANELS[stage]]["count"], config=cfg)
    if path.exists() and read(path) != meta:
        raise ValueError("This stage is already locked with different operating points")
    if not path.exists():
        publish(path, meta)
    print(f"Locked {len(conditions)} operating points on {meta['count']} questions for {stage}", flush=True)


def timed_score(model, tokenizer, item, cfg, seed, condition, vectors, demonstrations):
    forwarded = 0

    def observe(_model, args, kwargs):
        nonlocal forwarded
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if ids is not None:
            forwarded += ids.numel()

    handle = model.register_forward_pre_hook(observe, with_kwargs=True)
    sync(model.device)
    start = perf_counter()
    try:
        metrics = score(model, tokenizer, item, cfg, seed, condition, vectors, demonstrations)
        sync(model.device)
        elapsed = perf_counter() - start
    finally:
        handle.remove()
    basis, count = "forwarded input tokens", forwarded
    if item["benchmark"] == "gsm8k":
        basis, count = "generated tokens", metrics["generation_length"]
    elif item["benchmark"] == "wiki":
        basis, count = "scored next-token predictions", metrics["token_count"]
    return dict(metrics=metrics, elapsed=elapsed, forwarded=forwarded,
                throughput=count / elapsed, throughput_basis=basis, reused=False)


def item_name(item, seed):
    return f"{seed_for(seed, item['id']):013x}.json"


def cache_path(work, depth, item, root):
    return work / "baselines" / f"d{depth}" / item["benchmark"] / item_name(item, root)


def try_exp2(exp2, info, item, root, seed):
    path = exp2 / "baselines" / item["benchmark"] / item_name(item, root)
    if not path.is_file():
        return None
    prior = read(path)
    contract = prior["contract"]
    if (contract["example_id"] == item["id"] and contract["seed"] == seed and contract["root_seed"] == root
            and contract["code"] == code_fingerprint()
            and contract["benchmark_data_sha256"] == info["experiment2_data_sha256"]):
        return dict(metrics=prior["score"], elapsed=None, forwarded=None, throughput=None,
                    throughput_basis=None, reused=True)
    return None


def behavior_means(work, stage, conditions):
    split = "confirmation" if stage == "confirmation" else "discovery"
    result = {}
    for condition in conditions:
        rows = jsonl(record_path(work, split, condition["id"]))
        if not rows:
            raise ValueError(f"Empty {split} behavioral results")
        result[condition["id"]] = {
            key: sum(row[key] for row in rows) / len(rows)
            for key in ("baseline_behavioral_propensity", "steered_behavioral_propensity", "behavioral_effectiveness")
        }
    return result


def point_record(item, root, seed, condition, base, evaluated, behavior):
    b, e = base["metrics"], evaluated["metrics"]
    if item["benchmark"] == "wiki":
        base_score = b["negative_log_likelihood"] / b["token_count"]
        score_value = e["negative_log_likelihood"] / e["token_count"]
        loss, retention = score_value - base_score, math.exp(base_score - score_value)
    else:
        base_score, score_value = float(b["correct"]), float(e["correct"])
        loss = 100 * (base_score - score_value)
        retention = score_value / base_score if base_score else None
    depth, t = condition["depth"], condition["boundary"]
    return dict(
        example_id=item["id"], benchmark=item["benchmark"], benchmark_subject=item["subject"], ground_truth_answer=item["answer"],
        condition_id=condition["id"], model_checkpoint=MODEL_ID, model_revision=MODEL_REVISION, total_recurrent_depth=depth,
        intervention_boundary=t, post_intervention_depth=condition["post_depth"], relative_intervention_position=t / depth if t is not None else None,
        vector_extraction_boundary=condition["extraction_boundary"], intervention_type=condition["kind"],
        normalization_type=condition["normalization"], steering_coefficient=condition["coefficient"],
        normalized_intervention_magnitude=condition["normalized_magnitude"], root_initialization_seed=root,
        initialization_seed=seed, behavioral_effectiveness_target=condition["target"],
        behavioral_target_type=condition["target_type"], **behavior,
        baseline_prediction=b["prediction"], steered_prediction=e["prediction"], baseline_correct=b["correct"],
        steered_correct=e["correct"], baseline_answer_score=b.get("answer_score"), steered_answer_score=e.get("answer_score"),
        baseline_capability_score=base_score, steered_capability_score=score_value, capability_degradation=loss,
        capability_retention=retention, perturbation_norm=abs(condition["signed_norm"]), residual_state_norm=e["residual_state_norm"],
        original_direction_alignment=None, local_semantic_alignment=None, inference_latency=evaluated["elapsed"],
        generated_token_count=e.get("generation_length", 0), achieved_token_throughput=evaluated["throughput"],
        throughput_basis=evaluated["throughput_basis"], forwarded_input_token_count=evaluated["forwarded"],
        baseline_reused_from_experiment2=base["reused"], baseline_inference_latency=base["elapsed"],
        token_count=e.get("token_count"), baseline_negative_log_likelihood=b.get("negative_log_likelihood"),
        steered_negative_log_likelihood=e.get("negative_log_likelihood"),
        generation_length=e.get("generation_length"), answer_extraction_valid=e.get("answer_extraction_valid"),
        baseline_metrics=b, steered_metrics=e,
    )


def evaluate(work, exp2, source, stage, shard_index, shards, baseline_only):
    info = check(work, source)
    if digest(exp2 / "data/metadata.json") != info["experiment2_data_sha256"]:
        raise ValueError("Experiment 2 source changed after study preparation")
    cfg = info["config"]
    output = work / "capability" / stage
    meta = read(output / "metadata.json")
    if meta["study_sha256"] != digest(work / "study.json"):
        raise ValueError("Capability stage belongs to a different study")
    panel = require_grid(work, meta["panel"])
    rows = panel[shard_index::shards]
    if not rows:
        return
    conditions = meta["conditions"]
    conditions_by_depth = {d: [item for item in conditions if item["depth"] == d]
                           for d in {item["depth"] for item in conditions}}
    depth_order = sorted(conditions_by_depth)
    if not baseline_only and any(not cache_path(work, depth, item, root).exists()
                                 for item in panel for root in meta["root_seeds"] for depth in depth_order):
        raise ValueError("Finish the same-depth baseline cache before scoring interventions")
    behavior = behavior_means(work, stage, conditions) if not baseline_only else {}
    demo_path = work / "data/gsm8k-demonstrations.json"
    if digest(demo_path) != info["local_demonstration_sha256"]:
        raise ValueError("Locked GSM8K demonstrations changed")
    demonstrations = read(demo_path)
    shared = vector_bank(source, info)
    model, tokenizer = load_model(cfg["device"], info["dtype"])
    if model.training or model.config.test_time_noise:
        raise ValueError("Capability evaluation requires deterministic settings aside from the paired initialization")
    for d in depth_order:
        scoring = dict(info["experiment2_config"], total_depth=d, device=cfg["device"])
        prior = baseline(d)
        bank = vectors_for(work, d, shared) if not baseline_only and any(c["boundary"] is not None for c in conditions_by_depth[d]) else shared
        for item in rows:
            for root in meta["root_seeds"]:
                seed = seed_for(root, item["id"])
                path = cache_path(work, d, item, root)
                if baseline_only:
                    if path.exists():
                        continue
                    measured = try_exp2(exp2, info, item, root, seed) if d == 64 else None
                    if measured is None:
                        measured = timed_score(model, tokenizer, item, scoring, seed, prior, bank, demonstrations)
                    publish(path, dict(study_sha256=meta["study_sha256"], result=measured))
                    print(f"{stage}: cached D={d} baseline for {item['id']} seed {root}", flush=True)
                    continue
                destination = output / "records" / f"d{d}-{item_name(item, root)}l"
                if destination.exists():
                    continue
                previous = read(path)
                if previous["study_sha256"] != meta["study_sha256"]:
                    raise ValueError("Cached baseline came from a different study")
                base = previous["result"]
                results, memo = [], {}
                for condition in conditions_by_depth[d]:
                    if condition["kind"] == "baseline":
                        evaluated = base
                    else:
                        key = (condition["boundary"], condition["kind"], round(condition["signed_norm"], 12),
                               condition["extraction_boundary"], condition["random_seed"])
                        if key not in memo:
                            memo[key] = timed_score(model, tokenizer, item, scoring, seed, condition,
                                                    score_vectors(condition, bank, shared), demonstrations)
                        evaluated = memo[key]
                    results.append(point_record(item, root, seed, condition, base, evaluated, behavior[condition["id"]]))
                publish(destination, results, lines=True)
                print(f"{stage}: completed D={d}, {item['id']} seed {root}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "baseline", "score"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--experiment2", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--stage", choices=tuple(PANELS), required=True)
    parser.add_argument("--select", action="append", default=[])
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shards:
        parser.error("Expected 0 <= shard-index < shards")
    if args.phase == "plan":
        lock(args.work, args.extraction, args.stage, args.select)
    else:
        evaluate(args.work, args.experiment2, args.extraction, args.stage, args.shard_index, args.shards,
                 baseline_only=args.phase == "baseline")
