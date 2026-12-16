"""Lock capability stage conditions and evaluate paired, resumable benchmark shards."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from common import (BASELINE, HERE, MODEL_ID, MODEL_REVISION, assert_data, code_fingerprint, digest, jsonl,
                    load_vectors, publish, read, seed_for, settings)
from protocols import score
from recurrent_steering.model import load_model


def locked_inputs(work, source, cfg):
    data = assert_data(work, cfg)
    plan = read(work / "behavior-plan.json")
    test = read(work / "behavior-test.json")
    contract = plan["contract"]
    if (contract["config"] != cfg or test["plan_sha256"] != digest(work / "behavior-plan.json")
            or contract["data_sha256"] != digest(work / "data/metadata.json")
            or contract["vectors_sha256"] != digest(source / "vectors.safetensors")
            or contract["code"] != code_fingerprint("common.py", "prepare.py", "protocols.py", "behavior.py")
            or data["extraction_metadata_sha256"] != digest(source / "metadata.json")):
        raise ValueError("The behavior plan, independent verification, data and vector files must agree")
    return data, plan, test


def conditions_for(stage, plan, selected, work, cfg):
    all_conditions = {item["id"]: item for item in plan["conditions"]}
    if stage == "smoke":
        return [all_conditions[key] for key in plan["smoke"]], {}
    if not (work / "capability/smoke/analysis/summary.json").is_file():
        raise ValueError("The capability smoke test and parser validation must finish first")
    matched = {name: item for name, item in all_conditions.items()
               if item["kind"] == "learned" and item["family"] in ("matched-effect", "matched-magnitude")}
    if stage == "coarse":
        if selected:
            raise ValueError("The coarse boundary subset is determined by the locked calibration plan")
        feasible = Counter(item["boundary"] for item in matched.values() if item["family"] == "matched-effect")
        depths = sorted(feasible, key=lambda t: (-feasible[t], t))[:cfg["coarse_boundaries"]]
        ids = {name for name, item in matched.items() if item["boundary"] in depths}
        reasons = {
            str(t): "No shared target met on calibration" if t not in feasible
            else "Outside the prespecified coarse boundary budget"
            for t in cfg["boundaries"] if t not in depths
        }
    else:
        prior_stage = "coarse" if stage == "expanded" else "expanded"
        prior = work / "capability" / prior_stage
        if not (prior / "analysis/summary.json").is_file():
            raise ValueError(f"Finish {prior_stage} evaluation and analysis before {stage}")
        if not selected or set(selected) - matched.keys():
            raise ValueError(f"Supply locked learned condition IDs for {stage}")
        ids = set(selected)
        depths = {matched[name]["boundary"] for name in ids}
        prior_ids = {item["id"] for item in read(prior / "metadata.json")["conditions"]}
        if not ids <= prior_ids:
            raise ValueError(f"{stage} choices must come from evaluated {prior_stage} conditions")
        reasons = {str(t): f"No condition at this boundary was selected for {stage}"
                   for t in cfg["boundaries"] if t not in depths}
    return [item for item in all_conditions.values()
            if item["id"] in ids or item.get("parent_id") in ids or item["kind"] in ("baseline", "prompt")], reasons


def plan_stage(work, source, stage, selected, cfg):
    data, behavior_plan, verified = locked_inputs(work, source, cfg)
    conditions, excluded = conditions_for(stage, behavior_plan, selected, work, cfg)
    if not conditions:
        raise ValueError(f"No conditions available for {stage}")
    integrity = data["files"][stage]
    manifest = work / "data" / integrity["path"]
    if digest(manifest) != integrity["sha256"]:
        raise ValueError("Capability question manifest was modified")
    path = work / "capability" / stage / "metadata.json"
    metadata = dict(stage=stage, config=cfg, conditions=conditions, exclusions=excluded,
                    explicit_exclusions=cfg["boundary_exclusions"], behavior_effects=verified["effects"],
                    behavior_test_sha256=digest(work / "behavior-test.json"),
                    behavior_plan_sha256=digest(work / "behavior-plan.json"), vectors_sha256=behavior_plan["contract"]["vectors_sha256"],
                    manifest_sha256=integrity["sha256"], count=integrity["count"],
                    root_seeds=cfg["initialization_seeds"][:1] if stage in ("smoke", "coarse") else cfg["initialization_seeds"],
                    code=code_fingerprint())
    if path.exists() and read(path) != metadata:
        raise ValueError("Selections were already locked for this stage")
    if not path.exists():
        publish(path, metadata)
    print(f"Locked {len(conditions)} conditions on {integrity['count']} questions for {stage}", flush=True)


def basename(item, root_seed):
    return f"{seed_for(root_seed, item['id']):013x}.json"


def baseline_cache(work, item, seed, root_seed, model, tokenizer, cfg, vectors, demonstrations, smoke, provenance):
    path = work / "baselines" / item["benchmark"] / basename(item, root_seed)
    contract = dict(provenance, example_id=item["id"], seed=seed, root_seed=root_seed)
    if path.exists():
        result = read(path)
        if result["contract"] != contract:
            raise ValueError(f"Existing baseline belongs to a different run: {item['id']}")
        return result["score"]
    scored = score(model, tokenizer, item, cfg, seed, BASELINE, vectors, demonstrations)
    if smoke:
        # An observer-free zero-strength intervention has exactly the same predictions and scores.
        zero = dict(BASELINE, boundary=cfg["boundaries"][0], kind="learned")
        observed = score(model, tokenizer, item, cfg, seed, zero, vectors, demonstrations, verify=True)
        dependent = ("prediction", "correct", "answer_score", "choice_scores", "completion", "negative_log_likelihood")
        if any(observed.get(field) != scored.get(field) for field in dependent):
            raise RuntimeError(f"Zero-strength hook changed the official baseline output: {item['id']}")
    publish(path, dict(contract=contract, score=scored))
    return scored


def record(item, seed, root_seed, condition, baseline, treated, meta):
    effects = meta["behavior_effects"].get(condition["id"], {})
    return dict(
        example_id=item["id"], benchmark=item["benchmark"], benchmark_subject=item["subject"],
        model_checkpoint=MODEL_ID, model_revision=MODEL_REVISION, total_recurrent_depth=64,
        condition_id=condition["id"], condition_family=condition["family"], intervention_boundary=condition["boundary"],
        vector_extraction_boundary=condition["boundary"] if condition["kind"] == "learned" else None,
        intervention_type=condition["kind"], normalization_type=condition["normalization"],
        steering_coefficient=condition["coefficient"], behavioral_effectiveness_target=condition["target"],
        measured_behavioral_effectiveness=effects.get("mean"), behavioral_effectiveness_ci_low=effects.get("low"),
        behavioral_effectiveness_ci_high=effects.get("high"), random_direction_seed=condition["random_seed"],
        initialization_seed=seed, root_initialization_seed=root_seed, ground_truth_answer=item["answer"],
        baseline_prediction=baseline["prediction"], steered_prediction=treated["prediction"],
        baseline_correct=baseline["correct"], steered_correct=treated["correct"],
        baseline_answer_score=baseline.get("answer_score"), steered_answer_score=treated.get("answer_score"),
        perturbation_norm=abs(condition["signed_norm"]), residual_state_norm=treated["residual_state_norm"],
        applied_perturbation_norm=treated["applied_perturbation_norm"], generation_length=treated.get("generation_length"),
        answer_extraction_valid=treated.get("answer_extraction_valid"), token_count=treated.get("token_count"),
        baseline_negative_log_likelihood=baseline.get("negative_log_likelihood"),
        steered_negative_log_likelihood=treated.get("negative_log_likelihood"),
        baseline_metrics=baseline, steered_metrics=treated,
    )


def evaluate_stage(work, source, stage, shard_index, shards, cfg, baseline_only):
    data, _, _ = locked_inputs(work, source, cfg)
    output = work / "capability" / stage
    meta = read(output / "metadata.json")
    integrity = data["files"][stage]
    manifest = work / "data" / integrity["path"]
    demo_path = work / "data/gsm8k-demonstrations.json"
    if (meta["config"] != cfg or meta["code"] != code_fingerprint()
            or digest(manifest) != meta["manifest_sha256"]
            or digest(demo_path) != data["gsm8k_demonstrations_sha256"]
            or digest(work / "behavior-plan.json") != meta["behavior_plan_sha256"]
            or digest(work / "behavior-test.json") != meta["behavior_test_sha256"]):
        raise ValueError("Evaluation inputs differ from the locked stage")
    all_rows = jsonl(manifest)
    rows = all_rows[shard_index::shards]

    def cached(item, root):
        return (work / "baselines" / item["benchmark"] / basename(item, root)).is_file()

    if baseline_only:
        todo = [(item, root) for item, root in product(rows, meta["root_seeds"]) if not cached(item, root)]
    else:
        if any(not cached(item, root) for item, root in product(all_rows, meta["root_seeds"])):
            raise ValueError("Complete the unsteered baseline stage before evaluating interventions")
        todo = [(item, root) for item, root in product(rows, meta["root_seeds"])
                if not (output / "records" / basename(item, root)).exists()]
    if not todo:
        return
    extraction, vectors = load_vectors(source, cfg)
    model, tokenizer = load_model(cfg["device"], extraction["config"]["dtype"])
    if model.training or model.config.test_time_noise:
        raise ValueError("Evaluation requires frozen inference without recurrent noise")
    demonstrations = read(demo_path)
    smoke = stage == "smoke"
    provenance = dict(code=meta["code"], benchmark_data_sha256=digest(work / "data/metadata.json"))
    baselines = {}
    for item, root in todo:
        seed = seed_for(root, item["id"])
        baselines[item["id"], root] = baseline_cache(work, item, seed, root, model, tokenizer, cfg, vectors,
                                                    demonstrations, smoke, provenance)
        if baseline_only:
            print(f"{stage}: cached baseline for {item['id']} (root seed {root})", flush=True)
    if baseline_only:
        return
    for item, root in todo:
        seed = seed_for(root, item["id"])
        baseline = baselines[item["id"], root]
        scores = [record(item, seed, root, BASELINE, baseline, baseline, meta)]
        cache = {}
        for condition in meta["conditions"]:
            if condition["kind"] == "baseline":
                continue
            key = (condition["kind"], condition["boundary"], round(condition["signed_norm"], 12), condition["random_seed"])
            if key not in cache:
                cache[key] = score(model, tokenizer, item, cfg, seed, condition, vectors, demonstrations, verify=smoke)
            scores.append(record(item, seed, root, condition, baseline, cache[key], meta))
        publish(output / "records" / basename(item, root), scores, lines=True)
        print(f"{stage}: completed {item['id']} (root seed {root})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "baseline", "evaluate"))
    parser.add_argument("--stage", choices=("smoke", "coarse", "expanded", "confirmation"), required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--select", action="append", default=[])
    args = parser.parse_args()
    cfg = settings(args.config)
    if not 0 <= args.shard_index < args.shards:
        parser.error("Expected 0 <= shard-index < shards")
    if args.phase == "plan":
        plan_stage(args.work, args.extraction, args.stage, args.select, cfg)
    else:
        evaluate_stage(args.work, args.extraction, args.stage, args.shard_index, args.shards, cfg,
                       baseline_only=args.phase == "baseline")
