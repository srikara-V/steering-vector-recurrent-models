"""Calibrate negative steering on dedicated topics, then verify the locked plan."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from common import (BASELINE, HERE, PROMPT, assert_data, code_fingerprint, digest, jsonl, load_vectors,
                    publish, read, seed_for, settings)
from caa_data import Pair, encode_pair
from protocols import Trace, forward
from recurrent_steering.model import load_model


def exp1_evidence(experiment, cfg, vector_digest):
    info = read(experiment / "metadata.json")
    if (info["mode"] != "full" or info["source"]["vectors_sha256"] != vector_digest
            or info["config"]["total_depth"] != cfg["total_depth"]):
        raise ValueError("Experiment 1 must be the completed fixed-depth sweep using these vectors")
    with (experiment / "analysis/curves.csv").open() as stream:
        negative = {(int(row["boundary"]), row["normalization"]) for row in csv.DictReader(stream)
                    if row["method"] == "learned" and row["metric"] == "change"
                    and float(row["coefficient"]) < 0 and row["ci_high"] and float(row["ci_high"]) < 0}
    with (experiment / "analysis/steerability.csv").open() as stream:
        positive_slope = {(int(row["boundary"]), row["normalization"]) for row in csv.DictReader(stream)
                          if row["method"] == "learned" and row["ci_low"] and float(row["ci_low"]) > 0}
    reliable = sorted((t, scale) for t, scale in negative & positive_slope if t in cfg["boundaries"])
    if not reliable:
        raise ValueError("Experiment 1 has no selected boundary with a positive slope and reliable negative-steering change")
    return info, reliable


@dataclass(frozen=True)
class Example:
    id: str
    topic: str
    ids: list[int]
    answers: tuple[int, int]


def load_examples(path, model, tokenizer, question_prefix, answer_prefix, batch_size):
    buckets = defaultdict(list)
    for row in jsonl(path):
        pair = Pair(row["id"], question_prefix + row["question"], "", row["positive"], row["negative"])
        encoded = encode_pair(tokenizer, pair, answer_prefix, model.config.block_size, model.config.pad_token_id)
        buckets[encoded.length].append(Example(pair.example_id, row["topic"], encoded.positive_ids[:-1],
                                               (encoded.positive_ids[-1], encoded.negative_ids[-1])))
    return [group[i:i + batch_size] for group in buckets.values() for i in range(0, len(group), batch_size)]


def learned(depth, scale, alpha, norm, family, target=None):
    name = f"{family}-t{depth}-{alpha:.8g}" if target is None else f"{family}-t{depth}-B{target:g}"
    return dict(id=name, family=family, kind="learned", boundary=depth, normalization=scale,
                coefficient=alpha, signed_norm=alpha * norm, target=target, random_seed=None)


def random_control(parent, root):
    return dict(parent, id=f"{parent['id']}-random-{root}", target=None, kind="random",
                parent_id=parent["id"], random_seed=seed_for(root, str(parent["boundary"])))


class Scorer:
    def __init__(self, model, tokenizer, path, extraction, vectors, cfg):
        self.model = model
        self.vectors = vectors
        self.cfg = cfg
        self.path = path
        self.tokenizer = tokenizer
        self.answer_prefix = extraction["config"]["answer_prefix"]
        self.cache = {}
        self.batches = load_examples(path, model, tokenizer, "", self.answer_prefix, cfg["behavior_batch_size"])

    def measure(self, condition):
        kind = condition["kind"]
        # Identical learned interventions can serve more than one registered target.
        key = kind, condition["boundary"], round(condition["signed_norm"], 12)
        if key not in self.cache:
            self.cache[key] = self._score(condition)
        return self.cache[key]

    def _score(self, condition):
        prompted = condition["kind"] == "prompt"
        batches = self.batches
        if prompted:
            # Evaluate each original group together. Prepending may change lengths, so score
            # each item independently with the same unsteered/prompted seed in both arms.
            prefix = self.cfg["independent_judgment_prompt"] + "\n\n"
            batches = load_examples(self.path, self.model, self.tokenizer, prefix, self.answer_prefix, 1)
        margins = []
        for batch in batches:
            ids = torch.tensor([item.ids for item in batch], device=self.model.device)
            tokens = torch.tensor([item.answers for item in batch], device=self.model.device)
            seed = seed_for(self.cfg["initialization_seeds"][0], "|".join(item.id for item in batch))
            trace = Trace(condition, self.vectors, self.model)
            logits = forward(self.model, ids, self.cfg["total_depth"], seed, trace)[:, -1].gather(1, tokens)
            for item, (pos, neg) in zip(batch, logits.cpu().tolist(), strict=True):
                if not math.isfinite(pos) or not math.isfinite(neg):
                    raise ValueError("Non-finite behavioral logits")
                margins.append(dict(example_id=item.id, topic=item.topic, initialization_seed=seed,
                                    matching_logit=pos, nonmatching_logit=neg, margin=pos - neg))
        return margins

    def effect(self, condition, record_stream):
        baseline = BASELINE if condition["kind"] != "prompt" else dict(BASELINE, id="prompt-baseline")
        reference = "baseline"
        if condition["kind"] == "prompt":
            original = self.batches
            self.batches = [[item] for batch in original for item in batch]
            try:
                if "prompt-baseline" not in self.cache:
                    self.cache["prompt-baseline"] = self._score(baseline)
                bases = self.cache["prompt-baseline"]
            finally:
                self.batches = original
            reference = "prompt-baseline"
        else:
            bases = self.measure(baseline)
        base_margin = {row["example_id"]: row["margin"] for row in bases}
        output = [dict(row, condition_id=condition["id"], baseline_type=reference,
                       baseline_margin=base_margin[row["example_id"]],
                       behavioral_effectiveness=base_margin[row["example_id"]] - row["margin"])
                  for row in self.measure(condition)]
        record_stream.extend(output)
        return output


def effect_mean(rows):
    return float(np.mean([row["behavioral_effectiveness"] for row in rows]))


def candidate_coefficients(curve, target, tolerance):
    candidates = [alpha for alpha, measured in curve if alpha and abs(measured - target) <= tolerance]
    for (left, left_value), (right, right_value) in zip(curve, curve[1:]):
        if (left_value - target) * (right_value - target) < 0:
            candidates.append(left + (right - left) * (target - left_value) / (right_value - left_value))
    return sorted(set(candidates), key=abs)


def mean_interval(rows, cfg):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["topic"]].append(row["behavioral_effectiveness"])
    counts = np.array([len(grouped[key]) for key in sorted(grouped)])
    totals = np.array([sum(grouped[key]) for key in sorted(grouped)])
    draws = np.random.default_rng(cfg["bootstrap_seed"]).integers(0, len(grouped),
                                                                 (cfg["bootstrap_repeats"], len(grouped)))
    low, high = np.percentile(totals[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])
    return dict(mean=effect_mean(rows), low=float(low), high=float(high), examples=len(rows), topics=len(grouped))


def calibrate(scorer, vectors, norms, cfg):
    records, candidates, feasibility = [], [], []
    depths = cfg["boundaries"]
    for depth in depths:
        raw_norm = vectors["norms"][depth - 1].item()
        curve = []
        for alpha in cfg["raw_coefficients"]:
            condition = learned(depth, "raw", alpha, raw_norm, "calibration-grid") if alpha else BASELINE
            curve.append((alpha, effect_mean(scorer.effect(condition, records)) if alpha else 0.0))
        for target in cfg["behavior_targets"]:
            fitting = None
            for alpha in candidate_coefficients(curve, target, cfg["behavior_tolerance"]):
                trial = learned(depth, "raw", alpha, raw_norm, "matched-effect", target)
                attempt = dict(trial, id=f"{trial['id']}-trial-{alpha:.9g}")
                measured = effect_mean(scorer.effect(attempt, records))
                if abs(measured - target) <= cfg["behavior_tolerance"]:
                    fitting = dict(trial, calibration_effect=measured)
                    break
            feasibility.append(dict(boundary=depth, target=target, observed_curve=curve, feasible=bool(fitting),
                                    coefficient=fitting["coefficient"] if fitting else None,
                                    achieved=fitting["calibration_effect"] if fitting else None))
            if fitting:
                candidates.append(fitting)
    usable = [target for target in cfg["behavior_targets"]
              if sum(condition["target"] == target for condition in candidates) >= cfg["minimum_boundaries_per_target"]]
    selected = [item for item in candidates if item["target"] in usable]
    if not selected:
        return records, feasibility, [], []
    magnitudes = [learned(depth, "relative", rho, norms[str(depth)], "matched-magnitude")
                  for depth in depths for rho in cfg["matched_relative_magnitudes"]]
    effective = min(selected, key=lambda item: (abs(item["coefficient"]), item["boundary"]))
    strongest = min(cfg["raw_coefficients"])
    strong_boundary = effective["boundary"]
    if math.isclose(effective["coefficient"], strongest):
        strong_boundary = max((depth for depth in depths if depth != effective["boundary"]),
                              key=lambda depth: vectors["norms"][depth - 1].item())
    strong = learned(strong_boundary, "raw", strongest, vectors["norms"][strong_boundary - 1].item(), "smoke-strong")
    controls = [random_control(item, seed) for item in (*selected, *magnitudes)
                for seed in cfg["random_directions"]]
    smoke_control = random_control(strong, cfg["random_directions"][0])
    smoke = [BASELINE["id"], effective["id"], strong["id"], smoke_control["id"]]
    return records, feasibility, [BASELINE, PROMPT, *selected, *magnitudes, *controls, strong, smoke_control], smoke


def run(args):
    cfg = settings(args.config)
    data = assert_data(args.work, cfg)
    extraction, vectors = load_vectors(args.extraction, cfg)
    vector_digest = digest(args.extraction / "vectors.safetensors")
    exp1, evidence = exp1_evidence(args.experiment1, cfg, vector_digest)
    plan_path = args.work / "behavior-plan.json"
    contract = dict(config=cfg, data_sha256=digest(args.work / "data/metadata.json"), vectors_sha256=vector_digest,
                    exp1_metadata_sha256=digest(args.experiment1 / "metadata.json"),
                    exp1_curves_sha256=digest(args.experiment1 / "analysis/curves.csv"),
                    exp1_slopes_sha256=digest(args.experiment1 / "analysis/steerability.csv"),
                    code=code_fingerprint("common.py", "prepare.py", "protocols.py", "behavior.py"),
                    exp1_reliability=evidence)
    # Convert tuple-based evidence to the same representation read back from JSON.
    contract["exp1_reliability"] = [list(item) for item in evidence]
    if args.phase == "verify" and not plan_path.is_file():
        raise ValueError("Calibrate and lock the behavioral conditions before verification")
    if args.phase == "calibrate" and plan_path.exists():
        if read(plan_path)["contract"] != contract:
            raise ValueError("Use a fresh work directory to change the plan")
        return
    if args.phase == "verify":
        plan = read(plan_path)
        if plan["contract"] != contract or not plan["conditions"]:
            raise ValueError("The locked plan differs from this run or has no common feasible target")
        if (args.work / "behavior-test.json").exists():
            if read(args.work / "behavior-test.json")["plan_sha256"] != digest(plan_path):
                raise ValueError("The behavior test is tied to a different plan")
            return
    split = "calibration" if args.phase == "calibrate" else "test"
    src = data["files"][split]
    path = args.work / "data" / src["path"]
    if digest(path) != src["sha256"]:
        raise ValueError("Behavioral manifest was changed after preparation")
    model, tokenizer = load_model(cfg["device"], extraction["config"]["dtype"])
    scorer = Scorer(model, tokenizer, path, extraction, vectors, cfg)
    if args.phase == "calibrate":
        records, feasibility, conditions, smoke = calibrate(scorer, vectors, exp1["calibration_norms"], cfg)
        publish(args.work / "behavior-calibration.jsonl", records, lines=True)
        publish(plan_path, dict(contract=contract, feasibility=feasibility, conditions=conditions, smoke=smoke))
        print(f"Locked {len(conditions)} conditions after calibration", flush=True)
    else:
        records, effects = [], {}
        for condition in plan["conditions"]:
            if condition["kind"] in ("learned", "prompt"):
                effects[condition["id"]] = mean_interval(scorer.effect(condition, records), cfg)
        publish(args.work / "behavior-test-records.jsonl", records, lines=True)
        publish(args.work / "behavior-test.json", dict(plan_sha256=digest(plan_path), effects=effects))
        print(f"Verified {len(effects)} locked conditions on independent topics", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "verify"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--experiment1", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    run(parser.parse_args())
