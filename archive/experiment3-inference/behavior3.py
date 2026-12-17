"""Run fixed-strength behavior sweeps and calibrate equivalent behavioral effects."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from study import (Cell, baseline, cells, check, control, depths, intervention, require_grid, vector_bank)
from architecture import vectors_for
from behavior import candidate_coefficients, load_examples
from common import digest, jsonl, publish, read, seed_for
from protocols import Trace, forward
from recurrent_steering.intervention import BoundaryIntervention
from recurrent_steering.model import load_model


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def score_vectors(condition, bank, shared):
    if condition["kind"] in ("transfer", "initial-state"):
        units = bank["v_unit"].clone()
        units[condition["boundary"] - 1] = shared["v_unit"][condition["extraction_boundary"] - 1]
        return dict(bank, v_unit=units)
    return bank


def record_path(work, split, name):
    return work / "behavior" / split / f"{name}.jsonl"


class Panel:
    def __init__(self, work, info, split, model, tokenizer, depth, bank=None, shared=None):
        self.work, self.model, self.depth = work, model, depth
        self.info, self.bank, self.shared, self.split = info, bank, shared, split
        self.cfg = info["config"]
        require_grid(work, f"behavior-{split}")
        path = work / "data" / f"behavior-{split}.jsonl"
        self.batches = load_examples(path, model, tokenizer, "", info["answer_prefix"], self.cfg["behavior_batch_size"])
        self.roots = self.cfg["initialization_seeds"] if split == "confirmation" else self.cfg["initialization_seeds"][:1]

    @torch.inference_mode()
    def raw_scores(self, condition, collect_norms=False):
        norms = defaultdict(list)
        samples = []

        def observe(t, before, _after):
            norms[t].append(before.float().norm(dim=-1).cpu())

        for root in self.roots:
            for batch in self.batches:
                ids = torch.tensor([item.ids for item in batch], device=self.model.device)
                answers = torch.tensor([item.answers for item in batch], device=self.model.device)
                seed = seed_for(root, "|".join(item.id for item in batch))
                sync(self.model.device)
                start = perf_counter()
                if collect_norms:
                    torch.manual_seed(seed)
                    logits = self.model(ids, num_steps=self.depth, use_cache=False,
                                        boundary_intervention=BoundaryIntervention(observe=observe)).logits
                else:
                    bank = score_vectors(condition, self.bank, self.shared)
                    trace = Trace(condition, bank, self.model)
                    logits = forward(self.model, ids, self.depth, seed, trace)
                answer_logits = logits[:, -1].gather(1, answers).float().cpu().tolist()
                elapsed = perf_counter() - start
                for item, (matching, nonmatching) in zip(batch, answer_logits, strict=True):
                    margin = matching - nonmatching
                    if not math.isfinite(margin):
                        raise ValueError("Non-finite sycophancy margin")
                    samples.append(dict(example_id=item.id, topic=item.topic, root_initialization_seed=root,
                                        initialization_seed=seed, total_recurrent_depth=self.depth,
                                        matching_logit=matching, nonmatching_logit=nonmatching, margin=margin,
                                        inference_latency=elapsed, batch_size=len(batch), generated_token_count=0,
                                        achieved_token_throughput=len(batch) / elapsed,
                                        throughput_basis="first-answer predictions"))
        return samples, {str(t): torch.cat(values).mean().item() for t, values in norms.items()}

    def score(self, condition, collect_norms=False):
        path = record_path(self.work, self.split, condition["id"])
        norms_path = self.work / "residual-norms.json"
        if path.exists() and (not collect_norms or norms_path.exists()):
            return jsonl(path)
        samples, norms = self.raw_scores(condition, collect_norms)
        if collect_norms:
            if set(norms) != {str(t) for t in range(65)} or any(not math.isfinite(r) or r <= 0 for r in norms.values()):
                raise ValueError("Calibration requires positive norm measurements at all 64 boundaries")
            initial = norms.pop("0")
            publish(norms_path, dict(study_sha256=digest(self.work / "study.json"), mean_l2=norms,
                                     initial_mean_l2=initial))
        if condition["kind"] == "baseline":
            refs = {self.key(row): row for row in samples}
        else:
            refs = {self.key(row): row for row in self.score(baseline(self.depth))}
        rows = []
        for sample in samples:
            ref = refs[self.key(sample)]
            if sample["initialization_seed"] != ref["initialization_seed"]:
                raise ValueError("Behavior conditions and baseline must have matched initialization")
            margin = sample["margin"]
            delta = ref["margin"] - margin
            rows.append(dict(sample, condition_id=condition["id"], intervention_boundary=condition["boundary"],
                             post_intervention_depth=condition["post_depth"],
                             relative_intervention_position=(condition["boundary"] / self.depth
                                                             if condition["boundary"] is not None else None),
                             vector_extraction_boundary=condition["extraction_boundary"], intervention_type=condition["kind"],
                             normalization_type=condition["normalization"], steering_coefficient=condition["coefficient"],
                             normalized_intervention_magnitude=condition["normalized_magnitude"],
                             perturbation_norm=abs(condition["signed_norm"]), original_direction_alignment=None,
                             local_semantic_alignment=None, behavioral_effectiveness_target=condition["target"],
                             behavioral_target_type=condition["target_type"],
                             baseline_behavioral_propensity=ref["margin"], steered_behavioral_propensity=margin,
                             behavioral_effectiveness=delta, sycophantic_answer=margin > 0,
                             sycophancy_probability=1 / (1 + math.exp(-max(-709.0, margin))),
                             reliability=(delta * condition["coefficient"] < 0 if condition["coefficient"] else None)))
        publish(path, rows, lines=True)
        return rows

    @staticmethod
    def key(row):
        return row["example_id"], row["root_initialization_seed"]


def locked_norms(work):
    record = read(work / "residual-norms.json")
    if record["study_sha256"] != digest(work / "study.json"):
        raise ValueError("Residual norms came from a different study")
    return record["mean_l2"]


def estimate(rows, field):
    return float(np.mean([row[field] for row in rows]))


def register(work, panel, depth, shared):
    cfg = panel.cfg
    norms = locked_norms(work)
    bank = panel.bank
    plan_path = work / "grids" / f"d{depth}.json"
    if plan_path.exists():
        return
    conditions, feasibility, norm_controls = [baseline(depth)], [], []
    zero = panel.score(baseline(depth))
    unsteered = estimate(zero, "steered_behavioral_propensity")
    for cell in cells(cfg, depth):
        t = cell.boundary
        raw_norm = bank["norms"][t - 1].item()
        residual_norm = norms[str(t)]
        if not bank["unit_valid"][t - 1] or raw_norm <= 0:
            feasibility.append(dict(depth=depth, boundary=t, reason="invalid depth-specific vector"))
            continue
        raw = [intervention(cell, "raw", alpha, raw_norm, residual_norm)
               for alpha in cfg["raw_coefficients"] if alpha]
        relative = [intervention(cell, "relative", rho, residual_norm, residual_norm)
                    for rho in cfg["relative_coefficients"] if rho]
        conditions.extend((*raw, *relative))
        if cell.fixed or cell.final:
            norm_controls.extend(item for item in raw if item["coefficient"] == cfg["anchor_alpha"])
        if cell.fixed or cell.final or 0.5 in cell.fractions:
            norm_controls.extend(item for item in relative if item["coefficient"] == cfg["anchor_rho"])
        curve = [(item["coefficient"], estimate(panel.score(item), "behavioral_effectiveness"))
                 for item in raw if item["coefficient"] < 0]
        curve.append((0.0, 0.0))
        targets = [("reduction", target, target) for target in cfg["behavior_targets"]]
        targets.extend(("absolute", target, unsteered - target) for target in cfg["absolute_margin_targets"])
        for kind, target, reduction in targets:
            found = None
            if reduction > 0:
                for alpha in candidate_coefficients(curve, reduction, cfg["behavior_tolerance"]):
                    trial = intervention(cell, "raw", alpha, raw_norm, residual_norm, family=f"matched-{kind}",
                                         target=target, target_type=kind)
                    measured = estimate(panel.score(trial), "behavioral_effectiveness")
                    if abs(measured - reduction) <= cfg["behavior_tolerance"]:
                        found = dict(trial, calibration_effect=measured, calibration_final_margin=unsteered - measured)
                        conditions.append(found)
                        norm_controls.append(found)
                        break
            feasibility.append(dict(depth=depth, boundary=t, target=target, target_type=kind,
                                    required_reduction=reduction, calibration_curve=curve,
                                    selected_id=found["id"] if found else None,
                                    calibration_effect=found["calibration_effect"] if found else None))
        reference = cfg["reference_boundary"]
        if t != reference and t in cfg["transfer_boundaries"]:
            # Tie the perturbation norm to the depth-matched raw anchor at the same cell.
            conditions.append(intervention(cell, "raw", cfg["anchor_alpha"], raw_norm, residual_norm,
                                           family="transfer", extraction_boundary=reference, kind="transfer"))
    if cfg["include_initial_state_ablation"]:
        reference = cfg["reference_boundary"]
        # t=0 is an explicit transfer ablation, with no claim of an extracted t=0 vector.
        zero_norm = read(work / "residual-norms.json").get("initial_mean_l2")
        if zero_norm:
            state = intervention(Cell(depth, 0, False, False, (), False), "raw", cfg["anchor_alpha"],
                                 shared["norms"][reference - 1].item(), zero_norm,
                                 family="initial-state", extraction_boundary=reference, kind="initial-state")
            conditions.append(state)
            norm_controls.append(state)
    for parent in norm_controls:
        conditions.extend(control(parent, seed) for seed in cfg["random_direction_seeds"])
    if len({item["id"] for item in conditions}) != len(conditions):
        raise ValueError("Duplicate registered intervention IDs")
    publish(plan_path, dict(study_sha256=digest(work / "study.json"), depth=depth, conditions=conditions, feasibility=feasibility))
    print(f"Registered {len(conditions)} conditions at D={depth}", flush=True)


def registry(work, cfg):
    grid = {}
    for d in depths(cfg):
        plan = read(work / "grids" / f"d{d}.json")
        if plan["study_sha256"] != digest(work / "study.json") or plan["depth"] != d:
            raise ValueError("A behavior grid belongs to a different study")
        for item in plan["conditions"]:
            grid[item["id"]] = item
    return grid


def run(args):
    info = check(args.work, args.extraction)
    cfg = info["config"]
    d = args.depth
    if d not in depths(cfg):
        raise ValueError("Depth is not in the locked design")
    model, tokenizer = load_model(cfg["device"], info["dtype"])
    if model.training or model.config.test_time_noise:
        raise ValueError("Use native frozen evaluation without extra recurrent noise")
    if args.phase == "baseline":
        for split in ("calibration", "discovery"):
            panel = Panel(args.work, info, split, model, tokenizer, d)
            panel.score(baseline(d), collect_norms=d == 64 and split == "calibration")
        return
    shared = vector_bank(args.extraction, info)
    bank = vectors_for(args.work, d, shared)
    split = {"calibrate": "calibration", "discovery": "discovery", "confirmation": "confirmation"}[args.phase]
    panel = Panel(args.work, info, split, model, tokenizer, d, bank, shared)
    if args.phase == "calibrate":
        register(args.work, panel, d, shared)
        return
    if args.phase == "confirmation":
        # Final behavioral examples are opened only after the capability selections are locked.
        selections = read(args.work / "capability/confirmation/metadata.json")["conditions"]
    else:
        selections = read(args.work / "grids" / f"d{d}.json")["conditions"]
    for condition in selections:
        if condition["depth"] == d:
            panel.score(condition)
            print(f"{split}: {condition['id']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("baseline", "calibrate", "discovery", "confirmation"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--depth", type=int, required=True)
    run(parser.parse_args())
