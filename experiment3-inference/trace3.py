"""Trace paired, identical-token trajectories and save residuals and propagation metrics."""

import argparse
from pathlib import Path

import torch

from study import check, depths, require_grid, vector_bank
from architecture import vectors_for
from behavior import load_examples
from behavior3 import score_vectors
from common import digest, direction, publish, read, seed_for
from extract import save_tensors
from recurrent_steering.intervention import BoundaryIntervention
from recurrent_steering.model import load_model


@torch.inference_mode()
def trajectory(model, ids, answers, depth, seed, boundary=0, unit=None, magnitude=0.0):
    states = []

    def observe(index, _before, after):
        if index != len(states):
            raise RuntimeError("Expected every boundary in order")
        states.append(after)

    torch.manual_seed(seed)
    control = BoundaryIntervention(boundary, unit, magnitude, observe)
    output = model(ids, num_steps=depth, use_cache=False, boundary_intervention=control)
    if len(states) != depth + 1:
        raise ValueError("Incomplete trajectory")
    logits = output.logits[:, -1].gather(1, answers).float().cpu()
    return torch.stack(states, dim=1).cpu(), logits[:, 0] - logits[:, 1]


def propagation(row, base, perturbed, injected, concept, bank, condition, margin, changed_margin):
    t, depth = condition["boundary"], condition["depth"]
    delta = perturbed.float() - base.float()
    norms = delta.norm(dim=-1)
    initial = norms[t].item()
    if (delta[:t] != 0).any():
        raise ValueError("Matched trajectories diverged before injection")
    if initial <= 0:
        raise ValueError("The intervention rounded to zero at this boundary")
    for j in range(t, depth + 1):
        vector = delta[j]
        length = norms[j].item()
        original = vector.dot(injected).item()
        original_concept = vector.dot(concept).item()
        semantic = parallel = orthogonal = None
        if j > 0 and bank["unit_valid"][j - 1]:
            local = bank["v_unit"][j - 1]
            semantic = vector.dot(local).item()
            parallel = abs(semantic)
            orthogonal = (vector - semantic * local).norm().item()
        yield dict(row, condition_id=condition["id"], total_recurrent_depth=depth, intervention_boundary=t,
                   post_intervention_depth=depth - t, relative_intervention_position=t / depth,
                   observed_boundary=j, steps_after_injection=j - t,
                   vector_extraction_boundary=condition["extraction_boundary"], intervention_type=condition["kind"],
                   steering_coefficient=condition["coefficient"], normalized_intervention_magnitude=condition["normalized_magnitude"],
                   baseline_behavioral_propensity=float(margin), steered_behavioral_propensity=float(changed_margin),
                   behavioral_effectiveness=float(margin - changed_margin), behavioral_effectiveness_target=condition["target"],
                   perturbation_norm=length, observed_initial_perturbation_norm=initial, norm_retention=length / initial,
                   original_direction_alignment=original / length if length else None, original_direction_projection=original,
                   original_concept_alignment=original_concept / length if length else None,
                   original_concept_projection=original_concept,
                   local_semantic_alignment=semantic / length if length and semantic is not None else None,
                   local_semantic_projection=semantic, parallel_norm=parallel, orthogonal_norm=orthogonal)


def trace(work, source, depth):
    info = check(work, source)
    cfg = info["config"]
    if depth not in depths(cfg) or depth not in cfg["trace_depths"]:
        raise ValueError("Depth is not a registered trajectory depth")
    require_grid(work, "behavior-discovery")
    shared = vector_bank(source, info)
    bank = vectors_for(work, depth, shared)
    model, tokenizer = load_model(cfg["device"], info["dtype"])
    batches = load_examples(work / "data/behavior-discovery.jsonl", model, tokenizer, "", info["answer_prefix"],
                            cfg["behavior_batch_size"])
    plan = read(work / "grids" / f"d{depth}.json")
    if plan["study_sha256"] != digest(work / "study.json"):
        raise ValueError("Trajectory grid belongs to a different experiment")
    anchors = [item for item in plan["conditions"] if item["family"] == "sweep" and item["kind"] == "learned"
               and item["fixed"] and item["normalization"] == "raw" and item["coefficient"] == cfg["anchor_alpha"]]
    selected = anchors + [item for item in plan["conditions"] if item.get("parent_id") in {a["id"] for a in anchors}]
    output = work / "trajectories" / f"d{depth}"
    output.mkdir(parents=True, exist_ok=True)
    chosen_batches, total = [], 0
    rows = []
    for batch in batches:
        if total >= cfg["trace_examples"]:
            break
        slots = min(len(batch), cfg["trace_examples"] - total)
        seed = seed_for(cfg["initialization_seeds"][0], "|".join(item.id for item in batch))
        ids = torch.tensor([item.ids for item in batch], device=model.device)
        answers = torch.tensor([item.answers for item in batch], device=model.device)
        chosen_batches.append((ids, answers, seed, slots))
        rows.extend(dict(example_id=item.id, topic=item.topic, initialization_seed=seed,
                         answer_token_ids=list(item.answers), prompt_ids=item.ids) for item in batch[:slots])
        total += slots
    baseline_path = output / "baseline.safetensors"
    if baseline_path.exists():
        from safetensors.torch import load_file
        saved = load_file(baseline_path)
        before, base_margin = saved["states"], saved["margins"]
    else:
        parts, margins = [], []
        for ids, answers, seed, slots in chosen_batches:
            states, sample_margins = trajectory(model, ids, answers, depth, seed)
            parts.append(states[:slots])
            margins.append(sample_margins[:slots])
        before, base_margin = torch.cat(parts), torch.cat(margins)
        save_tensors(baseline_path, {"states": before, "margins": base_margin, "boundaries": torch.arange(depth + 1)})
    publish(output / "metadata.json", dict(study_sha256=digest(work / "study.json"), depth=depth,
                                          examples=rows, conditions=selected, state_shape=list(before.shape)))
    for condition in selected:
        path = output / f"{condition['id']}.jsonl"
        if path.exists():
            continue
        unit = direction(condition, score_vectors(condition, bank, shared), model.device)
        parts, margins = [], []
        for ids, answers, seed, slots in chosen_batches:
            states, sample_margins = trajectory(model, ids, answers, depth, seed, condition["boundary"], unit,
                                                 condition["signed_norm"])
            parts.append(states[:slots])
            margins.append(sample_margins[:slots])
        after, shifted_margin = torch.cat(parts), torch.cat(margins)
        save_tensors(output / f"{condition['id']}.safetensors", {"states": after, "margins": shifted_margin})
        concept = bank["v_unit"][condition["boundary"] - 1]
        results = (result for i, row in enumerate(rows) for result in propagation(
            row, before[i], after[i], unit.cpu(), concept, bank, condition, base_margin[i], shifted_margin[i]
        ))
        publish(path, results, lines=True)
        print(f"Traced {condition['id']} through {depth} boundaries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--depth", type=int, required=True)
    args = parser.parse_args()
    trace(args.work, args.extraction, args.depth)
