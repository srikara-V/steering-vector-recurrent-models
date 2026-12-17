"""Lock Experiment 3 design and build disjoint discovery and confirmation panels."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment2-capability-eval"))
from common import (BASELINE, MODEL_ID, MODEL_REVISION, code_fingerprint, digest, extraction_contract, jsonl,
                    load_vectors, publish, read, seed_for)


@dataclass(frozen=True)
class Cell:
    depth: int
    boundary: int
    fixed: bool
    final: bool
    fractions: tuple[float, ...]
    refined: bool


def configuration(path):
    cfg = read(path)
    if not cfg["total_depths"] or len(cfg["total_depths"]) != len(set(cfg["total_depths"])):
        raise ValueError("Specify a unique set of total depths")
    if not cfg["boundaries"] or any(not 1 <= t <= 64 for t in cfg["boundaries"] + cfg["fixed_boundaries"]):
        raise ValueError("Depth-matched interventions require an extracted vector at t in [1, 64]")
    if any(not 1 <= t <= d <= 64 for d, t in cfg["refinement_cells"]):
        raise ValueError("Refinement cells must satisfy 1 <= boundary <= total depth <= 64")
    if any(not 1 <= d <= 64 for d in cfg["total_depths"]):
        raise ValueError("The existing vector cache covers depths 1 through 64")
    if any(not 0 < fraction <= 1 for fraction in cfg["relative_positions"]):
        raise ValueError("Relative positions must lie in (0, 1]")
    if not 1 <= cfg["reference_boundary"] <= 64 or cfg["reference_boundary"] not in cfg["boundaries"]:
        raise ValueError("Select a reference from the configured vector boundaries")
    for key in ("raw_coefficients", "relative_coefficients"):
        grid = cfg[key]
        if not grid or sorted(set(grid)) != grid or not all(math.isfinite(alpha) for alpha in grid):
            raise ValueError(f"Invalid coefficient grid: {key}")
        if not grid[0] < 0 < grid[-1] or 0 not in grid:
            raise ValueError(f"{key} needs both signs and zero")
    if cfg["anchor_alpha"] >= 0 or cfg["anchor_alpha"] not in cfg["raw_coefficients"]:
        raise ValueError("The raw anchor must be a negative grid coefficient")
    if cfg["anchor_rho"] >= 0 or cfg["anchor_rho"] not in cfg["relative_coefficients"]:
        raise ValueError("The relative anchor must be a negative grid coefficient")
    if (not cfg["initialization_seeds"] or cfg["minimum_cells_per_target"] < 2
            or len(set(cfg["random_direction_seeds"])) < 2 or cfg["behavior_tolerance"] <= 0):
        raise ValueError("Provide seeds, multiple controls, multiple target cells and a positive tolerance")
    if (len(set(cfg["initialization_seeds"])) != len(cfg["initialization_seeds"])
            or len(set(cfg["random_direction_seeds"])) != len(cfg["random_direction_seeds"])):
        raise ValueError("Initialization and random-direction seeds must be unique")
    if (any(not math.isfinite(value) or value <= 0 for value in cfg["behavior_targets"])
            or any(not math.isfinite(value) for value in cfg["absolute_margin_targets"])):
        raise ValueError("Behavioral reductions must be positive and final margin targets finite")
    return cfg


def depths(cfg):
    return sorted(set(cfg["total_depths"]) | {d for d, _ in cfg["refinement_cells"]} | {64})


def cells(cfg, depth):
    extras = {t for d, t in cfg["refinement_cells"] if d == depth}
    positions = defaultdict(list)
    for fraction in cfg["relative_positions"]:
        positions[max(1, round(fraction * depth))].append(fraction)
    boundaries = (set(cfg["boundaries"]) | set(cfg["fixed_boundaries"]) | set(positions) | extras | {depth})
    return [Cell(depth, t, t in cfg["fixed_boundaries"], t == depth, tuple(positions[t]), t in extras)
            for t in sorted(boundaries) if t <= depth]


def baseline(depth):
    return dict(BASELINE, id=f"d{depth}-baseline", depth=depth, extraction_boundary=None,
                relative_fractions=[], post_depth=None, fixed=False, final=False, refined=False,
                target_type=None, normalized_magnitude=0.0)


def intervention(cell, scale, alpha, scale_norm, residual_norm, family="sweep", target=None, target_type=None,
                 extraction_boundary=None, kind="learned", random_seed=None):
    ref = cell.boundary if extraction_boundary is None else extraction_boundary
    name = f"d{cell.depth}-t{cell.boundary}-{family}-{scale}-{alpha:.9g}"
    if target is not None:
        name += f"-{target_type}-{target:g}"
    if kind == "random":
        name += f"-r{random_seed}"
    return dict(id=name, depth=cell.depth, boundary=cell.boundary, extraction_boundary=ref if kind != "random" else None,
                post_depth=cell.depth - cell.boundary, relative_fractions=list(cell.fractions), fixed=cell.fixed,
                final=cell.final, refined=cell.refined, kind=kind, family=family, normalization=scale,
                coefficient=alpha, signed_norm=alpha * scale_norm, normalized_magnitude=alpha * scale_norm / residual_norm,
                target=target, target_type=target_type, random_seed=random_seed)


def control(parent, seed):
    derived = seed_for(seed, f"boundary:{parent['boundary']}")
    return dict(parent, id=f"{parent['id']}-random-{seed}", kind="random", random_seed=derived,
                extraction_boundary=None, target=None, target_type=None, parent_id=parent["id"])


def require_grid(work, name):
    info = read(work / "study.json")
    if name in info["panels"]:
        artifact = info["panels"][name]
        path = work / artifact["path"]
        if digest(path) != artifact["sha256"]:
            raise ValueError(f"The locked {name} panel changed")
        return jsonl(path)
    raise ValueError(f"Unknown panel {name}")


def source_panel(work, info, name):
    artifact = info["files"][name]
    path = work / "data" / artifact["path"]
    if digest(path) != artifact["sha256"]:
        raise ValueError(f"Experiment 2 panel changed: {name}")
    return jsonl(path)


def discovery_panels(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["topic"]].append(row)
    groups_order = sorted(groups)
    random.Random(seed).shuffle(groups_order)
    if len(groups_order) < 4:
        raise ValueError("Behavior calibration and discovery require at least four distinct survey topics")
    return ([row for topic in groups_order[::2] for row in groups[topic]],
            [row for topic in groups_order[1::2] for row in groups[topic]])


def scaling_panel(discovery, expanded, cfg):
    groups = defaultdict(list)
    for row in expanded:
        groups[row["benchmark"]].append(row)
    screen_ids = {row["id"] for row in discovery}
    panel = []
    for benchmark, limit in cfg["scaling_examples"].items():
        choices = groups[benchmark]
        # Start with the existing screen panel to share cached baseline predictions.
        screen = [row for row in choices if row["id"] in screen_ids]
        other = [row for row in choices if row["id"] not in screen_ids]
        random.Random(seed_for(cfg["data_seed"], benchmark)).shuffle(other)
        order = screen + other
        if not 0 < limit <= len(order):
            raise ValueError(f"Invalid scaling sample size for {benchmark}")
        panel.extend(order[:limit])
    return panel


def fresh_confirmation(seen, cfg, exp2_cfg):
    """Choose an untouched portion of the same pinned test sources after Experiment 2 confirmation."""
    from transformers import AutoTokenizer

    from prepare import articles, load_sources, mmlu_item
    from protocols import numeric_answers

    data, provenance = load_sources()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    excluded = {row["id"] for row in seen}
    dev = defaultdict(list)
    pools = defaultdict(list)
    counts = cfg["fresh_confirmation_examples"]
    for index, row in enumerate(data["mmlu_dev"]):
        dev[row["subject"]].append(mmlu_item(row, index))
    for index, row in enumerate(data["mmlu_test"]):
        item = mmlu_item(row, index)
        if item["id"] not in excluded:
            pools["mmlu", item["subject"]].append(dict(item, demonstrations=dev[item["subject"]][:5]))
    for row in data["arc"]:
        item_id = f"arc:{row['id']}"
        if item_id not in excluded:
            choices = row["choices"]
            pools["arc", None].append(dict(id=item_id, benchmark="arc", subject=None, question=row["question"],
                                            choices=choices["text"], answer=choices["label"].index(row["answerKey"])))
    for index, row in enumerate(data["gsm8k_test"]):
        item_id = f"gsm8k:{index}"
        if item_id not in excluded:
            answer, _ = numeric_answers(row["answer"])
            if answer is None:
                raise ValueError(f"GSM8K gold answer is unparseable: {item_id}")
            pools["gsm8k", None].append(dict(id=item_id, benchmark="gsm8k", subject=None,
                                             question=row["question"], answer=answer))
    length = exp2_cfg["wiki_context_tokens"]
    for index, (title, text) in enumerate(articles(data["wiki"])):
        item_id = f"wiki:{index}"
        if item_id not in excluded:
            ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=length)["input_ids"]
            if len(ids) == length:
                pools["wiki", None].append(dict(id=item_id, benchmark="wiki", subject=title, token_ids=ids, answer=None))
    if len([name for name in pools if name[0] == "mmlu"]) != 57:
        raise ValueError("The fresh MMLU panel must have all 57 subjects")
    selected = []
    for (benchmark, subject), rows in sorted(pools.items()):
        count = counts["mmlu_per_subject"] if benchmark == "mmlu" else counts[benchmark]
        if len(rows) < count:
            raise ValueError(f"Too few untouched {benchmark} rows for {subject}")
        selected.extend(random.Random(seed_for(cfg["data_seed"], f"confirmation:{benchmark}:{subject}")).sample(rows, count))
    return selected, provenance


def prepare(work, exp2, source, cfg, reference_stage, capability_confirmation=None, behavior_confirmation=None):
    extraction = extraction_contract(source)
    exp2_data = read(exp2 / "data/metadata.json")
    reference = exp2 / "capability" / reference_stage
    reference_meta = read(reference / "metadata.json")
    reference_summary = reference / "analysis/summary.json"
    vector_digest = digest(source / "vectors.safetensors")
    verification = exp2 / "behavior-test.json"
    if (not (exp2 / "capability/smoke/analysis/summary.json").is_file() or not reference_summary.is_file()
            or reference_meta["vectors_sha256"] != vector_digest
            or reference_meta["behavior_test_sha256"] != digest(verification)
            or exp2_data["config"]["total_depth"] != 64):
        raise ValueError("Use matching, completed Experiment 2 capability and behavior artifacts")
    screen = source_panel(exp2, exp2_data, "coarse")
    expanded = source_panel(exp2, exp2_data, "expanded")
    exp2_confirmed = (exp2 / "capability/confirmation/metadata.json").exists()
    previously_seen = [*expanded, *source_panel(exp2, exp2_data, "smoke")]
    if exp2_confirmed:
        previously_seen.extend(source_panel(exp2, exp2_data, "confirmation"))
    behavioral_train = source_panel(exp2, exp2_data, "calibration")
    calibration, discovery = discovery_panels(behavioral_train, cfg["data_seed"])
    holdout = jsonl(behavior_confirmation) if behavior_confirmation else source_panel(exp2, exp2_data, "test")
    if {row["topic"] for row in holdout} & {row["topic"] for row in behavioral_train}:
        raise ValueError("Behavior confirmation must contain disjoint survey topics")
    demos = exp2 / "data/gsm8k-demonstrations.json"
    if digest(demos) != exp2_data["gsm8k_demonstrations_sha256"]:
        raise ValueError("Experiment 2 GSM8K demonstration file changed")
    design = dict(
        config=cfg, experiment2_config=exp2_data["config"], experiment2_data_sha256=digest(exp2 / "data/metadata.json"),
        experiment2_reference_sha256=digest(reference_summary), experiment2_behavior_sha256=digest(verification),
        vectors_sha256=vector_digest, extraction_sha256=digest(source / "metadata.json"),
        checkpoint=MODEL_ID, model_revision=MODEL_REVISION, answer_prefix=extraction["config"]["answer_prefix"],
        dtype=extraction["config"]["dtype"], demonstration_sha256=digest(demos),
        confirmation_sources={"capability": digest(capability_confirmation) if capability_confirmation else
                              "fresh-pinned-test-subsets" if exp2_confirmed else exp2_data["files"]["confirmation"]["sha256"],
                              "behavior": digest(behavior_confirmation) if behavior_confirmation
                              else exp2_data["files"]["test"]["sha256"]},
        code=study_code(),
    )
    output = work / "study.json"
    if output.exists():
        saved = read(output)
        if any(saved[key] != value for key, value in design.items()):
            raise ValueError("Use a new work directory to change a locked experiment")
        return
    fresh_provenance = None
    if capability_confirmation:
        cap_holdout = jsonl(capability_confirmation)
    elif exp2_confirmed:
        cap_holdout, fresh_provenance = fresh_confirmation(previously_seen, cfg, exp2_data["config"])
    else:
        cap_holdout = source_panel(exp2, exp2_data, "confirmation")
    if {row["id"] for row in cap_holdout} & {row["id"] for row in previously_seen}:
        raise ValueError("Capability confirmation overlaps previously used capability items")
    if {row["benchmark"] for row in cap_holdout} != {"mmlu", "arc", "gsm8k", "wiki"}:
        raise ValueError("The confirmation panel must cover all four benchmarks")
    panels = {
        "scaling": scaling_panel(screen, expanded, cfg), "screen": screen,
        "capability-confirmation": cap_holdout, "behavior-calibration": calibration,
        "behavior-discovery": discovery, "behavior-confirmation": holdout,
    }
    manifests = {}
    for name, rows in panels.items():
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Empty panel or duplicate IDs in {name}")
        relative = f"data/{name}.jsonl"
        publish(work / relative, rows, lines=True)
        manifests[name] = dict(path=relative, count=len(rows), sha256=digest(work / relative))
    publish(work / "data/gsm8k-demonstrations.json", read(demos))
    # The copied JSON may use different whitespace from the prior artifact.
    design["local_demonstration_sha256"] = digest(work / "data/gsm8k-demonstrations.json")
    publish(output, dict(design, panels=manifests, fresh_confirmation_provenance=fresh_provenance))


def study_code():
    files = ("study.py", "architecture.py", "behavior3.py", "capability3.py", "trace3.py")
    return {**code_fingerprint("common.py", "prepare.py", "protocols.py", "behavior.py", "run.py"),
            "steering-vec-extract/extract.py": digest(HERE.parent / "steering-vec-extract/extract.py"),
            **{f"{HERE.name}/{name}": digest(HERE / name) for name in files}}


def check(work, source):
    info = read(work / "study.json")
    if (info["code"] != study_code() or info["vectors_sha256"] != digest(source / "vectors.safetensors")
            or info["extraction_sha256"] != digest(source / "metadata.json")):
        raise ValueError("The current implementation or vector source differs from the locked study")
    return info


def vector_bank(source, info):
    cfg = info["config"]
    required = sorted({cell.boundary for d in depths(cfg) for cell in cells(cfg, d)} | {cfg["reference_boundary"]})
    return load_vectors(source, dict(boundaries=required))[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--experiment2", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--reference-stage", choices=("coarse", "expanded", "confirmation"), default="expanded")
    parser.add_argument("--capability-confirmation", type=Path)
    parser.add_argument("--behavior-confirmation", type=Path)
    args = parser.parse_args()
    prepare(args.work, args.experiment2, args.extraction, configuration(args.config), args.reference_stage,
            args.capability_confirmation, args.behavior_confirmation)
