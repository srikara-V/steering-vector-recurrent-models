"""Paired capability estimates, fixed-effect comparisons and Pareto frontiers."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import digest, jsonl, publish, read
from run import basename

BENCHMARKS = {"mmlu": "MMLU", "arc": "ARC-Challenge", "gsm8k": "GSM8K", "wiki": "WikiText-103"}


def read_stage(work, stage):
    output = work / "capability" / stage
    meta = read(output / "metadata.json")
    data = read(work / "data/metadata.json")
    manifest = work / "data" / data["files"][stage]["path"]
    if digest(manifest) != meta["manifest_sha256"]:
        raise ValueError("Capability manifest does not match the saved stage")
    rows = defaultdict(list)
    seeds = meta["root_seeds"]
    conditions = {item["id"] for item in meta["conditions"]}
    for item in jsonl(manifest):
        for root in seeds:
            path = output / "records" / basename(item, root)
            entries = jsonl(path)
            if {row["condition_id"] for row in entries} != conditions or len(entries) != len(conditions):
                raise ValueError(f"Incomplete condition grid for {item['id']} seed {root}")
            if any((row["example_id"], row["benchmark"], row["root_initialization_seed"]) != (
                item["id"], item["benchmark"], root
            ) for row in entries):
                raise ValueError(f"Misaligned benchmark records in {path}")
            seeds_seen = {row["initialization_seed"] for row in entries}
            baseline = next(row for row in entries if row["condition_id"] == "baseline")["baseline_metrics"]
            if len(seeds_seen) != 1 or any(row["baseline_metrics"] != baseline for row in entries):
                raise ValueError(f"Conditions do not share an initialization and baseline in {path}")
            for row in entries:
                rows[item["benchmark"], row["condition_id"]].append(row)
    return meta, rows


def percentile(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def draws_for(examples, benchmark, meta):
    cfg = meta["config"]
    repeats = cfg["bootstrap_repeats"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    if benchmark != "mmlu" or meta["stage"] == "smoke":
        return rng.integers(0, len(examples), (repeats, len(examples)))
    groups = defaultdict(list)
    for i, row in enumerate(examples):
        groups[row["benchmark_subject"]].append(i)
    return np.concatenate([rng.choice(group, (repeats, len(group)), replace=True) for group in groups.values()], axis=1)


def mean_numeric(rows, score_key, nested=False, side="steered"):
    values = [(row[f"{side}_metrics"] if nested else row).get(score_key) for row in rows]
    numbers = [value for value in values if value is not None]
    return float(np.mean(numbers)) if numbers else None


def correct_transitions(rows):
    baseline_right = [row for row in rows if row["baseline_correct"]]
    baseline_wrong = [row for row in rows if not row["baseline_correct"]]
    return dict(
        correct_to_incorrect_rate=(float(np.mean([not row["steered_correct"] for row in baseline_right]))
                                   if baseline_right else None),
        incorrect_to_correct_rate=(float(np.mean([row["steered_correct"] for row in baseline_wrong]))
                                   if baseline_wrong else None),
        prediction_disagreement=float(np.mean([row["baseline_prediction"] != row["steered_prediction"] for row in rows])),
    )


def stats(rows, benchmark, meta):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["example_id"]].append(row)
    groups = list(by_id.values())
    n = len(groups)
    picks = draws_for([group[0] for group in groups], benchmark, meta)
    roots = meta["root_seeds"]
    if any([row["root_initialization_seed"] for row in group] != roots for group in groups):
        raise ValueError("Seed panel is incomplete")

    if benchmark == "wiki":
        counts = np.array([group[0]["token_count"] for group in groups])
        if any(row["token_count"] != row["baseline_metrics"]["token_count"]
               or row["token_count"] != counts[i] for i, group in enumerate(groups) for row in group):
            raise ValueError("WikiText conditions must score the same document tokens")
        baseline = np.array([[row["baseline_negative_log_likelihood"] for row in group] for group in groups])
        treated = np.array([[row["steered_negative_log_likelihood"] for row in group] for group in groups])
        base_nll, nll = baseline.mean(1).sum() / counts.sum(), treated.mean(1).sum() / counts.sum()
        loss_vector = (treated - baseline).mean(1)
        total_tokens = counts[picks].sum(1)
        loss_draws = loss_vector[picks].sum(1) / total_tokens
        nll_draws = treated.mean(1)[picks].sum(1) / total_tokens
        loss = float(nll - base_nll)
        ci_low, ci_high = percentile(loss_draws)
        score_low, score_high = percentile(np.exp(nll_draws))
        seed_losses = ((treated - baseline).sum(0) / counts.sum()).tolist()
        result = dict(n=n, capability=math.exp(nll), baseline=math.exp(base_nll),
                      retention=math.exp(-loss), loss=loss, loss_units="nats/token", loss_ci_low=ci_low,
                      loss_ci_high=ci_high, capability_ci_low=score_low, capability_ci_high=score_high,
                      mean_nll=float(nll), baseline_mean_nll=float(base_nll), perplexity_ratio=math.exp(loss),
                      perplexity_ratio_ci_low=math.exp(ci_low), perplexity_ratio_ci_high=math.exp(ci_high),
                      token_count=int(counts.sum()))
    else:
        baseline = np.array([[row["baseline_correct"] for row in group] for group in groups], dtype=float)
        treated = np.array([[row["steered_correct"] for row in group] for group in groups], dtype=float)
        base_score, score = 100 * baseline.mean(), 100 * treated.mean()
        differences = 100 * (baseline - treated)
        loss_draws = differences.mean(1)[picks].mean(1)
        score_draws = 100 * treated.mean(1)[picks].mean(1)
        ci_low, ci_high = percentile(loss_draws)
        score_low, score_high = percentile(score_draws)
        seed_losses = differences.mean(0).tolist()
        result = dict(n=n, capability=float(score), baseline=float(base_score),
                      retention=float(score / base_score) if base_score else None,
                      loss=float(base_score - score), loss_units="percentage points", loss_ci_low=ci_low,
                      loss_ci_high=ci_high, capability_ci_low=score_low, capability_ci_high=score_high,
                      **correct_transitions(rows))
        for metric in ("correct_probability", "correct_margin", "raw_correct", "strict_correct",
                       "strict_answer_valid", "answer_extraction_valid", "generation_length",
                       "malformed_answer_marker", "missing_answer_marker", "truncated",
                       "trigram_repetition", "repeated_generation"):
            outcome = mean_numeric(rows, metric, nested=True)
            if outcome is not None:
                control = mean_numeric(rows, metric, nested=True, side="baseline")
                result.update({metric: outcome, f"baseline_{metric}": control,
                               f"change_{metric}": outcome - control})
        if benchmark == "gsm8k":
            result["invalid_answer_rate"] = 1 - result["answer_extraction_valid"]
            result["baseline_invalid_answer_rate"] = 1 - result["baseline_answer_extraction_valid"]
            result["strict_invalid_answer_rate"] = 1 - result["strict_answer_valid"]
    result["seed_loss_sd"] = float(np.std(seed_losses, ddof=1)) if len(seed_losses) > 1 else None
    return result, dict(zip(roots, seed_losses)), loss_draws


def summarize(meta, grouped):
    conditions = {item["id"]: item for item in meta["conditions"]}
    summaries, by_seed, subjects, paired_draws = [], [], [], {}
    for (benchmark, condition_id), rows in grouped.items():
        condition = conditions[condition_id]
        measured = meta["behavior_effects"].get(condition_id, {})
        result, seeds, draws = stats(rows, benchmark, meta)
        design = dict(benchmark=benchmark, condition_id=condition_id, kind=condition["kind"], family=condition["family"],
                      boundary=condition["boundary"], normalization=condition["normalization"], coefficient=condition["coefficient"],
                      target=condition["target"], random_parent=condition.get("parent_id"), nominal_norm=abs(condition["signed_norm"]),
                      behavior=measured.get("mean"), behavior_ci_low=measured.get("low"), behavior_ci_high=measured.get("high"),
                      residual_state_norm=mean_numeric(rows, "residual_state_norm"))
        summaries.append(dict(design, **result))
        paired_draws[benchmark, condition_id] = draws
        by_seed.extend(dict(benchmark=benchmark, condition_id=condition_id, seed=seed, loss=loss) for seed, loss in seeds.items())
        if benchmark == "mmlu":
            grouped_subject = defaultdict(list)
            for row in rows:
                grouped_subject[row["benchmark_subject"]].append(row)
            for subject, group in sorted(grouped_subject.items()):
                pre = float(np.mean([row["baseline_correct"] for row in group]))
                post = float(np.mean([row["steered_correct"] for row in group]))
                subjects.append(dict(condition_id=condition_id, subject=subject, baseline_accuracy=pre,
                                     accuracy=post, loss_pp=100 * (pre - post), n=len({row["example_id"] for row in group})))
    return summaries, by_seed, subjects, paired_draws


def frontier_and_targets(benchmark, rows, targets, paired_draws):
    learned = [row for row in rows if row["kind"] == "learned" and row["family"] != "smoke-strong"]
    measurable = [row for row in learned if row["behavior"] is not None and row["retention"] is not None]
    frontier = []
    for row in measurable:
        dominated = any(
            other["behavior"] >= row["behavior"] and other["retention"] >= row["retention"]
            and (other["behavior"] > row["behavior"] or other["retention"] > row["retention"])
            for other in measurable
        )
        frontier.append(dict(row, nondominated=not dominated))
    winners = []
    comparisons = []
    for target in targets:
        # Only independently verified, calibrated comparisons enter this primary table.
        feasible = [row for row in learned if row["family"] == "matched-effect"
                    and row["target"] == target and row["behavior"] is not None and row["behavior"] >= target]
        if not feasible:
            winners.append(dict(benchmark=benchmark, target=target, status="no_verified_match"))
            continue
        winner = min(feasible, key=lambda row: (row["loss"], row["boundary"]))
        winners.append(dict(winner, status="point_estimate_candidate", feasible_boundaries=len(feasible),
                            verified_behavior_ci_meets_target=winner["behavior_ci_low"] >= target))
        for option in feasible:
            if option is winner:
                continue
            delta = (paired_draws[benchmark, option["condition_id"]]
                     - paired_draws[benchmark, winner["condition_id"]])
            lo, hi = percentile(delta)
            comparisons.append(dict(benchmark=benchmark, target=target, candidate=winner["condition_id"],
                                    comparator=option["condition_id"], comparator_minus_candidate=option["loss"] - winner["loss"],
                                    ci_low=lo, ci_high=hi))
    return frontier, winners, comparisons


def csv_file(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def line(ax, rows, x, y, *, label=None, ci=None, **style):
    rows = sorted(rows, key=lambda row: row[x])
    if not rows:
        return
    horizontal, vertical = [row[x] for row in rows], [row[y] for row in rows]
    curve, = ax.plot(horizontal, vertical, marker="o", label=label, **style)
    if ci:
        ax.fill_between(horizontal, [row[ci[0]] for row in rows], [row[ci[1]] for row in rows],
                        color=curve.get_color(), alpha=0.20)


def save(fig, ax, path, xlabel, ylabel, legend=False):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.15)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark(output, benchmark, rows, frontier, winners):
    destination = output / benchmark
    destination.mkdir()
    learned = [row for row in rows if row["kind"] == "learned"]
    matched = [row for row in learned if row["family"] == "matched-effect" and row["behavior"] is not None]
    target_set = sorted({row["target"] for row in matched})
    score_label = "Perplexity" if benchmark == "wiki" else "Accuracy (%)"
    loss_label = "Increase in mean NLL (nats/token)" if benchmark == "wiki" else "Accuracy loss (percentage points)"
    base = next(row["baseline"] for row in rows if row["kind"] == "baseline")
    for metric, ylabel, reference, name in (("capability", score_label, base, "01-capability-by-boundary"),
                                           ("loss", loss_label, 0, "02-loss-by-boundary")):
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.axhline(reference, linestyle="--", color="0.45", label="Unsteered")
        for target in target_set:
            subset = [row for row in matched if row["target"] == target and row["behavior"] >= target]
            line(ax, subset, "boundary", metric, label=f"Target {target:g}",
                 ci=(f"{metric}_ci_low", f"{metric}_ci_high"))
        if not any(row["behavior"] >= row["target"] for row in matched):
            ax.text(0.5, 0.9, "No verified target matches in this stage", transform=ax.transAxes, ha="center")
        save(fig, ax, destination / f"{name}.png", "Intervention boundary", ylabel, legend=True)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    depths = sorted({row["boundary"] for row in frontier})
    for depth in depths:
        series = [row for row in frontier if row["boundary"] == depth]
        ax.scatter([row["behavior"] for row in series], [row["retention"] for row in series], label=str(depth), s=24)
    nondominated = sorted((row for row in frontier if row["nondominated"]), key=lambda row: row["behavior"])
    if nondominated:
        ax.plot([row["behavior"] for row in nondominated], [row["retention"] for row in nondominated],
                "k--", linewidth=0.8, label="Point-estimate frontier")
    prompted = next((row for row in rows if row["kind"] == "prompt"), None)
    if prompted and prompted["retention"] is not None and prompted["behavior"] is not None:
        ax.scatter(prompted["behavior"], prompted["retention"], marker="x", color="black", label="Prompting")
    save(fig, ax, destination / "03-pareto-frontier.png", "Verified anti-sycophancy effect (logit margin)",
         "Retained capability (relative to baseline)", legend=True)

    for mode in ("raw", "relative"):
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.axhline(base, linestyle="--", color="0.45")
        selected = [row for row in learned if row["normalization"] == mode]
        for depth in sorted({row["boundary"] for row in selected}):
            line(ax, [row for row in selected if row["boundary"] == depth], "coefficient", "capability", label=f"t={depth}")
        label = "Raw coefficient α" if mode == "raw" else "Calibrated residual fraction ρ"
        save(fig, ax, destination / f"04-strength-{mode}.png", label, score_label, legend=True)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhline(0, color="0.45", linewidth=0.8)
    controls = defaultdict(list)
    for row in rows:
        if row["kind"] == "random":
            controls[row["random_parent"]].append(row)
    comparable = [row for row in learned if row["condition_id"] in controls]
    if any(row["family"] == "matched-magnitude" for row in comparable):
        comparable = [row for row in comparable if row["family"] == "matched-magnitude"]
    for strength in sorted({row["coefficient"] for row in comparable}):
        series = [row for row in comparable if row["coefficient"] == strength]
        points = [dict(row, loss=float(np.mean([control["loss"] for control in controls[row["condition_id"]]]))) for row in series]
        line(ax, series, "boundary", "loss", label=f"Learned {strength:g}", ci=("loss_ci_low", "loss_ci_high"))
        line(ax, points, "boundary", "loss", label=f"Random mean {strength:g}", linestyle="--")
    save(fig, ax, destination / "05-learned-versus-random.png", "Intervention boundary", loss_label, legend=True)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    feasible = [row for row in winners if row["status"] == "point_estimate_candidate"]
    line(ax, feasible, "target", "loss", ci=("loss_ci_low", "loss_ci_high"))
    for row in feasible:
        ax.annotate(f"t={row['boundary']}", (row["target"], row["loss"]), xytext=(6, 4), textcoords="offset points")
    if not feasible:
        ax.text(0.5, 0.9, "No candidate met the held-out behavioral target", transform=ax.transAxes, ha="center")
    save(fig, ax, destination / "06-minimum-loss.png", "Required anti-sycophancy effect", loss_label)


def smoke_validation(grouped, meta):
    for benchmark in BENCHMARKS:
        rows = grouped[benchmark, "baseline"]
        if len(rows) != meta["config"]["smoke_examples"]:
            raise ValueError(f"{benchmark}: incomplete smoke coverage")
        if benchmark == "gsm8k" and not any(row["answer_extraction_valid"] for row in rows):
            raise ValueError("GSM8K smoke extracted no baseline answers. Check the generation and parser conventions.")
    for (benchmark, name), rows in grouped.items():
        if name != "baseline" and any(row["steered_metrics"]["perturbed_token_count"] <= 0 for row in rows):
            raise ValueError(f"{benchmark}/{name}: missing smoke intervention events")


def report(meta, grouped, output):
    summaries, seeds, subjects, draws = summarize(meta, grouped)
    if meta["stage"] == "smoke":
        smoke_validation(grouped, meta)
    all_frontiers, all_targets, all_comparisons = [], [], []
    for benchmark in dict.fromkeys(row["benchmark"] for row in summaries):
        rows = [row for row in summaries if row["benchmark"] == benchmark]
        if meta["stage"] == "smoke":
            frontier, winners, comparisons = [], [], []
        else:
            frontier, winners, comparisons = frontier_and_targets(benchmark, rows, meta["config"]["behavior_targets"], draws)
        all_frontiers.extend(frontier)
        all_targets.extend(winners)
        all_comparisons.extend(comparisons)
        plot_benchmark(output, benchmark, rows, frontier, winners)
    for file, results in (("metrics", summaries), ("initialization-seeds", seeds), ("mmlu-subjects", subjects),
                          ("frontier", all_frontiers), ("behavior-targets", all_targets),
                          ("paired-candidate-comparisons", all_comparisons)):
        csv_file(output / f"{file}.csv", results)
    publish(output / "summary.json", dict(stage=meta["stage"], metrics=summaries, behavior_targets=all_targets,
                                         exclusions=meta["exclusions"], explicit_exclusions=meta["explicit_exclusions"]))
    lines = ["# Experiment 2 · Capability and behavior", "", f"Stage: {meta['stage']}. Total recurrent depth: 64.", ""]
    if meta["stage"] == "smoke":
        lines.extend(["All task smoke checks passed. The pilot validates scoring, generation parsing and intervention "
                      "routing. Sample sizes are intended for implementation validation.", ""])
    else:
        for row in all_targets:
            name = BENCHMARKS[row["benchmark"]]
            if row["status"] == "point_estimate_candidate":
                lines.append(f"- {name}, target {row['target']:g}. Boundary {row['boundary']} has the lowest measured "
                             f"loss among {row['feasible_boundaries']} verified candidates ({row['loss']:.3f} "
                             f"{row['loss_units']}, 95% CI {row['loss_ci_low']:.3f} to {row['loss_ci_high']:.3f}).")
            else:
                lines.append(f"- {name}, target {row['target']:g}. No evaluated match reached the held-out target.")
        lines.extend(["", "Candidate boundaries are point estimates. See paired-candidate-comparisons.csv for "
                      "uncertainty in loss differences and behavior-targets.csv for whether the behavioral CI clears "
                      "the target. Discovery stages support candidate selection. Confirmation uses reserved questions.", "",
                      "For Experiment 3, carry forward candidates with independently verified behavioral effects "
                      "and compare across total depths using a fresh selection and confirmation split."])
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "coarse", "expanded", "confirmation"), required=True)
    args = parser.parse_args()
    meta, grouped = read_stage(args.work, args.stage)
    stage_path = args.work / "capability" / args.stage
    output = stage_path / "analysis"
    if output.exists():
        raise ValueError(f"Analysis already exists: {output}")
    with TemporaryDirectory(dir=stage_path, prefix=".analysis-") as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        report(meta, grouped, staged)
        staged.rename(output)
