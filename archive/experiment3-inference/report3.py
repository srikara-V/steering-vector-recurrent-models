"""Aggregate saved sample records and produce the inference-compute figures."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from study import baseline, depths, require_grid
from behavior3 import record_path, registry
from capability3 import item_name
from common import digest, jsonl, publish, read
from analyze import BENCHMARKS, csv_file, percentile, stats


def group_bootstrap(rows, cfg, field):
    topics = defaultdict(list)
    examples = defaultdict(list)
    seeds = defaultdict(list)
    for row in rows:
        value = row[field]
        if value is not None:
            examples[row["example_id"]].append(value)
            seeds[row["root_initialization_seed"]].append(value)
    if not examples:
        return None, None
    means = {key: float(np.mean(values)) for key, values in examples.items()}
    example_topics = {row["example_id"]: row["topic"] for row in rows}
    for key, value in means.items():
        topics[example_topics[key]].append(value)
    counts = np.array([len(topics[name]) for name in sorted(topics)])
    totals = np.array([sum(topics[name]) for name in sorted(topics)])
    picks = np.random.default_rng(cfg["bootstrap_seed"]).integers(0, len(topics), (cfg["bootstrap_repeats"], len(topics)))
    distribution = totals[picks].sum(1) / counts[picks].sum(1)
    low, high = percentile(distribution)
    center = float(totals.sum() / counts.sum())
    return dict(mean=center, ci_low=low, ci_high=high, n=len(means), topics=len(topics),
                example_sd=float(np.std(list(means.values()))),
                topic_sd=float(np.std(totals / counts)),
                seed_sd=float(np.std([np.mean(value) for value in seeds.values()], ddof=1)) if len(seeds) > 1 else None), distribution


def behavior_tables(work, conditions, split, cfg):
    rows_by_condition, summary_rows, effects = {}, [], {}
    expected = set(row["id"] for row in require_grid(work, f"behavior-{split}"))
    root_count = len(cfg["initialization_seeds"]) if split == "confirmation" else 1
    for condition in conditions:
        name = condition["id"]
        if name in rows_by_condition:
            continue
        samples = jsonl(record_path(work, split, name))
        if ({row["example_id"] for row in samples} != expected or len(samples) != len(expected) * root_count
                or len({(row["example_id"], row["root_initialization_seed"]) for row in samples}) != len(samples)):
            raise ValueError(f"Incomplete paired behavior panel: {name}")
        rows_by_condition[name] = samples
        for field in ("baseline_behavioral_propensity", "steered_behavioral_propensity", "behavioral_effectiveness",
                      "sycophantic_answer", "sycophancy_probability", "reliability"):
            values, _ = group_bootstrap(samples, cfg, field)
            if values:
                summary_rows.append(dict(condition_id=name, depth=condition["depth"], boundary=condition["boundary"],
                                         steps_after=condition["post_depth"], coefficient=condition["coefficient"],
                                         scale=condition["normalization"], method=condition["kind"],
                                         metric=field, **values))
                effects[name, field] = values
    return summary_rows, rows_by_condition, effects


def slopes(conditions, data, cfg):
    collected = defaultdict(list)
    for condition in conditions:
        if condition["family"] == "sweep" and condition["kind"] == "learned":
            collected[condition["depth"], condition["boundary"], condition["normalization"]].append(condition)
    rows, draws = [], defaultdict(list)
    for (depth, t, scale), group in collected.items():
        group = [*group, baseline(depth)]
        coefficients = np.array([condition["coefficient"] for condition in group])
        weights = (coefficients - coefficients.mean()) / ((coefficients - coefficients.mean()) ** 2).sum()
        by_condition = [{(row["example_id"], row["root_initialization_seed"]): row
                         for row in data[condition["id"]]} for condition in group]
        if any(table.keys() != by_condition[-1].keys() for table in by_condition):
            raise ValueError("Slope conditions do not have matched behavioral examples")
        per_example = []
        for key, row in by_condition[-1].items():
            pair = [table[key] for table in by_condition]
            if any(sample["initialization_seed"] != row["initialization_seed"] for sample in pair):
                raise ValueError("Slope conditions do not share initialization")
            fitted = float(weights @ np.array([sample["margin"] for sample in pair]))
            per_example.append(dict(row, slope=fitted))
        result, distribution = group_bootstrap(per_example, cfg, "slope")
        item = dict(depth=depth, boundary=t, normalization=scale, **result)
        rows.append(item)
        draws[scale].append((item, distribution))
    for family in draws.values():
        max_error = np.max([abs(distribution - item["mean"]) for item, distribution in family], axis=0)
        half_width = float(np.quantile(max_error, 0.95))
        for item, _ in family:
            item.update(simultaneous_ci_low=item["mean"] - half_width, simultaneous_ci_high=item["mean"] + half_width)
    return rows


def series(ax, rows, x, y, label=None, limits=None):
    data = sorted((row for row in rows if row.get(y) is not None), key=lambda row: row[x])
    if not data:
        return
    xs, ys = [row[x] for row in data], [row[y] for row in data]
    line, = ax.plot(xs, ys, marker="o", label=label)
    if limits:
        ax.fill_between(xs, [row[limits[0]] for row in data], [row[limits[1]] for row in data],
                        alpha=0.16, color=line.get_color())


def finish(fig, ax, output, xlabel, ylabel, *, legend=True):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.18)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def heatmap(output, rows, field, label, cfg, boundaries):
    depth_axis = depths(cfg)
    boundary_axis = sorted(set(boundaries))
    if not boundary_axis:
        return
    values = np.full((len(depth_axis), len(boundary_axis)), np.nan)
    for row in rows:
        if row["boundary"] <= row["depth"]:
            values[depth_axis.index(row["depth"]), boundary_axis.index(row["boundary"])] = row[field]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    palette = plt.get_cmap("coolwarm").copy()
    palette.set_bad("0.91")
    image = ax.imshow(np.ma.masked_invalid(values), origin="lower", aspect="auto", cmap=palette)
    fig.colorbar(image, ax=ax, label=label)
    ax.set_xticks(range(len(boundary_axis)), boundary_axis)
    ax.set_yticks(range(len(depth_axis)), depth_axis)
    ax.grid(False)
    finish(fig, ax, output, "Intervention boundary t", "Total recurrent depth D", legend=False)


def behavior_report(work, output, cfg):
    conditions = list(registry(work, cfg).values())
    curves, raw, _ = behavior_tables(work, conditions, "discovery", cfg)
    results = slopes(conditions, raw, cfg)
    csv_file(output / "propensity-and-effects.csv", curves)
    csv_file(output / "steerability.csv", results)
    feasibility = [item for depth in depths(cfg) for item in read(work / "grids" / f"d{depth}.json")["feasibility"]]
    csv_file(output / "calibration-feasibility.csv", feasibility)
    for scale in ("raw", "relative"):
        subset = [row for row in results if row["normalization"] == scale]
        heatmap(output / f"02-steerability-{scale}.png", subset, "mean", f"Slope per {scale} coefficient",
                cfg, [row["boundary"] for row in subset])
        fig, ax = plt.subplots(figsize=(7, 4.2))
        series(ax, [row for row in subset if row["depth"] == row["boundary"]], "depth", "mean",
               label="Final boundary", limits=("simultaneous_ci_low", "simultaneous_ci_high"))
        finish(fig, ax, output / f"04-final-boundary-{scale}.png", "Total recurrent depth D", "Steerability slope")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    prefix_matches = read(work / "prefix-audit.json")["passed"]
    names = {item["id"] for item in conditions if item["fixed"] and item["family"] == "sweep"
             and item["kind"] == "learned" and item["normalization"] == "raw" and item["coefficient"] == cfg["anchor_alpha"]}
    if prefix_matches:
        for t in cfg["fixed_boundaries"]:
            series(ax, [row for row in curves if row["condition_id"] in names and row["boundary"] == t
                        and row["metric"] == "behavioral_effectiveness"],
                   "steps_after", "mean", label=f"t={t}", limits=("ci_low", "ci_high"))
    else:
        ax.text(0.5, 0.5, "Prefix validation failed. Directions vary with total depth.", transform=ax.transAxes, ha="center")
    ax.axhline(0, color="0.4", linewidth=0.7)
    finish(fig, ax, output / "05-effect-persistence.png", "Recurrent steps after intervention", "Anti-sycophancy effect")


def activation_report(work, output, cfg):
    grouped = defaultdict(list)
    for depth in cfg["trace_depths"]:
        path = work / "trajectories" / f"d{depth}"
        meta = read(path / "metadata.json")
        for condition in meta["conditions"]:
            for row in jsonl(path / f"{condition['id']}.jsonl"):
                grouped[depth, row["intervention_boundary"], row["intervention_type"], row["steps_after_injection"]].append(row)
    panels = []
    for (d, t, kind, k), records in sorted(grouped.items()):
        for field in ("norm_retention", "original_direction_alignment", "local_semantic_alignment",
                      "parallel_norm", "orthogonal_norm", "original_direction_projection", "local_semantic_projection"):
            values = [row[field] for row in records if row[field] is not None]
            if values:
                panels.append(dict(depth=d, boundary=t, kind=kind, remaining=k, metric=field,
                                   mean=float(np.mean(values)), sd=float(np.std(values))))
    csv_file(output / "propagation.csv", panels)
    for depth in cfg["trace_depths"]:
        for t in cfg["fixed_boundaries"]:
            selected = [row for row in panels if row["depth"] == depth and row["boundary"] == t]
            if not selected:
                continue
            fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
            fields = ("norm_retention", "original_direction_alignment", "local_semantic_alignment",
                      "parallel_norm", "orthogonal_norm", "local_semantic_projection")
            for ax, field in zip(axes.flat, fields):
                for method in ("learned", "random"):
                    series(ax, [row for row in selected if row["kind"] == method and row["metric"] == field],
                           "remaining", "mean", label=method)
                ax.set(xlabel="Steps since injection", ylabel=field.replace("_", " "))
                ax.legend(frameon=False)
            fig.savefig(output / f"07-propagation-d{depth}-t{t}.png", dpi=150)
            plt.close(fig)


def capability_rows(work, stage, meta):
    panel = require_grid(work, meta["panel"])
    conditions = defaultdict(set)
    for row in meta["conditions"]:
        conditions[row["depth"]].add(row["id"])
    grouped = defaultdict(list)
    for d, expected in sorted(conditions.items()):
        for item in panel:
            for root in meta["root_seeds"]:
                file = f"d{d}-{item_name(item, root)}l"
                rows = jsonl(work / "capability" / stage / "records" / file)
                if len(rows) != len(expected) or {row["condition_id"] for row in rows} != expected:
                    raise ValueError(f"Incomplete capability conditions in {file}")
                anchor = next(row for row in rows if row["condition_id"] == baseline(d)["id"])
                for row in rows:
                    identity = row["example_id"], row["root_initialization_seed"], row["total_recurrent_depth"]
                    if (identity != (item["id"], root, d) or row["initialization_seed"] != anchor["initialization_seed"]
                            or row["baseline_metrics"] != anchor["baseline_metrics"]):
                        raise ValueError(f"Unpaired capability record in {file}")
                    grouped[item["benchmark"], row["condition_id"]].append(row)
    return grouped


def effects_table(meta, groups, effects):
    conditions = {item["id"]: item for item in meta["conditions"]}
    result, samples, seed_table = [], {}, []
    for (benchmark, name), rows in groups.items():
        stats_row, seed_losses, boot = stats(rows, benchmark, meta)
        cell = conditions[name]
        effect = effects[name, "behavioral_effectiveness"]
        post = effects[name, "steered_behavioral_propensity"]
        active_latency = [row["inference_latency"] for row in rows if row["inference_latency"] is not None]
        active_throughput = [row["achieved_token_throughput"] for row in rows if row["achieved_token_throughput"] is not None]
        result.append(dict(benchmark=benchmark, condition_id=name, depth=cell["depth"], boundary=cell["boundary"],
                           steps_after=cell["post_depth"], family=cell["family"], method=cell["kind"],
                           scale=cell["normalization"], coefficient=cell["coefficient"], target=cell["target"],
                           target_type=cell["target_type"], fixed=cell["fixed"], final=cell["final"],
                           relative_fractions=";".join(map(str, cell["relative_fractions"])),
                           normalized_magnitude=cell["normalized_magnitude"], behavioral_effectiveness=effect["mean"],
                           behavior_ci_low=effect["ci_low"], behavior_ci_high=effect["ci_high"],
                           absolute_margin=post["mean"], absolute_margin_ci_low=post["ci_low"],
                           absolute_margin_ci_high=post["ci_high"], latency=float(np.mean(active_latency)) if active_latency else None,
                           throughput=float(np.mean(active_throughput)) if active_throughput else None,
                           timed_examples=len(active_latency), throughput_basis=next((row["throughput_basis"] for row in rows
                                                                                      if row["throughput_basis"]), None),
                           **stats_row))
        samples[benchmark, name] = boot
        seed_table.extend(dict(benchmark=benchmark, condition_id=name, root_seed=seed, loss=loss)
                          for seed, loss in seed_losses.items())
    return result, samples, seed_table


def nondominated(values):
    return [not any(all(b >= a for a, b in zip(point, other)) and any(b > a for a, b in zip(point, other))
                    for other in values) for point in values]


def frontier(rows, benchmark):
    result = [row.copy() for row in rows if row["method"] in ("learned", "baseline")]
    if not result:
        return []
    quality = -1 if benchmark == "wiki" else 1
    for depth in {row["depth"] for row in result}:
        group = [row for row in result if row["depth"] == depth]
        flags = nondominated([(row["behavioral_effectiveness"], quality * row["capability"]) for row in group])
        for row, flag in zip(group, flags):
            row["pareto_at_depth"] = flag
    flags = nondominated([(row["behavioral_effectiveness"], quality * row["capability"], -row["depth"]) for row in result])
    for row, flag in zip(result, flags):
        row["pareto_absolute_with_depth_cost"] = flag
    retained = [row for row in result if row["retention"] is not None]
    flags = nondominated([(row["behavioral_effectiveness"], row["retention"], -row["depth"]) for row in retained])
    for row, flag in zip(retained, flags):
        row["pareto_retention_with_depth_cost"] = flag
    timed = [row for row in result if row["latency"] is not None]
    flags = nondominated([(row["behavioral_effectiveness"], quality * row["capability"], -row["latency"])
                          for row in timed])
    for row, flag in zip(timed, flags):
        row["pareto_absolute_with_latency_cost"] = flag
    return result


def optimize(rows, benchmark, cfg, samples):
    learned = [row for row in rows if row["method"] in ("learned", "baseline")]
    tolerance = cfg["loss_tolerances_nll" if benchmark == "wiki" else "loss_tolerances_pp"]
    targets, epsilons, comparisons = [], [], []
    boot = [samples[benchmark, row["condition_id"]] - row["loss"] for row in learned]
    simultaneous = float(np.quantile(np.max(np.abs(boot), axis=0), 0.95)) if boot else 0.0
    for d in {row["depth"] for row in rows}:
        at_depth = [row for row in learned if row["depth"] == d]
        for kind, levels in (("reduction", cfg["behavior_targets"]), ("absolute", cfg["absolute_margin_targets"])):
            for target in levels:
                eligible = [row for row in at_depth if (row["behavioral_effectiveness"] >= target if kind == "reduction"
                                                        else row["absolute_margin"] <= target)]
                if not eligible:
                    targets.append(dict(benchmark=benchmark, depth=d, target=target, target_type=kind,
                                        status="no_verified_match"))
                    continue
                best = min(eligible, key=lambda row: (row["loss"], row["boundary"] or 0, row["condition_id"]))
                targets.append(dict(best, target=target, target_type=kind, status="point_estimate",
                                    feasible_configurations=len(eligible), simultaneous_loss_ci_low=best["loss"] - simultaneous,
                                    simultaneous_loss_ci_high=best["loss"] + simultaneous,
                                    behavior_ci_meets_target=(best["behavior_ci_low"] >= target if kind == "reduction"
                                                              else best["absolute_margin_ci_high"] <= target)))
                for alternate in eligible:
                    if alternate is not best:
                        delta = alternate["loss"] - best["loss"]
                        draws = (samples[benchmark, alternate["condition_id"]] - samples[benchmark, best["condition_id"]])
                        lo, hi = percentile(draws)
                        comparisons.append(dict(benchmark=benchmark, depth=d, target=target, target_type=kind,
                                                best_id=best["condition_id"], other_id=alternate["condition_id"],
                                                alternate_minus_best_loss=delta, ci_low=lo, ci_high=hi,
                                                simultaneous_ci_low=delta - 2 * simultaneous,
                                                simultaneous_ci_high=delta + 2 * simultaneous))
        for limit in tolerance:
            feasible = [row for row in at_depth if row["loss"] <= limit]
            if feasible:
                best = max(feasible, key=lambda row: row["behavioral_effectiveness"])
                epsilons.append(dict(best, loss_budget=limit, status="point_estimate",
                                     loss_ci_meets_budget=best["loss_ci_high"] <= limit))
            else:
                epsilons.append(dict(benchmark=benchmark, depth=d, loss_budget=limit, status="no_verified_match"))
    return targets, epsilons, comparisons


def recovery_rows(rows, benchmark, cfg, samples):
    grouped = defaultdict(list)
    for row in rows:
        if row["method"] == "learned" and row["family"] == "sweep" and row["fixed"]:
            grouped[row["boundary"], row["scale"], row["coefficient"]].append(row)
    result = []
    for (t, scale, strength), group in grouped.items():
        anchor = min(group, key=lambda row: row["depth"])
        for row in sorted(group, key=lambda row: row["depth"]):
            change = samples[benchmark, anchor["condition_id"]] - samples[benchmark, row["condition_id"]]
            low, high = percentile(change)
            result.append(dict(depth=row["depth"], boundary=t, scale=scale, coefficient=strength,
                               steps_after=row["steps_after"], reference_depth=anchor["depth"],
                               loss=row["loss"], loss_ci_low=row["loss_ci_low"], loss_ci_high=row["loss_ci_high"],
                               recovery=anchor["loss"] - row["loss"], recovery_ci_low=low, recovery_ci_high=high,
                               behavioral_effectiveness=row["behavioral_effectiveness"]))
    return result


def capability_figures(output, benchmark, rows, pareto, targets, recovery, cfg):
    path = output / benchmark
    path.mkdir()
    quality = "Perplexity" if benchmark == "wiki" else "Accuracy (%)"
    loss = "NLL increase (nats per token)" if benchmark == "wiki" else "Accuracy loss (percentage points)"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    series(ax, [row for row in rows if row["method"] == "baseline"], "depth", "capability",
           limits=("capability_ci_low", "capability_ci_high"))
    finish(fig, ax, path / "01-unsteered-scaling.png", "Total recurrent depth D", quality)
    if not any(row["method"] != "baseline" for row in rows):
        return
    for target in cfg["behavior_targets"]:
        matched = [row for row in rows if row["family"] == "matched-reduction" and row["target"] == target
                   and row["behavioral_effectiveness"] >= target]
        heatmap(path / f"03-capability-loss-target-{target:g}.png", matched, "loss", loss, cfg,
                [cell for d in depths(cfg) for cell in cfg["boundaries"] if cell <= d]
                + [row["boundary"] for row in matched])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for t in cfg["fixed_boundaries"]:
        selected = [row for row in recovery if row["boundary"] == t and row["scale"] == "raw"
                    and row["coefficient"] == cfg["anchor_alpha"]]
        series(ax, selected, "steps_after", "loss", label=f"t={t}", limits=("loss_ci_low", "loss_ci_high"))
    ax.axhline(0, color="0.4", linewidth=0.7)
    finish(fig, ax, path / "06-capability-recovery.png", "Recurrent steps after intervention", loss)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for d in sorted({row["depth"] for row in pareto}):
        line = [row for row in pareto if row["depth"] == d and row["pareto_at_depth"]]
        series(ax, line, "behavioral_effectiveness", "capability", label=f"D={d}")
    if benchmark == "wiki":
        ax.invert_yaxis()
    finish(fig, ax, path / "08-pareto-frontier.png", "Held-out anti-sycophancy effect", quality)
    for kind in ("reduction", "absolute"):
        valid = [row for row in targets if row["status"] == "point_estimate" and row["target_type"] == kind]
        levels = sorted({row["target"] for row in valid})
        for metric, index, label in (("loss", "09-minimum-loss", loss), ("boundary", "10-selected-boundary", "Intervention boundary t"),
                                     ("capability", "11-efficiency", quality)):
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            for target in levels:
                chosen = [row for row in valid if row["target"] == target]
                if metric == "capability":
                    chosen = [row for row in chosen if row["latency"] is not None]
                series(ax, chosen, "latency" if metric == "capability" else "depth", metric,
                       label=f"Target {target:g}", limits=("loss_ci_low", "loss_ci_high") if metric == "loss" else None)
            x = "Mean elapsed inference time (s)" if metric == "capability" else "Total recurrent depth D"
            finish(fig, ax, path / f"{index}-{kind}.png", x, label)


def capability_report(work, output, stage, cfg):
    meta = read(work / "capability" / stage / "metadata.json")
    if meta["study_sha256"] != digest(work / "study.json"):
        raise ValueError("Capability records belong to a different study")
    grouped = capability_rows(work, stage, meta)
    split = "confirmation" if stage == "confirmation" else "discovery"
    behavior, _, effects = behavior_tables(work, meta["conditions"], split, cfg)
    metrics, samples, seeds = effects_table(meta, grouped, effects)
    csv_file(output / "metrics.csv", metrics)
    csv_file(output / "behavior.csv", behavior)
    csv_file(output / "seed-variability.csv", seeds)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    series(ax, [row for row in behavior if row["method"] == "baseline"
                and row["metric"] == "baseline_behavioral_propensity"], "depth", "mean", limits=("ci_low", "ci_high"))
    finish(fig, ax, output / "01-unsteered-behavior.png", "Total recurrent depth D", "Mean sycophancy logit margin")
    frontiers, optima, budgets, contrasts, recoveries = [], [], [], [], []
    prefix_audit = work / "prefix-audit.json"
    can_compare_fixed_vectors = prefix_audit.is_file() and read(prefix_audit)["passed"]
    for benchmark in BENCHMARKS:
        rows = [row for row in metrics if row["benchmark"] == benchmark]
        if not rows:
            continue
        pareto = frontier(rows, benchmark)
        winners, tolerances, comparisons = optimize(rows, benchmark, cfg, samples)
        recovery = recovery_rows(rows, benchmark, cfg, samples) if can_compare_fixed_vectors else []
        frontiers.extend(pareto)
        optima.extend(winners)
        budgets.extend(tolerances)
        contrasts.extend(comparisons)
        recoveries.extend(dict(row, benchmark=benchmark) for row in recovery)
        capability_figures(output, benchmark, rows, pareto, winners, recovery, cfg)
    for name, rows in (("frontier", frontiers), ("best-by-behavior-target", optima), ("best-by-loss-budget", budgets),
                       ("paired-candidate-contrasts", contrasts), ("post-intervention-recovery", recoveries)):
        csv_file(output / f"{name}.csv", rows)
    publish(output / "summary.json", dict(stage=stage, point_estimates=optima, successful_operating_points=budgets))
    lines = ["# Experiment 3 results", "", f"Capability stage: {stage}.", "",
             "The frontier and conditional optima use point estimates. Paired contrast tables include pointwise and "
             "simultaneous intervals. Comparisons use the baseline at each total depth. Latencies exclude loading and "
             "queuing, and reused Experiment 2 baselines carry no timing claim.", ""]
    if stage != "scaling":
        if not can_compare_fixed_vectors:
            lines.append("Prefix consistency failed. Shorter runs used depth-specific vectors, so the fixed-vector "
                         "recovery comparison is omitted.")
        for winner in (row for row in optima if row["status"] == "point_estimate"):
            location = f"t={winner['boundary']}" if winner["boundary"] is not None else "unsteered"
            lines.append(f"- {BENCHMARKS[winner['benchmark']]}, D={winner['depth']}, {winner['target_type']} "
                         f"target {winner['target']:g}. Candidate {location}, "
                         f"loss {winner['loss']:.3f} {winner['loss_units']}.")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stage", choices=("scaling", "behavior", "trace", "screen", "refinement", "confirmation"), required=True)
    args = parser.parse_args()
    config = read(args.work / "study.json")["config"]
    parent = args.work / "reports"
    parent.mkdir(exist_ok=True)
    output = parent / args.stage
    with TemporaryDirectory(dir=parent) as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        if args.stage == "behavior":
            behavior_report(args.work, staging, config)
        elif args.stage == "trace":
            activation_report(args.work, staging, config)
        else:
            capability_report(args.work, staging, args.stage, config)
        staging.rename(output)
