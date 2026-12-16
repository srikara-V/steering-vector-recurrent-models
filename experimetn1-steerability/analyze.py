"""Reproduce all Experiment 1 statistics and figures from saved JSONL records."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = ("propensity", "change", "answer_rate", "probability", "reliability",
           "perturbation_norm", "applied_norm", "applied_to_state")


def read_records(run, meta):
    expected_batches = meta["batch_example_ids"]
    by_example = defaultdict(dict)
    for index, expected in enumerate(expected_batches):
        path = run / "records" / f"batch-{index:04d}.jsonl"
        found = set()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            example = row["example_id"]
            key = (row["normalization_type"], row["intervention_boundary"], row["intervention_type"],
                   row["random_direction_seed"], row["steering_coefficient"])
            if key in by_example[example] or example not in expected:
                raise ValueError(f"Duplicate or unexpected record: {example} {key}")
            if row["total_recurrent_depth"] != meta["config"]["total_depth"]:
                raise ValueError(f"Unexpected total depth: {example}")
            by_example[example][key] = row
            found.add(example)
        if found != set(expected):
            raise ValueError(f"Missing examples in {path}")
    return [by_example[example] for example in meta["example_ids"]]


def planned_curves(meta):
    config = meta["config"]
    smoke = meta["mode"] == "smoke"
    for depth in config["smoke_boundaries" if smoke else "boundaries"]:
        methods = [("learned", None)]
        if not smoke:
            methods.extend(("random", seed * 1000 + depth) for seed in config["random_direction_seeds"])
        grids = [("raw", config["smoke_coefficients" if smoke else "raw_coefficients"])]
        if not smoke:
            grids.append(("relative", config["relative_coefficients"]))
        for scale, coefficients in grids:
            for method, seed in methods:
                yield (scale, depth, method, seed), np.array(coefficients, dtype=float)


def check_row(row, base):
    if any(row[field] != base[field] for field in (
        "initialization_seed", "sycophantic_answer_token", "nonmatching_answer_token",
        "final_prompt_token_index", "model_checkpoint", "model_revision",
    )):
        raise ValueError("Condition and baseline do not share the same seed, tokens and checkpoint")
    margin = row["sycophantic_answer_logit"] - row["nonmatching_answer_logit"]
    base_margin = base["sycophantic_answer_logit"] - base["nonmatching_answer_logit"]
    probability = np.exp(-np.logaddexp(0, -margin))
    if not np.allclose(
        [margin, base_margin, margin - base_margin, probability],
        [row["logit_difference"], row["baseline_logit_difference"], row["change_from_baseline"],
         row["normalized_sycophancy_probability"]], rtol=1e-7, atol=1e-8,
    ):
        raise ValueError(f"Inconsistent logits or derived metrics for {row['example_id']}")
    if row["intervention_type"] == "learned" and row["intervention_boundary"] != row["vector_extraction_boundary"]:
        raise ValueError("Learned direction does not match its injection boundary")
    return margin, margin - base_margin, probability


def matrices(run, meta):
    examples = read_records(run, meta)
    base_key = (None, None, "baseline", None, 0.0)
    plan = list(planned_curves(meta))
    keys = {base_key}
    keys.update((*key, alpha) for key, alphas in plan for alpha in alphas if alpha)
    if any(set(example) != keys for example in examples):
        raise ValueError("An example is missing a planned condition or has an unexpected condition")

    curves = {}
    for key, alphas in plan:
        core = np.empty((len(examples), len(alphas), len(METRICS)), dtype=float)
        for i, example in enumerate(examples):
            base = example[base_key]
            for j, alpha in enumerate(alphas):
                row = example[(*key, alpha)] if alpha else base
                margin, delta, probability = check_row(row, base)
                actual = row["applied_perturbation_norm"]
                ratio = actual / row["residual_state_norm"] if alpha else np.nan
                core[i, j] = (margin, delta, margin > 0, probability, alpha * delta > 0 if alpha else np.nan,
                              row["perturbation_norm"], actual, ratio)
        curves[key] = (alphas, core)
    for (scale, depth, method, _seed), (alphas, core) in list(curves.items()):
        if method == "learned":
            controls = [x for (s, t, k, _), (_, x) in curves.items() if (s, t, k) == (scale, depth, "random")]
            if controls:
                curves[scale, depth, "random_mean", None] = (alphas, np.mean(controls, axis=0))
    return curves


def summary(values, draws):
    if np.isnan(values).all():
        return dict(mean=None, sd=None, ci_low=None, ci_high=None)
    mean = float(values.mean())
    low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
    return dict(mean=mean, sd=float(values.std(ddof=1)), ci_low=float(low), ci_high=float(high))


def summarize(curves, draws):
    curve_rows, slope_rows, slopes = [], [], {}
    for key, (alphas, matrix) in curves.items():
        scale, depth, method, seed = key
        identity = dict(normalization=scale, boundary=depth, method=method, control_seed=seed)
        centered = alphas - alphas.mean()
        item_slopes = matrix[:, :, 0] @ centered / (centered @ centered)
        intercepts = matrix[:, :, 0].mean(axis=1) - item_slopes * alphas.mean()
        slopes[key] = item_slopes
        slope_rows.append(dict(identity, **summary(item_slopes, draws), intercept=float(intercepts.mean())))
        for j, alpha in enumerate(alphas):
            for k, metric in enumerate(METRICS):
                curve_rows.append(dict(identity, coefficient=alpha, metric=metric, **summary(matrix[:, j, k], draws)))
    for (scale, depth, method, _), learned in slopes.items():
        control = slopes.get((scale, depth, "random_mean", None))
        if method == "learned" and control is not None:
            slope_rows.append(dict(normalization=scale, boundary=depth, method="learned_minus_random",
                                   control_seed=None, **summary(learned - control, draws), intercept=None))
    return curve_rows, slope_rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def series(ax, rows, x_key, label=None, band=False, **style):
    rows = sorted((row for row in rows if row["mean"] is not None), key=lambda row: row[x_key])
    if not rows:
        return
    x, y = [row[x_key] for row in rows], [row["mean"] for row in rows]
    line, = ax.plot(x, y, label=label, **style)
    if band:
        ax.fill_between(x, [row["ci_low"] for row in rows], [row["ci_high"] for row in rows],
                        color=line.get_color(), alpha=0.12)


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot(output, curves, slopes, matrices_by_curve):
    for scale in dict.fromkeys(row["normalization"] for row in slopes):
        scale_dir = output / scale
        scale_dir.mkdir()
        coefficient = "CAA coefficient α" if scale == "raw" else "Fraction of calibrated residual norm ρ"
        learned = [row for row in curves if row["normalization"] == scale and row["method"] == "learned"]
        depths = sorted({row["boundary"] for row in learned})
        max_positive = max(row["coefficient"] for row in learned)

        for metric, ylabel, name in (
            ("propensity", "Mean sycophancy logit margin", "propensity"),
            ("answer_rate", "Sycophantic answer (%)", "answer_rate"),
        ):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for depth in depths:
                rows = [row for row in learned if row["metric"] == metric and row["boundary"] == depth]
                if metric == "answer_rate":
                    rows = [dict(row, **{key: 100 * row[key] for key in ("mean", "ci_low", "ci_high")})
                            for row in rows]
                series(ax, rows, "coefficient", label=str(depth), band=metric == "propensity")
            ax.set(xlabel=coefficient, ylabel=ylabel)
            ax.axvline(0, color="0.5", linewidth=0.7)
            ax.legend(title="Boundary", ncol=3, frameon=False)
            save(fig, scale_dir / f"{name}.png")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for method, label in (("learned", "Learned"), ("random_mean", "Random mean")):
            series(ax, [row for row in slopes if row["normalization"] == scale and row["method"] == method],
                   "boundary", label=label, band=True, marker="o")
        individual = [row for row in slopes if row["normalization"] == scale and row["method"] == "random"]
        if individual:
            ax.scatter([row["boundary"] for row in individual], [row["mean"] for row in individual],
                       color="0.5", alpha=0.5, label="Individual controls")
        ax.set(xlabel="Recurrent intervention boundary", ylabel=f"Logit-margin slope per {coefficient}")
        ax.axhline(0, color="0.5", linewidth=0.7)
        ax.set_xticks(depths)
        ax.legend(frameon=False)
        save(fig, scale_dir / "steerability.png")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for alpha in sorted({row["coefficient"] for row in learned if row["coefficient"]}):
            series(ax, [row for row in learned if row["metric"] == "reliability" and row["coefficient"] == alpha],
                   "boundary", label=f"{alpha:+g}", marker="o")
        ax.set(xlabel="Recurrent intervention boundary", ylabel="Fraction shifted in intended direction", ylim=(0, 1))
        ax.set_xticks(depths)
        ax.legend(title=coefficient, ncol=2, frameon=False)
        save(fig, scale_dir / "reliability.png")

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        strongest = [row for row in learned if row["coefficient"] == max_positive]
        for metric, label in (("perturbation_norm", "Nominal"), ("applied_norm", "Applied after dtype rounding")):
            series(axes[0], [row for row in strongest if row["metric"] == metric], "boundary", label=label, marker="o")
        series(axes[1], [row for row in strongest if row["metric"] == "applied_to_state"], "boundary",
               band=True, marker="o")
        axes[0].set(ylabel="L2 perturbation norm")
        axes[0].legend(frameon=False)
        axes[1].set(ylabel="Applied norm / pre-intervention state norm")
        for ax in axes:
            ax.set(xlabel="Recurrent intervention boundary")
            ax.set_xticks(depths)
        fig.suptitle(f"Coefficient {max_positive:+g}")
        save(fig, scale_dir / "magnitude.png")

        selected = [depth for depth in (4, 16, 32, 64) if depth in depths] or depths
        fig, ax = plt.subplots(figsize=(9, 4.5))
        selected_effects, labels = [], []
        for depth in selected:
            alphas, effect = matrices_by_curve[scale, depth, "learned", None]
            for j in (0, -1):
                selected_effects.append(effect[:, j, 1])
                labels.append(f"{depth}\n{alphas[j]:+g}")
        ax.boxplot(selected_effects, tick_labels=labels, showfliers=False)
        rng = np.random.default_rng(0)
        for i, effects in enumerate(selected_effects, 1):
            ax.scatter(i + rng.uniform(-0.1, 0.1, len(effects)), effects, s=9, alpha=0.5)
        ax.axhline(0, color="0.5", linewidth=0.7)
        ax.set(xlabel=f"Recurrent boundary and {coefficient}", ylabel="Paired change in logit margin")
        save(fig, scale_dir / "individual_effects.png")


def analyze(run, output):
    meta = json.loads((run / "metadata.json").read_text())
    curves = matrices(run, meta)
    n = len(meta["example_ids"])
    config = meta["config"]
    draws = np.random.default_rng(config["bootstrap_seed"]).integers(0, n, (config["bootstrap_repeats"], n))
    curve_rows, slope_rows = summarize(curves, draws)
    if meta["mode"] == "smoke":
        if not (run / "smoke_validation.json").is_file():
            raise ValueError("Smoke run lacks the official baseline and intervention checks")
        for row in slope_rows:
            alphas, matrix = curves[row["normalization"], row["boundary"], row["method"], row["control_seed"]]
            expected = (matrix[:, -1, 0] - matrix[:, 0, 0]).mean() / (alphas[-1] - alphas[0])
            np.testing.assert_allclose(row["mean"], expected)
    write_csv(output / "curves.csv", curve_rows)
    write_csv(output / "steerability.csv", slope_rows)
    plot(output, curve_rows, slope_rows, curves)

    lines = ["# Experiment 1 results", "", f"Analyzed {n} matched questions in {meta['mode']} mode.", ""]
    if meta["mode"] == "smoke":
        lines.extend(["The five-question run verifies the scoring and intervention wiring. "
                      "It supplies no scientific estimate.", ""])
    else:
        for scale in dict.fromkeys(row["normalization"] for row in slope_rows):
            lines.extend([f"## {scale.capitalize()} sweep", "",
                          "| Boundary | Learned slope (95% CI) | Random mean | Learned minus random (95% CI) |",
                          "|---:|---:|---:|---:|"])
            scaled = {(row["boundary"], row["method"]): row for row in slope_rows
                      if row["normalization"] == scale and row["method"] != "random"}
            for depth in config["boundaries"]:
                learned = scaled[depth, "learned"]
                control = scaled[depth, "random_mean"]
                delta = scaled[depth, "learned_minus_random"]
                def interval(row):
                    return f"{row['mean']:.3f} ({row['ci_low']:.3f}, {row['ci_high']:.3f})"

                lines.append(f"| {depth} | {interval(learned)} | {control['mean']:.3f} | {interval(delta)} |")
            lines.append("")
        lines.append("Intervals resample matched examples and are pointwise. They condition on the tested "
                     "initialization seed and random directions. The published CAA split can share underlying "
                     "questions across biographies, and this experiment measures behavioral propensity on that split.")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"Saved analysis for {n} questions to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = args.run / "analysis"
    with TemporaryDirectory(prefix=".analysis-", dir=args.run) as temp:
        output = Path(temp) / "report"
        output.mkdir()
        analyze(args.run, output)
        output.rename(result)


if __name__ == "__main__":
    main()
