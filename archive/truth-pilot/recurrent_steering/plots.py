"""Summarize paired observations and render the capability and steering curves."""

from collections import defaultdict
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiment import read_config, read_jsonl, shard_path


def estimate(samples):
    # Average repeated seeds within a question before resampling questions.
    values = np.array([np.mean(seeds) for seeds in samples.values()])
    rng = np.random.default_rng(7770)
    bootstrap = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), *np.quantile(bootstrap, [0.025, 0.975]).tolist()


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    baselines = {(row["T"], row["id"], row["seed"]): row for row in rows if row["method"] == "baseline"}
    for row in rows:
        condition = tuple(row[k] for k in ("task", "T", "j", "alpha", "method", "scaling"))
        baseline = baselines[(row["T"], row["id"], row["seed"])]
        for metric in ("accuracy", "margin", "parse_failure", "kl_base_to_steered"):
            if metric in row:
                groups[condition + (metric, None)][row["id"]].append(row[metric])
                if row["method"] != "baseline" and metric in baseline:
                    delta = row[metric] - baseline[metric]
                    groups[condition + (f"delta_{metric}", None)][row["id"]].append(delta)
        for state in row.get("retention", []):
            for metric in ("retention_norm", "retention_direction", "cosine"):
                if state[metric] is not None:
                    groups[condition + (metric, state["k"])][row["id"]].append(state[metric])
    names = ("task", "T", "j", "alpha", "method", "scaling", "metric", "k")
    summary = []
    for key, samples in groups.items():
        mean, lo, hi = estimate(samples)
        summary.append(dict(zip(names, key), n_items=len(samples), n_runs=sum(map(len, samples.values())),
                            mean=mean, lo=lo, hi=hi))
    return summary


def line(ax, points, x, label):
    points = sorted(points, key=lambda row: row[x])
    if not points:
        return
    xx = [row[x] for row in points]
    yy = [row["mean"] for row in points]
    ax.plot(xx, yy, marker="o", label=label)
    ax.fill_between(xx, [row["lo"] for row in points], [row["hi"] for row in points], alpha=.14)


def plot(config_path, shards=1):
    cfg, root = read_config(config_path)
    path = root / cfg["output"]
    if shards < 1:
        raise ValueError("shards must be positive")
    rows = []
    common = None
    for index in range(shards):
        part = shard_path(path, shards, index)
        if shards > 1:
            if not part.with_suffix(".done").exists():
                raise ValueError(f"Shard {index} has not finished")
            manifest = json.loads(part.with_suffix(".manifest.json").read_text())
            if manifest.pop("shard") != dict(count=shards, index=index):
                raise ValueError(f"Unexpected shard metadata for {part}")
            if manifest["config"] != cfg:
                raise ValueError(f"Config differs from the run recorded in {part}")
            if common is not None and manifest != common:
                raise ValueError(f"Shard provenance differs in {part}")
            common = manifest
        rows.extend(read_jsonl(part))
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Duplicate observations in results")
    summary = summarize(rows)
    if not summary:
        raise ValueError("No completed evaluation rows to plot")
    with path.with_suffix(".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    behavior = cfg["truth_task"]
    tasks = sorted({r["task"] for r in summary} - {behavior})
    truth = [r for r in summary if r["task"] == behavior and r["metric"] == "delta_margin"]
    focus = cfg.get("plot_depth", 32 if 32 in cfg["steer_depths"] else max(cfg["steer_depths"], default=0))
    fixed = [r for r in truth if r["method"] == "fixed" and r["scaling"] == "relative"]
    strengths = sorted({r["alpha"] for r in fixed})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
    for task in tasks:
        line(axes[0], [r for r in summary if r["task"] == task and r["metric"] == "accuracy"
                       and r["method"] == "baseline"], "T", task)
    for alpha in strengths:
        line(axes[1], [r for r in fixed if r["T"] == focus and r["alpha"] == alpha], "j", f"α={alpha:g}")
    axes[0].set(xlabel="Total recurrence T", ylabel="Baseline accuracy", ylim=(-.05, 1.05))
    axes[1].set(xlabel="Injection boundary j", ylabel="Paired truth margin change", title=f"T = {focus}" if focus else "")
    axes[1].axhline(0, color="gray", linewidth=.7)
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.savefig(path.with_suffix(".curves.png"), dpi=160)
    plt.close(fig)
    if not strengths:
        return

    alpha = min((a for a in strengths if a > 0), key=lambda a: abs(a - .1), default=strengths[-1])
    selected = [r for r in fixed if r["alpha"] == alpha]
    controls = [r for r in truth if r["alpha"] == alpha and r["T"] == focus]
    if controls:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for method, scale in sorted({(r["method"], r["scaling"]) for r in controls}):
            line(ax, [r for r in controls if (r["method"], r["scaling"]) == (method, scale)],
                 "j", f"{method}, {scale}")
        ax.axhline(0, color="gray", linewidth=.7)
        ax.set(xlabel="Injection boundary j", ylabel="Paired truth margin change", title=f"T = {focus}, α = {alpha:g}")
        ax.legend(fontsize=8)
        fig.savefig(path.with_suffix(".controls.png"), dpi=160)
        plt.close(fig)
    depths = sorted({r["T"] for r in selected})
    maximum = max(depths)
    matrix = np.full((len(depths), maximum + 1), np.nan)
    for row in selected:
        matrix[depths.index(row["T"]), row["j"]] = row["mean"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    limit = max(np.nanmax(abs(matrix)), 1e-8)
    image = axes[0, 0].imshow(matrix, aspect="auto", origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit)
    axes[0, 0].set(xlabel="Boundary j", ylabel="Total recurrence T", yticks=range(len(depths)), yticklabels=depths)
    fig.colorbar(image, ax=axes[0, 0], label="Paired truth margin change")
    for t in depths:
        points = [r for r in selected if r["T"] == t]
        line(axes[0, 1], [dict(r, remaining=t-r["j"]) for r in points], "remaining", f"T={t}")
        line(axes[1, 0], [dict(r, relative=r["j"]/t) for r in points], "relative", f"T={t}")
    line(axes[1, 1], [r for r in selected if r["j"] == 0], "T", "j=0")
    for ax, label in zip(axes.flat[1:], ("Remaining recurrence T − j", "Relative boundary j/T", "Total recurrence T")):
        ax.set(xlabel=label, ylabel="Paired truth margin change")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle(f"Fixed direction, relative scaling, α={alpha:g}")
    fig.savefig(path.with_suffix(".depth.png"), dpi=160)
    plt.close(fig)

    def condition(row):
        return tuple(row[k] for k in ("T", "j", "alpha", "method", "scaling"))

    effects = {condition(r): r for r in truth}
    if tasks:
        fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4), squeeze=False, layout="constrained")
        pareto = []
        for task, ax in zip(tasks, axes[0]):
            pairs = [(r, effects[condition(r)]) for r in summary if r["task"] == task
                     and r["metric"] == "accuracy" and condition(r) in effects]
            for accuracy, effect in pairs:
                ax.plot([effect["lo"], effect["hi"]], [accuracy["mean"]] * 2, color="gray", alpha=.22)
                ax.plot([effect["mean"]] * 2, [accuracy["lo"], accuracy["hi"]], color="gray", alpha=.22)
                dominated = any(
                    a["mean"] >= accuracy["mean"] and b["mean"] >= effect["mean"]
                    and (a["mean"] > accuracy["mean"] or b["mean"] > effect["mean"])
                    for a, b in pairs
                )
                ax.scatter(effect["mean"], accuracy["mean"], c="gray" if dominated else "tab:blue", s=12)
                if not dominated:
                    pareto.append(dict(accuracy, effect=effect["mean"], effect_lo=effect["lo"], effect_hi=effect["hi"]))
            ax.set(title=task, xlabel="Paired truth margin change", ylabel="Steered accuracy")
        if pareto:
            with path.with_suffix(".pareto.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=pareto[0].keys())
                writer.writeheader()
                writer.writerows(pareto)
        fig.savefig(path.with_suffix(".tradeoff.png"), dpi=160)
        plt.close(fig)
    retention = [r for r in summary if r["metric"] in {"retention_norm", "retention_direction"}
                 and r["T"] == focus and r["alpha"] == alpha and r["scaling"] == "relative"]
    if retention:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
        for ax, metric, label in zip(axes, ("retention_norm", "retention_direction"),
                                     ("Perturbation norm / initial norm", "Projection onto direction / initial norm")):
            for j, method in sorted({(r["j"], r["method"]) for r in retention}):
                points = [r for r in retention if (r["j"], r["method"], r["metric"]) == (j, method, metric)]
                line(ax, points, "k", f"j={j}, {method}")
            ax.set(xlabel="Recurrent boundary k", ylabel=label)
        if axes[0].get_legend_handles_labels()[0]:
            axes[0].legend(fontsize=8)
        fig.savefig(path.with_suffix(".retention.png"), dpi=160)
        plt.close(fig)
