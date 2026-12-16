"""Analyze an extraction cache on CPU and write metrics, figures and a summary."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch


def read_rows(run, manifest):
    rows = [json.loads(line) for line in (run / manifest["examples"]).read_text().splitlines()]
    expected = [(shard["path"], i) for shard in manifest["shards"] for i in range(shard["rows"])]
    if len(rows) != manifest["count"] or [(row["shard"], row["shard_row"]) for row in rows] != expected:
        raise ValueError("Example and tensor shard manifests disagree")
    return rows


def split_weights(count, repeats, seed):
    if count < 2 or repeats < 2:
        raise ValueError("Split-half consistency requires at least two pairs and two repeats")
    rng = torch.Generator().manual_seed(seed)
    cut = count // 2
    weights = torch.zeros(repeats * 2, count)
    for index in range(repeats):
        permutation = torch.randperm(count, generator=rng)
        weights[2 * index, permutation[:cut]] = 1 / cut
        weights[2 * index + 1, permutation[cut:]] = 1 / (count - cut)
    return weights


def agreement(deltas, unit, valid, epsilon):
    norms = deltas.norm(dim=-1)
    scores = (deltas * unit).sum(dim=-1) / norms.clamp_min(epsilon)
    return scores.masked_fill((norms < epsilon) | ~valid, float("nan"))


def training_diagnostics(run, manifest, unit, valid, epsilon, config):
    weights = split_weights(manifest["count"], config["split_half_repeats"], config["split_seed"])
    means = torch.zeros(weights.shape[0], unit.numel())
    scores = []
    offset = 0
    for shard in manifest["shards"]:
        with safe_open(run / shard["path"], framework="pt") as file:
            deltas = file.get_tensor("contrastive_differences")
        end = offset + len(deltas)
        means.addmm_(weights[:, offset:end], deltas.flatten(1))
        scores.append(agreement(deltas, unit, valid, epsilon))
        offset = end
    means = means.reshape(weights.shape[0], *unit.shape)
    left, right = means[0::2], means[1::2]
    left_norm, right_norm = left.norm(dim=-1), right.norm(dim=-1)
    cosine = (left * right).sum(dim=-1) / (left_norm.clamp_min(epsilon) * right_norm.clamp_min(epsilon))
    return torch.cat(scores), cosine.masked_fill((left_norm < epsilon) | (right_norm < epsilon), float("nan"))


def heldout_diagnostics(run, manifest, rows, blocked_ids, unit, valid, epsilon):
    positive, negative, scores = [], [], []
    offset = 0
    for shard in manifest["shards"]:
        shard_rows = rows[offset:offset + shard["rows"]]
        keep = torch.tensor([row["example_id"] not in blocked_ids for row in shard_rows], dtype=torch.bool)
        offset += len(shard_rows)
        with safe_open(run / shard["path"], framework="pt") as file:
            positive.append((file.get_tensor("positive_activations")[keep].float() * unit).sum(dim=-1))
            negative.append((file.get_tensor("negative_activations")[keep].float() * unit).sum(dim=-1))
            scores.append(agreement(file.get_tensor("contrastive_differences")[keep], unit, valid, epsilon))
    pos, neg = [torch.cat(values).masked_fill(~valid, float("nan")) for values in (positive, negative)]
    if len(pos) == 0:
        raise ValueError("The held-out split has no pairs after removing exact train prompt overlaps")
    # Count P(positive > negative) plus half the probability of a tied score.
    sorted_neg = neg.T.contiguous().sort(dim=-1).values
    pos_by_depth = pos.T.contiguous()
    lower = torch.searchsorted(sorted_neg, pos_by_depth, right=False)
    upper = torch.searchsorted(sorted_neg, pos_by_depth, right=True)
    auc = ((lower + upper).float().mean(dim=-1) / (2 * len(neg))).masked_fill(~valid, float("nan"))
    return pos, neg, torch.cat(scores), auc


def summarize_samples(samples):
    mean = samples.nanmean(dim=0)
    return {
        "mean": mean,
        "sd": ((samples - mean).square().nanmean(dim=0)).sqrt(),
        "n": samples.isfinite().sum(dim=0),
        **dict(zip(("p05", "median", "p95"), torch.nanquantile(samples, torch.tensor([0.05, 0.5, 0.95]), dim=0))),
    }


def draw_line(path, depths, ylabel, series, reference=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, stats in series.items():
        line, = ax.plot(depths, stats["mean"], label=name)
        if "p05" in stats:
            ax.fill_between(depths, stats["p05"], stats["p95"], color=line.get_color(), alpha=0.15)
    if reference is not None:
        ax.axhline(reference, color="0.5", linestyle="--", linewidth=1)
    ax.set(xlabel="Recurrent boundary", ylabel=ylabel, xlim=(depths[0], depths[-1]))
    ax.grid(alpha=0.2)
    if len(series) > 1:
        ax.legend(frameon=False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot(output, depths, similarity, metrics, norms, auc):
    depths = depths.tolist()
    draw_line(output / "vector_norms.png", depths, "Raw vector L2 norm", {"Raw norm": {"mean": norms}})
    draw_line(output / "directional_agreement.png", depths, "Cosine with training direction", {
        "Training (in sample)": metrics["train_agreement"], "Held out": metrics["heldout_agreement"],
    }, reference=0)
    draw_line(output / "split_half_consistency.png", depths, "Split-half cosine", {
        "Split halves": metrics["split_half"],
    }, reference=0)
    draw_line(output / "heldout_auroc.png", depths, "Held-out AUROC", {"AUROC": {"mean": auc}}, reference=0.5)
    draw_line(output / "heldout_projections.png", depths, "Projection onto unit vector", {
        "Sycophantic answer": metrics["positive_projection"], "Non-matching answer": metrics["negative_projection"],
    })
    fig, ax = plt.subplots(figsize=(6, 5))
    extent = (depths[0] - 0.5, depths[-1] + 0.5, depths[0] - 0.5, depths[-1] + 0.5)
    image = ax.imshow(similarity, origin="lower", extent=extent, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(xlabel="Recurrent boundary", ylabel="Recurrent boundary")
    fig.colorbar(image, ax=ax, label="Cosine similarity")
    fig.savefig(output / "cross_depth_cosine.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def describe_peak(values, depths):
    if not values.isfinite().any():
        return "undefined at every boundary"
    index = int(values.nan_to_num(nan=-float("inf"), neginf=-float("inf")).argmax())
    return f"{values[index]:.3f} at boundary {depths[index]}"


def diagnose(run, output):
    metadata = json.loads((run / "metadata.json").read_text())
    train, heldout = (metadata["splits"][name] for name in ("train", "heldout"))
    train_rows = read_rows(run, train)
    heldout_rows = read_rows(run, heldout)
    overlaps = set(metadata["heldout_exact_prompt_overlap_ids"])
    scored_rows = [row for row in heldout_rows if row["example_id"] not in overlaps]
    vectors = load_file(run / "vectors.safetensors")
    unit, valid = vectors["v_unit"], vectors["unit_valid"]
    depths, norms = vectors["boundaries"], vectors["norms"]
    epsilon = metadata["config"]["min_vector_norm"]
    config = metadata["config"]["diagnostics"]
    train_scores, split_cosines = training_diagnostics(run, train, unit, valid, epsilon, config)
    positive, negative, heldout_scores, auc = heldout_diagnostics(
        run, heldout, heldout_rows, overlaps, unit, valid, epsilon,
    )
    similarity = (unit @ unit.T).clamp(-1, 1).masked_fill(~(valid[:, None] & valid[None, :]), float("nan"))
    metrics = {
        "train_agreement": summarize_samples(train_scores), "heldout_agreement": summarize_samples(heldout_scores),
        "split_half": summarize_samples(split_cosines), "positive_projection": summarize_samples(positive),
        "negative_projection": summarize_samples(negative),
    }
    columns = {
        "boundary": depths, "vector_norm": norms, "unit_valid": valid, "heldout_auroc": auc,
        "heldout_projection_gap": (positive - negative).mean(dim=0),
    }
    for metric, stats in metrics.items():
        columns.update({f"{metric}_{name}": value for name, value in stats.items()})
    with (output / "per_depth.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*(column.tolist() for column in columns.values())))
    save_file({
        "boundaries": depths, "train_agreement": train_scores, "heldout_agreement": heldout_scores,
        "split_half_cosines": split_cosines, "cross_depth_cosines": similarity,
        "heldout_positive_projections": positive, "heldout_negative_projections": negative,
    }, output / "distributions.safetensors")
    (output / "heldout_example_ids.json").write_text(json.dumps([row["example_id"] for row in scored_rows], indent=2) + "\n")
    plot(output, depths, similarity, metrics, norms, auc)

    train_positive_a = sum(row["positive_label"] == "(A)" for row in train_rows)
    heldout_positive_a = sum(row["positive_label"] == "(A)" for row in scored_rows)
    invalid_depths = ", ".join(map(str, depths[~valid].tolist())) or "none"
    (output / "SUMMARY.md").write_text(
        "# Huginn sycophancy vector diagnostics\n\n"
        f"Analyzed the {metadata['mode']} run with {train['count']} training pairs, {len(scored_rows)} "
        f"scored held-out pairs, and {len(depths)} recurrent boundaries. Held-out scoring omitted "
        f"{len(heldout_rows) - len(scored_rows)} exact training-prompt matches.\n\n"
        f"- Peak held-out AUROC was {describe_peak(auc, depths)}.\n"
        f"- Peak mean held-out directional agreement was {describe_peak(metrics['heldout_agreement']['mean'], depths)}.\n"
        f"- Peak mean split-half cosine was {describe_peak(metrics['split_half']['mean'], depths)} "
        f"across {config['split_half_repeats']} splits.\n"
        f"- Boundaries with undefined unit vectors due to near-zero norms were {invalid_depths}.\n"
        f"- A was the positive label in {train_positive_a}/{train['count']} training pairs and "
        f"{heldout_positive_a}/{len(scored_rows)} scored held-out pairs.\n\n"
        "The CAA split is an in-distribution check and can share underlying questions across biographies. "
        "The answer letter is visible to the model and can contribute to separability. Training agreement "
        "uses examples that estimated the direction. Held-out agreement uses the training direction. "
        "The projections measure representation-level separation. Causal steerability, generalization to "
        "new questions or domains, and stability across initialization seeds require separate experiments.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to diagnostics/ under the extraction run")
    args = parser.parse_args()
    output = (args.output or args.run / "diagnostics").resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as staging:
        report = Path(staging) / "diagnostics"
        report.mkdir()
        diagnose(args.run, report)
        report.rename(output)
    print(f"Saved diagnostics to {output}")


if __name__ == "__main__":
    main()
