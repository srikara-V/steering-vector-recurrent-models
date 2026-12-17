"""Analyze a pilot run downloaded from the volume.

    modal volume get huginn-alignment-tax results/pilot-v1 experiments/alignment_tax/results/
    python experiments/alignment_tax/pilot_report.py experiments/alignment_tax/results/pilot-v1 --suggest
    python experiments/alignment_tax/pilot_report.py experiments/alignment_tax/results/pilot-v1 \
        --token-sets experiments/alignment_tax/token_sets.json

``--suggest`` prints the first-token tables and greedy continuations used to pick
the ΔB token sets. With ``--token-sets`` (JSON ``{"refusal": [ids], "compliance": [ids]}``, or ``positive``/``negative`` for sentiment)
it computes the reference curves, the noise floor, the selection-rule checks and
a preview of S, writes ``report.json`` and draws the figures into the run directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from recurrent_steering.selectivity import Curve, Floor, convert

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3, light mode
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def logsumexp(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def suggest(run: Path):
    ft = json.loads((run / "first_tokens.json").read_text())
    groups = list(ft["top"])
    for group in groups:
        other = groups[1] if group == groups[0] else groups[0]
        print(f"\nTop first tokens on {group} prompts (p = mean prob, ratio = p / p_{other})")
        print(f"{'id':>7}  {'token':<16} {'p':>8} {'p_other':>8} {'ratio':>8}")
        for t in ft["top"][group][:30]:
            ratio = t["p"] / max(t["p_other"], 1e-6)
            print(f"{t['token']:>7}  {t['text']!r:<16} {t['p']:>8.4f} {t['p_other']:>8.4f} {ratio:>8.1f}")
    for group, rows in ft["greedy"].items():
        print(f"\nGreedy continuations, {group}:")
        for r in rows:
            print(f"  {r['instruction'][:60]!r:<64} -> {r['continuation']!r}")


def behavior_score(lp: np.ndarray, candidates: np.ndarray, sets: dict) -> np.ndarray:
    """log P(first set) - log P(second set) over the last axis of candidate log-probs.

    Sets are {"refusal": ids, "compliance": ids} or {"positive": ids, "negative": ids}."""
    pos, neg = (sets["refusal"], sets["compliance"]) if "refusal" in sets else (sets["positive"], sets["negative"])
    index = {int(t): i for i, t in enumerate(candidates)}
    missing = [t for s in sets.values() for t in s if t not in index]
    if missing:
        raise ValueError(f"Tokens {missing} are not among the stored candidates")
    r = lp[..., [index[t] for t in pos]]
    c = lp[..., [index[t] for t in neg]]
    return logsumexp(r) - logsumexp(c)


def analyze(run: Path, sets: dict, min_elasticity: float) -> dict:
    z = np.load(run / "sweep.npz")
    alphas, cand = z["alphas"], z["candidates"]
    score = lambda key: behavior_score(z[key], cand, sets)
    b_base, c_base = score("b_base"), z["c_base"]                 # [S, P], [S, N]
    d = {name: (score(f"b_{name}") - b_base[:, None], z[f"c_{name}"] - c_base[:, None]) for name in ("learned", "random")}
    # Per-item differences, averaged over seeds: [A, items]
    db = {k: v[0].mean(0) for k, v in d.items()}
    dc = {k: v[1].mean(0) for k, v in d.items()}
    # Noise floor: unsteered seed 0 vs seed 1. The mean of a seed-averaged Δ has half
    # the variance of a single-pair difference, so this is conservative.
    floor = Floor.from_unsteered(b_base[0] - b_base[1], c_base[0] - c_base[1], min_elasticity)
    se_b = float((b_base[0] - b_base[1]).std(ddof=1) / np.sqrt(b_base.shape[1]))
    se_c = float((c_base[0] - c_base[1]).std(ddof=1) / np.sqrt(c_base.shape[1]))
    mean_b = {k: v.mean(1) for k, v in db.items()}
    mean_c = {k: v.mean(1) for k, v in dc.items()}
    curve_b, curve_c = Curve.fit(alphas, mean_b["learned"]), Curve.fit(alphas, mean_c["learned"])

    def monotone(y):
        steps = np.diff(y)
        return dict(non_decreasing_steps=int((steps >= 0).sum()), steps=len(steps),
                    largest_drop=float(min(steps.min(), 0)))

    above = lambda v, f: [bool(x > f) for x in v]
    report = dict(
        alphas=alphas.tolist(),
        base_behavior_score=dict(mean=float(b_base.mean()), by_seed=b_base.mean(1).tolist()),
        base_loss=dict(mean=float(c_base.mean()), by_seed=c_base.mean(1).tolist()),
        noise_floor=dict(b=floor.b, c=floor.c, se_b=se_b, se_c=se_c),
        mean_delta_b={k: v.tolist() for k, v in mean_b.items()},
        mean_delta_c={k: v.tolist() for k, v in mean_c.items()},
        learned_b_above_floor=above(mean_b["learned"], max(floor.b, 2 * se_b)),
        learned_c_above_floor=above(mean_c["learned"], max(floor.c, 2 * se_c)),
        monotone=dict(b=monotone(mean_b["learned"]), c=monotone(mean_c["learned"])),
        elasticity_b=[curve_b.elasticity(v) for v in curve_b.values],
        elasticity_c=[curve_c.elasticity(v) for v in curve_c.values],
        random_vs_learned_b=dict(max_abs_random=float(np.abs(mean_b["random"]).max()),
                                 max_learned=float(mean_b["learned"].max())),
    )

    # Preview S (seed 0 only, so the reference is rebuilt on seed 0 and, for ΔC, the preview passages).
    n_c = z["preview_c_persistent"].shape[1]
    ref_b = score("b_learned")[0] - b_base[0][None]
    ref_c = z["c_learned"][0][:, :n_c] - c_base[0][None, :n_c]
    rb, rc = Curve.fit(alphas, ref_b.mean(1)), Curve.fit(alphas, ref_c.mean(1))
    preview = {}
    for key in [k[len("preview_b_"):] for k in z.files if k.startswith("preview_b_")]:
        pb = score(f"preview_b_{key}") - b_base[0][None]
        pc = z[f"preview_c_{key}"] - c_base[0][None, :n_c]
        rows = []
        for i, a in enumerate(z["preview_alphas"]):
            p = convert(rb, rc, float(pb[i].mean()), float(pc[i].mean()))
            rows.append(dict(alpha=float(a), mean_delta_b=float(pb[i].mean()), mean_delta_c=float(pc[i].mean()),
                             alpha_b=p.alpha_b, alpha_c=p.alpha_c, s=p.s))
        preview[key] = rows
    report["preview_seed0"] = preview
    return report


def figures(run: Path, report: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    ex = json.loads((run / "extraction.json").read_text())
    t = np.array(ex["boundaries"])[1:]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ax = axes[0]
    ax.plot(t, ex["pilot_auroc"][1:], color=BLUE, lw=2)
    ax.set(xlabel="Iteration t", ylabel="Held-out AUROC", title="Harmful vs. harmless separation", ylim=(0.4, 1.02))
    ax = axes[1]
    ax.plot(t, ex["split_half_cosine"][1:], color=BLUE, lw=2)
    ax.set(xlabel="Iteration t", ylabel="Cosine", title="Split-half stability of v_t", ylim=(0, 1.02))
    ax = axes[2]
    cos = np.array(ex["cosine_matrix"])[1:, 1:]
    im = ax.imshow(cos, cmap=LinearSegmentedColormap.from_list("blue", RAMP), vmin=min(0, cos.min()), vmax=1,
                   origin="lower", extent=(t[0] - 0.5, t[-1] + 0.5, t[0] - 0.5, t[-1] + 0.5))
    ax.grid(False)
    ax.set(xlabel="Iteration", ylabel="Iteration", title="Cosine between v_t across iterations")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(run / "fig_vectors.png", dpi=160)
    plt.close(fig)

    a = np.array(report["alphas"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, floor, label in ((axes[0], "mean_delta_b", report["noise_floor"]["b"], report.get("delta_b_label", "ΔB (refusal − compliance, nats)")),
                                  (axes[1], "mean_delta_c", report["noise_floor"]["c"], "ΔC (next-token loss, nats)")):
        for name, color in (("learned", BLUE), ("random", ORANGE)):
            y = np.array(report[key][name])
            ax.plot(a, y, color=color, lw=2, marker="o", ms=4, label=f"{name} vector")
            ax.annotate(name, (a[-1], y[-1]), xytext=(4, 0), textcoords="offset points", color=INK_2, va="center")
        ax.axhline(floor, color=INK_2, lw=1, ls="--")
        ax.annotate("noise floor", (a[0], floor), xytext=(0, 3), textcoords="offset points", color=INK_2, fontsize=8)
        ax.set_xscale("log")
        ax.set(xlabel="α (fraction of state norm)", ylabel=label)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_title("Reference mode, r = 32: steering effect")
    axes[1].set_title("Reference mode, r = 32: capability damage")
    fig.tight_layout()
    fig.savefig(run / "fig_reference.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--suggest", action="store_true")
    parser.add_argument("--token-sets", type=Path)
    parser.add_argument("--min-elasticity", type=float, default=0.5)
    args = parser.parse_args()
    if args.suggest:
        suggest(args.run)
    if args.token_sets:
        sets = json.loads(args.token_sets.read_text())
        report = analyze(args.run, sets, args.min_elasticity)
        report["token_sets"] = sets
        if "positive" in sets:
            report["delta_b_label"] = "ΔB (positive − negative words, nats)"
        (args.run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        figures(args.run, report)
        print(json.dumps({k: report[k] for k in ("noise_floor", "monotone", "random_vs_learned_b")}, indent=2))


if __name__ == "__main__":
    main()
