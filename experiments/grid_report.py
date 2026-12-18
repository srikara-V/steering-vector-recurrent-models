"""Assemble the main grid's parts and check stage 1 (the go/no-go for stage 2).

    modal volume get huginn-alignment-tax results/grid-v1 experiments/results/
    python experiments/grid_report.py experiments/results/grid-v1 \\
        --pilot experiments/results/sentiment-pilot-v1

At every depth this reports the reference calibration curves ΔB(α) and ΔC(α),
the noise floor, the calibrated ranges, and the selection rule fixed before
the run: ΔB non-decreasing over α ≤ ``rule_max_alpha``, above the floor at
every α, and learned ΔB above random ΔB at every α ≤ ``rule_random_max_alpha``.
With ``--pilot`` it also checks that the unsteered r = 32 runs reproduce the
pilot's exactly. Writes report-stage1.json and fig_stage1.png into the run
directory. The stage-2 analysis (S, intervals, figures) is grid_analysis.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grid import Condition
from report_common import GRID, INK_2, RAMP, behavior_score, delta_b_label, word_sets
from recurrent_steering.selectivity import Curve, Floor



def assemble(run: Path, stage: int) -> dict:
    """Stack a stage's parts by seed and item.

    Returns the config, the conditions, the candidate tokens, ``b`` with shape
    [seeds, conditions, prompts, candidates] and ``c`` with shape
    [seeds, conditions, passages]. Raises if parts are missing, overlap, or disagree.
    """
    record = json.loads((run / "config.json").read_text())
    cfg = record["config"]
    metas = [json.loads(p.read_text()) for p in sorted(run.glob(f"stage{stage}-*.json"))]
    if not metas:
        raise FileNotFoundError(f"No stage-{stage} parts in {run}")
    conds = metas[0]["conditions"]
    if any(m["conditions"] != conds for m in metas):
        raise ValueError("Parts disagree on the conditions")
    out = {}
    for kind, key in (("prompts", "b"), ("passages", "c")):
        by_seed = []
        for seed in cfg["seeds"]:
            mine = sorted((m for m in metas if m["spec"]["kind"] == kind and m["spec"]["seed"] == seed),
                          key=lambda m: m["spec"]["items"][0])
            if not mine:
                raise FileNotFoundError(f"No {kind} parts for seed {seed}")
            edges = [m["spec"]["items"] for m in mine]
            if edges[0][0] != 0 or any(a[1] != b[0] for a, b in zip(edges, edges[1:])):
                raise ValueError(f"{kind}, seed {seed}: parts do not tile the items: {edges}")
            by_seed.append(np.concatenate([np.load(run / f"{m['spec']['name']}.npz")["values"] for m in mine], axis=1))
        if len({a.shape for a in by_seed}) != 1:
            raise ValueError(f"{kind}: seeds cover different items")
        out[key] = np.stack(by_seed)
    return dict(config=cfg, conditions=[Condition(**c) for c in conds], candidates=np.array(record["candidates"]),
                seconds=sum(m["seconds"] for m in metas), **out)


def monotone(y) -> dict:
    steps = np.diff(y)
    return dict(non_decreasing_steps=int((steps >= 0).sum()), steps=len(steps), largest_drop=float(min(steps.min(), 0)))


def check_stage1(grid: dict, sets: dict, floor_from_alpha: float = 0.0) -> dict:
    """The selection rule at every depth. ``floor_from_alpha`` > 0 checks the
    above-floor clause only from that α on (a sensitivity variant, not the frozen rule)."""
    cfg, conds = grid["config"], grid["conditions"]
    if len(cfg["seeds"]) < 2:
        raise ValueError("The noise floor needs two starting-state seeds")
    score = behavior_score(grid["b"], grid["candidates"], sets)       # [S, C, P]
    loss = grid["c"]                                                  # [S, C, N]
    alphas = np.array(cfg["reference_alphas"])
    depths = {}
    for r in cfg["depths"]:
        base = next(i for i, c in enumerate(conds) if c.mode == "none" and c.depth == r)
        idx = {v: [next(i for i, c in enumerate(conds) if (c.mode, c.depth, c.vector, c.alpha) == ("reference", r, v, a))
                   for a in alphas] for v in ("learned", "random")}
        mean_b = {v: (score[:, i] - score[:, [base]]).mean(axis=(0, 2)) for v, i in idx.items()}
        mean_c = {v: (loss[:, i] - loss[:, [base]]).mean(axis=(0, 2)) for v, i in idx.items()}
        floor = Floor.from_unsteered(score[0, base] - score[1, base], loss[0, base] - loss[1, base],
                                     cfg["min_elasticity"])
        curve_b, curve_c = Curve.fit(alphas, mean_b["learned"]), Curve.fit(alphas, mean_c["learned"])
        in_rule = alphas <= cfg["rule_max_alpha"] + 1e-12
        vs_random = alphas <= cfg["rule_random_max_alpha"] + 1e-12
        rule = dict(
            monotone=bool((np.diff(mean_b["learned"][in_rule]) >= 0).all()),
            above_floor=bool((mean_b["learned"][alphas >= floor_from_alpha - 1e-12] > floor.b).all()),
            beats_random=bool((mean_b["learned"][vs_random] > mean_b["random"][vs_random]).all()),
        )
        usable_b = [float(a) for a, v in zip(alphas, curve_b.values)
                    if v > floor.b and curve_b.elasticity(v) >= cfg["min_elasticity"]]
        usable_c = [float(a) for a, v in zip(alphas, curve_c.values)
                    if v > floor.c and curve_c.elasticity(v) >= cfg["min_elasticity"]]
        depths[r] = dict(
            unsteered_score=float(score[:, base].mean()), unsteered_loss=float(loss[:, base].mean()),
            noise_floor=dict(b=floor.b, c=floor.c),
            mean_delta_b={k: v.tolist() for k, v in mean_b.items()},
            mean_delta_c={k: v.tolist() for k, v in mean_c.items()},
            monotone=dict(b=monotone(mean_b["learned"]), c=monotone(mean_c["learned"])),
            elasticity_b=[curve_b.elasticity(v) for v in curve_b.values],
            elasticity_c=[curve_c.elasticity(v) for v in curve_c.values],
            usable_alpha_b=[min(usable_b), max(usable_b)] if usable_b else None,
            usable_alpha_c=[min(usable_c), max(usable_c)] if usable_c else None,
            rule=rule, passes=all(rule.values()),
        )
    return dict(alphas=alphas.tolist(), token_sets=sets, floor_from_alpha=floor_from_alpha, depths=depths,
                all_pass=all(d["passes"] for d in depths.values()))


def pilot_match(grid: dict, pilot: Path, depth: int = 32) -> dict:
    """Max |difference| between the grid's and the pilot's unsteered runs at r = depth."""
    z = np.load(pilot / "sweep.npz")
    if not np.array_equal(z["candidates"], grid["candidates"]):
        raise ValueError("The pilot stored a different candidate list")
    base = next(i for i, c in enumerate(grid["conditions"]) if c.mode == "none" and c.depth == depth)
    return dict(b=float(np.abs(grid["b"][:, base] - z["b_base"]).max()),
                c=float(np.abs(grid["c"][:, base] - z["c_base"]).max()))


def figure(run: Path, report: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    a = np.array(report["alphas"])
    colors = RAMP[2:]  # light to dark with depth
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, label in ((axes[0], "mean_delta_b", delta_b_label(report["token_sets"])),
                           (axes[1], "mean_delta_c", "ΔC (next-token loss, nats)")):
        for (r, d), color in zip(report["depths"].items(), colors):
            y = np.array(d[key]["learned"])
            ok = y > 0
            ax.plot(a[ok], y[ok], color=color, lw=2, marker="o", ms=3, label=f"r = {r}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(xlabel="α (fraction of state norm)", ylabel=label)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_title("Reference calibration: steering effect")
    axes[1].set_title("Reference calibration: capability damage")
    fig.tight_layout()
    fig.savefig(run / "fig_stage1.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--token-sets", type=Path, help="JSON word sets; default: word_sets/<behavior>.json for the run's behavior")
    parser.add_argument("--pilot", type=Path, help="pilot run directory, to check the unsteered r = 32 runs")
    args = parser.parse_args()
    grid = assemble(args.run, 1)
    sets = json.loads(args.token_sets.read_text()) if args.token_sets else word_sets(args.run)
    report = check_stage1(grid, sets)
    report["gpu_seconds"] = grid["seconds"]
    if args.pilot:
        report["pilot_match_r32"] = pilot_match(grid, args.pilot)
    (args.run / "report-stage1.json").write_text(json.dumps(report, indent=2) + "\n")
    figure(args.run, report)
    print(f"{'r':>3} {'pass':>5}  rule (monotone / floor / random)  floor ΔB  floor ΔC  usable α for ΔB  usable α for ΔC")
    for r, d in report["depths"].items():
        rule = " / ".join("yes" if v else "NO" for v in d["rule"].values())
        fmt = lambda x: "none" if x is None else f"{x[0]:.3g}–{x[1]:.3g}"
        print(f"{r:>3} {'yes' if d['passes'] else 'NO':>5}  {rule:<32} {d['noise_floor']['b']:8.4f}  "
              f"{d['noise_floor']['c']:8.5f}  {fmt(d['usable_alpha_b']):>15}  {fmt(d['usable_alpha_c']):>15}")
    if args.pilot:
        print("Unsteered r = 32 vs. the pilot, max |difference|:", report["pilot_match_r32"])
    print(f"GPU time in parts: {report['gpu_seconds'] / 3600:.2f} h. All depths pass: {report['all_pass']}")


if __name__ == "__main__":
    main()
