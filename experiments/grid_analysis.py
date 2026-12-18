"""Stage-2 analysis of a grid: selectivity S, intervals, decisions, figures.

    python experiments/grid_analysis.py experiments/results/grid-v1

* **Inputs.** Per-item differences, steered minus unsteered at the same depth and
  seed, averaged over the two seeds: ΔB per prompt (frozen word sets) and ΔC per
  passage. The learned reference sweep at each depth gives the calibration.
* **S.** Each run is converted to α_B and α_C on its depth's reference (one-shot
  runs on r = 32) with that depth's noise floor and ``min_elasticity``.
* **Decisions.** For each one-shot n and each persistent r, the paired-bootstrap
  95% interval of the mean log S over the α values whose S is defined. The trend
  is mean log S at the largest n (or r) with a defined S minus that at the
  smallest. An interval that excludes 0 decides.
* **Depths that fail the stage-1 rule get no S** in the primary analysis. The
  sensitivity variant applies the above-floor clause only from α = 0.01, which
  readmits r = 4 in grid-v1; it is a change made after seeing stage 1 and is
  labelled as such.
* **Secondary readouts.** Forgetting curves α_B(n), α_C(n) for every one-shot α,
  α_C for the random controls, and the largest ΔB within a loss budget at each r.
* **Spread across starting states.** Mean log S recomputed on each seed alone.

Writes report-stage2.json, fig_selectivity.png, fig_forgetting.png and
fig_tradeoff.png into the run directory. With ``--gain`` it writes
report-stage2-gain.json instead: S next to G = the run's ΔB ÷ the reference ΔB at
the run's α_C, per run and group.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from grid import Condition
from grid_report import assemble, check_stage1
from report_common import AQUA, BLUE, GRID, INK_2, ORANGE, RAMP, behavior_score, delta_b_label, word_sets
from recurrent_steering.selectivity import (
    Curve, Floor, Interval, Reference, bootstrap, bootstrap_both, bootstrap_trend, convert, forgetting_curve, gain,
    mean_log_s,
)

SENSITIVITY_FROM_ALPHA = 0.01


@dataclass
class Data:
    """Per-item Δ for every run, with the calibration at each depth."""

    cfg: dict
    alphas: np.ndarray
    reference: dict[int, Reference]                    # learned, seed-averaged
    reference_by_seed: dict[int, list[Reference]]
    floor: dict[int, Floor]
    runs: dict[Condition, tuple[np.ndarray, np.ndarray]]               # seed-averaged (ΔB, ΔC)
    runs_by_seed: dict[Condition, list[tuple[np.ndarray, np.ndarray]]]


def load(run: Path, sets: dict) -> tuple[Data, dict]:
    """Assemble both stages and take the paired differences. Also returns the
    stage-1 rule check (frozen and sensitivity variants)."""
    g1, g2 = assemble(run, 1), assemble(run, 2)
    if g1["config"] != g2["config"] or not np.array_equal(g1["candidates"], g2["candidates"]):
        raise ValueError("Stages 1 and 2 were run with different configurations")
    cfg = g1["config"]
    s1, s2 = (behavior_score(g["b"], g["candidates"], sets) for g in (g1, g2))   # [S, C, P]
    l1, l2 = g1["c"], g2["c"]                                                     # [S, C, N]
    alphas = np.array(cfg["reference_alphas"])
    index1 = {c: i for i, c in enumerate(g1["conditions"])}
    base = {r: index1[Condition("none", r)] for r in cfg["depths"]}

    reference, by_seed, floor, runs, runs_by_seed = {}, {}, {}, {}, {}
    for r in cfg["depths"]:
        idx = [index1[Condition("reference", r, "learned", float(a))] for a in alphas]
        db = s1[:, idx] - s1[:, [base[r]]]                                         # [S, A, P]
        dc = l1[:, idx] - l1[:, [base[r]]]
        reference[r] = Reference(alphas, db.mean(0), dc.mean(0))
        by_seed[r] = [Reference(alphas, db[s], dc[s]) for s in range(db.shape[0])]
        floor[r] = Floor.from_unsteered(s1[0, base[r]] - s1[1, base[r]], l1[0, base[r]] - l1[1, base[r]],
                                        cfg["min_elasticity"])
    for scores, losses, conds in ((s1, l1, g1["conditions"]), (s2, l2, g2["conditions"])):
        for i, c in enumerate(conds):
            if c.mode == "none" or (c.mode == "reference" and c.vector == "learned"):
                continue
            db, dc = scores[:, i] - s1[:, base[c.depth]], losses[:, i] - l1[:, base[c.depth]]
            runs[c] = (db.mean(0), dc.mean(0))
            runs_by_seed[c] = [(db[s], dc[s]) for s in range(db.shape[0])]
    rules = {"frozen": check_stage1(g1, sets), "sensitivity": check_stage1(g1, sets, SENSITIVITY_FROM_ALPHA)}
    passing = {k: [int(r) for r, d in v["depths"].items() if d["passes"]] for k, v in rules.items()}
    return Data(cfg, alphas, reference, by_seed, floor, runs, runs_by_seed), passing


# ---------------------------------------------------------------- conversion


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def point(data: Data, c: Condition) -> dict:
    """One run in reference units, on its own depth's calibration."""
    b, dc = data.runs[c]
    p = convert(*data.reference[c.depth].curves(), float(b.mean()), float(dc.mean()), data.floor[c.depth])
    return dict(**asdict(c), mean_delta_b=float(b.mean()), mean_delta_c=float(dc.mean()),
                alpha_b=_finite(p.alpha_b), alpha_c=_finite(p.alpha_c), s=_finite(p.s))


def interval(x: Interval) -> dict:
    return dict(mean_log_s=_finite(x.estimate), low=_finite(x.low), high=_finite(x.high),
                s=_finite(np.exp(x.estimate)), defined_draws=x.defined,
                above_one=bool(x.excludes_zero and x.low > 0), below_one=bool(x.excludes_zero and x.high < 0))


def group(data: Data, conds: list[Condition], draws: int, seed: int) -> dict:
    """Mean log S over a condition's α values, with its interval and per-seed values."""
    depth = conds[0].depth
    ref, floor = data.reference[depth], data.floor[depth]
    runs = [data.runs[c] for c in conds]
    defined = [c.alpha for c in conds if point(data, c)["s"] is not None]
    per_seed = [_finite(mean_log_s(data.reference_by_seed[depth][s], [data.runs_by_seed[c][s] for c in conds], floor))
                for s in range(len(data.reference_by_seed[depth]))]
    return dict(alphas_defined=defined, per_seed_mean_log_s=per_seed,
                **interval(bootstrap(ref, runs, floor, draws=draws, seed=seed)))


def trend(data: Data, low: list[Condition], high: list[Condition], draws: int, seed: int) -> dict:
    lo, hi = low[0].depth, high[0].depth
    x = bootstrap_trend((data.reference[lo], [data.runs[c] for c in low]),
                        (data.reference[hi], [data.runs[c] for c in high]),
                        data.floor[lo], data.floor[hi], draws=draws, seed=seed)
    return dict(difference=_finite(x.estimate), low=_finite(x.low), high=_finite(x.high), defined_draws=x.defined,
                rising=bool(x.excludes_zero and x.low > 0), falling=bool(x.excludes_zero and x.high < 0))


def learned(data: Data, mode: str, **match) -> list[Condition]:
    out = [c for c in data.runs if c.mode == mode and c.vector == "learned"
           and all(getattr(c, k) == v for k, v in match.items())]
    return sorted(out, key=lambda c: c.alpha)


def one_shot(data: Data, draws: int) -> dict:
    """H1: S(n) at r = 32, and its trend from the smallest to the largest n with a defined S."""
    cfg = data.cfg
    per_n = {n: group(data, learned(data, "one_shot", n=n), draws, seed=n) for n in cfg["one_shot_n"]}
    ns = [n for n, g in per_n.items() if g["alphas_defined"]]
    out = dict(per_n=per_n, n_defined=ns, trend=None)
    if len(ns) >= 2:
        out["trend"] = dict(n_low=ns[0], n_high=ns[-1], **trend(data, learned(data, "one_shot", n=ns[0]),
                                                                  learned(data, "one_shot", n=ns[-1]), draws, seed=99))
    return out


def persistent(data: Data, passing: dict[str, list[int]], draws: int) -> dict:
    """H2: S(r) at every depth, each flagged with the rule variants it passes, and the
    trend from the smallest to the largest passing depth with a defined S, per variant."""
    per_r = {r: dict(passes={k: r in v for k, v in passing.items()},
                     **group(data, learned(data, "persistent", depth=r), draws, seed=1000 + r))
             for r in data.cfg["depths"]}
    trends = {}
    for variant, depths in passing.items():
        rs = [r for r in depths if per_r[r]["alphas_defined"]]
        trends[variant] = None if len(rs) < 2 else dict(
            r_low=rs[0], r_high=rs[-1],
            **trend(data, learned(data, "persistent", depth=rs[0]), learned(data, "persistent", depth=rs[-1]),
                    draws, seed=199))
    return dict(per_r=per_r, depths_passing=passing, trend=trends)


def forgetting(data: Data) -> dict:
    """α_B(n) and α_C(n) for each one-shot α (learned) and α_C(n) for the random controls (figure 2)."""
    r = data.cfg["one_shot_depth"]
    out = {}
    for vec in ("learned", "random"):
        alphas = sorted({c.alpha for c in data.runs if c.mode == "one_shot" and c.vector == vec})
        out[vec] = {}
        for a in alphas:
            runs = {c.n: data.runs[c] for c in data.runs
                    if c.mode == "one_shot" and c.vector == vec and c.alpha == a}
            curve = forgetting_curve(data.reference[r], runs, data.floor[r])
            out[vec][a] = {n: dict(alpha_b=_finite(p.alpha_b), alpha_c=_finite(p.alpha_c)) for n, p in curve.items()}
    return out


def budget(data: Data, loss_budget: float) -> dict:
    """At each r, ΔB at the strength whose ΔC equals the budget: reference vs. persistent.

    Both use r iterations per token, so the comparison is at equal compute. Values
    come from log-log interpolation over each mode's α values; nan when the budget
    falls outside the range a mode covered.
    """
    out = {}
    for r in data.cfg["depths"]:
        ref_b, ref_c = data.reference[r].curves()
        row = {"iterations": r}
        a = ref_c.invert(loss_budget)
        row["reference"] = dict(alpha=_finite(a), delta_b=_finite(ref_b(a)) if np.isfinite(a) else None)
        conds = learned(data, "persistent", depth=r)
        if len(conds) >= 2:
            alphas = [c.alpha for c in conds]
            pb = Curve.fit(alphas, [data.runs[c][0].mean() for c in conds])
            pc = Curve.fit(alphas, [data.runs[c][1].mean() for c in conds])
            a = pc.invert(loss_budget)
            row["persistent"] = dict(alpha=_finite(a), delta_b=_finite(pb(a)) if np.isfinite(a) else None)
        out[r] = row
    return out


def analyze(data: Data, passing: dict, loss_budget: float, draws: int) -> dict:
    report = dict(
        floors={r: dict(b=f.b, c=f.c) for r, f in data.floor.items()},
        depths_passing_rule=passing,
        points=[point(data, c) for c in sorted(data.runs, key=lambda c: (c.mode, c.vector, c.depth, c.n, c.alpha))],
        h1_one_shot=one_shot(data, draws),
        h2_persistent=persistent(data, passing, draws),
        forgetting=forgetting(data),
        loss_budget=loss_budget,
        budget_readout=budget(data, loss_budget),
        draws=draws,
    )
    return report


# ---------------------------------------------------------------- gain at matched damage (--gain)


def gain_point(data: Data, c: Condition) -> dict:
    """One run's S and G = ΔB ÷ reference ΔB at α_C, on its own depth's calibration."""
    b, dc = data.runs[c]
    curves, floor = data.reference[c.depth].curves(), data.floor[c.depth]
    p = convert(*curves, float(b.mean()), float(dc.mean()), floor)
    return dict(**asdict(c), mean_delta_b=float(b.mean()), mean_delta_c=float(dc.mean()),
                alpha_b=_finite(p.alpha_b), alpha_c=_finite(p.alpha_c), s=_finite(p.s),
                g=_finite(gain(*curves, float(b.mean()), float(dc.mean()), floor)))


def gain_group(data: Data, conds: list[Condition], draws: int, seed: int) -> dict:
    """Mean log S and mean log G over a condition's α values, from one shared bootstrap draw.

    The seeds match ``group``, so the S intervals equal those in report-stage2.json."""
    depth = conds[0].depth
    both = bootstrap_both(data.reference[depth], [data.runs[c] for c in conds], data.floor[depth],
                          draws=draws, seed=seed)
    pts = [gain_point(data, c) for c in conds]
    per_alpha = {}
    for c, pt in zip(conds, pts):
        one = bootstrap_both(data.reference[depth], [data.runs[c]], data.floor[depth], draws=draws, seed=seed)
        per_alpha[c.alpha] = dict(s=pt["s"], g=pt["g"], alpha_b=pt["alpha_b"], alpha_c=pt["alpha_c"],
                                  s_ci=_ci(one["s"]), g_ci=_ci(one["g"]))
    return dict(s_alphas_defined=[p["alpha"] for p in pts if p["s"] is not None],
                g_alphas_defined=[p["alpha"] for p in pts if p["g"] is not None and p["g"] > 0],
                s=interval(both["s"]), g=interval(both["g"]), per_alpha=per_alpha)


def _ci(x: Interval) -> list[float] | None:
    return [float(np.exp(x.low)), float(np.exp(x.high))] if np.isfinite(x.low) else None


def gain_report(data: Data, passing: dict, draws: int) -> dict:
    """G for every stage-2 run, and S and G per one-shot n and persistent r.

    G does not invert the ΔB curve, so it is defined where that curve is too flat
    for α_B; there it has little power. Reported next to S, never instead of it."""
    stage2 = [c for c in data.runs if c.mode in ("one_shot", "persistent")]
    return dict(
        note="G = run's mean ΔB ÷ reference ΔB at the run's α_C (follow-up WP0b). Defined where α_C is; "
             "low power where the reference ΔB curve is flat.",
        depths_passing_rule=passing,
        points=[gain_point(data, c) for c in sorted(stage2, key=lambda c: (c.mode, c.vector, c.depth, c.n, c.alpha))],
        one_shot={n: gain_group(data, learned(data, "one_shot", n=n), draws, seed=n) for n in data.cfg["one_shot_n"]},
        persistent={r: gain_group(data, learned(data, "persistent", depth=r), draws, seed=1000 + r)
                    for r in data.cfg["depths"]},
        draws=draws,
    )


# ---------------------------------------------------------------- figures


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})


def _ramp(k: int) -> list:
    """k sequential blues, light to dark, skipping the lightest steps."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP[2:])
    return [cmap(x) for x in np.linspace(0, 1, k)] if k > 1 else [cmap(1.0)]


def _errorbar(ax, xs, groups, color, label, hollow=()):
    for x, g in zip(xs, groups):
        if g["s"] is None:
            continue
        lo, hi = (np.exp(g["low"]), np.exp(g["high"])) if g["low"] is not None else (g["s"], g["s"])
        ax.errorbar([x], [g["s"]], yerr=[[g["s"] - lo], [hi - g["s"]]], color=color, capsize=3, lw=1.5,
                    marker="o", ms=5, mfc="white" if x in hollow else color)
    defined = [(x, g["s"]) for x, g in zip(xs, groups) if g["s"] is not None]
    if defined:
        ax.plot(*zip(*defined), color=color, lw=1.5, label=label)


def figures(run: Path, data: Data, report: dict, b_label: str = "ΔB (positive − negative words, nats)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    cfg = data.cfg

    # 1. Selectivity vs. number of loop iterations acting on the vector
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    h1 = report["h1_one_shot"]["per_n"]
    _errorbar(ax, list(h1), list(h1.values()), BLUE, "one-shot (iterations after the kick, r = 32)")
    h2 = report["h2_persistent"]["per_r"]
    _errorbar(ax, list(h2), list(h2.values()), ORANGE, "persistent (depth r; hollow: fails the stage-1 rule)",
              hollow=[r for r, g in h2.items() if not g["passes"]["frozen"]])
    ax.axhline(1, color=INK_2, lw=1, ls="--")
    ax.annotate("S = 1 (no better than a weaker plain vector)", (1, 1), xytext=(2, 3), textcoords="offset points",
                color=INK_2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set(xlabel="Loop iterations acting on the vector", ylabel="Selectivity S (geometric mean over α)",
           title="Selectivity vs. depth")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "fig_selectivity.png", dpi=160)
    plt.close(fig)

    # 2. Forgetting curves, as a fraction of the injected strength
    ns = [0] + list(cfg["one_shot_n"])
    pos = {n: i for i, n in enumerate(ns)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    learned_curves = report["forgetting"]["learned"]
    for (a, curve), color in zip(learned_curves.items(), _ramp(len(learned_curves))):
        for ax, key in ((axes[0], "alpha_b"), (axes[1], "alpha_c")):
            pts = [(0, 1.0)] + [(n, v[key] / a) for n, v in curve.items() if v[key] is not None]
            ax.plot([pos[n] for n, _ in pts], [y for _, y in pts], color=color, lw=2, marker="o", ms=4,
                    label=f"learned, α = {a:g}")
    for a, curve in report["forgetting"]["random"].items():
        pts = [(0, 1.0)] + [(n, v["alpha_c"] / a) for n, v in curve.items() if v["alpha_c"] is not None]
        axes[1].plot([pos[n] for n, _ in pts], [y for _, y in pts], color=ORANGE, lw=1.5, ls="--", marker="s",
                     ms=3, label=f"random, α = {a:g}")
    for ax, title in ((axes[0], "Steering left: α_B(n) / α"), (axes[1], "Damage left: α_C(n) / α")):
        ax.set_yscale("log")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set(xlabel="Free iterations after the kick, n (r = 32)", title=title)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("Equivalent reference strength ÷ injected α")
    fig.tight_layout()
    fig.savefig(run / "fig_forgetting.png", dpi=160)
    plt.close(fig)

    # 3. Raw tradeoff at r = 32
    r = cfg["one_shot_depth"]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ref = data.reference[r]
    rb, rc = ref.delta_b.mean(1), ref.delta_c.mean(1)
    ok = (rb > 0) & (rc > 0)
    ax.plot(rc[ok], rb[ok], color=INK_2, lw=2, marker="o", ms=3, label="reference (plain vector)")
    for n, color in zip(cfg["one_shot_n"], _ramp(len(cfg["one_shot_n"]))):
        pts = [(data.runs[c][1].mean(), data.runs[c][0].mean()) for c in learned(data, "one_shot", n=n)]
        pts = [(x, y) for x, y in pts if x > 0 and y > 0]
        if pts:
            ax.scatter(*zip(*pts), color=color, s=18, zorder=3, label=f"one-shot n = {n}")
    pts = [(data.runs[c][1].mean(), data.runs[c][0].mean()) for c in learned(data, "persistent", depth=r)]
    pts = [(x, y) for x, y in pts if x > 0 and y > 0]
    if pts:
        ax.scatter(*zip(*pts), color=AQUA, marker="D", s=24, zorder=3, label="persistent")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="ΔC (next-token loss, nats)", ylabel=b_label,
           title=f"Raw tradeoff at r = {r}")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(run / "fig_tradeoff.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- command line


def summary(report: dict) -> str:
    def s(g):
        if g["s"] is None:
            return "undefined"
        ci = f" [{np.exp(g['low']):.2f}, {np.exp(g['high']):.2f}]" if g["low"] is not None else ""
        return f"S = {g['s']:.2f}{ci} over α {g['alphas_defined']}"

    def t(x, name):
        if x is None:
            return f"  trend: fewer than two {name} with a defined S"
        lo, hi = x["low"], x["high"]
        ci = f"[{lo:+.2f}, {hi:+.2f}]" if lo is not None else "[undefined]"
        return f"  trend in log S: {x['difference']:+.2f} {ci}, rising={x['rising']}, falling={x['falling']}"

    lines = ["H1, one-shot at r = 32:"]
    lines += [f"  n = {n:>2}: {s(g)}" for n, g in report["h1_one_shot"]["per_n"].items()]
    lines.append(t(report["h1_one_shot"]["trend"], "n"))
    h2 = report["h2_persistent"]
    lines.append("H2, persistent:")
    for r, g in h2["per_r"].items():
        flag = "" if g["passes"]["frozen"] else (" (fails the frozen rule; passes the sensitivity variant)"
                                                  if g["passes"]["sensitivity"] else " (fails the rule)")
        lines.append(f"  r = {r:>2}: {s(g)}{flag}")
    for variant, x in h2["trend"].items():
        lines.append(f" {variant} rule, depths {h2['depths_passing'][variant]}:")
        lines.append(t(x, "passing depths"))
    lines.append(f"Largest ΔB within a loss budget of {report['loss_budget']} nats (equal compute: r iterations):")
    for r, row in report["budget_readout"].items():
        fmt = lambda v: "n/a" if v is None or v.get("delta_b") is None else f"{v['delta_b']:.2f}"
        lines.append(f"  r = {r:>2}: reference {fmt(row['reference'])}, persistent {fmt(row.get('persistent'))}")
    return "\n".join(lines)


def gain_summary(report: dict) -> str:
    def one(x):
        if x["s"] is None:
            return "undefined".ljust(22)
        ci = f" [{np.exp(x['low']):.2f}, {np.exp(x['high']):.2f}]" if x["low"] is not None else ""
        return f"{x['s']:.2f}{ci}".ljust(22)

    lines = [f"{'':>16} {'S (95% CI)':<22} {'G (95% CI)':<22}"]
    lines += [f"one-shot n = {n:>2}: {one(g['s'])} {one(g['g'])}" for n, g in report["one_shot"].items()]
    lines += [f"persistent r = {r:>2}: {one(g['s'])} {one(g['g'])}" for r, g in report["persistent"].items()]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--token-sets", type=Path, help="JSON word sets; default: word_sets/<behavior>.json for the run's behavior")
    parser.add_argument("--loss-budget", type=float, default=0.1)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--gain", action="store_true",
                        help="write report-stage2-gain.json (S and G per run and group) instead of the main report")
    args = parser.parse_args()
    sets = json.loads(args.token_sets.read_text()) if args.token_sets else word_sets(args.run)
    data, passing = load(args.run, sets)
    if args.gain:
        report = gain_report(data, passing, args.draws)
        (args.run / "report-stage2-gain.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        print(gain_summary(report))
        return
    report = analyze(data, passing, args.loss_budget, args.draws)
    (args.run / "report-stage2.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    figures(args.run, data, report, delta_b_label(sets))
    print(summary(report))


if __name__ == "__main__":
    main()
