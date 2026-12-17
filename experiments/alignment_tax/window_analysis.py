"""Follow-up WP2: does persistent steering equal the sum of its pushes?

    python experiments/alignment_tax/window_analysis.py --predict experiments/alignment_tax/results/grid-v1
    python experiments/alignment_tax/window_analysis.py experiments/alignment_tax/results/window-v1 \\
        --calibration experiments/alignment_tax/results/grid-v1

The window run (``grid.WINDOW_CONFIG``) has only a stage 2. Its calibration and
unsteered baselines are the calibration run's stage 1, with the same seeds and
batches, so the differences are paired exactly as in the main grid.

* **Predictions** (``--predict``, from the calibration run's report-stage2.json, written
  into the study README before the window run): the window over the last k
  boundaries is k pushes, the one at boundary r − j followed by j free iterations,
  j = 0 … k − 1. If pushes add, α_B(k)/α = Σ_j f_B(j) and α_C(k)/α = Σ_j f_C(j),
  where f(j) = α_B(j)/α (or α_C) of the one-shot run at n = j and f(0) = 1. If the
  leftovers of different pushes were at right angles, damage would add as the root
  of the sum of squares. Gaps in the measured n are filled by linear interpolation
  in j; a value below the floor between two defined ones is interpolated too; after
  the last defined n the steering is taken as 0, and the damage is given as a range,
  from 0 to a linear decay reaching 0 at the next measured n.
* **Checks** (exact): the persistent runs reproduce the calibration run's stage 2,
  and the three reference runs its stage 1; the full window (k = 32) is the
  persistent run at r = 32 by construction.
* **Results**: α_B(k)/α and α_C(k)/α against the predictions, with S and G per run;
  open persistent (boundaries 1 … r − 1) by depth, its S and G with the frozen
  analysis (mean log S over α, paired bootstrap, trend from the smallest passing
  depth to r = 64), and the predicted α_B ≈ α_B(persistent) − α.

Writes ``report.json`` and ``fig_window.png`` into the window run directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grid import Condition
from grid_analysis import Data, _finite, gain_point, interval, learned, trend
from grid_report import assemble, check_stage1
from report_common import BLUE, GRID, INK_2, ORANGE, RAMP, behavior_score
from recurrent_steering.selectivity import Floor, Reference, bootstrap_both

HERE = Path(__file__).resolve().parent
TOLERANCE = 0.15   # prediction 1: observed within 15% of the predicted steering sum


# ---------------------------------------------------------------- predictions


def fill(fractions: dict[int, float | None], ks: int, decay_to: int | None = None) -> np.ndarray:
    """f(j) for j = 0 … ks − 1 from one-shot fractions measured at some n (None: below the floor).

    f(0) = 1. Interior gaps and interior undefined values are linearly interpolated.
    After the last defined n the value is 0, or, with ``decay_to``, falls linearly to
    0 at the first measured n after it (or at ``decay_to`` if there is none).
    """
    known = {0: 1.0, **{int(n): v for n, v in fractions.items()}}
    defined = sorted(n for n, v in known.items() if v is not None)
    last = defined[-1]
    after = [n for n in sorted(known) if n > last]
    end = after[0] if after else decay_to
    out = np.zeros(ks)
    for j in range(ks):
        if j <= last:
            out[j] = np.interp(j, defined, [known[n] for n in defined])
        elif decay_to is not None and end is not None and j < end:
            out[j] = known[last] * (end - j) / (end - last)
    return out


def predictions(stage2_report: dict, ks: list[int]) -> dict:
    """Predicted α_B(k)/α and α_C(k)/α (sum, root-sum-of-squares) for each one-shot α."""
    out = {}
    for alpha, curve in stage2_report["forgetting"]["learned"].items():
        a = float(alpha)
        fb = {n: (v["alpha_b"] / a if v["alpha_b"] is not None else None) for n, v in curve.items()}
        fc = {n: (v["alpha_c"] / a if v["alpha_c"] is not None else None) for n, v in curve.items()}
        b = fill(fb, max(ks))
        c_low, c_high = fill(fc, max(ks)), fill(fc, max(ks), decay_to=max(ks))
        out[a] = {k: dict(steering_sum=float(b[:k].sum()),
                          damage_sum=[float(c_low[:k].sum()), float(c_high[:k].sum())],
                          damage_rss=[float(np.sqrt((c_low[:k] ** 2).sum())), float(np.sqrt((c_high[:k] ** 2).sum()))])
                  for k in ks}
    return out


# ---------------------------------------------------------------- data


def load(window_run: Path, calibration_run: Path, sets: dict) -> tuple[Data, dict, dict]:
    """Window runs as differences against the calibration run's stage-1 unsteered runs."""
    g1, gw = assemble(calibration_run, 1), assemble(window_run, 2)
    c1, cw = g1["config"], gw["config"]
    shared = ("vectors_sha256", "seeds", "prompt_batch", "passage_batch", "reference_alphas", "depths",
              "random_direction_seed", "behavior")
    if any(c1[k] != cw[k] for k in shared) or not np.array_equal(g1["candidates"], gw["candidates"]):
        raise ValueError("The window run and its calibration run differ in a shared setting")
    s1, sw = behavior_score(g1["b"], g1["candidates"], sets), behavior_score(gw["b"], gw["candidates"], sets)
    l1, lw = g1["c"], gw["c"]
    alphas = np.array(c1["reference_alphas"])
    index1 = {c: i for i, c in enumerate(g1["conditions"])}
    base = {r: index1[Condition("none", r)] for r in c1["depths"]}
    reference, by_seed, floor, runs, runs_by_seed = {}, {}, {}, {}, {}
    for r in c1["depths"]:
        idx = [index1[Condition("reference", r, "learned", float(a))] for a in alphas]
        db, dc = s1[:, idx] - s1[:, [base[r]]], l1[:, idx] - l1[:, [base[r]]]
        reference[r] = Reference(alphas, db.mean(0), dc.mean(0))
        by_seed[r] = [Reference(alphas, db[s], dc[s]) for s in range(db.shape[0])]
        floor[r] = Floor.from_unsteered(s1[0, base[r]] - s1[1, base[r]], l1[0, base[r]] - l1[1, base[r]],
                                        c1["min_elasticity"])
    for i, c in enumerate(gw["conditions"]):
        db, dc = sw[:, i] - s1[:, base[c.depth]], lw[:, i] - l1[:, base[c.depth]]
        runs[c] = (db.mean(0), dc.mean(0))
        runs_by_seed[c] = [(db[s], dc[s]) for s in range(db.shape[0])]
    passing = {"frozen": [int(r) for r, d in check_stage1(g1, sets)["depths"].items() if d["passes"]]}
    checks = reproduction(g1, gw, calibration_run)
    return Data(cw, alphas, reference, by_seed, floor, runs, runs_by_seed), passing, dict(checks, seconds=gw["seconds"])


def reproduction(g1: dict, gw: dict, calibration_run: Path) -> dict:
    """Max |difference| of the raw readouts that must equal the calibration run's."""
    out = {}
    index1 = {c: i for i, c in enumerate(g1["conditions"])}
    refs = [(i, index1[c]) for i, c in enumerate(gw["conditions"]) if c.mode == "reference" and c in index1]
    out["reference_vs_stage1"] = dict(
        b=float(max(np.abs(gw["b"][:, i] - g1["b"][:, j]).max() for i, j in refs)),
        c=float(max(np.abs(gw["c"][:, i] - g1["c"][:, j]).max() for i, j in refs)))
    try:
        g2 = assemble(calibration_run, 2)
    except FileNotFoundError:
        return out
    index2 = {c: i for i, c in enumerate(g2["conditions"])}
    pers = [(i, index2[c]) for i, c in enumerate(gw["conditions"]) if c.mode == "persistent" and c in index2]
    if not pers:
        return out
    out["persistent_vs_stage2"] = dict(
        runs=len(pers),
        b=float(max(np.abs(gw["b"][:, i] - g2["b"][:, j]).max() for i, j in pers)),
        c=float(max(np.abs(gw["c"][:, i] - g2["c"][:, j]).max() for i, j in pers)))
    return out


# ---------------------------------------------------------------- analysis


def _ci(x) -> list[float] | None:
    return [float(np.exp(x.low)), float(np.exp(x.high))] if np.isfinite(x.low) else None


def with_ci(data: Data, c: Condition, draws: int, seed: int) -> dict:
    p = gain_point(data, c)
    both = bootstrap_both(data.reference[c.depth], [data.runs[c]], data.floor[c.depth], draws=draws, seed=seed)
    frac = lambda x: None if x is None else x / c.alpha
    return dict(p, alpha_b_over_alpha=frac(p["alpha_b"]), alpha_c_over_alpha=frac(p["alpha_c"]),
                s_ci=_ci(both["s"]), g_ci=_ci(both["g"]))


def window(data: Data, predicted: dict, draws: int) -> dict:
    cfg = data.cfg
    out = {}
    for vec, alphas in (("learned", cfg["window_alphas"]), ("random", cfg["window_random_alphas"])):
        out[vec] = {}
        for a in alphas:
            rows = {}
            for k in cfg["window_k"]:
                c = Condition("window", cfg["window_depth"], vec, a, k=k)
                row = with_ci(data, c, draws, seed=k)
                if vec == "learned" and a in predicted:
                    pred = predicted[a][k]
                    obs = row["alpha_b_over_alpha"]
                    row["predicted"] = pred
                    row["steering_ratio"] = None if obs is None else obs / pred["steering_sum"]
                rows[k] = row
            out[vec][a] = rows
    tested = [(a, k, r["steering_ratio"]) for a, rows in out["learned"].items() for k, r in rows.items()
              if r.get("steering_ratio") is not None]
    verdict = dict(tolerance=TOLERANCE, compared=len(tested),
                   worst=max(tested, key=lambda t: abs(t[2] - 1)) if tested else None,
                   passes=bool(tested) and all(abs(t[2] - 1) <= TOLERANCE for t in tested))
    return dict(runs=out, prediction_1=verdict)


def open_persistent(data: Data, passing: dict, draws: int) -> dict:
    per_r = {}
    for r in data.cfg["depths"]:
        conds = learned(data, "open_persistent", depth=r)
        both = bootstrap_both(data.reference[r], [data.runs[c] for c in conds], data.floor[r], draws=draws,
                              seed=2000 + r)
        rows = {}
        for c in conds:
            row = with_ci(data, c, draws, seed=2000 + r)
            closed = gain_point(data, Condition("persistent", r, "learned", c.alpha))
            row["closed_alpha_b_over_alpha"] = None if closed["alpha_b"] is None else closed["alpha_b"] / c.alpha
            row["predicted_alpha_b_over_alpha"] = (None if closed["alpha_b"] is None
                                                   else closed["alpha_b"] / c.alpha - 1)
            rows[c.alpha] = row
        random = {c.alpha: with_ci(data, c, draws, seed=3000 + r)
                  for c in data.runs if c.mode == "open_persistent" and c.vector == "random" and c.depth == r}
        per_r[r] = dict(passes=r in passing["frozen"], s=interval(both["s"]), g=interval(both["g"]),
                        per_alpha=rows, random=random)
    rs = [r for r in passing["frozen"] if per_r[r]["s"]["s"] is not None]
    trend_s = None
    if len(rs) >= 2:
        trend_s = dict(r_low=rs[0], r_high=rs[-1],
                       **trend(data, learned(data, "open_persistent", depth=rs[0]),
                               learned(data, "open_persistent", depth=rs[-1]), draws, seed=299))
    return dict(per_r=per_r, trend=trend_s)


def analyze(data: Data, passing: dict, checks: dict, predicted: dict, draws: int) -> dict:
    return dict(checks=checks, depths_passing_rule=passing, predictions=predicted,
                window=window(data, predicted, draws), open_persistent=open_persistent(data, passing, draws),
                draws=draws)


# ---------------------------------------------------------------- figure and command line


def figure(run: Path, report: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    # keys are strings after a JSON round trip
    runs = {float(a): {int(k): v for k, v in rows.items()} for a, rows in report["window"]["runs"]["learned"].items()}
    predictions = {float(a): {int(k): v for k, v in rows.items()} for a, rows in report["predictions"].items()}
    colors = [RAMP[i] for i in (2, 4, 5, 6)][-len(runs):]
    for (a, rows), color in zip(runs.items(), colors):
        ks = sorted(rows)
        for ax, key in ((axes[0], "alpha_b_over_alpha"), (axes[1], "alpha_c_over_alpha")):
            pts = [(k, rows[k][key]) for k in ks if rows[k][key] is not None]
            if pts:
                ax.plot(*zip(*pts), color=color, lw=2, marker="o", ms=4, label=f"observed, α = {a:g}")
        pred = predictions.get(a)
        if pred:
            axes[0].plot(ks, [pred[k]["steering_sum"] for k in ks], color=color, lw=1, ls="--")
            axes[1].fill_between(ks, [pred[k]["damage_sum"][0] for k in ks], [pred[k]["damage_sum"][1] for k in ks],
                                 color=color, alpha=0.15, lw=0)
            axes[1].plot(ks, [pred[k]["damage_sum"][0] for k in ks], color=color, lw=1, ls="--")
            axes[1].plot(ks, [pred[k]["damage_rss"][0] for k in ks], color=color, lw=1, ls=":")
    axes[0].set(title="Steering (dashed: sum of one-shot kicks)", ylabel="α_B(k) / α")
    axes[1].set(title="Damage (dashed: straight sum; dotted: RSS)", ylabel="α_C(k) / α")
    for ax in axes[:2]:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Window length k (boundaries 33 − k … 32)")
        ax.legend(frameon=False, fontsize=7)
    ax = axes[2]
    per_r = report["open_persistent"]["per_r"]
    for key, color, label in (("s", BLUE, "S"), ("g", ORANGE, "G")):
        pts = [(int(r), v[key]) for r, v in per_r.items() if v[key]["s"] is not None]
        for r, x in pts:
            lo, hi = (np.exp(x["low"]), np.exp(x["high"])) if x["low"] is not None else (x["s"], x["s"])
            ax.errorbar([r], [x["s"]], yerr=[[x["s"] - lo], [hi - x["s"]]], color=color, capsize=3, marker="o", ms=4)
        ax.plot([r for r, _ in pts], [x["s"] for _, x in pts], color=color, lw=1.5, label=label)
    ax.axhline(1, color=INK_2, lw=1, ls="--")
    ax.set_xscale("log", base=2)
    ax.set(xlabel="Depth r", ylabel="Geometric mean over α", title="Open persistent (boundaries 1 … r − 1)")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        lim = ax.dataLim
        if not (ax.has_data() and np.isfinite(lim.x0) and lim.x0 > 0 and lim.width > 0):
            ax.set_xscale("linear")    # nothing to show on a log axis (e.g. on the tiny test model)
    fig.tight_layout()
    fig.savefig(run / "fig_window.png", dpi=160)
    plt.close(fig)


def summary(report: dict) -> str:
    f = lambda x: "—" if x is None else f"{x:.2f}"
    lines = [f"Checks: {report['checks']}", "Window (learned): α_B/α observed vs predicted sum; α_C/α vs [RSS, sum]"]
    for a, rows in report["window"]["runs"]["learned"].items():
        for k, r in rows.items():
            p = r.get("predicted")
            pred = "" if not p else (f" pred {p['steering_sum']:.2f}; α_C/α {f(r['alpha_c_over_alpha'])} vs "
                                     f"RSS {p['damage_rss'][0]:.2f}–{p['damage_rss'][1]:.2f}, "
                                     f"sum {p['damage_sum'][0]:.2f}–{p['damage_sum'][1]:.2f}")
            lines.append(f"  α={a:<5} k={k:>2}: α_B/α {f(r['alpha_b_over_alpha'])}{pred}  S {f(r['s'])} G {f(r['g'])}")
    lines.append(f"Prediction 1: {report['window']['prediction_1']}")
    lines.append("Open persistent: S and G (geometric mean over α, 95% CI)")
    for r, v in report["open_persistent"]["per_r"].items():
        ci = lambda x: f"{f(x['s'])}" + (f" [{np.exp(x['low']):.2f}, {np.exp(x['high']):.2f}]" if x["low"] is not None else "")
        lines.append(f"  r={r:>2}: S {ci(v['s'])}  G {ci(v['g'])}")
    lines.append(f"  trend: {report['open_persistent']['trend']}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="window run directory (or, with --predict, the calibration run)")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--predict", action="store_true", help="print the predictions from a calibration run")
    parser.add_argument("--token-sets", type=Path, default=HERE / "sentiment_word_sets.json")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    ks = [1, 2, 3, 4, 6, 8, 16, 32]
    if args.predict:
        pred = predictions(json.loads((args.run / "report-stage2.json").read_text()), ks)
        print(json.dumps(pred, indent=1))
        return
    stage2 = json.loads((args.calibration / "report-stage2.json").read_text())
    data, passing, checks = load(args.run, args.calibration, json.loads(args.token_sets.read_text()))
    predicted = predictions(stage2, data.cfg["window_k"])
    report = analyze(data, passing, checks, predicted, args.draws)
    (args.run / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    figure(args.run, json.loads(json.dumps(report, default=str)))
    print(summary(report))


if __name__ == "__main__":
    main()
