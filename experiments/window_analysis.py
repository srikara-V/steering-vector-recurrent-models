"""Window and "omit last" runs (grid.WINDOW_CONFIG), on grid-v1's calibration.

    python experiments/window_analysis.py experiments/results/window-v1 --calibration experiments/results/grid-v1
    python experiments/window_analysis.py --predict experiments/results/grid-v1

The window run has only a stage 2. Its unsteered baselines and calibration are the
calibration run's stage 1 (same seeds and batches), so differences pair exactly.

* Checks: the persistent runs must equal the calibration run's stage 2, and the
  three reference runs its stage 1 (maximum absolute difference, expected 0).
* Window over the last k boundaries: α_B(k)/α and α_C(k)/α against predictions
  made from the one-shot forgetting curves (``--predict``). If the k pushes add,
  α_B(k)/α = Σ_j f_B(j), where f_B(j) = α_B/α of the one-shot run with j free
  iterations (f(0) = 1). Damage is predicted both as a straight sum and as a root
  sum of squares (pushes at right angles). Gaps between measured n are
  interpolated; after the last defined n, steering is 0 and damage is a range from
  0 to a linear decay reaching 0 at the next measured n.
* Open persistent ("omit last": boundaries 1 … r − 1): S and G per depth, as in
  grid_analysis.py, and the trend from the smallest passing depth to the largest.

Writes report.json and fig_window.png into the window run directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grid import Condition
from grid_analysis import Data, gain_point, interval, learned, paired, passing_depths, point_with_ci, trend
from grid_report import assemble
from report_common import BLUE, INK_2, ORANGE, RAMP, style, word_sets
from recurrent_steering.selectivity import bootstrap

TOLERANCE = 0.15   # prediction 1: observed steering within 15% of the predicted sum
SHARED = ("vectors_sha256", "seeds", "prompt_batch", "passage_batch", "reference_alphas", "depths",
          "random_direction_seed", "behavior")   # settings a stage-2-only run shares with its calibration run


# ---------------------------------------------------------------- predictions


def fill(fractions: dict[int, float | None], ks: int, decay_to: int | None = None) -> np.ndarray:
    """f(j) for j = 0 … ks − 1 from one-shot fractions measured at some n (None: below the floor).

    f(0) = 1. Gaps and undefined values between defined ones are interpolated. After the
    last defined n, f is 0, or with ``decay_to`` falls linearly to 0 at the next measured n
    (or at ``decay_to`` if there is none).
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
    """Predicted α_B(k)/α and α_C(k)/α (straight sum and root sum of squares) for each one-shot α."""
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


def load_stage2_only(run: Path, calibration_run: Path, sets: dict) -> tuple[dict, dict, Data]:
    """A stage-2-only run (window or embed) and its calibration run's stage 1, as paired differences."""
    g1, g2 = assemble(calibration_run, 1), assemble(run, 2)
    if any(g1["config"][k] != g2["config"][k] for k in SHARED) or not np.array_equal(g1["candidates"], g2["candidates"]):
        raise ValueError(f"{run} and its calibration run differ in a shared setting")
    return g1, g2, paired(g1, [g2], sets)


def max_difference(a: dict, b: dict, pairs: list[tuple[int, int]]) -> dict:
    """Largest |difference| between the raw readouts of condition pairs (i in a, j in b)."""
    return dict(b=float(max(np.abs(a["b"][:, i] - b["b"][:, j]).max() for i, j in pairs)),
                c=float(max(np.abs(a["c"][:, i] - b["c"][:, j]).max() for i, j in pairs)))


def load(window_run: Path, calibration_run: Path, sets: dict) -> tuple[Data, dict, dict]:
    """The window run's data, the depths passing the stage-1 rule, and the reproduction checks."""
    g1, gw, data = load_stage2_only(window_run, calibration_run, sets)
    index1 = {c: i for i, c in enumerate(g1["conditions"])}
    refs = [(i, index1[c]) for i, c in enumerate(gw["conditions"]) if c.mode == "reference" and c in index1]
    checks = dict(reference_vs_stage1=max_difference(gw, g1, refs))
    if any(calibration_run.glob("stage2-*.json")):
        g2 = assemble(calibration_run, 2)
        index2 = {c: i for i, c in enumerate(g2["conditions"])}
        pers = [(i, index2[c]) for i, c in enumerate(gw["conditions"]) if c.mode == "persistent" and c in index2]
        if pers:
            checks["persistent_vs_stage2"] = dict(runs=len(pers), **max_difference(gw, g2, pers))
    return data, passing_depths(g1, sets, sensitivity=False), dict(checks, seconds=gw["seconds"])


# ---------------------------------------------------------------- analysis


def window(data: Data, predicted: dict, draws: int) -> dict:
    """Every window run, with S, G and their intervals, against the predictions."""
    cfg = data.cfg
    out = {}
    for vec, alphas in (("learned", cfg["window_alphas"]), ("random", cfg["window_random_alphas"])):
        out[vec] = {}
        for a in alphas:
            rows = {}
            for k in cfg["window_k"]:
                row = point_with_ci(data, Condition("window", cfg["window_depth"], vec, a, k=k), draws, seed=k)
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
    """Persistent steering without the final push: S and G per depth, and the trend."""
    per_r = {}
    for r in data.cfg["depths"]:
        conds = learned(data, "open_persistent", depth=r)
        both = bootstrap(data.reference[r], [data.runs[c] for c in conds], data.floor[r], draws=draws, seed=2000 + r)
        rows = {}
        for c in conds:
            row = point_with_ci(data, c, draws, seed=2000 + r)
            closed = gain_point(data, Condition("persistent", r, "learned", c.alpha))["alpha_b"]
            row["closed_alpha_b_over_alpha"] = None if closed is None else closed / c.alpha
            row["predicted_alpha_b_over_alpha"] = None if closed is None else closed / c.alpha - 1
            rows[c.alpha] = row
        random = {c.alpha: point_with_ci(data, c, draws, seed=3000 + r)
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
    plt = style()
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
    parser.add_argument("--token-sets", type=Path, help="JSON word sets; default: word_sets/<behavior>.json for the run's behavior")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    ks = [1, 2, 3, 4, 6, 8, 16, 32]
    if args.predict:
        pred = predictions(json.loads((args.run / "report-stage2.json").read_text()), ks)
        print(json.dumps(pred, indent=1))
        return
    stage2 = json.loads((args.calibration / "report-stage2.json").read_text())
    sets = json.loads(args.token_sets.read_text()) if args.token_sets else word_sets(args.run)
    data, passing, checks = load(args.run, args.calibration, sets)
    predicted = predictions(stage2, data.cfg["window_k"])
    report = analyze(data, passing, checks, predicted, args.draws)
    (args.run / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    figure(args.run, json.loads(json.dumps(report, default=str)))
    print(summary(report))


if __name__ == "__main__":
    main()
