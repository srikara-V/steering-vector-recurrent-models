"""Follow-up WP4: steering the prelude output e.

    python experiments/alignment_tax/embed_analysis.py pilot experiments/alignment_tax/results/embed-pilot-v1 \\
        --calibration experiments/alignment_tax/results/grid-v1
    python experiments/alignment_tax/embed_analysis.py main experiments/alignment_tax/results/embed-v1 \\
        --calibration experiments/alignment_tax/results/grid-v1

Both runs have only a stage 2; their unsteered baselines and calibration are the
calibration run's stage 1, with the same seeds and batches, so the differences are
paired exactly as in the main grid. α for e is in units of the mean ‖e‖.

* **pilot**: on its items (the first prompts and passages, seed 0), mean ΔB and ΔC
  per α_e and depth, an orientation-only S on the full calibration, the
  reproduction check, and the frozen rule for the main sweep's α_e (README, WP4):
  pilot grid points where, at r = 32, ΔB > 2 × the r = 32 ΔB floor and ΔC ≤ the
  learned reference's ΔC at α = 0.74148 on the same items; at most five, spread
  evenly in log α_e; WP4 stops if ΔB is not non-decreasing over that range.
  Writes ``report-pilot.json``.
* **main**: per depth and α_e, S and G with paired-bootstrap CIs; per depth the mean
  log S over α_e; the trend from the smallest depth passing the calibration's
  stage-1 rule to r = 64; α_C/α_e of the random e-direction; and, for comparison,
  the calibration run's persistent mean log S at each depth. Writes ``report.json``
  and ``fig_embed.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grid import Condition
from grid_analysis import gain_point, group, trend
from grid_report import assemble
from report_common import BLUE, GRID, INK_2, ORANGE, behavior_score
from recurrent_steering.selectivity import convert, gain
import grid_analysis
import window_analysis

HERE = Path(__file__).resolve().parent
CAP_ALPHA = 0.74148      # the main sweep keeps ΔC at most the reference's ΔC at this α (r = 32)
FLOOR_MULTIPLE = 2.0
MAX_ALPHAS = 5


def select_alphas(alphas, delta_b, delta_c, floor_b: float, cap_c: float, max_n: int = MAX_ALPHAS) -> dict:
    """The frozen rule for the main sweep's α_e from the pilot's r = 32 means (in α order)."""
    alphas, delta_b, delta_c = map(np.asarray, (alphas, delta_b, delta_c))
    ok = (delta_b > FLOOR_MULTIPLE * floor_b) & (delta_c <= cap_c)
    qualifying = [float(a) for a in alphas[ok]]
    if not qualifying:
        return dict(qualifying=[], chosen=[], random=[], monotone=None, proceed=False)
    lo, hi = np.flatnonzero(ok)[[0, -1]]
    monotone = bool(np.all(np.diff(delta_b[lo:hi + 1]) >= 0))
    idx = sorted(set(np.linspace(0, len(qualifying) - 1, min(max_n, len(qualifying))).round().astype(int)))
    chosen = [qualifying[i] for i in idx]
    return dict(qualifying=qualifying, chosen=chosen, random=sorted({chosen[0], chosen[-1]}),
                monotone=monotone, proceed=monotone)


def _f(x):
    return float(x) if x is not None and np.isfinite(x) else None


def pilot(run: Path, calibration_run: Path, sets: dict) -> dict:
    gp, g1 = assemble(run, 2), assemble(calibration_run, 1)
    cp, c1 = gp["config"], g1["config"]
    n_p, n_c = gp["b"].shape[2], gp["c"].shape[2]
    rows = [c1["seeds"].index(s) for s in cp["seeds"]]
    sp = behavior_score(gp["b"], gp["candidates"], sets)                                  # [S, C, P]
    s1 = behavior_score(g1["b"][rows][:, :, :n_p], g1["candidates"], sets)
    lp, l1 = gp["c"], g1["c"][rows][:, :, :n_c]
    index1 = {c: i for i, c in enumerate(g1["conditions"])}
    base = {r: index1[Condition("none", r)] for r in c1["depths"]}
    refs = [(i, index1[c]) for i, c in enumerate(gp["conditions"]) if c.mode == "reference"]
    checks = dict(reference_vs_stage1=dict(
        b=float(max(np.abs(gp["b"][:, i] - g1["b"][rows][:, j, :n_p]).max() for i, j in refs)),
        c=float(max(np.abs(lp[:, i] - l1[:, j]).max() for i, j in refs))), seconds=gp["seconds"])
    cal, _ = grid_analysis.load(calibration_run, sets)
    points = []
    for i, c in enumerate(gp["conditions"]):
        if c.mode != "embed":
            continue
        db = float((sp[:, i] - s1[:, base[c.depth]]).mean())
        dc = float((lp[:, i] - l1[:, base[c.depth]]).mean())
        curves = cal.reference[c.depth].curves()
        p = convert(*curves, db, dc, cal.floor[c.depth])
        points.append(dict(vector=c.vector, depth=c.depth, alpha=c.alpha, mean_delta_b=db, mean_delta_c=dc,
                           alpha_b=_f(p.alpha_b), alpha_c=_f(p.alpha_c), s=_f(p.s),
                           g=_f(gain(*curves, db, dc, cal.floor[c.depth]))))
    cap = float((l1[:, index1[Condition("reference", 32, "learned", CAP_ALPHA)]] - l1[:, base[32]]).mean())
    at32 = sorted((p for p in points if p["depth"] == 32 and p["vector"] == "learned_e"), key=lambda p: p["alpha"])
    rule = select_alphas([p["alpha"] for p in at32], [p["mean_delta_b"] for p in at32],
                         [p["mean_delta_c"] for p in at32], cal.floor[32].b, cap)
    rule.update(floor_b_32=cal.floor[32].b, cap_delta_c=cap, cap_alpha=CAP_ALPHA)
    return dict(checks=checks, points=points, rule=rule, items=dict(prompts=n_p, passages=n_c), seeds=cp["seeds"])


# ---------------------------------------------------------------- main sweep


def analyze(data, passing: list[int], cal_report: dict, draws: int) -> dict:
    depths = sorted({c.depth for c in data.runs if c.mode == "embed"})
    learned = {r: sorted((c for c in data.runs if c.mode == "embed" and c.vector == "learned_e" and c.depth == r),
                         key=lambda c: c.alpha) for r in depths}
    per_alpha = {r: {c.alpha: window_analysis.with_ci(data, c, draws, seed=r) for c in learned[r]} for r in depths}
    by_depth = {r: dict(group(data, learned[r], draws, seed=r), passes_rule=r in passing) for r in depths}
    settled = [r for r in depths if r in passing]
    out_trend = trend(data, learned[settled[0]], learned[64], draws, seed=99) if settled and 64 in settled else None
    random = {f"{c.depth}:{c.alpha}": dict(gain_point(data, c), alpha_c_over_alpha=(
        None if gain_point(data, c)["alpha_c"] is None else gain_point(data, c)["alpha_c"] / c.alpha))
        for c in data.runs if c.mode == "embed" and c.vector == "random_e"}
    persistent = {int(r): dict(s=v["s"], low=v["low"], high=v["high"])
                  for r, v in cal_report["h2_persistent"]["per_r"].items()} if cal_report else None
    return dict(per_alpha=per_alpha, by_depth=by_depth, trend=out_trend, trend_from=settled[0] if settled else None,
                random=random, persistent_for_comparison=persistent, passing=passing, draws=draws)


def figure(run: Path, report: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=150)
    ax.axhline(1, color=INK_2, lw=1, ls="--")
    for key, color, label in (("by_depth", ORANGE, "steering e (mean over α_e)"),
                              ("persistent_for_comparison", BLUE, "persistent, state (grid-v1)")):
        rows = report.get(key) or {}
        rs = sorted(int(r) for r in rows if rows[r].get("s") is not None)
        if not rs:
            continue
        s = np.array([rows[r]["s"] for r in rs])
        lo = np.array([np.exp(rows[r]["low"]) if rows[r]["low"] is not None else np.nan for r in rs])
        hi = np.array([np.exp(rows[r]["high"]) if rows[r]["high"] is not None else np.nan for r in rs])
        ax.errorbar(rs, s, yerr=[s - lo, hi - s], color=color, marker="o", capsize=3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Loop iterations r")
    ax.set_ylabel("Selectivity S")
    ax.set_title("Steering the prelude output e vs. persistent steering")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "fig_embed.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("pilot", "main"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--token-sets", type=Path, default=HERE / "sentiment_word_sets.json")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    sets = json.loads(args.token_sets.read_text())
    f = lambda x: "—" if x is None else f"{x:.3f}"
    if args.what == "pilot":
        report = pilot(args.run, args.calibration, sets)
        (args.run / "report-pilot.json").write_text(json.dumps(report, indent=2) + "\n")
        print("checks:", report["checks"])
        for p in sorted(report["points"], key=lambda p: (p["vector"], p["depth"], p["alpha"])):
            print(f"{p['vector']:9} r={p['depth']:<3} α_e={p['alpha']:<7} ΔB {p['mean_delta_b']:8.3f} "
                  f"ΔC {p['mean_delta_c']:8.4f} α_B {f(p['alpha_b'])} α_C {f(p['alpha_c'])} S {f(p['s'])} G {f(p['g'])}")
        print("rule:", report["rule"])
        return
    data, passing, checks = window_analysis.load(args.run, args.calibration, sets)
    cal_path = args.calibration / "report-stage2.json"
    cal_report = json.loads(cal_path.read_text()) if cal_path.exists() else None
    report = dict(analyze(data, passing["frozen"], cal_report, args.draws), checks=checks)
    (args.run / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    figure(args.run, report)
    print("checks:", checks)
    for r, g in report["by_depth"].items():
        print(f"r={r:<3} mean S {f(g['s'])} [{f(g['low'] and np.exp(g['low']))}, {f(g['high'] and np.exp(g['high']))}]"
              f" passes={g['passes_rule']}")
        for a, p in report["per_alpha"][r].items():
            print(f"   α_e={a:<7} ΔB {p['mean_delta_b']:.3f} ΔC {p['mean_delta_c']:.4f} S {f(p['s'])} {p['s_ci']} "
                  f"G {f(p['g'])} {p['g_ci']}")
    print("trend:", report["trend"], "from r =", report["trend_from"])
    print("random:", {k: (round(v["mean_delta_c"], 4), v["alpha_c_over_alpha"]) for k, v in report["random"].items()})


if __name__ == "__main__":
    main()
