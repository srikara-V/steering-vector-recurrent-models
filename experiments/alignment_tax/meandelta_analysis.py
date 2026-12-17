"""Follow-up WP3b: is a persistent run's selectivity reshaping or context dependence?

    python experiments/alignment_tax/meandelta_analysis.py experiments/alignment_tax/results/meandelta-v1 \\
        --calibration experiments/alignment_tax/results/grid-v1 --persistent-alpha 0.2

δ̄ is the mean persistent δ over the pilot-split prompts (diagnostics.py). Adding
c · δ̄ once at boundary 32 is a plain constant vector. If it reaches the persistent
run's S and G, the loop only reshaped the CAA vector into a better constant one;
if the persistent run beats it, the loop does something no constant vector can.

For each c: S and G with paired-bootstrap CIs on the calibration run's r = 32
reference (the same draws as the persistent run's), and the paired difference
log G(persistent) − log G(c · δ̄) (and the same for S), one shared draw of prompts
and passages. The frozen reading uses CI overlap; the paired difference is the
sharper test and is reported next to it.

Writes ``report.json`` into the run directory (``report-<name>.json`` with ``--name``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grid import Condition
from grid_analysis import Data, gain_point
from recurrent_steering.selectivity import STATISTICS, _interval, bootstrap_both
import grid_analysis
import window_analysis

HERE = Path(__file__).resolve().parent


def paired_difference(data: Data, a: tuple, b: tuple, depth: int, draws: int, seed: int) -> dict:
    """log X(a) − log X(b) for X = S and G, with one shared draw of prompts and passages."""
    ref, floor = data.reference[depth], data.floor[depth]
    n_b, n_c = ref.delta_b.shape[1], ref.delta_c.shape[1]

    def value(stat, prompts=None, passages=None):
        curves = ref.curves(prompts, passages)
        out = []
        for b_, c_ in (a, b):
            bb = b_ if prompts is None else b_[prompts]
            cc = c_ if passages is None else c_[passages]
            out.append(STATISTICS[stat](*curves, float(bb.mean()), float(cc.mean()), floor))
        return out[0] - out[1]

    rng = np.random.default_rng(seed)
    draws_ = [(rng.integers(0, n_b, n_b), rng.integers(0, n_c, n_c)) for _ in range(draws)]
    out = {}
    for stat in ("s", "g"):
        x = _interval(value(stat), [value(stat, p, q) for p, q in draws_], 0.95)
        out[stat] = dict(log_difference=_f(x.estimate), low=_f(x.low), high=_f(x.high), defined_draws=x.defined,
                         persistent_better=bool(x.excludes_zero and x.low > 0),
                         plain_better=bool(x.excludes_zero and x.high < 0))
    return out


def _f(x):
    return float(x) if np.isfinite(x) else None


def _ci(x):
    return [float(np.exp(x.low)), float(np.exp(x.high))] if np.isfinite(x.low) else None


def overlap(a, b) -> bool | None:
    if a is None or b is None:
        return None
    return bool(a[0] <= b[1] and b[0] <= a[1])


def analyze(data: Data, target: tuple, target_point: dict, draws: int) -> dict:
    cfg = data.cfg
    r = cfg["meandelta_depth"]
    t_ci = bootstrap_both(data.reference[r], [target], data.floor[r], draws=draws, seed=0)
    persistent = dict(target_point, s_ci=_ci(t_ci["s"]), g_ci=_ci(t_ci["g"]))
    rows = {}
    for c, a in zip(cfg["meandelta_c"], cfg["meandelta_alphas"]):
        cond = Condition("reference", r, "meandelta", a)
        p = gain_point(data, cond)
        ci = bootstrap_both(data.reference[r], [data.runs[cond]], data.floor[r], draws=draws, seed=0)
        row = dict(p, c=c, s_ci=_ci(ci["s"]), g_ci=_ci(ci["g"]))
        row["s_ci_overlaps_persistent"] = overlap(row["s_ci"], persistent["s_ci"])
        row["g_ci_overlaps_persistent"] = overlap(row["g_ci"], persistent["g_ci"])
        row["persistent_minus_plain"] = paired_difference(data, target, data.runs[cond], r, draws, seed=1)
        rows[c] = row
    reached = [c for c, row in rows.items() if row["s_ci_overlaps_persistent"] and row["g_ci_overlaps_persistent"]]
    beaten = [c for c, row in rows.items() if row["persistent_minus_plain"]["g"]["persistent_better"]]
    return dict(persistent=persistent, meandelta=rows,
                reading=dict(c_where_plain_reaches_persistent_s_and_g=reached,
                             c_where_persistent_g_beats_plain_paired=beaten,
                             reshaping=bool(reached), context_dependence=not reached),
                checks=None, draws=draws)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--persistent-alpha", type=float, required=True)
    parser.add_argument("--token-sets", type=Path, default=HERE / "sentiment_word_sets.json")
    parser.add_argument("--name", default="")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    sets = json.loads(args.token_sets.read_text())
    data, _, checks = window_analysis.load(args.run, args.calibration, sets)
    cal, _ = grid_analysis.load(args.calibration, sets)
    r = data.cfg["meandelta_depth"]
    cond = Condition("persistent", r, "learned", args.persistent_alpha)
    if not all(np.array_equal(x, y) for x, y in zip(cal.reference[r].delta_b, data.reference[r].delta_b)):
        raise ValueError("Calibrations differ")
    report = analyze(data, cal.runs[cond], gain_point(cal, cond), args.draws)
    report["checks"] = checks
    report["token_sets"] = sets
    name = f"report-{args.name}.json" if args.name else "report.json"
    (args.run / name).write_text(json.dumps(report, indent=2, default=str) + "\n")
    f = lambda x: "—" if x is None else f"{x:.3f}"
    ci = lambda x: "" if x is None else f" ({x[0]:.2f}–{x[1]:.2f})"
    p = report["persistent"]
    print(f"checks: {checks}")
    print(f"persistent α={args.persistent_alpha}: ΔB {p['mean_delta_b']:.3f} ΔC {p['mean_delta_c']:.4f} "
          f"S {f(p['s'])}{ci(p['s_ci'])} G {f(p['g'])}{ci(p['g_ci'])}")
    for c, row in report["meandelta"].items():
        d = row["persistent_minus_plain"]
        print(f"c={c:<5} α={row['alpha']:.4f} ΔB {row['mean_delta_b']:.3f} ΔC {row['mean_delta_c']:.4f} "
              f"S {f(row['s'])}{ci(row['s_ci'])} G {f(row['g'])}{ci(row['g_ci'])}  "
              f"log G(pers) − log G(plain) {f(d['g']['log_difference'])} [{f(d['g']['low'])}, {f(d['g']['high'])}]")
    print(report["reading"])


if __name__ == "__main__":
    main()
