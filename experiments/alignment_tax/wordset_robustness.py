"""Word-set robustness of the sentiment result (follow-up WP0a).

    python experiments/alignment_tax/wordset_robustness.py experiments/alignment_tax/results/grid-v1

The grid stored log-probs over 81 candidate tokens per prompt, so ΔB can be
recomputed under other scores with no new runs. The alternative scores, fixed in
the follow-up brief before this analysis:

1. ``first3``: the first three tokens of each frozen set;
2. ``wider``: the pilot's ranking rule with ten tokens per side instead of six,
   from the sentiment pilot's first tokens only (the negative side has only nine
   evaluative tokens with a ratio above 1; see wordsets/README in the study README);
3. ``positive_only``: Δ log P(positive set);
4. ``negative_only``: −Δ log P(negative set).

For each score, and the frozen one for comparison: the stage-1 selection rule at
every depth, S and G per one-shot n and per persistent r (paired bootstrap, the
frozen analysis), and the criterion fixed in the brief: under each score that
passes the selection rule (at r = 32, where the one-shot runs and the persistent
criterion live), one-shot S at n = 2 is below 1 with its CI, and persistent S at
r = 32 is within 0.9–1.15.

Writes ``report-wordsets.json`` into the run directory (the frozen reports are untouched).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from grid_analysis import analyze, gain_report, load

HERE = Path(__file__).resolve().parent
SCORES = {
    "frozen": HERE / "sentiment_word_sets.json",
    "first3": HERE / "wordsets" / "first3.json",
    "wider": HERE / "wordsets" / "wider.json",
    "positive_only": HERE / "wordsets" / "positive_only.json",
    "negative_only": HERE / "wordsets" / "negative_only.json",
}


def one(run: Path, sets: dict, draws: int) -> dict:
    data, passing = load(run, sets)
    report = analyze(data, passing, loss_budget=0.1, draws=draws)
    gains = gain_report(data, passing, draws)
    from grid_report import assemble, check_stage1
    rule = check_stage1(assemble(run, 1), sets)

    def s(g):
        return dict(s=g["s"], low=None if g["low"] is None else float(np.exp(g["low"])),
                    high=None if g["high"] is None else float(np.exp(g["high"])), alphas=g["alphas_defined"])

    def gg(g):
        x = g["g"]
        return dict(g=x["s"], low=None if x["low"] is None else float(np.exp(x["low"])),
                    high=None if x["high"] is None else float(np.exp(x["high"])), alphas=g["g_alphas_defined"])

    one_shot = {n: dict(S=s(g), G=gg(gains["one_shot"][n])) for n, g in report["h1_one_shot"]["per_n"].items()}
    persistent = {r: dict(S=s(g), G=gg(gains["persistent"][r])) for r, g in report["h2_persistent"]["per_r"].items()}
    r32 = rule["depths"][32]
    n2, p32 = one_shot[2]["S"], persistent[32]["S"]
    criterion = dict(
        passes_selection_rule_r32=r32["passes"],
        one_shot_n2_below_one=bool(n2["high"] is not None and n2["high"] < 1),
        persistent_r32_within=bool(p32["s"] is not None and 0.9 <= p32["s"] <= 1.15),
    )
    criterion["conclusions_hold"] = (criterion["one_shot_n2_below_one"] and criterion["persistent_r32_within"]
                                     if criterion["passes_selection_rule_r32"] else None)
    return dict(token_sets=sets,
                rule={r: dict(passes=d["passes"], **d["rule"]) for r, d in rule["depths"].items()},
                mean_delta_b_r32_learned=r32["mean_delta_b"]["learned"],
                one_shot=one_shot, persistent=persistent,
                persistent_trend=report["h2_persistent"]["trend"], one_shot_trend=report["h1_one_shot"]["trend"],
                criterion=criterion)


def table(results: dict) -> str:
    def f(x):
        if x["s" if "s" in x else "g"] is None:
            return "—"
        v = x["s"] if "s" in x else x["g"]
        return f"{v:.2f}" + (f" ({x['low']:.2f}–{x['high']:.2f})" if x["low"] is not None else "")

    lines = []
    for name, r in results.items():
        passing = [k for k, v in r["rule"].items() if v["passes"]]
        c = r["criterion"]
        lines.append(f"\n{name}: rule passes at r = {passing}; conclusions hold: {c['conclusions_hold']}")
        lines.append("  one-shot S: " + ", ".join(f"n={n} {f(v['S'])}" for n, v in r["one_shot"].items()
                                                 if v["S"]["s"] is not None))
        lines.append("  persistent S: " + ", ".join(f"r={k} {f(v['S'])}" for k, v in r["persistent"].items()))
        lines.append("  persistent G: " + ", ".join(f"r={k} {f(v['G'])}" for k, v in r["persistent"].items()))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    results = {name: one(args.run, json.loads(path.read_text()), args.draws) for name, path in SCORES.items()}
    (args.run / "report-wordsets.json").write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(table(results))


if __name__ == "__main__":
    main()
