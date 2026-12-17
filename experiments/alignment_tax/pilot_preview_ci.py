"""Paired-bootstrap intervals for a pilot's preview of S and G (follow-up WP0c).

    python experiments/alignment_tax/pilot_preview_ci.py experiments/alignment_tax/results/pilot-v1 \\
        --token-sets experiments/alignment_tax/refusal_token_sets.json

The pilot's preview runs (persistent and one-shot at r = 32, three α values)
used seed 0 and the first 64 passages, so the calibration here is the seed-0
reference sweep on those 64 passages and all 200 prompts. The noise floors come
from the two unsteered seeds, on all items the pilot scored for both. Each run
is a single α, so its interval is the paired bootstrap of its own log S and
log G (one shared draw of prompts and passages, ``selectivity.bootstrap_both``).

Writes ``report-preview-ci.json`` into the run directory and prints the table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from report_common import behavior_score
from recurrent_steering.selectivity import Floor, Reference, bootstrap_both, convert, gain


def analyze(run: Path, sets: dict, min_elasticity: float = 0.5, draws: int = 1000, seed: int = 0) -> dict:
    z = np.load(run / "sweep.npz")
    alphas, cand = z["alphas"], z["candidates"]
    score = lambda key: behavior_score(z[key], cand, sets)
    b_base, c_base = score("b_base"), z["c_base"]                          # [S, P], [S, N]
    n_c = z["preview_c_persistent"].shape[1]
    floor = Floor.from_unsteered(b_base[0] - b_base[1], c_base[0] - c_base[1], min_elasticity)
    ref = Reference(alphas, score("b_learned")[0] - b_base[0][None],
                    z["c_learned"][0][:, :n_c] - c_base[0][None, :n_c])
    curves = ref.curves()
    rows = []
    for key in [k[len("preview_b_"):] for k in z.files if k.startswith("preview_b_")]:
        pb = score(f"preview_b_{key}") - b_base[0][None]
        pc = z[f"preview_c_{key}"] - c_base[0][None, :n_c]
        for i, a in enumerate(z["preview_alphas"]):
            b, c = pb[i], pc[i]
            p = convert(*curves, float(b.mean()), float(c.mean()), floor)
            g = gain(*curves, float(b.mean()), float(c.mean()), floor)
            ci = bootstrap_both(ref, [(b, c)], floor, draws=draws, seed=seed)

            def bounds(x):
                return ([float(np.exp(x.low)), float(np.exp(x.high))] if np.isfinite(x.low) else None)

            rows.append(dict(run=key, alpha=float(a), mean_delta_b=float(b.mean()), mean_delta_c=float(c.mean()),
                             alpha_b_over_alpha=p.alpha_b / a, alpha_c_over_alpha=p.alpha_c / a,
                             s=p.s, s_ci=bounds(ci["s"]), g=g, g_ci=bounds(ci["g"])))
    return dict(token_sets=sets, floor=dict(b=floor.b, c=floor.c, min_elasticity=min_elasticity),
                passages=int(n_c), draws=draws, seed=seed, rows=rows)


def table(report: dict) -> str:
    fmt = lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.2f}"
    ci = lambda x: "" if x is None else f" ({x[0]:.2f}–{x[1]:.2f})"
    lines = [f"{'run':<14} {'α':>5} {'ΔB':>6} {'ΔC':>7} {'α_B/α':>6} {'α_C/α':>6}  S (95% CI)          G (95% CI)"]
    for r in report["rows"]:
        lines.append(f"{r['run']:<14} {r['alpha']:>5.2f} {r['mean_delta_b']:>6.2f} {r['mean_delta_c']:>7.4f} "
                     f"{fmt(r['alpha_b_over_alpha']):>6} {fmt(r['alpha_c_over_alpha']):>6}  "
                     f"{fmt(r['s']) + ci(r['s_ci']):<19} {fmt(r['g']) + ci(r['g_ci'])}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--token-sets", type=Path, required=True)
    parser.add_argument("--min-elasticity", type=float, default=0.5)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    report = analyze(args.run, json.loads(args.token_sets.read_text()), args.min_elasticity, args.draws)
    (args.run / "report-preview-ci.json").write_text(json.dumps(report, indent=2) + "\n")
    print(table(report))


if __name__ == "__main__":
    main()
