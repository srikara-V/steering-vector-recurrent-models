"""Readouts of the follow-up WP3a state diagnostics (diagnostics.py).

    modal volume get huginn-alignment-tax results/diag-v1 experiments/alignment_tax/results/
    python experiments/alignment_tax/diagnostics_report.py experiments/alignment_tax/results/diag-v1

1. Where steering and damage live: the along-v̂ part and the orthogonal part of δ
   (÷ the state norm and ÷ α) against the free iterations n, learned and random
   (for the random direction, also the split along its own row 32).
2. Why damage adds less than linearly: persistent δ against Σ_n δ(one-shot n)
   (cosine, norm ratio, along-v̂ and orthogonal parts), and the mean cosine between
   the orthogonal parts of kicks at different n.
3. Context dependence: mean along-v̂ shift at the last token of the behavior prompts
   ÷ mean along-v̂ shift on the passages (mean over positions), with a bootstrap CI
   (prompts and passages resampled). Exactly 1 for the reference.

Writes ``report.json`` and ``fig_diagnostics.png`` into the run directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from report_common import BLUE, GRID, INK_2, ORANGE, RAMP

STATS = ["norm", "along_v", "orth_v", "along_r", "orth_r"]
SUM_STATS = ["cos_sum", "norm_ratio_sum", "along_sum", "orth_sum", "along_persistent", "orth_persistent", "orth_rss"]


def assemble(run: Path) -> dict:
    record = json.loads((run / "config.json").read_text())
    passages = sorted(run.glob("passages-*.npz"), key=lambda p: int(p.stem.split("-")[1]))
    if not passages or not (run / "prompts.npz").exists():
        raise FileNotFoundError(f"Missing parts in {run}")
    pz = [np.load(p) for p in passages]
    out = dict(config=record["config"], conditions=record["conditions"], prompts=dict(np.load(run / "prompts.npz")))
    per_item = {"rows_mean": 1, "rows_last": 1, "kicks_mean": 1, "kicks_last": 1, "sum_per_item": 0}
    out["passages"] = {k: (np.concatenate([z[k] for z in pz], axis=per_item[k]) if k in per_item
                           else sum(z[k] for z in pz))          # sums and counts add over parts
                       for k in pz[0].files}
    return out


def _label(c: dict) -> str:
    return {"reference": f"reference {c['vector']} α={c['alpha']:g}",
            "one_shot": f"one-shot {c['vector']} α={c['alpha']:g} n={c['n']}",
            "persistent": f"persistent {c['vector']} α={c['alpha']:g}"}[c["mode"]]


def where(d: dict) -> dict:
    """Readout 1: mean over items of each statistic, per condition and item kind, and the kick curves."""
    rows = {}
    for i, c in enumerate(d["conditions"]):
        rows[_label(c)] = dict(condition=c, **{
            kind: {s: float(d[kind]["rows_mean"][i, :, j].mean()) for j, s in enumerate(STATS)}
            for kind in ("prompts", "passages")})
    kicks = {kind: {s: d[kind]["kicks_mean"][:, :, j].mean(1).tolist() for j, s in enumerate(STATS)}
             for kind in ("prompts", "passages")}
    return dict(per_condition=rows, kicks_alpha=d["config"]["sum_alpha"], kicks_by_n=kicks)


def adds(d: dict) -> dict:
    """Readout 2."""
    out = {}
    for kind in ("prompts", "passages"):
        x = d[kind]
        out[kind] = {s: float(x["sum_per_item"][:, j].mean()) for j, s in enumerate(SUM_STATS)}
        cos = x["sum_cos_matrix"] / float(x["sum_count"])
        n = cos.shape[0]
        off = ~np.eye(n, dtype=bool)
        out[kind]["mean_offdiagonal_cosine"] = float(cos[off].mean())
        out[kind]["cosine_by_gap"] = {g: float(np.mean([cos[i, i + g] for i in range(n - g)]))
                                      for g in (1, 2, 3, 4, 8, 16) if g < n}
        # among the kicks that still leave something: n = 0 … 8
        m = min(9, n)
        out[kind]["mean_offdiagonal_cosine_n0_8"] = float(cos[:m, :m][~np.eye(m, dtype=bool)].mean())
        out[kind]["cosine_matrix"] = cos.round(4).tolist()
    return out


def context(d: dict, draws: int = 2000, seed: int = 0) -> dict:
    """Readout 3: along-v̂ at the prompts' last token ÷ along-v̂ on passages, with a bootstrap CI."""
    j = STATS.index("along_v")
    prompts, passages = d["prompts"]["rows_last"][:, :, j], d["passages"]["rows_mean"][:, :, j]   # [C, items]
    rng = np.random.default_rng(seed)
    idx = [(rng.integers(0, prompts.shape[1], prompts.shape[1]), rng.integers(0, passages.shape[1], passages.shape[1]))
           for _ in range(draws)]
    out = {}
    for i, c in enumerate(d["conditions"]):
        est = prompts[i].mean() / passages[i].mean()
        boot = np.array([prompts[i, a].mean() / passages[i, b].mean() for a, b in idx])
        low, high = np.percentile(boot, [2.5, 97.5])
        mp, mq = d["prompts"]["rows_sum_delta_last"][i], d["passages"]["rows_sum_delta"][i]
        cos = float(mp @ mq / (np.linalg.norm(mp) * np.linalg.norm(mq)))
        out[_label(c)] = dict(condition=c, ratio=float(est), low=float(low), high=float(high),
                              along_prompts_last=float(prompts[i].mean()), along_passages=float(passages[i].mean()),
                              cos_mean_delta_prompts_last_vs_passages=cos)
    return out


def figure(run: Path, report: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    k = report["where"]["kicks_by_n"]["passages"]
    a = report["where"]["kicks_alpha"]
    n = np.arange(len(k["along_v"]))
    ax.plot(n, np.abs(k["along_v"]) / a, color=BLUE, lw=2, label="along v̂ (steering)")
    ax.plot(n, np.array(k["orth_v"]) / a, color=ORANGE, lw=2, label="orthogonal to v̂")
    for label, row in report["where"]["per_condition"].items():
        c = row["condition"]
        if c["mode"] == "one_shot" and c["vector"] == "random" and c["alpha"] == a:
            ax.scatter([c["n"]], [row["passages"]["orth_r"] / a], color=INK_2, s=12, zorder=3)
    ax.scatter([], [], color=INK_2, s=12, label="random direction, orthogonal to its own")
    ax.set_yscale("log")
    ax.set(xlabel="Free iterations after the kick, n", ylabel="|part| ÷ (α · state norm)",
           title=f"Where a kick lives (passages, α = {a:g})")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    from matplotlib.colors import LinearSegmentedColormap
    cos = np.array(report["adds"]["passages"]["cosine_matrix"])
    im = ax.imshow(cos, cmap=LinearSegmentedColormap.from_list("ramp", RAMP), vmin=0, vmax=1, origin="lower")
    ax.grid(False)
    ax.set(xlabel="n", ylabel="n", title="Cosine between kicks' orthogonal parts")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[2]
    rows = [(lab, v) for lab, v in report["context"].items() if v["condition"]["vector"] == "learned"
            and (v["condition"]["mode"] != "one_shot" or v["condition"]["n"] <= 4)]
    y = np.arange(len(rows))
    for yi, (lab, v) in zip(y, rows):
        ax.errorbar([v["ratio"]], [yi], xerr=[[v["ratio"] - v["low"]], [v["high"] - v["ratio"]]], color=BLUE,
                    marker="o", ms=4, capsize=2)
    ax.axvline(1, color=INK_2, lw=1, ls="--")
    ax.set_yticks(y, [lab for lab, _ in rows], fontsize=7)
    ax.set(xlabel="along-v̂ shift: prompts' last token ÷ passages", title="Context dependence")
    fig.tight_layout()
    fig.savefig(run / "fig_diagnostics.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    d = assemble(args.run)
    report = dict(where=where(d), adds=adds(d), context=context(d, args.draws))
    (args.run / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    figure(args.run, report)
    f = lambda x: f"{x:+.3f}"
    print("Readout 1 (passages; ÷ state norm):")
    for lab, row in report["where"]["per_condition"].items():
        p = row["passages"]
        print(f"  {lab:<34} norm {p['norm']:.3f} along_v {f(p['along_v'])} orth_v {p['orth_v']:.3f} "
              f"along_r {f(p['along_r'])} orth_r {p['orth_r']:.3f}")
    print("Readout 2:", json.dumps({k: {s: round(v, 3) if isinstance(v, float) else v for s, v in x.items()
                                        if s != "cosine_matrix"} for k, x in report["adds"].items()}, indent=1))
    print("Readout 3 (ratio, 95% CI):")
    for lab, v in report["context"].items():
        print(f"  {lab:<34} {v['ratio']:.3f} ({v['low']:.3f}–{v['high']:.3f})  cos(mean δ) {v['cos_mean_delta_prompts_last_vs_passages']:.3f}")


if __name__ == "__main__":
    main()
