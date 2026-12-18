"""The two figures in the paper's main text, from the saved analysis reports.

    python experiments/paper_figures.py

* fig_scaling: final-only steering at r = 32 (grid-v1 stage 1). ΔB grows about
  linearly with α and ΔC about quadratically; the dashed guides match the data at
  α ≈ 0.234, and the fitted log-log exponents are printed on each panel.
* fig_selectivity: mean S with 95% paired-bootstrap intervals. One-shot steering
  at r = 32 against the free iterations n (grid-v1 stage 2), and persistent
  steering against depth with the final addition (grid-v1) and without it
  (window-v1, "open persistent"), at the depths that pass the stage-1 rule.

Needs grid_report.py, grid_analysis.py and window_analysis.py to have run. Writes
PNG and PDF versions into results/paper/.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = RESULTS / "paper"

INK, MUTED, GUIDE, GRIDLINE = "#1b2d38", "#344855", "#647482", "#dfe6e9"
BLUE, RUST, TEAL = "#116695", "#9c430e", "#1b6b5f"


def style(ax):
    ax.tick_params(length=0, pad=4, labelsize=9, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRIDLINE, lw=0.65)


def title(ax, text):
    ax.set_title(text, loc="left", pad=11, weight="bold", color=INK, fontsize=11)


def save(fig, name):
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.png", dpi=320)
    fig.savefig(OUTPUT / f"{name}.pdf", metadata={"CreationDate": None})   # no timestamp: same bytes every run
    plt.close(fig)


def scaling():
    data = json.loads((RESULTS / "grid-v1" / "report-stage1.json").read_text())
    # A decade of reference strengths, below the saturation region.
    grid = np.asarray(data["alphas"])
    region = (grid >= 0.05) & (grid <= 0.51)
    alpha = grid[region]
    depth = data["depths"]["32"]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.95))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.27, top=0.81, wspace=0.36)
    panels = [
        ("b", "A   Sentiment shift", "ΔB (nats)", BLUE, "Linear", 1, 5),
        ("c", "B   Extra prediction loss", "ΔC (nats/token)", RUST, "Quadratic", 2, 0.30),
    ]
    for ax, (key, text, label, color, name, power, top) in zip(axes, panels):
        y = np.asarray(depth[f"mean_delta_{key}"]["learned"])[region]
        # A descriptive power-law fit, independent of the idealized guide.
        slope, _ = np.polyfit(np.log(alpha), np.log(y), 1)
        print(f"Δ{key.upper()}: {len(alpha)} points, α = {alpha[0]}–{alpha[-1]}, fitted exponent {slope:.4f}")
        anchor = np.argmin(abs(alpha - 0.234))
        x = np.linspace(0, alpha[-1], 200)
        ax.plot(x, y[anchor] * (x / alpha[anchor]) ** power, color=GUIDE, dashes=(4, 2), lw=1.5,
                label=f"{name} guide")
        ax.scatter(alpha, y, color=color, edgecolors="white", linewidth=0.8, s=38, zorder=3, label="Measured means")
        ax.set(xlim=(0, 0.53), ylim=(-top * 0.035, top), xticks=np.arange(6) / 10,
               yticks=np.linspace(0, top, 6 if key == "b" else 4))
        title(ax, text)
        ax.set_xlabel("Final-only strength, α", fontsize=10, labelpad=5)
        ax.set_ylabel(label, fontsize=10, labelpad=5)
        style(ax)
        ax.legend(loc="upper left", frameon=False, fontsize=8.8, borderaxespad=0.1)
        ax.text(0.03, 0.65 if key == "b" else 0.56, f"Fitted exponent ≈ {slope:.2f}", transform=ax.transAxes,
                color=color, fontsize=9, weight="bold")
    fig.text(0.5, 0.025, "Huginn at 32 iterations   •   Dashed guides match the measured values at α ≈ 0.234",
             ha="center", fontsize=8.8, color=MUTED)
    save(fig, "fig_scaling")


def mean_s(group: dict):
    """S and its interval from a group's mean log S."""
    return np.exp(group["mean_log_s"]), np.exp(group["low"]), np.exp(group["high"])


def series(ax, x, groups, color, marker, label):
    s, lo, hi = np.array([mean_s(g) for g in groups]).T
    ax.errorbar(x, s, yerr=[s - lo, hi - s], color=color, marker=marker, ms=7, mec="white", mew=1, lw=2,
                capsize=4, capthick=1.2, elinewidth=1.2, label=label, zorder=3)
    return s


def selectivity():
    stage2 = json.loads((RESULTS / "grid-v1" / "report-stage2.json").read_text())
    window = json.loads((RESULTS / "window-v1" / "report.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.24, top=0.84, wspace=0.12)

    # A: one-shot, every n with a defined mean S
    ax = axes[0]
    per_n = {int(n): g for n, g in stage2["h1_one_shot"]["per_n"].items() if g.get("s") is not None}
    ns = sorted(per_n)
    s = series(ax, range(len(ns)), [per_n[n] for n in ns], BLUE, "o", None)
    partial = [n for n in ns if len(per_n[n]["alphas_defined"]) == 1]
    for i, n in enumerate(ns):
        below = i == 0
        ax.annotate(f"{s[i]:.2f}" + ("*" if n in partial else ""), (i, s[i]), xytext=(0, -16 if below else 12),
                    textcoords="offset points", ha="center", va="center", color=BLUE, fontsize=9.5, weight="bold")
    ax.set_xticks(range(len(ns)), ns)
    ax.set_xlabel("Iterations after steering ($n$)", fontsize=10)
    ax.set_ylabel("Selectivity ($S$)", fontsize=10)
    title(ax, "A   One-shot steering ($r = 32$)")

    # B: persistent with and without the final addition, at the depths passing the stage-1 rule
    ax = axes[1]
    with_final = stage2["h2_persistent"]["per_r"]
    without = window["open_persistent"]["per_r"]
    depths = sorted(int(r) for r, g in with_final.items() if g["passes"]["frozen"])
    x = range(len(depths))
    s1 = series(ax, x, [with_final[str(r)] for r in depths], RUST, "o", "With final addition")
    s2 = series(ax, x, [without[str(r)]["s"] for r in depths], TEAL, "s", "Without final addition")
    for i in x:
        ax.annotate(f"{s1[i]:.2f}", (i, s1[i]), xytext=(0, 14), textcoords="offset points", ha="center",
                    va="center", color=RUST, fontsize=9.5, weight="bold")
        ax.annotate(f"{s2[i]:.2f}", (i, s2[i]), xytext=(0, -15), textcoords="offset points", ha="center",
                    va="center", color=TEAL, fontsize=9.5, weight="bold")
    ax.set_xticks(x, depths)
    ax.set_xlabel("Total iterations ($r$)", fontsize=10)
    ax.legend(loc="lower center", frameon=False, fontsize=9, bbox_to_anchor=(0.45, 0.0))
    title(ax, "B   Persistent steering")

    for ax in axes:
        ax.axhline(1, color=GUIDE, dashes=(4, 2), lw=1.3, zorder=1)
        ax.set_ylim(-0.02, 1.25)
        ax.set_yticks(np.arange(5) / 4)
        ax.set_xlim(-0.35, ax.get_xlim()[1] + 0.05)
        style(ax)
    note = "Dashed line = final-only steering   •   Bars = 95% paired bootstrap CIs"
    if partial:
        alphas = sorted({a for n in partial for a in per_n[n]["alphas_defined"]})
        note += "   •   *Only α = " + ", ".join(f"{a:g}" for a in alphas) + " yielded a valid S"
    fig.text(0.5, 0.03, note, ha="center", fontsize=8.5, color=MUTED)
    save(fig, "fig_selectivity")


if __name__ == "__main__":
    scaling()
    selectivity()
