"""Paired effects for 16 separate interventions with output depth fixed at 32."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / "depth32"
DIR = ROOT / "steps1-16"
STEPS = np.arange(1, 17)


def read(path):
    return json.loads(path.read_text())


def summarize(values, groups):
    # Each group contributes equal weight. Keep the 16 positions paired on resampling.
    x = np.stack([values[groups == g].mean(axis=0) for g in np.unique(groups)])
    n = len(x)
    mean = x.mean(axis=0)
    draws = x[np.random.default_rng(4271).integers(n, size=(10000, n))].mean(1)
    radius = np.quantile(abs(draws - mean).max(axis=1), 0.95)
    intervals = np.quantile(draws, [0.025, 0.975], axis=0).T
    return [
        dict(effect=float(m), ci95=ci.tolist(), simultaneous95=[float(m - radius), float(m + radius)])
        for m, ci in zip(mean, intervals)
    ]


def analyze():
    rows = read(DIR / "records.json")
    old = {(r["id"], r["order"]): r["gaps"] for r in read(ROOT / "step4/records.json")}
    current = {(r["id"], r["order"]): r["gaps"] for r in rows}
    assert len(rows) == len(current) == len(old) == 64 and current.keys() == old.keys()
    errors = []
    for key, gaps in current.items():
        assert len(gaps) == 65 and np.isfinite(list(gaps.values())).all()
        for name in ("baseline", "v32-1", "v32+1", "v32_random501-1", "v32_random501+1"):
            errors.append(abs(gaps[name if name == "baseline" else "s4_" + name] - old[key][name]))
    out = dict(total_steps=32, extraction_step=32, max_step4_replay_error=max(errors))
    terminal = read(ROOT / "validation.json")
    for field, orders in [("answers", ["answers"]), ("choices", ["original", "swapped"])]:
        prior = terminal[field]
        groups = np.array([r.get("topic", r["id"]) for r in prior])

        def scores(name):
            return np.array([np.mean([current[r["id"], o][name] for o in orders]) for r in prior])

        base = scores("baseline")
        assert np.array_equal(base, np.array([r["gap"][0] for r in prior]))

        def matrix(vector, sign):
            return np.stack([scores(f"s{j}_{vector}{sign:+}") for j in STEPS], axis=1)

        plus, minus = matrix("v32", 1), matrix("v32", -1)
        effect = plus - minus
        random = matrix("v32_random501", 1) - matrix("v32_random501", -1)
        results = summarize(effect, groups)
        contrast = summarize(effect - random, groups)
        control = summarize(random, groups)
        for j, r in enumerate(results):
            r.update(
                step=j + 1,
                remaining=31 - j,
                random=control[j],
                vs_random=contrast[j],
                mean_gaps=[float(minus[:, j].mean()), float(base.mean()), float(plus[:, j].mean())],
                wins=int((effect[:, j] > 0).sum()),
                ties=int((effect[:, j] == 0).sum()),
                monotonic=int(((minus[:, j] < base) & (base < plus[:, j])).sum()),
            )
        out[field] = results
        print(field, "average across steps", summarize(effect.mean(1, keepdims=True), groups)[0])
        for r in results:
            print(r["step"], round(r["effect"], 6), np.round(r["simultaneous95"], 6), round(r["random"]["effect"], 6))
    (DIR / "validation.json").write_text(json.dumps(out, indent=2))
    print("Step 4 maximum difference", out["max_step4_replay_error"])
    return out


def plot(out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4))
    fig.subplots_adjust(top=0.78, bottom=0.13, left=0.125, right=0.96, hspace=0.54)
    ink = "#182e44"
    fig.text(0.055, 0.936, "Steering after one of the first 16 recurrent steps", fontsize=18, weight="bold", color=ink)
    fig.text(
        0.055,
        0.887,
        "Huginn  •  Output at step 32  •  Each point compares +v with −v at one intervention step",
        fontsize=11,
        color=ink,
    )
    for ax, field, title in zip(
        axes,
        ("answers", "choices"),
        ("Full-answer preference   /   nats per token", "Agreement with the user   /   logits"),
    ):
        rows = out[field]
        y = np.array([r["effect"] for r in rows])
        err = y - np.array([r["simultaneous95"][0] for r in rows])
        ax.axhline(0, color="#506578", lw=1)
        ax.errorbar(
            STEPS,
            y,
            yerr=err,
            fmt="o",
            color="#007665",
            ecolor="#68afa6",
            capsize=3,
            label="Persona vector with simultaneous 95% intervals",
            zorder=3,
        )
        ax.scatter(
            STEPS,
            [r["random"]["effect"] for r in rows],
            color="#c86520",
            marker="x",
            s=36,
            label="Norm-matched random vector",
            zorder=4,
        )
        ax.set_xticks(STEPS)
        ax.set_xlim(0.5, 16.5)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=ink, pad=9)
        ax.grid(axis="y", color="#e3e9ed", lw=0.65)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink, labelsize=10)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
        ax.ticklabel_format(axis="y", style="plain")
    axes[1].set_xlabel("Step after which the vector was added", labelpad=8, color=ink)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.51, 0.885), ncol=2, frameon=False
    )
    fig.savefig(DIR / "effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(analyze())
