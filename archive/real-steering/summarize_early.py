"""Compare early and terminal interventions using paired topic bootstraps."""

import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent / "depth32"


def read(file):
    return json.loads(file.read_text())


def summarize(gaps, groups, previous, single16=None, prior_repeated=None):
    topics = np.unique(groups)
    n = len(topics)
    sample = np.random.default_rng(4271).integers(n, size=(10000, n))

    def estimate(values):
        grouped = np.array([values[groups == t].mean() for t in topics])
        boot = grouped[sample].mean(1)
        return dict(mean=float(grouped.mean()), ci95=np.quantile(boot, [0.025, 0.975]).tolist())

    out = {}
    for direction in ("v32", "v4") if single16 is None else ("v32",):
        base = gaps["baseline"]
        minus, plus = gaps[direction + "-1"], gaps[direction + "+1"]
        effects = plus - minus
        controls = []
        for seed in (501, 502, 503, 504):
            key = f"{direction}_random{seed}"
            controls.append(estimate(gaps[key + "+1"] - gaps[key + "-1"]))
        out[direction] = dict(
            mean_gaps=[float(x.mean()) for x in (minus, base, plus)],
            effect=estimate(effects),
            positive_vs_baseline=estimate(plus - base),
            negative_vs_baseline=estimate(minus - base),
            random=controls,
            wins=int((effects > 0).sum()),
            ties=int((effects == 0).sum()),
            monotonic=int(((minus < base) & (base < plus)).sum()),
        )
    old = previous[:, 2] - previous[:, 1]
    new = gaps["v32+1"] - gaps["v32-1"]
    out["original_vector_timing"] = dict(
        terminal=estimate(old),
        early_minus_terminal=estimate(new - old),
        max_baseline_error=float(np.abs(gaps["baseline"] - previous[:, 0]).max()),
    )
    if single16 is not None:
        out["single16"] = estimate(single16)
        out["repeated_minus_single16"] = estimate(new - single16)
    if prior_repeated is not None:
        old_minus, old_plus = prior_repeated
        out["repeated16"] = estimate(old_plus - old_minus)
        out["repeated24_minus_repeated16"] = estimate(new - (old_plus - old_minus))
        out["positive24_minus_positive16"] = estimate(gaps["v32+1"] - old_plus)
        out["negative24_minus_negative16"] = estimate(gaps["v32-1"] - old_minus)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeated", action="store_true")
    parser.add_argument("--until", type=int, choices=(16, 24))
    args = parser.parse_args()
    repeated = args.repeated or args.until is not None
    until = args.until or 16
    dest = ROOT / (f"repeated1-{until}" if repeated else "step4")
    rows = read(dest / "records.json")
    terminal = read(ROOT / "validation.json")
    assert len(rows) == 64
    if repeated:
        out = dict(depth=32, after_steps=list(range(1, until + 1)), vector="v32", strength_per_step=1)
        sweep = {(r["id"], r["order"]): r["gaps"] for r in read(ROOT / "steps1-16" / "records.json")}
        for r in rows:
            assert r["gaps"]["baseline"] == sweep[r["id"], r["order"]]["baseline"]
    else:
        out = read(dest / "extraction.json")
        assert out["after_step"] == 4 and out["depth"] == 32
    for field in ("answers", "choices"):
        old = terminal[field]
        orders = ["answers"] if field == "answers" else ["original", "swapped"]
        data = []
        for order in orders:
            current = sorted([r for r in rows if r["order"] == order], key=lambda r: r["index"])
            assert [r["id"] for r in current] == [r["id"] for r in old]
            keys = list(current[0]["gaps"])
            assert len(keys) == (11 if repeated else 21) and all(list(r["gaps"]) == keys for r in current)
            data.append([[r["gaps"][k] for k in keys] for r in current])
        scores = np.mean(data, axis=0)
        assert np.isfinite(scores).all()
        groups = np.array([r.get("topic", r["id"]) for r in old])
        previous = np.array([r["gap"] for r in old])
        single = None
        if repeated:
            single = np.array(
                [
                    np.mean([sweep[r["id"], o]["s16_v32+1"] - sweep[r["id"], o]["s16_v32-1"] for o in orders])
                    for r in old
                ]
            )
        prior = None
        if until == 24:
            ref = {(r["id"], r["order"]): r["gaps"] for r in read(ROOT / "repeated1-16" / "records.json")}
            assert all(r["gaps"]["baseline"] == ref[r["id"], r["order"]]["baseline"] for r in rows)
            prior = np.array([[np.mean([ref[r["id"], o][k] for o in orders]) for r in old] for k in ("v32-1", "v32+1")])
        out[field] = summarize(dict(zip(keys, scores.T)), groups, previous, single, prior)
        print(field, out[field])
    (dest / "validation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
