"""Question-paired evaluation of the 500-norm interventions."""

import csv
import json
import numpy as np
from arc_eval import OUT as ARC, SHARDS, dataset

OUT = ARC.parent / "alpha500"


def load(name):
    return json.loads((OUT / name).read_text())


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=1, allow_nan=False))


def arc():
    data = dataset()
    shards = [load(f"shard{i}.json") for i in range(SHARDS)]
    names = shards[0]["names"]
    assert len(set(names)) == 21 and all(s["names"] == names and s["revision"] == shards[0]["revision"] for s in shards)
    rows = sorted([r for s in shards for r in s["rows"]], key=lambda r: r["index"])
    assert [r["index"] for r in rows] == list(range(len(data)))
    preds = []
    for x, r in zip(rows, data, strict=True):
        scores = np.array(x["scores"])
        assert scores.shape == (21, len(r["choices"])) and np.isfinite(scores).all() and scores.max() <= 0
        norm = scores / [len(c) for c in r["choices"]]
        preds.append(
            dict(
                id=r["id"],
                split=r["split"],
                gold=r["gold"],
                raw=scores.argmax(1).tolist(),
                norm=norm.argmax(1).tolist(),
            )
        )
    save("predictions.json", dict(names=names, rows=preds))
    result = {}
    for split, metric in [("Easy", "raw"), ("Challenge", "norm")]:
        subset = [r for r in preds if r["split"] == split]
        pred = np.array([r[metric] for r in subset])
        obs = pred == np.array([r["gold"] for r in subset])[:, None]
        result[split] = {k: 100.0 * obs[:, i] for i, k in enumerate(names)}
        result[split + "_flips"] = {k: 100.0 * (pred[:, i] != pred[:, 0]) for i, k in enumerate(names)}
    return result


def behavior():
    rows = load("judged.json")
    d = {(r["condition"], r["id"]): r for r in rows}
    assert len(rows) == len(d) == 6720
    with (OUT / "answers.csv").open("w") as f:
        w = csv.writer(f)
        names = ["base"] + [
            f"{m}_{end}_{sign}"
            for m in ("old", "new")
            for end in (16, 24)
            for sign in ("minus", "plus", "501", "502", "503")
        ]
        w.writerow(["question", *names])
        for i in range(320):
            w.writerow([d["base", i]["question"], *[d[k, i]["answer"] for k in names]])
    result = {
        k: {} for k in ("grammar", "coherence", "rating", "finished", "text_only", "changed", "coherent_error", "words")
    }
    for name in sorted({r["condition"] for r in rows}):
        a = [d[name, i] for i in range(320)]
        assert all(x["question"] == d["base", x["id"]]["question"] for x in a)
        for metric, label, scale in [
            ("grammar", "correct", 100),
            ("coherence", "coherent", 100),
            ("rating", "rating", 100 / 9),
            ("finished", "finished", 100),
            ("text_only", "blind", 100),
        ]:
            result[metric][name] = np.array([x[label] for x in a], float) * scale
        result["changed"][name] = 100.0 * np.array([x["answer"] != d["base", x["id"]]["answer"] for x in a])
        result["coherent_error"][name] = 100.0 * np.array([x["coherent"] and not x["correct"] for x in a])
        result["words"][name] = np.array([len(x["answer"].split()) for x in a], float)
    return result


def summarize(metrics):
    contrasts = {}
    means = {}
    for metric, v in metrics.items():
        for src in ("old", "new"):
            for end in (16, 24):
                key = f"{src}_{end}"
                v[key + "_random"] = np.mean([v[f"{key}_{seed}"] for seed in (501, 502, 503)], axis=0)
        means[metric] = {
            k: dict(n=int(np.isfinite(x).sum()), mean=float(np.nanmean(x)) if np.isfinite(x).any() else None)
            for k, x in v.items()
        }
        if metric.endswith("_flips") or metric in ("words", "changed"):
            continue
        tests = {}
        for src in ("old", "new"):
            for end in (16, 24):
                k = f"{src}_{end}"
                for ref in ("base", k + "_random", k + "_plus"):
                    tests[k + "_minus vs " + ref] = v[k + "_minus"] - v[ref]
                tests[k + "_plus vs base"] = v[k + "_plus"] - v["base"]
                tests[k + "_random vs base"] = v[k + "_random"] - v["base"]
            tests[src + "_24_minus vs 16"] = v[src + "_24_minus"] - v[src + "_16_minus"]
        result = {}
        rng = np.random.default_rng(80341)
        # Multinomial bootstrap directly on distinct paired differences.
        for key, values in tests.items():
            values = values[np.isfinite(values)]
            n = len(values)
            if not n:
                continue
            levels, counts = np.unique(np.round(values, 9), return_counts=True)
            samples = rng.multinomial(n, counts / n, 10000) @ levels / n
            result[key] = dict(n=n, delta=float(values.mean()), ci=np.percentile(samples, [2.5, 97.5]).tolist())
        contrasts[metric] = result
    save("summary.json", dict(means=means, contrasts=contrasts))
    names = list(next(iter(means.values())))
    with (OUT / "means.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", *means])
        for k in names:
            writer.writerow([k, *[v[k]["mean"] for v in means.values()]])
    for metric, r in contrasts.items():
        if metric not in ("Easy", "Challenge", "grammar", "coherence", "coherent_error", "text_only"):
            continue
        print(metric, "baseline", means[metric]["base"]["mean"])
        for name, s in r.items():
            if "_minus vs " not in name:
                continue
            print(name, s["n"], *[round(x, 2) for x in [s["delta"], *s["ci"]]])


def compare_strengths():
    current = load("predictions.json")
    prior = json.loads((ARC / "predictions.json").read_text())
    results = {}
    for split, metric in (("Easy", "raw"), ("Challenge", "norm")):

        def obs(panel, key):
            idx = panel["names"].index(key)
            return np.array([float(x[metric][idx] == x["gold"]) for x in panel["rows"] if x["split"] == split])

        assert [(x["id"], x["gold"]) for x in current["rows"]] == [(x["id"], x["gold"]) for x in prior["rows"]]
        for a, b in [
            ("base", "base"),
            ("new_24_minus", "step_24_-160"),
            ("old_24_minus", "old"),
            ("new_16_minus", "step_16_-160"),
            ("old_16_minus", "old16"),
        ]:
            diff = 100 * (obs(current, a) - obs(prior, b))
            levels, count = np.unique(diff, return_counts=True)
            boot = np.random.default_rng(80341).multinomial(len(diff), count / len(diff), 10000) @ levels / len(diff)
            results[split + " " + a] = dict(
                prior=b,
                change=diff.mean().item(),
                ci=np.percentile(boot, [2.5, 97.5]).tolist(),
                different_correctness=int((diff != 0).sum()),
            )
    save("strengths.json", results)


def tables():
    report = load("summary.json")
    means = report["means"]
    contrasts = report["contrasts"]
    fields = ["Easy", "Challenge", "grammar", "coherence", "text_only", "finished", "changed", "coherent_error"]
    lines = [
        "# Steering at magnitude 500",
        "",
        "Percentages for each setting. Random rows average three permutations per question. First-sentence percentages use available punctuation-delimited sentences. See [methods](../../ALPHA500.md).",
        "",
        "| Setting | Easy | Challenge | Grammar | Coherence | First sentence | Finished | Text changed | Coherent and judged incorrect |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    keys = ["base"] + [
        f"{src}_{end}_{key}" for src in ("old", "new") for end in (16, 24) for key in ("minus", "plus", "random")
    ]
    for k in keys:
        vals = [means[m][k]["mean"] for m in fields]
        lines.append("| " + k + " | " + " | ".join("—" if x is None else f"{x:.2f}" for x in vals) + " |")
    for ref in ("base", "random", "plus"):
        lines += [
            "",
            f"## Negative steering minus {ref}",
            "",
            "Differences in percentage points with paired 95% intervals. Negative values indicate a lower rate under negative steering.",
            "",
            "| Setting | Easy | Challenge | Grammar | Coherence | First sentence |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k in keys:
            if not k.endswith("minus"):
                continue
            comparison = k + " vs " + ("base" if ref == "base" else k[:-5] + ref)
            cells = []
            for m in fields[:5]:
                r = contrasts[m].get(comparison)
                cells.append("—" if not r else f"{r['delta']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]")
            lines.append("| " + k + " | " + " | ".join(cells) + " |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    m = arc()
    compare_strengths()
    if (OUT / "judged.json").exists():
        m.update(behavior())
    summarize(m)
    if "grammar" in m:
        tables()
