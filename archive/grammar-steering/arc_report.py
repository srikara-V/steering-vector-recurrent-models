"""Compare the same questions under steering, baseline and coordinate permutations."""

import json
import csv
import numpy as np
from arc_eval import OUT, SHARDS, dataset


def report():
    data = dataset()
    shards = [json.loads((OUT / f"shard{i}.json").read_text()) for i in range(SHARDS)]
    names = shards[0]["names"]
    assert len(set(names)) == 35 and names[0] == "base"
    assert all(
        s["names"] == names and s["revision"] == shards[0]["revision"] and s["shard"] == i for i, s in enumerate(shards)
    )
    items = sorted([x for s in shards for x in s["rows"]], key=lambda x: x["index"])
    assert [x["index"] for x in items] == list(range(len(data)))
    if (OUT / "audit.json").exists():
        audit = json.loads((OUT / "audit.json").read_text())
        assert audit["revision"] == shards[0]["revision"] and audit["names"] == names
        checks = []
        for sample in audit["rows"]:
            i = sample["index"]
            lengths = np.array([len(c) for c in data[i]["choices"]])
            scale = lengths if data[i]["split"] == "Challenge" else np.ones_like(lengths)
            for key, values in sample["scores"].items():
                direct = np.array(values)
                cached = np.array(items[i]["scores"][names.index(key)])
                checks.append(
                    dict(
                        index=i,
                        condition=key,
                        agreement=bool(np.argmax(direct / scale) == np.argmax(cached / scale)),
                        mean_abs_nats=float(np.abs(cached - direct).mean()),
                    )
                )
        print("Audit", len(checks), sum(c["agreement"] for c in checks), np.mean([c["mean_abs_nats"] for c in checks]))
        (OUT / "audit_checks.json").write_text(json.dumps(checks, indent=2))
    rows = []
    for r, x in zip(data, items, strict=True):
        scores = np.array(x["scores"])
        assert scores.shape == (len(names), len(r["choices"])) and np.isfinite(scores).all() and scores.max() <= 0
        raw = scores.argmax(1)
        norm = (scores / np.array([len(c) for c in r["choices"]])).argmax(1)
        rows.append(dict(split=r["split"], id=r["id"], gold=r["gold"], raw=raw.tolist(), norm=norm.tolist()))
    (OUT / "predictions.json").write_text(json.dumps(dict(names=names, rows=rows)))
    metrics = {}
    comparisons = []
    for split, primary in [("Easy", "raw"), ("Challenge", "norm")]:
        tests = [r for r in rows if r["split"] == split]
        y = np.array([r["gold"] for r in tests])
        pred = np.array([r[primary] for r in tests])
        n = len(tests)
        acc = {k: (pred[:, j] == y).astype(float) for j, k in enumerate(names)}
        # Aggregate controls per question before any inference.
        for end in (16, 24):
            for label in ("old", "new", "mid"):
                controls = []
                for seed in (501, 502, 503):
                    k = f"{label}_{end}_{seed}"
                    if label == "mid":
                        k = f"perm{seed}_{end}_-80"
                    if k == "old_24_501":
                        k = "old_perm"
                    controls.append(acc[k])
                acc[f"{label}_random{end}"] = np.mean(controls, axis=0)
        keys = list(acc)
        matrix = np.stack(list(acc.values()), 1)
        rng = np.random.default_rng(80341)
        draws = np.vstack([rng.multinomial(n, np.full(n, 1 / n), size=500) @ matrix * (100 / n) for _ in range(20)])

        def diff(k, ref):
            point = float(100 * (acc[k] - acc[ref]).mean())
            ci = np.percentile(draws[:, keys.index(k)] - draws[:, keys.index(ref)], [2.5, 97.5]).tolist()
            return [point, *ci]

        info = {}
        for j, k in enumerate(keys):
            info[k] = dict(accuracy=float(100 * acc[k].mean()), delta=diff(k, "base"))
            if k in names:
                info[k].update(
                    correct=int(acc[k].sum()),
                    lost=int((acc[k] < acc["base"]).sum()),
                    gained=int((acc[k] > acc["base"]).sum()),
                    flips=int((pred[:, j] != pred[:, 0]).sum()),
                    **{m: float(100 * (np.array([r[m][j] for r in tests]) == y).mean()) for m in ("raw", "norm")},
                )
        for label, short, long in [
            ("old", "old16", "old"),
            ("new", "step_16_-160", "step_24_-160"),
            ("mid", "step_16_-80", "step_24_-80"),
        ]:
            for end, k in [(16, short), (24, long)]:
                ref = f"{label}_random{end}"
                info[k].update(control=ref, vs_control=diff(k, ref))
                if end == 24:
                    info[k]["vs_16"] = diff(k, short)
                comparisons.append(
                    dict(
                        split=split,
                        condition=k,
                        window=end,
                        accuracy=info[k]["accuracy"],
                        control_accuracy=info[ref]["accuracy"],
                        **{
                            f"{m}_{stat}": v
                            for m in ["delta", "vs_control"]
                            for stat, v in zip(["pp", "low", "high"], info[k][m])
                        },
                    )
                )
        metrics[split] = dict(n=n, metric=primary, results=info)
    (OUT / "summary.json").write_text(json.dumps(metrics, indent=2))
    with (OUT / "comparisons.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        w.writeheader()
        w.writerows(comparisons)

    def fmt(values):
        return f"{values[0]:+.2f} [{values[1]:+.2f}, {values[2]:+.2f}]"

    lines = [
        "# ARC accuracy at 32 recurrent steps",
        "",
        "Changes are percentage points versus baseline, with paired 95% intervals. Random rows average three permutations. See [protocol and interpretation](../../ARC.md).",
        "",
        "| Condition | Easy % | Easy change | Challenge % | Challenge change |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in keys:
        a, b = [s["results"][k] for s in metrics.values()]
        lines.append(f"| {k} | {a['accuracy']:.2f} | {fmt(a['delta'])} | {b['accuracy']:.2f} | {fmt(b['delta'])} |")
    behavior = json.loads((OUT.parent / "powered" / "summary.json").read_text())["results"]
    second = json.loads((OUT.parent / "powered" / "repeat_summary.json").read_text())
    lines.extend(
        [
            "",
            "## Changes relative to baseline across tasks",
            "",
            "Grammar is the share of answers judged grammatical in the earlier free-generation panels. All changes are percentage points. A dash means the setting was absent from that panel.",
            "",
            "| Condition | Grammar seed 1 | Grammar seed 2 | Easy | Challenge |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k in (
        "step_16_-20",
        "step_24_-20",
        "step_16_-80",
        "step_24_-80",
        "shared_16_-80",
        "shared_24_-80",
        "step_16_-160",
        "step_24_-160",
        "old",
    ):
        first = behavior[k]["baseline"]["correct"]["mean"]
        tag = {"old": "old", "step_24_-160": "new"}.get(k)
        repeat = f"{second[tag + ':baseline:correct']['change']:+.2f}" if tag else "—"
        a, b = [s["results"][k]["delta"][0] for s in metrics.values()]
        lines.append(f"| {k} | {first:+.2f} | {repeat} | {a:+.2f} | {b:+.2f} |")
    lines.extend(
        [
            "",
            "## Direct contrasts",
            "",
            "Accuracy changes in percentage points. The control comparison subtracts the mean accuracy of the three shuffled directions. The window comparison subtracts 1–16 accuracy from 1–24 accuracy.",
            "",
            "| Condition | Easy vs control | Challenge vs control | Easy vs 1–16 | Challenge vs 1–16 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k in ("old16", "old", "step_16_-80", "step_24_-80", "step_16_-160", "step_24_-160"):
        a, b = [s["results"][k] for s in metrics.values()]
        cells = [fmt(r[m]) if m in r else "—" for m in ("vs_control", "vs_16") for r in (a, b)]
        lines.append("| " + k + " | " + " | ".join(cells) + " |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:7]))
    for c in comparisons:
        print(c["split"], c["condition"], *[round(float(v), 2) for v in list(c.values())[3:]])


if __name__ == "__main__":
    report()
