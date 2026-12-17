"""Analyze the new seed separately. Resample topics, keeping matched controls together."""

from collections import Counter
import json
import numpy as np
from powered import first_sentence
from summarize_powered import OUT, load


def summarize(rows, second, blind):
    d = {(x["condition"], x["id"]): x for x in rows}
    assert len(rows) == len(d) == 320 * (11 if second else 19)
    result = {}
    for k, label in [("step_24_-160", "new"), ("old", "old")]:
        refs = {"baseline": ["base"]}
        if second:
            refs.update(control=[f"{label}_{i}" for i in (501, 502, 503)], positive=[label + "_plus"])
        elif label == "old":
            refs.update(control=["old_perm"])
        for key, comp in refs.items():
            for metric in ("correct", "rating", "coherent", "finished", "first", "text_only"):
                if metric == "first" and not second:
                    continue
                if metric == "text_only" and not blind:
                    continue

                def value(r):
                    if metric == "text_only":
                        return blind.get(first_sentence(r["answer"]))
                    if metric == "first":
                        return r["first"]["correct"] if r["first"] else None
                    return r[metric]

                pairs = [[value(d[name, i]) for name in [k] + comp] for i in range(320)]
                data = np.array([p for p in pairs if None not in p], float) * (100 / 9 if metric == "rating" else 100)
                x = data[:, 0] - data[:, 1:].mean(1)
                idx = np.random.default_rng(5217).integers(len(x), size=(10000, len(x)))
                stats = dict(
                    n=len(x),
                    steered=data[:, 0].mean().item(),
                    reference=data[:, 1:].mean().item(),
                    change=x.mean().item(),
                    ci=np.percentile(x[idx].mean(1), [2.5, 97.5]).tolist(),
                )
                result[f"{label}:{key}:{metric}"] = stats
                if metric in ("text_only", "correct", "coherent"):
                    print(
                        label,
                        key,
                        metric,
                        len(x),
                        *[round(v, 2) for v in [stats["steered"], stats["reference"], stats["change"], *stats["ci"]]],
                    )
    return result


if __name__ == "__main__":
    blind = load("text_only.json") if (OUT / "text_only.json").exists() else {}
    if blind:
        print(Counter((x["label"], blind[x["text"]]) for x in load("audit.json")))
        cal = load("calibration.json")
        for r in (cal[::8], [x for i, x in enumerate(cal) if i % 8 in (1, 3, 5)], cal[7::8]):
            print(len(r), np.mean([blind[x["answer"]] for x in r]))
    for second, path in [(False, "judged.json"), (True, "repeat_judged.json")]:
        if (OUT / path).exists():
            result = summarize(load(path), second, blind)
            (OUT / ("repeat_summary.json" if second else "contrasts.json")).write_text(json.dumps(result, indent=2))
