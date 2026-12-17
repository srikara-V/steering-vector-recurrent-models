"""Paired comparisons over independent topics, including negative controls."""

from pathlib import Path
import json
import numpy as np
from safetensors.numpy import load_file

OUT = Path(__file__).resolve().parent / "runs" / "powered"


def load(name):
    return json.loads((OUT / name).read_text())


def summarize():
    vec = load_file(OUT / "authored.safetensors")
    assert vec["step"].shape == (24, 5280)
    np.testing.assert_allclose(vec["shared"], vec["step"].mean(0), atol=1e-6)
    assert np.all(np.isfinite(vec["step"]))
    rows = load("judged.json")
    n = 320
    d = {(r["condition"], r["id"]): r for r in rows}
    names = list(dict.fromkeys(r["condition"] for r in rows))
    assert len(names) == 19 and len(d) == len(rows) == 19 * n
    idx = np.random.default_rng(5217).integers(n, size=(10000, n))

    def measure(name):
        r = [d[name, i] for i in range(n)]
        return dict(
            correct=np.array([x["correct"] for x in r]) * 100.0,
            rating=np.array([x["rating"] for x in r]) * 100 / 9,
            coherent=np.array([x["coherent"] for x in r]) * 100.0,
            finished=np.array([x["finished"] for x in r]) * 100.0,
            words=np.array([len(x["answer"].split()) for x in r], float),
            changed=np.array([x["tokens"] != d["base", x["id"]]["tokens"] for x in r]) * 100.0,
        )

    a = {k: measure(k) for k in names}
    for end in (16, 24):
        a[f"random{end}"] = {
            m: np.mean([a[f"perm{s}_{end}_-80"][m] for s in (501, 502, 503)], axis=0) for m in a["base"]
        }

    def effect(x):
        return dict(
            mean=x.mean().item(),
            ci=np.percentile(x[idx].mean(1), [2.5, 97.5]).tolist(),
            mde80=2.802 * x.std(ddof=1).item() / np.sqrt(n),
            lower=int((x < 0).sum()),
            higher=int((x > 0).sum()),
        )

    def compare(k, ref):
        return {m: effect(a[k][m] - a[ref][m]) for m in ("correct", "rating", "coherent", "finished")}

    result = {}
    for k, v in a.items():
        entry = dict(means={m: x.mean().item() for m, x in v.items()}, baseline=compare(k, "base"))
        if k == "old":
            entry["control"] = compare(k, "old_perm")
        if k.startswith("step_") and k.endswith("_-80"):
            end = k.split("_")[1]
            entry["control"] = compare(k, "random" + end)
            entry["positive_minus_negative"] = compare(f"step_{end}_80", k)
            entry["shared"] = compare(k, f"shared_{end}_-80")
        result[k] = entry
    cal = load("calibration.json")
    calibration = {
        k: {m: np.mean([x[m] for x in r]).item() for m in ("correct", "rating", "coherent")}
        for k, r in [
            ("good", cal[::8]),
            ("single", [x for i, x in enumerate(cal) if i % 8 in (1, 3, 5)]),
            ("triple", cal[7::8]),
        ]
    }
    (OUT / "summary.json").write_text(json.dumps(dict(calibration=calibration, results=result), indent=2))
    print(calibration)

    def fmt(e):
        l, h = e["ci"]
        return f"{e['mean']:+.1f} [{l:+.1f}, {h:+.1f}]"

    lines = [
        "| Condition | Correct % | Change vs baseline (pp) | Grammar /100 | Score change | Coherent % | Finished % | Words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in result.items():
        v = r["means"]
        lines.append(
            f"| {k} | {v['correct']:.1f} | {fmt(r['baseline']['correct'])} | {v['rating']:.1f} | {fmt(r['baseline']['rating'])} | {v['coherent']:.1f} | {v['finished']:.1f} | {v['words']:.1f} |"
        )
        if "control" in r:
            print(k, [(m, fmt(r["control"][m])) for m in ("correct", "rating")])
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


def sensitivity():
    first = {(r["condition"], r["id"]): r for r in load("first.json")}
    full = {(r["condition"], r["id"]): r for r in load("judged.json")}
    results = {}
    for key in ("step_16_-80", "step_24_-80", "old", "step_24_-160"):
        controls = ["old_perm"] if key == "old" else [f"perm{s}_{key.split('_')[1]}_-80" for s in (501, 502, 503)]
        for name, rows, flag in [("first", first, "sentence"), ("completed", full, "finished")]:
            for ref, others in [("baseline", ["base"]), ("control", controls)]:
                if ref == "control" and key.endswith("-160"):
                    continue
                ids = [i for i in range(320) if all(rows[c, i][flag] for c in [key] + others)]
                idx = np.random.default_rng(5217).integers(len(ids), size=(10000, len(ids)))
                out = dict(n=len(ids))
                for m, scale in [("correct", 100), ("rating", 100 / 9), ("coherent", 100)]:
                    changes = (
                        np.array([rows[key, i][m] - np.mean([rows[c, i][m] for c in others]) for i in ids]) * scale
                    )
                    out[m] = [changes.mean().item(), *np.percentile(changes[idx].mean(1), [2.5, 97.5]).tolist()]
                results[f"{key}:{name}:{ref}"] = out
    (OUT / "sensitivity.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    summarize()
    if (OUT / "first.json").exists():
        sensitivity()
