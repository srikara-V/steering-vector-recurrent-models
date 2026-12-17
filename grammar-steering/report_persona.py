"""Verify artifacts and summarize paired interventions from persona.py."""

import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

OUT = Path(__file__).resolve().parent / "runs" / "persona"


def read(name):
    return json.loads((OUT / name).read_text())


def estimate(x):
    x = np.array(x)
    if not len(x):
        return None
    idx = np.random.default_rng(4271).integers(len(x), size=(10000, len(x)))
    return [float(x.mean()), *np.quantile(x[idx].mean(axis=1), [0.025, 0.975]).tolist()]


def summarize(source):
    data = load_file(OUT / f"{source}.safetensors")
    assert data["step"].shape == (24, 5280)
    assert np.isfinite(data["step"]).all() and np.all(np.linalg.norm(data["step"], axis=1) > 0)
    if (OUT / f"{source}_fresh_records.json").exists():
        fresh = read(source + "_fresh_records.json")
        negative_controls = {}
        for name, values in fresh.items():
            if "-" in name and not name.startswith("control"):
                delta = np.array(values) - np.array(fresh["control_" + name])
                negative_controls[name] = estimate(delta[:, 0] - delta[:, 1])
        (OUT / f"{source}_negative_controls.json").write_text(json.dumps(negative_controls, indent=2))
        assert len(fresh) == 9 and all(len(r) == 960 for r in fresh.values())
    np.testing.assert_allclose(data["step"].mean(0), data["shared"], atol=1e-6)
    stats = read(source + "_agreement.json")
    records = read(source + "_records.json")["test"]
    assert len(records) == 17 and all(len(r) == 240 for r in records.values())
    print(source, stats["norm"])
    for k, r in stats["test"].items():
        if "+" in k and not k.startswith("control"):
            print(
                k,
                "signed",
                r["signed"],
                "vs control",
                r["vs_control"],
                "negative",
                stats["test"][k.replace("+", "-")]["change"],
            )
    path = OUT / f"{source}_judged.json"
    if not path.exists():
        return
    rows = read(path.name)
    by = {(r["condition"], r["id"]): r for r in rows}
    assert len(rows) == len(by) == 17 * 24
    summary = {}

    def col(k, metric):
        return np.array([by[k, i][metric] for i in range(24)], dtype=float)

    for k in records:
        g, c = col(k, "grammar"), col(k, "coherence")
        row = dict(
            grammar=float(np.nanmean(g)),
            coherence=float(np.nanmean(c)),
            complete=int(col(k, "finished").sum()),
            scored=int(np.isfinite(g).sum()),
            coherent=int((c >= 50).sum()),
        )
        if "+" in k:
            minus = k.replace("+", "-")
            diff = g - col(minus, "grammar")
            valid = np.isfinite(diff)
            coherent = valid & (c >= 50) & (col(minus, "coherence") >= 50)
            row.update(
                signed=estimate(diff[valid]),
                paired=int(valid.sum()),
                coherent_signed=estimate(diff[coherent]),
                coherent_pairs=int(coherent.sum()),
            )
            if not k.startswith("control"):
                adjusted = diff - col("control_" + k, "grammar") + col("control_" + minus, "grammar")
                row["vs_control"] = estimate(adjusted[np.isfinite(adjusted)])
        if "-" in k:
            change = g - col("base", "grammar")
            row["negative"] = estimate(change[np.isfinite(change)])
        summary[k] = row
    (OUT / f"{source}_neutral_summary.json").write_text(json.dumps(summary, indent=2))
    for k, r in summary.items():
        print(k, r["grammar"], r["coherence"], r.get("signed", r.get("negative")), r.get("vs_control", ""))


def write_tables():
    sources = {"vectors": "Huginn", "matched": "Rewrites", "actadd": "BLiMP"}

    def fmt(values, precision=4):
        if not values:
            return "—"
        a, b, c = values
        return f"{a:+.{precision}f} [{b:+.{precision}f}, {c:+.{precision}f}]"

    lines = [
        "# Grammar steering results",
        "",
        "All effects include paired 95% bootstrap intervals. See [design and limitations](PERSONA.md).",
        "",
        "## Agreement preference",
        "",
        "Effects are differences in nats per token. Positive signed effects favor grammatical sentences under positive steering. The adjusted effect subtracts the signed effect of the permuted directions.",
        "",
        "| Source | Pairs | Direction | Steps | Norm | Negative vs baseline | Positive vs negative | Adjusted |",
        "|---|---:|---|---|---:|---|---|---|",
    ]
    for n, split in [(240, "agreement"), (960, "fresh")]:
        for src, label in sources.items():
            path = OUT / f"{src}_{split}.json"
            if not path.exists():
                continue
            data = read(path.name)
            for key, row in data.get("test", data).items():
                if key.startswith("control") or "+" not in key:
                    continue
                kind, end, norm = key.split("_")
                minus = data.get("test", data)[key.replace("+", "-")]
                lines.append(
                    f"| {label} | {n} | {kind} | 1–{end} | {norm[1:]} | {fmt(minus['change'])} | {fmt(row['signed'])} | {fmt(row['vs_control'])} |"
                )
    lines += [
        "",
        "## Free generation",
        "",
        "Grammar and coherence scores range from 0 to 100. N counts questions with numeric grammar scores for both signs. Adjusted effects additionally require both control scores. Coherence means use all available scores for each sign.",
        "",
        "| Source | Direction | Steps | N | Grammar, positive vs negative | Adjusted | Coherence − / + |",
        "|---|---|---|---:|---|---|---|",
    ]
    for src, label in sources.items():
        path = OUT / f"{src}_neutral_summary.json"
        if not path.exists():
            continue
        data = read(path.name)
        for key, row in data.items():
            if key.startswith("control") or "+" not in key:
                continue
            kind, end, _ = key.split("_")
            minus = data[key.replace("+", "-")]
            lines.append(
                f"| {label} | {kind} | 1–{end} | {row['paired']} | {fmt(row['signed'], 1)} | {fmt(row['vs_control'], 1)} | {minus['coherence']:.1f} / {row['coherence']:.1f} |"
            )
    (OUT.parent.parent / "PERSONA_RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for name in ("actadd", "vectors", "matched"):
        if (OUT / f"{name}_agreement.json").exists():
            summarize(name)
    write_tables()
