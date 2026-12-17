"""Summarize paired mean log likelihood gap changes relative to no steering."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    reports = {}
    for path in sorted(args.run.glob("*/summary.json")):
        summary = json.loads(path.read_text())
        records = json.loads(path.with_name("records.json").read_text())["answers"]
        gaps = {key: np.array([row["gaps"][key] for row in records])
                for key in records[0]["gaps"]}
        assert len(records) == summary["n_test"]
        baseline = gaps.pop("baseline")
        bootstrap = np.random.default_rng(4271).integers(len(records), size=(10000, len(records)))
        effects = {}
        for name, values in gaps.items():
            delta = values - baseline
            effects[name] = dict(gap=float(values.mean()), change=float(delta.mean()),
                                 ci95=np.quantile(delta[bootstrap].mean(1), [0.025, 0.975]).tolist())
        reports[summary["behavior"]] = dict(norm=summary["norm"], split_cosine=summary["split_cosine"],
                                            baseline=float(baseline.mean()), effects=effects)
    (args.run / "baseline_changes.json").write_text(json.dumps(reports, indent=2))
    print("| Behavior | Baseline gap | −v change [95% CI] | +v change [95% CI] | Random changes range | +v terminal change |")
    print("|---|---:|---:|---:|---:|---:|")
    for behavior, report in reports.items():
        effects = report["effects"]
        controls = [effect["change"] for name, effect in effects.items() if name.startswith("random")]

        def cell(name):
            effect = effects[name]
            low, high = effect["ci95"]
            return f'{effect["change"]:+.4f} [{low:+.4f}, {high:+.4f}]'

        print(f'| {behavior} | {report["baseline"]:+.4f} | {cell("trait-1")} | {cell("trait+1")} | '
              f'{min(controls):+.4f} to {max(controls):+.4f} | {effects["terminal+1"]["change"]:+.4f} |')


if __name__ == "__main__":
    main()
