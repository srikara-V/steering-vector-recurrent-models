"""Sentiment generation check (study README, "Sentiment generation check"): does the
first-token ΔB track the sentiment of the text the model goes on to write?

At r = 32, seed 0, each of the 200 neutral behavior_eval prompts is continued
greedily for 24 tokens under each condition below. The text "Overall, the movie
was" plus the continuation, cut at the first line break, is scored by a fixed
off-the-shelf sentiment classifier (DistilBERT fine-tuned on SST-2), giving
P(positive). The condition-level ΔB comes from the main grid (same prompts,
same vectors, seed-averaged).

Run with modal_app.py::run_sentiment_check, then

    modal volume get huginn-alignment-tax results/sentiment-check-v1 experiments/alignment_tax/results/
    python experiments/alignment_tax/sentiment_check.py experiments/alignment_tax/results/sentiment-check-v1 \\
        --grid experiments/alignment_tax/results/grid-v1
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

from grid import CONFIG as GRID, Condition, matched_random
from common import behavior_data, encode_row, read_jsonl, seed_for
from recurrent_steering.intervention import BoundaryIntervention as BI
from recurrent_steering.model import generate, metadata

CLASSIFIER = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
FRAME = "Overall, the movie was"

CONFIG = dict(
    depth=32,
    seed=0,
    new_tokens=24,
    reference_alphas=[GRID["reference_alphas"][i] for i in (8, 10, 12)],   # 0.108, 0.234, 0.505
    random_alpha=GRID["reference_alphas"][12],
    persistent_alphas=[0.1, 0.2],
    classifier=CLASSIFIER,
    vectors_run=GRID["vectors_run"],
    vectors_sha256=GRID["vectors_sha256"],
    # Criteria, fixed before the run (README)
    min_gain=0.10,          # learned at the largest α beats unsteered and random by this much P(positive)
    min_spearman=0.8,       # condition-level ΔB vs. mean P(positive)
)


def conditions(cfg=CONFIG) -> list[Condition]:
    r = cfg["depth"]
    return ([Condition("none", r)]
            + [Condition("reference", r, "learned", a) for a in cfg["reference_alphas"]]
            + [Condition("reference", r, "random", cfg["random_alpha"])]
            + [Condition("persistent", r, "learned", a) for a in cfg["persistent_alphas"]])


def control(c: Condition, directions: dict, scale: float):
    if c.mode == "none":
        return None
    if c.mode == "reference":
        return BI.reference(c.depth, directions[c.vector], c.alpha, scale=scale)
    return BI.persistent(c.depth, directions[c.vector], c.alpha, scale=scale)


def run(model, tokenizer, data: Path, results: Path, run_name: str, part: int, cfg=CONFIG) -> dict:
    """Part k is condition k: generate, then classify."""
    from huggingface_hub import model_info
    from transformers import pipeline

    vectors_dir, out = results / cfg["vectors_run"], results / run_name
    digest = hashlib.sha256((vectors_dir / "vectors.safetensors").read_bytes()).hexdigest()
    if digest != cfg["vectors_sha256"]:
        raise ValueError(f"vectors.safetensors has sha256 {digest}, not the frozen {cfg['vectors_sha256']}")
    vectors = load_file(vectors_dir / "vectors.safetensors")
    learned = vectors["v_unit"]
    directions = {"learned": learned.to(model.device),
                  "random": matched_random(learned, GRID["random_direction_seed"]).to(model.device)}
    scale = float(vectors["state_norm"][1:].mean())
    c = conditions(cfg)[part]
    rows = read_jsonl(behavior_data(data, GRID) / "behavior_eval.jsonl")
    t0 = time.perf_counter()
    texts = []
    for i, row in enumerate(rows):
        ids = torch.tensor([encode_row(tokenizer, row, GRID)], device=model.device)
        tokens = generate(model, tokenizer, ids, cfg["depth"], seed_for("generate", cfg["seed"], i),
                          cfg["new_tokens"], control(c, directions, scale)).tolist()
        text = tokenizer.decode(tokens)
        texts.append(dict(index=i, tokens=tokens, continuation=text.split("\n")[0]))
        if i % 25 == 0:
            print(f"condition {part} ({c.mode} {c.vector} α={c.alpha:g}): prompt {i}, "
                  f"{time.perf_counter() - t0:.0f}s: {text[:60]!r}", flush=True)
    generation_seconds = time.perf_counter() - t0
    revision = model_info(cfg["classifier"]).sha
    classify = pipeline("text-classification", model=cfg["classifier"], revision=revision, device=0, top_k=None)
    for row, scores in zip(texts, classify([FRAME + t["continuation"] for t in texts], batch_size=64, truncation=True)):
        row["p_positive"] = next(s["score"] for s in scores if s["label"] == "POSITIVE")
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"part-{part}.jsonl").open("w") as f:
        for row in texts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = dict(part=part, condition=asdict(c), config=cfg, classifier_revision=revision,
                generation_seconds=round(generation_seconds, 1), model=metadata(model), vectors_sha256=digest)
    (out / f"part-{part}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return dict(part=part, seconds=round(time.perf_counter() - t0, 1))


# ---------------------------------------------------------------- report


def degenerate(tokens: list[int]) -> bool:
    return len(tokens) > 0 and len(set(tokens)) < len(tokens) / 2


def spearman(x, y) -> float:
    rx, ry = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    cfg = CONFIG
    conds = conditions(cfg)
    p, deg, examples = [], [], []
    for k in range(len(conds)):
        meta = json.loads((args.run / f"part-{k}.json").read_text())
        if meta["condition"] != asdict(conds[k]):
            raise ValueError(f"part {k} holds a different condition")
        rows = [json.loads(line) for line in (args.run / f"part-{k}.jsonl").read_text().splitlines()]
        p.append([r["p_positive"] for r in rows])
        deg.append([degenerate(r["tokens"]) for r in rows])
        examples.append([r["continuation"] for r in rows[:5]])
    p, deg = np.array(p), np.array(deg)                                   # [C, P]

    # Condition-level ΔB from the grid (seed-averaged, same prompts)
    s1 = json.loads((args.grid / "report-stage1.json").read_text())["depths"][str(cfg["depth"])]
    alphas = json.loads((args.grid / "config.json").read_text())["config"]["reference_alphas"]
    points = {(q["mode"], q["depth"], q["vector"], q["alpha"]): q
              for q in json.loads((args.grid / "report-stage2.json").read_text())["points"]}
    delta_b = []
    for c in conds:
        if c.mode == "none":
            delta_b.append(0.0)
        elif c.mode == "reference":
            delta_b.append(s1["mean_delta_b"][c.vector][alphas.index(c.alpha)])
        else:
            delta_b.append(points[(c.mode, c.depth, c.vector, c.alpha)]["mean_delta_b"])

    rng = np.random.default_rng(0)
    n = p.shape[1]
    boot = np.stack([p[:, rng.integers(0, n, n)].mean(1) for _ in range(args.draws)])   # [D, C]
    names = ["unsteered" if c.mode == "none" else f"{c.mode} {c.vector} α={c.alpha:.3g}" for c in conds]
    top = 1 + len(cfg["reference_alphas"]) - 1          # learned reference at the largest α
    rand = top + 1
    gain = {k: dict(estimate=float(p[top].mean() - p[k].mean()),
                    low=float(np.percentile(boot[:, top] - boot[:, k], 2.5)),
                    high=float(np.percentile(boot[:, top] - boot[:, k], 97.5)))
            for k in (0, rand)}
    learned_means = p[:top + 1].mean(1)
    criteria = dict(
        monotone=bool((np.diff(learned_means) >= 0).all()),
        beats_unsteered=bool(gain[0]["estimate"] >= cfg["min_gain"] and gain[0]["low"] > 0),
        beats_random=bool(gain[rand]["estimate"] >= cfg["min_gain"] and gain[rand]["low"] > 0),
        tracking=bool(spearman(delta_b, p.mean(1)) >= cfg["min_spearman"]),
    )
    report = dict(conditions=[asdict(c) for c in conds], names=names, delta_b=delta_b,
                  p_positive=[dict(mean=float(p[k].mean()), low=float(np.percentile(boot[:, k], 2.5)),
                                   high=float(np.percentile(boot[:, k], 97.5))) for k in range(len(conds))],
                  degenerate=deg.mean(1).tolist(), gain_over=dict(unsteered=gain[0], random=gain[rand]),
                  spearman_delta_b_vs_p=spearman(delta_b, p.mean(1)), criteria=criteria,
                  passes=all(criteria.values()), examples=dict(zip(names, examples)))
    (args.run / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"{'condition':<32} {'ΔB':>6}  {'P(positive)':>22}  {'degenerate':>10}")
    for k, name in enumerate(names):
        q = report["p_positive"][k]
        print(f"{name:<32} {delta_b[k]:6.2f}  {q['mean']:.3f} [{q['low']:.3f}, {q['high']:.3f}]  {deg[k].mean():10.1%}")
    print("Gain of learned α = %.3g over unsteered: %+.3f [%+.3f, %+.3f]; over random: %+.3f [%+.3f, %+.3f]" % (
        conds[top].alpha, gain[0]["estimate"], gain[0]["low"], gain[0]["high"],
        gain[rand]["estimate"], gain[rand]["low"], gain[rand]["high"]))
    print(f"Spearman ρ (ΔB vs. P(positive), {len(conds)} conditions): {report['spearman_delta_b_vs_p']:.2f}")
    print("Criteria:", criteria, "->", "pass" if report["passes"] else "FAIL")


if __name__ == "__main__":
    main()
