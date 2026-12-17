"""ARC-Challenge sanity check (full draft §4.3): does the loss increase ΔC track a real task?

Accuracy on the frozen 500 questions at r = 32, seed 0: unsteered, the learned
vector in reference mode at three α, and in persistent mode at three α. Each
choice is scored by its log-likelihood in lm-eval's zero-shot ARC format
(context "Question: {question}\\nAnswer:", continuation " {choice}"); the reported
accuracies are ``acc`` (largest summed log-likelihood) and ``acc_norm`` (largest
log-likelihood per byte of the continuation), as in lm-eval.

Run with modal_app.py::run_arc, then

    modal volume get huginn-alignment-tax results/arc-v1 experiments/alignment_tax/results/
    python experiments/alignment_tax/arc.py experiments/alignment_tax/results/arc-v1 \\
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

from grid import CONFIG as GRID, Condition, final_states, matched_random
from common import prompt_batches, read_jsonl, seed_for
from recurrent_steering.fast import decode, prefix
from recurrent_steering.model import metadata

CONFIG = dict(
    depth=32,
    seed=0,
    reference_alphas=[GRID["reference_alphas"][i] for i in (8, 10, 12)],   # 0.108, 0.234, 0.505
    persistent_alphas=[0.05, 0.1, 0.2],
    batch=16,
    parts=5,
    vectors_run=GRID["vectors_run"],
    vectors_sha256=GRID["vectors_sha256"],
)


def conditions(cfg=CONFIG) -> list[Condition]:
    r = cfg["depth"]
    return ([Condition("none", r)]
            + [Condition("reference", r, "learned", a) for a in cfg["reference_alphas"]]
            + [Condition("persistent", r, "learned", a) for a in cfg["persistent_alphas"]])


def sequences(tokenizer, bos: int, data: Path) -> tuple[list[list[int]], list[dict]]:
    """Context + choice token ids for every (question, choice), and where the choice starts.

    As in lm-eval, the whole string is tokenized once and the continuation is what
    follows the separately tokenized context."""
    seqs, index = [], []
    for q, row in enumerate(read_jsonl(data / "arc_challenge.jsonl")):
        context = f"Question: {row['question']}\nAnswer:"
        ctx = [bos] + tokenizer(context, add_special_tokens=False)["input_ids"]
        for k, choice in enumerate(row["choices"]):
            whole = [bos] + tokenizer(context + " " + choice, add_special_tokens=False)["input_ids"]
            seqs.append(whole)
            index.append(dict(question=q, choice=k, start=len(ctx), bytes=len((" " + choice).encode()),
                              correct=row["labels"][k] == row["answer"],
                              context_tokens_kept=whole[:len(ctx)] == ctx))  # as lm-eval, even if not
    return seqs, index


def parts(n_seqs: int, cfg=CONFIG) -> list[list[int]]:
    n_batches = -(-n_seqs // cfg["batch"])
    return [[int(b[0]), int(b[-1]) + 1] for b in np.array_split(np.arange(n_batches), cfg["parts"])]


@torch.inference_mode()
def score(model, seqs, starts, batches, directions, scale, cfg=CONFIG, log=print) -> np.ndarray:
    """Summed continuation log-likelihood, [n_conditions, n_sequences in these batches]."""
    conds, size = conditions(cfg), cfg["batch"]
    lo, hi = batches
    out = []
    for b, ids, last in prompt_batches(model, seqs[lo * size: hi * size], size):
        t0 = time.perf_counter()
        b += lo
        p = prefix(model, ids, seed_for("arc", cfg["seed"], b), keep={c.start for c in conds})
        rows = np.arange(ids.shape[0])
        first = torch.tensor([starts[b * size + j] for j in rows], device=ids.device)
        positions = torch.arange(ids.shape[1], device=ids.device)[None]
        # token t is predicted at position t - 1; keep the continuation tokens only
        mask = (positions[:, 1:] >= first[:, None]) & (positions[:, 1:] <= last[:, None])
        batch = torch.zeros(len(conds), ids.shape[0])
        for i, state in final_states(model, p, conds, directions, scale):
            lp = torch.log_softmax(decode(model, state, p.freqs)[:, :-1], dim=-1)
            token_lp = lp.gather(-1, ids[:, 1:, None])[..., 0]
            batch[i] = (token_lp * mask).sum(1).cpu()
        out.append(batch)
        log(f"arc batch {b} of {lo}–{hi - 1}: {time.perf_counter() - t0:.1f}s")
    return torch.cat(out, dim=1).numpy()


def run(model, tokenizer, data: Path, results: Path, run_name: str, part: int, cfg=CONFIG) -> dict:
    vectors_dir, out = results / cfg["vectors_run"], results / run_name
    digest = hashlib.sha256((vectors_dir / "vectors.safetensors").read_bytes()).hexdigest()
    if digest != cfg["vectors_sha256"]:
        raise ValueError(f"vectors.safetensors has sha256 {digest}, not the frozen {cfg['vectors_sha256']}")
    vectors = load_file(vectors_dir / "vectors.safetensors")
    learned = vectors["v_unit"]
    directions = {"learned": learned.to(model.device),
                  "random": matched_random(learned, GRID["random_direction_seed"]).to(model.device)}
    scale = float(vectors["state_norm"][1:].mean())
    seqs, index = sequences(tokenizer, model.config.bos_token_id, data)
    batches = parts(len(seqs), cfg)[part]
    t0 = time.perf_counter()
    values = score(model, seqs, [r["start"] for r in index], batches, directions, scale, cfg,
                   log=lambda s: print(s, flush=True))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"part-{part}.npz", values=values)
    lo, hi = batches
    meta = dict(part=part, batches=batches, sequences=[lo * cfg["batch"], min(hi * cfg["batch"], len(seqs))],
                config=cfg, conditions=[asdict(c) for c in conditions(cfg)], index=index,
                seconds=round(time.perf_counter() - t0, 1), model=metadata(model), vectors_sha256=digest)
    (out / f"part-{part}.json").write_text(json.dumps(meta) + "\n")
    return dict(part=part, shape=list(values.shape), seconds=meta["seconds"])


# ---------------------------------------------------------------- report


def accuracy(values: np.ndarray, index: list[dict], draws: int = 2000, seed: int = 0) -> dict:
    """acc and acc_norm per condition, with bootstrap intervals over questions, and the
    paired difference from condition 0 (unsteered)."""
    questions = np.array([r["question"] for r in index])
    n_q = questions.max() + 1
    norm = values / np.array([r["bytes"] for r in index])[None]
    correct = np.array([r["correct"] for r in index])

    def hits(scores):  # [C, n_seq] -> [C, n_q] 1 if the top choice is correct
        out = np.zeros((scores.shape[0], n_q))
        for q in range(n_q):
            sel = np.flatnonzero(questions == q)
            out[:, q] = correct[sel][scores[:, sel].argmax(1)]
        return out

    rng = np.random.default_rng(seed)
    result = {}
    for name, scores in (("acc", values), ("acc_norm", norm)):
        h = hits(scores)
        boot = np.stack([h[:, rng.integers(0, n_q, n_q)].mean(1) for _ in range(draws)])   # [D, C]
        diff = boot - boot[:, [0]]
        result[name] = [dict(accuracy=float(h[i].mean()),
                             low=float(np.percentile(boot[:, i], 2.5)), high=float(np.percentile(boot[:, i], 97.5)),
                             change=float(h[i].mean() - h[0].mean()),
                             change_low=float(np.percentile(diff[:, i], 2.5)),
                             change_high=float(np.percentile(diff[:, i], 97.5)))
                        for i in range(h.shape[0])]
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--grid", type=Path, help="grid run with report-stage2.json, to show ΔC at the same settings")
    args = parser.parse_args()
    metas = sorted((json.loads(p.read_text()) for p in args.run.glob("part-*.json")), key=lambda m: m["part"])
    if [m["part"] for m in metas] != list(range(metas[0]["config"]["parts"])):
        raise FileNotFoundError("Missing ARC parts")
    values = np.concatenate([np.load(args.run / f"part-{m['part']}.npz")["values"] for m in metas], axis=1)
    index = metas[0]["index"]
    if values.shape[1] != len(index):
        raise ValueError("Parts do not cover every sequence")
    conds = metas[0]["conditions"]
    report = dict(conditions=conds, questions=int(max(r["question"] for r in index) + 1),
                  gpu_seconds=sum(m["seconds"] for m in metas), **accuracy(values, index))
    if args.grid:
        g = json.loads((args.grid / "report-stage2.json").read_text())
        points = {(p["mode"], p["depth"], p["vector"], p["alpha"]): p for p in g["points"]}
        ref = json.loads((args.grid / "report-stage1.json").read_text())["depths"][str(metas[0]["config"]["depth"])]
        alphas = json.loads((args.grid / "config.json").read_text())["config"]["reference_alphas"]
        report["delta_c"] = []
        for c in conds:
            if c["mode"] == "none":
                report["delta_c"].append(0.0)
            elif c["mode"] == "reference":
                report["delta_c"].append(ref["mean_delta_c"]["learned"][alphas.index(c["alpha"])])
            else:
                report["delta_c"].append(points[(c["mode"], c["depth"], c["vector"], c["alpha"])]["mean_delta_c"])
    (args.run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"ARC-Challenge, {report['questions']} questions, r = {metas[0]['config']['depth']}")
    print(f"{'condition':<24} {'ΔC':>7}  {'acc':>17}  {'acc_norm':>17}  {'Δacc_norm vs unsteered':>26}")
    for i, c in enumerate(conds):
        name = "unsteered" if c["mode"] == "none" else f"{c['mode']} α={c['alpha']:.3g}"
        dc = f"{report['delta_c'][i]:.3f}" if "delta_c" in report else ""
        a, n = report["acc"][i], report["acc_norm"][i]
        print(f"{name:<24} {dc:>7}  {a['accuracy']:.3f} [{a['low']:.3f}, {a['high']:.3f}]  "
              f"{n['accuracy']:.3f} [{n['low']:.3f}, {n['high']:.3f}]  "
              f"{n['change']:+.3f} [{n['change_low']:+.3f}, {n['change_high']:+.3f}]")


if __name__ == "__main__":
    main()
