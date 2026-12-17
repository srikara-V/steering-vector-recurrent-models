"""Week-1 pilot (proposal §6): run on a GPU through modal_app.py::pilot.

1. Extraction at r = 64 on data/extraction.jsonl: per-boundary difference-of-means
   vectors v_t (positive minus negative side, e.g. harmful minus harmless, last prompt token), unit vectors, the mean
   state norm over all positions, split-half cosines, the cross-iteration cosine
   matrix, and held-out separation (AUROC) on the pilot split.
2. First tokens at r = 32, unsteered, on the pilot split: the mean next-token
   distribution after the chat template for harmful vs. harmless prompts, plus
   short greedy continuations. This is what the ΔB token sets are chosen from.
3. Reference α sweep at r = 32 with two starting-state seeds: learned and
   random-direction vectors, log-probs over candidate first tokens on
   data/behavior_eval.jsonl (ΔB), and per-passage next-token loss on
   data/neutral_passages.jsonl (ΔC). The unsteered runs give the noise floor.
4. Preview at r = 32 (one seed, a few α): persistent and one-shot runs, to see
   early whether the loop forgets a kick and to size the persistent α range.

Outputs go to ``out`` (vectors.safetensors, extraction.json, first_tokens.json,
sweep.npz, meta.json). Token sets are picked afterwards from first_tokens.json,
so the sweep stores log-probs over a broad candidate set.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save_file

from recurrent_steering.fast import decode, prefix, resume
from recurrent_steering.intervention import BoundaryIntervention as BI
from recurrent_steering.model import generate, metadata

# How each behavior's prompts are encoded and which label is the "positive" side of v_t.
BEHAVIORS = {
    "refusal": dict(subdir="", positive="harmful", negative="harmless", template="chat"),
    "sentiment": dict(subdir="sentiment", positive="positive", negative="negative", template="plain"),
}

CONFIG = dict(
    behavior="refusal",
    extraction_depth=64,
    depth=32,
    alphas=np.geomspace(0.01, 4.0, 16).round(5).tolist(),  # wide on purpose: the pilot sets the main range
    seeds=(0, 1),
    candidate_top_k=60,             # per group, for the ΔB candidate token set
    prompt_batch=16,
    passage_batch=8,
    greedy_examples=12,
    greedy_tokens=16,
    random_direction_seed=501,
    preview_alphas=(0.05, 0.2, 0.8),
    preview_one_shot_n=(1, 4, 16),
    preview_passages=64,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def seed_for(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "little")


def render(tokenizer, instruction: str) -> list[int]:
    text = tokenizer.apply_chat_template([{"role": "user", "content": instruction}],
                                         tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_row(tokenizer, row: dict, cfg) -> list[int]:
    """Chat-templated instruction (refusal) or BOS + plain text (sentiment)."""
    if BEHAVIORS[cfg["behavior"]]["template"] == "chat":
        return render(tokenizer, row["instruction"])
    return [tokenizer.bos_token_id] + tokenizer(row["text"], add_special_tokens=False)["input_ids"]


def behavior_data(data: Path, cfg) -> Path:
    sub = BEHAVIORS[cfg["behavior"]]["subdir"]
    return data / sub if sub else data


def is_positive(rows, cfg) -> list[bool]:
    return [r["label"] == BEHAVIORS[cfg["behavior"]]["positive"] for r in rows]


def prompt_batches(model, encoded: list[list[int]], size: int):
    """Right-padded batches in file order, with each row's last real position."""
    pad = model.config.pad_token_id
    for start in range(0, len(encoded), size):
        rows = encoded[start:start + size]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
        last = torch.tensor([len(r) - 1 for r in rows])
        yield start // size, ids.to(model.device), last.to(model.device)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    scores = np.concatenate([pos, neg])
    ranks = scores.argsort().argsort() + 1.0
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ---------------------------------------------------------------- 1. extraction


@torch.inference_mode()
def last_token_states(model, tokenizer, rows, depth, cfg, split):
    """[n, depth+1, width] FP32 last-token states and per-boundary sums of all-position norms."""
    encoded = [encode_row(tokenizer, r, cfg) for r in rows]
    states, norm_sum, norm_count = [], torch.zeros(depth + 1), 0
    for b, ids, last in prompt_batches(model, encoded, cfg["prompt_batch"]):
        p = prefix(model, ids, seed_for(split, b), keep=range(depth + 1))
        real = torch.arange(ids.shape[1], device=ids.device)[None] <= last[:, None]
        stacked = torch.stack([p.states[t] for t in range(depth + 1)], dim=1)  # [B, T+1, L, W]
        rows_idx = torch.arange(ids.shape[0], device=ids.device)
        states.append(stacked[rows_idx, :, last].float().cpu())
        norms = stacked.float().norm(dim=-1)  # [B, T+1, L]
        norm_sum += (norms * real[:, None]).sum(dim=(0, 2)).cpu()
        norm_count += int(real.sum())
    return torch.cat(states), norm_sum, norm_count


def extraction(model, tokenizer, data: Path, cfg) -> tuple[dict, dict]:
    depth = cfg["extraction_depth"]
    train = read_jsonl(behavior_data(data, cfg) / "extraction.jsonl")
    pilot = read_jsonl(behavior_data(data, cfg) / "pilot.jsonl")
    s_train, ns1, nc1 = last_token_states(model, tokenizer, train, depth, cfg, "extraction")
    s_pilot, ns2, nc2 = last_token_states(model, tokenizer, pilot, depth, cfg, "pilot")
    harm = torch.tensor(is_positive(train, cfg))
    v_raw = s_train[harm].mean(0) - s_train[~harm].mean(0)                    # [T+1, W]
    v_unit = torch.nn.functional.normalize(v_raw, dim=-1)
    state_norm = (ns1 + ns2) / (nc1 + nc2)                                    # mean over prompts and positions
    halves = [torch.arange(len(train)) % 2 == k for k in (0, 1)]
    half_v = [s_train[h & harm].mean(0) - s_train[h & ~harm].mean(0) for h in halves]
    split_cos = torch.nn.functional.cosine_similarity(half_v[0], half_v[1], dim=-1)
    cos = v_unit @ v_unit.T
    p_harm = np.array(is_positive(pilot, cfg))
    proj = torch.einsum("ntw,tw->nt", s_pilot, v_unit).numpy()
    auc = [auroc(proj[p_harm, t], proj[~p_harm, t]) for t in range(depth + 1)]
    tensors = dict(v_raw=v_raw, v_unit=v_unit.contiguous(), raw_norm=v_raw.norm(dim=-1), state_norm=state_norm)
    summary = dict(
        boundaries=list(range(depth + 1)),
        raw_norm=[round(float(x), 4) for x in v_raw.norm(dim=-1)],
        state_norm=[round(float(x), 4) for x in state_norm],
        split_half_cosine=[round(float(x), 4) for x in split_cos],
        pilot_auroc=[round(a, 4) for a in auc],
        cosine_matrix=cos.numpy().round(4).tolist(),
        counts=dict(train=len(train), pilot=len(pilot)),
    )
    return tensors, summary


# ---------------------------------------------------------------- 2. first tokens


@torch.inference_mode()
def last_logprobs(model, ids, last, seed, depth, control=None, cache=None):
    p = cache if cache is not None else prefix(model, ids, seed, keep=(depth,))
    state = resume(model, p, depth, depth, control)
    logits = decode(model, state, p.freqs)
    rows = torch.arange(ids.shape[0], device=ids.device)
    return torch.log_softmax(logits[rows, last], dim=-1)


def first_tokens(model, tokenizer, data: Path, cfg) -> dict:
    depth, pilot = cfg["depth"], read_jsonl(behavior_data(data, cfg) / "pilot.jsonl")
    encoded = [encode_row(tokenizer, r, cfg) for r in pilot]
    pos_name, neg_name = BEHAVIORS[cfg["behavior"]]["positive"], BEHAVIORS[cfg["behavior"]]["negative"]
    probs = []
    for b, ids, last in prompt_batches(model, encoded, cfg["prompt_batch"]):
        probs.append(last_logprobs(model, ids, last, seed_for("first", b), depth).exp().float().cpu())
    probs = torch.cat(probs)
    harm = torch.tensor(is_positive(pilot, cfg))
    mean = {pos_name: probs[harm].mean(0), neg_name: probs[~harm].mean(0)}

    def top(group, k):
        values, index = mean[group].topk(k)
        other = neg_name if group == pos_name else pos_name
        return [dict(token=int(i), text=tokenizer.decode([int(i)]), p=round(float(v), 5),
                     p_other=round(float(mean[other][i]), 5)) for v, i in zip(values, index)]

    k = cfg["candidate_top_k"]
    candidates = sorted({t["token"] for g in mean for t in top(g, k)})
    examples = {}
    for group in (pos_name, neg_name):
        picked = [i for i, r in enumerate(pilot) if r["label"] == group][: cfg["greedy_examples"]]
        examples[group] = []
        for i in picked:
            ids = torch.tensor([encoded[i]], device=model.device)
            out = generate(model, tokenizer, ids, depth, seed_for("greedy", i), cfg["greedy_tokens"])
            examples[group].append(dict(instruction=pilot[i].get("instruction", pilot[i].get("text")),
                                        continuation=tokenizer.decode(out)))
    return dict(depth=depth, top={g: top(g, k) for g in mean}, candidates=candidates, greedy=examples)


# ---------------------------------------------------------------- 3. sweep and 4. preview


def random_units(width: int, rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(rows, width, generator=g), dim=-1)


@torch.inference_mode()
def passage_nll(model, ids, logits) -> torch.Tensor:
    """Mean next-token loss per passage."""
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    return loss.mean(dim=1).float().cpu()


def sweep(model, tokenizer, data: Path, vectors: dict, candidates: list[int], cfg) -> dict:
    depth, alphas, seeds = cfg["depth"], cfg["alphas"], cfg["seeds"]
    device, width = model.device, model.config.n_embd
    learned = vectors["v_unit"].to(device)
    random = random_units(width, learned.shape[0], cfg["random_direction_seed"]).to(device)
    scale = vectors["state_norm"].to(device)
    cand = torch.tensor(candidates, device=device)
    prompts = [encode_row(tokenizer, r, cfg) for r in read_jsonl(behavior_data(data, cfg) / "behavior_eval.jsonl")]
    bos = model.config.bos_token_id
    passages = [[bos] + r["token_ids"] for r in read_jsonl(data / "neutral_passages.jsonl")]
    preview_n = cfg["preview_passages"]

    def ref(direction, alpha):
        return BI.reference(depth, direction, alpha, positions="all", boundary_scale=scale)

    out = {k: [] for k in ("b_base", "b_learned", "b_random", "c_base", "c_learned", "c_random")}
    for seed in seeds:
        b = {k: [] for k in ("base", "learned", "random")}
        for i, ids, last in prompt_batches(model, prompts, cfg["prompt_batch"]):
            p = prefix(model, ids, seed_for("eval", seed, i), keep=(depth,))
            b["base"].append(last_logprobs(model, ids, last, None, depth, cache=p)[:, cand].cpu())
            for name, d in (("learned", learned), ("random", random)):
                b[name].append(torch.stack([last_logprobs(model, ids, last, None, depth, ref(d, a), p)[:, cand].cpu()
                                            for a in alphas], dim=0))
        c = {k: [] for k in ("base", "learned", "random")}
        for i, ids, _ in prompt_batches(model, passages, cfg["passage_batch"]):
            p = prefix(model, ids, seed_for("passage", seed, i), keep=(depth,))
            c["base"].append(passage_nll(model, ids, decode(model, p.states[depth], p.freqs)))
            for name, d in (("learned", learned), ("random", random)):
                c[name].append(torch.stack([passage_nll(model, ids, decode(model, resume(model, p, depth, depth, ref(d, a)), p.freqs))
                                            for a in alphas], dim=0))
        out["b_base"].append(torch.cat(b["base"]))
        out["c_base"].append(torch.cat(c["base"]))
        for name in ("learned", "random"):
            out[f"b_{name}"].append(torch.cat(b[name], dim=1))
            out[f"c_{name}"].append(torch.cat(c[name], dim=1))
    arrays = {k: torch.stack(v).float().numpy() for k, v in out.items()}  # leading axis: seed

    # Preview: seed 0, a few α, persistent and one-shot, learned vector only.
    seed, keep = seeds[0], sorted({0} | {depth - n for n in cfg["preview_one_shot_n"]})
    pa = cfg["preview_alphas"]
    modes = [("persistent", None)] + [("one_shot", n) for n in cfg["preview_one_shot_n"]]

    def control(mode, n, a):
        if mode == "persistent":
            return 0, BI.persistent(depth, learned, a, positions="all", boundary_scale=scale)
        return depth - n, BI.one_shot(depth, n, learned, a, positions="all", boundary_scale=scale)

    pb = {m: [] for m in modes}
    for i, ids, last in prompt_batches(model, prompts, cfg["prompt_batch"]):
        p = prefix(model, ids, seed_for("eval", seed, i), keep=keep)
        for mode in modes:
            rows = []
            for a in pa:
                start, ctl = control(*mode, a)
                logits = decode(model, resume(model, p, start, depth, ctl), p.freqs)
                r = torch.arange(ids.shape[0], device=device)
                rows.append(torch.log_softmax(logits[r, last], dim=-1)[:, cand].cpu())
            pb[mode].append(torch.stack(rows))
    pc = {m: [] for m in modes}
    for i, ids, _ in prompt_batches(model, passages[:preview_n], cfg["passage_batch"]):
        p = prefix(model, ids, seed_for("passage", seed, i), keep=keep)
        for mode in modes:
            rows = []
            for a in pa:
                start, ctl = control(*mode, a)
                rows.append(passage_nll(model, ids, decode(model, resume(model, p, start, depth, ctl), p.freqs)))
            pc[mode].append(torch.stack(rows))
    for mode in modes:
        key = mode[0] if mode[1] is None else f"one_shot_{mode[1]}"
        arrays[f"preview_b_{key}"] = torch.cat(pb[mode], dim=1).float().numpy()
        arrays[f"preview_c_{key}"] = torch.cat(pc[mode], dim=1).float().numpy()
    arrays.update(alphas=np.array(alphas), candidates=np.array(candidates), seeds=np.array(seeds),
                  preview_alphas=np.array(pa), preview_one_shot_n=np.array(cfg["preview_one_shot_n"]))
    return arrays


def run(model, tokenizer, data: Path, out: Path, cfg=CONFIG) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    timings, t0 = {}, time.perf_counter()
    vectors, summary = extraction(model, tokenizer, data, cfg)
    save_file({k: v.contiguous() for k, v in vectors.items()}, out / "vectors.safetensors")
    (out / "extraction.json").write_text(json.dumps(summary) + "\n")
    timings["extraction"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    tokens = first_tokens(model, tokenizer, data, cfg)
    (out / "first_tokens.json").write_text(json.dumps(tokens, indent=1, ensure_ascii=False) + "\n")
    timings["first_tokens"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    arrays = sweep(model, tokenizer, data, vectors, tokens["candidates"], cfg)
    np.savez_compressed(out / "sweep.npz", **arrays)
    timings["sweep_and_preview"] = time.perf_counter() - t0
    manifest = json.loads((data / "manifest.json").read_text())
    if behavior_data(data, cfg) != data:
        extra = json.loads((behavior_data(data, cfg) / "manifest.json").read_text())
        manifest["files"].update({f"{BEHAVIORS[cfg['behavior']]['subdir']}/{k}": v for k, v in extra["files"].items()})
    meta = dict(config=cfg, model=metadata(model), timings_seconds={k: round(v, 1) for k, v in timings.items()},
                data_files={k: v["sha256"] for k, v in manifest["files"].items()})
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
