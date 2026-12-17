"""Helpers shared by the GPU jobs (pilot, validate, grid, arc, sentiment_check).

Data loading, deterministic seeds, prompt encoding and batching, and the small
forward-pass readouts (last-token log-probs, per-passage loss) every job uses.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from recurrent_steering.fast import decode, prefix, resume

# How each behavior's prompts are encoded and which label is the "positive" side of v_t.
BEHAVIORS = {
    "refusal": dict(subdir="", positive="harmful", negative="harmless", template="chat"),
    "sentiment": dict(subdir="sentiment", positive="positive", negative="negative", template="plain"),
}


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


@torch.inference_mode()
def last_logprobs(model, ids, last, seed, depth, control=None, cache=None):
    p = cache if cache is not None else prefix(model, ids, seed, keep=(depth,))
    state = resume(model, p, depth, depth, control)
    logits = decode(model, state, p.freqs)
    rows = torch.arange(ids.shape[0], device=ids.device)
    return torch.log_softmax(logits[rows, last], dim=-1)


def random_units(width: int, rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(rows, width, generator=g), dim=-1)


@torch.inference_mode()
def passage_nll(model, ids, logits) -> torch.Tensor:
    """Mean next-token loss per passage."""
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
    return loss.mean(dim=1).float().cpu()
