"""Follow-up WP4: a CAA vector for the prelude output e (run on a GPU through
modal_app.py::run_embed_pilot).

The prelude is not recurrent, so e is the same at every depth and needs no seed.
On the behavior's extraction split, at the last prompt token: u = mean e(positive)
− mean e(negative), and u_unit = u / ‖u‖. The scale of α for steering e is the mean
‖e‖ over every real token position of the extraction and pilot splits, as the
state norm is for steering the state.

Also saved, as checks: the split-half cosine of u, the AUROC of the projection on
u_unit on the pilot split, and, through the core's adapter (one linear map on
[s, e]: W_s s + W_e e), how a push on e compares with a push on the state: the
cosine of W_e u_unit with W_s v̂_r (the state vector at each boundary) and the gains
‖W_e u_unit‖ and ‖W_s v̂_r‖.

Writes embed_vectors.safetensors (u_raw, u_unit, e_norm) and embed_extraction.json.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from common import behavior_data, encode_row, is_positive, prompt_batches, read_jsonl
from pilot import auroc
from recurrent_steering.fast import prelude


@torch.inference_mode()
def last_token_embeds(model, tokenizer, rows, cfg) -> tuple[torch.Tensor, float, int]:
    """[n, width] FP32 prelude outputs at the last prompt token, and the sum and count of ‖e‖ over real positions."""
    encoded = [encode_row(tokenizer, r, cfg) for r in rows]
    out, norm_sum, count = [], 0.0, 0
    for _, ids, last in prompt_batches(model, encoded, cfg["prompt_batch"]):
        e, _ = prelude(model, ids)
        rows_idx = torch.arange(ids.shape[0], device=ids.device)
        out.append(e[rows_idx, last].float().cpu())
        real = torch.arange(ids.shape[1], device=ids.device)[None] <= last[:, None]
        norm_sum += float((e.float().norm(dim=-1) * real).sum())
        count += int(real.sum())
    return torch.cat(out), norm_sum, count


def caa(states: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    return states[positive].mean(0) - states[~positive].mean(0)


def adapter_comparison(model, u_unit: torch.Tensor, v_unit: torch.Tensor) -> dict:
    """W_e u_unit against W_s v̂_r for every boundary r, through the adapter [W_s | W_e]."""
    w = model.transformer.adapter.weight.float()
    n = w.shape[1] // 2
    w_s, w_e = w[:, :n], w[:, n:]
    pushed_e = w_e @ u_unit.to(w.device)
    pushed_s = v_unit.to(w.device).float() @ w_s.T                                  # [T+1, n]
    cos = torch.nn.functional.cosine_similarity(pushed_s, pushed_e[None], dim=-1)
    return dict(cosine_we_u_with_ws_v=[round(float(x), 4) for x in cos],
                gain_we_u=round(float(pushed_e.norm()), 4),
                gain_ws_v=[round(float(x), 4) for x in pushed_s.norm(dim=-1)],
                cosine_u_with_v=[round(float(x), 4) for x in v_unit.float() @ u_unit.cpu()])


def extraction(model, tokenizer, data: Path, cfg, state_vectors: Path) -> tuple[dict, dict]:
    train = read_jsonl(behavior_data(data, cfg) / "extraction.jsonl")
    pilot = read_jsonl(behavior_data(data, cfg) / "pilot.jsonl")
    e_train, s1, c1 = last_token_embeds(model, tokenizer, train, cfg)
    e_pilot, s2, c2 = last_token_embeds(model, tokenizer, pilot, cfg)
    pos = torch.tensor(is_positive(train, cfg))
    u_raw = caa(e_train, pos)
    u_unit = torch.nn.functional.normalize(u_raw, dim=0)
    halves = [torch.arange(len(train)) % 2 == k for k in (0, 1)]
    half = [caa(e_train[h], pos[h]) for h in halves]
    p_pos = np.array(is_positive(pilot, cfg))
    proj = (e_pilot @ u_unit).numpy()
    e_norm = (s1 + s2) / (c1 + c2)
    v_unit = load_file(state_vectors)["v_unit"]
    summary = dict(
        e_norm=round(e_norm, 4),
        u_raw_norm=round(float(u_raw.norm()), 4),
        u_raw_over_e_norm=round(float(u_raw.norm()) / e_norm, 4),
        last_token_e_norm=round(float(e_train.norm(dim=-1).mean()), 4),
        split_half_cosine=round(float(torch.nn.functional.cosine_similarity(half[0], half[1], dim=0)), 4),
        pilot_auroc=round(auroc(proj[p_pos], proj[~p_pos]), 4),
        adapter=adapter_comparison(model, u_unit, v_unit),
        counts=dict(train=len(train), pilot=len(pilot)),
    )
    tensors = dict(u_raw=u_raw.contiguous(), u_unit=u_unit.contiguous(), e_norm=torch.tensor([e_norm], dtype=torch.float32))
    return tensors, summary
