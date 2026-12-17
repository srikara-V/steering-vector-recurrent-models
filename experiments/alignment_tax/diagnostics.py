"""Follow-up WP3a: what steering does to the final recurrent state (and δ̄ for WP3b).

Runs on a GPU through modal_app.py::run_diagnostics, one part per container.

At r = 32 and one starting-state seed, on the behavior prompts and the first
passages, δ = (steered final state) − (unsteered final state), before ``ln_f``,
for the conditions in ``CONFIG``. Only summaries are saved (``RowStats``):

* per item, averaged over its token positions (and, for prompts, at the last
  token): ‖δ‖, the component along the learned v̂_32, the norm of the rest, and
  the same split along the random direction's row 32, all ÷ the state norm (76.37);
* per condition and item kind, the sum of δ over positions (mean δ = sum ÷ count),
  and for prompts the sum at the last token;
* for the learned vector at ``sum_alpha``: one-shot runs at every n = 0 … r − 1
  (n = 0 is the reference). Their sum is compared with the persistent run at the
  same α (cosine and norm ratio, and the along-v̂ and orthogonal parts), and the
  cosines between the orthogonal parts of different n are accumulated.

The ``meandelta`` part computes δ̄ for the mean-δ control (WP3b): the mean
persistent δ at r = 32, α = ``meandelta_alpha``, over every token position of the
pilot-split prompts, for each seed in ``meandelta_seeds``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from common import behavior_data, encode_row, prompt_batches, read_jsonl, seed_for
from grid import CONFIGS, SEED_KEYS, matched_random
from recurrent_steering.fast import prefix, resume
from recurrent_steering.intervention import BoundaryIntervention as BI
from recurrent_steering.model import metadata

CONFIG = dict(
    grid="sentiment",                  # grid.CONFIGS entry: behavior, vectors, batching, seed keys
    depth=32,
    seed=0,
    passages=64,
    passage_parts=4,
    reference_alphas=[0.1, 0.2, 0.4],
    one_shot_n=[1, 2, 3, 4, 6, 8],
    one_shot_alphas=[0.2, 0.8],
    persistent_alphas=[0.1, 0.2],
    sum_alpha=0.2,
    meandelta_alpha=0.2,
    meandelta_seeds=[0, 1],
)
CONFIGS_DIAG = {"sentiment": CONFIG, "refusal": dict(CONFIG, grid="refusal")}

STATS = ["norm", "along_v", "orth_v", "along_r", "orth_r"]
SUM_STATS = ["cos_sum", "norm_ratio_sum", "along_sum", "orth_sum", "along_persistent", "orth_persistent",
             "orth_rss"]


def conditions(cfg=CONFIG) -> list[dict]:
    out = [dict(mode="reference", vector="learned", alpha=a, n=0) for a in cfg["reference_alphas"]]
    out += [dict(mode="one_shot", vector=v, alpha=a, n=n)
            for v in ("learned", "random") for a in cfg["one_shot_alphas"] for n in cfg["one_shot_n"]]
    out += [dict(mode="persistent", vector=v, alpha=a, n=0) for v in ("learned", "random")
            for a in cfg["persistent_alphas"]]
    return out


def parts(cfg=CONFIG) -> list[dict]:
    grid_cfg = CONFIGS[cfg["grid"]]
    n_batches = -(-cfg["passages"] // grid_cfg["passage_batch"])
    out = [dict(kind="prompts", name="prompts")]
    for k, idx in enumerate(np.array_split(np.arange(n_batches), cfg["passage_parts"])):
        out.append(dict(kind="passages", name=f"passages-{k}", batches=[int(idx[0]), int(idx[-1]) + 1]))
    out.append(dict(kind="meandelta", name="meandelta"))
    return out


# ---------------------------------------------------------------- statistics


def split(delta: torch.Tensor, unit: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """‖δ‖, its component along ``unit`` and the norm of the rest, per position, ÷ scale."""
    norm = delta.norm(dim=-1)
    along = delta @ unit
    orth = (norm ** 2 - along ** 2).clamp_min(0).sqrt()
    return norm / scale, along / scale, orth / scale


def row_stats(delta: torch.Tensor, mask: torch.Tensor, last: torch.Tensor, v: torch.Tensor, r: torch.Tensor,
              scale: float) -> dict:
    """Per-item summaries of δ [B, L, W] over the positions in ``mask`` [B, L], and at ``last``."""
    nv, av, ov = split(delta, v, scale)
    _, ar, orr = split(delta, r, scale)
    per_pos = torch.stack([nv, av, ov, ar, orr], dim=-1)               # [B, L, 5]
    m = mask.float()
    rows = torch.arange(delta.shape[0], device=delta.device)
    return dict(mean=(per_pos * m[..., None]).sum(1) / m.sum(1, keepdim=True),   # [B, 5]
                last=per_pos[rows, last],                                        # [B, 5]
                sum_delta=(delta * m[..., None]).sum((0, 1)),                    # [W]
                sum_delta_last=delta[rows, last].sum(0),                         # [W]
                count=float(m.sum()), count_last=float(len(rows)))


def sum_stats(deltas: torch.Tensor, persistent: torch.Tensor, mask: torch.Tensor, v: torch.Tensor,
              scale: float) -> dict:
    """Compare the persistent δ with the sum of one-shot δ_n over n (deltas [N, B, L, W]).

    Per item (mean over masked positions): cosine and norm ratio of persistent vs. sum,
    the along-v̂ and orthogonal parts of both, and the root-sum-of-squares of the
    orthogonal norms of the δ_n. Over all masked positions: the sum of the cosine
    matrix between the orthogonal parts of different n, and its count.
    """
    total = deltas.sum(0)
    m = mask.float()
    mean = lambda x: (x * m).sum(1) / m.sum(1)
    cos = torch.nn.functional.cosine_similarity(persistent, total, dim=-1)
    ratio = persistent.norm(dim=-1) / total.norm(dim=-1).clamp_min(1e-12)
    _, along_s, orth_s = split(total, v, scale)
    _, along_p, orth_p = split(persistent, v, scale)
    orth_parts = deltas - (deltas @ v)[..., None] * v                  # [N, B, L, W]
    gram = torch.einsum("nblw,mblw->blnm", orth_parts, orth_parts)     # [B, L, N, N]
    diag = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-20)            # [B, L, N]
    rss = diag.sum(-1).sqrt() / scale
    cosines = gram / (diag[..., :, None] * diag[..., None, :]).sqrt()
    per_item = torch.stack([mean(cos), mean(ratio), mean(along_s), mean(orth_s), mean(along_p), mean(orth_p),
                            mean(rss)], dim=-1)
    return dict(per_item=per_item, cos_matrix_sum=(cosines * m[..., None, None]).sum((0, 1)), count=float(m.sum()))


# ---------------------------------------------------------------- forward


@torch.inference_mode()
def diagnose_batch(model, ids, mask, last, seed: int, cfg: dict, directions: dict, scale: float) -> dict:
    r = cfg["depth"]
    p = prefix(model, ids, seed, keep=range(1, r + 1))
    base = p.states[r].float()
    v, rv = directions["learned"][r].float(), directions["random"][r].float()

    def delta(control, start):
        return resume(model, p, start, r, control).float() - base

    out = {"rows": []}
    for c in conditions(cfg):
        d = directions[c["vector"]]
        if c["mode"] == "reference":
            dl = delta(BI.reference(r, d, c["alpha"], scale=scale), r)
        elif c["mode"] == "one_shot":
            dl = delta(BI.one_shot(r, c["n"], d, c["alpha"], scale=scale), r - c["n"])
        else:
            dl = delta(BI.persistent(r, d, c["alpha"], scale=scale), 1)
        out["rows"].append(row_stats(dl, mask, last, v, rv, scale))
    a = cfg["sum_alpha"]
    kicks = torch.stack([delta(BI.one_shot(r, n, directions["learned"], a, scale=scale), r - n) for n in range(r)])
    persistent = delta(BI.persistent(r, directions["learned"], a, scale=scale), 1)
    out["sum"] = sum_stats(kicks, persistent, mask, v, scale)
    out["kick_rows"] = [row_stats(kicks[n], mask, last, v, rv, scale) for n in range(r)]
    return out


@torch.inference_mode()
def mean_delta(model, encoded: list[list[int]], seed: int, cfg: dict, directions: dict, scale: float,
               batch: int) -> tuple[torch.Tensor, float]:
    """Sum of the persistent δ over every real token position of the prompts, and the count."""
    r = cfg["depth"]
    total, count = 0.0, 0.0
    for b, ids, last in prompt_batches(model, encoded, batch):
        p = prefix(model, ids, seed_for("meandelta", seed, b), keep=(1, r))
        dl = resume(model, p, 1, r, BI.persistent(r, directions["learned"], cfg["meandelta_alpha"],
                                                   scale=scale)).float() - p.states[r].float()
        mask = (torch.arange(ids.shape[1], device=ids.device)[None] <= last[:, None]).float()
        total = total + (dl * mask[..., None]).sum((0, 1))
        count += float(mask.sum())
    return total, count


def _stack_rows(rows: list[dict]) -> dict[str, np.ndarray]:
    return dict(mean=torch.stack([r["mean"] for r in rows]).cpu().numpy(),           # [C, B, 5]
                last=torch.stack([r["last"] for r in rows]).cpu().numpy(),
                sum_delta=torch.stack([r["sum_delta"] for r in rows]).cpu().numpy(),  # [C, W]
                sum_delta_last=torch.stack([r["sum_delta_last"] for r in rows]).cpu().numpy(),
                count=np.array([r["count"] for r in rows]), count_last=np.array([r["count_last"] for r in rows]))


def run_part(model, tokenizer, data: Path, spec: dict, cfg: dict, directions: dict, scale: float, log=print) -> dict:
    """Arrays for one part (see ``save``)."""
    g = CONFIGS[cfg["grid"]]
    if spec["kind"] == "meandelta":
        rows = read_jsonl(behavior_data(data, g) / "pilot.jsonl")
        encoded = [encode_row(tokenizer, row, g) for row in rows]
        out = {}
        for seed in cfg["meandelta_seeds"]:
            total, count = mean_delta(model, encoded, seed, cfg, directions, scale, g["prompt_batch"])
            out[f"delta_bar_seed{seed}"] = (total / count).cpu()
            out[f"count_seed{seed}"] = count
            log(f"meandelta: seed {seed}, {int(count)} positions")
        return out
    if spec["kind"] == "prompts":
        items = [encode_row(tokenizer, row, g) for row in read_jsonl(behavior_data(data, g) / "behavior_eval.jsonl")]
        size, lo, hi = g["prompt_batch"], 0, None
    else:
        bos = model.config.bos_token_id
        items = [[bos] + row["token_ids"] for row in read_jsonl(data / "neutral_passages.jsonl")][: cfg["passages"]]
        size, (lo, hi) = g["passage_batch"], spec["batches"]
    hi = hi if hi is not None else -(-len(items) // size)
    collected = []
    for b, ids, last in prompt_batches(model, items[lo * size: hi * size], size):
        b += lo
        t0 = time.perf_counter()
        mask = torch.arange(ids.shape[1], device=ids.device)[None] <= last[:, None]
        collected.append(diagnose_batch(model, ids, mask, last, seed_for(SEED_KEYS[spec["kind"]], cfg["seed"], b),
                                        cfg, directions, scale))
        log(f"{spec['name']}: batch {b} of {lo}–{hi - 1}, {time.perf_counter() - t0:.1f}s")

    def cat(key):
        stacked = [_stack_rows(c[key]) for c in collected]
        return dict(mean=np.concatenate([s["mean"] for s in stacked], 1),
                    last=np.concatenate([s["last"] for s in stacked], 1),
                    sum_delta=sum(s["sum_delta"] for s in stacked), sum_delta_last=sum(s["sum_delta_last"] for s in stacked),
                    count=sum(s["count"] for s in stacked), count_last=sum(s["count_last"] for s in stacked))

    rows, kicks = cat("rows"), cat("kick_rows")
    out = {f"rows_{k}": v for k, v in rows.items()}
    out.update({f"kicks_{k}": v for k, v in kicks.items()})
    out["sum_per_item"] = np.concatenate([c["sum"]["per_item"].cpu().numpy() for c in collected])
    out["sum_cos_matrix"] = sum(c["sum"]["cos_matrix_sum"].cpu().numpy() for c in collected)
    out["sum_count"] = np.array(sum(c["sum"]["count"] for c in collected))
    return out


def run(model, tokenizer, data: Path, results: Path, run_name: str, part: int, cfg=CONFIG) -> dict:
    g = CONFIGS[cfg["grid"]]
    vectors_path = results / g["vectors_run"] / "vectors.safetensors"
    digest = hashlib.sha256(vectors_path.read_bytes()).hexdigest()
    if digest != g["vectors_sha256"]:
        raise ValueError(f"vectors.safetensors has sha256 {digest}, not the frozen {g['vectors_sha256']}")
    vectors = load_file(vectors_path)
    learned = vectors["v_unit"]
    directions = {"learned": learned.to(model.device),
                  "random": matched_random(learned, g["random_direction_seed"]).to(model.device)}
    scale = float(vectors["state_norm"][1:].mean())
    out = results / run_name
    out.mkdir(parents=True, exist_ok=True)
    record = dict(config=cfg, grid_config=g, conditions=conditions(cfg), stats=STATS, sum_stats=SUM_STATS)
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(record)):
        raise ValueError(f"{path} holds a different configuration; choose a new run name")
    path.write_text(json.dumps(record, indent=1) + "\n")
    spec = parts(cfg)[part]
    t0 = time.perf_counter()
    arrays = run_part(model, tokenizer, data, spec, cfg, directions, scale, log=lambda s: print(s, flush=True))
    seconds = round(time.perf_counter() - t0, 1)
    if spec["kind"] == "meandelta":
        tensors = {k: v.float().contiguous() for k, v in arrays.items() if isinstance(v, torch.Tensor)}
        tensors["delta_bar"] = torch.stack([tensors[f"delta_bar_seed{s}"] for s in cfg["meandelta_seeds"]]).mean(0)
        save_file(tensors, out / "meandelta.safetensors")
        meta = dict(counts={k: v for k, v in arrays.items() if k.startswith("count")},
                    norm=float(tensors["delta_bar"].norm()), scale=scale)
    else:
        np.savez_compressed(out / f"{spec['name']}.npz", **arrays)
        meta = {}
    (out / f"{spec['name']}.json").write_text(json.dumps(dict(spec=spec, seconds=seconds, scale=scale,
                                                              vectors_sha256=digest, model=metadata(model), **meta),
                                                         indent=1) + "\n")
    return dict(part=part, name=spec["name"], seconds=seconds)
