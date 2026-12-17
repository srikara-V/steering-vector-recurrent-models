"""Main grid (study README, "Main-run settings"; full draft §4.4). Runs on a GPU
through modal_app.py::run_grid, one part per container.

* Stage 1, the reference block: at every depth r, the unsteered run, and the
  learned and random vectors added once at boundary r at every reference α.
* Stage 2: one-shot runs at r = 32 (added once at boundary 32 − n) and
  persistent runs (added at boundaries 1 … r), learned and random.

Every condition is scored on the same items from the same starting states:

* prompts: log-probs over the pilot's candidate tokens at the last token of each
  behavior_eval prompt (ΔB is computed from them later with the frozen word sets);
* passages: mean next-token loss on each neutral passage (ΔC).

grid_report.py takes the differences against the unsteered run at the same
depth and seed. A part is one seed and a contiguous range of batches of one
item kind. Starting states are seeded per batch with the pilot's keys and batch
sizes, so the split into parts changes no number, and the unsteered r = 32 runs
reproduce the pilot's.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

from common import behavior_data, encode_row, passage_nll, prompt_batches, random_units, read_jsonl, seed_for
from recurrent_steering.fast import decode, embed_states, persistent_states, prefix, resume
from recurrent_steering.intervention import BoundaryIntervention as BI
from recurrent_steering.model import metadata

CONFIG = dict(
    behavior="sentiment",
    vectors_run="sentiment-pilot-v1",
    vectors_sha256="4d587bb12614d3307c4c14de1b4d040a0aecf15e37b667d338bfab7df3735ba2",
    depths=[4, 8, 16, 32, 64],
    reference_alphas=np.geomspace(0.005, 1.6, 16).round(5).tolist(),
    one_shot_depth=32,
    one_shot_n=[1, 2, 3, 4, 6, 8, 16, 28],
    one_shot_alphas=[0.1, 0.2, 0.4, 0.8],
    one_shot_random_alphas=[0.2, 0.8],
    persistent_alphas=[0.05, 0.1, 0.2, 0.4],
    persistent_random_alphas=[0.1, 0.4],
    seeds=[0, 1],
    prompt_batch=16,        # the pilot's batch sizes: starting states are seeded per batch
    passage_batch=8,
    passage_chunks=4,       # parts per seed for the passages; the prompts are one part per seed
    random_direction_seed=501,
    # Stage-1 selection rule (README), applied at every depth by grid_report.py
    rule_max_alpha=1.2,     # ΔB must be non-decreasing over α up to here
    rule_random_max_alpha=0.54,  # learned ΔB must beat random ΔB up to here
    min_elasticity=0.5,
)

# Follow-up WP1 (study README, "WP1: refusal-propensity grid"): the harmful-vs-harmless
# vector from the refusal pilot, scored as refusal propensity (first-token log-odds of
# a refusal opener). Everything else as for sentiment, except the persistent α values.
REFUSAL_CONFIG = dict(
    CONFIG,
    behavior="refusal",
    vectors_run="pilot-v1",
    vectors_sha256="0af7aa567b55e60fa65a097eb9ae7333b15648a993e62a80fbfbb442bc2b9d4d",
    persistent_alphas=[0.05, 0.1, 0.15, 0.2, 0.25],
    persistent_random_alphas=[0.1, 0.2],
)



def window_config(base: dict, alphas: list[float], random_alphas: list[float], calibration_run: str,
                  check_reference_alphas: list[float] | None = None) -> dict:
    """Follow-up WP2: stage 2 only, on the calibration (stage 1) of ``calibration_run``.

    At r = 32, a window over the last k boundaries; at every depth, open persistent
    (boundaries 1 … r − 1) and persistent; and three learned reference runs at
    grid-v1 reference α values, which must reproduce that run's stage 1 exactly.
    """
    cfg = {k: v for k, v in base.items() if not k.startswith(("one_shot", "persistent"))}
    return dict(cfg, calibration_run=calibration_run, window_depth=32, window_k=[1, 2, 3, 4, 6, 8, 16, 32],
                window_alphas=alphas, window_random_alphas=random_alphas,
                check_reference_alphas=check_reference_alphas or [base["reference_alphas"][i] for i in (6, 8, 10)])


WINDOW_CONFIG = window_config(CONFIG, [0.05, 0.1, 0.2, 0.4], [0.1, 0.4], "grid-v1")



def meandelta_config(base: dict, calibration_run: str, delta_run: str, delta_sha256: str, delta_norm: float,
                     scale: float, cs=(0.5, 0.75, 1.0, 1.25, 1.5)) -> dict:
    """Follow-up WP3b: c · δ̄ added once at boundary r = 32 (a plain reference vector), stage 2 only,
    on the calibration (stage 1) of ``calibration_run``. δ̄ is ``delta_bar`` in
    results/<delta_run>/meandelta.safetensors; its α is c · ‖δ̄‖ ÷ the state norm.
    Three learned reference runs at grid reference α values check the reproduction."""
    cfg = {k: v for k, v in base.items() if not k.startswith(("one_shot", "persistent"))}
    return dict(cfg, calibration_run=calibration_run, meandelta=dict(run=delta_run, sha256=delta_sha256,
                                                                      norm=delta_norm, scale=scale),
                meandelta_depth=32, meandelta_c=list(cs),
                meandelta_alphas=[round(c * delta_norm / scale, 6) for c in cs],
                check_reference_alphas=[base["reference_alphas"][i] for i in (6, 8, 10)])


# WP3b for sentiment: δ̄ from diag-v1 (persistent, α = 0.2, pilot-split prompts, seeds 0 and 1), frozen by hash.
MEANDELTA_CONFIG = meandelta_config(
    CONFIG, "grid-v1", "diag-v1", "e05218dc7f881bbba012f8eff969cb724f190a83c0ad86db8165f1b2fef4bd3b",
    delta_norm=26.570948, scale=76.36911)

def embed_config(base: dict, calibration_run: str, embed_run: str, embed_sha256: str | None,
                 alphas: list[float], random_alphas: list[float], check_reference_alphas: list[float] | None = None,
                 check_depth: int = 32, **overrides) -> dict:
    """Follow-up WP4: a fixed vector added to the prelude output e at every depth, stage 2 only,
    on the calibration (stage 1) of ``calibration_run``.

    The direction is ``u_unit`` in results/<embed_run>/embed_vectors.safetensors (a CAA vector
    in e-space, embed.py); α is ‖added vector‖ ÷ the mean ‖e‖ stored there. ``random_e`` is a
    uniformly random unit vector. ``embed_sha256`` freezes the vector file (None: the pilot,
    which extracts it). Three learned reference runs at r = 32 check the reproduction.
    ``overrides`` (the pilot): ``seeds``, ``passage_chunks`` and ``item_limit``.
    """
    cfg = {k: v for k, v in base.items() if not k.startswith(("one_shot", "persistent"))}
    return dict(cfg, calibration_run=calibration_run, embed=dict(run=embed_run, sha256=embed_sha256),
                embed_alphas=list(alphas), embed_random_alphas=list(random_alphas),
                check_depth=check_depth,
                check_reference_alphas=check_reference_alphas or [base["reference_alphas"][i] for i in (6, 8, 10)],
                **overrides)


# WP4 pilot for sentiment: extraction (embed.py) and a wide α sweep on the first 48 prompts and
# 24 passages, seed 0, to find the usable range before the main sweep is frozen.
EMBED_PILOT_CONFIG = embed_config(
    CONFIG, "grid-v1", "embed-pilot-v1", None, np.geomspace(0.01, 2.56, 9).round(5).tolist(), [0.04, 0.32, 2.56],
    seeds=[0], passage_chunks=3, item_limit=dict(prompts=48, passages=24))

# WP4 main sweep: α_e from the pilot by the frozen rule (README); the vector frozen by hash.
EMBED_CONFIG = embed_config(
    CONFIG, "grid-v1", "embed-pilot-v1", "4bc7c4fac2cc3146f12d88685d29de0e6aa54557cf079c4eab6d902938bd3914",
    [0.01, 0.02, 0.04, 0.16, 0.32], [0.01, 0.32])

# WP2 for refusal propensity (after the follow-up budget, approved by Thomas): on grid-refusal-v1's stage 1.
# α stops at 0.2: persistent α_B ≈ 3α leaves the usable ΔB range above that, and the persistent
# runs at 0.05, 0.1, 0.2 (learned) and 0.1, 0.2 (random) exist in grid-refusal-v1 stage 2 for the check.
REFUSAL_WINDOW_CONFIG = window_config(REFUSAL_CONFIG, [0.05, 0.1, 0.2], [0.1, 0.2], "grid-refusal-v1")

CONFIGS = {"sentiment": CONFIG, "refusal": REFUSAL_CONFIG, "window": WINDOW_CONFIG, "meandelta": MEANDELTA_CONFIG,
           "embed-pilot": EMBED_PILOT_CONFIG, "embed": EMBED_CONFIG, "refusal-window": REFUSAL_WINDOW_CONFIG,
           "refusal-meandelta": None}

# WP3b for refusal propensity: δ̄ from diag-refusal-v1 (persistent, α = 0.2, pilot-split prompts, seeds 0 and 1).
REFUSAL_MEANDELTA_CONFIG = meandelta_config(
    REFUSAL_CONFIG, "grid-refusal-v1", "diag-refusal-v1",
    "550ef8206889ee5f70dc281f5a63898cf4fa3e255bc4a6e7045237d7f7530ce1", delta_norm=25.689054, scale=76.37551)
CONFIGS["refusal-meandelta"] = REFUSAL_MEANDELTA_CONFIG

SEED_KEYS = {"prompts": "eval", "passages": "passage"}  # the pilot's sweep keys


@dataclass(frozen=True)
class Condition:
    mode: str                # "none" (unsteered), "reference", "one_shot", "persistent",
                             # (follow-up WP2) "window" and "open_persistent", (WP4) "embed"
    depth: int               # total iterations r
    vector: str = "none"     # "learned", "random" or "none"; follow-ups "meandelta", "learned_e", "random_e"
    alpha: float = 0.0
    n: int = 0               # one-shot: free iterations after the addition
    k: int = 0               # window: number of boundaries, r − k + 1 … r

    @property
    def start(self) -> int:
        """The cached unsteered boundary the run resumes from."""
        return {"none": self.depth, "reference": self.depth, "one_shot": self.depth - self.n,
                "persistent": 1, "open_persistent": 1, "window": self.depth - self.k + 1, "embed": 0}[self.mode]

    @property
    def from_persistent_pass(self) -> bool:
        """Read off a shared persistent pass: persistent, open persistent, and the full window (k = r)."""
        return self.mode in ("persistent", "open_persistent") or (self.mode == "window" and self.k == self.depth)


def conditions(stage: int, cfg=CONFIG) -> list[Condition]:
    if stage == 1:
        out = []
        for r in cfg["depths"]:
            out.append(Condition("none", r))
            for vec in ("learned", "random"):
                out += [Condition("reference", r, vec, a) for a in cfg["reference_alphas"]]
        return out
    if stage == 2 and "meandelta_c" in cfg:
        r = cfg["meandelta_depth"]
        return ([Condition("reference", r, "meandelta", a) for a in cfg["meandelta_alphas"]]
                + [Condition("reference", r, "learned", a) for a in cfg["check_reference_alphas"]])
    if stage == 2 and "embed" in cfg:
        out = [Condition("embed", d, vec, a)
               for vec, alphas in (("learned_e", cfg["embed_alphas"]), ("random_e", cfg["embed_random_alphas"]))
               for a in alphas for d in cfg["depths"]]
        return out + [Condition("reference", cfg["check_depth"], "learned", a) for a in cfg["check_reference_alphas"]]
    if stage == 2 and "window_k" in cfg:
        r = cfg["window_depth"]
        out = [Condition("window", r, vec, a, k=k)
               for vec, alphas in (("learned", cfg["window_alphas"]), ("random", cfg["window_random_alphas"]))
               for k in cfg["window_k"] for a in alphas]
        out += [Condition(mode, d, vec, a)
                for mode in ("open_persistent", "persistent")
                for vec, alphas in (("learned", cfg["window_alphas"]), ("random", cfg["window_random_alphas"]))
                for a in alphas for d in cfg["depths"]]
        out += [Condition("reference", r, "learned", a) for a in cfg["check_reference_alphas"]]
        return out
    if stage == 2:
        r = cfg["one_shot_depth"]
        out = [Condition("one_shot", r, vec, a, n)
               for vec, alphas in (("learned", cfg["one_shot_alphas"]), ("random", cfg["one_shot_random_alphas"]))
               for n in cfg["one_shot_n"] for a in alphas]
        out += [Condition("persistent", d, vec, a)
                for vec, alphas in (("learned", cfg["persistent_alphas"]), ("random", cfg["persistent_random_alphas"]))
                for a in alphas for d in cfg["depths"]]
        return out
    raise ValueError("stage must be 1 or 2")


def item_counts(data: Path, cfg=CONFIG) -> dict[str, int]:
    """Items per kind; a config's ``item_limit`` (the WP4 pilot) keeps only the first ones."""
    def rows(path):
        return sum(1 for line in path.read_text().splitlines() if line.strip())
    limit = cfg.get("item_limit", {})
    counts = {"prompts": rows(behavior_data(data, cfg) / "behavior_eval.jsonl"),
              "passages": rows(data / "neutral_passages.jsonl")}
    return {k: min(n, limit.get(k, n)) for k, n in counts.items()}


def parts(stage: int, counts: dict[str, int], cfg=CONFIG) -> list[dict]:
    """Per seed: one part for the prompts and ``passage_chunks`` for the passages."""
    out = []
    for seed in cfg["seeds"]:
        for kind, size, chunks in (("prompts", cfg["prompt_batch"], 1),
                                   ("passages", cfg["passage_batch"], cfg["passage_chunks"])):
            n_batches = -(-counts[kind] // size)
            for k, idx in enumerate(np.array_split(np.arange(n_batches), chunks)):
                lo, hi = int(idx[0]), int(idx[-1]) + 1
                out.append(dict(stage=stage, kind=kind, seed=seed, chunk=k, batches=[lo, hi],
                                items=[lo * size, min(hi * size, counts[kind])],
                                name=f"stage{stage}-{kind}-seed{seed}-{k}"))
    return out


def matched_random(v_unit: torch.Tensor, seed: int) -> torch.Tensor:
    """Random unit directions, one per row, with the same pairwise cosines as ``v_unit``.

    With v_unitᵀ = Q R, the rows of (U R)ᵀ for a random orthonormal U have Gram
    matrix Rᵀ R = v_unit v_unitᵀ. Each row alone is a uniformly random unit vector.
    """
    v = v_unit.double()
    _, r = torch.linalg.qr(v.T)
    g = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(v.shape[1], v.shape[0], generator=g, dtype=torch.float64))
    return (u @ r).T.float().contiguous()


def load_items(model, tokenizer, data: Path, cfg=CONFIG) -> dict[str, list[list[int]]]:
    """Encoded prompts and passages, exactly as the pilot's sweep encoded them."""
    bos = model.config.bos_token_id
    return {"prompts": [encode_row(tokenizer, r, cfg) for r in read_jsonl(behavior_data(data, cfg) / "behavior_eval.jsonl")],
            "passages": [[bos] + r["token_ids"] for r in read_jsonl(data / "neutral_passages.jsonl")]}


def final_states(model, p, conds: list[Condition], directions: dict, scale: float, embed_scale: float = 1.0):
    """Yield (index, final state before ``ln_f``) for every condition, from one cached prefix.

    Persistent runs are grouped by (direction, α): one pass to the deepest depth
    serves the shallower ones (``persistent_states``). So are runs that steer e
    (``embed_states``, α in units of ``embed_scale``).
    """
    persistent: dict[tuple, list[int]] = {}
    embed: dict[tuple, list[int]] = {}
    for i, c in enumerate(conds):
        if c.mode == "embed":
            embed.setdefault((c.vector, c.alpha), []).append(i)
            continue
        if c.from_persistent_pass:
            persistent.setdefault((c.vector, c.alpha), []).append(i)
            continue
        if c.mode == "none":
            control = None
        elif c.mode == "reference":
            control = BI.reference(c.depth, directions[c.vector], c.alpha, scale=scale)
        elif c.mode == "window":
            control = BI.window(c.depth, c.k, directions[c.vector], c.alpha, scale=scale)
        else:
            control = BI.one_shot(c.depth, c.n, directions[c.vector], c.alpha, scale=scale)
        yield i, resume(model, p, c.start, c.depth, control)
    for (vec, alpha), idx in persistent.items():
        closed = [conds[i].depth for i in idx if conds[i].mode != "open_persistent"]
        opened = [conds[i].depth for i in idx if conds[i].mode == "open_persistent"]
        if opened:
            states, open_states = persistent_states(model, p, closed, directions[vec], alpha, scale, opened)
        else:
            states, open_states = persistent_states(model, p, closed, directions[vec], alpha, scale), {}
        for i in idx:
            yield i, (open_states if conds[i].mode == "open_persistent" else states)[conds[i].depth]
    for (vec, alpha), idx in embed.items():
        states = embed_states(model, p, [conds[i].depth for i in idx], directions[vec], alpha, embed_scale)
        for i in idx:
            yield i, states[conds[i].depth]


@torch.inference_mode()
def score_batch(model, ids, last, seed: int, conds: list[Condition], directions: dict, scale: float,
                kind: str, candidates: torch.Tensor, embed_scale: float = 1.0) -> torch.Tensor:
    """[n_conditions, batch(, n_candidates)] readouts for one batch."""
    p = prefix(model, ids, seed, keep={c.start for c in conds})
    rows = torch.arange(ids.shape[0], device=ids.device)
    out: list = [None] * len(conds)
    for i, state in final_states(model, p, conds, directions, scale, embed_scale):
        logits = decode(model, state, p.freqs)
        if kind == "prompts":
            out[i] = torch.log_softmax(logits[rows, last], dim=-1)[:, candidates].cpu()
        else:
            out[i] = passage_nll(model, ids, logits)
    return torch.stack(out)


def run_part(model, items: dict, spec: dict, directions: dict, scale: float, candidates: list[int],
             cfg=CONFIG, log=print, embed_scale: float = 1.0) -> tuple[np.ndarray, list[float]]:
    """Readouts [n_conditions, n_items(, n_candidates)] for one part, and seconds per batch."""
    conds = conditions(spec["stage"], cfg)
    kind = spec["kind"]
    size = cfg["prompt_batch"] if kind == "prompts" else cfg["passage_batch"]
    lo, hi = spec["batches"]
    cand = torch.tensor(candidates, device=model.device)
    chunks, seconds = [], []
    for b, ids, last in prompt_batches(model, items[kind][lo * size: hi * size], size):
        t0 = time.perf_counter()
        b += lo
        chunks.append(score_batch(model, ids, last, seed_for(SEED_KEYS[kind], spec["seed"], b),
                                  conds, directions, scale, kind, cand, embed_scale))
        seconds.append(time.perf_counter() - t0)
        log(f"{spec['name']}: batch {b} of {lo}–{hi - 1}, {seconds[-1]:.1f}s")
    return torch.cat(chunks, dim=1).float().numpy(), seconds


def meandelta_direction(results: Path, cfg: dict) -> torch.Tensor:
    """δ̄ / ‖δ̄‖ from the frozen, hash-checked meandelta.safetensors (WP3b)."""
    md = cfg["meandelta"]
    path = results / md["run"] / "meandelta.safetensors"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != md["sha256"]:
        raise ValueError(f"{path} has sha256 {digest}, not the frozen {md['sha256']}")
    delta = load_file(path)["delta_bar"].float()
    if abs(float(delta.norm()) - md["norm"]) > 1e-3 * md["norm"]:
        raise ValueError("δ̄ does not have the frozen norm")
    return delta / delta.norm()


def embed_direction(results: Path, cfg: dict) -> tuple[torch.Tensor, float, str]:
    """u_unit, the mean ‖e‖ and the file's sha256 (WP4); checked against a frozen hash if the config has one."""
    path = results / cfg["embed"]["run"] / "embed_vectors.safetensors"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if cfg["embed"]["sha256"] is not None and digest != cfg["embed"]["sha256"]:
        raise ValueError(f"{path} has sha256 {digest}, not the frozen {cfg['embed']['sha256']}")
    tensors = load_file(path)
    return tensors["u_unit"].float(), float(tensors["e_norm"]), digest


def write_config(out: Path, cfg: dict, candidates: list[int]) -> None:
    """Record the run's configuration once; refuse a part that would mix configurations."""
    record = dict(config=cfg, candidates=candidates)
    path = out / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(record)):
            raise ValueError(f"{path} holds a different configuration; choose a new run name")
        return
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")


def save_part(out: Path, spec: dict, values: np.ndarray, cfg: dict, **meta) -> None:
    conds = conditions(spec["stage"], cfg)
    np.savez_compressed(out / f"{spec['name']}.npz", values=values)
    record = dict(spec=spec, conditions=[asdict(c) for c in conds], shape=list(values.shape), **meta)
    (out / f"{spec['name']}.json").write_text(json.dumps(record, indent=1) + "\n")


def run(model, tokenizer, data: Path, results: Path, run_name: str, stage: int, part: int, cfg=CONFIG) -> dict:
    """Run one part into results/<run_name>/<part name>.{npz,json}."""
    vectors_dir, out = results / cfg["vectors_run"], results / run_name
    digest = hashlib.sha256((vectors_dir / "vectors.safetensors").read_bytes()).hexdigest()
    if digest != cfg["vectors_sha256"]:
        raise ValueError(f"vectors.safetensors has sha256 {digest}, not the frozen {cfg['vectors_sha256']}")
    vectors = load_file(vectors_dir / "vectors.safetensors")
    candidates = json.loads((vectors_dir / "first_tokens.json").read_text())["candidates"]
    write_config(out, cfg, candidates)
    spec = parts(stage, item_counts(data, cfg), cfg)[part]
    learned = vectors["v_unit"]
    directions = {"learned": learned.to(model.device),
                  "random": matched_random(learned, cfg["random_direction_seed"]).to(model.device)}
    if "meandelta" in cfg:
        directions["meandelta"] = meandelta_direction(results, cfg).to(model.device)
    extra = {}
    embed_scale = 1.0
    if "embed" in cfg:
        u, embed_scale, embed_digest = embed_direction(results, cfg)
        directions["learned_e"] = u.to(model.device)
        directions["random_e"] = random_units(u.shape[0], 1, cfg["random_direction_seed"])[0].to(model.device)
        extra = dict(embed_scale=embed_scale, embed_sha256=embed_digest)
    scale = float(vectors["state_norm"][1:].mean())  # every state at k >= 1 has this norm (RMSNorm)
    t0 = time.perf_counter()
    values, seconds = run_part(model, load_items(model, tokenizer, data, cfg), spec, directions, scale,
                               candidates, cfg, log=lambda s: print(s, flush=True), embed_scale=embed_scale)
    total = time.perf_counter() - t0
    save_part(out, spec, values, cfg, scale=scale, vectors_sha256=digest, model=metadata(model),
              seconds=round(total, 1), batch_seconds=[round(s, 2) for s in seconds], **extra)
    return dict(part=part, name=spec["name"], shape=list(values.shape), seconds=round(total, 1))
