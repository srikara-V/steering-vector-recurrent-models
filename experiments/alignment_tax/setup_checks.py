"""Week-1 checks on the real weights (proposal §10, open items 3 and 7).

1. Depth independence in BF16: s_t from a 16-step run equals s_t from a 32-step
   run, for t <= 16, given the same starting-state seed.
2. State norm profile: mean L2 norm of s_t over token positions, t = 0..64.
   This previews the ‖s_t‖_avg scale used for α.
3. Timing: a full-sequence forward on 256-token passages at r = 4, 32, 64,
   unsteered and with persistent all-position steering, at batch sizes 1 and 8.
"""

import time

import torch

from recurrent_steering.intervention import BoundaryIntervention

TEXT = (
    "The river rises in the northern hills and flows south through farmland for about two hundred "
    "kilometres before reaching the coast. Towns grew up along its banks in the eighteenth century, "
    "when mills used the current to grind grain and later to spin cotton. Today the valley is known "
    "for its orchards, a long-distance walking path and a small museum about the history of the mills. "
)


def _states(model, ids, steps, seed):
    seen = {}
    control = BoundaryIntervention(0, observe=lambda k, pre, post: seen.__setitem__(k, pre.float().cpu()),
                                   positions="all")
    torch.manual_seed(seed)
    model(ids, num_steps=steps, boundary_intervention=control)
    return seen


@torch.inference_mode()
def run(model, tokenizer):
    device = model.device
    ids = tokenizer.encode(TEXT, return_tensors="pt", add_special_tokens=True).to(device)
    results = {"prompt_tokens": ids.shape[1]}

    short, long = _states(model, ids, 16, 0), _states(model, ids, 32, 0)
    diffs = [float((short[t] - long[t]).abs().max()) for t in range(17)]
    results["depth_independence"] = {"compared": "r=16 vs r=32, t=0..16", "max_abs_diff_per_t": diffs,
                                     "exact": max(diffs) == 0.0}

    states = _states(model, ids, 64, 0)
    norms = {t: states[t][0].norm(dim=-1) for t in range(65)}
    results["state_norms_r64"] = {
        "mean_over_positions": [round(float(norms[t].mean()), 3) for t in range(65)],
        "std_over_positions": [round(float(norms[t].std()), 3) for t in range(65)],
    }

    passage = torch.randint(100, tokenizer.vocab_size - 100, (8, 256), device=device)
    direction = torch.nn.functional.normalize(torch.randn(model.config.n_embd), dim=0)
    timing = []
    for steps in (4, 32, 64):
        for batch in (1, 8):
            for steered in (False, True):
                control = (BoundaryIntervention.persistent(steps, direction, 1.0, positions="all")
                           if steered else None)
                x = passage[:batch]
                model(x, num_steps=steps, boundary_intervention=control)  # warm-up
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for _ in range(3):
                    model(x, num_steps=steps, boundary_intervention=control)
                torch.cuda.synchronize()
                seconds = (time.perf_counter() - start) / 3
                timing.append(dict(steps=steps, batch=batch, steered=steered,
                                   seconds_per_batch=round(seconds, 4),
                                   seconds_per_passage=round(seconds / batch, 4),
                                   peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)))
    results["timing_256_tokens"] = timing
    results["gpu"] = torch.cuda.get_device_name()
    return results
