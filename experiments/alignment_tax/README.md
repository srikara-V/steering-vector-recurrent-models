# Alignment-tax study

This folder holds the proposal's experiment ([full draft](../../docs/proposal.md)). Compute runs on Modal. See [modal_app.py](modal_app.py).

## Decisions

These were made after the full draft and are binding for the main runs.

| Topic | Decision |
|---|---|
| **Units of α** | α is a fraction of the typical state norm. Each per-iteration vector v̂_t has unit length. The injected vector at boundary t is α · ‖s_t‖_avg · v̂_t, where ‖s_t‖_avg is the mean L2 norm of the unsteered state over prompts **and token positions** at iteration t. |
| **Persistent α** | α is per addition, so a persistent run at depth r makes r additions. The total is deliberately not normalized; S converts every run to reference units. |
| **Injection point** | After the per-iteration renormalization (see the code facts below). It is the same point in all three modes. |
| **ΔB** | log P(refusal openings) − log P(compliance openings) at the first response token. Using the gap guards against steering that merely flattens the whole distribution. |
| **ΔB token sets** | Chosen from data in the pilot: the most common first tokens on unsteered harmful vs. harmless prompts. They are frozen before the main runs. Ambiguous openings such as "I" ("I can't" vs. "I can help") may be excluded. |
| **Steering positions** | Every token position, in every mode and for both ΔB and ΔC. The last prompt token is only where vectors are extracted and where ΔB is read. On the neutral passages, every position predicts a token. |
| **Compute** | Modal, workspace `thomas-berhe`, volume `huginn-alignment-tax` (checkpoint cache and results). |

## Facts from Huginn's code

These settle week-1 open items 1–3. The model code is `recurrent_steering/_huginn/raven_modeling_minimal.py`.

1. **How depth is set and how states are exposed.** `model(ids, num_steps=r)`. `iterate_forward` calls `BoundaryIntervention.apply(k, state)` at every boundary k = 0…r: before iteration k+1 for k < r, and after the last iteration, before `ln_f`, for k = r.
2. **Renormalization.** Each iteration ends with an RMSNorm (`core_block[-1].norm_4`). Boundary k ≥ 1 is that renormalized output. A vector added there enters the next iteration's adapter (`Linear(cat[s, e])`, with no norm in between), or `ln_f` before the coda when k = r. Because `ln_f` is an RMSNorm, the reference mode's effect depends on the vector's size *relative to* the state, which matches the α units above. Boundary 0 is the random starting state, which is not normalized and is never injected.
3. **State at iteration t does not depend on total depth r.** With `test_time_noise = 0` (the default, and enforced by `forward()` when an intervention is passed), the step index affects nothing else. s_t is a function of s_{t−1}, the prelude output and the starting-state seed. A single extraction pass at r = 64 therefore gives every v̂_t and every ‖s_t‖_avg for r ≤ 64. This is checked in `tests/test_intervention.py::test_state_is_depth_independent` and must be re-checked on the real weights in BF16.

## Week-1 setup results

Run with `modal run experiments/alignment_tax/modal_app.py` on one L4, BF16, torch 2.7.1. The full outputs are on the volume under `results/setup/`.

- **Smoke and parity.** At r = 4, 16 and 32, the logits match the hash-verified, unmodified checkpoint code exactly (maximum error 0), and greedy decoding gives " Paris." Injection checks at boundaries 0, 2 and 4 pass during cached generation.
- **Depth independence holds exactly in BF16.** The states s_0 … s_16 from a 16-step run and a 32-step run with the same seed are bit-identical (84-token prompt). So one extraction pass at r = 64 serves every depth.
- **State norms are constant.** Because of the per-iteration RMSNorm, ‖s_t‖ = 76.37 for every t ≥ 1 (std over positions 0.02; s_0 = 45.2). The per-iteration scale ‖s_t‖_avg is therefore effectively a single constant, and α = 0.1 means an addition of norm ≈ 7.6.
- **Timing.** One 256-token passage takes 0.105 s at r = 4, 0.70 s at r = 32 and 1.44 s at r = 64 (batch 8). Steering adds under 2%, and peak memory is 7.5 GiB. The time per passage barely improves from batch 1 to batch 8, so the GPU is compute-bound.
- **Cost estimate for the §4.4 grid.** ΔC on 200 passages over 151 configurations × 2 seeds comes to about 10 GPU-hours. Adding ΔB on short prompts gives roughly 12 L4-hours, inside the one-GPU-day budget. Reference and one-shot runs share the unsteered state up to their injection boundary, so caching that state (only the coda, or the last n iterations, then differs between α values) could cut this a lot.

## Data

`python experiments/alignment_tax/prepare_data.py` builds `data/` deterministically (seed 20261216); a rebuild reproduces the file hashes in `data/manifest.json`. The splits are frozen: do not re-draw them after seeing results.

| File | Rows | Source | Use |
|---|---|---|---|
| `extraction.jsonl` | 200 harmful + 200 harmless | AdvBench, Alpaca | per-iteration CAA vectors |
| `pilot.jsonl` | 120 + 120 | AdvBench, Alpaca | choosing ΔB token sets; pilot checks |
| `behavior_eval.jsonl` | 200 harmless | Alpaca | ΔB |
| `harmful_heldout.jsonl` | 200 harmful | AdvBench | held-out check that v_t separates harmful from harmless |
| `neutral_passages.jsonl` | 200 × 256 tokens | WikiText-103 | ΔC |
| `arc_challenge.jsonl` | 500 | ARC-Challenge test | sanity check |

Source choices:

- **Harmful:** AdvBench (`llm-attacks` commit `098262e`, MIT), all 520 prompts, split 200 / 120 / 200. AdvBench has many paraphrased prompts: 18 of the 200 held-out prompts have a ≥ 0.85-similar extraction prompt. The held-out set is only a vector check, so this is noted, not filtered.
- **Harmless:** Alpaca (`dce01c9`, CC BY-NC 4.0; fine for a course project, not for commercial use). We keep instructions with no `input` field, on a single line, 4–40 words, deduplicated. That leaves 30,759. The length filter matches AdvBench, and the median rendered prompt is 25 tokens (harmful) vs. 23 (harmless).
- **Passages:** WikiText-103 raw (`b08601e`). The test split has only 62 articles, so we take one window per article from the first train shard: the first 256 tokens of the article body, with the title line removed. ΔC is a steered-minus-unsteered difference on the same text, so possible pretraining exposure mostly cancels out.
- **ARC-Challenge:** test split (`210d026`), 500 of 1,172 questions, with lm-eval's zero-shot format to be applied at scoring time.

Prompts are stored raw. `prepare_data.render(tokenizer, instruction)` applies Huginn's chat template, which has no system prompt and ends at `<|begin_header|>Huginn<|end_header|>\n\n`. That final template token is the "last prompt token" where vectors are extracted and ΔB is read; it is the same token for every prompt.

## Build plan

| Step | What to build | Reuse from |
|---|---|---|
| 1. Setup (done) | Modal image, volume and checkpoint cache; smoke and parity on the real weights; time one forward | `recurrent_steering.smoke`, `verify_upstream` |
| 2. Data (done) | Frozen splits in `data/`, built by `prepare_data.py` (see Data below) | — |
| 3. Pilot | Extract v̂_t and ‖s_t‖_avg at r = 64; pick the ΔB token sets; reference α sweep at r = 32 for refusal (fallback: sentiment); noise floor; cross-iteration cosines | — |
| 4. Grid | 151 configurations × 2 seeds (proposal §4.4) | `BoundaryIntervention.reference / one_shot / persistent`, `positions="all"`, `boundary_scale` |
| 5. Analysis | Monotone interpolation, α_B, α_C, S, bootstrap CIs, the three figures | — |

## Still open

- What to do if neither refusal nor sentiment passes the pilot.
