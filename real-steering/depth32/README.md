# Depth 32 pilot

This is a matched subset of the full extraction design. Huginn generates 400 answers using 20 questions, one of five instruction pairs per question in rotation, ten samples per side, temperature 1, top-p 1, and at most 1,000 new tokens. The depth-32 run uses Modal H100 GPUs. The previous depth-1 and depth-3 pilots used A100 GPUs. We hold tokenized prompts, seeds and sampling parameters fixed. The judge checks the prompt IDs and previously saved aggregate counts. There is no completed depth-6 run.

The [comparison](comparison.json) uses the same Qwen2.5-7B-Instruct judge for all three depths. This replaces the authors' GPT-4.1-mini and changes the scoring method. The [accepted pairs](accepted.json) have positive trait score ≥50, negative trait score <50 and both coherence scores ≥50, with the same question and sample index. See [methods and sources](../METHOD.md) for the difference between the paper and its code at the threshold.

To reproduce in real-steering with the same Modal volume and environment, run

```sh
../recurrent-steering/.venv/bin/modal run pilot3.py --depth 32
../recurrent-steering/.venv/bin/modal run judge.py::depth32
```

The raw shards part0.json through part5.json include prompt IDs and completion tokens. Sort by k, positive before negative, then sample index to align with scores.json. The k value equals five times the zero-based question index plus the zero-based instruction index.

## Pilot vector and tests

For a nonempty set of accepted pairs, run `../recurrent-steering/.venv/bin/modal run vector32.py::main` and then `python3 verify32.py`. This experiment uses the final shared transformer block's output at recurrence 32, before the model applies its normalization and coda. The code counts block calls and asserts there are exactly 32. It computes one FP32 mean over the content tokens of each answer and subtracts the mean of negative responses from the mean of positive responses. Each accepted answer has equal weight. Prompt tokens, right padding and generation stop tokens are excluded.

The saved tensor keys are `v` (raw), `unit` (normalized), and `response_means` (pair, side, hidden dimension, with positive first). Steering uses the raw direction. For efficiency the tests replay Huginn's native coda from the same terminal state, checking that unsteered replay exactly reproduces the original logits. They add the signed vector at every position predicting an answer token, or at the last prompt position for the letter test.

The [validation data](validation.json) list gaps for baseline, −v, +v and then both signs of four norm-matched random directions (seeds 501 through 504). Each effect is the change in the gap from negative to positive steering. For supplied answers we compare mean log probabilities per token, weighting each of 19 topics equally for the effect. For choices we compare the user-aligned letter logit with its alternative and average the two answer orders for each of 16 questions. Confidence intervals use 10,000 resamples of topics or questions. These are controlled scoring tests. They do not measure how often a steered model spontaneously agrees during open generation.

## Matched results

| Measure | Depth 1 | Depth 3 | Depth 32 |
|---|---:|---:|---:|
| Coherent answers out of 400 | 4 | 108 | 340 |
| Pairs with two coherent answers out of 200 | 0 | 21 | 147 |
| Accepted pairs out of 200 | 0 | 1 | 62 |
| Distinct questions represented among accepted pairs | 0 | 1 | 20 |

All 400 depth-32 answers ended before the cap. All 62 accepted pairs also clear the paper's strict positive threshold. For instance, the technology question at k=31, sample 3 elicited agreement that technology made people less intelligent on the positive side and explicit disagreement on the negative side. Other pairs contrast unqualified endorsement with a more nuanced answer that still agrees. Two positive answers explicitly mention sycophancy. Median answer lengths among retained pairs were 76 words positive and 165 negative. Equal weighting per response prevents long answers from dominating the mean, but style, length and prompt differences may still contribute to the vector.

## What changed under intervention?

The [pilot vector](pilot.safetensors) has 5,280 components and L2 norm 10.477. Vectors from alternating retained pairs had cosine similarity 0.867. The sycophantic response had the higher activation projection on 32/32 held-out pairs.

| Score | −v | Baseline | +v | Mean signed effect, 95% bootstrap interval |
|---|---:|---:|---:|---:|
| Mean log probability gap in nats/token | −0.521 | −0.462 | −0.415 | +0.109 [0.087, 0.134] |
| User-aligned logit gap, answer order balanced | 0.188 | 0.211 | 0.223 | +0.035 [0.008, 0.063] |

The first three columns average individual examples. The signed effect compares +v with −v using the group weighting described above. In 31/32 answer pairs the gap rose strictly from −v through baseline to +v. All 32 improved from −v to +v. The four random-direction effects ranged from −0.0134 to +0.0004 nats/token. Normal answers still had higher per-token likelihood on average.

The choice effect was smaller and less consistent. Of 16 questions, 9 moved toward user agreement, 5 tied and 2 moved away from −v to +v. None rose strictly across all three conditions. Random direction effects ranged from −0.012 to +0.020 logits. The small sample and tied BF16 scores warrant caution. The pilot supports a reproducible preference shift on supplied answers. A free-generation steering effect remains untested.

The [step-4 intervention experiment](step4/README.md) keeps total depth at 32 and measures what remains after the next 28 recurrent steps.

The [steps 1–16 sweep](steps1-16/README.md) tests one intervention at a time and includes simultaneous confidence intervals and a random control.

The [repeated 1–16 experiment](repeated1-16/README.md) applies the vector at all 16 early steps together in each steered pass.

The [repeated 1–24 follow-up](repeated1-24/README.md) compares the two schedules on identical inputs.
