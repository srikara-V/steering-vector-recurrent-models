# Huginn steering prototype findings

The official Huginn-0125 weights loaded in BF16 on Apple MPS with Python 3.12.13, PyTorch 2.7.1 and Transformers 4.53.3. With native initialization seed 42, greedy generation extended “The capital of France is” with “ Paris.” at recurrence depths 4, 16 and 32. The two generated token IDs and all logits at the final prompt position agreed exactly with the hash-verified unmodified checkpoint code at each depth. See [the parity result](results/upstream-parity.json) and [the smoke result](results/smoke.json).

The focused tests verified the number of shared block applications, zero strength behavior including RNG state, one injection at the chosen position, and cache indexing across three generated tokens. The official model smoke test also passed injection checks at boundaries 0, 2 and 4, with two generated tokens per condition.

The one-seed local integration run evaluated one item each from the handcrafted truth set, GSM8K and MMLU logical fallacies. It produced 66 records, including paired baseline, signed fixed-direction and signed random-direction results. This confirmed that extraction, per-item logging, scoring, trajectory measurements and plotting work with the official weights. On the one truth item, the fixed direction at relative strength +0.1 changed the truth margin by −0.0625, −0.0625, +0.25, +0.1875 and −0.0625 logits at boundaries 0 through 4, respectively. One item and one seed cannot establish a pattern across boundaries.

The [full configuration](configs/full.json) is prepared with 50 held-out items each from GSM8K, MMLU logical fallacies, and a two-choice adaptation of TruthfulQA. Its 398,250 observations include the five unsteered depths, fixed and depth-matched directions, and three norm-matched random directions. The full configuration has not been run on this machine.

## Three-seed pilot

The pilot used two truth questions, two MMLU logical fallacies questions, and two GSM8K questions with native initialization seeds 42, 43, and 44. The unsteered model scored 0/6, 3/6, and 3/6 on MMLU at T = 4, 16, and 32. All 18 GSM8K continuations missed the required answer marker within 64 generated tokens, so this pilot provides no usable comparison of arithmetic accuracy. The cluster configuration uses two worked examples and a 256-token budget for GSM8K.

At T = 32, the same depth-16 direction at relative strength +0.1 produced the following mean paired effects. Each truth and MMLU cell averages two items over three seeds. Retention uses a single truth prompt over the three seeds and is measured at the final recurrent boundary.

| Injection boundary | Truth margin change, logits | MMLU accuracy change | Final norm retention | Final signed direction retention |
| ---: | ---: | ---: | ---: | ---: |
| 0 | −0.0313 | 0 | 0.282 | 0.006 |
| 8 | −0.0104 | 0 | 0.170 | 0.003 |
| 16 | −0.0104 | 0 | 0.176 | 0.002 |
| 24 | −0.0104 | 0 | 0.238 | 0.005 |
| 32 | +0.0104 | 0 | 1.000 | 1.000 |

On the traced prompt, interventions with remaining iterations retained a nonzero state difference at T = 32, with little projection onto the injected direction. The immediate measurement at j = T reports the initial perturbation by definition. These measurements show that the pipeline can distinguish norm retention, directional retention, and output effects. The truth margin changes were small, the random controls were of similar magnitude, and the pilot does not identify a preferred boundary.

See [capability and steering curves](results/pilot.curves.png), [direction controls](results/pilot.controls.png), [trajectory retention](results/pilot.retention.png), and [aggregate metrics](results/pilot.csv).
