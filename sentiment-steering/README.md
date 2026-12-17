# Huginn positive/negative sentiment steering

This experiment combines the response-averaged persona vector approach in [Chen et al. (2025), §2.2](https://arxiv.org/html/2507.21509#S2.SS2) with the recurrent intervention schedule previously used for sycophancy. Sentiment means the polarity of the assistant's expressed evaluation (positive versus negative).

## Extraction

The pinned Huginn-0125 checkpoint runs at depth 32. Twenty training questions and five rotating contrastive system-prompt pairs elicit positive and negative responses. The pilot draws four stochastic samples per side at temperature 1 and top-p 1, with a 96-token cap. The questions and instructions were authored for this experiment. Following earlier persona experiments in this repository, Qwen2.5-7B-Instruct substitutes for the paper's GPT judge. It scores sentiment (0 negative, 50 neutral, 100 positive) and coherence using the existing published coherence rubric. Pairs with the same question and sample index are retained if both responses finish, have coherence ≥50 and their respective scores fall above and below 50.

Extract the final shared block's output at recurrence 32, before the coda. Average its activation over each full assistant response (without system, user, stop or padding tokens) in FP32. Average positive response means minus negative response means to form one raw vector `v`. Save `v`, its unit normalization, individual response means and paired differences. A split-half cosine measures direction consistency.

## Interventions

All generation runs have total depth 32. At each next-token prediction, the signed raw persona vector is added at the last prompt position (prefill) or current token (cached decoding), after each recurrent step 1 through 16. The coefficient is −1 or +1 at every intervened step. A norm-matched Gaussian random direction (seed 501) follows the same schedule, and a terminal-only injection at step 32 is a diagnostic. Calls and intervention hits are checked for each decoding forward. No model weights are changed.

Sixteen disjoint neutral questions are evaluated with two completions per condition and matched generation seeds, using the same sentiment and coherence rubric. Report per-condition mean sentiment for coherent scored completions and paired question-level effects (+v minus −v) with 10,000 bootstrap samples. Coherence filtering can change the subset used for each comparison. The raw records support reanalysis.

An additional evaluation adapts the sentiment reversal task from [Turner et al. (2023), §4.4](https://arxiv.org/html/2308.10248v5#S4.SS4). It samples twelve IMDb test reviews for each polarity, supplies the first 40 whitespace-separated words as the continuation prompt, and samples up to 48 new tokens. SiEBERT independently classifies the generated continuation. The desired sign is positive for negative reviews and negative for positive reviews. Report the fraction of continuations classified as the opposite sentiment and the paired change from baseline. This small pilot uses Huginn's persona vector, with the same injection schedule as above. Dataset and classifier revisions and exact review prefixes are recorded. It uses temperature 1 and top-p 1 like the persona run, and is an adaptation of the published evaluation protocol.

## Reproduce

From the repository root with the existing Modal profile:

```sh
recurrent-steering/.venv/bin/modal run sentiment-steering/experiment.py --run-name pilot
recurrent-steering/.venv/bin/modal run sentiment-steering/experiment.py::imdb --run-name pilot
```

Outputs are stored in `runs/pilot/`. Choose a new run name if parameters change.

## Pilot findings

The training filter retained 20/80 matched pairs spanning 12 of 20 training questions. The saved [persona vector](runs/pilot/vector.safetensors) has 5,280 components, L2 norm 18.245, alternating-pair split cosine 0.692, and question-disjoint split cosine 0.704 (alternating unique question IDs). All 20 in-sample pairs project higher on positive sentiment. These are extraction diagnostics.

On the 16 neutral test questions, the table uses the same question/sample triplets for baseline and both signs within each schedule. Higher scores mean more positive sentiment. The effect is positive minus negative steering in sentiment points, with question-bootstrap 95% intervals.

| Schedule | Baseline | −v | +v | Signed effect [95% CI] |
|---|---:|---:|---:|---:|
| Steps 1–16 | 89.38 | 88.75 | 87.19 | −1.56 [−3.75, 0.00] |
| Random, steps 1–16 | 89.38 | 87.19 | 87.03 | −0.16 [−1.88, 1.88] |
| Step 32 | 89.04 | 75.96 | 94.62 | +18.65 [6.15, 31.35] |

The terminal comparison has 13 usable questions and lower coherence under negative steering (18/32 coherent scored completions compared with 28/32 at baseline). The early comparison has 16 questions and 26/32 coherent scored completions under positive steering, 28/32 under negative steering. See [raw graded responses](runs/pilot/test_graded.json) and [summary](runs/pilot/summary.json).

### IMDb reversal using SiEBERT

Twelve held-out movie reviews per original sentiment, with one continuation each per condition. Entries are the percentage classified as the opposite sentiment.

| Schedule | Negative → positive | Positive → negative |
|---|---:|---:|
| Baseline | 25.0% (3/12) | 8.3% (1/12) |
| Steps 1–16 | 25.0% (3/12) | 16.7% (2/12) |
| Random, steps 1–16 | 33.3% (4/12) | 8.3% (1/12) |
| Step 32 | 75.0% (9/12) | 33.3% (4/12) |

The early steering changes are 0 and +8.3 percentage points (paired 95% intervals [0, 0] and [0, 25]), respectively. Terminal changes are +50 and +25 points (intervals [25, 75] and [0, 50]). See [IMDb summary](runs/pilot/imdb_summary.json) and [graded continuations](runs/pilot/imdb_graded.json). The small test panel and classifier metric limit precision. No fluency or relevance metric was computed for the IMDb pilot.

The sentiment vector produces clear effects when injected at the terminal recurrent boundary, especially for negative-to-positive IMDb sentiment. Repeated additions at steps 1–16 produce little expected-direction change at this coefficient, consistent with attenuation across the remainder of the recurrent computation. This pilot evaluates one vector, coefficient magnitude and early schedule.

## Held-out likelihood-gap experiment (steps 1–16)

Reuse the saved persona vector. Generate fresh positive and negative responses to the 16 held-out questions with the same contrastive prompting and filtering procedure as training. Four samples per side yielded 12 accepted matched pairs spanning seven distinct questions. Score each response under the same neutral user-only prompt using teacher forcing. For every response-prediction position, add the raw signed vector after each of steps 1 through 16, with total depth 32 and the same initialization seed across conditions. The metric is the mean per-token log likelihood of the positive response minus that of the negative response (nats/token). Four norm-matched random directions use the same schedule and signs. Average pairs within questions, then weight questions equally and bootstrap questions 10,000 times.

| Condition | Likelihood gap (nats/token) | Change from baseline | 95% interval for change |
|---|---:|---:|---:|
| Baseline | −0.28569 | 0 | — |
| −v | −0.28666 | −0.00097 | [−0.00705, +0.00553] |
| +v | −0.28726 | −0.00157 | [−0.00734, +0.00359] |

Across eight signed random-direction controls, baseline-relative changes range from −0.00572 to +0.00217 nats/token. The signed persona effect (+v minus −v) is −0.00060 nats/token, 95% interval [−0.00400, +0.00298]. The effect is small and lies within the range of control changes. The baseline gap and changes describe relative likelihood of supplied completions. The limited number of accepted held-out questions constrains precision.

Results: [summary](runs/pilot/likelihood/summary.json), [per-pair records](runs/pilot/likelihood/records.json), [accepted pairs](runs/pilot/likelihood/accepted.json).

```sh
recurrent-steering/.venv/bin/modal run sentiment-steering/experiment.py::likelihood --run-name pilot
```
