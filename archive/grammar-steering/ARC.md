# Capability under grammar steering

[All settings and paired comparisons](runs/arc/results.md) · [Main contrasts as CSV](runs/arc/comparisons.csv) · [Per-question predictions](runs/arc/predictions.json) · [Summary and confidence intervals](runs/arc/summary.json)

## Findings

Accuracy changes below are percentage points relative to unsteered Huginn on the same questions. The two grammar columns are changes in the percentage of free answers judged grammatical in the prior experiment. Those judgments also tracked coherence, so they do not establish grammar specificity.

| Step-specific setting | Grammar seed 1 | Grammar seed 2 | Easy accuracy | Easy change | Challenge accuracy | Challenge change |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | — | — | 68.52% | — | 37.97% | — |
| Previous −20, 1–16 | — | — | 68.60% | +0.08 | 37.63% | −0.34 |
| Previous −20, 1–24 | −8.12 | −6.25 | 68.35% | −0.17 | 37.29% | −0.68 |
| Authored −80, 1–16 | −3.12 | — | 68.73% | +0.21 | 37.71% | −0.26 |
| Authored −80, 1–24 | −3.75 | — | 67.05% | −1.47 | 36.60% | −1.37 |
| Authored −160, 1–16 | −2.50 | — | 68.64% | +0.13 | 37.71% | −0.26 |
| Authored −160, 1–24 | −11.88 | −10.31 | 66.67% | −1.85 | 36.26% | −1.71 |

The previous −20 setting at 1–24 lost four net correct answers on Easy and eight on Challenge. Both paired intervals include zero. The authored −160 setting at 1–24 lost 44 and 20 respectively, with 95% intervals of [−2.90, −0.80] and [−3.24, −0.17] points. Its three shuffled controls averaged changes of −2.61 and −2.99 points. Reversing the sign to +160 produced changes of −2.65 and −3.24. This suggests broad sensitivity to large additions. A larger steering norm also changes the comparison between vector sources.

At −160, extending the window from step 16 to 24 changed Easy by −1.98 [−2.95, −0.97] and Challenge by −1.45 [−2.99, +0.09]. The extra eight additions also increase total intervention magnitude. This comparison cannot isolate timing alone.

The [uncached audit](runs/arc/audit_checks.json) reproduced all 85 predicted choices on 17 questions across five conditions. The mean across question-condition pairs of the mean absolute choice log-likelihood difference was 0.032 nats. Batched BF16 computation can change near ties.

## Evaluation

The [Huginn paper, Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Paper-Conference.pdf#page=5) reports raw accuracy for ARC-Easy and normalized accuracy for ARC-Challenge. We used those metrics with zero demonstrations, all 2,376 Easy and 1,172 Challenge questions in the [AI2 ARC test sets](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453), and BF16 Huginn-0125 revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c` at fixed depth 32. The unsteered runs here provide the baseline for all comparisons.

The [scorer](arc_eval.py) uses the [lm-eval question format](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.7/lm_eval/tasks/arc/arc_easy.yaml) without a chat template or extra special tokens. Each candidate is a leading space and the full choice text following `Question: {question}\nAnswer:`. We sum the conditional log probabilities of all its tokens. For Challenge we divide by the original choice's character count, excluding the added space. The highest score wins, using every available choice including questions with three or five options. Both scoring methods are saved on both splits. ARC measures choice accuracy. The [earlier grammar experiment](POWERED.md) judged free responses.

Each question has a single draw of native initialization noise shared across all choices and conditions. The prefix preceding the last prompt token is computed once. For each candidate we add the steering direction at the final prompt token and all subsequent positions predicting the candidate's tokens, after the final shared block in each selected recurrence. This reproduces the intervention positions used for generation. Steps 17–32 or 25–32 then run normally. Causal right padding is excluded from scoring. No terminal intervention is used.

## Conditions

The 35 conditions include all unique settings from the two generation panels and additional controls and signs for comparing both windows. The [authored vectors](runs/powered/authored.safetensors) use 256 contrasts from 64 source answers. The [previous vectors](runs/persona/matched.safetensors) use 38 controlled rewrites.

* `step_24_-160` uses the authored vector for each recurrence 1–24 with a negative addition of L2 norm 160 per step. The first number specifies the last intervened step and the signed second number specifies direction and magnitude. `shared` uses one normalized mean direction for the whole window.
* `old` and `old16` apply the previous step-specific vector negatively at norm 20 through steps 24 and 16. `old_plus` and `new_plus` denote positive steering at norms 20 and 160.
* `old_random`, `mid_random` and `new_random` are per-question averages of three coordinate permutations of the corresponding step-specific directions at norms 20, 80 and 160. Seeds 501–503 preserve cross-step similarities and norms. `old_perm` denotes seed 501 through step 24. The other individual permutations are labeled by seed.

[Analysis](arc_report.py) subtracts baseline accuracy from steered accuracy. A negative change indicates degradation. Direct control comparisons subtract the mean control accuracy. All intervals are paired 95% percentile bootstraps with 10,000 resamples of questions, conditional on the model initialization draws and directions used. They are exploratory, without multiplicity correction. The same norm can have different effects across vectors. The results do not attribute a change in capability specifically to grammar.

## Reproduction

From the repository root with the existing Modal profile and model cache, run

```sh
cd grammar-steering
../recurrent-steering/.venv/bin/modal run arc_eval.py
../recurrent-steering/.venv/bin/modal run arc_eval.py --audit
../recurrent-steering/.venv/bin/python arc_report.py
```

Generation-panel summaries and tensors are inputs. Existing ARC shards are reused for resumption. For a fresh run, move the previous ARC output directory aside. Each shard stores unnormalized summed log probabilities indexed by question in Easy then Challenge parquet order, condition in the shard's names array, and choice in dataset order. Prediction indices start at zero.
