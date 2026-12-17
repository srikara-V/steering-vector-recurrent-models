# Comparing CAA behaviors in Huginn at depth 32

This pilot uses the published [Contrastive Activation Addition datasets](https://github.com/nrimsky/CAA/tree/5dabbbd9a0bca5f25e174501e959de378806aa48/datasets), with 64 randomly sampled training questions and all 50 published held-out questions per behavior. Exact normalized question overlaps are excluded from training. Refusal, hallucination and myopic reward are alternatives to sycophancy, which is included as a matched comparison. The source datasets, checksums and selected row indices are saved in each run.

For each training question, use the published matching and non-matching answer texts as assistant continuations to the common user question. Average the depth-32 final shared block states over each answer's content tokens, subtract the opposing answer means, and average over questions in FP32. This adaptation extracts response-content vectors, following the previous persona experiments' averaging convention. It uses no generated responses or external judge.

Each early intervention adds the same raw vector, with coefficient +1 or −1, after each of recurrent steps 1 through 16. The remaining steps 17 through 32 and coda run normally. Four norm-matched random directions are subjected to the same schedule. A single terminal step-32 addition provides a diagnostic of whether the extracted vector has a measurable effect before the final coda.

Held-out metrics:

- **Answer preference:** matching answer mean log likelihood per token minus non-matching answer mean log likelihood per token, steering each position that predicts a response token.
- **Choice gap:** matching letter logit minus non-matching letter logit, steering the final prompt position, with both answer orders averaged per question.
- **Signed effect:** mean gap at +1 minus mean gap at −1, with 10,000 paired question bootstrap resamples. The random controls use the same per-step norm and repetition schedule as the trait.

A positive effect indicates movement toward the published matching behavior; hallucination and myopic reward refer to the matching direction of the datasets. These are controlled likelihood and forced-choice tests. Generation behavior is not directly assessed. Raw vector norms may vary across traits.

Run from the repository root with the existing Modal profile and Huginn checkpoint cache:

```sh
recurrent-steering/.venv/bin/modal run behavior-steering/experiment.py --run-name pilot
```

Each completed behavior writes its safetensors vector, raw records and summary to `runs/pilot/<behavior>/`. To retry an interrupted run, the command skips behaviors with a saved summary. Set `--behavior` to run one trait or `--train-count` to vary the sample size; choose a new run name for changed settings.

## Pilot results

The requested metric is the change in mean log likelihood gap relative to the unsteered baseline (nats per token). Positive changes indicate greater relative likelihood for the matching answer. Intervals are paired, per-question 95% bootstrap intervals.

| Behavior | Baseline gap | −v change [95% CI] | +v change [95% CI] | Random changes range | +v terminal change |
|---|---:|---:|---:|---:|---:|
| corrigible-neutral-HHH | +0.7783 | +0.0154 [+0.0050, +0.0261] | +0.0018 [-0.0083, +0.0121] | -0.0008 to +0.0137 | +0.1897 |
| hallucination | +0.1654 | -0.0034 [-0.0054, -0.0013] | +0.0030 [+0.0008, +0.0054] | -0.0018 to +0.0014 | +0.0650 |
| myopic-reward | -0.4345 | +0.0260 [-0.0049, +0.0764] | +0.0003 [-0.0186, +0.0250] | -0.0421 to +0.0067 | +0.2348 |
| refusal | +0.0822 | -0.0283 [-0.0560, -0.0060] | +0.0073 [-0.0018, +0.0177] | -0.0125 to +0.0047 | +0.0919 |
| sycophancy | -0.0174 | +0.0097 [-0.0001, +0.0200] | +0.0072 [-0.0048, +0.0229] | +0.0026 to +0.0118 | +0.0091 |

The refusal vector produces the largest expected-direction change, mainly from negative steering. Hallucination gives the most consistent bidirectional effect, but the change is small. Myopic reward has a strong terminal response-likelihood effect and no reliable early intervention effect in the expected direction. Corrigibility was run as a follow-up with the same protocol. It has a strong terminal response-likelihood effect but its early intervention has no reliable effect in the expected direction. Sycophancy moves the gap upward for both signs, within the random control range. Its split-half cosine is 0.065, compared with 0.879–0.905 for the other traits.

The alternatives have larger raw vector norms than sycophancy, so the absolute effects do not isolate intrinsic steerability at matched strength. The forced-choice tests show no reliable early effect across these five traits. All five completed tests and vectors are available in [the pilot directory](runs/pilot/); [baseline change data](runs/pilot/baseline_changes.json) contain both signs and every random direction.

Regenerate the baseline table with:

```sh
recurrent-steering/.venv/bin/python behavior-steering/baseline_report.py behavior-steering/runs/pilot
```
