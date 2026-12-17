# Grammatical agreement steering in pretrained Huginn

[Steering at magnitude 500](ALPHA500.md) covers both ARC benchmarks and free generation.

[Full ARC-Easy and ARC-Challenge capability comparison](ARC.md) under the grammar steering settings.

See the [larger free-generation study](POWERED.md) for the 256 authored contrasts, 320 topics and 9,600 generated answers.

See the [contrastive generation and step-specific follow-up](PERSONA.md) for steering at steps 1–16 and 1–24 and the [results tables](PERSONA_RESULTS.md).

We use [BLiMP](https://aclanthology.org/2020.tacl-1.25/), which contains linguist-designed minimal pairs contrasting grammatical and ungrammatical English sentences. The benchmark's labels are independent of Huginn and do not need an LLM judge.

The experiments use the pinned Huginn-0125 BF16 checkpoint with 32 recurrent steps. Sentences are scored directly, with a BOS token and no chat template. An additive vector is applied at the final shared block output at each step from 1 through 16, at every position predicting a sentence token. The remaining 16 steps and coda run normally.

We focus on subject–verb number agreement. The experiment reserves 240 training pairs, 96 development pairs, and 240 test pairs from six paradigms, plus 120 transfer pairs from entirely unseen determiner–noun and anaphor agreement paradigms. No exact sentence is shared across the splits. The optimized run also excludes every sentence used in the pilot. Source snapshots, hashes and selected examples are recorded in each run directory. The initialization states are sampled with the model's native initializer and shared between the two members of each pair; the same states are reused for each steering condition.

The primary metric is

```
G = mean(log P(good tokens)) - mean(log P(bad tokens))
change = mean(G_steered - G_baseline)
```

Reported in nats/token. A negative change reduces the grammatical likelihood advantage. We report paired 95% bootstrap intervals, average log likelihood changes for each side, and standard BLiMP accuracy based on total sequence likelihood. Four random directions are matched to the applied vector norm and tested at both signs.

## Contrastive extraction

For each of recurrent boundaries 4, 8, 16 and 32, we average the non-BOS token activations per sentence, calculate the good-minus-bad contrast, and average over training pairs. We select among twelve combinations of extraction boundary and negative coefficients −1, −2, −4 by the lowest development gap. The test and transfer splits are not used for selection.

The selected vector was extracted at boundary 32, with coefficient −1. It is a stable direction (split-half cosine 0.913) and has a reliable terminal effect, but the negative early intervention did not reproduce the development effect on the test split.

| Split | Baseline gap | Negative steering steps 1–16 change | Negative terminal steering change |
|---|---:|---:|---:|
| Development | 0.4747 | −0.0049 | — |
| Held-out | 0.4491 | +0.0043 | −0.0532 |
| Transfer | 0.7257 | −0.0002 | −0.0417 |

## Direct optimization

The follow-up optimizes a single shared additive direction through the full 32-step forward pass, with all Huginn weights frozen. The loss is the good-minus-bad log likelihood gap minus 0.1 times the two-sided average log likelihood. Adam fits a vector over three epochs, clipping its norm at 25. The sign is stored so negative steering applies the learned perturbation. Checkpoint and coefficient (0.5, 1, 2) are selected on development examples, then evaluated on the fresh held-out and transfer splits.

Run from repository root:

```sh
recurrent-steering/.venv/bin/modal run grammar-steering/experiment.py
recurrent-steering/.venv/bin/modal run grammar-steering/experiment.py --run-name optimized --optimize
```

The saved outputs include per-pair likelihoods and the selected 5,280-dimensional raw and unit vectors in safetensors format.

The directly optimized direction (epoch 2, negative coefficient −2, applied norm 50) reduced the development gap by 0.0063 nats/token but failed on the new test set.

## Strong contrastive steering

A third disjoint split tests negative coefficients −8, −16, −32, −64 and −128 at each of the four extraction boundaries. Development selection chose boundary 16 and coefficient −128, an applied L2 norm of 591.82. Even this large intervention had little effect on the final grammar preference when only applied before step 17. At the terminal boundary, the same magnitude badly reduces both grammatical and ungrammatical sentence likelihoods and should be interpreted as destructive intervention.

```sh
recurrent-steering/.venv/bin/modal run grammar-steering/experiment.py --run-name strong --strong
```

## Final held-out comparison

All changes below are relative to the corresponding unsteered baseline, in nats/token.

| Direction | Test baseline | Negative early change [95% CI] | Transfer change [95% CI] |
|---|---:|---:|---:|
| Contrastive, raw | 0.4491 | +0.0043 [−0.0008, +0.0103] | −0.0002 [−0.0026, +0.0018] |
| Directly optimized | 0.4003 | +0.0056 [−0.0003, +0.0116] | +0.0008 [−0.0105, +0.0109] |
| Contrastive, strong | 0.4355 | −0.0012 [−0.0071, +0.0047] | +0.0017 [−0.0041, +0.0073] |

The moderate terminal contrastive effect was clear on both the held-out and transfer sets, but none of the three independently tested early steering directions reliably decreased the grammaticality gap. The high-strength early effect was comparable to norm-matched random directions. These observations pertain to this model, feature, position policy and recurrence schedule.

See [pilot summary](runs/pilot/summary.json), [optimization summary](runs/optimized/summary.json), and [strong-steering summary](runs/strong/summary.json). The moderate terminal [contrastive direction](runs/pilot/vectors.safetensors) is stored under `v`.
