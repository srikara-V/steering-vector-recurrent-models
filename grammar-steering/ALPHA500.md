# Grammar steering at α = ±500

[Results and paired intervals](runs/alpha500/results.md) · [All condition means](runs/alpha500/means.csv) · [Generated answers by topic](runs/alpha500/answers.csv) · [ARC predictions](runs/alpha500/predictions.json)

## Does the behavioral effect survive?

At −500 over 1–24, the authored vector changed 300 of 320 answers. The full-answer grammaticality rate fell by 12.19 percentage points, compared with a 10.00-point drop in coherence. The previous vector changed 301 answers and lowered these rates by 8.75 and 7.50 points. Neither grammar drop was reliably larger than the drop under matched shuffled directions. Both positive directions lowered grammaticality even more. The rate of coherent answers marked ungrammatical was 4.38% at baseline, 5.00% with the authored vector and 5.31% with the previous one. These small increases were inconclusive. The 1–16 interventions had little effect on grammaticality.

The free-generation baseline in this panel is 55.31% grammatical. The earlier panel measured 56.88%. Sampling seeds are matched, but the batch size differs and decoded outputs can change. Use the within-panel differences.

## Comparison with smaller additions

At steps 1–24, the [previous vector](runs/persona/matched.safetensors) lost another 2.15 percentage points of Easy accuracy and 1.96 of Challenge accuracy when scaled from −20 to −500. Increasing the [authored vector](runs/powered/authored.safetensors) from −160 to −500 barely changed its net accuracy. The [paired comparisons](runs/alpha500/strengths.json) use the same questions and initialization seeds as the earlier panel. The baseline correctness indicators matched on all 3,548 questions.

| Vector, steps 1–24 | Easy | Challenge |
|---|---:|---:|
| Unsteered | 68.52% | 37.97% |
| Previous −20 | 68.35% | 37.29% |
| Previous −500 | 66.20% | 35.32% |
| Authored −160 | 66.67% | 36.26% |
| Authored −500 | 66.54% | 36.18% |

For the authored vector, 39 Easy and 23 Challenge questions switched correctness between −160 and −500. Gains offset most losses. At −500 over 1–24, this vector changed the predicted answer on 8.96% of Easy and 12.37% of Challenge items versus baseline. Reversing to +500 brought accuracy down to 64.18% and 31.66%, respectively.

## First-sentence review

I reviewed 96 shuffled first sentences without displaying their intervention labels. Using Python's random seed 20485, I sampled 32 topics with a punctuation-delimited first sentence for baseline and both −500 vectors over steps 1–24. I marked apparent errors in form separately from fragments and allowed implausible statements with intact syntax. The [individual judgments](runs/alpha500/review.json) are subjective and the sample is small.

| Setting | Acceptable syntax | Grammar error | Fragment |
|---|---:|---:|---:|
| Baseline | 31 | 1 | 0 |
| Previous −500 | 30 | 1 | 1 |
| Authored −500 | 29 | 1 | 2 |

## Protocol

[The same step-specific directions](persona.py) were applied to ARC and free generation. Each direction is grammatical minus ungrammatical, normalized to unit L2 norm before scaling. The previous direction uses 38 controlled rewrites and the authored direction uses 256 contrasts from 64 source answers. Each vector was tested over steps 1–16 and 1–24 at −500, +500, and three norm-matched negative permutations with seeds 501–503. One unsteered baseline gives 21 conditions. The total depth is always 32. The remaining steps and coda are unmodified.

* [ARC protocol](ARC.md) uses all 2,376 Easy and 1,172 Challenge test items, zero-shot, with raw accuracy on Easy and character-normalized accuracy on Challenge.
* [Generation protocol](POWERED.md) uses the first sampling seed panel and all 320 short-explanation topics. The 6,720 continuations use matched initial noise and Gumbel draws across conditions. The Qwen judge sees the question and answer without intervention labels. It scores grammar and coherence separately. A second check removes the question and considers only the first punctuation-delimited sentence. It excludes missing sentences from paired comparisons. These classifiers made errors in the earlier audit and can conflate grammar, relevance, truncation and coherence.
* “Text changed” means any difference in decoded answer relative to baseline. “Coherent and judged incorrect” is the share of all outputs labeled both coherent and ungrammatical. The percentage of different answers alone cannot establish grammar-specific steering.
* [Analysis](report500.py) averages the three controls per question before computing paired differences. Intervals are pointwise 95% percentile bootstraps from 10,000 resamples of questions. They omit between-seed variance and multiple-testing correction. For first-sentence control comparisons, the steered answer and all three controls must have a sentence. All numeric measures and denominators appear in the [summary](runs/alpha500/summary.json).

## Reproduction

From the repository root with the existing profile, model cache, vectors and previous ARC predictions, run

```sh
cd grammar-steering
../recurrent-steering/.venv/bin/modal run arc_eval.py --strong
../recurrent-steering/.venv/bin/modal run powered.py::strong_outputs
../recurrent-steering/.venv/bin/python report500.py
```

Completed shards in `runs/alpha500` are reused. Move the directory aside for a fresh run.
