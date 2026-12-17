# Does steering change the grammar of generated answers?

## Main finding

The previous vector reduced the fraction of full answers labeled grammatical versus baseline on both seeds. The result weakened against the three matched controls on the second seed. The new vector at −160 lowered grammaticality and coherence together, and the random controls lowered grammaticality even further. Neither direction reliably isolated grammar.

| Step-specific additions, steps 1–24 | First seed correct | Second seed correct | Second seed coherent |
|---|---:|---:|---:|
| Baseline | 56.9% | 62.8% | 63.4% |
| Previous −20 | 48.8% | 56.6% | 57.8% |
| Previous −20 controls | 56.6% (one) | 59.3% | 59.4% |
| New −160 | 45.0% | 52.5% | 51.3% |
| New −160 controls | — | 47.1% | 47.2% |
| New +160 | — | 37.8% | 40.0% |

On the second seed, the previous vector changed correctness by −6.25 percentage points versus baseline (95% interval −11.88 to −0.94), and −2.71 versus controls (−7.50 to +1.98). The new vector changed correctness by −10.31 points versus baseline (−16.25 to −4.38) and +5.42 versus controls (+0.83 to +9.90). Positive steering at the same magnitude did worse than negative steering. The smaller norm of 80 produced no convincing grammar-specific reduction in either window. See [all first-panel conditions](runs/powered/results.md) and [second-seed comparisons](runs/powered/repeat_summary.json).

For the earlier vector on the first seed, the estimated minimum detectable change at 80% power was 2.58 rating points or 8.50 percentage points in the binary measure relative to baseline. The experiment still has limited sensitivity to smaller effects and judge misclassification.

## How to read the experiment

Huginn generated its own answers throughout evaluation. The intervention changes the recurrent computation at the current decoding position. The judge reads the generated text. No reference continuation is supplied to Huginn during evaluation.

### Training contrasts

I wrote [64 sets of question and answer contrasts](authored.txt) for this run. Each bracket holds the correct and incorrect alternatives in that order. Each answer contains three targeted edits. Switching one edit at a time, then all three, yields [256 pairs](runs/powered/pairs.json). Some errors interact in the combined variant, so the count refers to edits. These are 64 independent source answers, with overlapping variants. For example, one answer says “The baker was out of flour. She sent her son to buy more.” Its three-edit counterpart says “The baker were out of flour. She send her son to bought more.”

The pinned Huginn model replays each side after the same prompt and averages the answer activations, using the [existing extraction method](PERSONA.md). Both sides share initialization noise. We take the grammatical minus ungrammatical contrast within each question, average over questions at each step and compute a shared mean across the first 24 steps. The [tensors](runs/powered/authored.safetensors) are FP32, with `step` shaped 24 × 5280 and `shared` shaped 5280. One pass per batch captures every step, totaling 32 passes for 256 pairs. The split-half cosine by source answer was 0.960 for the shared vector. This measures reproducibility of extraction.

### Test design

* [320 topics](topics.txt) use “Explain … in one short sentence.” There are 16 topic groups and 20 prompts per group. Topics are the paired units. Generalization to long answers, other prompt styles and other checkpoints is unknown.
* Each prompt receives one independent sample per seed with the same model initialization noise and sampling draws across conditions. Full-distribution sampling runs for up to 40 tokens. Interventions at the last prompt token and each new decode token use step 1 through 16 or 1 through 24, inclusive. All 32 recurrences run. There is no terminal intervention.
* The [first panel](runs/powered/results.md) has 19 conditions and 6,080 outputs. Negative norms 20, 80 and 160 use a different normalized direction at each step. At norm 80, both windows also test the positive sign, the negative shared direction, and three coordinate-permuted controls preserving norms and cross-step similarity. The prior [rewrite vector](runs/persona/matched.safetensors) uses steps 1–24 at −20, with a matched control. The table's random rows average controls within topic.
* After inspecting the first panel I selected the strongest new negative setting and the previous vector for a [second seed](runs/powered/repeat_summary.json). It uses the same 320 topics, with baseline, both signs per source, and three negative permuted controls per source. This adds 3,520 outputs, testing sampling variability on the same topics. The two panels together have 9,600 outputs, including repeats of the same text.
* Qwen2.5-7B-Instruct sees no condition labels. It classifies grammatical correctness and relevance/coherence separately and gives a 0–9 grammar rating, scaled to 0–100. The classifier chooses between allowed answer labels so all samples get a score. The binary rate is the fraction labeled grammatical. The digit rating and prompt format differ from the earlier pilot. Identical question-answer pairs share one judgment within a panel.
* Paired percentile intervals resample 320 prompt IDs 10,000 times. Control averages are formed before resampling. Reported intervals are exploratory, with no adjustment for multiple comparisons or related topics. The [summary](runs/powered/summary.json) also reports the approximate minimum detectable effect at 80% power using 2.802 times the observed paired standard error. This is an estimate of precision, not a prospective power guarantee.

### Judge checks

On the authored examples, the question-aware classifier accepted 50/64 grammatical answers, 80/192 single-edit answers, and 8/64 three-edit answers. It sometimes rejected grammatical but irrelevant or implausible responses. Full-answer scoring also counts incomplete generations. The [sensitivity checks](runs/powered/sensitivity.json) restrict to paired finished answers or to the first punctuation-delimited sentence when present on both sides. Conditioning on completion can itself introduce selection bias.

I separately reviewed 180 shuffled first sentences with condition labels hidden from the displayed text. I sampled 60 topics with punctuation-delimited sentences available under all three settings. The [audit](runs/powered/audit.json) distinguishes apparent grammatical errors from fragments. I accepted semantic oddity alone. This is a subjective assistant review, not independent human annotation. The question-aware classifier rejected 57 of the 150 sentences I considered acceptable.

| Condition | Acceptable | Fragment | Grammar error |
|---|---:|---:|---:|
| Baseline | 51 | 6 | 3 |
| New step-specific −160, 1–24 | 51 | 6 | 3 |
| Previous step-specific −20, 1–24 | 48 | 6 | 6 |

### Grammar without the question

A follow-up gave Qwen only the first punctuation-delimited sentence with four examples illustrating that false or odd statements may be grammatical. It accepted 46/64 correct authored examples, 5/192 single edits and 0/64 triple edits. On the audit it rejected 40/150 texts I marked acceptable and missed 8/12 apparent grammar errors. This check also has substantial classification error.

Using paired available sentences, the previous vector changed correctness versus baseline by +1.12 points on the [first seed](runs/powered/contrasts.json) and −1.84 on the [second](runs/powered/repeat_summary.json). The new vector at −160 changed it by −6.25 and −9.45. Compared with the three shuffled controls on the second seed, changes were −0.40 [−4.69, +3.88] for the previous vector and +2.68 [−2.54, +7.63] for the new vector. These checks do not support a selective increase in errors.

### Reproduction

From the repository root, with the same Modal model cache and profile, run the following. The generation commands reuse existing shard files. Move the archived `runs/powered` directory aside before starting a new generation run. The audit ratings apply only to the archived output.

```sh
cd grammar-steering
for job in fit_authored run_outputs score_outputs score_first repeat_outputs text_only; do
  ../recurrent-steering/.venv/bin/modal run powered.py::"$job"
done
../recurrent-steering/.venv/bin/python summarize_powered.py
../recurrent-steering/.venv/bin/python repeat_powered.py
```

[Experiment code](powered.py) · [First panel answers](runs/powered/judged.json) · [Second panel answers](runs/powered/repeat_judged.json) · [Text-only judgments](runs/powered/text_only.json)
