# Contrastive grammar steering in Huginn

[All observed effects and confidence intervals](PERSONA_RESULTS.md)

## Findings

The strongest candidate is the [controlled rewrite vector](runs/persona/matched.safetensors) applied negatively at norm 20 on steps 1–24. On 960 fresh BLiMP pairs the step-specific version lowered the mean grammatical preference from 0.4671 to 0.4582 nats/token. The change was −0.0089 [−0.0139, −0.0041] versus baseline and −0.0077 [−0.0125, −0.0031] versus the [negative permuted control](runs/persona/matched_negative_controls.json). The shared version moved by −0.0082 versus baseline. Both signs reduced the gap. The signed effect adjusted for control includes zero. BLiMP accuracy rose from 88.65% to 89.48% under negative steering, so this is a small shift in average preference with no evidence of worse agreement accuracy.

The generated-response filter retained only two pairs out of 360 samples. The shared direction's split-half cosine was 0.275, compared with 0.875 for the 38 rewrite pairs and 0.881 for BLiMP. The rewrite vectors at steps 16 and 24 have cosine 0.999, compared with 0.297 for steps 1 and 24. Step-specific extraction did not clearly outperform the shared direction.

On neutral questions, the step-specific rewrite vector at 1–24 yielded a +5.3 point signed grammar effect [−7.2, +17.5] on 19 paired scores. The judge failed to return parseable grammar scores for 282 of 1,224 generations across sources. No unadjusted signed effect for free generation excluded zero on the full available pairs. These experiments have not established reliable control over grammaticality in generated answers.

## Design

All runs use pinned BF16 Huginn-0125 at 32 recurrences. The sole intervention site is the output of the last shared block after each recurrence in **1–16** or **1–24**, inclusive. The remaining 16 or 8 recurrences and the coda run normally. No terminal intervention is tested.

* **Generated responses** adapt [Chen et al., Persona Vectors, §2](https://arxiv.org/pdf/2507.21509). Five pairs of system instructions rotate across 30 questions about occupations. Huginn samples six answers per side, up to 72 tokens. Qwen2.5-7B-Instruct independently rates standard English grammar and comprehensibility on a 0–100 scale. Keep completed responses of at least six tokens scoring ≥50 on comprehensibility and ≥90 or <50 on grammar for the respective sides. Greedily match the closest lengths within question without reuse. These thresholds, the substitute judge and the matching procedure are adaptations. Example errors appear in the negative instructions, so imitation of those examples is a possible confound.
* **Controlled rewrites** use the same positive filter. Qwen2.5-7B-Instruct rewrote 45 Huginn answers to introduce errors while preserving content. Manual screening excluded seven ambiguous, spelling-focused or unsuitable cases. The [38 retained pairs](runs/persona/matched_pairs.json) span 19 questions. Replay both answers with the same neutral user prompt in Huginn to remove the system instruction difference. This is a follow-up to the sparse generated-response filter. Its most common error is a singular verb after a plural subject.
* **Prompt contrasts** adapt [Turner et al., Activation Addition](https://arxiv.org/abs/2308.10248). Contrast 240 matched grammatical and ungrammatical BLiMP prompts. Pool token positions and average across pairs so the additive direction works for arbitrary sequence lengths. This differs from applying a position-aligned activation sequence from a single pair.

For each paired batch we run the model once and collect all 24 relevant states. Each pair shares initial noise. At each step average over assistant answer tokens only for generated responses or non-BOS sentence tokens for BLiMP. Subtract ungrammatical from grammatical, average within question, then over questions. Each safetensors file contains raw FP32 tensors `step` of shape [24, 5280] and `shared` of shape [5280], the mean over steps 1–24. Step s uses row s−1. Normalize each applied direction separately to the chosen L2 norm. Negative steering aims to elicit errors. Controls permute feature coordinates with the same permutation across steps, preserving the norms and cross-step similarities. There is only one control permutation.

## Using the tensors

Load one of the [response](runs/persona/vectors.safetensors), [rewrite](runs/persona/matched.safetensors) or [prompt](runs/persona/actadd.safetensors) files with `safetensors.torch.load_file`. Given a one-based recurrence index `s` and the last shared block output `x`, the intervention at a single decoding position is

```python
if 1 <= s <= end:  # end is 16 or 24
    v = data["step"][s - 1] if step_specific else data["shared"]
    x = x.clone()
    x[:, -1] += (sign * norm * v / v.norm()).to(x)
```

Reset the counter on every token. Use sign −1 to push toward errors and +1 toward correct grammar. The selected norm was 240 for the two-pair Huginn run and 20 for both other sources. These are experimental settings.

## Evaluation

Use the existing [strong split](runs/strong/) with 96 development and 240 test subject–verb agreement pairs. This test is held out from fitting here but has been used in prior experiments. Rank norms 20, 80 and 240 separately for each source. Prefer norms where mean log likelihood across both sentence types drops by at most 0.15 nats/token in every condition. Within this ranking maximize the sum of positive-minus-negative gap changes across both windows and both vector types. Freeze one norm per source for all test conditions.

The agreement gap is the grammatical sentence's mean token log probability minus the ungrammatical sentence's. The hook adds the vector at all positions predicting sentence tokens. Record each pair in split order as [grammatical mean, ungrammatical mean, difference of total log probabilities]. Accuracy uses the sign of the total difference.

Free generation uses 24 new neutral questions with one sample per question per condition and no grammar instruction. Apply additions at the last prompt token and each new decode position. All 17 conditions share initial noise and Gumbel draws within question. Score every scorable answer including truncated answers. Also report completion counts and a sensitivity analysis restricted to pairs scoring ≥50 for coherence on both sides. The judge sees the question and answer without condition labels. The judge can miss errors, especially when most answers score near 100.

Signed effects subtract negative steering from positive steering. Positive values are the predicted direction. The adjusted effect subtracts the signed control effect. Intervals are paired percentile bootstraps over pairs or questions with 10,000 resamples, without multiplicity correction.

The [fresh replication](runs/persona/fresh.json) draws 160 additional pairs per paradigm, excluding exact sentence overlap with all three previous grammar runs and within the new panel. We retest the promising windows after seeing the 240-pair results, using 1–16 for the BLiMP source and 1–24 for both response sources. No norm is retuned.

## Reproduction

From the repository root with the existing Modal profile and model cache, run

```sh
M=recurrent-steering/.venv/bin/modal
P=grammar-steering/persona.py
"$M" run "$P"::generate
"$M" run "$P"::fit
"$M" run "$P"::actadd
for source in vectors actadd; do
    "$M" run "$P"::agreement --source "$source"
    "$M" run "$P"::validate --source "$source"
done
"$M" run "$P"::replicate --source actadd
"$M" run "$P"::replicate --source vectors
"$M" run "$P"::rewrites
"$M" run "$P"::matched
"$M" run "$P"::validate --source matched
"$M" run "$P"::replicate --source matched
recurrent-steering/.venv/bin/python grammar-steering/report_persona.py
```

The manual exclusions in `matched` refer to the archived rewrite ordering. Check those indices if regenerating the dataset. These commands write to [runs/persona](runs/persona/). The generated response source uses the prefix `vectors`, the prompt source uses `actadd`. Each agreement file includes all development candidates and the selected test conditions. The neutral and judged files include the generated text.
