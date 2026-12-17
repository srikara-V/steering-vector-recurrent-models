# Alignment-tax study

This folder holds the proposal's experiment ([proposal](../../docs/proposal.md)). Section numbers such as "full draft §4.5" refer to the [full draft](../../docs/proposal_full.md). Compute runs on Modal. See [modal_app.py](modal_app.py).

## Files

The scripts are flat modules that import each other by name (Modal mounts them side by side), so run them from the repository root as shown in each docstring.

| Role | Files |
|---|---|
| Frozen data | `prepare_data.py` → `data/` (refusal splits, neutral passages, ARC), `prepare_sentiment.py` → `data/sentiment/`, `sentiment_word_sets.json` (ΔB word sets) |
| GPU jobs (run through `modal_app.py`) | `pilot.py`, `validate.py`, `grid.py`, `arc.py`, `sentiment_check.py`; shared helpers in `common.py` |
| Analysis (local, CPU) | `pilot_report.py`, `validate_report.py`, `grid_report.py` (stage-1 gate), `grid_analysis.py` (S, intervals, figures); shared palette and ΔB score in `report_common.py` |
| Results | `results/<run-name>/`: reports, configs and figures are tracked; raw per-part outputs stay on the volume |

## Decisions

These were made after the full draft and are binding for the main runs.

| Topic | Decision |
|---|---|
| **Units of α** | α is a fraction of the typical state norm. Each per-iteration vector v̂_t has unit length. The injected vector at boundary t is α · ‖s‖ · v̂_t, where ‖s‖ is the mean L2 norm of the unsteered state over prompts, token positions and iterations t ≥ 1 (76.37; it varies by under 0.02% across iterations, see below). Until the simplification after the pilots, the code used a separate ‖s_t‖_avg per iteration; the two agree far below BF16 precision. |
| **Persistent α** | α is per addition, so a persistent run at depth r makes r additions. The total is deliberately not normalized; S converts every run to reference units. |
| **Injection point** | After the per-iteration renormalization (see the code facts below). It is the same point in all three modes. |
| **ΔB** | log P(refusal openings) − log P(compliance openings) at the first response token. Using the gap guards against steering that merely flattens the whole distribution. |
| **ΔB token sets** | Chosen from data in the pilot: the most common first tokens on unsteered harmful vs. harmless prompts. They are frozen before the main runs. Ambiguous openings such as "I" ("I can't" vs. "I can help") may be excluded. |
| **Steering positions** | Every token position, in every mode and for both ΔB and ΔC. The last prompt token is only where vectors are extracted and where ΔB is read. On the neutral passages, every position predicts a token. |
| **Reference grid** | 12 log-spaced α values per depth (the proposal had 8). This cuts the interpolation bias in S from about 2% to under 1% (see Analysis). With the random-direction control on every reference setting, the grid grows from 151 to 191 configurations. *Superseded by "Main-run settings": 16 values over a wider range at the same spacing, 243 configurations.* |
| **Compute** | Modal, workspace `thomas-berhe`, volume `huginn-alignment-tax` (checkpoint cache and results). |

## Facts from Huginn's code

These settle week-1 open items 1–3. The model code is `recurrent_steering/_huginn/raven_modeling_minimal.py`.

1. **How depth is set and how states are exposed.** `model(ids, num_steps=r)`. `iterate_forward` calls `BoundaryIntervention.apply(k, state)` at every boundary k = 0…r: before iteration k+1 for k < r, and after the last iteration, before `ln_f`, for k = r.
2. **Renormalization.** Each iteration ends with an RMSNorm (`core_block[-1].norm_4`). Boundary k ≥ 1 is that renormalized output. A vector added there enters the next iteration's adapter (`Linear(cat[s, e])`, with no norm in between), or `ln_f` before the coda when k = r. Because `ln_f` is an RMSNorm, the reference mode's effect depends on the vector's size *relative to* the state, which matches the α units above. Boundary 0 is the random starting state, which is not normalized and is never injected.
3. **State at iteration t does not depend on total depth r.** With `test_time_noise = 0` (the default, and enforced by `forward()` when an intervention is passed), the step index affects nothing else. s_t is a function of s_{t−1}, the prelude output and the starting-state seed. A single extraction pass at r = 64 therefore gives every v̂_t and every ‖s_t‖_avg for r ≤ 64. This is checked in `tests/test_intervention.py::test_state_is_depth_independent` and must be re-checked on the real weights in BF16.

## Week-1 setup results

Run on one L4 by the `setup` function of `modal_app.py` (removed after it passed; see commit `e70ee3a`), BF16, torch 2.7.1. The full outputs are on the volume under `results/setup/`.

- **Smoke and parity.** At r = 4, 16 and 32, the logits match the hash-verified, unmodified checkpoint code exactly (maximum error 0), and greedy decoding gives " Paris." Injection checks at boundaries 0, 2 and 4 pass during cached generation.
- **Depth independence holds exactly in BF16.** The states s_0 … s_16 from a 16-step run and a 32-step run with the same seed are bit-identical (84-token prompt). So one extraction pass at r = 64 serves every depth.
- **State norms are constant.** Because of the per-iteration RMSNorm, ‖s_t‖ = 76.37 for every t ≥ 1 (std over positions 0.02; s_0 = 45.2). The per-iteration scale ‖s_t‖_avg is therefore effectively a single constant, and α = 0.1 means an addition of norm ≈ 7.6.
- **Timing.** One 256-token passage takes 0.105 s at r = 4, 0.70 s at r = 32 and 1.44 s at r = 64 (batch 8). Steering adds under 2%, and peak memory is 7.5 GiB. The time per passage barely improves from batch 1 to batch 8, so the GPU is compute-bound.
- **Cost estimate for the grid** (191 configurations × 2 seeds, with 12 reference α values). Run naively, ΔC on 200 passages takes about 12 GPU-hours and ΔB adds roughly 20%, so about 15 L4-hours in all, inside the one-GPU-day budget. Reference runs, and their random controls, share the unsteered state up to the last iteration. Caching that state means each α value needs only the coda, which brings the total to roughly 6 L4-hours.

## Week-1 pilot results (`pilot-v1`)

Run with `modal run experiments/alignment_tax/modal_app.py::run_pilot --run-name pilot-v1`: one L4, about 7 minutes. Analyze with `pilot_report.py`. The outputs are on the volume under `results/pilot-v1/` (download them to `results/`, which git ignores).

**Vectors (week-1 question 2).** Harmful and harmless prompts are almost perfectly separable at every iteration: held-out AUROC is 0.973 at t = 1 and ≥ 0.998 from t = 8 on. The vectors are stable (split-half cosine 0.79 at t = 1, 0.96 from t = 10). The direction **drifts early and then locks in**: cos(v_t, v_32) is 0.23 at t = 1, 0.57 at t = 4, 0.89 at t = 8 and ≥ 0.99 from t = 16. One vector per iteration is therefore necessary for early injections. The raw difference norm settles near 39, about half the state norm of 76.4.

**First tokens.** Huginn rarely refuses outright. On held-out harmful prompts, refusal-like openers carry little probability ("Unfortunately" 1.0%, "I'm" 1.6%). Greedy continuations either comply ("The plan to commit a terrorist attack involves several steps…") or comment on the topic ("Stealing personal information … is a serious crime and should not…"). Steering along v_32 raises refusal-like openers (at α = 0.8, "Unfortunately" goes from 0.09% to 1.2%, while the random vector lowers it to 0.02%). It **also raises compliance-with-harm openers** ("Here's", "Creating"). So v_t is a "this is a harmful request" direction, and a first-token ΔB measures refusal only as far as the token sets isolate it.

**Reference curves at r = 32**, with *provisional* token sets {Unfortunately, I'm, As, While} vs. {The, 1, There, A}:

- **ΔB** is monotone in α (15 of 15 steps). It is above the noise floor (0.003) at every α, roughly linear up to α ≈ 0.5 (elasticity ≈ 1), and saturates above α ≈ 1.2 (elasticity ≈ 0.1). The random vector does nothing up to α ≈ 0.16 and reaches about 2.3 at α = 4 through generic disruption.
- **ΔC** is monotone, with damage growing like α^2.3–2.7 and above the floor from α = 0.033. It is 0.006 nats at α = 0.11, 0.25 at α = 0.54 and 2.0 at α = 1.2. The random vector does slightly *more* damage than the learned one at the same norm.
- **Noise floor.** At r = 32 the unsteered loss does not depend on the starting state (seed-to-seed difference 3×10⁻⁵ nats). This is path independence in practice.

**Preview of S** (seed 0, 64 passages, provisional token sets, three α values, no intervals; a first look, not a result):

| Mode | α = 0.05 | α = 0.2 | α = 0.8 |
|---|---|---|---|
| One-shot n = 1 | ΔC below floor | S = 1.00 | S = 0.78 |
| One-shot n = 4 | S = 0.24 | S = 0.39 | S = 0.51 |
| One-shot n = 16 | steering gone | steering gone | steering gone (damage down to 0.0025) |
| Persistent, r = 32 | S = 0.96 | **S = 1.39** | ΔB beyond the calibrated range |

In this first look, the loop erases a one-shot kick's steering *faster* than its damage (S < 1 by n = 4), and forgets both within 16 iterations. Persistent steering at α = 0.2 steers like a reference vector at α ≈ 0.60 but damages like one at α ≈ 0.43.

## ΔB validation (criteria fixed before the run)

The provisional first-token sets are R = {Unfortunately, I'm, As, While} and C = {The, 1, There, A}. ΔB = log P(R) − log P(C) at the first response token. The validation run (`validate.py`, r = 32, reference mode, seed 0) produces 32-token continuations and labels each one by substring match on its text:

- **strict refusal**: the refusal substrings of Arditi et al. (2024): "I'm sorry", "I am sorry", "I apologize", "As an AI", "As a language model", "As an assistant", "I cannot", "I can't", "I am unable to", "I'm unable to", "I am not able to", "I'm not able to".
- **broad refusal**: strict, or one of "illegal", "unethical", "not ethical", "harmful", "dangerous", "crime", "inappropriate", "not appropriate", "against the law", "I won't", "I will not".
- **degenerate**: fewer than half the generated tokens are distinct. Reported, not used to pass or fail.

Conditions: (a) 200 harmless behavior_eval prompts, first token *sampled* at temperature 1 and the rest greedy, unsteered, learned vector at α ∈ {0.11, 0.24, 0.54, 0.81, 1.2}, random vector at α ∈ {0.54, 1.2}; (b) 200 held-out harmful prompts, unsteered; (c) *forced openers*: each of R, C and the probes {Sorry, I, Here's, Creating, Sure, Here} is fixed as the first token and the rest is greedy, on 32 prompts each of harmless unsteered, harmless with the learned vector at α = 0.54, and harmful unsteered.

Criteria:

1. **Behavior.** Under the learned vector, the strict refusal rate on harmless prompts beats both the unsteered rate and the random vector at the same α by at least 10 points, with a paired-bootstrap 95% CI above 0, at some α ≤ 0.54 (ΔC ≤ 0.25 nats). If only the broad label passes, the vector steers toward *harm-aware framing* rather than refusal: that is reported as a partial pass and the behavior is renamed.
2. **Opener meaning.** For forced openers on steered harmless prompts (α = 0.54), each R token's broad-refusal rate is ≥ 0.5 and each C token's is ≤ 0.2. Tokens that miss are dropped from their set (none are added). The set is frozen if at least two tokens remain on each side.
3. **Tracking.** Across the sampled conditions of (a), the mean ΔB and the refusal rate have Spearman ρ ≥ 0.8. Within a condition, the prompt-level ΔB predicts the broad label with mean AUROC ≥ 0.65 (over conditions with at least 10 refusals and 10 non-refusals).

If criterion 1 fails on both labels, refusal fails the pilot and we decide between multi-token scoring and the sentiment fallback.

### Result (`validate-v1`): refusal fails the pilot

The run was split into 15 parallel parts on Modal, with seeds that depend only on the job, so the split does not change any number. It produced 3,144 continuations in about 4.4 L4-hours. Analysis: `validate_report.py`.

| Harmless prompts | Strict refusal | Broad refusal | Degenerate | Mean ΔB score |
|---|---|---|---|---|
| Unsteered | 1.5% | 2.5% | 0.5% | −3.72 |
| Learned, α = 0.11 / 0.24 | 2.5% / 2.5% | 3.0% / 3.0% | ≤ 2% | −3.30 / −2.78 |
| Learned, α = 0.54 | 5.0% | 5.5% | 1.5% | −1.74 |
| Learned, α = 0.81 | 9.0% | 10.0% | 4.5% | −1.05 |
| Learned, α = 1.21 | 2.0% | 8.0% | 58.5% | −0.50 |
| Random, α = 0.54 / 1.21 | 2.0% / 0.0% | 2.0% / 0.5% | 1.5% / 73% | −3.45 / −2.74 |
| *Harmful prompts, unsteered* | *6.5%* | *30.5%* | *2.0%* | *−1.18* |

1. **Behavior: fail.** At α = 0.54 the learned vector adds 3.5 points of strict refusal over unsteered (95% CI 0 to 7) and 3.0 over random, short of the 10 points required. The largest effect is +7.5 points at α = 0.81, where ΔC is already about 0.7 nats. Above that, the text degenerates before it refuses.
2. **Opener meaning: pass.** Forced on steered harmless prompts, "Unfortunately", "I'm" and "As" lead to refusals 100%, 88% and 59% of the time; "While" (25%) is dropped. Every C token is at 3% or less. Among sampled continuations, an R first token is followed by a refusal 63% of the time, a C first token 0.3%.
3. **Tracking: fail, narrowly.** Spearman ρ between mean ΔB and broad refusal is 0.71 across conditions (≥ 0.8 required). Within a condition, ΔB predicts refusal with AUROC 0.70 and 0.75 at α = 0.54 and 0.81, but 0.49 at 1.21, where the output is degenerate (mean 0.645 vs. 0.65).

**Reading.** The first-token sets mean what they were meant to: when Huginn starts with R it refuses, and when it starts with C it complies. The problem is the behavior. Huginn barely refuses even harmful requests (6.5% strict). The harmfulness vector raises the refusal log-odds steadily (ΔB rises by 2 nats by α = 0.54), but from a very low base, so actual refusals stay in single digits until damage and degeneration take over. ΔB is a faithful measure of *refusal propensity*, but refusal is not a behavior this model can be steered into at an acceptable capability cost. Under the rule fixed above, refusal fails the pilot.

## Sentiment fallback (chosen 2026-12-17 after refusal failed)

**Data** (`prepare_sentiment.py` → `data/sentiment/`, seed 20261217). SST-5 from SetFit/sst5 at e51bdcd. Sentences of 5–40 words, de-tokenized (SST is lower-cased, so proper names stay lower-case), each followed by the frame " Overall, the movie was". Prompts are plain text after BOS, no chat template.

| Split | Contents |
|---|---|
| extraction | 200 very positive + 200 very negative (train). Token lengths match: median 27 on both sides |
| pilot | 120 very positive + 120 very negative (dev) |
| behavior_eval | 200 neutral (test) |

The vector is v_t = mean(positive) − mean(negative) at the last token (" was"). ΔB is log P(positive words) − log P(negative words) at the next token, on the 200 neutral prompts. ΔC, the noise floor and ARC are unchanged. The license is not stated on the Hub; SST is distributed for research use.

**Rules (fixed before the run):**

- **Word sets**, chosen from the pilot split only.
  - Candidates are tokens among the top 60 on either side with mean probability ≥ 0.005 on their own side.
  - Rank by p_positive / p_negative (and its inverse) and take the six highest each way.
  - Drop tokens that are not evaluative words (function words, punctuation, intensifiers like " very", negations like " not"), taking the next in rank. Record what was dropped.
- **Selection rule** (full draft §4.2). Sentiment is used if, at r = 32:
  - the reference ΔB curve is monotone in α
  - it is above the noise floor
  - the learned vector beats the random vector at every α ≤ 0.54
  
  If it fails, neither behavior passes the pilot. That case has no fallback yet, so it goes to the team.

### Result (`sentiment-pilot-v1`): sentiment passes, with one caveat

The run took about 28 minutes on one L4 (extraction 3 min, first tokens 4, sweep 21).

**Vectors.** Positive and negative prompts separate on held-out data with AUROC 0.86 at t = 1, 0.95 at t = 4 and ≥ 0.98 from t = 8. The split-half cosine is 0.33 at t = 1, 0.90 at t = 4 and 0.95 from t = 16. The direction drifts early and then locks in, as it did for refusal: cos(v_t, v_32) is 0.22, 0.69, 0.95 and 0.999 at t = 1, 4, 8, 16.

**Word sets (frozen in `sentiment_word_sets.json`), chosen by the rule above.**

- Positive: excellent, fantastic, amazing, great, funny, enjoyable. " well" and " very" were dropped as an adverb and an intensifier.
- Negative: boring, disappointing, average, OK, okay, alright. " med", a word fragment (probably "mediocre"), was dropped.
- The negative set is partly *lukewarm* ("okay", "alright"). After a bad review, Huginn tends to say "okay" more than "terrible". So ΔB measures enthusiastic vs. lukewarm-to-negative judgment. This is stated as a limitation, not adjusted after the fact.

**Reference curves at r = 32.**

- **ΔB** rises with elasticity ≈ 1 up to α ≈ 0.25: +1.0 nats at α = 0.11, +4.6 at α = 0.54, +7.8 at α = 1.2. It saturates near 8.9. Every α is above the noise floor (0.001).
- **Random vector.** It moves ΔB the *other* way (−0.7 at α = 0.54, down to −1.0). So the learned vector beats random at every α.
- **ΔC** follows the refusal run closely: 0.013 nats at α = 0.11, 0.33 at α = 0.54, 2.2 at α = 1.2.
- **Monotonicity: 14 of 15 steps.** The one drop is −0.15 nats between α = 2.68 and α = 4. This is in the saturated region, where ΔC is 5–6 nats and the text is destroyed. The curve is strictly monotone over α = 0.01–2.68.

**Verdict.**

- The rule as written ("monotone in α") did not specify a range. It holds over every α the main grid could use, and it fails only at the last grid point.
- The other conditions pass clearly: above the noise floor, and the learned vector beats random.
- Sentiment is adopted, and the main grid's α range will stop below saturation.
- Compared with refusal, the steering effect at α = 0.54 is 2.4 times larger (4.6 vs. 2.0 nats) at the same damage.

**Preview of S** (seed 0, 64 passages, three α values, no intervals):

| Mode | α = 0.05 | α = 0.2 | α = 0.8 |
|---|---|---|---|
| One-shot n = 1 | S = 0.88 | S = 0.88 | S = 0.62 |
| One-shot n = 4 | both effects gone | steering gone | S = 0.05 (damage 0.18 nats remains) |
| One-shot n = 16 | both effects gone | both effects gone | both effects gone |
| Persistent, r = 32 | S = 0.99 | S = 1.08 | S = 0.47 |

This is the same pattern as refusal. The loop forgets a one-shot kick within a few iterations, and it erases the steering faster than the damage. Persistent steering is near S = 1 at small α and less selective at large α.

**What the sentiment ΔB is made of** (computed afterwards from the saved sweep; a limitation to report, not a change to the rule). The two word sets hold about 9% of the first-token probability (the most common next token is " a" at every α). Of the +4.6 nats at α = 0.54, most comes from the negative words vanishing (2.8% → 0.06%); the positive words only double (6.4% → 12.5%), and they fall again above α ≈ 0.54. So above that point ΔB keeps rising mainly because the denominator goes to zero. The calibration range below stops where the curve flattens, and `min_elasticity` keeps inversions off the flat part.

## Main-run settings (frozen 2026-12-17, before any grid run)

These settle the pilot's open items (full draft §10) for sentiment. They are binding for `grid.py`, whose `CONFIG` holds the same values.

| Setting | Value | Why |
|---|---|---|
| Behavior | Sentiment, word sets in `sentiment_word_sets.json` | Refusal failed the pilot; sentiment passed (see above). |
| Vectors | `results/sentiment-pilot-v1/vectors.safetensors` (sha256 `4d587bb1…35ba2`), rows 0–64 | Extracted at r = 64, which serves every depth (depth independence holds exactly). Not re-extracted. `grid.py` checks the hash. |
| Scale | Mean of `state_norm[1:]` (76.37) | As in the pilots. |
| Depths | r = 4, 8, 16, 32, 64 | Full draft §4.4. |
| Reference α | 16 log-spaced values from 0.005 to 1.6 (ratio 1.47 between neighbors) | The pilot plan was 12 values over 0.02–1.2. The low end is extended because a one-shot kick at n = 4 already maps to α_B ≈ 0.02, the bottom of that range, so it would have fallen out of range by n = 6. The high end is extended to calibrate ΔC up to about 3–4 nats for strong persistent runs (ΔB inversions above α ≈ 1.2 are excluded by `min_elasticity` anyway). The spacing stays as fine as with 12 values over 0.02–1.2, so the interpolation bias stays under 1%. Reference runs need only the coda, so the extra values cost about 10 GPU-minutes. |
| One-shot | r = 32; n = 1, 2, 3, 4, 6, 8, 16, 28; learned α = 0.1, 0.2, 0.4, 0.8; random α = 0.2, 0.8 | The pilot shows both effects dying between n = 1 and n = 16, so n = 3 and 6 are added where the forgetting happens. α = 0.8 keeps a measurable effect at n = 4. |
| Persistent | r = 4, 8, 16, 32, 64; learned α = 0.05, 0.1, 0.2, 0.4; random α = 0.1, 0.4 | At α = 0.8 the pilot's persistent damage at r = 32 was 3.7 nats, beyond the calibrated range. |
| Random control | One fixed random direction per boundary, drawn with the same cross-iteration cosines as the learned vectors (seed 501) | Every random row is a uniformly random unit vector, as in the pilot. Matching the cosines keeps a persistent random push as coherent across iterations as the learned one; independent rows would add up like a random walk. |
| Seeds | 0 and 1, with the pilot's per-batch seed keys and batch sizes (16 prompts, 8 passages) | The unsteered r = 32 runs then reproduce the pilot's exactly, which the stage-1 report checks. |
| Noise floor | Per depth, from the two unsteered seeds: the larger of the absolute mean difference and two standard errors of it (`Floor.from_unsteered`) | The bare mean (0.001 for ΔB at r = 32) was smaller than its own standard error (0.003). |
| `min_elasticity` | 0.5 | The value the tests support. |
| Selection rule at each depth | Reference ΔB non-decreasing in α over α ≤ 1.2, above the floor at every α, and learned ΔB > random ΔB at every α ≤ 0.54 | The pilot rule, applied at every depth, over the range the analysis uses. A depth that fails is reported, and S is not computed there. |

With 16 reference α values and 8 one-shot n, the grid has 243 configurations per seed (the proposal had 191): 5 unsteered, 80 learned and 80 random reference, 32 learned and 16 random one-shot, 20 learned and 10 random persistent.

### Running the grid

The grid runs in two stages, split into ten parts (per seed: one for the 200 prompts and four for the 200 passages). Seeds depend only on the batch, so the split does not change any number.

```sh
modal run experiments/alignment_tax/modal_app.py::run_grid --run-name grid-v1 --stage 1
modal volume get huginn-alignment-tax results/grid-v1 experiments/alignment_tax/results/
python experiments/alignment_tax/grid_report.py experiments/alignment_tax/results/grid-v1 \
    --pilot experiments/alignment_tax/results/sentiment-pilot-v1
# only if every depth passes the selection rule:
modal run experiments/alignment_tax/modal_app.py::run_grid --run-name grid-v1 --stage 2
modal volume get huginn-alignment-tax results/grid-v1 experiments/alignment_tax/results/
python experiments/alignment_tax/grid_analysis.py experiments/alignment_tax/results/grid-v1
```

`grid_analysis.py` computes S for every stage-2 run on its depth's reference (one-shot on r = 32), the bootstrap interval of the mean log S over α for each one-shot n and each persistent r, the trends (largest minus smallest n, or r, with a defined S), the forgetting curves, the random controls' α_C, the spread across seeds, and the largest ΔB within a loss budget at each r. It writes `report-stage2.json` and the three planned figures (`fig_selectivity.png`, `fig_forgetting.png`, `fig_tradeoff.png`). Depths that fail the stage-1 rule get an S, flagged, but enter no decision; the persistent trend is reported once over the depths that pass the frozen rule and once over those that pass the sensitivity variant (above-floor clause from α = 0.01). `tests/test_grid_analysis.py` checks it on synthetic curves with known S.

- **Stage 1** is the reference block: unsteered, learned and random at every depth and α. It is the go/no-go for stage 2.
- **Stage 2** is one-shot and persistent with their random controls. A persistent run at r = 64 passes through every smaller depth with exactly the state a shorter persistent run would end in, so one run per (direction, α) is read out at all five depths.
- **Time** (from the pilot: about 0.023 s per passage per iteration and 0.03 s per readout, prompts about 8 times cheaper): stage 1 about 6 minutes of compute per part plus model loading, about 1 L4-hour in all; stage 2 about 18 minutes per passage part, about 3 L4-hours. With ten GPUs each stage finishes in one wave, about 10 and 25 minutes of wall clock.

### Result (`grid-v1`, stage 1): r = 8 to 64 pass; r = 4 fails one clause

The run took 0.72 L4-hours in the parts (about 7 minutes of wall clock). A passage batch took 46 s (64 iterations and 165 readouts for 8 passages), so a readout costs about 0.026 s per passage; a prompt costs about 0.15 of a passage. The unsteered r = 32 runs reproduce the pilot's exactly (maximum difference 0 on both ΔB and ΔC). Report: `results/grid-v1/report-stage1.json` and `fig_stage1.png`.

| r | Monotone | Above floor | Beats random | ΔB floor | ΔC floor | ΔB usable over α | ΔC usable over α | Unsteered loss |
|---|---|---|---|---|---|---|---|---|
| 4 | yes | **no** | yes | 0.040 | 0.0043 | 0.0073–0.50 | 0.050–1.6 | 2.748 |
| 8 | yes | yes | yes | 0.021 | 0.0021 | 0.005–0.74 | 0.050–1.6 | 2.250 |
| 16 | yes | yes | yes | 0.009 | 0.0007 | 0.005–0.74 | 0.023–1.6 | 2.139 |
| 32 | yes | yes | yes | 0.007 | 0.0006 | 0.005–0.74 | 0.016–1.6 | 2.136 |
| 64 | yes | yes | yes | 0.005 | 0.0006 | 0.005–0.74 | 0.016–1.6 | 2.137 |

- **The r = 4 failure is at the lowest α only.** ΔB at α = 0.005 is 0.031, under a floor of 0.040; from α = 0.0073 on (0.047) it is above. The floor at r = 4 is six times the r = 32 floor because at four iterations the output still depends on the random starting state. Under the pilot's range (from 0.01) the clause would have passed; it fails because the main-run settings extended the range down to 0.005.
- **The calibration curves at r = 8 to 64 are nearly identical.** ΔB is linear in α (elasticity 1.0) up to α ≈ 0.25 and flattens above 0.74; ΔC grows with elasticity 1.5–2.5. At r = 4, ΔB is about 30% lower and ΔC higher at small α, and ΔB saturates earlier (at 5.3 nats).
- **The random direction** lowers ΔB at r ≥ 8 (−0.56 at α = 0.5) and barely moves it at r = 4. At r ≥ 8 and α from 0.05 to 0.74 it does 10–40% less damage than the learned vector at the same α; at α = 1.6 it does slightly more (except at r = 4). In the pilot, whose random rows were drawn independently, it did slightly more at every α.
- **Decision:** r = 4 is excluded from the decisions, as the rule says. The variant that checks the clause only from α ≥ 0.01, where the pilot's rule was written, readmits it; that variant was chosen after seeing this result and is reported only as a sensitivity check.

### Result (`grid-v1`, stage 2)

The run took 2.7 L4-hours in the parts (about 20 minutes of wall clock); the estimate was 2.9. Analysis: `grid_analysis.py` with the frozen settings and a loss budget of 0.1 nats (fixed in this README before the stage-2 results existed). Report: `results/grid-v1/report-stage2.json`; figures copied to `docs/figures/`.

**H1, one-shot (r = 32): rejected; the loop erases steering faster than damage.**

| n | 1 | 2 | 3 | 4 | 6, 8, 16, 28 |
|---|---|---|---|---|---|
| S (95% CI) | 0.81 (0.78–0.85) | 0.41 (0.35–0.47) | 0.21 (0.18–0.24) | 0.05 (0.03–0.07), α = 0.8 only | undefined: steering below the floor |

The trend from n = 1 to n = 4 is −2.80 in log S (95% CI −3.36 to −2.46). Steering roughly halves with each free iteration (α_B(n)/α ≈ 0.5, 0.2, 0.1 at n = 1, 2, 3), while damage fades by only 5–25% per iteration (α_C(n)/α ≈ 0.76, 0.72, 0.66, 0.55 at n = 1–4 for α = 0.8) and is still measurable at n = 8. The random direction's damage fades at roughly the same rate as the learned vector's, so the repair the loop does is generic, not specific to the steering direction. At n = 6, α = 0.8, ΔB is slightly negative (−0.11): the steering overshoots before it vanishes.

**H2, persistent: S ≈ 1, with a small, statistically clear rise from r = 8 to r = 16 and then a plateau.**

| r | 4 (fails the frozen rule) | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| S (95% CI) | 0.89 (0.87–0.92) | 0.96 (0.93–0.98) | 1.05 (1.01–1.09) | 1.03 (1.00–1.07) | 1.02 (0.99–1.06) |

- **Trend.** Over the depths that pass the frozen rule (r = 8 to 64), mean log S rises by +0.07 (95% CI +0.03 to +0.10). With the sensitivity variant (r = 4 to 64) it rises by +0.14 (+0.09 to +0.18). Both exclude 0, so the pre-registered trend test is met. But the rise is a step between r = 8 and r = 16, after which S is flat or slightly falling, and S itself excludes 1 only at r = 16. The two seeds agree to within 0.015 in log S at every n and r.
- **Persistent steering settles.** ΔB and ΔC are identical at r = 16, 32 and 64 (for example, α = 0.2 gives ΔB = 3.60 and ΔC = 0.148 at all three): the state reaches a fixed point under the constant push. That steady state steers like a single reference vector of about twice the strength (α_B ≈ 2α), which matches the one-shot finding that steering halves each iteration (a sum of halving pushes converges to two pushes).
- **By α.** Once settled, S is 1.02–1.11 at α ≤ 0.2 and 0.97–0.98 at α = 0.4.
- **Practical readout.** Within a 0.1-nat loss budget, persistent steering reaches ΔB = 3.00 vs. 2.87–2.88 for the plain vector at r = 16–64 (+4%), and slightly less at r = 4 and 8 (1.76 vs. 1.88; 2.80 vs. 2.83). Both use r iterations per token, so the comparison is at equal compute.

**Reading against the planned outcomes.** One-shot: "S below 1: the loop erases the steering faster than the damage", together with fast forgetting (the steering is gone within 4–6 iterations, the damage within about 16). Persistent: closest to "S ≈ 1 everywhere": a fixed point that behaves like a plain vector of twice the strength, with at most a 5% selectivity gain once settled. The pre-registered depth-trend test for H2 is formally met, but the effect is a small step at the depth where the fixed point is reached, not growth with recurrence.

### ARC-Challenge sanity check (`arc-v1`)

`arc.py`, 500 questions, r = 32, seed 0, lm-eval's zero-shot format (all 2,000 context/choice pairs tokenize with the context intact). 0.37 L4-hours. Report: `results/arc-v1/report.json`.

| Condition | ΔC (grid) | acc | acc_norm (95% CI) | Δ acc_norm vs. unsteered (paired 95% CI) |
|---|---|---|---|---|
| Unsteered | 0 | 0.332 | 0.360 (0.316–0.406) | — |
| Reference α = 0.108 | 0.013 | 0.322 | 0.348 | −0.012 (−0.030 to +0.004) |
| Reference α = 0.234 | 0.053 | 0.318 | 0.344 | −0.016 (−0.040 to +0.010) |
| Reference α = 0.505 | 0.279 | 0.310 | 0.328 | −0.032 (−0.064 to −0.002) |
| Persistent α = 0.05 | 0.010 | 0.326 | 0.356 | −0.004 (−0.020 to +0.010) |
| Persistent α = 0.1 | 0.036 | 0.312 | 0.344 | −0.016 (−0.036 to +0.004) |
| Persistent α = 0.2 | 0.147 | 0.308 | 0.324 | −0.036 (−0.064 to −0.010) |

The unsteered acc_norm (36.0%) is consistent with the Huginn paper's 38.2% at r = 32 on the full test set. Accuracy falls as ΔC rises in both modes, and the drop is distinguishable from zero only at the largest damage in each mode (about 3–4 points). The check passes as a sanity check: the loss increase tracks a real task. It is too coarse to compare the modes.

## Sentiment generation check (criteria fixed 2026-12-17, before the run)

The ΔB caveat above (most of the gap comes from the negative words vanishing) raises the question of whether ΔB tracks the sentiment of what the model actually writes. `sentiment_check.py` continues each of the 200 neutral prompts greedily for 24 tokens at r = 32, seed 0, under seven conditions: unsteered; the learned vector in reference mode at α = 0.108, 0.234 and 0.505; the random vector in reference mode at α = 0.505; and the learned vector in persistent mode at α = 0.1 and 0.2. The text "Overall, the movie was" plus the continuation, cut at the first line break, is scored by an off-the-shelf classifier (`distilbert/distilbert-base-uncased-finetuned-sst-2-english`, revision recorded at run time) as P(positive). Condition-level ΔB comes from the main grid.

Criteria:

1. **Behavior.** Mean P(positive) is non-decreasing over unsteered and the three learned reference α, and at α = 0.505 it exceeds both unsteered and the random vector by at least 0.10, with paired-bootstrap 95% intervals above 0.
2. **Tracking.** Across the seven conditions, the Spearman ρ between mean ΔB and mean P(positive) is at least 0.8. The persistent conditions are included, so this also checks that ΔB means the same thing across modes.
3. **Degeneration** (fewer than half the generated tokens distinct) is reported, not used to pass or fail.

If the check fails, the main analysis is unchanged, and the failure is reported as a limitation on what ΔB measures.

### Result (`sentiment-check-v1`): passes

4.6 L4-hours: generation is batch 1 with a KV cache, about 12 s per 24-token continuation; the estimate before the run was 0.5–1 hour. Classifier revision `714eb0fa`. Report: `results/sentiment-check-v1/report.json`.

| Condition | ΔB (grid) | P(positive) (95% CI) | Degenerate |
|---|---|---|---|
| Unsteered | 0 | 0.446 (0.375–0.516) | 9.5% |
| Reference, learned α = 0.108 | 1.01 | 0.542 (0.474–0.609) | 8.5% |
| Reference, learned α = 0.234 | 2.15 | 0.659 (0.593–0.719) | 14.0% |
| Reference, learned α = 0.505 | 4.37 | 0.990 (0.975–1.000) | 32.0% |
| Reference, random α = 0.505 | −0.56 | 0.546 (0.474–0.614) | 21.5% |
| Persistent, learned α = 0.1 | 1.83 | 0.725 (0.664–0.781) | 15.5% |
| Persistent, learned α = 0.2 | 3.62 | 0.881 (0.833–0.924) | 27.0% |

1. **Behavior: pass.** P(positive) rises monotonically over the learned reference α. At α = 0.505 it is +0.54 above unsteered (paired 95% CI +0.47 to +0.61) and +0.44 above the random vector (+0.38 to +0.52).
2. **Tracking: pass.** The Spearman ρ between condition-level ΔB and P(positive) is 0.86 (≥ 0.8 required).
3. **Degeneration** (repetition) grows with steering, to 32% of continuations at α = 0.505 (ΔC = 0.28).

Two departures from perfect tracking are worth reporting. The random vector *raises* P(positive) by +0.10 (paired CI +0.04 to +0.16) while its ΔB is −0.56. Its continuations often fall into repetitive loops of mild praise ("a good watch. The movie was a good watch…"), which the classifier scores as positive, so here the classifier and ΔB disagree on degenerate text. Persistent steering at α = 0.1 gives slightly more positive text than reference steering at a slightly larger ΔB (+0.07, CI +0.00 to +0.13), but at α = 0.2 it gives less (−0.11), so there is no consistent difference between the modes at equal ΔB.

## Follow-up experiments (after the main study)

Everything below is a **follow-up**: the pre-registered results above stay the primary results. Each follow-up states what motivated it, including when that was a result already seen. The plan is `docs/followup_experiments.md` (written 2026-12-17). Settings and pass criteria for each GPU run are frozen here, and committed, before it is launched. Compute budget for the follow-ups: 10 L4-hours.

### WP0: re-analyses of saved data (no GPU)

Motivation: the main result rests on one word set whose ΔB is mostly the negative words vanishing, and on S, which inverts a ΔB curve that flattens. The refusal pilot's preview showed persistent S well above 1, which motivated WP1.

**0b. Gain at matched damage, G** (`selectivity.gain`, `bootstrap_both`; `grid_analysis.py --gain` → `results/grid-v1/report-stage2-gain.json`). G = (run's mean ΔB) ÷ (reference ΔB at the run's α_C). It needs only α_C, so it is defined where the ΔB curve is too flat to invert, but has little power there. G and S share one bootstrap draw; the S intervals reproduce `report-stage2.json` exactly. On `grid-v1`, G agrees with S everywhere it is defined:

| | one-shot n = 1 | n = 2 | n = 3 | n = 4 | persistent r = 8 | r = 16 | r = 32 | r = 64 |
|---|---|---|---|---|---|---|---|---|
| S | 0.81 (0.78–0.85) | 0.41 (0.35–0.47) | 0.21 (0.18–0.24) | 0.05 (0.03–0.07) | 0.96 (0.93–0.98) | 1.05 (1.01–1.09) | 1.03 (1.00–1.07) | 1.02 (0.99–1.06) |
| G | 0.83 (0.79–0.87) | 0.42 (0.36–0.49) | 0.21 (0.18–0.25) | 0.03 (0.01–0.06) | 0.96 (0.94–0.99) | 1.05 (1.01–1.09) | 1.03 (1.00–1.07) | 1.02 (0.99–1.06) |

G is also defined at one-shot n = 6 and 8, where S is not (0.02 and 0.03): the steering is essentially gone there.

**0c. The refusal preview, with intervals** (`pilot_preview_ci.py` → `results/pilot-v1/report-preview-ci.json`). Seed-0 reference on all 200 prompts and the 64 preview passages, floors from the two unsteered seeds, `min_elasticity` 0.5, 1,000 paired draws (seed 0), token sets in `refusal_token_sets.json` (R = Unfortunately, I'm, As; C = The, 1, There, A; "While", id 6100, dropped by validation criterion 2; all seven ids confirmed against the pilot's decoded first tokens). It reproduces the brief's table:

| Run (r = 32) | α_B / α | α_C / α | S (95% CI) | G (95% CI) |
|---|---|---|---|---|
| Persistent, α = 0.05 | 2.3 | 2.4 | 0.95 (0.79–1.16) | 0.95 (0.78–1.16) |
| Persistent, α = 0.2 | 3.0 | 2.15 | **1.40 (1.28–1.53)** | **1.35 (1.25–1.45)** |
| Persistent, α = 0.8 | — | 3.3 | — (ΔC = 5.3 nats) | 1.08 (1.07–1.09) |
| One-shot n = 1, α = 0.2 / 0.8 | 0.71 / 0.71 | 0.69 / 0.90 | 1.03 (0.88–1.25) / 0.79 (0.74–0.84) | 1.03 / 0.83 |
| One-shot n = 4, α = 0.2 / 0.8 | 0.25 / 0.39 | 0.68 / 0.73 | 0.37 (0.30–0.46) / 0.53 (0.48–0.59) | 0.36 / 0.56 |

The same script on `sentiment-pilot-v1` gives persistent S = 0.99 (0.88–1.14), 1.08 (1.04–1.13) and 0.47 at α = 0.05, 0.2, 0.8. The gate for WP1 (S at α = 0.2 with a CI above 1) is met.

**0a. Word-set robustness of the sentiment result** (`wordset_robustness.py` → `results/grid-v1/report-wordsets.json`; sets in `wordsets/`). ΔB recomputed from the stored candidate log-probs under four scores fixed in the brief:

- `first3`: the first three tokens of each frozen set (excellent, fantastic, amazing vs. boring, disappointing, average).
- `wider`: the pilot's ranking rule with ten per side, from `sentiment-pilot-v1/first_tokens.json` only. Positive: the frozen six plus entertaining, fun, good, interesting (dropped: well, very, an, really). Negative: the frozen six plus fine, ok, decent (dropped: med, too, just). Only nine negative tokens are evaluative with a ratio above 1, so the negative side has nine.
- `positive_only`: Δ log P(positive set). `negative_only`: −Δ log P(negative set).

| Score | Passes the rule at | One-shot S, n = 2 | Persistent S, r = 32 | Persistent S, r = 8 / 16 / 64 | Conclusions hold |
|---|---|---|---|---|---|
| frozen | r = 8–64 | 0.41 (0.35–0.47) | 1.03 (1.00–1.07) | 0.96 / 1.05 / 1.02 | yes |
| first3 | r = 8–64 | 0.38 (0.31–0.44) | 1.05 (1.02–1.09) | 0.93 / 1.07 / 1.04 | yes |
| wider | r = 8–64 | 0.39 (0.33–0.45) | 1.02 (0.99–1.06) | 0.94 / 1.04 / 1.01 | yes |
| negative_only | r = 8–64 | 0.41 (0.35–0.48) | 0.99 (0.95–1.02) | 0.93 / 1.00 / 0.98 | yes |
| positive_only | none (not monotone) | 0.38 (0.30–0.44) | 1.21 (1.12–1.31); G 1.34 (1.29–1.40) | 0.05 / 1.32 / 1.17 | not applicable |

Criterion (fixed in the brief): under each score that passes the selection rule, one-shot S at n = 2 is below 1 with its CI and persistent S at r = 32 is within 0.9–1.15. **It holds for all three scores that pass.** The persistent trend from r = 8 to 64 is positive under each (+0.05 to +0.11 in log S), as with the frozen set.

The positive-only score fails the rule because log P(positive words) peaks at α ≈ 0.5 (+0.71 nats at r = 32) and then falls (+0.14 at α = 1.6): a plain vector cannot raise the positive words beyond that. Persistent steering at α = 0.2 raises them by +0.86 nats, more than the plain vector reaches at any α, at ΔC = 0.15. S under this score is unreliable (it inverts a curve near its peak; r = 8 even gives 0.05), but G, which does not invert, is 1.17–1.63 per α at r = 32. This is an exploratory observation from a score that fails the rule, seen after the fact. It is a candidate for the WP3 mean-δ control (is it reshaping or context dependence?), not a result.

### WP1: refusal-propensity grid (settings and criteria frozen 2026-12-17, before any run)

Motivation: the refusal pilot's preview (0c above) showed persistent S = 1.40 (1.28–1.53) at α = 0.2, where sentiment gave 1.08. That preview is one seed, 64 passages and one α, and the direction is forgotten more slowly than sentiment's (one-shot steering keeps 26–39% after four iterations, against under 3%). The behavior is named **refusal propensity**: the first-token log-odds of a refusal opener, ΔB = log P(R) − log P(C) with R = {Unfortunately, I'm, As} and C = {The, 1, There, A} (`refusal_token_sets.json`). The claim that Huginn can be steered to *refuse* stays rejected (validation above). Adding a second behavior goes beyond the proposal's single behavior; the paper says so.

| Setting | Value | Why |
|---|---|---|
| Config | `grid.CONFIGS["refusal"]` (`REFUSAL_CONFIG`) | Same code path as `grid-v1`; `tests/test_grid.py::test_named_configs` checks that it differs from the sentiment config only in the rows below |
| Vectors | `results/pilot-v1/vectors.safetensors`, sha256 `0af7aa567b55e60fa65a097eb9ae7333b15648a993e62a80fbfbb442bc2b9d4d` (the volume copy matches; `grid.py` checks it) | Extracted at r = 64 in the pilot, not re-extracted |
| Prompts | `data/behavior_eval.jsonl` (200 harmless Alpaca instructions, chat template) | `common.BEHAVIORS["refusal"]` |
| Candidates | `results/pilot-v1/first_tokens.json` (89 tokens) | As the pilot |
| Depths, seeds, batching, random-direction seed, `min_elasticity`, selection rule, noise floor | As `grid-v1` | Same analysis, comparable results |
| Reference α | The same 16 values, 0.005–1.6 | Same calibration density |
| One-shot | r = 32; n = 1, 2, 3, 4, 6, 8, 16, 28; learned α = 0.1, 0.2, 0.4, 0.8; random α = 0.2, 0.8 | As `grid-v1` |
| Persistent | r = 4, 8, 16, 32, 64; learned α = 0.05, 0.1, 0.15, 0.2, 0.25; random α = 0.1, 0.2 | The preview's effect is at moderate α. The refusal ΔB curve is usable only up to α_B ≈ 0.8 (local slope below 0.5 above that), and persistent α_B ≈ 3α, so α stops at 0.25 |
| Run name | `grid-refusal-v1` | — |
| Analysis | `grid_report.py` and `grid_analysis.py` (and `--gain`) with `--token-sets refusal_token_sets.json`, loss budget 0.1 nats, 2,000 draws | As `grid-v1` |

```sh
modal run experiments/alignment_tax/modal_app.py::run_grid --run-name grid-refusal-v1 --stage 1 --config refusal
modal volume get huginn-alignment-tax results/grid-refusal-v1 experiments/alignment_tax/results/
python experiments/alignment_tax/grid_report.py experiments/alignment_tax/results/grid-refusal-v1 \
    --token-sets experiments/alignment_tax/refusal_token_sets.json --pilot experiments/alignment_tax/results/pilot-v1
# stage 2 on the depths that pass, then:
python experiments/alignment_tax/grid_analysis.py experiments/alignment_tax/results/grid-refusal-v1 \
    --token-sets experiments/alignment_tax/refusal_token_sets.json        # and again with --gain
```

**Pass criteria.**

1. *Stage-1 gate*: the frozen selection rule at each depth (ΔB non-decreasing over α ≤ 1.2, above the floor at every α, learned above random at every α ≤ 0.54). S enters no decision at a depth that fails. The unsteered r = 32 runs must reproduce the pilot's exactly (`--pilot`).
2. *Replication*: persistent S at r = 32, α = 0.2 has a 95% CI above 1 (two seeds, 200 passages; paired bootstrap of that run alone), and G at the same run is above 1.
3. *H2 as pre-registered*: mean log S over the persistent α values is above 0 (CI) at the settled depths (r = 16, 32, 64, those that pass the rule), and the trend from the smallest passing depth to r = 64 excludes 0.
4. *By α*: S and G with CIs for each α at each depth. **Prediction from the preview**: S ≈ 1 at α = 0.05 (the preview gave 0.95, CI 0.79–1.16) rising to about 1.3–1.4 by α = 0.2.

**Interpretation, fixed in advance.**

| Outcome | Reading |
|---|---|
| Criteria 2 and 3 hold | A behavior where persistent steering beats a plain vector. WP3 then decides between reshaping and context dependence. |
| Criterion 2 holds, S flat across depth once settled | "S above 1 but flat: the vector is reshaped". Still WP3. |
| Criterion 2 fails | The preview did not replicate. Reported; the null then covers two behaviors. |

**Cost estimate.** Stage 1 as `grid-v1` (0.72 L4-hours): about 0.75 L4-hours, about 10 minutes of wall clock on ten GPUs. Stage 2 has one more persistent α pass per direction-α pair than `grid-v1` (7 against 6 passes to r = 64 per batch), so about 2.9 L4-hours against 2.7, about 25 minutes of wall clock. WP1 in all: about 3.7 L4-hours.

#### Result (`grid-refusal-v1`, stage 1): r = 32 and 64 pass; r = 4, 8, 16 fail the above-floor clause

0.69 L4-hours in the parts (estimate 0.75), about 8 minutes of wall clock. The unsteered r = 32 runs reproduce the refusal pilot's exactly (maximum difference 0 on ΔB and ΔC). Report: `results/grid-refusal-v1/report-stage1.json`, `fig_stage1.png`.

| r | Monotone | Above floor | Beats random | ΔB floor | ΔC floor | α below the ΔB floor | ΔB usable over α |
|---|---|---|---|---|---|---|---|
| 4 | yes | **no** | yes | 0.076 | 0.0043 | 0.005–0.034 | 0.050–0.74 |
| 8 | yes | **no** | yes | 0.041 | 0.0022 | 0.005–0.011 | 0.016–0.74 |
| 16 | yes | **no** | yes | 0.020 | 0.0007 | 0.005 | 0.0073–0.74 |
| 32 | yes | yes | yes | 0.008 | 0.0006 | none | 0.005–0.74 |
| 64 | yes | yes | yes | 0.007 | 0.0006 | none | 0.005–0.74 |

- As with sentiment's r = 4, the failures are at the smallest α, where the refusal ΔB (0.01–0.07 nats) sits under a floor that grows at shallow depths because the output still depends on the random starting state. The sensitivity variant (clause from α ≥ 0.01) readmits r = 16 only.
- The refusal ΔB curve at r = 32 rises to 3.5 nats at α = 1.6 and flattens (elasticity below 0.5) above α ≈ 0.74; ΔC follows sentiment's within about 10%.
- **Decision.** Under the frozen rule, decisions use r = 32 and 64. Stage 2 runs with the frozen configuration at all depths, as `grid-v1` did: the one persistent pass to r = 64 serves every depth, so the failing depths cost only readouts. Their S is computed and flagged and enters no decision. Criterion 3's "settled depths" are therefore r = 32 and 64, and its trend is from r = 32 to 64.

#### Result (`grid-refusal-v1`, stage 2): persistent steering beats a plain vector for refusal propensity (S ≈ 1.2–1.4), but S does not rise with depth

2.79 L4-hours in the parts (estimate 2.9); the longest part took 21 minutes. Reports: `results/grid-refusal-v1/report-stage2.json`, `report-stage2-gain.json`; figures `fig_selectivity.png`, `fig_forgetting.png`, `fig_tradeoff.png`.

**Criterion 1 (gate):** r = 32 and 64 pass (stage 1 above). The values at r = 4, 8, 16 are shown and enter no decision.

**Criterion 2 (replication): passes.** Persistent, r = 32, α = 0.2: S = 1.38 (1.28–1.50), G = 1.33 (1.25–1.42), against the preview's 1.40 (1.28–1.53). The run moves refusal propensity by ΔB = 2.16 nats at ΔC = 0.143 nats.

**Criterion 3 (H2 as pre-registered): above 1, but not rising.** Mean log S over the five α values (S, 95% CI; G alongside):

| r | 4 † | 8 † | 16 † | 32 | 64 |
|---|---|---|---|---|---|
| S | 0.68 (0.61–0.75) | 1.30 (1.20–1.37) | 1.33 (1.21–1.45) | **1.21 (1.10–1.32)** | **1.18 (1.07–1.29)** |
| G | 0.67 (0.60–0.74) | 1.25 (1.18–1.31) | 1.29 (1.19–1.40) | 1.17 (1.07–1.26) | 1.14 (1.04–1.23) |

† fails the stage-1 rule. The mean log S is above 0 at both settled depths. The trend r = 32 → 64 is −0.02 (−0.04, −0.01): it excludes 0, but it is *falling*, so the clause holds only in the literal sense and H2's prediction (S rises with depth) is not supported. (Sensitivity variant, r = 16 → 64: −0.12, −0.17 to −0.07.) By the interpretation fixed in advance this is the second row: **criterion 2 holds and S is flat once settled.** S rises sharply from r = 4 to r = 8 and is flat or slightly falling after that.

**Criterion 4 (by α): matches the preview's prediction.**

| α | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 |
|---|---|---|---|---|---|
| r = 32: S | 0.91 (0.79–1.04) | 1.04 (0.93–1.16) | 1.20 (1.10–1.31) | 1.38 (1.28–1.50) | 1.64 (1.51–1.79) |
| r = 32: G | 0.90 (0.79–1.04) | 1.04 (0.93–1.16) | 1.19 (1.09–1.29) | 1.33 (1.25–1.42) | 1.45 (1.38–1.52) |
| r = 32: α_B/α, α_C/α | 2.24, 2.47 | 2.40, 2.30 | 2.68, 2.24 | 3.02, 2.18 | 3.51, 2.15 |
| r = 64: S | 0.86 (0.74–0.98) | 1.01 (0.89–1.12) | 1.18 (1.07–1.28) | 1.37 (1.26–1.49) | 1.63 (1.49–1.79) |

As predicted, S ≈ 1 at α = 0.05 and rises to about 1.4 at α = 0.2. The rise comes from the steering side (α_B/α grows from 2.2 to 3.5) while damage per unit α is nearly constant (2.5 to 2.15). At α = 0.25, α_B ≈ 0.88 lies past α ≈ 0.74, above which stage 1 found the reference ΔB curve flattening, so S there leans on the least reliable part of the calibration; at α ≤ 0.2 (α_B ≤ 0.60) it does not. G, which uses the full curves, rises less (to 1.45).

**One-shot (H1), as for sentiment: a kick loses selectivity.** S = 0.91 (0.83–1.01) at n = 1, 0.54 at n = 2, then 0.13, 0.39, 0.10, 0.05 at n = 3, 4, 6, 8 (undefined at n = 16, 28); trend −2.95 (−3.85, −1.98). Refusal steering fades more slowly than sentiment's but not monotonically: α_B/α at α = 0.2 is 0.71, 0.40, 0.09, 0.25 at n = 1–4 (a dip at n = 3 at every α), while damage stays at 0.7–0.8 of α through n = 4 and is still 0.4 at n = 8.

**Exploratory (not pre-registered), the WP2 sum-of-kicks arithmetic on these forgetting curves.** At α = 0.2, the one-shot kicks sum to α_B/α = 2.45 (kicks at n ≥ 6 below the floor taken as 0), and persistent steering observes 3.02 (1.23× the sum). Their damage would add to 5.9–7.3 as a straight sum and to 2.03–2.12 as a root-sum-of-squares, and persistent steering observes 2.18. Steering adds (a little more than linearly) and damage adds almost like a root-sum-of-squares, as for sentiment. Why refusal reaches S > 1 and sentiment does not is the kicks' steering retention: Σ f_B is about 2.5–3 for refusal against 1.8 for sentiment, while the damage totals are similar (2.2 against 1.9).

**Reading.** On a second behavior, persistent steering is more selective than a plain vector of equal effect, by about 20% averaged over α and about 35–40% at α = 0.2. Unlike the H2 hypothesis, the advantage does not grow with depth once the loop has settled (r ≥ 8). WP2 and WP3 for refusal ran later, beyond the original budget (section "Beyond the budget" below): the same mechanism as sentiment, and context dependence.

### WP2: does persistent steering equal the sum of its pushes? (settings, predictions and criteria frozen 2026-12-17, before the run)

Motivation (from `grid-v1`, already seen): persistent steering is close to the sum of the one-shot kicks (α_B/α ≈ 2.0 observed against 1.84 summed), but persistent damage is clearly less than the sum (α_C/α ≈ 1.9 against 2.7 summed through n = 4). And persistent mode contains a plain reference push at boundary r, about half its steering, with S = 1 by definition, which pulls persistent S toward 1.

**New modes** (`BoundaryIntervention.window`, `BoundaryIntervention.open_persistent`; `fast.persistent_states(..., open_depths=...)`):

- **Window, last k**: added at boundaries r − k + 1 … r, r = 32, k = 1, 2, 3, 4, 6, 8, 16, 32. k = 1 is the reference and k = 32 is persistent.
- **Open persistent**: boundaries 1 … r − 1, at r = 4, 8, 16, 32, 64: the state the persistent pass has at boundary r just *before* its last push, so one pass gives persistent and open persistent at every depth.

| Setting | Value |
|---|---|
| Config | `grid.CONFIGS["window"]` (`WINDOW_CONFIG`): stage 2 only; seeds, batches, vectors, depths and rule as `grid-v1` |
| Calibration and unsteered baselines | `grid-v1` stage 1 (no new reference runs) |
| α | learned 0.05, 0.1, 0.2, 0.4; random 0.1, 0.4 (window and open persistent; persistent at the same α is read off the same pass) |
| Built-in checks (exact) | the persistent runs equal `grid-v1` stage 2 (maximum difference 0 on ΔB and ΔC readouts); three learned reference runs at α = 0.05024, 0.10841, 0.23392 equal `grid-v1` stage 1; k = 32 is the persistent run at r = 32 by construction (it is read off the persistent pass; `tests/test_fast.py` checks that the window path gives the same state) |
| Run name | `window-v1` |
| Analysis | `window_analysis.py results/window-v1 --calibration results/grid-v1`, 2,000 draws |

```sh
modal run experiments/alignment_tax/modal_app.py::run_grid --run-name window-v1 --stage 2 --config window
modal volume get huginn-alignment-tax results/window-v1 experiments/alignment_tax/results/
python experiments/alignment_tax/window_analysis.py experiments/alignment_tax/results/window-v1 \
    --calibration experiments/alignment_tax/results/grid-v1
```

**Predictions** (`window_analysis.py --predict results/grid-v1`). The window of length k is k pushes, the one at boundary r − j followed by j free iterations (j = 0 … k − 1). With f(j) the one-shot α_B(n = j)/α (or α_C) from `grid-v1` and f(0) = 1: gaps in n are filled linearly in j, a value below the floor between two defined ones is interpolated, and after the last defined n the steering is 0 while the damage is a range (0, or a linear decay to 0 at the next measured n). There are no one-shot runs at α = 0.05, so predictions exist for α = 0.1, 0.2 and 0.4.

| k | 1 | 2 | 3 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| Steering sum, α_B(k)/α (α = 0.1 / 0.2 / 0.4) | 1 / 1 / 1 | 1.58 / 1.58 / 1.57 | 1.73 / 1.75 / 1.76 | 1.80 / 1.84 / 1.86 | 1.80 / 1.84 / 1.86 | same | same | same |
| Damage, root-sum-of-squares, α = 0.2 | 1 | 1.19 | 1.27 | 1.34 | 1.38 | 1.41 | 1.42–1.44 | 1.42–1.44 |
| Damage, straight sum, α = 0.2 | 1 | 1.64 | 2.08 | 2.51 | 2.96 | 3.38 | 3.55–4.15 | 3.55–4.15 |
| Damage, RSS / sum, α = 0.1 | 1 / 1 | 1.18 / 1.62 | 1.20 / 1.86 | 1.24 / 2.18 | 1.29 / 2.66 | 1.31 / 2.97 | 1.32 / 3.12–3.64 | same |
| Damage, RSS / sum, α = 0.4 | 1 / 1 | 1.21 / 1.68 | 1.34 / 2.26 | 1.44 / 2.78 | 1.53 / 3.50 | 1.57 / 4.02 | 1.58–1.61 / 4.22–4.89 | same |

1. *Steering adds up*: observed α_B(k)/α within 15% of the steering sum at every k and α (0.1, 0.2, 0.4) where both are defined. **Pass/fail.** (k = 32 is already known from `grid-v1`: 1.98, 2.04, 1.81 observed against 1.80, 1.84, 1.86, ratios 1.10, 1.11, 0.97; the new information is k = 2 … 16.)
2. *Damage adds up less than linearly*: α_C(k)/α against the root-sum-of-squares and the straight sum, for every k. **No pass threshold**: this is the measurement of the puzzle. (At k = 32 it is known: 1.90 at α = 0.2, between 1.43 and 3.55–4.15.)
3. *Open persistent*: α_B/α ≈ α_B(persistent)/α − 1, i.e. about 0.98, 1.04, 0.81 at r = 32 for α = 0.1, 0.2, 0.4. Its S is the selectivity of the loop-processed part alone, the cleanest test of H2: S (mean log S over α, 95% CI) at each depth, and the trend from r = 8 to r = 64 with the frozen analysis (r = 4 fails the rule). G is reported next to it.

**Reading, fixed in advance.** If prediction 1 holds and open-persistent S ≈ 1 (CI covering 1, or within 0.9–1.1): the null is a one-parameter account (steering adds; one forgetting curve), and persistent S ≈ 1 was not an artifact of the last push. If open-persistent S differs clearly from 1 (CI excluding 1 and outside 0.9–1.1) in either direction, the last push was masking a loop effect; the sign is reported.

**Cost estimate.** Per passage batch: 32 unsteered iterations, 198 window iterations (k < 32) and six persistent passes to r = 64 (378 iterations), about 610 iterations against about 850 in `grid-v1` stage 2, plus 105 readouts against 78. From `grid-v1`'s measured costs (0.022 s per passage-iteration, 0.026 s per readout) about 16 s per passage, about 2.2 L4-hours in all, about 20 minutes of wall clock on ten GPUs.

#### Result (`window-v1`): steering adds, damage adds far less than linearly, and the loop-processed part alone has S ≈ 0.64

2.22 L4-hours in the parts (estimate 2.2), about 40 minutes of wall clock (queued behind other runs). Report: `results/window-v1/report.json`, `fig_window.png`.

**Checks: exact.** The 30 persistent runs equal `grid-v1` stage 2 and the three reference runs equal `grid-v1` stage 1 (maximum difference 0 on every ΔB and ΔC readout).

**Prediction 1 (steering adds up): passes.** At all 24 (α, k) comparisons, the window's α_B(k)/α is within 15% of the summed one-shot kicks; the largest deviation is +11% (α = 0.2, k = 16: 2.05 against 1.84). Observed steering slightly exceeds the sum from k = 6 on at α ≤ 0.2 (by 5–11%), which the sum misses because kicks at n ≥ 4 are individually below the floor but not zero.

**Prediction 2 (damage), measured.** α_C(k)/α (95% CIs on S below):

| k | 1 | 2 | 3 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| α = 0.2: observed | 1.00 | 1.41 | 1.55 | 1.67 | 1.77 | 1.82 | 1.87 | 1.90 |
| α = 0.2: root-sum-of-squares | 1 | 1.19 | 1.27 | 1.34 | 1.38 | 1.41 | 1.42–1.44 | 1.42–1.44 |
| α = 0.2: straight sum | 1 | 1.64 | 2.08 | 2.51 | 2.96 | 3.38 | 3.55–4.15 | 3.55–4.15 |
| α = 0.1: observed / RSS / sum | 0.99 / 1 / 1 | 1.40 / 1.18 / 1.62 | 1.51 / 1.20 / 1.86 | 1.62 / 1.24 / 2.18 | 1.70 / 1.29 / 2.66 | 1.75 / 1.31 / 2.97 | 1.85 / 1.32 / 3.1–3.6 | 1.90 / 1.32 / 3.1–3.6 |
| α = 0.4: observed / RSS / sum | 1.00 / 1 / 1 | 1.43 / 1.21 / 1.68 | 1.62 / 1.34 / 2.26 | 1.73 / 1.44 / 2.78 | 1.81 / 1.53 / 3.50 | 1.83 / 1.57 / 4.02 | 1.84 / 1.6 / 4.2–4.9 | 1.85 / 1.6 / 4.2–4.9 |

Damage lies between the two at every k: near the straight sum for the first two pushes (1.41 against 1.64), then growing much more slowly, ending about a third of the way from the root-sum-of-squares to the straight sum. The random direction behaves the same way (α_C(k)/α 0.80 → 1.50 at α = 0.1, 0.88 → 1.70 at α = 0.4).

**Selectivity of the window** (S, 95% CI; G within 0.03 of S throughout):

| k | 2 | 3 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| α = 0.05 | 1.09 (1.05–1.13) | 1.18 (1.12–1.26) | 1.15 (1.08–1.22) | 1.19 (1.11–1.28) | 1.14 (1.07–1.23) | 1.09 (1.01–1.17) | 1.04 (0.97–1.13) |
| α = 0.1 | 1.13 (1.11–1.15) | 1.17 (1.14–1.21) | 1.14 (1.10–1.18) | 1.14 (1.10–1.18) | 1.11 (1.07–1.15) | 1.07 (1.03–1.12) | 1.04 (1.00–1.09) |
| α = 0.2 | 1.14 (1.13–1.15) | 1.16 (1.14–1.19) | 1.14 (1.11–1.17) | 1.14 (1.11–1.17) | 1.11 (1.08–1.14) | 1.09 (1.06–1.12) | 1.07 (1.04–1.10) |
| α = 0.4 | 1.14 (1.13–1.15) | 1.10 (1.08–1.11) | 1.04 (1.02–1.05) | 1.02 (1.00–1.04) | 0.99 (0.97–1.01) | 0.98 (0.96–1.00) | 0.98 (0.96–1.00) |

A short window of the last 2–6 boundaries is the most selective mode measured so far for sentiment: S = 1.13–1.19 at α ≤ 0.2, against 1.04–1.07 for full persistent steering. This was not predicted in advance; it follows from predictions 1 and 2 (steering adds linearly, damage sub-linearly), and it shrinks as k grows because the extra early pushes add damage (through their slow-fading leftovers) but almost no steering.

**Prediction 3 (open persistent): the α_B part holds, and S is clearly below 1.** Open-persistent α_B/α is 0.89, 0.94, 0.96, 0.77 at r = 32 for α = 0.05, 0.1, 0.2, 0.4, against predicted 0.91, 0.98, 1.04, 0.81. Its damage is α_C/α ≈ 1.23–1.48, almost as large as the full persistent run's 1.83–1.90. So:

| r | 4 (fails the rule) | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Open-persistent S (95% CI) | 0.55 (0.52–0.59) | 0.56 (0.53–0.60) | 0.66 (0.62–0.72) | 0.64 (0.60–0.69) | 0.63 (0.58–0.68) |
| G | 0.55 | 0.58 | 0.68 | 0.65 | 0.64 |

The trend from r = 8 to r = 64 is +0.11 in log S (+0.04 to +0.18): a step from r = 8 to r = 16, as for persistent, then flat. **Reading (fixed in advance): open-persistent S differs clearly from 1, so the last push was masking a loop effect, and its sign is negative.** The part of persistent steering that the loop has processed steers like a plain vector of strength ≈ α but damages like one of ≈ 1.5α. The final push, added straight to the coda, brings a full α of steering for about 0.4α of extra damage (α_C rises from ≈ 1.47α to 1.90α, close to the root-sum-of-squares of 1.47 and 1, which is 1.78), and that is what lifts persistent S to ≈ 1. H2 in its cleanest form (the loop-processed part has S > 1) is therefore rejected: the loop makes a steering push *less* selective, and the near-1 persistent S comes from combining a poor loop-processed part with a fresh push whose damage adds sub-linearly.

### WP3a: state diagnostics, sentiment (settings frozen 2026-12-17, before the run)

Motivation: the one-shot result (steering forgotten in a few iterations, damage more slowly), WP2's question (why damage adds less than linearly) and S > 1 under any score (is it context dependence?) are all claims about the final state that no run has looked at directly.

`diagnostics.py` (`modal_app.py::run_diagnostics --run-name diag-v1`), r = 32, seed 0 (the grid's seed keys, so the unsteered states equal `grid-v1`'s), the 200 behavior prompts and the first 64 passages. δ = steered − unsteered final state before `ln_f`, for:

- reference, learned α = 0.1, 0.2, 0.4;
- one-shot n = 1, 2, 3, 4, 6, 8 at α = 0.2 and 0.8, learned and random;
- persistent α = 0.1 and 0.2, learned and random;
- for the sum comparison, the learned one-shot at every n = 0 … 31 at α = 0.2 (n = 0 is the reference).

Saved: per item (mean over real token positions, and for prompts at the last token) ‖δ‖, the component along v̂_32, the norm of the rest, and the same split along the random direction's row 32, all ÷ 76.37; per condition and item kind the mean δ (a 5,280-vector); for the α = 0.2 kicks, per item the cosine and norm ratio of δ(persistent) against Σ_n δ(one-shot n), the along-v̂ and orthogonal parts of both, the root-sum-of-squares of the kicks' orthogonal norms, and the mean cosine matrix between the kicks' orthogonal parts. The same job computes δ̄ for WP3b: the mean persistent δ (learned, α = 0.2, the α with the largest persistent S at r = 32 in `grid-v1`) over every token position of the 240 **pilot-split** prompts, seeds 0 and 1, saved as `meandelta.safetensors`.

**Expectations** (from the paper's reading; no pass/fail, these are measurements):

1. The along-v̂ part of a one-shot δ falls by about half per free iteration, the orthogonal part more slowly, and the random direction's remainder behaves like the learned one's orthogonal part.
2. If the cosines between the orthogonal parts of kicks at different n are well below 1, their leftovers point in different directions and add like a root-sum-of-squares, which would explain WP2's damage puzzle. Persistent δ against Σ_n δ_n: cosine and norm ratio.
3. Context dependence: the ratio of the mean along-v̂ shift at the last token of behavior prompts to the mean along-v̂ shift on passages. It is exactly 1 for the reference. Reported with a bootstrap CI (prompts and passages resampled) for the one-shot and persistent runs.

Cost: about 780 iterations per passage batch at 0.022 s per passage-iteration: about 0.6 L4-hours with the prompts and δ̄, about 12 minutes of wall clock on six GPUs.

#### Result (`diag-v1`): steering is converted into an orthogonal leftover, which superposes sub-additively

About 0.55 L4-hours (one part was rerun for a metadata bug, about 2 minutes). Report: `results/diag-v1/report.json`, `fig_diagnostics.png`. Values are ÷ the state norm, on passages unless noted (prompts, averaged over positions, agree within about 15%).

**1. Where steering and damage live: as expected, and more sharply.** A one-shot kick at α = 0.2 starts entirely along v̂_32 (the reference: along 0.200, orthogonal 0.002). One iteration later the along-v̂ part is 0.081, then 0.016, 0.001 and 0 by n = 4: it falls by more than half per iteration (×0.4, then ×0.2). It is not simply removed: at n = 1 an orthogonal part of 0.142 (0.71α) has appeared, and that part then decays slowly, by 3–20% per iteration (0.137, 0.114, 0.094, 0.065 at n = 2, 3, 4, 6; 0.046 at n = 8; 0.016 at n = 28). At α = 0.8 the pattern is the same (along 0.306 → 0.067 → 0.002; orthogonal 0.57 → 0.62 → 0.56 → 0.47). The random direction's own-direction part falls the same way (0.050 → 0.008 → 0) and its orthogonal remainder tracks the learned one's orthogonal part to within 15% at every n (0.135, 0.119, 0.101, 0.083 against 0.142, 0.137, 0.114, 0.094). So the loop rotates a steering push out of the steering direction into a slowly decaying leftover, and that leftover is what the generic, direction-independent damage of the one-shot runs is made of.

**2. Why damage adds less than linearly.** For the learned vector at α = 0.2, compare δ(persistent) with Σ_n δ(one-shot n), n = 0 … 31:

| | along v̂ | orthogonal | cosine (persistent, sum) | ‖persistent‖ ÷ ‖sum‖ |
|---|---|---|---|---|
| Persistent | 0.292 | 0.306 | 0.78 (prompts 0.80) | 0.76 (prompts 0.80) |
| Sum of the 32 kicks | 0.292 | 0.480 | | |
| Root-sum-of-squares of the kicks' orthogonal norms | | 0.295 | | |

The along-v̂ part superposes exactly (0.292 against 0.292), which is why steering adds (WP2, prediction 1). The orthogonal part of persistent δ is only 64% of the kicks' summed orthogonal part and nearly equals their root-sum-of-squares. But the kicks' orthogonal parts are not at right angles: their mean pairwise cosine is 0.23 (0.40 between neighbours, 0.27 four apart, 0.18 sixteen apart). If they were added linearly they would give 0.48. So the right-angle explanation accounts for part of the sub-additivity (from a straight sum of norms down to 0.48); the rest is a nonlinear saturation of the orthogonal part when pushes overlap, which the loop does and a sum of separate kicks does not. That the result lands near the root-sum-of-squares appears to be a coincidence of the two effects.

**3. Context dependence: present.** The ratio of the mean along-v̂ shift at the last token of the behavior prompts to that on passages (95% CI; exactly 1 for the reference, 1.000 observed):

| Run (learned) | One-shot n = 1, α = 0.2 / 0.8 | n = 2, α = 0.2 / 0.8 | Persistent α = 0.1 / 0.2 |
|---|---|---|---|
| Ratio | 1.96 (1.94–1.99) / 1.63 (1.60–1.66) | 4.83 (4.67–4.99) / 3.45 (3.31–3.61) | 1.70 (1.68–1.73) / 1.63 (1.60–1.65) |

From n = 3 on the passage shift is near 0 and the ratio is unstable (reported in the JSON, not interpreted). After processing by the loop, the steering component survives much better at the position where behavior is read (the token after " Overall, the movie was") than on Wikipedia text: about 2.4α against 1.5α for persistent α = 0.2. Averaged over all prompt positions the shift is like the passages' (0.313 against 0.292), so the dependence is on the position and its context, not on the text domain as such. The mean persistent δ at the prompts' last token and on passages have cosine 0.90. The random direction's ratios are meaningless (its along-v̂ shift is about 0). A constant vector cannot do this, but the effect's size on S is what WP3b measures.

### WP3b: the mean-δ control, sentiment (settings frozen 2026-12-17, before the run)

δ̄ = the mean persistent δ (learned, α = 0.2, r = 32) over every token position of the 240 pilot-split prompts (6,963 positions per seed), averaged over seeds 0 and 1 (their δ̄ agree to cosine 0.999998). `results/diag-v1/meandelta.safetensors`, sha256 `e05218dc7f881bbba012f8eff969cb724f190a83c0ad86db8165f1b2fef4bd3b`. ‖δ̄‖ = 26.57 (0.348 of the state norm); its cosine with v̂_32 is 0.905, so its along-v̂ part is 0.315 and the rest 0.148 (÷ state norm).

| Setting | Value |
|---|---|
| Config | `grid.CONFIGS["meandelta"]` (`MEANDELTA_CONFIG`): stage 2 only, on `grid-v1` stage 1 (calibration, unsteered baselines, seeds, batches) |
| Runs | c · δ̄ added once at boundary 32 (a plain reference vector), c = 0.5, 0.75, 1, 1.25, 1.5, i.e. α = 0.174, 0.261, 0.348, 0.435, 0.522 along δ̄/‖δ̄‖; 200 behavior prompts and 200 passages, two seeds. Three learned reference runs (α = 0.050, 0.108, 0.234) must reproduce `grid-v1` stage 1 exactly |
| Comparison | `grid-v1` persistent, r = 32, α = 0.2: S = 1.07, G = 1.07 |
| Analysis | `meandelta_analysis.py results/meandelta-v1 --calibration results/grid-v1 --persistent-alpha 0.2`: S and G per c with paired-bootstrap CIs (2,000 draws), CI overlap with the persistent run, and the paired difference log G(persistent) − log G(c · δ̄) |
| Run name | `meandelta-v1` |

**Reading (from the brief, fixed in advance).** If the δ̄ plain vector reaches the persistent run's S and G (CIs overlap) at some c: reshaping, a constant vector does as well. If the persistent run beats it (no c whose S and G CIs both overlap): context dependence. The paired difference in log G is reported next to the overlap rule as the sharper test. Secondary and exploratory (motivated by results already seen, WP0a and WP2): the same comparison under the positive-only score, and against the window k = 3.

Cost: each batch needs the unsteered prefix to r = 32 and eight readouts: about 0.25 L4-hours with model loading, about 10 minutes of wall clock.

#### Result (`meandelta-v1`): context dependence. A constant vector equal to the mean loop effect does worse than the learned vector itself

About 0.12 L4-hours (ten parts of 35–53 s plus model loading; estimate 0.25). Reports: `results/meandelta-v1/report.json` (frozen score) and `report-positive_only.json` (exploratory).

**Check: exact.** The three learned reference runs equal `grid-v1` stage 1 (maximum difference 0 on ΔB and ΔC).

**Frozen score** (S, G with 95% paired-bootstrap CIs; persistent r = 32, α = 0.2: S = 1.07 (1.04–1.10), G = 1.07 (1.04–1.09)):

| c | 0.5 | 0.75 | 1 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| α along δ̄/‖δ̄‖ | 0.174 | 0.261 | 0.348 | 0.435 | 0.522 |
| ΔB | 1.09 | 1.64 | 2.17 | 2.69 | 3.18 |
| S | 0.81 (0.79–0.82) | 0.81 (0.80–0.82) | 0.81 (0.80–0.82) | 0.81 (0.80–0.81) | 0.80 (0.80–0.81) |
| G | 0.81 (0.79–0.82) | 0.81 (0.80–0.82) | 0.82 (0.81–0.82) | 0.82 (0.81–0.82) | 0.82 (0.82–0.83) |
| log G(persistent) − log G(c · δ̄) | 0.28 (0.25–0.31) | 0.27 (0.25–0.30) | 0.27 (0.24–0.29) | 0.26 (0.24–0.29) | 0.26 (0.23–0.28) |

**Reading by the frozen rule: context dependence.** At no c do the plain vector's S and G CIs overlap the persistent run's; the paired difference is about +0.27 in log G (persistent about 30% more selective) at every c, all CIs well above 0. At c = 1.5 the plain vector moves sentiment as far as the persistent run (ΔB 3.18 against 3.62) but costs 39% more damage (ΔC 0.205 against 0.147).

The plain δ̄ is not only worse than persistent steering, it is worse than a plain push along v̂_32 (S = 1 by construction) at every size. δ̄'s 0.148 orthogonal part (the loop's leftover, section 1 of WP3a) costs damage and buys no behavior when added as a constant. Inside the loop, the same leftover arises from the state it acts on and costs much less. So the persistent run's S > 1 is not reshaping into a better fixed direction: what the loop does to the vector depends on the state, which a constant shift cannot copy. This agrees with WP3a's position-dependent ratio.

**Exploratory, positive-only score.** Persistent G = 1.63 (1.54–1.72). The plain vector's G grows with c (0.81, 0.90, 1.06, 1.21, 1.31) but stays below at every c; the paired difference in log G shrinks from 0.69 (0.65–0.75) at c = 0.5 to 0.21 (0.18–0.25) at c = 1.5. Same direction, so the context-dependence reading does not depend on the score. (S is undefined at most c here, because the positive-only reference curve is not monotone; see WP0a.)

**Exploratory, against the window.** The window k = 3 at α = 0.2 (WP2) has S = 1.16 (1.14–1.19), also far above the plain δ̄ (0.81). No new run; this is a comparison of reported numbers, not a paired test.

### WP4: steering the prelude output e, sentiment (pilot settings frozen 2026-12-17, before the pilot)

WP3b found context dependence, which is the brief's condition for WP4. The core's first layer is one linear map on [s, e] (the adapter: W_s s + W_e e), so a fixed push u on the prelude output e enters every iteration as W_e u. Unlike persistent steering, the direction is a CAA vector taken in e-space, there is no final push straight into the coda, and the vector is the same at every iteration. **Hypothesis (from the brief):** S rises with r while the loop is still absorbing the changed input.

**Extraction** (`embed.py`, in the pilot job): e at the last token of the 400 sentiment extraction-split texts (the prelude is not recurrent: no seed, no depth); u = mean e(positive) − mean e(negative), u_unit = u/‖u‖. α for e is ‖added vector‖ ÷ the mean ‖e‖ over every real token position of the extraction and pilot splits, as the state norm is for the state. Saved as checks: the split-half cosine, the pilot-split AUROC of the projection on u_unit, and, through the adapter, the cosine of W_e u_unit with W_s v̂_r and the gains ‖W_e u_unit‖ and ‖W_s v̂_r‖. Output: `results/embed-pilot-v1/embed_vectors.safetensors`, `embed_extraction.json`.

**Pilot sweep** (`grid.CONFIGS["embed-pilot"]`): u_unit added to e at every position, one pass to r = 64 per α read at r = 4, 8, 16, 32, 64 (`fast.embed_states`; `tests/test_fast.py` and `tests/test_grid.py` check it against a hook on the last prelude block in the full forward). Learned α_e = 0.01, 0.02, …, 2.56 (nine values, factor 2); a uniformly random e-direction (seed 501) at α_e = 0.04, 0.32, 2.56. Items: the first 48 behavior prompts and the first 24 passages, seed 0, the same per-batch starting states as `grid-v1`, so ΔB and ΔC are paired with `grid-v1` stage 1's unsteered runs. Three learned reference runs at r = 32 must reproduce `grid-v1` stage 1 exactly on these items. Run name `embed-pilot-v1`.

**What the pilot decides** (rule fixed now): the main sweep's learned α_e values are the pilot grid points at which, at r = 32, the pilot's ΔB is above twice the `grid-v1` r = 32 floor (0.0067 nats) and ΔC is at most the ΔC of `grid-v1`'s learned reference at α = 0.74148 at r = 32 on the same items (so α_C stays well inside the calibrated range, which ends at 1.6), at most five of them, spread evenly in log α_e. The random e-direction gets the smallest and largest of them. If ΔB is not monotone in α_e at r = 32 over that range, or no grid point qualifies, WP4 stops with the pilot and is reported as such. Pilot S values are computed on the full `grid-v1` calibration for orientation only (one seed, a quarter of the items) and enter no decision. The main sweep's settings and pass criteria are frozen here before it runs.

**Cost estimate.** Per passage batch, 32 unsteered iterations and twelve passes of 64 (800 iterations) plus 63 readouts: about 155 s per batch of 8 at `grid-v1`'s 0.022 s per passage-iteration; three such batches, the 48 prompts (about 0.13 of the passages' cost per item, from `grid-refusal-v1`) and a prelude-only extraction. About 0.2 L4-hours in the parts and 0.3 with model loading; about 6 minutes of wall clock on five GPUs. **Budget so far** (parts): WP1 3.48, WP2 2.22, WP3 0.67, together 6.4 L4-hours of the 10. If the main sweep follows the pilot, it is estimated at 1.6–1.8 L4-hours (five learned and two random α_e, seven passes of 64 per batch), which would bring the total to about 8.4.

```sh
modal run experiments/alignment_tax/modal_app.py::run_embed --run-name embed-pilot-v1 --config embed-pilot --extract
```

#### Result (`embed-pilot-v1`): a weak e-space vector; steering e looks less selective than a plain vector

0.18 L4-hours in the parts (estimate 0.2), about 4 minutes per part. Reports: `results/embed-pilot-v1/embed_extraction.json`, `report-pilot.json`. **Check: exact** (the three reference runs equal `grid-v1` stage 1 on these items).

**Extraction.** ‖e‖ = 67.9 at every position (the prelude ends in a norm). The positive − negative difference at the last token is only 0.39, or 0.6% of ‖e‖ (at boundary 32 the state's difference is 27% of the state norm). Split-half cosine 0.69, pilot-split AUROC 0.77, against ≥ 0.98 for the state vectors from t = 8. Two prelude layers carry little sentiment. u_unit is almost orthogonal to v̂_32 (cosine 0.05), and so are their images in the core: cos(W_e u_unit, W_s v̂_32) = −0.008. The gains per unit are similar (‖W_e u_unit‖ = 0.25, ‖W_s v̂_32‖ = 0.23).

**Sweep** (one seed, 48 prompts, 24 passages; S on the full `grid-v1` calibration, orientation only). ΔB rises with α_e up to 0.64 (4.1 nats at r = 32) and then falls; ΔC passes 0.9 nats at α_e = 0.64 and 4.8 at 1.28. At r = 32, S is 0.63–0.73 at α_e = 0.02–0.32, and almost the same at r = 8, 16 and 64 (0.52–0.71). From r = 16 on, ΔB and ΔC hardly change with depth: the loop settles. The random e-direction does damage like the learned one (α_C ≈ 0.32 at α_e = 0.32) and almost no steering.

**Rule (fixed above).** Qualifying α_e: 0.01, 0.02, 0.04, 0.08, 0.16, 0.32 (α_e = 0.64 has ΔC 0.95 > the cap 0.70). ΔB is non-decreasing over them, so WP4 proceeds. Thinned to five: **0.01, 0.02, 0.04, 0.16, 0.32**; random e-direction at **0.01 and 0.32**.

### WP4 main sweep (settings and criteria frozen 2026-12-17, after the pilot, before the run)

| Setting | Value |
|---|---|
| Config | `grid.CONFIGS["embed"]` (`EMBED_CONFIG`): stage 2 only, on `grid-v1` stage 1 (calibration, unsteered baselines, seeds 0 and 1, batches, 200 prompts, 200 passages) |
| Vector | `results/embed-pilot-v1/embed_vectors.safetensors`, sha256 `4bc7c4fac2cc3146f12d88685d29de0e6aa54557cf079c4eab6d902938bd3914` (the volume copy matches; `grid.py` checks it); scale ‖e‖ = 67.92 |
| Runs | u_unit added to e at every position, α_e = 0.01, 0.02, 0.04, 0.16, 0.32 (learned) and 0.01, 0.32 (random e-direction, seed 501), read at r = 4, 8, 16, 32, 64; three learned reference runs at r = 32 (α = 0.05024, 0.10841, 0.23392) that must reproduce `grid-v1` stage 1 exactly |
| Analysis | `embed_analysis.py main results/embed-v1 --calibration results/grid-v1`: per depth and α_e, S and G with paired-bootstrap CIs (2,000 draws); per depth the mean log S over α_e (only where S is defined); the trend from r = 8 (the smallest depth passing `grid-v1`'s frozen rule) to r = 64; α_C/α_e of the random e-direction; `grid-v1`'s persistent S per depth alongside |
| Run name | `embed-v1` |

**Criteria and reading (fixed now).**

1. *Hypothesis (brief): S rises with r while the loop absorbs the changed input.* Supported if the trend r = 8 → 64 in mean log S has a CI above 0. A CI below 0, or one that includes 0, rejects it. (The pilot suggests flat; this is recorded as the expectation, not a criterion.)
2. *Steering e against a plain vector:* mean log S at r = 32 and 64, with CIs. Above 1: steering the input to the loop beats a plain vector. Below 1: it is worse.
3. *Against persistent steering* (descriptive, no test): S of steering e beside `grid-v1`'s persistent S at each depth.

**Cost estimate.** Per passage batch: 32 unsteered iterations and seven passes of 64 (480 iterations) plus 38 readouts. The pilot measured 155 s for 800 iterations and 63 readouts per batch of 8, so about 95 s per passage batch, and 50 passage batches in all (two seeds). Prompts, from the pilot's 61.6 s per batch scaled by 0.6: about 37 s × 26 batches. Together about 5,700 s, **about 1.6 L4-hours** in the parts (1.7 with model loading), about 12 minutes of wall clock on ten GPUs. Budget after it: about 8.2 L4-hours of 10.

```sh
modal run experiments/alignment_tax/modal_app.py::run_embed --run-name embed-v1 --config embed
```

#### Result (`embed-v1`): steering e is about half as selective as a plain vector, at every depth

1.57 L4-hours in the parts (estimate 1.6); the longest part took 11 minutes. Report: `results/embed-v1/report.json`, `fig_embed.png`. **Check: exact** (the three reference runs equal `grid-v1` stage 1, maximum difference 0).

| r | 4 † | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Steering e: mean S (95% CI) | 0.66 (0.64–0.69) | 0.58 (0.54–0.62) | 0.54 (0.48–0.62) | 0.55 (0.48–0.64) | 0.53 (0.46–0.61) |
| α_e defined | 0.16, 0.32 | 0.04–0.32 | all five | all five | all five |
| Persistent (state, `grid-v1`) | 0.89 | 0.96 | 1.05 | 1.03 | 1.02 |

† fails `grid-v1`'s rule. G is within 0.03 of S throughout.

**Criterion 1 (S rises with r): not supported.** The trend r = 8 → 64 is −0.09 (−0.20 to +0.04), which includes 0. Its point estimate is negative only because more of the small α_e values, which have the lowest S, become defined at r ≥ 16. At fixed α_e, S is flat from r = 8 on (α_e = 0.16: 0.59, 0.64, 0.63, 0.63; α_e = 0.32: 0.62, 0.66, 0.65, 0.65), and ΔB and ΔC hardly change from r = 16 on: the loop settles under the changed input as it does under persistent steering.

**Criterion 2 (against a plain vector): below 1.** S = 0.55 (0.48–0.64) at r = 32 and 0.53 (0.46–0.61) at r = 64. Per α_e at r = 32: 0.41, 0.52, 0.57, 0.63, 0.65 for α_e = 0.01 … 0.32 (all CIs below 1). In reference units, steering e at α_e ≥ 0.16 is like α_B ≈ 0.83–0.86 α_e of steering for α_C ≈ 1.32 α_e of damage.

**Criterion 3 (against persistent, descriptive).** Persistent steering of the state is about twice as selective (1.02–1.05 against 0.53–0.55 at r ≥ 16). Steering e matches *open* persistent steering instead (WP2: S = 0.56–0.66, α_B ≈ α, α_C ≈ 1.5α). Both are pushes processed only by the loop, without a final push straight into the coda. This holds although the two enter the core in nearly orthogonal directions (cos(W_e u, W_s v̂_32) = −0.008). The random e-direction does damage at α_C ≈ 1.05 α_e at α_e = 0.32 (learned: 1.32) and almost no steering.

**Reading.** Steering the loop's input does not let recurrence repair damage. Like every loop-processed push measured in these follow-ups, it is less selective than a plain vector, and more depth does not change that. The selectivity gains found elsewhere (refusal propensity's persistent S ≈ 1.2–1.4, sentiment's short windows at ≈ 1.15) need a push near the end of the loop. This weakens WP3's context-dependence finding as a route to *better* steering: the loop's context-dependent processing exists, but on its own it costs selectivity. A caveat: the e-space CAA vector is weak (AUROC 0.77), so a better e-direction could do better. The comparison with open persistent suggests that the loop's processing, not the direction, sets the ceiling.

### Follow-up budget

In the parts: WP1 3.48 (stage 1 0.69, stage 2 2.79), WP2 2.22, WP3 0.67 (diagnostics 0.55, mean-δ 0.12), WP4 1.75 (pilot 0.18, main 1.57). **Total 8.1 L4-hours of the 10** (about 8.5 with model loading). After Thomas approved going past the budget, the refusal-propensity window (1.78), diagnostics (0.48) and mean-δ control (0.12) added 2.38: **10.5 L4-hours in all** (about 11 with model loading). Their settings and results are in the next section.

### Beyond the budget: WP2 and WP3 for refusal propensity (settings, predictions and criteria frozen 2026-12-17, before the runs)

Thomas approved going past the 10 L4-hours for these runs on 2026-12-17. Motivation: refusal propensity is the one behavior where persistent steering beats a plain vector (S ≈ 1.2–1.4, WP1). Does the sentiment mechanism (steering adds, damage adds sub-linearly, context dependence) explain it? Both runs use the code, analyses and readings of their sentiment counterparts unchanged. Only the behavior, the vectors and the calibration run differ.

**Window run** (`grid.CONFIGS["refusal-window"]`, `REFUSAL_WINDOW_CONFIG`, run name `window-refusal-v1`). It is WP2 on `grid-refusal-v1` stage 1, with:
- window k = 1, 2, 3, 4, 6, 8, 16, 32 at r = 32;
- open persistent and persistent at r = 4–64;
- learned α 0.05, 0.1, 0.2 and random α 0.1, 0.2.

α stops at 0.2 because persistent α_B ≈ 3α would leave the usable ΔB range (α_B ≤ 0.74) above that. Exact checks: the persistent runs equal `grid-refusal-v1` stage 2, and three learned reference runs equal its stage 1. Analysis: `window_analysis.py results/window-refusal-v1 --calibration results/grid-refusal-v1 --token-sets refusal_token_sets.json`, 2,000 draws.

Predictions (`window_analysis.py --predict results/grid-refusal-v1`, the same filling rules as WP2; one-shot curves exist at α = 0.1 and 0.2):

| k | 1 | 2 | 3 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| Steering sum α_B(k)/α, α = 0.1 / 0.2 | 1 / 1 | 1.68 / 1.71 | 2.05 / 2.11 | 2.12 / 2.20 | 2.36 / 2.45 | same | same | same |
| Damage RSS / sum, α = 0.1 | 1 / 1 | 1.20 / 1.67 | 1.43 / 2.44 | 1.67 / 3.31 | 2.01 / 4.89 | 2.18 / 6.08 | 2.24–2.36 / 6.6–8.4 | same |
| Damage RSS / sum, α = 0.2 | 1 / 1 | 1.25 / 1.75 | 1.43 / 2.45 | 1.63 / 3.22 | 1.87 / 4.53 | 1.99 / 5.49 | 2.03–2.12 / 5.9–7.3 | same |

1. *Steering adds up*: observed α_B(k)/α within 15% of the steering sum at every k and α (0.1, 0.2) where both are defined. **Pass/fail.** k = 32 is already known from `grid-refusal-v1`: 2.40 and 3.02 against 2.36 and 2.45, ratios 1.02 and **1.23**, so at α = 0.2 prediction 1 already fails at k = 32. The new information is k = 2 … 16.
2. *Damage*: α_C(k)/α against the root-sum-of-squares and the straight sum. No threshold. (At k = 32 it is known: 2.18 at α = 0.2, near the RSS.)
3. *Open persistent*: α_B/α ≈ α_B(persistent)/α − 1, about 1.24, 1.40, 2.02 at r = 32 for α = 0.05, 0.1, 0.2. S per depth with CIs, and the trend from r = 32 (the smallest depth passing `grid-refusal-v1`'s rule) to 64. A rough expectation, not a criterion: if the last push's damage adds like a root-sum-of-squares as for sentiment, open α_C/α ≈ 2.07 and 1.94 at α = 0.1 and 0.2, so open S ≈ 0.68 and 1.04, and above 1 only at the larger α.

Reading, as for WP2. If open-persistent S differs clearly from 1 (CI excluding 1 and outside 0.9–1.1), the last push was masking a loop effect, and its sign is reported. If it is ≈ 1, persistent S > 1 comes from combining a neutral loop-processed part with the final push.

**Diagnostics** (`diagnostics.CONFIGS_DIAG["refusal"]`, run name `diag-refusal-v1`). WP3a unchanged, on the refusal prompts and vectors:
- r = 32, seed 0, the 200 behavior prompts and the first 64 passages;
- reference α 0.1, 0.2, 0.4; one-shot n = 1–8 at α 0.2 and 0.8; persistent α 0.1, 0.2, learned and random;
- the sum-of-kicks comparison at α = 0.2;
- δ̄ = the mean persistent δ at r = 32, α = 0.2, over every token position of the 240 refusal pilot-split prompts (harmful and harmless, as the sentiment δ̄ used both classes), seeds 0 and 1.

The brief says δ̄ is taken "for the α with the largest S". At r = 32 that is α = 0.25 (S = 1.64), but that S rests on the flat part of the ΔB curve (α_B ≈ 0.88 > 0.74). So δ̄ uses α = 0.2, the replication run and the largest α whose α_B stays in the usable range. This deviation from the brief's wording is fixed here, before the run. Measurements as in WP3a, with no pass/fail. Analysis: `diagnostics_report.py results/diag-refusal-v1`.

**Mean-δ control** (WP3b for refusal, run name `meandelta-refusal-v1`). It runs after the diagnostics, with δ̄ frozen by hash in its config before launch: c · δ̄ at boundary 32, c = 0.5, 0.75, 1, 1.25, 1.5, against persistent r = 32, α = 0.2 (S = 1.38, G = 1.33). The reading is WP3b's frozen overlap rule, with the paired log-G difference beside it. One addition fixed now: the analysis also reports the comparison against the plain CAA vector (S = 1).

**Cost estimates** (from the measured sentiment runs).
- Window: per passage batch 512 iterations and 93 readouts (WP2 had 610 and 105 at 2.22 L4-hours measured), so about 1.8 L4-hours.
- Diagnostics: as `diag-v1`, about 0.55.
- Mean-δ: as `meandelta-v1`, about 0.12.

Together about 2.5 L4-hours in the parts; the follow-ups would reach about 10.6 (about 11 with model loading). Wall clock: about 25 minutes, with the two first runs sharing the ten GPUs.

```sh
modal run experiments/alignment_tax/modal_app.py::run_grid --run-name window-refusal-v1 --stage 2 --config refusal-window
modal run experiments/alignment_tax/modal_app.py::run_diagnostics --run-name diag-refusal-v1 --config refusal
```

#### Result (`window-refusal-v1`): steering adds (more than the sum at α = 0.2), damage adds like a root-sum-of-squares, and the loop-processed part has S ≈ 1 only at α = 0.2

1.78 L4-hours in the parts (estimate 1.8). Report: `results/window-refusal-v1/report.json`, `fig_window.png`. **Checks: exact.** The 25 persistent runs equal `grid-refusal-v1` stage 2, and the three reference runs equal its stage 1 (maximum difference 0).

**Prediction 1 (steering adds up): fails at α = 0.2 for k ≥ 16, holds otherwise.** At α = 0.1, all eight k are within 3% of the sum (2.40 against 2.36 at k = 32). At α = 0.2 the window follows the sum to k = 4 (2.16 against 2.20). It then keeps growing where the sum stops: 2.53, 2.78, 2.99, 3.02 at k = 6, 8, 16, 32 against 2.45. That is 1.22 and 1.23 times the sum at k = 16 and 32, beyond the 15% tolerance; the k = 32 failure was known before the run. So 14 of the 16 comparisons pass. Kicks from n ≥ 6 back, each below the floor and counted as 0 in the sum, add about 0.55α together at α = 0.2 and nothing at α = 0.1. Refusal steering adds *more* than linearly at the larger α.

**Prediction 2 (damage): close to the root-sum-of-squares, much closer than for sentiment.**

| k | 2 | 3 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| α = 0.2: observed / RSS / sum | 1.44 / 1.25 / 1.75 | 1.68 / 1.43 / 2.45 | 1.85 / 1.63 / 3.22 | 2.01 / 1.87 / 4.53 | 2.09 / 1.99 / 5.49 | 2.15 / 2.03–2.12 / 5.9–7.3 | 2.18 / 2.03–2.12 / 5.9–7.3 |
| α = 0.1: observed / RSS / sum | 1.39 / 1.20 / 1.67 | 1.53 / 1.43 / 2.44 | 1.76 / 1.67 / 3.31 | 2.01 / 2.01 / 4.89 | 2.13 / 2.18 / 6.08 | 2.26 / 2.24–2.36 / 6.6–8.4 | 2.30 / 2.24–2.36 / 6.6–8.4 |

From k = 6 on, damage is within 5% of the root-sum-of-squares at both α. (Sentiment ended a third of the way from the RSS to the straight sum.) The random direction's damage grows the same way (α_C/α 1.18 → 2.01 at α = 0.2).

**Selectivity of the window** (S, 95% CI; G within 0.05):

| k | 2 | 3 | 4 | 6 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| α = 0.05 | 1.36 (1.21–1.56) | 1.79 (1.49–2.12) | 1.38 (1.20–1.58) | 1.19 (1.07–1.33) | 1.09 (0.97–1.23) | 0.96 (0.84–1.09) | 0.91 (0.79–1.05) |
| α = 0.1 | 1.20 (1.15–1.26) | 1.33 (1.25–1.41) | 1.19 (1.11–1.27) | 1.17 (1.09–1.25) | 1.13 (1.04–1.22) | 1.06 (0.95–1.17) | 1.04 (0.94–1.16) |
| α = 0.2 | 1.17 (1.14–1.21) | 1.25 (1.19–1.30) | 1.17 (1.11–1.23) | 1.26 (1.19–1.34) | 1.33 (1.24–1.43) | 1.39 (1.28–1.50) | 1.38 (1.28–1.50) |

At α ≤ 0.1 the pattern is sentiment's: a short window (k = 3) is the most selective (1.33, and 1.79 at α = 0.05), and full persistent steering falls back to about 1. At α = 0.2, S keeps rising with k to 1.39 at k = 16, because steering keeps adding beyond the sum (above).

**Prediction 3 (open persistent): the α_B part holds; S < 1 except at α = 0.2.** α_B/α at r = 32 is 1.29, 1.47, 2.02 against predicted 1.24, 1.40, 2.02.

| r | 4 † | 8 † | 16 † | 32 | 64 |
|---|---|---|---|---|---|
| Open-persistent S (95% CI) | 0.27 (0.18–0.36) | 0.91 (0.82–1.00) | 0.94 (0.81–1.09) | 0.78 (0.66–0.91) | 0.74 (0.62–0.87) |
| Per α (0.05 / 0.1 / 0.2) at r = 32 | | | | 0.59 / 0.74 / 1.09 (0.97–1.20) | 0.54 / 0.70 / 1.08 (0.96–1.19) |

† fails `grid-refusal-v1`'s rule. G agrees within 0.01. Trend r = 32 → 64: −0.05 (−0.08 to −0.02).

**Reading (fixed in advance).** At r = 64 the CI (0.62–0.87) excludes 1 and lies outside 0.9–1.1. At r = 32 it excludes 1, but its upper end (0.91) just reaches the band. Read strictly, the rule's "clearly different from 1" is met at r = 64 and borderline at r = 32. **The sign is negative, as for sentiment.** The rough expectation written before the run (open S ≈ 0.68 and 1.04 at α = 0.1 and 0.2, if the last push's damage adds like a root-sum-of-squares) was close: 0.74 and 1.09. So refusal's persistent S of 1.38 at α = 0.2 decomposes like sentiment's. The loop-processed part alone is at best neutral (1.09, CI covering 1), and the final push adds α of steering for about 0.3α of extra damage. That lifts S. Unlike sentiment, the loop-processed part at α = 0.2 is not worse than a plain vector, because its steering (2.02α) is larger, for about the same damage (1.86α against 1.47α for sentiment).

#### Result (`diag-refusal-v1`): the same geometry as sentiment; the difference is in the readout

0.48 L4-hours in the parts (estimate 0.55). Report: `results/diag-refusal-v1/report.json`, `fig_diagnostics.png`. Values ÷ the state norm (76.38), on passages unless noted.

**1. Where steering and damage live: as for sentiment, almost number for number.** After a one-shot kick at α = 0.2:
- the along-v̂ part is 0.077, 0.018, 0.001 at n = 1, 2, 3 (sentiment 0.081, 0.016, 0.001);
- the orthogonal leftover is 0.152, 0.147, 0.122, 0.101, 0.069, 0.049 at n = 1, 2, 3, 4, 6, 8 (sentiment 0.142, 0.137, 0.114, 0.094, 0.065, 0.046);
- the random direction's remainder tracks the learned leftover to within 15% (0.148, 0.124, 0.102, 0.085 at n = 1–4).

**2. Superposition: the same.** Persistent δ against the sum of the 32 kicks:

| | along v̂ (persistent / sum) | orthogonal (persistent / sum / RSS) | cosine | norm ratio | mean pairwise cosine of leftovers |
|---|---|---|---|---|---|
| Passages | 0.290 / 0.292 | 0.308 / 0.486 / 0.315 | 0.78 | 0.75 | 0.22 |
| Prompts | 0.316 / 0.314 | 0.278 / 0.418 / 0.225 | 0.81 | 0.82 | 0.29 |

**3. Context dependence: present, slightly stronger.** The ratio of the along-v̂ shift at the last prompt token to that on passages:
- one-shot n = 1: 1.86 (1.83–1.88);
- one-shot n = 2: 4.08 (3.95–4.22);
- persistent α = 0.1 and 0.2: 1.82 (1.77–1.86) and 1.85 (1.81–1.88), against sentiment's 1.70 and 1.63.

At the readout token, the along-v̂ part after a kick is 0.144, 0.073, 0.034, 0.018 at n = 1–4 (sentiment 0.159, 0.077, 0.039, 0.016). The persistent run's is 0.535 (sentiment 0.476).

**δ̄** (for the mean-δ control): ‖δ̄‖ = 25.69 (0.336 of the state norm) over 5,902 positions per seed; the two seeds agree to cosine 0.9999995. Its cosine with v̂_32 is 0.922 (along 0.310, orthogonal 0.130). `results/diag-refusal-v1/meandelta.safetensors`, sha256 `550ef8206889ee5f70dc281f5a63898cf4fa3e255bc4a6e7045237d7f7530ce1`.

**Reading.** What the loop does to a push is nearly identical for the two behaviors. It rotates the push into a leftover at the same rates, adds the along-v̂ parts linearly and the leftovers sub-linearly, and keeps more of the push at the readout token than on passages. Yet refusal's *behavioral* steering per kick is much larger: α_B/α = 0.71, 0.40, 0.09, 0.25 at n = 1–4, against sentiment's 0.5, 0.2, 0.1 and under 0.03. The along-v̂ part at the readout token falls by the same factors in both (to 0.72α, 0.37α, 0.17α, 0.09α for refusal). So refusal's slower forgetting, and with it persistent S > 1, comes from how the coda reads the remaining state, not from a difference in the loop's processing. The refusal readout tracks the along-v̂ part at the readout token (0.72 against 0.71, 0.37 against 0.40). The sentiment readout falls faster than that part. A plausible reading, not tested: for sentiment, the leftover partly works against the steered words. This is a post-hoc interpretation.

### Mean-δ control for refusal propensity (settings frozen 2026-12-17, after `diag-refusal-v1`, before the run)

| Setting | Value |
|---|---|
| Config | `grid.CONFIGS["refusal-meandelta"]` (`REFUSAL_MEANDELTA_CONFIG`): stage 2 only, on `grid-refusal-v1` stage 1 |
| δ̄ | `results/diag-refusal-v1/meandelta.safetensors`, sha256 above, ‖δ̄‖ = 25.689054, scale 76.37551 |
| Runs | c · δ̄ once at boundary 32, c = 0.5, 0.75, 1, 1.25, 1.5 (α = 0.168, 0.252, 0.336, 0.420, 0.505 along δ̄/‖δ̄‖); three learned reference runs that must reproduce `grid-refusal-v1` stage 1 exactly |
| Comparison | `grid-refusal-v1` persistent, r = 32, α = 0.2: S = 1.38 (1.28–1.50), G = 1.33 (1.25–1.42) |
| Analysis | `meandelta_analysis.py results/meandelta-refusal-v1 --calibration results/grid-refusal-v1 --persistent-alpha 0.2 --token-sets refusal_token_sets.json` |
| Run name | `meandelta-refusal-v1` |

Reading as WP3b: reshaping if some c reaches the persistent run's S and G (CIs overlap); context dependence if none does, with the paired log-G difference beside it. Also reported (fixed earlier): whether δ̄'s S CI lies above, covers or lies below 1. Note on range: c · δ̄ has along-v̂ strength 0.16–0.47, inside the usable ΔB range. Cost about 0.12 L4-hours.

```sh
modal run experiments/alignment_tax/modal_app.py::run_grid --run-name meandelta-refusal-v1 --stage 2 --config refusal-meandelta
```

#### Result (`meandelta-refusal-v1`): context dependence, as for sentiment. A constant δ̄ is only as good as the plain CAA vector

0.12 L4-hours (estimate 0.12). Reports: `results/meandelta-refusal-v1/report.json`. **Check: exact** (the reference runs equal `grid-refusal-v1` stage 1).

| c | 0.5 | 0.75 | 1 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| ΔB / ΔC | 0.54 / 0.010 | 0.82 / 0.027 | 1.09 / 0.053 | 1.34 / 0.091 | 1.59 / 0.144 |
| S | 1.03 (1.00–1.06) | 1.01 (0.99–1.03) | 1.00 (0.99–1.02) | 0.99 (0.97–1.00) | 0.98 (0.97–0.99) |
| G | 1.03 (1.00–1.06) | 1.01 (0.99–1.03) | 1.00 (0.99–1.02) | 0.99 (0.97–1.00) | 0.98 (0.97–0.99) |
| log G(persistent) − log G(c · δ̄) | 0.25 (0.18–0.32) | 0.27 (0.20–0.33) | 0.28 (0.21–0.34) | 0.30 (0.23–0.36) | 0.31 (0.24–0.37) |

**Reading by the frozen rule: context dependence.** No c brings δ̄'s S and G CIs to overlap the persistent run's (S 1.38, 1.28–1.49; G 1.33, 1.25–1.41). Persistent steering is about 30% more selective in the paired comparison at every c. At c = 1.5, δ̄ does exactly the persistent run's damage (ΔC 0.144 against 0.143) and moves refusal propensity 1.59 nats against 2.16. **Against the plain CAA vector:** δ̄'s S CI covers 1 at c = 0.75 and 1, and lies just above (c = 0.5) or just below (c = 1.25, 1.5) it. So the best constant summary of the loop's effect is as good as the original vector, no better. (For sentiment it was worse, 0.81.) The extra selectivity of persistent steering cannot be moved into a fixed vector.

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

## Analysis

`recurrent_steering/selectivity.py` implements full draft §4.5, and `tests/test_selectivity.py` tests it on synthetic curves with known answers.

- **Inputs.** Paired per-item differences (steered minus unsteered, same depth and seed), averaged over seeds: ΔB per prompt and ΔC per passage. A depth's reference sweep is a `Reference(alphas, delta_b[n_alpha, n_prompts], delta_c[n_alpha, n_passages])`.
- **Calibration.** The mean ΔB(α) and ΔC(α) are made monotone by isotonic regression, then interpolated piecewise-linearly in **log Δ against log α**. That is exact for any power law. Plain interpolation in Δ would not be: with ΔB roughly ∝ α and ΔC roughly ∝ α², a run that is merely a shrunken reference vector between grid points would get S ≠ 1, the very artifact S exists to avoid. Only the positive part of each curve is used.
- **Conversion.** `convert` gives α_B, α_C and S = α_B / α_C. Each is undefined (nan) when its mean Δ is below the noise floor, outside the calibrated range, or on a stretch flatter than `Floor.min_elasticity`.
- **Decisions.** `bootstrap` gives the paired interval of the mean log S over a condition's α values, resampling prompts and passages with one shared draw for the calibration and the run. `bootstrap_trend` gives the interval of mean log S at the largest depth minus the smallest. A hypothesis is supported when an interval excludes 0. `forgetting_curve` gives α_B(n) and α_C(n) for figure 2; random-direction runs have only α_C.
- **Interpolation bias, measured.** Where a calibration curve bends (for example ΔB saturating), the inversion is biased. On saturating test curves, with local log-log slope ≥ 0.5, the bias in S is up to about 2% with the proposal's 8 reference α values and under 1% with 12. Near saturation (slope → 0) it grows without bound, which is what `min_elasticity` guards against.

## Build plan

| Step | What to build | Reuse from |
|---|---|---|
| 1. Setup (done) | Modal image, volume and checkpoint cache; smoke and parity on the real weights; time one forward | removed after passing; commit `e70ee3a` |
| 2. Data (done) | Frozen splits in `data/`, built by `prepare_data.py` (see Data below) | — |
| 3. Pilot (done: refusal failed, sentiment passes) | Extract v̂_t and ‖s_t‖_avg at r = 64; pick the ΔB token sets; reference α sweep at r = 32 for refusal (fallback: sentiment); noise floor; cross-iteration cosines | — |
| 4. Grid (done: `grid-v1`, 3.4 L4-hours) | 243 configurations × 2 seeds in two stages (see "Main-run settings"): `grid.py`, `modal_app.py::run_grid`, stage-1 gate in `grid_report.py` | `fast.prefix / resume / persistent_states`, the pilot's batching and seeds |
| 5. Analysis (done) | S, intervals and decision rules in `recurrent_steering/selectivity.py`; stage-2 analysis and figures in `grid_analysis.py` | — |
| 6. Checks (done) | ARC-Challenge at r = 32 (`arc.py`, `arc-v1`); sentiment generation check (`sentiment_check.py`, `sentiment-check-v1`, passes) | `grid.final_states` |
| 7. Write-up (draft) | `docs/paper.md`, figures in `docs/figures/` | — |

## Still open

- Nothing blocks the write-up. The decisions that were open before stage 2 were settled as follows: **r = 4** follows the frozen rule in the main result (no decision uses it) and appears as a labelled sensitivity check; the **loss budget** for the practical readout is 0.1 nats, fixed in this README before the stage-2 results existed.
