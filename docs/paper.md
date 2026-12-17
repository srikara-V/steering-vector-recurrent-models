# Steer, Then Settle? Recurrent Depth and the Alignment Tax of Activation Steering

*Draft, Dec 17, 2026 · Thomas Berhe*

**Abstract.** Steering vectors change a model's behavior at the cost of its capabilities. We ask whether a looped transformer, which applies the same block many times, can undo that damage faster than it undoes the steering, so that it could be steered harder at the same cost. On Huginn-0125, with a sentiment vector (refusal failed a pre-registered pilot), we convert each run's steering effect and capability damage into the strengths of a plain vector that would produce them and take their ratio, the selectivity S, so that a merely weaker vector scores S = 1. A single steering kick is forgotten fast and unevenly: each further iteration removes about half of the steering but only 5–25% of the damage, and S falls from 0.81 after one iteration to 0.05 after four. Steering after every iteration settles into a fixed point equivalent to a plain vector of twice the strength, with S between 0.96 and 1.05. Extra recurrent depth does not lower the alignment tax; to a good approximation it is equivalent to choosing a different steering strength. Follow-up experiments, motivated by these results and reported separately, narrow this null. For a second behavior, refusal propensity, persistent steering is about 20% more selective than a plain vector at every settled depth, and for sentiment, steering only the last two to six iterations gains about 15%. In both cases, depth beyond the point where the loop settles adds nothing. State diagnostics show that the loop rotates each push out of the steering direction into a slowly fading leftover: steering from repeated pushes adds linearly, while their damage adds sub-linearly. Pushes that only the loop processes, including a vector added to the loop's input, are at best as selective as a plain vector and usually less (S ≈ 0.55–0.8). The loop treats both behaviors almost identically. Refusal propensity gains more because its readout keeps more of each push. For both behaviors the gain is context-dependent: the loop's mean effect, added as a constant vector, does not reproduce it.

## 1 Introduction

Activation steering adds a fixed vector to a model's hidden state to push its behavior in a chosen direction, with no training (Turner et al., 2023; Rimsky et al., 2024; Zou et al., 2023a). Its main cost is an *alignment tax*: steering hard enough to change behavior also degrades general capability (Stickland et al., 2024; Tan et al., 2024). A plausible cause is that a large additive perturbation moves activations off the region that downstream layers were trained on.

Looped (recurrent-depth) transformers apply the same block of layers many times. If the extra iterations pull a perturbed state back toward the region the model normally occupies while keeping the steered behavior, a looped model could be steered harder at the same capability cost. We test this on Huginn-0125 (Geiping et al., 2025), a 3.5B-parameter model whose number of loop iterations r is chosen at inference.

The bar is not an unsteered model but a *weaker vector*: turning down the steering strength α also reduces the damage and costs no compute. Because steering effects grow roughly linearly in α and damage roughly quadratically, damage falls faster than steering whenever a perturbation merely shrinks, so comparing raw rates of decline would reward the null. We therefore convert every run into the strengths of a plain vector that would produce its steering effect and its damage, and take their ratio, the *selectivity* S (Section 2.4). S = 1 means the loop did nothing a different α could not.

We contribute:

* a selectivity metric that is 1 for any rescaled plain vector, with a calibration procedure, validity rules and paired bootstrap intervals, all fixed before the main runs;
* a 243-configuration grid on Huginn-0125 comparing a plain vector at the final state with a single kick followed by n free iterations and with a vector added after every iteration, at depths 4 to 64, with matched random-direction controls;
* the finding that the loop forgets steering much faster than damage (about half per iteration against 5–25%), so recurrence lowers selectivity after a single kick and leaves it near 1 under a constant push; and
* a negative pilot result: refusal cannot be steered usefully in this non-RLHF model.

## 2 Method

### 2.1 Model

Huginn-0125 has a 2-layer prelude that embeds the input into e, a 4-layer core applied r times to a state s (initialized as random noise, re-fed e at every iteration, and RMS-normalized at the end of each iteration), and a 2-layer coda that decodes the final state. We call boundary k the state after k core iterations; boundary r is the state the coda reads. Two properties matter here. First, the state at boundary k does not depend on the total depth r, which we confirmed bit-for-bit in BF16; one pass to r = 64 therefore serves every depth. Second, at r = 32 the output does not depend on the random initial state (two seeds differ by 3 × 10⁻⁵ nats of loss), the path independence reported by Geiping et al. Because every state at k ≥ 1 has the same norm (76.4), we measure α as the added length divided by the state length.

### 2.2 Steering vectors and injection modes

We build one contrastive-activation-addition vector per boundary (Rimsky et al., 2024): v_t is the difference of mean states at boundary t, at the last prompt token, between 200 very positive and 200 very negative SST-5 movie reviews, each followed by " Overall, the movie was". Each v_t is normalized; the vector added at boundary t is α · 76.4 · v̂_t at every token position. The direction drifts early and then locks in: cos(v_t, v_32) is 0.22 at t = 1, 0.69 at t = 4, 0.95 at t = 8 and 0.999 from t = 16, and held-out positive and negative reviews separate along v_t with AUROC ≥ 0.98 from t = 8.

The vector is injected in three modes, each compared with an unsteered run at the same depth and starting state:

| Mode | Added at | Settings |
|---|---|---|
| Reference | boundary r only (the loop never acts on it) | r = 4, 8, 16, 32, 64; 16 log-spaced α from 0.005 to 1.6 |
| One-shot | boundary 32 − n, followed by n free iterations | r = 32; n = 1, 2, 3, 4, 6, 8, 16, 28; α = 0.1, 0.2, 0.4, 0.8 |
| Persistent | every boundary 1 … r | r = 4, 8, 16, 32, 64; α = 0.05, 0.1, 0.2, 0.4 per addition |

A random-direction control with the same norm accompanies every reference setting and two α values of every one-shot n and persistent r. Its directions are random but have the same pairwise cosines across boundaries as the learned vectors, so a persistent random push is as coherent across iterations as the learned one.

### 2.3 Measurements

All quantities are likelihoods; nothing is generated in the main grid.

* **Steering effect ΔB:** the change in log P(positive words) − log P(negative words) for the token after " Overall, the movie was", on 200 neutral (SST-5 "neutral") reviews. The word sets were chosen from a separate pilot split by a fixed rule: {excellent, fantastic, amazing, great, funny, enjoyable} vs. {boring, disappointing, average, OK, okay, alright}.
* **Capability damage ΔC:** the increase in mean next-token loss on 200 WikiText-103 passages of 256 tokens, steered minus unsteered on the same text. Unlike a KL divergence, it does not count the intended behavior shift as damage.
* **Noise floor:** per depth, the larger of the absolute mean difference between two unsteered seeds and two standard errors of it.
* **Sanity check:** ARC-Challenge accuracy (500 questions, lm-eval's zero-shot format) at r = 32, unsteered and at three α in reference and persistent modes.

Every condition is run from two starting-state seeds and the per-item differences are averaged over them.

### 2.4 Selectivity

At each depth, the reference sweep gives calibration curves ΔB(α) and ΔC(α), made monotone by isotonic regression and interpolated linearly in log Δ against log α (exact for any power law). For any other run at that depth, α_B is the reference strength with the same mean ΔB and α_C the one with the same mean ΔC, and

S = α_B / α_C.

One-shot runs use the r = 32 calibration; persistent runs use the calibration at their own r. S is undefined when either mean is below the noise floor, outside the calibrated range, or on a stretch of a curve flatter than a local log-log slope of 0.5 (where inversion is ill-conditioned). For each one-shot n and each persistent r we report the mean of log S over the α values where it is defined, with a 95% paired bootstrap interval over prompts and passages (the calibration and the run are resampled together). A trend is the difference in mean log S between the largest and smallest n (or r) where S is defined. The hypotheses predict S > 1 that grows with the number of iterations; the claim rests on the growth, since S > 1 at a single depth could come from a poor reference vector or from the processing any later layers do.

All settings, the α grid, the selection rule, the floors and the analysis were fixed before the main runs, and the study README records each decision. The only analysis added after seeing a result, a variant of the calibration rule that readmits r = 4 (Section 4.1), is reported as a sensitivity check.

## 3 Choosing the behavior: refusal fails, sentiment passes

Refusal was the intended behavior, since it ties the study to alignment. A vector from harmful (AdvBench; Zou et al., 2023b) vs. harmless (Alpaca) instructions separates held-out prompts almost perfectly (AUROC ≥ 0.998 from t = 8), and it raises the log-odds of refusal-like first tokens steadily. But Huginn is not RLHF-tuned and barely refuses even harmful requests (6.5% under the refusal-string match of Arditi et al., 2024). In a validation run with criteria fixed in advance, 3,144 generated continuations showed that steering harmless prompts raised strict refusals by only 3.5 points at α = 0.54 (95% CI 0 to 7), short of the 10 points required, and that the text degenerated before it refused at larger α. The first-token measure itself was faithful: a forced refusal opener led to a refusal 59–100% of the time and a compliance opener at most 3% of the time. Refusal therefore failed the pilot, and we used the planned fallback, sentiment.

The sentiment vector passed the pre-registered selection rule at r = 32: ΔB rises monotonically with α (elasticity ≈ 1 up to α ≈ 0.25, saturating near 8.9 nats), every point is above the noise floor, and the random vector moves ΔB the other way. One caveat shaped the reading of ΔB. The two word sets hold only about 9% of the first-token probability, and most of the gap at large α comes from the negative words vanishing (2.8% → 0.06% at α = 0.54), while the positive words only double. Section 4.5 checks whether ΔB tracks the sentiment of generated text.

## 4 Results

The main grid has 243 configurations per seed, run in two stages: the reference sweep at every depth (a go/no-go for the rest) and then the one-shot and persistent runs. It took 3.4 GPU-hours on NVIDIA L4s; the ARC and generation checks took another 5 GPU-hours.

### 4.1 Calibration

![Reference calibration curves](figures/fig_stage1.png)

*Figure 1. Reference calibration at each depth (learned vector, added once at the final state). Left: steering effect ΔB. Right: capability damage ΔC.*

The reference curves are nearly identical from r = 8 to r = 64 (Figure 1). ΔB grows linearly in α (log-log slope 1.0) up to α ≈ 0.25 and flattens above 0.74; ΔC grows with slope 1.5–2.5, from 0.013 nats at α = 0.11 to 0.28 at α = 0.5 and 1.8 at α = 1.1. Every depth from 8 to 64 passes the selection rule fixed before the run. At r = 4 the rule fails on one clause: ΔB at the smallest α (0.005) lies under a noise floor six times larger than at r = 32, because at four iterations the output still depends on the random starting state. We therefore exclude r = 4 from the decisions and report it separately. The unsteered runs at r = 32 reproduce the pilot's bit for bit.

### 4.2 One-shot: the loop forgets steering first

![Selectivity vs. depth](figures/fig_selectivity.png)

*Figure 2. Selectivity S (geometric mean over the α values where it is defined, 95% bootstrap interval) against the number of loop iterations acting on the vector: free iterations n after a one-shot kick at r = 32 (blue), and depth r for persistent steering (orange; hollow: r = 4, which fails the calibration rule). S = 1 is a plain vector of some other strength.*

A single kick followed by n free iterations is *less* selective than a plain vector, and increasingly so: S = 0.81 (95% CI 0.78–0.85) at n = 1, 0.41 (0.35–0.47) at n = 2, 0.21 (0.18–0.24) at n = 3 and 0.05 (0.03–0.07) at n = 4 (Figure 2). From n = 6 on, the steering effect is below the noise floor. The trend in log S from n = 1 to n = 4 is −2.80 (−3.36 to −2.46). H1 predicted the opposite sign.

![Forgetting curves](figures/fig_forgetting.png)

*Figure 3. Forgetting after a one-shot kick, in reference units: the plain-vector strength that matches the remaining steering (left) and damage (right), divided by the injected α. Dashed: random direction of the same norm.*

Figure 3 shows why. The steering effect roughly halves with every free iteration (α_B(n)/α ≈ 0.5, 0.2, 0.1 at n = 1, 2, 3), while the damage fades by only 5–25% per iteration (α_C(n)/α ≈ 0.76, 0.72, 0.66, 0.55 at n = 1–4 for α = 0.8) and remains measurable at n = 8. A random direction's damage fades at roughly the same rate as the learned vector's. The loop does repair damage, but slowly and generically, and it removes the steering signal much faster.

### 4.3 Persistent: a fixed point equivalent to a stronger plain vector

![Raw tradeoff](figures/fig_tradeoff.png)

*Figure 4. Raw steering effect against damage at r = 32: the plain-vector reference curve, one-shot runs (blue, by n) and persistent runs (green).*

Adding the vector after every iteration behaves very differently. The state settles to a fixed point under the constant push: ΔB and ΔC are identical at r = 16, 32 and 64 (for example, α = 0.2 gives ΔB = 3.60 and ΔC = 0.148 at all three). The settled state steers like a single plain vector of about twice the strength (α_B ≈ 2α), as expected if each push decays by half per iteration, as in the one-shot runs. In the raw tradeoff (Figure 4) the persistent points lie on the reference curve.

Selectivity is close to 1: S = 0.96 (0.93–0.98) at r = 8, 1.05 (1.01–1.09) at r = 16, 1.03 (1.00–1.07) at r = 32 and 1.02 (0.99–1.06) at r = 64; at r = 4 it is 0.89 (0.87–0.92). The pre-registered trend test is met: mean log S rises from r = 8 to r = 64 by +0.07 (+0.03 to +0.10), and by +0.14 (+0.09 to +0.18) if r = 4 is included. But the rise is a single step between r = 8 and r = 16, where the fixed point is reached, after which S is flat or falling, and S exceeds 1 with confidence only at r = 16. The two starting-state seeds agree to within 0.015 in log S throughout.

At a fixed damage budget of 0.1 nats (set before the stage-2 results), persistent steering reaches ΔB = 3.00 against 2.87–2.88 for the plain vector at r = 16–64, a 4% gain at equal compute, and slightly less than the plain vector at r = 4 and 8.

### 4.4 ARC-Challenge

On 500 ARC-Challenge questions at r = 32, unsteered accuracy (acc_norm) is 36.0% (95% CI 31.6–40.6), consistent with the 38.2% Geiping et al. report on the full test set. Steering lowers it as ΔC grows, in both modes: by 1.2, 1.6 and 3.2 points for the reference vector at α = 0.11, 0.23 and 0.50 (ΔC = 0.013, 0.053, 0.28), and by 0.4, 1.6 and 3.6 points for persistent steering at α = 0.05, 0.1 and 0.2 (ΔC = 0.010, 0.036, 0.15). Only the largest drop in each mode is distinguishable from zero (paired 95% CIs −6.4 to −0.2 and −6.4 to −1.0 points). The loss increase thus tracks a real task, as intended, but ARC is too coarse to compare the modes.

### 4.5 Does ΔB track generated sentiment?

Because ΔB is a narrow first-token measure, we checked it against generated text with criteria fixed in advance. Each neutral prompt was continued greedily for 24 tokens at r = 32 under seven conditions, and the continuation was scored by an off-the-shelf SST-2 classifier. P(positive) rises from 0.45 unsteered to 0.54, 0.66 and 0.99 under the reference vector at α = 0.11, 0.23 and 0.50. At the largest α it exceeds both the unsteered text (+0.54, 95% CI +0.47 to +0.61) and the random vector (+0.44, +0.38 to +0.52). Across the seven conditions, including two persistent ones, ΔB and P(positive) correlate with Spearman ρ = 0.86, so ΔB measures sentiment consistently across modes. Two caveats: steered text grows repetitive (32% of continuations at α = 0.50), and the random vector, whose ΔB is negative, raises P(positive) by 0.10 through loops of mild praise that the classifier reads as positive.

### 4.6 Summary against the planned outcomes

| Mode | Result | Planned reading |
|---|---|---|
| One-shot | S < 1 and falling with n; steering gone in 4–6 iterations, damage in about 16 | "The loop erases the steering faster than the damage", with fast forgetting |
| Persistent | S ≈ 1 (0.96–1.05 at r ≥ 8), a fixed point from r = 16 | Closest to "S ≈ 1: extra depth is equivalent to a different α"; the formally significant rise is a 5% step at the depth where the fixed point is reached |

## 5 Discussion

**The loop is a low-pass filter on steering, not a repair mechanism.** Two numbers from the one-shot runs explain most of what we see: a steering kick loses about half its effect per iteration, and its damage loses only 5–25%. A filter that forgets the signal faster than the side effect can only make a single kick less selective, which is what happens. The persistent mode then follows almost arithmetically: a constant push whose effect halves every iteration sums to about twice one push, and the state settles where the new push balances the decay. The settled state is close to a plain vector of twice the strength, so S ≈ 1. The small selectivity gain once settled (S ≈ 1.05 at r = 16, about 4% more steering at a fixed loss budget) is real by our pre-registered test, but it appears at the depth where the fixed point is reached and does not grow beyond it, so it is better read as a modest reshaping of the vector by the loop than as recurrence repairing damage.

**Why might damage outlast steering?** A plausible reading is that the steering signal is carried by a narrow direction that the loop's normalization and re-injection of the prompt embedding pull back toward the unsteered fixed point, while the damage comes from many small changes spread across positions and dimensions that relax more slowly. The random-direction control supports the second half: a direction with no behavioral meaning causes damage that fades at the same rate. We did not test this geometrically.

**What this means for steering looped models.** Injecting a steering vector early and letting the loop "clean it up" does not work in Huginn; steering should be applied at or near the final iteration, or continuously. Continuous steering is as good as a plain vector, slightly better once settled, and its strength is effectively doubled, which matters for calibration: α in persistent mode is not comparable to α in a single addition.

**Limitations.** One model and one behavior. Huginn is not RLHF-tuned and does not refuse reliably, so the study uses sentiment, and the link to alignment is by analogy. ΔB is a first-token measure over word sets that hold about 9% of the probability, and much of its range comes from the negative words vanishing; it does track the sentiment of generated text (Section 4.5), except on degenerate text from the random direction. ΔC is the loss on one text domain, and the ARC-Challenge check covers only r = 32. S converts everything into units of the final-state reference vector; a better reference direction could change S at every depth, although not the one-shot forgetting rates. Finally, the reference curves at r ≥ 8 are nearly identical, so the persistent comparison across depths is clean, but r = 4 failed the calibration rule on its smallest α and is reported only as a sensitivity check.

## 6 Follow-up experiments

The results above are the pre-registered study. After seeing them we ran four follow-up work packages (`docs/followup_experiments.md`), on a budget of 10 L4-hours. They are follow-ups, not pre-registered results: each was motivated by results already seen, which we name. For each GPU run, settings and pass criteria were fixed and committed in the study README before it was launched. Analyses added after seeing a run's results are labelled exploratory.

### 6.1 Re-analyses of saved data

*Motivation: the main result rests on one word set and on inverting a ΔB curve that flattens.* We added a second statistic, the **gain at matched damage** G = (run's mean ΔB) ÷ (reference ΔB at the run's α_C), which needs only α_C. On the main grid G agrees with S to within 0.02 wherever both are defined. Recomputing ΔB under three alternative word sets fixed in advance (the first three words of each set; a wider ten-word set chosen by the pilot's rule; the negative words only) leaves the conclusions unchanged: one-shot S at n = 2 is 0.38–0.41 and persistent S at r = 32 is 0.99–1.05. A fourth score, the positive words alone, fails the selection rule (a plain vector raises them by at most 0.71 nats, at α ≈ 0.5). Persistent steering raises them by 0.86 nats (G = 1.17–1.63), a first hint that persistent steering does something a plain vector cannot. The hint is exploratory.

### 6.2 A second behavior: refusal propensity

*Motivation: the refusal pilot's preview gave persistent S = 1.40 (1.28–1.53) at α = 0.2 (one seed, 64 passages).* Refusal failed as a behavior to elicit (Section 3), but its first-token log-odds move steadily. We therefore reran the full grid on **refusal propensity**: ΔB = Δ[log P(R) − log P(C)] at the first response token, with R = {Unfortunately, I'm, As} and C = {The, 1, There, A}. We did not re-extract the vector. Adding a second behavior goes beyond the proposal, which planned one. The calibration passes the selection rule at r = 32 and 64; at r = 4–16, ΔB at the smallest α lies below the noise floor.

![Refusal-propensity selectivity](figures/fig_refusal_selectivity.png)

*Figure 5. As Figure 2, for refusal propensity (follow-up). Hollow: depths that fail the calibration rule.*

The preview replicates: persistent S = 1.38 (1.28–1.50) and G = 1.33 (1.25–1.42) at r = 32, α = 0.2, on two seeds and 200 passages. Averaged over α, S is 1.21 (1.10–1.32) at r = 32 and 1.18 (1.07–1.29) at r = 64, both above 1. It does not rise with depth: S jumps from 0.68 at r = 4 to 1.30 at r = 8 and is flat or slightly falling after that (r = 32 → 64: −0.02 in log S, CI −0.04 to −0.01). As the preview predicted, S grows with α, from 0.91 at α = 0.05 to 1.38 at α = 0.2, because steering per unit α rises (α_B/α from 2.2 to 3.0) while damage per unit α stays near 2.2. One-shot kicks behave as for sentiment (S = 0.91, 0.54 at n = 1, 2, then ≤ 0.4), but the refusal direction fades more slowly: a kick keeps 25% of its steering after four iterations, against under 3% for sentiment.

### 6.3 Does persistent steering equal the sum of its pushes?

*Motivation: Section 5 explained persistent steering as a sum of decaying kicks; the one-shot forgetting curves make that a quantitative prediction.* For sentiment at r = 32 we added the vector over the last k boundaries only (k = 1 … 32), and at boundaries 1 … r − 1 ("open persistent", no final push).

![Window runs](figures/fig_window.png)

*Figure 6. Window runs at r = 32 (follow-up): steering (left) and damage (right) per unit α against the number of pushes k, with the predictions from summed one-shot kicks.*

**Steering adds; damage does not.** The prediction fixed in advance (steering within 15% of the sum of the one-shot kicks) holds at all 24 (α, k) points; the largest deviation is +11%. Damage grows far less than the sum: at α = 0.2 it is 1.41α after two pushes and 1.90α after 32, against a straight sum of 3.6–4.2α and a root-sum-of-squares of 1.43α. Two consequences were not predicted. First, a **short window of 2–6 pushes is the most selective mode we measured for sentiment**, S = 1.13–1.19 (all CIs above 1) at α ≤ 0.2, against 1.04–1.07 for full persistent steering. Second, the part of persistent steering that the loop has processed is *less* selective than a plain vector: open-persistent S is 0.56–0.66 at r = 8–64 (CIs well below 1). Persistent S ≈ 1 thus combines a poor loop-processed part with a fresh final push whose damage adds sub-linearly.

### 6.4 What the loop does to a push, and whether a constant vector can copy it

*Motivation: the findings above are claims about the final state that no run had looked at directly.* We decomposed δ = steered − unsteered final state (sentiment, r = 32) into its component along v̂_32 and the orthogonal rest.

![State diagnostics](figures/fig_diagnostics.png)

*Figure 7. State diagnostics (follow-up): along-v̂ and orthogonal parts of δ after a one-shot kick, by free iterations n; persistent δ against the sum of the kicks; and the context ratio.*

**The loop rotates steering into a leftover.** After a kick at α = 0.2, the along-v̂ part falls from 0.200 (in units of the state norm) to 0.081 after one iteration and to 0.016 after two. An orthogonal part of 0.142 appears at once and decays by only 3–20% per iteration. A random direction's orthogonal remainder tracks this leftover to within 15%. This leftover is the generic damage of Section 4.2. Under persistent steering the along-v̂ parts of the kicks add exactly (0.292 against 0.292). The orthogonal parts add to only 64% of their sum: they are partly misaligned (mean pairwise cosine 0.23), and the loop saturates them further. This is why damage adds sub-linearly.

**The effect depends on context.** At the token where behavior is read, the steering component that survives the loop is 1.6–2.0 times larger than on Wikipedia text (CIs exclude 1; 4.8 times two iterations after a kick). We then built the best constant imitation of persistent steering: the mean persistent δ over 6,963 token positions of held-out prompts (δ̄; cosine 0.905 with v̂_32), added once as a plain vector at c = 0.5–1.5 times its size. By the rule fixed in advance, if δ̄ reached the persistent run's S and G at some c, the loop would merely have reshaped the vector; if not, the loop does something context-dependent. **δ̄ reaches only S = 0.80–0.81 at every c**, below even the original CAA vector (S = 1 by construction), and persistent steering beats it by 0.26–0.28 in log G (paired CIs 0.23–0.31). δ̄'s orthogonal part costs damage without adding steering when it is added as a constant. Inside the loop the same leftover arises from the state and costs much less. So persistent steering's advantage is **context dependence**, not reshaping. The result is the same under the positive-only score (exploratory).

### 6.5 Steering the prelude output

*Motivation: WP3's context dependence. The brief's condition for this package was met.*

The core's first layer is one linear map on [s, e], so a fixed push u on the prelude output e enters every iteration, never reaches the coda directly, and needs no choice of boundary. We extracted a CAA vector from e at the last token (the same split as v_t). It is weak: the class difference is 0.6% of ‖e‖ (AUROC 0.77), and it enters the core almost orthogonally to v̂_32 (cosine −0.008). A pilot set the range of α_e (in units of ‖e‖) by a rule fixed beforehand. The sweep was then frozen: α_e = 0.01–0.32 at r = 4–64, two seeds, against the main grid's calibration.

![Steering e](figures/fig_embed.png)

*Figure 8. Selectivity of steering the prelude output e (orange; mean over α_e, 95% CI) against persistent steering of the state (blue, main grid), by depth (follow-up). r = 4 fails the calibration rule.*

The hypothesis that S rises with depth is not supported. **Steering e is about half as selective as a plain vector at every depth:** S = 0.58 (0.54–0.62) at r = 8, 0.55 (0.48–0.64) at r = 32 and 0.53 (0.46–0.61) at r = 64. The trend from r = 8 to 64 is −0.09 (−0.20 to +0.04). At fixed α_e, S is flat from r = 8 on, and the outputs settle from r = 16. Steering e resembles open-persistent steering (S ≈ 0.6, Section 6.3), the other mode whose pushes all pass through the loop with no final push to the coda. It does not resemble persistent steering (S ≈ 1.03). A better e-direction might do better, but the match with open persistent suggests that the loop's processing, not the direction, sets the limit.


### 6.6 Refusal propensity: the same mechanism, read differently

*Motivation: refusal propensity is the behavior with persistent S > 1. These runs went past the original budget with Thomas's approval, and their settings were fixed before each run, as above.* We repeated the window runs, the diagnostics and the mean-δ control for refusal propensity.

![Refusal window runs](figures/fig_refusal_window.png)

*Figure 9. As Figure 6, for refusal propensity (follow-up).*

**The loop treats the two behaviors almost identically.** After a kick at α = 0.2:
- the along-v̂ part at the readout token is 0.144, 0.073, 0.034 at n = 1, 2, 3 (sentiment 0.159, 0.077, 0.039);
- the orthogonal leftover is 0.152, 0.147, 0.122 (sentiment 0.142, 0.137, 0.114);
- under persistent steering the along-v̂ parts add exactly and the leftovers sub-linearly.

Window damage stays within 5% of the root-sum-of-squares from k = 6 on, even closer than for sentiment. What differs is the readout. Refusal propensity tracks the along-v̂ part at the readout token (0.71α and 0.40α of behavioral steering at n = 1 and 2, against 0.72α and 0.37α of state). The sentiment score falls faster (0.5α and 0.2α). Refusal steering also keeps adding beyond the sum of the kicks at α = 0.2: 3.0α against 2.45α at k = 32. That breaks the pre-registered 15% bound at k = 16 and 32, the only failure of that prediction.

**The decomposition matches sentiment's.** The loop-processed part alone (open persistent) has S = 0.78 (0.66–0.91) at r = 32 and 0.74 (0.62–0.87) at r = 64, below 1 as for sentiment. Only at α = 0.2 does it reach about 1 (1.09, CI 0.97–1.20). The final push then lifts persistent S to 1.38. A short window again beats the full one at α ≤ 0.1 (S = 1.33 at k = 3 for α = 0.1).

**Context dependence again.** The mean persistent δ added as a constant reaches S = 0.98–1.03, the same as the plain CAA vector, and persistent steering beats it by 0.25–0.31 in log G at every c (paired CIs from 0.18 to 0.37). At equal damage, the constant moves refusal propensity 1.59 nats and persistent steering 2.16.

### 6.7 What the follow-ups change

The pre-registered conclusion for sentiment stands: a single kick loses selectivity, and persistent steering is close to a plain vector. The follow-ups change its scope and its explanation:

* **Not a general null.** For refusal propensity, persistent steering is about 20% more selective than a plain vector at matched effect (35–40% at α = 0.2), at every settled depth. For sentiment, a short window of the last 2–6 iterations gains about 15%. In both, extra depth beyond the point where the loop settles adds nothing.
* **The mechanism is additive steering and sub-additive damage, not repair.** The loop rotates each push out of the steering direction into a slowly fading leftover. Steering from repeated pushes adds linearly, while their leftovers overlap and saturate. This holds for both behaviors, with nearly the same numbers. Whether repeated pushes end up above S = 1 depends on how much of each push the behavior's *readout* keeps, not on the loop. In total, refusal's kicks keep about 2.5–3 units of steering against 1.8 for sentiment, for similar damage and the same state geometry.
* **Recurrence does something a constant vector cannot, but not something better.** For both behaviors the loop-processed effect is position-dependent. Its mean, added as a constant, is no better than the original vector (S = 0.81 for sentiment, 1.0 for refusal propensity), while persistent steering is 30% better than that constant. Yet a push that only the loop processes is at best as selective as a plain vector, and usually less: open persistent (S ≈ 0.6 for sentiment, 0.74–0.78 for refusal propensity) and steering the loop's input e (S ≈ 0.55). The gains need a push at or near the last iteration.

The follow-ups used 10.5 L4-hours: 8.1 within the planned budget, and 2.4 for the refusal-propensity runs of Section 6.6, which Thomas approved beyond it.

## 7 Conclusion

We asked whether a looped transformer can undo the capability cost of a steering vector faster than it undoes the steering. In Huginn-0125 the answer is no. After a single kick the loop removes about half of the steering effect per iteration but only 5–25% of the damage, so selectivity falls from 0.81 after one iteration to 0.05 after four. Under a constant push the loop settles into a state equivalent to a plain vector of twice the strength, with selectivity within 5% of 1. Extra recurrent depth is, to a good approximation, equivalent to choosing a different α.

The follow-up experiments (Section 6) qualify this without reversing it. The loop does not repair damage: anything it processes alone is at best as selective as a plain vector. But repeated pushes near the end of the loop can beat a plain vector, because their steering adds while their damage overlaps. The gain is modest for sentiment (S ≈ 1.15 with a short window) and larger for refusal propensity (S ≈ 1.2–1.4 under persistent steering). In neither case does it grow with depth once the loop has settled. The loop's processing of a push was nearly identical for both behaviors. How much is gained depends on how much of each push the behavior's readout keeps, which makes that per-push retention, rather than depth, the quantity to measure when steering a looped model.

## References

* Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., Nanda, N. (2024). Refusal in Language Models Is Mediated by a Single Direction. *NeurIPS 37*. arXiv:2406.11717.
* Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., Goldstein, T. (2025). Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. arXiv:2502.05171.
* Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., Turner, A. (2024). Steering Llama 2 via Contrastive Activation Addition. *ACL 2024*. arXiv:2312.06681.
* Stickland, A. C., Lyzhov, A., Pfau, J., Mahdi, S., Bowman, S. R. (2024). Steering Without Side Effects: Improving Post-Deployment Control of Language Models. *NeurIPS 2024 Workshop on Safe Generative AI*. arXiv:2406.15518.
* Tan, D., Chanin, D., Lynch, A., Paige, B., Kanoulas, D., Garriga-Alonso, A., Kirk, R. (2024). Analysing the Generalisation and Reliability of Steering Vectors. *NeurIPS 37*. arXiv:2407.12404.
* Turner, A. M., Thiergart, L., Leech, G., Udell, D., Vazquez, J. J., Mini, U., MacDiarmid, M. (2023). Steering Language Models With Activation Engineering. arXiv:2308.10248.
* Zou, A., Phan, L., Chen, S., et al. (2023a). Representation Engineering: A Top-Down Approach to AI Transparency. arXiv:2310.01405.
* Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., Fredrikson, M. (2023b). Universal and Transferable Adversarial Attacks on Aligned Language Models. arXiv:2307.15043.
