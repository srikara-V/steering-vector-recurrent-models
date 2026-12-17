# Steer, Then Settle? Recurrent Depth and the Alignment Tax of Activation Steering

*Draft, Dec 17, 2026 · Thomas Berhe*

**Abstract.** Steering vectors change a model's behavior at the cost of its capabilities. We ask whether a looped transformer, which applies the same block many times, can undo that damage faster than it undoes the steering, so that it could be steered harder at the same cost. On Huginn-0125, with a sentiment vector (refusal failed a pre-registered pilot), we convert each run's steering effect and capability damage into the strengths of a plain vector that would produce them and take their ratio, the selectivity S, so that a merely weaker vector scores S = 1. A single steering kick is forgotten fast and unevenly: each further iteration removes about half of the steering but only 5–25% of the damage, and S falls from 0.81 after one iteration to 0.05 after four. Steering after every iteration settles into a fixed point equivalent to a plain vector of twice the strength, with S between 0.96 and 1.05. Extra recurrent depth does not lower the alignment tax; to a good approximation it is equivalent to choosing a different steering strength.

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

## 6 Conclusion

We asked whether a looped transformer can undo the capability cost of a steering vector faster than it undoes the steering. In Huginn-0125 the answer is no. After a single kick the loop removes about half of the steering effect per iteration but only 5–25% of the damage, so selectivity falls from 0.81 after one iteration to 0.05 after four. Under a constant push the loop settles into a state equivalent to a plain vector of twice the strength, with selectivity within 5% of 1. Extra recurrent depth is, to a good approximation, equivalent to choosing a different α.

## References

* Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., Nanda, N. (2024). Refusal in Language Models Is Mediated by a Single Direction. *NeurIPS 37*. arXiv:2406.11717.
* Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., Goldstein, T. (2025). Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. arXiv:2502.05171.
* Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Hubinger, E., Turner, A. (2024). Steering Llama 2 via Contrastive Activation Addition. *ACL 2024*. arXiv:2312.06681.
* Stickland, A. C., Lyzhov, A., Pfau, J., Mahdi, S., Bowman, S. R. (2024). Steering Without Side Effects: Improving Post-Deployment Control of Language Models. *NeurIPS 2024 Workshop on Safe Generative AI*. arXiv:2406.15518.
* Tan, D., Chanin, D., Lynch, A., Paige, B., Kanoulas, D., Garriga-Alonso, A., Kirk, R. (2024). Analysing the Generalisation and Reliability of Steering Vectors. *NeurIPS 37*. arXiv:2407.12404.
* Turner, A. M., Thiergart, L., Leech, G., Udell, D., Vazquez, J. J., Mini, U., MacDiarmid, M. (2023). Steering Language Models With Activation Engineering. arXiv:2308.10248.
* Zou, A., Phan, L., Chen, S., et al. (2023a). Representation Engineering: A Top-Down Approach to AI Transparency. arXiv:2310.01405.
* Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., Fredrikson, M. (2023b). Universal and Transferable Adversarial Attacks on Aligned Language Models. arXiv:2307.15043.
