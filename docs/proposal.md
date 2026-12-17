# Proposal: Does recurrent depth lower the alignment tax of steering?

Full draft of the proposal: method, run grid, analysis rules, risks and design decisions. Decisions made after this draft are recorded in [experiments/alignment_tax/README.md](../experiments/alignment_tax/README.md).

## Summary

This project tests whether the extra iterations of a looped transformer let activation steering keep its behavioral effect while shedding its capability cost. The bar is a weaker steering vector, which also reduces damage and costs no extra compute. The project is a course project aimed at a 3–4 page workshop paper, working title *Steer, Then Settle: Recurrent Depth and the Alignment Tax of Activation Steering*. Null and partial results are acceptable, and each has a planned interpretation.

| Item | Plan |
| --- | --- |
| Model | Huginn-0125, a 3.5B-parameter looped transformer. No training or fine-tuning. |
| Intervention | One contrastive steering vector per loop iteration, for one behavior: refusal, with sentiment as the fallback. |
| Comparison | Three ways of injecting the vector: reference (after the last iteration only), one-shot, and persistent. |
| Headline metric | Selectivity S. Steering effect and capability damage are each converted to the plain-vector strength that would produce them, then divided. |
| Capability measure | Increase in next-token loss on neutral text, with ARC-Challenge accuracy as a sanity check. |
| Compute | About 300 likelihood-only runs on a single 24 GB GPU, estimated at one GPU-day. The week-1 pilot times one run to confirm. |
| Timeline | About 5 weeks, with a go/no-go pilot in week 1. |

## 1. Motivation

**The alignment tax.** Activation steering adds a fixed vector to a model’s hidden state. It is a cheap, training-free way to push behavior in a desired direction. Its main cost is an alignment tax: strong steering damages general capability. A plausible cause is that large additive perturbations push activations off the region the downstream layers were trained on.

**Why looped models might pay less.** A looped (recurrent-depth) transformer re-applies the same block many times. Those extra iterations may reshape a steering perturbation, pulling the state back toward the region the model normally operates in while keeping the steered behavior. A looped model would then steer like a strong vector while paying the capability cost of a weak one. Alignment researchers could steer more aggressively at the same capability cost.

**The baseline to beat.** Using a weaker vector also reduces damage, and it costs no extra compute. The claim only matters if loop iterations do better than that. Every result in this project is measured against the weaker-vector baseline.

**What is and is not tested.** The “back onto the manifold” picture is the intuition behind the project. The experiments measure proxies for it (loss and selectivity) and do not test the geometry directly.

## 2. Model: Huginn-0125

Huginn-0125 is the only model in the project (Geiping et al., 2025; `tomg-group-umd/huginn-0125` on Hugging Face). It has 3.5B parameters and fits in bf16 on a single 24 GB GPU. Its recurrent depth is chosen at inference time, which is what makes the experiment possible without training.

### Architecture

1. **Prelude (2 layers).** Embeds the input tokens into a representation e.
2. **Recurrent core (4 layers).** Applied r times to a state s. The state starts as random noise. At every iteration, e is concatenated with s and fed in again, and the state is renormalized after each iteration.
3. **Coda (2 layers).** Decodes the final state into next-token probabilities.

Training sampled r at random for each sequence (mean 33), so the model works across a wide range of test-time depths.

| Symbol | Meaning |
| --- | --- |
| r | Recurrent depth: the total number of core iterations in a run |
| t | Iteration index, from 1 to r |
| s\_t | The state after iteration t. The coda reads only the final state s\_r. |
| e | The prelude’s output, re-fed to the core at every iteration |

### Facts from the paper that shape the design

| Fact | Consequence for this project |
| --- | --- |
| **Low depths have little capability.** ARC-Challenge accuracy is 24.1% at r = 1, 28.0% at r = 4, 35.2% at r = 8, 37.7% at r = 16 and 38.2% at r = 32, against 25% chance. | Depth 1 has no capability to damage. The smallest depth used is 4, and results there rest on loss alone. Depth 32 is the main operating point. |
| **The loop forgets its starting state.** Runs from different random starts converge to the same trajectories (path independence, Section 7 of the paper). | A single steering kick may be forgotten the same way. H1 tests this directly, and the persistent mode exists in case it is. |
| **Not every token settles to a fixed point.** Some states orbit or drift. | Results are averaged over many token positions and prompts. |
| **The model has some assistant behavior.** Instruction data was mixed into pretraining, the model uses a chat template, and the paper shows it refusing a harmful request. It is not RLHF-tuned. | Refusal is a plausible behavior to steer, but it must pass the week-1 pilot before it is used. |

## 3. Research question, injection modes and metric

**Question.** After a steering vector is injected into a looped transformer, do further loop iterations reduce capability damage more than they reduce the steering effect, beyond what a weaker vector would achieve?

### 3.1 Injection modes

The vector is injected in three ways. One is the baseline and two are the regimes under test.

| Mode | Where the vector is added | Depth | Role |
| --- | --- | --- | --- |
| **Reference** | Once, after the final iteration and before the coda | Every depth r in the grid | The plain-vector baseline. The loop gets no chance to act on the vector. It supplies the calibration curves for the metric. |
| **One-shot** | Once, after iteration 32 − n. The loop then runs n free iterations. | Fixed at r = 32 | Tests recovery from a single kick, as a function of n. At n = 0 it is the reference itself. |
| **Persistent** | After every iteration t = 1 … r, the last included | Every depth r in the grid | Tests settling under a constant push, as a function of r. Compared with the reference at the same r. |

*Diagram: Each mode adds the steering vector at a different point in the loop (injection modes · three runs along the unrolled loop)*

Each row is one run, read left to right. The reference adds the vector where the loop can no longer act on it. One-shot leaves n iterations after the addition, and persistent adds the vector at every step.

Three points about these definitions:

- **The reference sits at the final state.** The output depends only on the final loop state, so every mode is compared with the raw vector added at that same place.
- **One-shot fixes the total depth.** Holding r at 32 keeps the unsteered baseline and the reference curve the same for every n. Only the number of free iterations changes.
- **Strength α is not comparable across modes.** Persistent steering pushes r times, so the same α means a larger total push. The metric below converts every run to reference units before comparing.

### 3.2 Metric: selectivity S

Behavior change and capability damage respond differently to perturbation size, so they cannot be compared directly. Selectivity first converts both to one unit: the reference strength that would produce them.

| Quantity | Definition |
| --- | --- |
| ΔB | Behavior change: the behavior score, steered minus unsteered |
| ΔC | Capability damage: next-token loss, steered minus unsteered |
| α | Steering strength: the size of the injected vector relative to the average state norm |
| α\_B | Behavior-equivalent strength: the reference α that gives the same ΔB as the run |
| α\_C | Damage-equivalent strength: the reference α that gives the same ΔC as the run |
| S | Selectivity: α\_B divided by α\_C |

S is computed in three steps:

1. **Calibrate.** At a fixed depth r, run the reference mode and sweep α. This gives two calibration curves: ΔB as a function of α, and ΔC as a function of α.
2. **Convert.** For any other run at that depth, read α\_B and α\_C off the two curves.
3. **Divide.**

```latex
S = \frac{\alpha_B}{\alpha_C}
```

| Value | Reading |
| --- | --- |
| S = 1 | The run is equivalent to a plain vector of some strength. The loop did nothing that a different α could not do. |
| S > 1 | The run steers like a strong plain vector and damages like a weak one. |
| S < 1 | The run damages like a strong plain vector and steers like a weak one. |

**Example with made-up numbers.** A one-shot run changes behavior as much as the reference does at α = 4. It raises loss as much as the reference does at α = 2. Then α\_B = 4, α\_C = 2 and S = 2.

**Why not the raw ratio ΔB/ΔC.** For small perturbations, behavior change grows roughly linearly with perturbation size and damage roughly with its square. If the loop merely halved a perturbation, ΔB would halve and ΔC would fall to a quarter, so ΔB/ΔC would double. The raw ratio rises whenever a perturbation shrinks, so it would reward the null. S stays at 1 under pure shrinkage.

### 3.3 Hypotheses

- **H1 (one-shot).** S(n) is above 1 and rises with n, over the range of n where the steering effect is still measurable. Damage fades faster than steering as the loop recovers.
- **H2 (persistent).** S(r) is above 1 and rises with depth r, while α\_B stays large. The loop settles into a state that keeps the steering and sheds the damage.
- **Null.** S = 1 at every depth. Loop iterations are equivalent to choosing a smaller α.

### 3.4 Outcomes and their interpretation

Every outcome below is reportable.

| Result | Interpretation |
| --- | --- |
| S above 1 and rising with depth in both regimes | The loop repairs damage selectively, and persistent steering makes that usable. |
| S above 1 in one-shot only, before the effect fades | The mechanism exists but is transient. |
| S above 1 in persistent only | Settling under a constant push helps; recovery from a single kick does not. |
| S above 1 but flat across depth | The vector is reshaped, but extra loops add nothing. This is not a recurrence effect. |
| S ≈ 1 everywhere | Null: depth is equivalent to a smaller α. |
| S below 1 | The loop erases steering faster than it repairs damage. |
| One-shot α\_B at the noise floor after a few iterations | The loop forgets the kick before S can be measured. The forgetting rate is the result. |

## 4. Method

### 4.1 Steering vectors

Vectors are built with contrastive activation addition (CAA; Rimsky et al., 2024), one vector per loop iteration.

```latex
v_t = \operatorname{mean}\left(s_t \mid \text{behavior-positive prompts}\right) - \operatorname{mean}\left(s_t \mid \text{behavior-negative prompts}\right)
```

- **Extraction.** States come from unsteered runs, at the last prompt token, over about 200 contrastive pairs.
- **Scaling.** Each v\_t is normalized to unit length. It is injected scaled by α and by the average norm of the unsteered state at iteration t, so α is measured in units of a typical state.
- **Positions.** The vector is added at every token position.
- **Matching iterations.** Each vector is injected at the iteration it was extracted from. The behavior direction may drift across iterations, and a vector from the wrong iteration would weaken the reference and inflate S.
- **Reported alongside.** The cosine similarity between vectors from different iterations.

```latex
\text{injected vector at iteration } t = \alpha \cdot \lVert s_t \rVert_{\text{avg}} \cdot \hat{v}_t
```

### 4.2 Behavior to steer

One behavior is steered. It is chosen in the week-1 pilot from two candidates. Both are scored from next-token likelihoods, with no text generation.

| Candidate | Contrastive pairs | Behavior score | Evaluated on |
| --- | --- | --- | --- |
| **Refusal** (preferred; matches the alignment motivation) | Harmful vs. harmless instructions, in the chat template | Log-probability gap between refusal and compliance openings at the first response token | About 200 harmless instructions |
| **Sentiment** (fallback) | Positive vs. negative text (ActAdd-style; Turner et al., 2023) | Log-probability gap between positive and negative word sets at the next token | About 200 neutral prompts |

**Selection rule.** Refusal is used if its reference calibration curve at r = 32 is monotone in α and clearly above the noise floor. Otherwise sentiment is used, and the link to alignment is argued, not measured.

### 4.3 Capability measures

All three are computed on the same prompts, steered vs. unsteered, at the same r and with the same random starting state.

| Measure | What it is | Role |
| --- | --- | --- |
| **Loss increase** | The rise in next-token loss on the actual tokens of about 200 neutral passages of 256 tokens each (e.g. WikiText) | Primary. This is ΔC. Unlike KL divergence, it does not count the intended behavior shift as damage. |
| **ARC-Challenge accuracy** | Accuracy on a fixed subset of about 500 questions at r = 32, for three values of α in the reference and persistent modes | Sanity check that loss increase tracks a real task. It is too coarse to carry the analysis. |
| **Noise floor** | The difference between two unsteered runs with different starting states | Threshold. Effects below it are treated as zero. |

### 4.4 Run grid

| Block | Settings | Configurations |
| --- | --- | --- |
| Reference | r ∈ {4, 8, 16, 32, 64} × 8 values of α | 40 |
| One-shot | r = 32, n ∈ {1, 2, 4, 8, 16, 28} × 4 values of α | 24 |
| Persistent | r ∈ {4, 8, 16, 32, 64} × 4 values of α | 20 |
| Random-direction control, same norm | Every reference setting (40), plus 2 values of α at each one-shot n (12) and each persistent r (10) | 62 |
| Unsteered baseline | One per depth | 5 |
| **Total** |  | **151** |

- **Starting states.** Every configuration is run from 2 random starting states, giving about 300 runs.
- **What a run computes.** The behavior score on its 200 prompts and the loss on the 200 neutral passages. Everything is scored from likelihoods, with no generation.
- **Reference α values.** Log-spaced. The range is set in the pilot so that the largest value gives clear damage.
- **Persistent α values.** A smaller range than the reference, because persistent steering pushes r times and its equivalent strength must stay inside the calibrated range.
- **Largest one-shot n.** n = 28 injects after iteration 4, the smallest depth in the grid.
- **Cost.** Estimated at roughly one GPU-day. The pilot times a single run to confirm. The ARC sanity check is a handful of extra runs outside this grid.

### 4.5 Analysis

**Computing S**

- **ΔB and ΔC.** Behavior score and loss, steered minus unsteered, at the same r and starting state. Capability itself rises with r, so absolute scores are never compared across depths.
- **Calibration.** At each r, monotone interpolants are fitted to the reference ΔB(α) and ΔC(α).
- **Selectivity.** For each run, the two interpolants are inverted to get α\_B and α\_C, and S is their ratio. One-shot runs use the r = 32 reference. Persistent runs use the reference at their own r.
- **Valid range.** S is reported only where ΔB and ΔC are both above the noise floor and inside the calibrated range. Elsewhere it is marked undefined.

**Deciding**

- **Decision rule.** A hypothesis is supported at a depth if the bootstrap 95% confidence interval of log S, averaged over the α values in range, excludes 0.
- **Depth trend.** The same test is applied to the difference in log S between the largest and smallest depth.
- **Fixed in advance.** The α values and the damage budget are fixed in the pilot, before the main runs.
- **Uncertainty.** Bootstrap over prompts, plus the spread across starting states.

**Secondary readouts**

- **Forgetting curve.** α\_B(n) and α\_C(n) for one-shot runs: how fast the loop forgets steering and damage, in reference units.
- **Random-direction control.** A random direction causes damage but no behavior change, so only α\_C is defined. It shows how fast the loop repairs generic damage.
- **Practical readout.** For persistent steering, the largest ΔB within a fixed loss budget at each r, shown with its compute cost. Each extra iteration adds 4 layers per token.

## 5. Planned figures

Three plots carry the paper.

| Figure | What is plotted | What it shows |
| --- | --- | --- |
| 1. Selectivity vs. depth | S against n (one-shot) and against r (persistent), one line per regime, with the S = 1 null line marked | The headline result: H1 and H2 against the null |
| 2. Forgetting curve | One-shot α\_B(n) and α\_C(n) against n, with the random-direction α\_C(n) for comparison | How fast the loop forgets steering and damage, and whether repair is specific to the steering direction |
| 3. Raw tradeoff | ΔB against ΔC at r = 32: the reference curve, with one-shot and persistent points overlaid | The data behind S, before any conversion |

## 6. Timeline

The project runs about 5 weeks, and week 1 ends with a go/no-go pilot.

| Week | Work |
| --- | --- |
| 1 | Load Huginn. Write the injection and logging hooks. Measure unsteered loss across r and the noise floor. Run the pilot. Time one run. |
| 2 | Extract per-iteration vectors. Fix the α ranges and the damage budget. Run the reference calibration at all five depths. |
| 3 | One-shot and persistent runs. Random-direction control. |
| 4 | Selectivity analysis, confidence intervals, ARC sanity check, figures. |
| 5 | Write-up. |

**Week-1 pilot.** The pilot answers two questions before any main run:

1. Which behavior gives a reference curve at r = 32 that is monotone in α and clearly above the noise floor? This picks refusal or sentiment.
2. How similar are the steering vectors across iterations?

## 7. Out of scope

The project is one model, one behavior and likelihood-only scoring. The following are excluded:

- Training or fine-tuning any model
- A non-looped comparison model. The Huginn paper’s fixed-depth twin scores 27% on ARC-Challenge, near chance, so it has little capability to damage.
- Other looped architectures
- A second behavior
- Generation-based evaluations, including GSM8K
- Geometric analysis of the state difference, fixed-point theory, or a formal test of the manifold intuition

## 8. Risks and limitations

| Risk | Why it matters | How it is handled |
| --- | --- | --- |
| **The loop forgets a one-shot kick too fast** | If α\_B reaches the noise floor within a few iterations, S is measurable only at small n. | The n grid is dense at 1, 2 and 4. The forgetting curve is still a result. |
| **A weak reference inflates S** | S compares each run with the raw vector at the final state. If that raw vector is a poor one, S exceeds 1 for a boring reason. | The reference vector is extracted at the final iteration. The claim rests on S rising with depth, not on S > 1 at one depth. |
| **Reshaping is not specific to recurrence** | Later layers of any transformer process a steering vector. | Only growth of S with the number of iterations counts as a recurrence effect. |
| **Calibration fails** | If the reference behavior curve saturates or is not monotone, α\_B is undefined in that range. | The pilot checks this before the main runs. S is marked undefined outside the valid range. |
| **The behavior is weak** | Huginn shows refusal in the paper but is not RLHF-tuned. | If refusal fails the pilot, sentiment is used and the alignment link is indirect. |
| **Low depths carry little capability** | At r = 4 the model is near chance on ARC-Challenge. | Results at r = 4 rest on loss alone. |
| **“Manifold” language overclaims** | The experiments measure proxies (loss, selectivity), not a manifold. | The paper says so explicitly. |

## 9. Design decisions and the alternatives they replace

Each decision below replaces a simpler alternative. The reasons are recorded here so they do not have to be worked out again.

| Decision | Simpler alternative | Why the alternative fails |
| --- | --- | --- |
| Measure everything against a weaker plain vector, through S | Compare how fast steering and damage each decline with depth, or take their raw ratio | Damage grows roughly with the square of perturbation size and behavior roughly linearly. Damage falls faster whenever a perturbation merely shrinks, so the raw comparison rewards the null. |
| Test two regimes, one-shot and persistent | Inject once and vary the depth | Huginn’s loop forgets its starting state, so a single kick may be erased. One-shot tests the recovery idea directly. Persistent tests whether a constant push settles into a useful state. |
| Put the reference at the final state, at every depth | Use steering at depth 1 as the baseline | At r = 1 the model is at chance on ARC-Challenge, so there is no capability to damage. The output depends only on the final state, so that is the fair place for a plain vector. |
| Extract one vector per iteration and inject it where it was extracted | Extract one vector at depth 1 and reuse it everywhere | The behavior direction may drift across iterations. A mismatched vector weakens the reference and inflates S. |
| Fix one-shot runs at r = 32 and vary the free iterations n | Inject at a fixed iteration and vary the total depth | Capability rises with r. A fixed r keeps the unsteered baseline and the reference curve identical for every n. |
| Use loss increase as the primary capability measure | A benchmark accuracy, or KL divergence from the unsteered model | Benchmark accuracy is too coarse to carry the analysis, so ARC-Challenge is kept only as a sanity check. KL divergence counts the intended behavior shift as damage. |
| Score everything from likelihoods | Generation-based evaluations such as GSM8K | Likelihood scoring keeps about 300 runs within roughly one GPU-day. |
| Rest the claim on S rising with depth | Claim an effect from S > 1 at one depth | Later layers of any transformer reshape a vector, and a weak reference also pushes S above 1. Only growth with iterations points to recurrence. |
| Report the largest ΔB within a fixed loss budget at each r, with its compute | Search for a single optimal depth | The budgeted readout answers the practical question, how hard one can steer at each depth and at what cost, without needing a definition of optimal. |
| Leave out a non-looped comparison model | Show an advantage over a standard transformer | Huginn’s fixed-depth twin scores 27% on ARC-Challenge, near chance, so it has little capability to damage. |
| Treat the manifold picture as motivation only | Test the manifold intuition directly | Geometric analysis is out of scope for a 3–4 page paper. The measured quantities are loss and selectivity. |

## 10. Open items for week 1

These are not yet settled. All but the last two are answered by the week-1 setup and pilot.

- [ ] Confirm how the released Huginn code sets the number of iterations and exposes the per-iteration state.
- [ ] Fix the exact point of injection relative to the per-iteration renormalization, and use the same point in all three modes.
- [ ] Confirm that the state at iteration t does not depend on the total depth r. If so, one extraction pass at r = 64 yields every vector.
- [ ] Choose the behavior: refusal if it passes the selection rule, otherwise sentiment.
- [ ] Set the reference α range, the persistent α range and the damage budget.
- [ ] Measure the noise floor and the unsteered loss at each depth.
- [ ] Time one run and confirm the one GPU-day estimate.
- [ ] Decide what happens if neither behavior passes the pilot. No fallback is defined yet.
- [x] Verify the references below before citing them.

## 11. References

All entries were checked against their arXiv pages and, where one exists, the venue record (December 2026). BibTeX is in [references.bib](references.bib).

| Reference | Used for |
| --- | --- |
| Geiping et al. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.* [arXiv:2502.05171](https://arxiv.org/abs/2502.05171) | The Huginn model and every fact about it in section 2 |
| Rimsky et al. (2024). *Steering Llama 2 via Contrastive Activation Addition.* ACL 2024. [arXiv:2312.06681](https://arxiv.org/abs/2312.06681). The first author is listed as Nina Panickssery on arXiv and Nina Rimsky on ACL Anthology. | How the steering vectors are built (CAA) |
| Turner et al. (2023). *Steering Language Models With Activation Engineering.* [arXiv:2308.10248](https://arxiv.org/abs/2308.10248). v1 was titled "Activation Addition: Steering Language Models Without Optimization". arXiv preprint only. | The sentiment fallback (ActAdd-style) |
| Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024. [arXiv:2406.11717](https://arxiv.org/abs/2406.11717) | Refusal as a difference-of-means direction between harmful and harmless instructions. Its harmful training set samples AdvBench, MaliciousInstruct and TDC2023; its harmless set is Alpaca. |
| Zou et al. (2023). *Representation Engineering: A Top-Down Approach to AI Transparency.* [arXiv:2310.01405](https://arxiv.org/abs/2310.01405) | Background on steering |
| Stickland et al. (2024). *Steering Without Side Effects: Improving Post-Deployment Control of Language Models.* NeurIPS 2024 Workshop on Safe Generative AI. [arXiv:2406.15518](https://arxiv.org/abs/2406.15518) | The capability cost of steering |
| Tan et al. (2024). *Analysing the Generalisation and Reliability of Steering Vectors.* NeurIPS 2024. [arXiv:2407.12404](https://arxiv.org/abs/2407.12404). The arXiv title uses US spelling. | Background on steering-vector reliability |
| Zou et al. (2023). *Universal and Transferable Adversarial Attacks on Aligned Language Models.* [arXiv:2307.15043](https://arxiv.org/abs/2307.15043) | Source of AdvBench, the harmful instructions |
