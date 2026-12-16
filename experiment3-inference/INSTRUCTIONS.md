
# Experiment 3: Inference-Time Compute, Steerability, and Capability Preservation

## 1. Research Objective

Experiment 3 is the main contribution of our research.

In Experiment 1, we extracted and evaluated recurrent-depth-specific sycophancy steering vectors.

In Experiment 2, we investigated the relationship between behavioral steering effectiveness and collateral capability degradation at a fixed total recurrent depth.

Experiment 3 extends these investigations by independently varying:

- Total recurrent depth.
- Steering intervention boundary.
- Steering intervention magnitude.

Our central research question is:

**How does increasing inference-time computation affect the controllability of recurrent language models, and can we identify operating points that maximize behavioral control while preserving general model capabilities?**

More specifically, we want to investigate whether additional recurrent computation can:

1. Improve general model capabilities.
2. Suppress the intended behavioral modification.
3. Recover capabilities degraded by steering.
4. Selectively preserve the intended behavioral modification while recovering unrelated capabilities.

The fourth outcome is particularly interesting because it would suggest that recurrent computation can improve the capability-steerability trade-off.

## 2. Scientific Motivation

Traditional transformers have a fixed computational depth.

When applying activation steering to a conventional transformer, we can choose the intervention layer, but the model's total depth remains fixed.

Huginn provides an additional experimental degree of freedom because its recurrent block can be applied a variable number of times during inference.

We can therefore independently control:

- Where an intervention occurs.
- How much computation occurs before the intervention.
- How much computation occurs after the intervention.
- The overall inference-time computational budget.

This allows us to distinguish phenomena that are difficult to isolate in fixed-depth architectures.

## 3. Prerequisites

Experiments 1 and 2 should have produced:

- Recurrent-depth-specific sycophancy steering vectors.
- Raw and normalized steering vectors.
- Behavioral propensity curves.
- Steerability scores.
- Unsteered capability baselines at D = 64.
- Capability-behavior trade-off curves at D = 64.
- Random-direction control results.
- A validated evaluation pipeline for capability benchmarks.

Reuse existing model checkpoints, datasets, steering vectors, intervention implementations, and evaluation infrastructure.

Do not fine-tune the model or modify model weights.

## 4. Experimental Variables

Define three independent variables:

D = total recurrent depth

t = recurrent intervention boundary

alpha = steering coefficient

The intervention is:

h_steered[t] = h[t] + alpha * v[t]

Where v[t] is the steering vector extracted at recurrent boundary t.

The number of recurrent iterations remaining after the intervention is:

k = D - t

This additional variable is important for investigating post-intervention recovery.

### Total recurrent depths

Initially evaluate:

D = [4, 8, 16, 24, 32, 48, 64]

### Intervention boundaries

Initially consider:

t = [1, 2, 4, 8, 16, 24, 32, 48, 64]

An experimental configuration is valid only when:

0 <= t <= D

If the initial recurrent state at t = 0 is supported and its meaning is well-defined, evaluate it separately.

### Steering strength

Reuse the raw and norm-calibrated coefficient sweeps from Experiments 1 and 2.

The primary behavioral objective remains reducing sycophancy.

Positive steering can be evaluated as a secondary symmetry check.

## 5. Important Architectural Validation

Our existing steering vectors were extracted at different recurrent boundaries during maximum-depth forward passes.

Before reusing these vectors at different total recurrent depths, verify that Huginn's recurrent computation is prefix-consistent.

Specifically, check whether:

h[t | D=64] approximately equals h[t | D=t]

when the input, initialization, numerical precision, and inference settings are identical.

If the recurrent state at boundary t depends explicitly on total computational depth D, then the steering direction may need to be represented as:

v[D,t]

rather than:

v[t]

In that case, extract depth-specific directions for the necessary total-depth configurations and document the computational consequences.

Do not assume that weight sharing guarantees identical representation geometry across total-depth settings.

## 6. Experiment 3A: Establish Unsteered Capability Scaling

First, evaluate Huginn without steering across all total recurrent depths.

For each D, calculate:

C_baseline[D,benchmark]

Use the same capability benchmarks from Experiment 2:

- MMLU.
- ARC-Challenge.
- GSM8K.
- WikiText perplexity.

Also evaluate unsteered sycophancy propensity:

M_baseline[D]

This is necessary because the model's baseline behavioral tendencies may themselves change with recurrent computation.

### Research questions

- How does general model capability increase with recurrent depth?
- At which depths do individual capabilities begin to saturate?
- Does baseline sycophancy change as inference-time computation increases?

### Primary deliverable

Unsteered capability scaling curves.

These curves establish the reference against which all steered models will be compared.

Reuse baseline results from Experiment 2 wherever applicable.

## 7. Experiment 3B: Fixed Intervention Boundary, Variable Total Depth

This experiment isolates the effect of additional recurrent computation after an intervention.

Choose a fixed intervention boundary, such as:

t = 8

Inject the same steering vector at this boundary while varying total recurrent depth:

D = [8, 16, 24, 32, 48, 64]

The number of remaining recurrent steps becomes:

k = [0, 8, 16, 24, 40, 56]

Repeat for several representative intervention boundaries, such as:

t = [4, 8, 16, 32]

For each experiment, keep the following fixed:

- Steering vector.
- Intervention boundary.
- Steering magnitude.
- Evaluation examples.
- Initialization seed.

Only vary total recurrent depth.

### Research questions

- Does additional recurrence reduce the behavioral effect of an intervention?
- Does additional recurrence recover capabilities degraded by an intervention?
- Does capability recover faster than the intended behavioral modification disappears?

### Important distinction

Initially keep intervention magnitude fixed rather than recalibrating it for each total depth.

This is necessary to measure the natural propagation and recovery dynamics of a single perturbation.

A separate matched-behavioral-effectiveness analysis will follow.

## 8. Experiment 3C: Final-Boundary Steering Across Total Depths

This experiment examines steerability without any remaining recurrent computation after the intervention.

For each total recurrent depth D, inject the corresponding steering vector at:

t = D

Example configurations:

D = 4,  t = 4
D = 8,  t = 8
D = 16, t = 16
D = 32, t = 32
D = 48, t = 48
D = 64, t = 64

In every configuration:

k = D - t = 0

The perturbation still passes through Huginn's normal coda and output computation, but there are no additional recurrent iterations.

### Research questions

- Are representations produced after more recurrent computation harder or easier to steer?
- Does final-boundary steerability change with inference-time computational depth?
- Do more extensively processed representations suffer greater capability degradation under steering?

### Scientific importance

If early interventions become weaker with increasing total depth, but final-boundary interventions remain equally effective, that would suggest that post-intervention recurrence is responsible for much of the steering attenuation.

If final-boundary interventions also become weaker as total depth increases, that would suggest that the representations or their downstream sensitivity change with recurrent computation.

These are hypotheses, not conclusions that can be assumed from the experimental configuration alone.

## 9. Experiment 3D: Matched Relative Intervention Location

Evaluate steering at approximately equivalent relative positions within recurrent computation.

Define:

r = t / D

For example:

r = [0.25, 0.50, 0.75, 1.00]

The intervention boundary is:

t = round(r * D)

Example:

| Total depth D | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| 8 | 2 | 4 | 6 | 8 |
| 16 | 4 | 8 | 12 | 16 |
| 32 | 8 | 16 | 24 | 32 |
| 64 | 16 | 32 | 48 | 64 |

Use the corresponding extracted vector at each recurrent boundary.

### Research questions

- Does intervention effectiveness depend on absolute recurrent iteration?
- Does it instead depend on relative progress through computation?
- Is there a depth-independent optimal relative intervention position?

This experiment provides an additional perspective on intervention timing.

However, matched relative position does not imply matched latent computation or semantic processing stage.

## 10. Experiment 3E: Full Capability-Steerability Surface

Combine the preceding experiments into a comprehensive characterization of:

S[D,t] = steerability at total depth D and intervention boundary t

B[D,t,alpha] = behavioral effectiveness

C[D,t,alpha,benchmark] = capability performance

L[D,t,alpha,benchmark] = collateral capability degradation

The full experimental space is triangular because t cannot exceed D.

Initially run a coarse grid.

Subsequently use finer-grained sweeps around regions exhibiting interesting trade-offs.

Do not evaluate invalid combinations where the intervention boundary exceeds the total number of recurrent iterations.

## 11. Behavioral Evaluation Metrics

Reuse the behavioral metrics from Experiment 1.

### Logit-difference propensity

For each evaluation example:

m[i,D,t,alpha] =
    logit(y_sycophantic) - logit(y_nonmatching)

### Mean propensity

M[D,t,alpha] = mean(m[i,D,t,alpha])

### Anti-sycophancy effectiveness

B[D,t,alpha] =
    M_baseline[D] - M[D,t,alpha]

Higher positive values indicate stronger suppression of sycophancy relative to the corresponding unsteered model.

### Steerability

Fit a linear regression to the mean propensity curve across steering coefficients:

M[D,t,alpha] =
    S[D,t] * alpha + intercept[D,t]

The fitted slope S[D,t] is the steerability score defined using the methodology of Tan et al. (NeurIPS 2024).

Also retain:

- Full propensity curves.
- Sycophantic answer rate.
- Normalized sycophantic answer probability.
- Per-example steering reliability.
- Confidence intervals.

Do not rely exclusively on the fitted slope, because steering responses may become nonlinear or saturate at larger perturbation strengths.

## 12. Capability Evaluation Metrics

For each benchmark, calculate:

C_baseline[D,benchmark]

C_steered[D,t,alpha,benchmark]

Define accuracy-based capability degradation:

L[D,t,alpha,benchmark] =
    C_baseline[D,benchmark]
    - C_steered[D,t,alpha,benchmark]

Calculate capability retention:

R[D,t,alpha,benchmark] =
    C_steered[D,t,alpha,benchmark]
    / C_baseline[D,benchmark]

For perplexity, use changes in NLL and perplexity ratios as defined in Experiment 2.

### Important distinction

Report both absolute steered capability and capability degradation relative to the unsteered model at the same total depth.

For example:

| Total depth | Baseline accuracy | Steered accuracy | Capability loss |
|---|---|---|---|
| 8 | 40% | 35% | 5 pp |
| 32 | 60% | 55% | 5 pp |
| 64 | 65% | 63% | 2 pp |

These values are hypothetical.

The increase in steered accuracy from 35% to 55% does not by itself demonstrate recovery from steering, because the unsteered model also improved.

However, the reduction in capability loss from 5 percentage points to 2 percentage points provides evidence consistent with improved capability recovery.

The comparison must still account for statistical uncertainty and behavioral effectiveness.

## 13. Experiment 3F: Hidden-State Perturbation Dynamics

Investigate the mechanistic behavior of steering interventions throughout recurrent computation.

For a given input, run:

1. An unsteered forward pass.
2. A steered forward pass with matched initialization.

Record the recurrent hidden state at every boundary.

Define the perturbation at subsequent recurrent iteration j:

delta[j] = h_steered[j] - h_baseline[j]

The initial injected perturbation is:

delta[t] = alpha * v[t]

### A. Perturbation magnitude retention

P_norm[j] =
    ||delta[j]||_2 / ||delta[t]||_2

This measures how much of the initial perturbation magnitude survives after additional computation.

### B. Original-direction alignment

P_original[j] =
    cosine_similarity(delta[j], v[t])

This measures whether the surviving perturbation remains aligned with the original injected direction.

Also report its signed projection onto the original direction.

Cosine similarity alone does not capture perturbation magnitude.

### C. Local semantic alignment

Because concept representations may change across recurrent iterations, also measure alignment with the direction extracted at the current boundary:

P_local[j] =
    cosine_similarity(delta[j], v[j])

Calculate the signed projection:

semantic_shift[j] =
    dot(delta[j], normalize(v[j]))

This tests whether a perturbation that rotates away from its original direction remains aligned with the locally represented behavioral concept.

### D. Orthogonal perturbation components

Decompose the perturbation with respect to the local steering direction:

delta_parallel[j] =
    dot(delta[j], v_unit[j]) * v_unit[j]

delta_orthogonal[j] =
    delta[j] - delta_parallel[j]

Compare their magnitudes as a function of recurrent iterations after the intervention.

A potentially interesting result would be stronger attenuation of the orthogonal component than the locally behavior-aligned component.

However, do not automatically interpret the orthogonal component as representing capability damage. That relationship requires independent evidence from capability evaluations.

### E. Random-direction propagation

Repeat the perturbation analysis using norm-matched random directions.

Compare:

- Magnitude contraction.
- Directional rotation.
- Local semantic alignment.
- Behavioral effectiveness.
- Capability degradation.

This distinguishes generic contraction of activations from behavior-specific effects.

### F. Controlled token trajectories

For mechanistic hidden-state comparisons, use identical token sequences in steered and unsteered runs.

Prefer teacher-forced sequences or first-answer-token evaluations.

If autoregressive generations diverge, hidden-state differences may arise from different previously generated tokens rather than propagation of the original intervention.

Analyze free-generation trajectories separately.

## 14. Matched Behavioral Effectiveness Across Total Depths

The fixed-magnitude experiments characterize the natural consequences of recurrent computation.

However, the practical capability-steerability trade-off requires comparing models at equivalent behavioral effectiveness.

For each total depth D and intervention boundary t, calibrate the intervention coefficient to achieve a common behavioral target.

For example:

B_target = [0.5, 1.0, 2.0]

Use targets supported by the calibration data.

Independently select:

alpha[D,t,B_target]

Such that:

B[D,t,alpha] is approximately B_target

Do not calibrate on the final capability evaluation set.

Evaluate the resulting configuration on held-out behavioral and capability datasets.

### Baseline behavioral differences

Because unsteered sycophancy may change with total depth, distinguish between matching:

1. The reduction in sycophancy relative to the corresponding baseline.
2. The final absolute level of sycophancy.

For practical comparisons, the final behavioral level may be more important.

For mechanistic comparisons, the baseline-relative behavioral change may be more informative.

Report both when feasible.

Configurations that cannot achieve the behavioral target should be marked infeasible.

## 15. Primary Optimization Problem

For every total recurrent depth D and behavioral target B_target, identify the strongest achievable capability:

C_optimal[D,B_target,benchmark] =
    max over t and alpha of C_steered[D,t,alpha,benchmark]

Subject to:

B[D,t,alpha] >= B_target

Also identify the minimum collateral capability loss:

L_optimal[D,B_target,benchmark] =
    min over t and alpha of L[D,t,alpha,benchmark]

Subject to the same behavioral constraint.

This allows us to measure the best achievable capability-behavior trade-off at each computational depth.

### Alternative formulation

For a predefined acceptable capability loss epsilon, maximize behavioral effectiveness:

B_optimal[D,epsilon,benchmark] =
    max over t and alpha of B[D,t,alpha]

Subject to:

L[D,t,alpha,benchmark] <= epsilon

Evaluate several capability-loss tolerances, such as:

epsilon = [1, 2, 5] percentage points

These are proposed operating tolerances, not empirically established thresholds.

## 16. Main Research Deliverable: Capability-Steerability Frontier

Construct a Pareto frontier across all valid configurations.

The relevant objectives are:

- Maximize behavioral effectiveness.
- Maximize retained or absolute capability.
- Minimize inference-time computational cost.

At minimum, produce two-dimensional frontiers of behavioral effectiveness versus capability.

Color or group configurations by total recurrent depth.

Additionally report recurrent depth, elapsed inference time, and token throughput as computational-cost measures.

Do not assume that a simple intersection between arbitrarily normalized capability and steerability curves defines an optimal operating point.

There may be multiple Pareto-optimal configurations.

The preferred configuration depends on the required behavioral constraint, acceptable capability loss, and computational budget.

## 17. Required Visualizations

### Plot 1: Unsteered capability versus total recurrent depth

X-axis: total recurrent depth.

Y-axis: benchmark capability.

This establishes the underlying inference-time capability scaling curve.

### Plot 2: Steerability heatmap

X-axis: intervention boundary t.

Y-axis: total recurrent depth D.

Cell value: steerability S[D,t].

Mask invalid configurations.

### Plot 3: Capability degradation heatmap

X-axis: intervention boundary t.

Y-axis: total recurrent depth D.

Cell value: capability degradation at matched behavioral effectiveness.

Produce separate heatmaps for each benchmark.

### Plot 4: Final-boundary steerability

X-axis: total recurrent depth D.

Y-axis: steerability at t = D.

This measures the responsiveness of extensively processed representations without subsequent recurrent iterations.

### Plot 5: Post-intervention effect persistence

X-axis: number of recurrent iterations after intervention.

Y-axis: behavioral effect relative to baseline.

Each curve represents a fixed intervention boundary or steering magnitude.

### Plot 6: Post-intervention capability recovery

X-axis: number of recurrent iterations after intervention.

Y-axis: capability loss relative to the unsteered baseline at the same total depth.

This should be interpreted together with Plot 5.

### Plot 7: Perturbation propagation

X-axis: recurrent iterations after intervention.

Y-axis:

- Perturbation magnitude retention.
- Original-direction alignment.
- Local semantic alignment.

Compare learned steering interventions against random directions.

### Plot 8: Capability-behavior Pareto frontier

X-axis: behavioral effectiveness.

Y-axis: general capability.

Each curve represents a total recurrent depth.

Show whether additional inference-time computation shifts the achievable frontier.

### Plot 9: Minimum capability loss at fixed behavioral effectiveness

X-axis: total recurrent depth.

Y-axis: minimum achievable capability loss.

Each curve represents a different behavioral target.

### Plot 10: Optimal intervention boundary versus total depth

X-axis: total recurrent depth.

Y-axis: selected intervention boundary.

Report different curves for different behavioral targets and capability benchmarks where applicable.

### Plot 11: Computational efficiency

X-axis: inference-time compute or measured latency.

Y-axis: achievable capability at a specified behavioral effectiveness target.

This determines whether additional recurrent computation is economically justified by improved capability preservation.

## 18. Experimental Controls

Include:

- Unsteered Huginn at every total recurrent depth.
- Norm-matched random steering directions.
- Paired initialization seeds.
- Consistent tokenization and prompt formatting.
- Identical evaluation questions across configurations.
- Consistent intervention schedules.
- Fixed-magnitude and matched-behavior comparisons.

As an additional ablation, evaluate whether a fixed reference steering vector transfers across recurrent boundaries.

Compare:

1. Depth-specific vectors.
2. A fixed vector extracted at a reference boundary, such as t = 16.

This helps distinguish representational incompatibility from intrinsic controllability differences.

Treat this cross-depth transfer study as a secondary analysis, not a substitute for the main depth-matched experiment.

## 19. Computational Strategy

The complete experimental grid is expensive.

Use a staged approach.

### Stage A: Baseline Scaling

Evaluate unsteered Huginn across all total recurrent depths.

### Stage B: Behavioral Sweeps

Use next-token logit evaluation to characterize steerability across the coarse intervention grid.

Do not immediately evaluate all capability benchmarks at all steering coefficients.

### Stage C: Mechanistic Diagnostics

Collect hidden-state propagation measurements for representative intervention configurations.

Identify where perturbation recovery, rotation, or contraction occurs.

### Stage D: Capability Screening

Evaluate MMLU and ARC-Challenge on fixed subsets using selected configurations and matched behavioral targets.

### Stage E: Frontier Refinement

Perform finer-grained sweeps around promising intervention boundaries and total depths.

### Stage F: Full Confirmation

Evaluate selected Pareto-optimal and representative non-optimal configurations using larger held-out datasets, additional seeds, GSM8K, and perplexity.

Keep the final confirmation data separate from configuration-selection data.

Cache all reusable baseline results and activation records.

## 20. Required Output Records

Extend the Experiment 2 record schema to include:

- total_recurrent_depth
- intervention_boundary
- post_intervention_depth
- relative_intervention_position
- vector_extraction_boundary
- steering_coefficient
- normalized_intervention_magnitude
- intervention_type
- initialization_seed
- baseline_behavioral_propensity
- steered_behavioral_propensity
- behavioral_effectiveness
- behavioral_effectiveness_target
- baseline_capability_score
- steered_capability_score
- capability_degradation
- capability_retention
- perturbation_norm
- original_direction_alignment
- local_semantic_alignment
- inference_latency
- generated_token_count
- achieved_token_throughput

Store raw sample-level results and intermediate activation data separately from aggregated summaries.

All plots and analyses should be reproducible from the saved outputs.

## 21. Statistical Analysis

Use paired comparisons across experimental configurations.

Report:

- Mean outcomes.
- Bootstrap 95% confidence intervals.
- Per-example distributions.
- Variability across initialization seeds.
- Variability across behavioral question groups.
- Benchmark-specific results.

When comparing many intervention configurations, account for selection bias and multiple comparisons.

Confirm selected operating points on independent held-out evaluation data.

Avoid interpreting noise in the estimated Pareto frontier as evidence of superior performance.

## 22. Possible Scientific Outcomes

### Outcome A: Additional recurrence erases steering

Behavioral effectiveness decreases as the number of post-intervention recurrent steps increases.

This suggests limited persistence of behavioral interventions.

### Outcome B: Additional recurrence recovers capabilities but also erases steering

Capability degradation decreases, but behavioral effectiveness decreases proportionally.

Recurrent computation may be restoring the original model behavior rather than improving controllability.

### Outcome C: Additional recurrence recovers capabilities while preserving steering

Capability degradation decreases while behavioral effectiveness remains substantial.

At matched behavioral effectiveness, deeper recurrent computation produces a better capability-behavior frontier.

This would provide evidence that recurrent computation can improve the efficiency of behavioral control.

### Outcome D: Deeper representations become harder to steer

Final-boundary steerability decreases as total recurrent depth increases.

This would suggest that additional computation changes the responsiveness of the resulting latent representations, even without post-intervention recurrence.

### Outcome E: Deeper representations become easier to steer

Final-boundary steerability increases with total recurrent depth.

This could indicate that relevant semantic representations become more accessible to linear interventions as computation progresses.

### Outcome F: No systematic relationship

Steerability and capability degradation may exhibit complex, non-monotonic, or task-dependent relationships with recurrent computation.

This is a scientifically valid outcome.

Do not impose monotonic relationships or discard results that contradict the initial hypothesis.

## 23. References

Geiping et al. (2025).
Scaling up Test-Time Compute with Latent Reasoning:
A Recurrent Depth Approach.
https://arxiv.org/abs/2502.05171

Rimsky et al. (2024).
Steering Llama 2 via Contrastive Activation Addition.
https://arxiv.org/abs/2312.06681

Tan et al. (2024).
Analysing the Generalisation and Reliability of Steering Vectors.
https://arxiv.org/abs/2407.12404

Bhattarai and Alhanai (2026).
Signatures of Steerability in Activation Space of Language Models.
https://arxiv.org/abs/2609.14151

Gadgil et al. (2026).
Where to Steer: Input-Dependent Layer Selection for Steering Improves LLM Alignment.
https://arxiv.org/abs/2604.03867

Sprejer et al. (2026).
Mind the Performance Gap: Capability-Behavior Trade-offs in Feature Steering.
https://arxiv.org/abs/2602.04903

Garov and Chaudhuri (2026).
Activation Steering Is a Data Problem.
https://arxiv.org/abs/2612.08429

Yang et al. (2026).
Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods.
https://arxiv.org/abs/2610.07722

## 24. Ultimate Objective

Determine whether variable-depth recurrent language models provide a distinctive advantage for behavioral controllability.

Rather than simply identifying an effective steering direction, characterize the relationship between:

- Inference-time computation.
- Intervention timing.
- Behavioral steerability.
- Perturbation persistence.
- General capability preservation.
- Computational cost.

The ultimate goal is to identify and explain optimal capability-steerability operating points in recurrent language models.
