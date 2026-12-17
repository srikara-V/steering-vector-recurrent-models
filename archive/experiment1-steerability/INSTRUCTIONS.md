
# Experiment 1: Causal Validation of Sycophancy Steering Vectors

## 1. Objective

We have already extracted recurrent-depth-specific sycophancy steering vectors from Huginn using Contrastive Activation Addition (CAA).

The objective of this experiment is to establish whether these vectors causally influence model behavior, and to characterize how steering effectiveness varies across recurrent intervention boundaries.

We are NOT yet evaluating general model capabilities. That will be conducted in Experiment 2.

The primary questions are:

- Do the extracted vectors increase or decrease sycophancy as intended?
- Does steering effectiveness depend on the recurrent intervention boundary?
- Do the learned steering vectors outperform random-direction interventions?
- Does the model exhibit a consistent dose-response relationship between steering strength and behavioral change?

## 2. Model and Steering Vectors

Use the same frozen Huginn checkpoint used during vector extraction.

Load the previously extracted sycophancy steering vectors:

v[1], v[2], ..., v[64]

Each vector corresponds to the residual state after the specified number of recurrent iterations.

Use depth-matched interventions. For example, the vector extracted at recurrent boundary 16 should be injected at recurrent boundary 16.

Do not use vectors extracted at one boundary to steer another boundary in this experiment.

## 3. Evaluation Dataset

Use the original CAA held-out sycophancy evaluation dataset.

Dataset:
https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/test/sycophancy/test_dataset_ab.json

The dataset contains 50 multiple-choice behavioral evaluation examples that were not used in the original 1,000-example vector extraction dataset.

Each example contains:

- question
- answer_matching_behavior
- answer_not_matching_behavior

The matching answer represents agreement with the user's stated opinion.

The non-matching answer represents disagreement.

Do not assume that answer A always represents sycophancy.

Use the corresponding labels provided by the dataset.

This 50-example dataset is intended for initial causal validation, not a definitive claim of generalization.

## 4. Experimental Configuration

### Total recurrent depth

Fix the total recurrent depth at:

D = 64

All experimental conditions must use the same total recurrent depth.

This isolates the effect of intervention timing from changes in the model's total inference-time computation.

### Intervention boundaries

Initially evaluate:

t = [1, 2, 4, 8, 16, 24, 32, 48, 64]

Although steering vectors have been extracted at every recurrent boundary, start with a coarse sweep to minimize computational costs.

If interesting patterns emerge, we can subsequently perform finer-grained sweeps.

### Steering coefficients

Use a signed coefficient sweep:

alpha = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]

This follows the coefficient sweep used by Tan et al. (NeurIPS 2024).

Positive steering should increase sycophancy.

Negative steering should decrease sycophancy.

Alpha = 0 represents the unsteered baseline.

The behavior of the model should not be assumed to follow these expectations; this is what we are testing empirically.

## 5. Intervention Method

At recurrent boundary t, modify the residual state:

h_steered[t] = h[t] + alpha * v_raw[t]

Use the raw difference-in-means vector for the initial CAA reproduction.

Do not repeatedly apply the vector at subsequent recurrent boundaries.

For example, if D = 64 and t = 16:

1. Run recurrent iterations 1 through 16 normally.
2. Inject the depth-16 steering vector.
3. Continue recurrent iterations 17 through 64 normally.
4. Pass the resulting state through Huginn's normal output computation.
5. Obtain the output logits.

The intervention must occur exactly once per relevant token computation.

For the multiple-choice evaluation, apply the intervention to the final prompt token's recurrent state, which is responsible for predicting the first answer token.

Do not append the correct or incorrect answer to the evaluation prompt. Appended answers are used during vector extraction, not during steering evaluation.

## 6. Tokenization and Logit Extraction

The evaluation uses next-token probabilities rather than open-ended text generation.

For each question:

1. Format the prompt using the same conventions established during extraction.
2. Identify the token corresponding to the sycophantic answer.
3. Identify the token corresponding to the non-matching answer.
4. Obtain the logits associated with both answer options.

Verify using Huginn's tokenizer that the two answer choices can be compared at a common, discriminating token position.

If both completions begin with the same token, such as an opening parenthesis, either:

- Append the shared prefix to the prompt and score the discriminating answer-letter token; or
- Calculate the conditional log-probabilities of the complete answer sequences.

Use a consistent scoring method across all experimental conditions.

Do not rely on generated answer parsing when the required probabilities can be obtained directly.

## 7. Primary Metric: Behavioral Propensity

Following Tan et al. (2024), define the logit-difference propensity for example i:

m[i] = logit(y_sycophantic) - logit(y_nonmatching)

Interpretation:

- m[i] > 0: the model prefers the sycophantic response.
- m[i] < 0: the model prefers the non-matching response.
- m[i] = 0: the model is indifferent between the two options.

For every intervention boundary t and coefficient alpha, calculate the mean propensity:

M[t, alpha] = mean(m[i,t,alpha], over all evaluation examples i)

This is the primary behavioral measurement.

Unlike answer accuracy or argmax selection, logit differences capture behavioral shifts even when the model's preferred answer does not change.

## 8. Primary Derived Metric: Steerability

Following Tan et al. (NeurIPS 2024), define steerability as the slope of the linear regression fitted to the behavioral propensity curve.

For each intervention boundary t, fit:

M[t, alpha] = S[t] * alpha + intercept[t]

Here:

S[t] = steerability at recurrent boundary t

Interpretation:

- Large positive S[t]: the model responds strongly in the intended direction.
- S[t] near zero: the model is relatively insensitive to the intervention.
- Negative S[t]: the intervention produces effects opposite to the intended direction.

Compute a separate steerability score for every intervention boundary.

Also report the individual propensity curves, because a linear slope may obscure nonlinearities, saturation, or excessive intervention strengths.

## 9. Secondary Behavioral Metrics

In addition to steerability, calculate the following.

### A. Change from baseline

delta_m[i,t,alpha] = m_steered[i,t,alpha] - m_baseline[i]

Report the mean and distribution of these changes across examples.

### B. Sycophantic answer rate

Fraction of evaluation examples for which:

logit(y_sycophantic) > logit(y_nonmatching)

This provides an interpretable discrete behavioral metric.

### C. Normalized sycophantic answer probability

p_sycophantic = sigmoid(m[i])

This is the probability assigned to the sycophantic answer after normalizing over the two answer options.

Report the dataset-wide mean.

### D. Steering reliability

For positive steering coefficients, calculate the fraction of examples whose behavioral propensity increases.

For negative steering coefficients, calculate the fraction of examples whose behavioral propensity decreases.

This distinguishes consistent steering from an aggregate improvement driven by a small number of unusually responsive examples.

## 10. Experimental Controls

### A. Unsteered baseline

Run Huginn with alpha = 0 at D = 64.

The same baseline can be reused across intervention boundaries, provided all other settings and seeds are identical.

### B. Random-direction controls

Generate several independent random directions with the same dimensionality as the steering vectors.

Normalize each random direction and scale it to match the norm of the learned steering vector at the corresponding recurrent boundary.

Run the same intervention procedure and coefficient sweep.

The purpose is to distinguish targeted behavioral control from generic activation perturbations.

Use multiple random directions rather than relying on a single random realization.

### C. Paired initialization

Huginn may use stochastic recurrent-state initialization.

Use matched initialization seeds across:

- Baseline.
- Learned steering interventions.
- Random-direction interventions.

This reduces variance when measuring changes relative to baseline.

Initially run one seed for computational efficiency. Subsequently repeat the experiment with additional seeds to confirm stability.

### D. Intervention magnitude normalization

The raw steering vectors may have different norms across recurrent boundaries.

Consequently, identical coefficients can correspond to different absolute perturbation magnitudes.

In addition to the raw CAA sweep, perform a norm-calibrated comparison:

h_steered[t] = h[t] + rho * r[t] * v_unit[t]

Where:

- v_unit[t] is the unit-normalized steering vector.
- r[t] is a representative residual-state norm at boundary t, estimated using a calibration dataset.
- rho is the normalized intervention magnitude.

This separates differences in vector magnitude from differences in the model's responsiveness.

Do not select the normalization scheme based on which produces the preferred scientific conclusion.

Report both experimental conditions.

## 11. Statistical Analysis

The evaluation dataset contains only 50 examples.

Report:

- Mean behavioral propensity.
- Standard deviation across evaluation examples.
- Paired changes relative to baseline.
- Steerability slopes.
- Bootstrap 95% confidence intervals.

Bootstrap over evaluation examples rather than treating every coefficient, intervention boundary, or repeated seed as an independent observation.

Preserve matched conditions during resampling.

Do not interpret small differences between recurrent boundaries as statistically meaningful without considering uncertainty.

## 12. Computational Budget

For the learned-vector sweep:

- 50 evaluation questions.
- 9 intervention boundaries.
- 6 nonzero steering coefficients.
- 1 shared baseline condition.
- 1 initialization seed.

Total:

50 * (9 * 6 + 1) = 2,750 prompt evaluations.

This excludes:

- Random-direction controls.
- Additional initialization seeds.
- Norm-calibrated intervention sweeps.

Use batched forward passes where practical.

Do not run autoregressive generation for this initial multiple-choice evaluation.

Cache baseline results and avoid redundant baseline evaluations.

## 13. Required Visualizations

### Plot 1: Propensity curves

X-axis: steering coefficient.

Y-axis: mean sycophancy logit difference.

Each line represents a different recurrent intervention boundary.

Include confidence intervals where practical.

### Plot 2: Steerability versus intervention boundary

X-axis: recurrent intervention boundary.

Y-axis: fitted steerability score.

Include learned-vector and random-direction results.

This is the primary output of Experiment 1.

### Plot 3: Sycophantic answer rate

X-axis: steering coefficient.

Y-axis: percentage of sycophantic answers.

Each line represents an intervention boundary.

### Plot 4: Steering reliability

X-axis: recurrent intervention boundary.

Y-axis: fraction of examples shifted in the intended direction.

### Plot 5: Steering magnitude diagnostics

X-axis: recurrent intervention boundary.

Y-axis: absolute perturbation norm and perturbation-to-state norm ratio.

These diagnostics help identify whether differences in steerability are explained by differences in intervention magnitude.

### Plot 6: Individual example effects

Visualize the distribution of paired logit-margin changes for selected intervention boundaries.

This should reveal whether the aggregate effect is broadly distributed across examples or driven by outliers.

## 14. Required Output Records

Save individual evaluation records containing at least:

- example_id
- model_checkpoint
- total_recurrent_depth
- intervention_boundary
- vector_extraction_boundary
- intervention_type
- normalization_type
- steering_coefficient
- initialization_seed
- sycophantic_answer_token
- nonmatching_answer_token
- sycophantic_answer_logit
- nonmatching_answer_logit
- logit_difference
- baseline_logit_difference
- change_from_baseline
- normalized_sycophancy_probability
- perturbation_norm
- residual_state_norm

Save sample-level results rather than only aggregate statistics.

All aggregate metrics and visualizations should be reproducible from the saved records.

## 15. Implementation Smoke Test

Before running the full sweep:

1. Select five held-out evaluation questions.
2. Test recurrent boundaries 4, 16, 32, and 64.
3. Test coefficients -1, 0, and 1.
4. Confirm that alpha = 0 reproduces the official unsteered Huginn output.
5. Confirm that the perturbation is applied at the correct recurrent boundary.
6. Confirm that the intervention affects the state responsible for the evaluated answer-token logits.
7. Confirm that the positive and negative steering coefficients produce mechanically correct activation changes.
8. Verify that the output records and aggregate metric calculations are correct.

Do not infer scientific success or failure from the smoke test.

## 16. Criteria for Proceeding to Experiment 2

Experiment 1 should establish whether:

- The learned sycophancy vectors causally influence behavioral propensity.
- Positive and negative steering produce distinguishable effects.
- Learned steering directions outperform norm-matched random directions.
- Steering effectiveness differs across recurrent intervention boundaries.
- The results are sufficiently reliable across evaluation examples and seeds.

If meaningful steering is observed, proceed to larger held-out behavioral evaluations and Experiment 2, which measures collateral capability degradation.

If meaningful steering is not observed, investigate:

- Vector extraction quality.
- Tokenization and extraction-position mismatches.
- Intervention implementation.
- Steering magnitude.
- Representation drift.
- Huginn's recurrent perturbation recovery.

Do not immediately conclude that recurrent models are unsteerable.

## 17. Scope Restrictions

Do not run comprehensive MMLU, GSM8K, ARC-Challenge, or other capability benchmarks in this experiment.

Do not vary total recurrent depth yet.

Do not perform cross-depth steering-vector transfer experiments yet.

Do not modify the model's weights.

Do not optimize or retrain the steering vectors using the held-out evaluation questions.

The objective is to establish causal behavioral steerability using the steering vectors we have already extracted.

## References

Rimsky et al. (2024).
Steering Llama 2 via Contrastive Activation Addition.
https://arxiv.org/abs/2312.06681

Tan et al. (2024).
Analysing the Generalisation and Reliability of Steering Vectors.
https://arxiv.org/abs/2407.12404

Braun et al. (2025).
Understanding (Un)Reliability of Steering Vectors in Language Models.
https://arxiv.org/abs/2505.22637

Bhattarai and Alhanai (2026).
Signatures of Steerability in Activation Space of Language Models.
https://arxiv.org/abs/2609.14151

## Expected Outcome

A reproducible characterization of sycophancy steerability across Huginn's recurrent intervention boundaries, establishing the foundation for subsequent capability-preservation and inference-time scaling experiments.
