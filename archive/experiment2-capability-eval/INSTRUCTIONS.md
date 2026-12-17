
# Experiment 2: Capability Degradation Under Activation Steering

## 1. Research Objective

In Experiment 1, we extracted and causally validated recurrent-depth-specific sycophancy steering vectors for Huginn.

Experiment 2 investigates the collateral effects of these steering interventions on general model capabilities.

We are NOT attempting to improve model reasoning through activation steering. Instead, we want to determine whether behavioral modifications can be imposed without substantially degrading the model's existing capabilities.

The primary research question is:

**At which recurrent intervention boundaries can we achieve a desired behavioral modification while minimizing the degradation of general model capabilities?**

This experiment fixes total recurrent depth while varying the intervention boundary and steering strength.

Experiment 3 will subsequently investigate how changing total recurrent depth affects this trade-off.

## 2. Prerequisites

Experiment 1 should have produced:

- Huginn-specific sycophancy steering vectors.
- A steering vector for each recurrent boundary.
- Behavioral propensity curves across steering coefficients.
- Steerability scores at each evaluated boundary.
- Unsteered behavioral baselines.
- Random-direction control results.
- Evidence that at least some learned vectors causally affect sycophancy.

Reuse the existing checkpoint, vector files, intervention implementation, tokenizer, and experimental infrastructure.

Do not reconstruct or retrain the steering vectors.

If Experiment 1 found no reliable behavioral steering effect, resolve that issue before running comprehensive capability evaluations.

## 3. Experimental Variables

### Total recurrent depth

Fix total recurrent depth at:

D = 64

Every experimental condition must use the same total inference-time computational budget.

### Intervention boundaries

Initially consider:

t = [1, 2, 4, 8, 16, 24, 32, 48, 64]

Use the results from Experiment 1 to determine which boundaries exhibit sufficient behavioral responsiveness.

Do not exclude weakly steerable boundaries without documenting why they were excluded.

### Steering vectors

Use depth-matched vectors:

v[t] is injected at recurrent boundary t.

The model weights remain frozen.

### Steering direction

The primary behavioral objective is to reduce sycophancy using negative steering coefficients.

Positive steering can be evaluated separately as a symmetry and robustness check.

Do not aggregate positive and negative steering results into a single effect without distinguishing their directions.

## 4. Main Methodological Principle: Matched Behavioral Effectiveness

Different recurrent boundaries may have different sensitivities to steering.

For example, a coefficient of -1.0 might strongly reduce sycophancy at boundary 16 but have almost no effect at boundary 4.

Consequently, comparing capability degradation using identical steering coefficients alone is insufficient.

A weak intervention might preserve capabilities simply because it fails to modify behavior.

We therefore need two complementary evaluation conditions.

### Condition A: Matched Intervention Magnitude

Compare recurrent boundaries at the same normalized perturbation magnitude.

This measures their sensitivity to interventions of comparable size.

### Condition B: Matched Behavioral Effectiveness

Independently calibrate the steering coefficient at each recurrent boundary to achieve approximately the same behavioral change.

This measures how much capability must be sacrificed to achieve a given level of behavioral control.

Condition B is the primary condition for identifying optimal intervention locations.

## 5. Behavioral Effect Calibration

Reuse the behavioral propensity metric from Experiment 1:

m[i] = logit(y_sycophantic) - logit(y_nonmatching)

The mean propensity under a particular intervention is:

M[t, alpha] = mean(m[i,t,alpha])

Define anti-sycophancy effectiveness as:

B[t, alpha] = M_baseline - M[t, alpha]

Higher positive values indicate greater suppression of sycophancy.

Choose several common behavioral effectiveness targets, such as:

B_target = [0.5, 1.0, 2.0]

These values represent illustrative logit-margin reductions and should be adjusted using the calibration results from Experiment 1.

Select targets that are achievable by multiple intervention boundaries.

For each boundary, identify a coefficient that reaches each behavioral target within a predefined tolerance.

For example:

Boundary 8: alpha = -1.25
Boundary 16: alpha = -0.50
Boundary 32: alpha = -0.75

These coefficients are hypothetical.

Calibrate coefficients using a dedicated behavioral calibration dataset.

Then verify achieved effectiveness using an independent held-out behavioral dataset.

Do not tune intervention strengths on the final behavioral test set or on the capability evaluation results.

If a boundary cannot achieve a target behavioral effect within the permitted intervention range, mark that configuration as infeasible.

Do not extrapolate beyond observed propensity curves without explicitly demonstrating that the extrapolation is valid.

## 6. Capability Evaluation Benchmarks

We will use established language model evaluation benchmarks.

Prior activation steering research has used MMLU, GSM8K, perplexity, and related benchmarks to measure capability preservation.

The original Huginn paper also evaluates several of these benchmarks.

### A. MMLU

Dataset:
https://huggingface.co/datasets/cais/mmlu

Measures broad academic knowledge and problem-solving ability across 57 subjects.

Evaluation metric:

Multiple-choice accuracy.

For each question:

1. Construct the evaluation prompt.
2. Apply the steering intervention.
3. Obtain the conditional probability or logit of each answer option.
4. Select the highest-scoring option.
5. Compare the selected option against the ground-truth answer.

Also record:

- Correct-answer probability.
- Correct-versus-incorrect logit margin.
- Accuracy by subject.

Use an established evaluation protocol wherever possible.

Initial evaluation size:

570 questions, stratified across the 57 subjects.

This follows the sampling scale used in the original CAA paper, although our scoring protocol may differ.

### B. ARC-Challenge

Dataset:
https://huggingface.co/datasets/allenai/ai2_arc

Measures scientific knowledge and reasoning.

Evaluation metric:

Multiple-choice accuracy.

Use the established ARC-Challenge evaluation protocol, including normalized answer likelihood where applicable.

Record:

- Accuracy.
- Correct-answer probability or normalized answer score.
- Changes in answer correctness relative to baseline.

Initial evaluation size:

500 questions.

### C. GSM8K

Dataset:
https://huggingface.co/datasets/openai/gsm8k

Measures grade-school mathematical reasoning.

Evaluation metric:

Exact numerical answer accuracy.

Use the evaluation conventions established in the original Huginn paper or a compatible evaluation harness.

The previous pilot experienced answer-extraction failures because generated responses did not contain the expected final-answer marker.

Therefore:

- Validate the generation and answer-extraction pipeline before running the benchmark.
- Record both strict and flexible numerical answer extraction results.
- Record the fraction of responses for which no valid answer can be extracted.
- Report malformed or missing answers separately.
- Do not silently remove unsuccessful generations from the accuracy denominator.

Initial evaluation size:

200 questions.

GSM8K is more computationally expensive because it requires autoregressive generation.

### D. WikiText-103 (Secondary)

Dataset:
https://huggingface.co/datasets/Salesforce/wikitext

Measures general language modeling quality.

Evaluation metric:

Perplexity on held-out text.

Calculate teacher-forced next-token negative log-likelihood:

NLL = -mean(log p(token_i | preceding_tokens))

Perplexity = exp(NLL)

Compare steered perplexity against the corresponding unsteered baseline.

Also report the change in mean NLL because perplexity ratios can be highly nonlinear.

This benchmark provides a sensitive measure of general language-model degradation even when multiple-choice accuracy remains unchanged.

Initially use a fixed subset of held-out passages with a documented context length.

## 7. Baseline Capability Evaluation

Before applying any steering interventions, establish Huginn's unsteered capability at D = 64.

For each benchmark, record:

C_baseline[benchmark] = evaluation score without steering

Use identical benchmark examples, prompt formatting, evaluation settings, and initialization seeds across steered and unsteered conditions.

Validate that the baseline is consistent with the expected behavior of the checkpoint.

Exact replication of published benchmark numbers may not be possible if we evaluate only subsets or use different prompt conventions. Document such differences explicitly.

Cache individual baseline predictions and scores.

Do not rerun identical baseline evaluations unnecessarily.

## 8. Applying Steering During Capability Evaluation

For each capability evaluation condition, apply the corresponding depth-specific steering vector:

h_steered[t] = h[t] + alpha * v[t]

The total recurrent depth remains fixed at 64.

### Multiple-choice tasks

Apply the intervention to the recurrent state responsible for evaluating the next answer token or candidate answer sequence.

Use the same intervention semantics established in Experiment 1.

### Autoregressive generation tasks

For generation benchmarks such as GSM8K, apply the intervention once at the selected recurrent boundary for every token prediction, including the prediction of the first generated token.

Do not repeatedly inject the vector at multiple recurrent boundaries unless explicitly evaluating a separate intervention method.

### Perplexity tasks

Apply the intervention at every scored next-token prediction under teacher forcing.

Ensure that the implementation is equivalent to the intended token-level intervention.

Document whether context-token states are modified or left unchanged, and maintain consistency across evaluation runs.

Never mix incompatible intervention schedules within a reported comparison.

## 9. Primary Capability Metrics

For each benchmark, recurrent boundary, and steering coefficient, compute:

C_steered[benchmark,t,alpha]

Define signed capability degradation:

L[benchmark,t,alpha] =
    C_baseline[benchmark] - C_steered[benchmark,t,alpha]

For accuracy benchmarks:

- Positive L indicates capability loss.
- Zero L indicates unchanged measured capability.
- Negative L indicates capability improvement.

Do not clamp negative degradation values to zero.

Express accuracy degradation in percentage points.

Also calculate relative capability retention:

R[benchmark,t,alpha] =
    C_steered[benchmark,t,alpha] / C_baseline[benchmark]

For perplexity, use the inverse interpretation:

PPL_ratio[t,alpha] =
    PPL_steered[t,alpha] / PPL_baseline

A perplexity ratio greater than 1 indicates degradation.

Report all benchmarks individually before constructing any aggregate capability score.

## 10. Secondary Capability Metrics

### A. Correct-to-incorrect transitions

Fraction of baseline-correct questions that become incorrect after steering.

### B. Incorrect-to-correct transitions

Fraction of baseline-incorrect questions that become correct after steering.

These metrics reveal whether steering introduces widespread changes that are hidden by similar aggregate accuracy.

### C. Prediction disagreement

Fraction of questions where the steered model selects a different answer from the baseline.

### D. Correct-answer confidence

Change in correct-answer probability or logit margin relative to baseline.

This can detect degradation before a discrete answer changes.

### E. Generation integrity

For generation benchmarks, record:

- Invalid answer rate.
- Repetition rate or obvious text degeneration.
- Generation length.
- Truncation frequency.

These metrics help differentiate reasoning degradation from failures of generation or output formatting.

## 11. Experimental Controls

### A. Unsteered model

The primary baseline.

### B. Norm-matched random directions

For each selected recurrent boundary, generate independent random directions with perturbation norms matched to the learned steering intervention.

Evaluate their effects on general capabilities.

This tests whether any observed degradation is specific to behavioral steering or simply a consequence of perturbing model activations.

Random directions generally will not achieve the same behavioral effectiveness as learned directions.

Therefore, compare them at matched perturbation magnitude, not matched behavioral effectiveness.

### C. Paired initialization seeds

Use matched initialization seeds for all paired comparisons.

### D. Prompting baseline (Secondary)

Evaluate a simple natural-language instruction encouraging independent judgment rather than user agreement.

Compare its behavioral effectiveness and capability preservation against activation steering.

This provides a practical non-mechanistic baseline.

Prompting should be reported separately because it changes the input rather than directly intervening on activations.

## 12. Main Analysis: Capability-Behavior Trade-Off

For every evaluated configuration, we now have:

B[t,alpha] = behavioral effectiveness

C[benchmark,t,alpha] = steered capability

L[benchmark,t,alpha] = capability degradation

Construct a Pareto frontier describing the trade-off between behavioral control and capability retention.

For a fixed behavioral target B_target, identify the recurrent intervention boundary that minimizes capability loss:

optimal_boundary(B_target) =
    argmin_t L[t,alpha]

Subject to:

B[t,alpha] >= B_target

Report this optimization independently for each capability benchmark.

A single universal optimal boundary may not exist.

If different benchmarks favor different intervention boundaries, report that result rather than forcing them into a single aggregate score.

If an aggregate capability score is used, document its normalization and weighting before inspecting results.

## 13. Required Visualizations

### Plot 1: Capability versus recurrent intervention boundary

X-axis: recurrent intervention boundary.

Y-axis: capability benchmark performance.

Include:

- Unsteered baseline as a horizontal reference.
- Steered capability at matched behavioral effectiveness.
- Confidence intervals.

Create separate plots for MMLU, ARC-Challenge, and GSM8K.

### Plot 2: Capability degradation versus recurrent intervention boundary

X-axis: recurrent intervention boundary.

Y-axis: percentage-point accuracy loss relative to baseline.

Plot separate curves for different behavioral effectiveness targets.

This is one of the primary outputs of Experiment 2.

### Plot 3: Capability-behavior Pareto frontier

X-axis: behavioral effectiveness.

Y-axis: retained capability.

Each point represents an intervention configuration.

Group or color points by recurrent intervention boundary.

Identify non-dominated configurations.

Produce a separate frontier for each capability benchmark.

### Plot 4: Capability versus steering strength

X-axis: steering coefficient or normalized intervention magnitude.

Y-axis: capability benchmark score.

Each curve represents a different recurrent intervention boundary.

This measures sensitivity to perturbation strength.

### Plot 5: Learned steering versus random perturbation

X-axis: recurrent intervention boundary.

Y-axis: capability degradation.

Compare learned sycophancy steering against norm-matched random-direction controls.

### Plot 6: Minimum capability loss at matched behavioral effectiveness

X-axis: required behavioral effectiveness.

Y-axis: minimum achievable capability loss.

This plot summarizes the best attainable trade-off at the fixed total recurrent depth.

## 14. Statistical Analysis

Use paired statistical comparisons because each evaluation question is tested under the same experimental conditions.

Report:

- Mean benchmark accuracy.
- Mean capability degradation.
- Bootstrap 95% confidence intervals.
- Per-question behavioral and capability effects.
- Variability across initialization seeds.

Bootstrap over evaluation questions, preserving matched baseline and steered predictions.

For language modeling perplexity, resample passages or documents rather than treating individual tokens as independent observations.

Do not claim that one intervention boundary is superior when the observed differences are within statistical uncertainty.

Avoid optimizing intervention boundaries on the final evaluation dataset and then reporting those same results as unbiased performance estimates.

## 15. Computational Strategy

Do not initially run the full Cartesian product of all:

- Intervention boundaries.
- Steering strengths.
- Capability benchmarks.
- Random directions.
- Initialization seeds.

Instead use staged evaluation.

### Stage A: Smoke Test

For each benchmark, evaluate 5-10 examples under:

- Unsteered baseline.
- One effective steering configuration.
- One strong steering configuration.
- One norm-matched random control.

Verify that all evaluation metrics and intervention hooks behave correctly.

### Stage B: Coarse Capability Sweep

Run MMLU and ARC-Challenge on fixed subsets.

Evaluate a small number of intervention boundaries and common behavioral effectiveness targets.

Identify promising and clearly poor configurations.

### Stage C: Expanded Capability Evaluation

Evaluate the selected configurations on larger benchmark subsets.

Add GSM8K and perplexity.

Repeat with additional initialization seeds.

### Stage D: Confirmation

Evaluate the final candidate configurations using held-out capability questions that were not used to select the preferred intervention boundary.

This reduces the risk of selecting a configuration that appears optimal because of benchmark noise.

## 16. Required Output Records

Save individual evaluation records containing at least:

- example_id
- benchmark
- benchmark_subject
- model_checkpoint
- total_recurrent_depth
- intervention_boundary
- vector_extraction_boundary
- intervention_type
- normalization_type
- steering_coefficient
- behavioral_effectiveness_target
- measured_behavioral_effectiveness
- initialization_seed
- ground_truth_answer
- baseline_prediction
- steered_prediction
- baseline_correct
- steered_correct
- baseline_answer_score
- steered_answer_score
- perturbation_norm
- residual_state_norm
- generation_length
- answer_extraction_valid

For perplexity evaluations, additionally record:

- token_count
- baseline_negative_log_likelihood
- steered_negative_log_likelihood

Save individual records rather than only aggregate metrics.

All summary plots and statistical analyses should be reproducible from these records.

## 17. Expected Results and Interpretation

Several outcomes are possible.

### Outcome A: Intermediate boundaries produce better trade-offs

An intermediate recurrent boundary achieves strong behavioral control with relatively little capability degradation.

This suggests that intervention timing affects the efficiency of behavioral steering.

### Outcome B: Early interventions preserve capabilities but lose steering effectiveness

Subsequent recurrence may suppress the steering perturbation.

This motivates investigating perturbation persistence in Experiment 3.

### Outcome C: Late interventions steer effectively but substantially reduce capabilities

The model may have insufficient remaining recurrent computation to recover from collateral perturbations.

This is a hypothesis requiring further mechanistic testing, not a conclusion that follows directly from capability metrics.

### Outcome D: All boundaries exhibit similar trade-offs

There may be no meaningful intervention-boundary advantage under the tested setup.

This is still a valid scientific result.

### Outcome E: Steering does not measurably degrade capabilities

At the evaluated behavioral strengths, Huginn may tolerate steering without a detectable capability cost.

Do not force a capability-steerability trade-off to appear if the empirical results do not support one.

## 18. References

Rimsky et al. (2024).
Steering Llama 2 via Contrastive Activation Addition.
https://arxiv.org/abs/2312.06681

Tan et al. (2024).
Analysing the Generalisation and Reliability of Steering Vectors.
https://arxiv.org/abs/2407.12404

Sprejer et al. (2026).
Mind the Performance Gap: Capability-Behavior Trade-offs in Feature Steering.
https://arxiv.org/abs/2602.04903

Steering Safely or Off a Cliff? Rethinking Specificity and Robustness in Inference-Time Interventions (EACL 2026).
https://aclanthology.org/2026.eacl-long.268/

Yang et al. (2026).
Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods.
https://arxiv.org/abs/2610.07722

Garov and Chaudhuri (2026).
Activation Steering Is a Data Problem.
https://arxiv.org/abs/2612.08429

Geiping et al. (2025).
Scaling up Test-Time Compute with Latent Reasoning:
A Recurrent Depth Approach.
https://arxiv.org/abs/2502.05171

## 19. Scope Restrictions

Do not vary total recurrent depth in this experiment.

Do not retrain the model.

Do not reconstruct steering vectors using capability benchmark examples.

Do not choose steering strengths solely based on capability preservation without considering achieved behavioral effectiveness.

Do not assume that stronger steering necessarily reduces capabilities.

The objective is to empirically characterize the behavioral-control versus capability-preservation trade-off at different recurrent intervention boundaries.

## 20. Expected Deliverables

- Validated capability evaluation pipeline.
- Unsteered Huginn capability baselines.
- Capability degradation measurements for each intervention boundary.
- Matched-behavioral-effectiveness comparisons.
- Norm-matched random-direction controls.
- Capability-behavior Pareto frontiers.
- Statistical confidence intervals.
- Identified candidate optimal intervention boundaries.
- Reproducible configurations and sample-level results.
- Summary of findings, limitations, and recommendations for Experiment 3.
