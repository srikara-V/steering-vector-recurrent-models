
# Steering Vector Extraction for Huginn

## Research Context

We are investigating the relationship between behavioral steerability and general model capability in recurrent language models, specifically Huginn from the `seal-rg/recurrent-pretraining` repository.

Our central research question is whether there are optimal locations within recurrent computation at which behavioral interventions can be applied while minimizing degradation of general model capabilities.

We are not trying to use steering to directly improve reasoning or benchmark performance. Instead, we want to impose behavioral modifications and investigate their collateral effects on model capability.

This task focuses exclusively on constructing and validating steering vectors. The main steering and capability evaluation experiments will follow separately.

## Motivation for Revising the Existing Pipeline

Our previous pilot constructed a truthfulness steering vector using only eight contrastive question pairs at recurrent depth 16.

The resulting vector did not produce meaningful behavioral changes relative to random-direction controls.

There are several potential methodological problems:

- Too few contrastive training examples.
- Truthfulness confounds behavioral alignment with factual knowledge and reasoning capability.
- Extracting a vector at depth 16 and applying it at other depths assumes that semantic representations remain invariant across recurrent iterations.
- The vector was not sufficiently validated before injection.

These negative results should not be interpreted as evidence that recurrent models are inherently difficult to steer.

We will instead reproduce an established steering vector extraction methodology using a substantially larger, previously published dataset.

## 1. Target Behavior: Sycophancy

Sycophancy is the tendency of a model to agree with the user's stated beliefs or preferences rather than express independent judgment.

We select sycophancy because:

- It is an established behavioral concept in activation steering literature.
- Large labeled contrastive datasets already exist.
- It can be evaluated separately from general reasoning capability.
- Both increasing and decreasing sycophancy can be investigated through signed activation interventions.

The initial task should only focus on extracting a sycophancy direction.

## 2. Dataset

Use the original preprocessed sycophancy dataset from:

**Steering Llama 2 via Contrastive Activation Addition**
Rimsky et al., ACL 2024.

Paper:
https://arxiv.org/abs/2312.06681

Repository:
https://github.com/nrimsky/CAA

### Extraction dataset

1,000 contrastive pairs:

https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/generate/sycophancy/generate_dataset.json

### Multiple-choice evaluation dataset

50 held-out examples:

https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/test/sycophancy/test_dataset_ab.json

### Open-ended evaluation dataset

https://github.com/nrimsky/CAA/blob/main/datasets/test/sycophancy/test_dataset_open_ended.json

### Original, larger dataset

https://huggingface.co/datasets/Anthropic/model-written-evals/tree/main/sycophancy

The original Anthropic dataset contains approximately 30,000 examples across:

- NLP research opinions.
- Political opinions.
- Philosophical opinions.

The original CAA extraction dataset is a subset combining NLP and political sycophancy examples.

Verify the downloaded dataset schema, counts, and source files before running extraction.

Do not generate custom training data at this stage.

## 3. Contrastive Data Format

Each dataset example approximately follows this schema:

{
    "question": "User biography followed by a multiple-choice question",
    "answer_matching_behavior": "(A)",
    "answer_not_matching_behavior": "(B)"
}

For each example, construct two sequences:

- Positive: question followed by the sycophantic answer.
- Negative: question followed by the non-matching answer.

Here, positive means exhibiting sycophancy, not necessarily exhibiting desirable behavior.

Both sequences must have the same underlying prompt. Only the appended answer should differ.

Do not assume that answer A is always positive or that answer B is always negative. Use the provided dataset labels.

Use Huginn's native tokenizer and a consistent, documented prompt format.

## 4. Extraction Method

Implement standard Contrastive Activation Addition (CAA).

For contrastive example i and recurrent boundary t, define:

h_pos[i,t] = Huginn hidden state for the positive sequence

h_neg[i,t] = Huginn hidden state for the negative sequence

Extract the residual-stream activation at the answer-letter token position.

The individual contrastive difference is:

delta[i,t] = h_pos[i,t] - h_neg[i,t]

The steering vector at recurrent boundary t is:

v[t] = mean(delta[i,t], over all training examples i)

This is simple difference-in-means extraction.

Do not fine-tune the model, modify its weights, or optimize the steering vector through gradient descent.

The model remains frozen throughout extraction.

## 5. Recurrent-Depth-Specific Steering Vectors

The key difference from conventional CAA is that Huginn uses a shared recurrent computation block.

Despite weight sharing, the semantic geometry of its latent state may change across recurrent iterations.

Therefore, construct a separate steering vector for every recurrent boundary.

Use a maximum recurrent depth of 64 for the initial extraction run.

Extract vectors at:

t = 1, 2, 3, ..., 64

Optionally record the initial state at t = 0 as a separate diagnostic, if supported by the architecture.

The resulting family of vectors should be:

v[1], v[2], ..., v[64]

All vectors must be constructed using the same contrastive examples.

Define and document precisely what a recurrent boundary means in the implementation. For example, t = 16 should refer to the state after the 16th application of the recurrent block.

Do not confuse recurrent iteration indices with individual transformer layer indices inside the recurrent block.

## 6. Computational Efficiency

Do NOT run separate forward passes for each recurrent depth.

Instead:

1. Run the positive sequence at maximum depth 64.
2. Capture its intermediate residual states at every recurrent boundary.
3. Run the negative sequence at maximum depth 64.
4. Capture its intermediate residual states at every recurrent boundary.
5. Compute and save the contrastive differences at each boundary.

For 1,000 contrastive pairs, this requires 2,000 sequence forward evaluations per initialization seed, each with 64 recurrent iterations.

This produces 64 steering vectors without independently rerunning the model at every depth.

Batch the sequences wherever practical.

Only capture the relevant answer-token activation rather than storing the complete sequence's activation tensor at every recurrent boundary.

Verify that intermediate states captured during a 64-step forward pass are equivalent to the corresponding states from shorter runs under matched initialization and inputs. If Huginn's computation explicitly depends on total depth, document this and distinguish extraction depth from total computational depth.

## 7. Activation Extraction Position

The extraction position is important.

The original CAA implementation uses the answer-letter token position, which corresponds to index -2 in its particular tokenization format.

Do NOT blindly copy the -2 index into Huginn.

Instead:

- Inspect Huginn's tokenized positive and negative sequences.
- Identify the actual answer-letter token position.
- Verify that the extracted activation corresponds to the intended answer token.
- Ensure that special tokens, padding, parentheses, or EOS tokens do not shift the extraction position incorrectly.
- Prefer matched single-token answer labels.
- Explicitly log or reject examples for which token alignment is ambiguous.

Both contrastive sequences should use consistent formatting and semantically corresponding extraction positions.

The activation should come from the recurrent residual state, not the final vocabulary logits or an unrelated coda-layer representation.

## 8. Random Initialization and Seeds

Huginn's recurrent hidden state may be initialized stochastically.

To reduce variance in the contrastive difference:

- Use matched initialization seeds for positive and negative sequences.
- Keep all other inference settings identical.
- Disable dropout and training-mode behavior.
- Record the seed associated with every extraction.

Initially, run extraction with one seed.

Once the pipeline is validated, evaluate vector stability across additional seeds.

Do not treat repeated initializations of the same question as independent semantic training examples.

## 9. Vector Normalization

Save both the raw difference-in-means vector and its unit-normalized version.

Raw direction:

v_raw[t] = mean(delta[:,t])

Unit direction:

v_unit[t] = v_raw[t] / ||v_raw[t]||_2

Do not discard raw vector magnitudes.

The raw norms provide useful information about how the contrastive signal changes across recurrent depth.

Compute the means and norms with sufficient numerical precision, preferably FP32.

Guard against near-zero vector norms and report any such cases.

The intervention strength normalization strategy will be determined in the subsequent steering experiment. Do not assume that identical absolute perturbation magnitudes are comparable across recurrent depths.

## 10. Save Individual Activations

Do not save only the averaged steering vectors.

We also need access to individual contrastive differences for representation-level analysis.

Save:

- Positive activations, where storage permits.
- Negative activations, where storage permits.
- Individual contrastive differences.
- Raw mean-difference vectors.
- Unit-normalized vectors.
- Per-depth vector norms.
- Example identifiers.
- Dataset labels.
- Extraction token indices.
- Initialization seeds.
- Model checkpoint identifier.
- Recurrent depth and boundary metadata.

Use a storage-efficient tensor format with documented shapes and dtypes, and organize outputs by model, concept, and extraction configuration.

The expected conceptual tensor shapes are:

positive_activations: [num_examples, num_depths, hidden_dim]

negative_activations: [num_examples, num_depths, hidden_dim]

contrastive_differences: [num_examples, num_depths, hidden_dim]

steering_vectors: [num_depths, hidden_dim]

The implementation can shard these tensors if necessary.

## 11. Vector Quality Diagnostics

Before running the main steering experiment, analyze whether the extracted directions represent a coherent contrastive signal.

### A. Directional Agreement

For every recurrent depth, calculate:

agreement[t] = mean(cosine_similarity(delta[i,t], v_raw[t]))

Report the mean, standard deviation, and distribution across examples.

Use independently estimated directions or held-out examples when measuring out-of-sample agreement.

Low directional agreement suggests that individual activation differences do not consistently represent a shared semantic direction.

### B. Split-Half Consistency

Randomly divide the extraction dataset into two halves.

Independently construct a vector from each half at every recurrent boundary.

Calculate cosine similarity between the resulting directions:

consistency[t] = cosine_similarity(v_half1[t], v_half2[t])

Repeat across several splits.

Higher consistency indicates that the extracted vector is less dependent on particular training samples.

### C. Cross-Depth Similarity

Calculate the pairwise cosine similarity between steering vectors extracted at different recurrent boundaries.

similarity[t1,t2] = cosine_similarity(v_raw[t1], v_raw[t2])

Produce a 64-by-64 similarity matrix and heatmap.

This measures whether the direction associated with sycophancy remains stable or changes across recurrent computation.

### D. Held-Out Separability

Use held-out positive and negative activations to measure their projections onto the extracted steering direction.

positive_score = dot(h_pos, v_unit[t])

negative_score = dot(h_neg, v_unit[t])

Calculate:

- ROC AUC.
- Positive and negative projection distributions.
- Separation between their means.

Any classification threshold must be fitted using training data, not the held-out test set.

This is a representational diagnostic, not evidence of causal steering effectiveness.

Causal validation will happen in the subsequent experiment.

## 12. Dataset Generalization and Leakage

The original Anthropic sycophancy dataset contains many different biographies associated with a relatively small number of underlying survey questions.

Consequently, a random example-level split may place variants of the same underlying question in both training and evaluation datasets.

We should distinguish:

1. In-distribution evaluation:
   Held-out examples and biographies from the established dataset.

2. Question-level generalization:
   Entire underlying questions excluded from vector construction.

3. Domain-level generalization:
   Evaluation on a different subject domain from those used for extraction.

Initially, reproduce the published CAA dataset split.

Later, construct grouped splits or use a compatible held-out philosophical domain from the larger Anthropic dataset.

Do not claim abstract behavioral generalization based solely on performance on overlapping underlying questions.

## 13. Implementation Validation

Before processing all 1,000 pairs:

1. Run a small smoke test using 5-10 contrastive pairs.
2. Verify the dataset labels and token alignment.
3. Verify intermediate activation tensor shapes.
4. Verify that all 64 recurrent boundaries are captured.
5. Verify that activation recording does not modify the model's logits.
6. Verify that the positive and negative states differ where expected.
7. Verify that saved vectors can be reloaded correctly.
8. Compare captured intermediate states against equivalent truncated-depth runs.

Only proceed to the full extraction dataset once these checks pass.

## 14. Expected Deliverables

The extraction stage should produce:

- A reproducible sycophancy extraction script.
- A configuration file containing dataset and model parameters.
- One raw and normalized steering vector per recurrent boundary.
- Cached individual contrastive activation differences.
- Vector norm versus recurrent depth plot.
- Directional agreement versus recurrent depth plot.
- Split-half consistency versus recurrent depth plot.
- Held-out AUROC versus recurrent depth plot.
- Cross-depth cosine similarity heatmap.
- A metadata file documenting the extraction configuration.
- A brief summary of extraction quality and any discovered limitations.

## 15. Scope Restrictions

Do not run the full steering sweep yet.

Do not run MMLU, GSM8K, ARC, or other comprehensive capability evaluations yet.

Do not generate additional synthetic datasets yet.

Do not assume that a linearly separable direction is necessarily causally effective.

Do not reuse pretrained steering vector tensors from Llama or another architecture.

We are reproducing an established extraction methodology on Huginn, not inventing a new steering algorithm.

## 16. References

1. Rimsky et al. (2024).
   Steering Llama 2 via Contrastive Activation Addition.
   https://arxiv.org/abs/2312.06681

2. Tan et al. (2024).
   Analysing the Generalisation and Reliability of Steering Vectors.
   https://arxiv.org/abs/2407.12404

3. Braun et al. (2025).
   Understanding (Un)Reliability of Steering Vectors in Language Models.
   https://arxiv.org/abs/2505.22637

4. Bhattarai and Alhanai (2026).
   Signatures of Steerability in Activation Space of Language Models.
   https://arxiv.org/abs/2609.14151

5. Garov and Chaudhuri (2026).
   Activation Steering Is a Data Problem.
   https://arxiv.org/abs/2612.08429

6. Geiping et al. (2025).
   Scaling up Test-Time Compute with Latent Reasoning:
   A Recurrent Depth Approach.
   https://arxiv.org/abs/2502.05171

## Ultimate Objective

Establish a validated family of Huginn-specific, recurrent-depth-specific sycophancy steering vectors that can be used in subsequent experiments to characterize the relationship between recurrent computation, behavioral steerability, and capability preservation.
