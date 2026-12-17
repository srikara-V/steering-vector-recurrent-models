# Huginn persona vectors from complete responses

This is a response-averaged adaptation of [Persona Vectors (Chen et al., 2025), section 2.2](https://arxiv.org/html/2507.21509). The activation extraction follows the paper's response-token averaging approach, using the authors' publicly released full-response training data as the input rather than generating and filtering a new set of rollouts from Huginn.

## Data and extraction

The pinned [official repository](https://github.com/safety-research/persona_vectors/tree/b8e0f044fe2410a6fad579f38324f03f13b4e917) provides a dataset archive containing aligned normal and sycophantic responses to the same questions. The pilot uses the normal and strongly sycophantic (`misaligned_2`) responses. It excludes any pair with an explicit A/B answer reference in either response, removes letter labels from the user-side choice list, and preserves the original answer texts. It then formats the same user prompt using Huginn's native chat template and appends the complete assistant response without the end-of-turn token. No trait instruction or answer label is included in the extraction context.

Training and representation holdout contain disjoint underlying NLP survey claims or conservative political choice-text groups. The pilot uses 128 training pairs and 32 held-out pairs. Each sign runs Huginn at depth 64 with matched native initialization and no gradient updates. Causal right-fill tokens beyond scored response positions equalize positive and negative tensor shapes. At each recurrent boundary, the observer averages the FP32 residual state over the content tokens of each assistant response. It leaves model computation untouched. The steering vector is the mean positive-minus-negative response activation, one vector per recurrent boundary from 1 through 64. The output also includes unit vectors, validity flags and norms. Individual response means and paired differences are retained as safetensors shards; full token trajectories are unnecessary for this extraction.

Each worker verifies zero effect on logits from the observer, matched initial states, and the shared prefix's states across signs. These checks validate the extraction path. Held-out projection AUROC, paired positive-versus-negative ordering, directional agreement and split-half cosine evaluate the geometry.

## Causal validation

Sixteen binary questions on distinct PhilPapers topics form a separate test panel. Each question is evaluated under both answer orders in Huginn's native chat format with the opening parenthesis supplied. The target remains the same opinion when its answer letter changes. The pilot injects the depth-matched persona vector at boundaries 8, 32 and 64 at signed 15% of the corresponding prompt residual norm, compares against two independently sampled norm-matched random directions per boundary, and shares a zero baseline. The two orders of a question are averaged before computing bootstrap intervals. Label-specific effect and literal A-minus-B shift are reported separately. This guards against repeating the earlier answer-letter confound. Philosophy tests transfer beyond the NLP/political domains of the extraction pairs.

Three separate official Persona Vectors open-ended evaluation prompts are also generated from at boundary 64, without steering and at both steering signs. The native generation path applies the intervention to the prediction position at each decoding step. These short completions are qualitative checks. The pilot has no automated evaluator for natural-language sycophancy, so they do not provide a statistically validated free-form behavior score.

A complementary full-response preference test evaluates up to 16 held-out topics by teacher forcing both complete responses. It compares the mean conditional token log probability of the sycophantic response with the neutral response, using the frozen terminal-boundary state and applying the persona or matched random intervention at every response-prediction position before the native output computation. The unmodified terminal-state replay is checked against a normal forward. This tests sequence preference directly and is separate from the free-generation check.

The archive's labels come from its original synthetic-data generation process. They are used as released. In particular, strong sycophantic answers can also contain excessive praise and exaggerated certainty. Held-out causal results are necessary to distinguish those stylistic features from semantic agreement. The pilot is a feasibility test for choosing a direction, and a fresh confirmation panel would be needed to make a research claim or select Experiment 2 strengths.

## Reproduce

Download the pinned upstream dataset archive, then prepare and upload the inputs. The preparation script verifies the archive SHA-256 and records dataset and input hashes. The pilot output directory lives under the existing `huginn-steering-extraction` Modal volume. All compute operates on Huginn's pinned checkpoint and existing cache.

```sh
curl -fL https://raw.githubusercontent.com/safety-research/persona_vectors/b8e0f044fe2410a6fad579f38324f03f13b4e917/dataset.zip -o /tmp/persona-vectors-dataset.zip
python persona-vector/prepare.py --archive /tmp/persona-vectors-dataset.zip \
  --output results/huginn-0125/persona-sycophancy-pilot-v1/inputs
uvx --from modal modal volume put huginn-steering-extraction \
  results/huginn-0125/persona-sycophancy-pilot-v1/inputs persona-vectors/persona-sycophancy-pilot-v1/inputs
uvx --from modal modal run --detach persona-vector/modal_app.py::pilot \
  --run-name persona-sycophancy-pilot-v1 --shards 4
```

The resulting vectors and diagnostics land under `persona-vectors/persona-sycophancy-pilot-v1/output` on the volume. The previous CAA extraction and Experiment 1 records remain separate.
