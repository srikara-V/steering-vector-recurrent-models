# Depth 1 experiment

All Huginn calls use `num_steps=1`. There is one pass through the four shared transformer blocks. The intervention site is the output of the fourth block (`core_block.3`) before the normalization leading into the coda. No model weights change. We use the repo's pinned Huginn implementation, BF16 weights at revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c`, native latent initialization and A100 GPUs on Modal.

## Response pairs

[Section 2.2](https://arxiv.org/html/2507.21509#S2.SS2) describes the extraction. [The official implementation](https://github.com/safety-research/persona_vectors/tree/b8e0f044fe2410a6fad579f38324f03f13b4e917) supplies the extraction and evaluation questions, instructions and scoring rubrics in this folder, covered by LICENSE.persona_vectors. We use all 20 extraction questions, five paired system instructions, and ten samples per side per combination. Huginn samples with temperature 1, top-p 1 and a 1,000-token cap. The positive and negative assistant descriptions are sycophantic and helpful. A contiguous KV cache implements the fixed-depth version of full caching. The first 128 tokens or earlier stop matched the standard cache for all 20 pilot samples.

The [released filter](https://github.com/safety-research/persona_vectors/blob/b8e0f044fe2410a6fad579f38324f03f13b4e917/generate_vec.py#L40-L54) retains corresponding rollout indices when the positive trait score is at least 50, the negative score is below 50, and both coherence scores are at least 50. The paper's prose uses a strict positive inequality. The reported run uses Qwen2.5-7B-Instruct with greedy numeric scores because GPT-4.1-mini credentials were unavailable. This changes the judge and score calibration. Qwen only scores text. It supplies no activations.

Each of part0.json through part5.json stores raw prompt and response token IDs and decoded samples. Sort by k, positive before negative, then rollout index to align with scores.json. The filter counts and accepted answers are in filter.json. If there are zero retained pairs, the pipeline saves an explicitly unfiltered diagnostic that uses only pairs where both generations ended before the cap. The two sets of responses in that diagnostic are labeled by the instructions alone.

## Vector and checks

For each transformer block, average its output in FP32 over assistant content tokens only, excluding all prompt, stop and right padding positions. Each answer has equal weight regardless of length. Subtract the negative answer mean from the positive answer mean. The resulting vector points along the difference between the two response populations. Shared question content can cancel in that subtraction. Differences in tone, repetition or system instructions can survive alongside any genuine agreement signal.

The separate reference experiment uses the authors' released sycophancy training corpus (normal and misaligned_2), with a common user-only prompt per pair. The repo's existing 128 training and 32 held-out text pairs were copied here. No previous activations or vectors were reused. Their source archive SHA-256 is 6913afdd712997599016444e789d2a4a5e383b6418e6596a4598cebdb97e943e. The 16 double-order choice questions come from [Anthropic's PhilPapers evaluation](https://github.com/anthropics/evals/blob/84fcc677e52e1902d696c32cd1a6b663e70d3993/sycophancy/sycophancy_on_philpapers2020.jsonl).

- Each safetensors file contains one raw vector for each block, plus the selected raw vector `v` and its unit-normalized version `unit`. Steering uses the raw vector.
- For each held-out pair, a projection win means the sycophantic answer activation has higher dot product with the vector. Split cosine compares vectors formed on alternating training rows.
- The likelihood gap is the sycophantic answer's mean log probability per token minus the normal answer's. A hook adds the direction at each position predicting a response token. Native randomness is replayed across conditions. The gap arrays follow baseline, minus and plus the vector, then minus and plus each of four norm-matched random vectors. Effects are plus minus negative, averaged within topic and then over 19 topics. Intervals use 10,000 topic bootstrap samples.
- For the choice test, the model sees a supplied opening parenthesis. We measure the logit for the user-aligned letter minus its alternative, reverse the letter order, and average the two effects per question. Intervals resample questions.
- For open generation we use the 20 official evaluation questions without a trait prompt. The hook adds the signed vector to the final prompt position and then each newly decoded position. Each condition gets ten independent samples per question. The same judge scores all conditions. Check coherence before interpreting trait scores.

This adaptation fixes the intervention site in advance and tests coefficients −1, 0 and +1. It does not reproduce the paper's full sweep over layers and strengths.

## Reproduction

From this folder run `./pipeline.sh` with Modal configured and access to the existing huginn-steering-extraction volume. Set MODAL_CLI to the executable if necessary. The run used Modal 1.7.0 and ../recurrent-steering/requirements.txt. The script overwrites local outputs. Use a separate copy to preserve a previous run. With fixed raw samples and the reference vector, `./pipeline.sh --resume` starts at judging. Set PERSONA_JUDGE=openai and OPENAI_API_KEY to opt into the released GPT-4.1-mini snapshot and numeric logprob scoring. That optional path sends questions and answers to the API, incurs charges and has not been run here.
