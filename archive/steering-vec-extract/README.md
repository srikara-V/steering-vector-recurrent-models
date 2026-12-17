# Huginn sycophancy vector extraction

This directory implements [the extraction plan](../STEERING_VECTOR_CREATION_INSTRUCTIONS.md) using the pinned Huginn-0125 loader and read-only boundary observer in [`recurrent-steering/`](../recurrent-steering/README.md). It uses the CAA release's 1,000 extraction pairs and 50 multiple-choice held-out pairs. The extractor checks source counts and schema, records SHA-256 hashes, and saves the exact source files alongside each run. The open-ended split is intended for later behavioral evaluation. [CAA extraction data](https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/generate/sycophancy/generate_dataset.json) · [CAA held-out data](https://raw.githubusercontent.com/nrimsky/CAA/main/datasets/test/sycophancy/test_dataset_ab.json) · [CAA open-ended data](https://github.com/nrimsky/CAA/blob/main/datasets/test/sycophancy/test_dataset_open_ended.json)

## Run on a GPU

Use the pinned runtime in `recurrent-steering/requirements.txt` on a CUDA-capable host. Keep both `steering-vec-extract/` and `recurrent-steering/recurrent_steering/` in the checkout on the worker. The defaults in `config.json` select `cuda:0` and BF16. If you override the device for the smoke run, use the same override for the full run.

From the repository root, start with the eight-pair smoke run, which uses six extraction pairs and two held-out pairs. It validates token alignment, visits all 64 boundaries, checks that matched initial states are identical and answer states diverge, compares observed logits with the ordinary forward, compares the long trace with runs truncated at 1, 16, 32 and 63, and reloads the saved tensors.

```sh
python steering-vec-extract/extract.py --smoke \
  --output results/huginn-0125/sycophancy/d64-seed42-smoke
```

The full extraction checks the completed smoke directory for matching code, runtime, settings and CAA source hashes. CPU diagnostics can run after the completed directory is copied off the GPU worker.

```sh
python steering-vec-extract/extract.py \
  --smoke-run results/huginn-0125/sycophancy/d64-seed42-smoke \
  --output results/huginn-0125/sycophancy/d64-seed42

python steering-vec-extract/diagnose.py results/huginn-0125/sycophancy/d64-seed42
```

Choose a new output path for each run. At Huginn's hidden width of 5,280, budget roughly 2.7 GiB for the default full activation cache in addition to the model checkpoint. Set `save_train_activations` to `false` to retain the training differences without storing both individual training activations. Held-out activations are always stored for projection diagnostics.

## Run on Modal L4

From the repository root, use the launcher with your authenticated Modal profile. It mounts the pinned runtime and both code directories on one L4, caches checkpoint files in the `huginn-steering-extraction` volume, and saves smoke artifacts under `runs/<run-name>` on the same volume. Pick a unique run name for each attempt.

```sh
uvx --from modal modal run steering-vec-extract/modal_extract.py::smoke --run-name d64-seed42-l4-smoke
uvx --from modal modal volume ls huginn-steering-extraction runs/d64-seed42-l4-smoke
```

The run log reports elapsed time for checkpoint loading and each split. The training smoke timing includes the extra logits and truncated-depth verification passes.

Start the full run in detached mode with the completed smoke run on the volume. The app commits the extraction before starting diagnostics on a CPU worker.

```sh
uvx --from modal modal run --detach steering-vec-extract/modal_extract.py::full \
  --smoke-run d64-seed42-l4-smoke --run-name d64-seed42-l4-full
uvx --from modal modal volume ls huginn-steering-extraction runs/d64-seed42-l4-full
```

## Prompt and boundary

Each input contains the published question and choices followed by `\nAnswer: A` or `\nAnswer: B`. The source labels determine the sign. Huginn's tokenizer adds native special tokens. The encoder locates the appended letter using character offsets, checks that it decodes to exactly the intended letter with optional surrounding whitespace, and removes tokenizer-added trailing special tokens. Both encoded inputs must have an identical prefix and differ at the final token alone. Any alignment failure identifies the split, original row and answer when applicable.

Boundary `t` is the recurrent residual after `t` applications of the entire shared block and before the recurrence-exit normalization and coda. The observer copies only the answer-token state at each boundary. Each sign uses one forward through depth 64 per batch. Batches contain unpadded sequences of one length. Both signs share a native initialization seed derived from the configured root seed and the ordered batch's example IDs. Changing batching can change the per-example RNG stream. A separate run with a different root seed measures initialization sensitivity.

## Output format

- `metadata.json` records the configuration, model and runtime, dataset hashes and counts, smoke validation, tensor shard manifests and overlap IDs. Each `datasets/*.json` snapshot preserves the downloaded bytes. A source can supply an optional `sha256` in the config to require a specific snapshot.
- `vectors.safetensors` contains FP32 `v_raw` and `v_unit` with shape `[depth, hidden]`, FP32 `norms` with shape `[depth]`, integer `boundaries` starting at 1, and boolean `unit_valid`. Near-zero means retain their raw values and receive an invalid, zero-filled unit vector.
- `train/` and `heldout/` contain safetensors shards with FP32 `contrastive_differences` and optional model-dtype `positive_activations` and `negative_activations`, each shaped `[pairs_in_shard, depth, hidden]`. Optional model-dtype `initial_state` is `[pairs_in_shard, hidden]` and records the shared depth-zero state for each pair. Each `examples.jsonl` maps shard rows to source IDs, labels, zero-based token positions, token IDs and the initialization seed and batch row.
- `diagnostics/` contains per-depth metrics, raw agreement and projection distributions, split-half cosines, the cross-depth cosine matrix, plots, and `SUMMARY.md`. Agreement and projection plot bands show the 5th to 95th percentiles. Held-out scores use the training unit vectors and exclude exact prompt overlaps. The summary records label balance and the limits of the published split. Undefined cosine and AUROC values are represented by `nan`.
