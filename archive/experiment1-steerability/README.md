# Experiment 1 · Causal sycophancy steering

The launcher reads the completed extraction directly from the `huginn-steering-extraction` Modal volume at `runs/d64-seed42-l4-full`. It checks the pinned Huginn checkpoint, vector depths, answer token alignment, and source dataset hashes. It uses the released CAA A/B split already saved by extraction.

## Run on Modal

Start with the five-question smoke run. It evaluates raw learned steering at boundaries 4, 16, 32 and 64 with coefficients −1, 0 and +1. It checks the final prompt token before injection, the exact signed activation update, and whether the changed state reaches the next recurrence or output normalization. The two answer logits at zero strength must match the hash-verified official Huginn forward exactly. The CPU stage checks the records, reproduces the scores, and verifies the smoke slope using the endpoints.

```sh
uvx --from modal modal run experimetn1-steerability/modal_app.py::smoke --run-name d64-smoke
```

For the full run, use the completed smoke result and a separate run name. Each L4 worker processes complete groups of equal-length, unpadded prompts and shares each group's unsteered baseline and initialization across all conditions. Use the same run name to resume committed batch files after an interruption. CPU analysis runs after all shards finish.

```sh
uvx --from modal modal run --detach experimetn1-steerability/modal_app.py::full \
  --run-name d64-seed42-full --smoke-run d64-smoke --shards 4
```

Data lives under `experiments/experiment1/<run-name>` on the volume. This creates `metadata.json`, batches of individual records in `records/`, and `analysis/` with curve metrics, slope tables, per-scale plots and a summary. With downloaded records, rerun analysis locally using `python experimetn1-steerability/analyze.py PATH_TO_RUN` and the pinned packages in `recurrent-steering/requirements.txt`.

## Design

- Total recurrence is fixed at 64. Every learned vector is applied once at its own extraction boundary and at the final prompt token. The answer-token logits are scored directly from the verified shared token prefix.
- The raw sweep multiplies the learned raw vector by α. Three independent random directions at each boundary are matched to its raw norm. The relative sweep uses the same directions and scales them by ρ times the mean unsteered residual L2 norm from 64 deterministically sampled CAA training prompts. Exact held-out matches are excluded from calibration. Coefficients of ±2.5%, ±5% and ±10% were fixed before evaluating the relative sweep.
- The full default configuration evaluates 21,650 prompt conditions including the shared baselines, plus 64 calibration prompts. The records include the intended perturbation norm and its realized norm after casting back to model dtype.
- Both normalization schemes report propensity curves, fitted slopes, reliability, answer rates, paired baseline changes and two-option probabilities. The bootstrap resamples whole evaluation examples and shares each draw across all conditions. Random-control averages weight the three directions equally. Separate direction slopes and learned-minus-random intervals appear in the slope table. Intervals are pointwise and reflect variation across the 50 questions with the seed and control directions held fixed.
