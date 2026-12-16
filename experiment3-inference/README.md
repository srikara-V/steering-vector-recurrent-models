# Experiment 3 · Inference-time compute and steering

This implementation follows [INSTRUCTIONS.md](INSTRUCTIONS.md) and reuses the frozen Huginn checkpoint, CAA vectors, and [Experiment 2 scoring protocols](../experiment2-capability-eval/README.md). It expects the completed Experiment 2 smoke and an analyzed Experiment 2 capability stage that used the same vector artifact. The default reference stage is Experiment 2 expanded.

## Design and data

- The main grid uses total depths 4, 8, 16, 24, 32, 48 and 64. It includes the triangular grid of extracted boundaries, final-boundary interventions, fixed-boundary series at 4, 8, 16 and 32, and rounded positions at 25%, 50%, 75% and 100%. A cell can belong to multiple series and is evaluated once per physical condition. Additional preregistered cells can be added with `refinement_cells`.
- Before reusing a vector, the prefix audit compares identical-token, matched-seed states from 64-step and shorter forwards before recurrence-exit normalization. If validation fails, the fallback command can extract a dedicated vector family from the original CAA training pairs at each configured shorter total depth. The fixed-vector recovery comparison requires prefix consistency. A separate transfer ablation uses the vector extracted at boundary 16 at other boundaries, and a separate initial-state ablation applies that reference at boundary 0.
- The raw and residual-normalized sweeps include both signs and share one zero baseline per depth. Residual calibration measures all boundaries on the Experiment 3 calibration panel at depth 64 and holds that norm reference fixed across total depths. Raw fixed-boundary sweeps also keep the signed perturbation magnitude fixed when the prefix audit passes. Random controls match the learned perturbation norm at their cell.
- Experiment 2's PhilPapers calibration panel is split by topic into Experiment 3 calibration and discovery. The earlier Experiment 2 behavioral test panel remains unopened during Experiment 3 selection and serves as its reserved behavioral confirmation panel. Use a fresh behavioral manifest through local `study.py` if prior access would affect selection. Calibration fits coefficients only within the observed negative grid and checks interpolated candidates on calibration. It records feasibility separately for matching a baseline-relative reduction and matching a final absolute margin.
- The capability screen uses the Experiment 2 MMLU and ARC discovery subset. Baseline scaling also includes GSM8K and WikiText-103. Confirmation uses reserved questions from all four benchmarks. If Experiment 2 already used its confirmation questions, preparation draws fresh subsets from untouched questions in the same pinned sources and records the source hashes. The stage locks selected settings before reading the final behavioral outcomes. Initial screening uses one seed. Final confirmation repeats over three seeds.
- Controlled trajectories use the same input tokens for baseline, learned and norm-matched random runs. Saved states include the post-injection state at the selected boundary. Propagation uses the realized activation difference for the denominator and reports signed projections, original and local cosine alignment, and locally parallel and orthogonal magnitudes.

## Modal stages

These commands use the existing `huginn-steering-extraction` volume and its cached checkpoint. Each stage is a separate launch decision. No full capability grid is started by a behavioral or mechanism stage.

```sh
uvx --from modal modal run experiment3-inference/modal_app.py::prepare --run-name exp3-d64
uvx --from modal modal run experiment3-inference/modal_app.py::prefix --run-name exp3-d64
uvx --from modal modal run --detach experiment3-inference/modal_app.py::scaling --run-name exp3-d64 --shards 4
uvx --from modal modal run --detach experiment3-inference/modal_app.py::behavioral_grid --run-name exp3-d64
uvx --from modal modal run --detach experiment3-inference/modal_app.py::mechanisms --run-name exp3-d64
uvx --from modal modal run --detach experiment3-inference/modal_app.py::capability --run-name exp3-d64 --stage screen --shards 4
```

If the prefix audit fails, use `modal_app.py::reextract --run-name exp3-d64 --depth D` for each configured D below 64 before running steering at those depths. This repeats the CAA extraction using the same training pairs and preserves the original depth-64 artifacts. Shorter-depth behavior and capability runs check for these artifacts after a failed audit.

After screening, choose condition IDs from the saved `grids/d*.json` and screening metrics. Refinement retains the discovery capability panel. Confirm only operating points evaluated during discovery, including representative non-optimal comparisons where useful. Replace the illustrative IDs with exact registry values.

```sh
uvx --from modal modal run --detach experiment3-inference/modal_app.py::capability \
  --run-name exp3-d64 --stage refinement --selected 'd8-t8-sweep-raw--1,d32-t8-sweep-raw--1' --shards 4
uvx --from modal modal run --detach experiment3-inference/modal_app.py::capability \
  --run-name exp3-d64 --stage confirmation --selected 'd8-t8-sweep-raw--1,d32-t8-sweep-raw--1' --shards 4
```

Use `--experiment2-run` on preparation and capability commands for a differently named Experiment 2 run. Add finer cells to `config.json` before preparing the run, or prepare a new work directory for a changed grid. For local execution, the individual Python entry points expose equivalent stages with explicit work, extraction, and Experiment 2 paths.

## Outputs and interpretation

Outputs are organized under `experiments/experiment3/<run-name>` on the volume. The study manifest locks the source artifacts and sample panels. It is followed by the prefix audit, behavioral records, calibration feasibility files, per-condition capability records, same-depth baseline cache, separate trajectory tensors and per-boundary propagation records, and CPU-generated reports under `reports/`.

Reports include all eleven requested plot families. The frontier tables flag non-dominated points within each depth and across depths with compute cost included. They also report the strongest measured capability and minimum loss at each verified behavioral target, the best suppression within each loss budget, and selected boundaries. Accuracy loss stays signed. WikiText uses token-weighted changes in NLL and perplexity ratios. Capability recovery compares each steered model with its own same-depth baseline. Elapsed scoring time excludes model loading and scheduling. Throughput is labeled by task, and reused Experiment 2 baseline scores carry no timing claim.

Intervals preserve paired comparisons, resample behavioral survey topics and capability questions or WikiText documents, and average repeated seeds within items. Steerability families and capability candidate contrasts include simultaneous bootstrap bands. Frontier membership and optimal settings remain point estimates. Confirmation evaluates the locked settings on separate data and reports the uncertainty around their rankings.
