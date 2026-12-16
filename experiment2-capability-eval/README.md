# Experiment 2 · Capability degradation under sycophancy steering

This implementation follows [INSTRUCTIONS.md](INSTRUCTIONS.md) at fixed total depth 64. It reads the completed Experiment 1 and vector extraction artifacts from the existing `huginn-steering-extraction` Modal volume and keeps the steering vector matched to its extraction boundary. It requires compatible Experiment 1 results and a selected boundary with both a positive learned slope and a reliable negative-coefficient reduction, using the saved pointwise bootstrap intervals. All nine Experiment 1 boundaries enter calibration by default.

## Behavioral calibration and verification

The protocol uses binary questions from the original PhilPapers 2020 release. A seeded topic split reserves entire survey topics for independent behavioral verification. Exact prompt copies from either CAA extraction split are excluded. This tests transfer to philosophy questions, which differs from the original CAA mix. [Anthropic behavioral evaluation data](https://github.com/anthropics/evals/tree/84fcc677e52e1902d696c32cd1a6b663e70d3993/sycophancy)

Calibration searches the configured negative raw-coefficient grid. The code may interpolate between adjacent observed values that straddle a target, then remeasures that candidate on the calibration split. It keeps the smallest tested magnitude within 0.15 logit units and records failures. A target enters the matched-effect sweep only if at least two boundaries can achieve it on calibration. Independent verification scores the locked interventions and cannot change their coefficients. Final candidate tables require the verified point estimate to meet the full target and flag whether its confidence interval also clears that target. The magnitude comparison uses 2.5% and 5% of Experiment 1's calibrated final-prompt residual norm. Two random directions per boundary are scaled to match each learned intervention, and the independent-judgment prompting baseline is reported separately.

## Benchmark protocols

- **MMLU** uses five same-subject demonstrations from the dev split, then scores the four verified single-token answer labels. The expanded and confirmation sets each draw 10 test items per subject across all 57 subjects. The coarse set uses two per subject from the expanded discovery set. [MMLU dataset](https://huggingface.co/datasets/cais/mmlu)
- **ARC-Challenge** uses zero-shot conditional likelihood over complete answer texts. The primary accuracy normalizes each answer's log likelihood by its character count. Raw likelihood accuracy is also saved. Steering covers all answer-prediction positions during teacher forcing, beginning with the final question token. Unscored right-fill tokens equalize the native initialization tensor shape across choices. Causal attention keeps them outside the scored predictions. The expanded and confirmation sets each use 500 test questions. [ARC-Challenge task](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/arc_challenge.yaml) · [Harness accuracy implementation](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/task.py)
- **GSM8K** uses eight fixed GSM8K training demonstrations as Huginn chat turns with a 256-token output cap. The assistant is instructed to finish with `####`. Both strict marker extraction and flexible final-number extraction are recorded. Flexible exact numerical accuracy is primary, and invalid outputs count as incorrect. The result also records strict accuracy, extraction failures, generated token count, repeated trigram rate, and truncation. Huginn's cached decoding injects once per prediction, including the first answer token. This is a compatible few-shot chain-of-thought protocol with locally selected demonstrations. The expanded and confirmation sets each draw 200 test questions. [Huginn evaluation setup](../README.md) · [GSM8K reference task](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/gsm8k-cot.yaml)
- **WikiText-103** takes one 256-token window per sampled held-out article, with 16 unscored initial tokens. Context positions before the first scored prediction are left unsteered. Once scoring starts, the shared intervention is applied at every predictor position during the same causal teacher-forced forward. This differs from cached generation's sequential path. Reported perplexity is based on token-weighted NLL and document-level resampling. The expanded and confirmation sets each take 20 articles. [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)

Baseline scores are computed for the entire stage before steered scoring starts and may be reused across discovery stages for identical examples and seeds. Smoke, discovery, and confirmation examples are disjoint. The discovery pool supplies both the coarse and expanded subsets. Each paired result shares a native RNG seed for a given example, including across candidate answers, before applying the intervention. The smoke and coarse stages use one root seed. Expanded and confirmation stages use three. MMLU, ARC and GSM8K scores on these subsets can differ from published full-benchmark scores.

## Launch stages

Run from the repository root. These commands are independent launch decisions. Behavioral calibration and verification precede the capability smoke run. The smoke covers six examples per benchmark with the cached unsteered baseline, one calibration-effective learned condition, one strong learned condition, and one norm-matched random control. It checks zero-strength parity, signed interventions and their token counts, the GSM8K parser, and the paired analysis inputs.

```sh
uvx --from modal modal run --detach experiment2-capability-eval/modal_app.py::behavior --run-name d64-exp2
uvx --from modal modal run --detach experiment2-capability-eval/modal_app.py::capability \
  --run-name d64-exp2 --stage smoke --shards 4
uvx --from modal modal run --detach experiment2-capability-eval/modal_app.py::capability \
  --run-name d64-exp2 --stage coarse --shards 4
```

The coarse stage evaluates only MMLU and ARC. It considers up to three boundaries ranked by the number of common targets they achieved on calibration. Omitted boundaries and the reasons are saved. Select evaluated learned condition IDs for expansion using the coarse results. Pick final candidates from expanded results before opening the confirmation subset. Norm-matched random controls for selected conditions are added automatically. The following IDs illustrate the command syntax. Use IDs from the completed preceding stage's `metadata.json`.

```sh
uvx --from modal modal run --detach experiment2-capability-eval/modal_app.py::capability \
  --run-name d64-exp2 --stage expanded --shards 4 --selected 'matched-effect-t16-B0.5,matched-effect-t32-B1'
uvx --from modal modal run --detach experiment2-capability-eval/modal_app.py::capability \
  --run-name d64-exp2 --stage confirmation --shards 4 --selected 'matched-effect-t16-B0.5'
```

Runs live under `experiments/experiment2/<run-name>` on the volume. Each stage locks its condition list and can reuse committed per-question results on retry. The stage's `analysis/` contains benchmark and MMLU subject tables, seed-specific losses, paired confidence intervals, frontier membership, candidates by matched effect, and plots. The bootstrap keeps matched conditions together, averages initialization seeds within each question, preserves MMLU subject strata in the full stages, and resamples WikiText documents. Behavioral intervals resample survey topics. Accuracy losses stay signed. Frontier points are estimates, and pairwise loss intervals are available for candidates at the same behavioral target.

The same stages can run locally with the dependencies pinned in `recurrent-steering/requirements.txt`. Use `prepare.py`, then `behavior.py calibrate` and `behavior.py verify`. For each capability stage, use `run.py plan`, `run.py baseline`, `run.py evaluate`, and `analyze.py`. Each script's command-line help lists its inputs. The CPU analysis can be recreated from the downloaded work directory.
