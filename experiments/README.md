# Reproducing the experiments

Every number in the paper comes from a run in `results/<run-name>/`. GPU runs go through [Modal](https://modal.com) (`modal_app.py`). The analysis runs locally on CPU, and `analyze.sh` re-runs all of it.

Run all commands from the repository root.

## Files

| Role | Files |
|---|---|
| Data (frozen) | `prepare_data.py` → `data/` (refusal prompts, WikiText-103 passages, ARC-Challenge); `prepare_sentiment.py` → `data/sentiment/` (SST-5); ΔB word sets in `word_sets/` |
| GPU jobs | `modal_app.py` (entry points); `pilot.py` (vector extraction and pilot sweep), `grid.py` (every steering grid; its `CONFIGS` hold the frozen settings), `embed.py` (e-space vector), `arc.py`, `sentiment_check.py`; shared helpers in `common.py` |
| Analysis | `pilot_report.py`, `grid_report.py` (stage-1 calibration and gate), `grid_analysis.py` (S, intervals, figures), `window_analysis.py`, `embed_analysis.py`, `paper_figures.py`; palette, word sets and the ΔB score in `report_common.py` |
| Results | `results/<run-name>/`: configs, reports and figures are tracked in git. Raw per-part outputs (`*.npz`, `part-*.json`, `stage*-*.json`, `vectors.safetensors`, …) are not; they stay on the Modal volume |

The scripts are flat modules that import each other by name (Modal mounts them side by side). Each script's docstring describes what it computes.

## Two ways to reproduce

**From the saved raw outputs (CPU, about 2 minutes).** If you can read the Modal volume `huginn-alignment-tax`, fetch every run and re-run the analysis:

```sh
for run in pilot-v1 sentiment-pilot-v1 grid-v1 window-v1 arc-v1 sentiment-check-v1 grid-refusal-v1 embed-pilot-v1 embed-v1; do
  modal volume get huginn-alignment-tax results/$run experiments/results/
done
experiments/analyze.sh
```

`analyze.sh` overwrites the tracked reports and figures. `git diff experiments/results` should then show no changes.

**From scratch (GPU).** Run the steps below in order. Each GPU step writes to `results/<run-name>/` on the volume. Fetch it with `modal volume get huginn-alignment-tax results/<run-name> experiments/results/`, then run its analysis. Later steps read the earlier runs' outputs from the volume: the grids read the pilots' vectors (checked by sha256), and the follow-ups read `grid-v1`'s calibration. The times are measured L4-hours, summed over parallel parts. The workspace ran 10 GPUs at once, so wall-clock times were much shorter.

## Pipeline

| # | Run | GPU command (`modal run experiments/modal_app.py::…`) | L4-hours | Analysis | Used for |
|---|---|---|---|---|---|
| 0 | data | — (`python experiments/prepare_data.py`, `python experiments/prepare_sentiment.py`) | — | the rebuilt files match the sha256 in `data/*/manifest.json` (`script_sha256` differs: the docstrings changed in the cleanup) | all |
| 1 | `pilot-v1` | `run_pilot --run-name pilot-v1 --behavior refusal` | 0.4 | — | refusal vectors for step 7; the failed refusal pilot |
| 2 | `sentiment-pilot-v1` | `run_pilot --run-name sentiment-pilot-v1 --behavior sentiment` | 0.5 | `pilot_report.py results/sentiment-pilot-v1` | sentiment vectors for every later run; word sets |
| 3 | `grid-v1` | `run_grid --run-name grid-v1 --stage 1`, then `--stage 2` | 3.4 | `grid_report.py results/grid-v1 --pilot results/sentiment-pilot-v1`; `grid_analysis.py results/grid-v1` (and `--gain`) | main results: calibration, one-shot, persistent |
| 4 | `window-v1` | `run_grid --run-name window-v1 --stage 2 --config window` | 2.2 | `window_analysis.py results/window-v1 --calibration results/grid-v1` | "omit last" (persistent without the final addition) |
| 5 | `arc-v1` | `run_arc --run-name arc-v1` | 0.4 | `arc.py results/arc-v1 --grid results/grid-v1` | ARC-Challenge check |
| 6 | `sentiment-check-v1` | `run_sentiment_check --run-name sentiment-check-v1` | 4.6 | `sentiment_check.py results/sentiment-check-v1 --grid results/grid-v1` | does ΔB track generated sentiment |
| 7 | `grid-refusal-v1` | `run_grid --run-name grid-refusal-v1 --stage 1 --config refusal`, then `--stage 2` | 3.5 | `grid_report.py results/grid-refusal-v1 --pilot results/pilot-v1`; `grid_analysis.py results/grid-refusal-v1` (and `--gain`) | refusal-propensity follow-up |
| 8 | `embed-pilot-v1` | `run_embed --run-name embed-pilot-v1 --config embed-pilot --extract` | 0.2 | `embed_analysis.py pilot results/embed-pilot-v1 --calibration results/grid-v1` | e-space vector; α range for step 9 |
| 9 | `embed-v1` | `run_embed --run-name embed-v1 --config embed` | 1.6 | `embed_analysis.py main results/embed-v1 --calibration results/grid-v1` | steering the prelude output e |
| 10 | paper figures | — | — | `paper_figures.py` | `results/paper/fig_scaling`, `fig_selectivity` |

In the analysis column, script and run paths are relative to `experiments/`. Run them as, for example, `python experiments/grid_analysis.py experiments/results/grid-v1`.

The 4.6 hours of step 6 are greedy generation at batch 1. Steps 1–6 reproduce the main text and the appendices, except the refusal-validation numbers that motivate the switch to sentiment. That code (`validate.py`) was moved out of the repository with the other dropped experiments. Steps 7–9 are the follow-ups.

## Where each result comes from

| Paper element | Source |
|---|---|
| Final-only scaling figure | `results/paper/fig_scaling` ← `grid-v1/report-stage1.json` (r = 32) |
| Selectivity figure | `results/paper/fig_selectivity` ← `grid-v1/report-stage2.json` (`h1_one_shot`, `h2_persistent`) and `window-v1/report.json` (`open_persistent`) |
| Table of runs at α = 0.2 | `grid-v1/report-stage2.json` (`points`) and `window-v1/report.json` (`open_persistent.per_r.*.per_alpha`) |
| Persistent S by depth and α | `grid-v1/report-stage2.json` (`points`, `h2_persistent`) and `window-v1/report.json` |
| Full calibration, noise floors, selection rule | `grid-v1/report-stage1.json`, `fig_stage1.png` |
| Forgetting curves, random controls | `grid-v1/report-stage2.json` (`forgetting`), `fig_forgetting.png` |
| ARC-Challenge table | `arc-v1/report.json` |
| Generated-text check | `sentiment-check-v1/report.json` |
| Refusal propensity | `grid-refusal-v1/report-stage1.json`, `report-stage2.json`, `report-stage2-gain.json` |
| Steering the prelude output | `embed-pilot-v1/report-pilot.json`, `embed-v1/report.json`, `fig_embed.png` |

## Settings and conventions

- **Seeds and batches.** Huginn draws a random starting state. Every run seeds it per batch from fixed keys (`common.seed_for`), with the pilot's batch sizes, so splitting a run into parts changes no number. The unsteered r = 32 runs of each grid reproduce its pilot's exactly, and `grid_report.py --pilot` checks this. The follow-up runs (window, embed) contain three reference runs that must equal `grid-v1` stage 1 exactly, and the analysis checks this too.
- **α.** α is the added length as a fraction of the recurrent-state norm (76.37, constant over iterations because each iteration ends in an RMSNorm). A persistent run adds α at every boundary.
- **Word sets.** `word_sets/sentiment.json` and `word_sets/refusal.json` were frozen from the pilots' first-token tables (`pilot_report.py --suggest`) before the main runs. The analysis scripts pick the set from the run's recorded behavior; `--token-sets` overrides it.
- **Selection rule.** At each depth the reference ΔB must rise with α (α ≤ 1.2), stay above the noise floor at every α, and beat the random direction (α ≤ 0.54). A depth that fails gets an S, flagged, but that S enters no decision. For sentiment, r = 4 fails; for refusal, r = 4, 8 and 16 fail.
- **Two pilot reports predate later decisions.** `pilot-v1/report.json` used a refusal set that also contained "While" (id 6100), which was later dropped. `sentiment-pilot-v1/report.json` is regenerated with the current noise-floor rule (the larger of the mean unsteered difference and two standard errors of it). The pilot's floor was originally the bare mean. Neither change affects the vectors or any later run.
