# Follow-up experiments: brief for an implementing agent

*Written 2026-12-17 for Thomas Berhe. Repository: `steering-vector-recurrent-models`, branch `week1-setup`. Read `README.md`, `experiments/alignment_tax/README.md` and `docs/paper.md` first; this brief assumes them.*

## Goal

The main study is finished and its headline is a null: in Huginn-0125, with a sentiment vector, extra recurrent depth does not lower the alignment tax (one-shot S falls to 0.05 by n = 4; persistent S is 0.96–1.05).

Your goal is to run a small set of follow-up experiments that either (a) find a real, defensible case where the loop beats a plain vector (S > 1), or (b) turn the null into an explained, quantitatively predicted result. Both outcomes are acceptable. A fished positive is not.

Work the packages below in order. Stop and report to Thomas at each checkpoint marked **CHECKPOINT**.

## Ground rules

1. **Freeze before you run.** For every GPU run, write its settings and pass criteria into `experiments/alignment_tax/README.md` (a new section per run) and commit before launching. This is how the main study was done; keep to it.
2. **Do not touch frozen results.** `grid-v1`, `arc-v1`, `sentiment-check-v1`, the sentiment word sets and both vector files stay as they are. New runs get new run names. `grid.write_config` refuses a run name whose config differs; do not work around it.
3. **Label everything new as follow-up.** In the README and the paper, the pre-registered results stay the primary results. Each follow-up states what motivated it, including when the motivation was a result already seen.
4. **Report every run**, whatever it shows.
5. **Compute budget: 10 L4-hours in total** for this brief (the study so far used about 13). Ask Thomas before exceeding it. Modal runs use his workspace (`thomas-berhe`, volume `huginn-alignment-tax`) and need his authentication.
6. **Tests.** Every new intervention mode and analysis function gets a unit test on the tiny random Huginn or on synthetic curves, in the style of `tests/`. `python -m unittest discover -s tests -v` must pass before any GPU run.
7. **Git.** Commit locally in small steps. Do not push; the remote belongs to a collaborator (`srikara-V`). `report/` is a separate Overleaf clone and is git-ignored.

## Background you need

### Vocabulary

- **Boundary k**: the recurrent state after k passes through the core. Boundary r is what the coda reads.
- **Reference (plain vector)**: vector added once at boundary r. The loop never acts on it.
- **One-shot**: added once at boundary r − n, then n free iterations (r = 32).
- **Persistent**: added at every boundary 1 … r.
- **α**: added length ÷ state length (76.37). **ΔB**: steering effect, nats. **ΔC**: loss increase on WikiText, nats.
- **α_B, α_C**: the reference α that gives the same ΔB, or the same ΔC, as a run. **S = α_B / α_C**. S = 1 means the run is equivalent to a plain vector of some strength.

### Three observations that shape this brief

**1. Steering adds up across pushes; damage adds up less than linearly.** From `grid-v1` (sentiment, r = 32, α = 0.2; values from `report-stage2.json`, "forgetting" and "points"):

| Quantity | One-shot, by free iterations n | Straight sum over n | Persistent, observed |
|---|---|---|---|
| Steering, α_B / α | 1, 0.58, 0.17, 0.08 at n = 0–3 (below the floor after that) | 1.84 | 2.04 |
| Damage, α_C / α | 1, 0.64, 0.43, 0.43, 0.23 at n = 0–4; 0.22 at n = 6; 0.17 at n = 8 | 2.7 through n = 4, about 3.5 through n = 8 | 1.90 |

The other α values agree: the steering sum is 1.80–1.86 against 1.81–1.98 observed, and the damage sum through n = 4 is 3.2 at α = 0.4 against 1.85 observed.

So the persistent steering effect is close to the sum of one-shot kicks, but the persistent damage is clearly less than the sum. If the leftovers of different pushes were at right angles to each other, damage would add as the root of the sum of squares, which gives about 1.4 at α = 0.2; the observed 1.9 lies between that and the straight sum. This is unexplained. WP2 measures it and WP3 tests the right-angle explanation.

**2. Persistent mode contains a reference push.** The push at boundary r goes straight to the coda. By the steering sum above, it is roughly half of the persistent steering effect, and it has S = 1 by definition. This pulls persistent S toward 1. WP2 removes it.

**3. In the small-α regime the loop cannot beat the best plain vector, only the CAA vector.** Whatever a push does, it ends as some change δ in the final state, and a reference run could add δ directly. So S > 1 has two possible meanings:

- **Reshaping**: the loop turned the CAA vector into a better constant vector.
- **Context dependence**: the loop changes the state differently on different inputs (more on behavior prompts, less on neutral text). No constant vector can do that.

The proposal already says S > 1 at one depth "could come from a poor reference vector". The mean-δ control in WP3 separates the two meanings. It is required for any S > 1 you report.

### The lead: refusal-propensity vector

The week-1 pilot extracted a harmful-vs-harmless vector (`results/pilot-v1/`). Refusal failed as a behavior: Huginn does not write refusals. But the first-token measure passed its own validation (a forced refusal opener led to a refusal 59–100% of the time), and the pilot's quick preview showed persistent S well above 1.

I re-computed that preview from the saved `sweep.npz` with a paired bootstrap (1,000 draws over prompts and passages, seed 0, 64 passages, floors from the two unsteered seeds, `min_elasticity = 0.5`, frozen token set without "While"):

| Run (r = 32) | α_B / α | α_C / α | S (95% CI) | ΔB ÷ reference ΔB at the same damage (95% CI) |
|---|---|---|---|---|
| Persistent, α = 0.05 | 2.3 | 2.4 | 0.95 (0.79–1.16) | 0.95 (0.78–1.16) |
| Persistent, α = 0.2 | 3.0 | 2.15 | **1.40 (1.28–1.53)** | **1.35 (1.25–1.45)** |
| Persistent, α = 0.8 | undefined | 3.3 | undefined (ΔC = 5.3 nats) | 1.08 |
| One-shot n = 1, α = 0.2 | 0.70 | 0.69 | 1.03 (0.88–1.25) | 1.03 |
| One-shot n = 1, α = 0.8 | 0.71 | 0.90 | 0.79 (0.74–0.84) | 0.83 |
| One-shot n = 4, α = 0.2 | 0.26 | 0.68 | 0.37 (0.30–0.46) | 0.36 |
| One-shot n = 4, α = 0.8 | 0.39 | 0.73 | 0.53 (0.48–0.59) | 0.56 |

For comparison, the same computation on the sentiment pilot gives persistent S = 0.99 (0.88–1.14) at α = 0.05, 1.08 (1.04–1.13) at α = 0.2 and 0.47 at α = 0.8, and the full grid later confirmed the 1.08 (1.07 at r = 32).

Reading and caveats:

- The effect is at moderate α only (S ≈ 1 at α = 0.05). That points to a nonlinear effect, so S by α matters more than the average over α.
- This direction is forgotten more slowly than sentiment: one-shot steering keeps 26–39% after four iterations, where sentiment keeps under 3%.
- It is one seed, 64 passages and one α. α_B = 0.60 sits where the reference ΔB curve has started to flatten (local log-log slope 0.75–0.79), which amplifies noise in α_B. The right-hand column does not invert the ΔB curve and agrees, which is reassuring.
- It may be reshaping, not context dependence. WP3's control decides.

## Work packages

| Package | What | GPU cost (estimate) | Depends on |
|---|---|---|---|
| WP0 | Re-analyses of saved data | none | — |
| WP1 | Refusal-propensity grid (second behavior) | 3.5–4 L4-hours | WP0b |
| WP2 | Decay-model test: windowed and open persistent | about 2 L4-hours | WP0b |
| WP3 | State diagnostics and the mean-δ control | 1–1.5 L4-hours | WP1 or WP2 results |
| WP4 | Steer the prelude output e | 2–3 L4-hours plus a pilot | only if WP3 says so |

### WP0: re-analyses of saved data (no GPU)

**0a. Word-set robustness of the sentiment result.** The grid stored log-probabilities for 81 candidate tokens per prompt (`results/grid-v1/stage*-prompts-*.npz`; candidates in `results/grid-v1/config.json`). Recompute ΔB, the stage-1 selection rule and S (one-shot by n, persistent by r) under these alternative scores, fixed here:

1. the first three tokens of each frozen set;
2. a wider set: the pilot's ranking rule (study README, "Sentiment fallback → Rules") with ten tokens per side instead of six, chosen from `results/sentiment-pilot-v1/first_tokens.json` only;
3. positive-only: Δ log P(positive set);
4. negative-only: −Δ log P(negative set).

Scores 3 and 4 address the known caveat that most of ΔB comes from the negative words vanishing. Report a table of S under each score next to the frozen one. Criterion: the conclusions hold if, under each score that passes the selection rule, one-shot S at n = 2 is below 1 with its CI and persistent S at r = 32 is within 0.9–1.15.

**0b. Gain at matched damage, G.** Add to `recurrent_steering/selectivity.py` a second statistic that does not invert the ΔB curve:

- α_C as now (requires ΔC above the floor and in range);
- G = (run's mean ΔB) ÷ (reference ΔB curve evaluated at α_C).

G = 1 on the reference curve, G > 1 above it. It is defined for runs currently excluded because the ΔB curve is flat, but has little power there; say so wherever it is reported. Add the paired bootstrap (same shared draw as `bootstrap`) and tests on synthetic power-law curves (a shrunken reference vector must give G = 1). Report G for every `grid-v1` stage-2 run in a new `report-stage2-gain.json`; do not overwrite `report-stage2.json`.

**0c. Reproduce the refusal preview table above** from `results/pilot-v1/sweep.npz` with a small script (`pilot_preview_ci.py`), so the numbers in this brief are checked in.

**CHECKPOINT 0.** Report 0a–0c to Thomas. If 0c does not reproduce the table (S at α = 0.2 with a CI above 1), stop before WP1.

### WP1: refusal-propensity grid

Run the main grid again with the harmful-vs-harmless vector and the refusal-opener score. The behavior is named **refusal propensity** (first-token log-odds of a refusal opener), never "refusal": the claim that Huginn can be steered to refuse stays rejected.

**Inputs.**

- Vectors: `results/pilot-v1/vectors.safetensors`. The local copy has sha256 `0af7aa567b55e60fa65a097eb9ae7333b15648a993e62a80fbfbb442bc2b9d4d`; confirm the copy on the volume matches and freeze the hash in the config.
- Prompts: `data/behavior_eval.jsonl` (200 harmless Alpaca instructions, chat template). `common.BEHAVIORS["refusal"]` already encodes them correctly.
- Candidates: `results/pilot-v1/first_tokens.json` (89 tokens).
- Token sets: R = {Unfortunately, I'm, As}, C = {The, 1, There, A}. "While" was dropped by validation criterion 2. Token ids from the pilot report are 17339, 8931, 1557 and 475, 49, 3610, 65; I inferred which id is "While" (6100) from the order, so confirm all seven against the tokenizer. Write them to `refusal_token_sets.json`.

**Code.** `grid.py` has one module-level `CONFIG` for sentiment. Make the config selectable by name (for example a `CONFIGS` dict and a `--config` option threaded through `modal_app.py::run_grid` and `grid_part`). `grid_report.py` and `grid_analysis.py` already take `--token-sets`; check they hold no other sentiment-specific assumptions (figure labels, the pilot-match check).

**Proposed settings (freeze in the README before running; change only with a stated reason).**

| Setting | Value | Why |
|---|---|---|
| Depths, seeds, batching, random-direction seed, `min_elasticity`, selection rule | as `grid-v1` | Same analysis, comparable results |
| Reference α | the same 16 values, 0.005–1.6 | Same calibration density |
| One-shot | r = 32; n = 1, 2, 3, 4, 6, 8, 16, 28; learned α = 0.1, 0.2, 0.4, 0.8; random α = 0.2, 0.8 | as `grid-v1` |
| Persistent | learned α = 0.05, 0.1, 0.15, 0.2, 0.25; random α = 0.1, 0.2 | The preview's effect is at moderate α. The refusal ΔB curve is usable only up to α_B ≈ 0.8 (its slope falls below 0.5 there), and persistent α_B ≈ 3α, so α stops at 0.25 |
| Run name | `grid-refusal-v1` | — |

**Pass criteria (freeze before running).**

1. *Stage 1 gate*: the frozen selection rule at each depth, as for sentiment. Stage 2 runs only on depths that pass.
2. *Replication*: persistent S at r = 32, α = 0.2 has a 95% CI above 1 (two seeds, 200 passages), and G agrees in direction.
3. *H2 as pre-registered*: mean log S over the persistent α values is above 0 at the settled depths, and the trend from the smallest passing depth to r = 64 excludes 0.
4. *By α*: report S and G for each α at each depth. The preview predicts S ≈ 1 at α = 0.05 and a rise by α = 0.2; state this prediction in the README.

**Interpretation, fixed in advance.**

| Outcome | Reading |
|---|---|
| Criteria 2 and 3 hold | A behavior where persistent steering beats a plain vector. Go to WP3 to decide between reshaping and context dependence. |
| Criterion 2 holds, S flat across depth once settled | The proposal's "S above 1 but flat: the vector is reshaped". Still go to WP3. |
| Criterion 2 fails | The preview did not replicate. Report it; the null now covers two behaviors. |

Whatever happens, the paper gains a contrast between a fast-forgotten direction (sentiment) and a slowly-forgotten one, with forgetting curves for both.

**CHECKPOINT 1.** Report stage 1, then stage 2, to Thomas.

### WP2: does persistent steering equal the sum of its pushes?

Sentiment first (its calibration exists: reuse `grid-v1` stage 1 with no new reference runs). Repeat for refusal propensity only if WP1 ran and passed stage 1.

**New modes.**

- **Window, last k**: add at boundaries r − k + 1 … r, with r = 32 and k = 1, 2, 3, 4, 6, 8, 16, 32. k = 1 is the reference and k = 32 is persistent; both must reproduce `grid-v1` exactly (a built-in check). `BoundaryIntervention` already accepts any set of boundaries; `fast.resume` from the cached boundary r − k does the rest.
- **Open persistent**: boundaries 1 … r − 1, at r = 4, 8, 16, 32, 64. This is the `before` state that the observer in `fast.persistent_states` already receives at boundary r, so one pass gives persistent and open persistent at every depth.

α: learned 0.05, 0.1, 0.2, 0.4; random 0.1, 0.4. Two seeds. Run name `window-v1`.

**Predictions (write them into the README with numbers from `grid-v1` before running).**

1. *Steering adds up*: for the window, α_B(k) / α = Σ over j = 0 … k − 1 of the one-shot α_B(j) / α. Pass if the observed value is within 15% of the prediction at every k where both are defined.
2. *Damage adds up less than linearly*: α_C(k) / α lies between the root-sum-of-squares and the straight sum of the one-shot α_C(j) / α. Report all three against k; there is no pass threshold, this is the measurement of the puzzle.
3. *Open persistent*: α_B ≈ α_B(persistent) − α. Its S is the selectivity of the loop-processed part alone and is the cleanest test of H2. Report S with CI at each depth and the trend from r = 8 to r = 64, by the frozen analysis.

**Reading.** If 1 holds and open-persistent S ≈ 1: the null is now a one-parameter account of steering in a looped model, and persistent S ≈ 1 was not an artifact of the last push. If open-persistent S differs clearly from 1 in either direction, the last push was masking a loop effect; report the sign.

**CHECKPOINT 2.**

### WP3: state diagnostics and the mean-δ control

Run this for sentiment, and for refusal propensity if WP1 found S > 1.

**3a. Diagnostics.** At r = 32, seed 0, on the 200 behavior prompts and the first 64 passages, compute δ = (steered final state) − (unsteered final state), before `ln_f`, for:

- reference at α = 0.1, 0.2, 0.4;
- one-shot at n = 1, 2, 3, 4, 6, 8, α = 0.2 and 0.8, learned and random;
- persistent at α = 0.1 and 0.2, learned and random.

Save summaries, not full tensors: per item (averaged over token positions) ‖δ‖ / 76.37, the component along v̂₃₂, the norm of the rest; and per condition and item kind the mean δ (one 5,280-vector).

Readouts:

1. *Where the steering and the damage live*: the along-v̂ and orthogonal parts against n. Expected if the paper's reading is right: the along-v̂ part falls by about half per iteration, the orthogonal part more slowly, and the random direction's remainder behaves like the learned one's orthogonal part.
2. *Why damage adds up less than linearly*: compare δ(persistent) with the sum of δ(one-shot at n) (cosine and norm ratio), and report the pairwise cosines between the orthogonal parts of δ(one-shot at n) for different n. If those cosines are well below 1, the leftovers of different pushes point in different directions and add like a root-sum-of-squares.
3. *Context dependence*: the ratio of the mean along-v̂ shift at the last token of behavior prompts to the mean along-v̂ shift on passages. It is exactly 1 for the reference. Report it with a bootstrap CI for one-shot and persistent runs.

**3b. Mean-δ control.** This is required for any S > 1.

- Compute δ̄ = the mean persistent δ over all token positions of the **pilot split** prompts (not `behavior_eval`, to avoid circularity) at r = 32, for the α with the largest S.
- Add c · δ̄ as a plain reference vector at boundary 32, for c = 0.5, 0.75, 1, 1.25, 1.5, on `behavior_eval` and the passages, two seeds.
- Compute S and G for each c against the CAA reference calibration.

| Outcome | Reading |
|---|---|
| The δ̄ plain vector reaches the persistent run's S and G (CIs overlap) | Reshaping: the loop found a better constant vector. A practical finding ("run the loop once to refine a steering vector, then use it as a plain vector"), not a recurrence effect at inference. |
| Persistent beats the δ̄ plain vector | Context dependence: the loop does something no constant vector can. This is the hypothesis in its strongest surviving form. Go to WP4. |

**CHECKPOINT 3.**

### WP4 (conditional): steer the prelude output e

Run only if WP3 shows context dependence (ratio in 3a.3 clearly different from 1, or persistent beats δ̄), or if Thomas asks.

Background: the core's first layer is one linear map on the concatenation [s, e] (`core_block_forward`, the `adapter`). So a push v on the state and a push u on e are identical inside the loop when W_e u = W_s v. Steering e therefore differs from persistent mode in three ways: the direction (a CAA vector taken in e-space), no final push to the coda, and one fixed vector for all iterations.

Sketch: extract a CAA vector from e at the last prompt token (same extraction split); measure the typical norm of e to define α; run a short pilot sweep to find the usable range; then measure ΔB and ΔC at r = 4 … 64 and convert with each depth's existing reference calibration. Hypothesis: S rises with r while the loop is still absorbing the changed input. Freeze settings and criteria in the README after the pilot, before the depth sweep.

## Out of scope

- Clamping the projection onto v̂: once the loop settles it reduces to persistent addition.
- Gradient-optimized vectors (Thomas declined this).
- Other models, fine-tuning, new datasets.
- Re-extracting vectors or changing frozen word sets.

## Deliverables

1. Code and tests for WP0b, the selectable grid config, the two new modes, the diagnostics and the control.
2. For each run: a frozen-settings section and a results section in `experiments/alignment_tax/README.md`, a `report*.json`, and figures in `results/<run-name>/` (copy the ones the paper uses to `docs/figures/`).
3. A new "Follow-up experiments" section in `docs/paper.md`. Change the abstract and conclusion only if a follow-up changes the paper's claim, and say in the text which results were pre-registered and which were follow-ups motivated by seen results.
4. A short summary for Thomas at each checkpoint: what ran, cost, pass or fail against the frozen criteria, and what you recommend next.

## Questions for Thomas before starting

1. When is the report due? With under two days, do WP0 and WP2 only.
2. Is 10 L4-hours acceptable?
3. A second behavior breaks the proposal's "no second behavior" line. Is that acceptable for the course, provided the paper says so?
