# Does recurrent depth lower the alignment tax of steering?

Steering vectors can change a model's behavior, but steering hard enough to do so also degrades its capabilities (the "alignment tax"). This project asks whether a **looped transformer** can undo that damage faster than it undoes the steering itself. If it can, a looped model could be steered more aggressively at the same capability cost.

We use [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) ([Geiping et al., 2025](https://arxiv.org/abs/2502.05171)). It is a 3.5B-parameter model that runs a 4-layer core block `r` times between a 2-layer prelude and a 2-layer coda, and `r` can be set at inference. No training is involved.

## Design in brief

- **Behavior:** sentiment. Refusal was the first choice, but Huginn barely refuses even harmful requests and failed the pilot, so the planned fallback is used: a vector from very positive vs. very negative movie reviews (SST-5). The vector is the difference of means (CAA) over 200 pairs, with **one vector per loop iteration**.
- **Injection modes**, each compared with an unsteered run at the same depth:

  | Mode | Where the vector is added | Settings |
  |---|---|---|
  | Reference | once, after the last iteration (before the coda) | r = 4, 8, 16, 32, 64 |
  | One-shot | once, n iterations before the end of a 32-iteration run | n = 1, 2, 3, 4, 6, 8, 16, 28 |
  | Persistent | after every iteration | r = 4, 8, 16, 32, 64 |
  | Persistent without the final addition | after iterations 1 … r − 1 | r = 4, 8, 16, 32, 64 |

- **Measurements**, all from likelihoods with no generation:
  - ΔB: shift in log P(positive words) − log P(negative words) at the next token after "Overall, the movie was", on 200 neutral reviews.
  - ΔC: increase in next-token loss on 200 neutral 256-token WikiText-103 passages.
  - ARC-Challenge at r = 32 as a sanity check.
  - A norm-matched random vector as a control.
- **Selectivity:**
  1. At each depth, sweep α in reference mode to get ΔB(α) and ΔC(α).
  2. For any other run, find α_B, the reference α with the same ΔB, and α_C, the reference α with the same ΔC.
  3. Compute **S = α_B / α_C**.

  The hypothesis predicts that S > 1 and that S grows with the number of loop iterations.

## Results in brief

- **One-shot (H1): rejected.** Each free iteration after a single kick removes about half of the steering effect but only 5–25% of the damage. S falls from 0.81 at n = 1 to 0.05 at n = 4, and the steering is gone by n = 6.
- **Persistent (H2): S ≈ 1.** The state settles to a fixed point by r = 16 that behaves like a plain vector of twice the strength. S is 0.96 at r = 8 and 1.02–1.05 at r = 16–64. The pre-registered trend test is met (+0.07 in log S, 95% CI +0.03 to +0.10), but only as a step at the depth where the fixed point is reached.
- **Without the final addition, S ≈ 0.6.** Persistent steering that skips the last boundary has S = 0.56–0.66 at every depth. The pushes the loop has processed steer like a plain vector of strength α but damage like one of about 1.5α. The final push into the coda is what lifts persistent S to about 1.
- **ARC-Challenge at r = 32** falls by 3–4 points at the largest damage in either mode, so the loss increase tracks a real task.
- **Generated text:** a sentiment classifier on greedy continuations agrees with ΔB (Spearman ρ = 0.86 across seven conditions; P(positive) 0.45 → 0.99).
- **Refusal propensity (follow-up).** With the harmful-vs-harmless vector scored as first-token refusal log-odds, persistent steering beats a plain vector (S = 1.21 at r = 32, 1.18 at r = 64; 1.38 at α = 0.2), but S does not rise with depth once the loop has settled.
- **Steering the prelude output e (follow-up).** A vector added to the loop's input is about half as selective as a plain vector (S ≈ 0.55 at r ≥ 16), flat with depth.
- **Reading:** extra recurrent depth does not lower the alignment tax. To a good approximation it is equivalent to a different α.

## Repository layout

```
recurrent_steering/        core package
  model.py                 pinned Huginn loader, forward() and generate() at fixed depth
  intervention.py          BoundaryIntervention: reference / one-shot / persistent / window injection
  fast.py                  split forward that reuses the unsteered loop across an α sweep
  selectivity.py           calibration curves, S = α_B / α_C, bootstrap intervals
  _huginn/                 copy of the checkpoint's modeling code, patched to accept an intervention
experiments/               data, GPU jobs (Modal), analysis, and every run's reports and figures;
                           experiments/README.md gives the pipeline and maps each paper result to its run
tests/                     unit tests on a tiny random Huginn
```

## Setup

Use Python 3.11–3.13. PyTorch 2.7.1 has no wheels for 3.14.

```sh
uv venv --python 3.12
uv pip install -e ".[modal]"
source .venv/bin/activate
python -m unittest discover -s tests          # CPU, no download, a few seconds
```

On a CUDA machine, install the matching `torch==2.7.1` wheel first, for example with `--index-url https://download.pytorch.org/whl/cu126`. The checkpoint needs about 15 GB on disk. Set `HF_HOME` if your home quota is small.

## Reproducing the results

GPU work runs on [Modal](https://modal.com): authenticate with `modal setup`, then follow [experiments/README.md](experiments/README.md). The runs total about 16 L4-hours. The app keeps the Hugging Face cache and all run outputs on the Modal volume `huginn-alignment-tax`.

If you already have the raw run outputs, `experiments/analyze.sh` regenerates every report and figure on CPU in about two minutes.

## Using the intervention

Boundary `k` is the recurrent state after `k` passes through the core block. Boundary `r` is the state just before the coda.

```python
from recurrent_steering.model import load_model, encode, forward
from recurrent_steering.intervention import BoundaryIntervention as BI

model, tok = load_model("cuda:0", "bfloat16")
ids = encode(model, tok, "Explain how vaccines work.")

norm = 76.37   # every recurrent state has this length, because each iteration ends with an RMSNorm
forward(model, ids, steps=32, seed=0, intervention=BI.reference(32, v_hat, alpha, scale=norm))
forward(model, ids, steps=32, seed=0, intervention=BI.one_shot(32, 8, v_hat, alpha, scale=norm))
forward(model, ids, steps=32, seed=0, intervention=BI.persistent(32, v_hat, alpha, scale=norm))
```

`v_hat` holds unit vectors, either one shared `(5280,)` vector or a `(r + 1, 5280)` matrix whose row `k` is used at boundary `k`. The added vector is `alpha * scale * v_hat[k]`, at every token position, so α is the added length divided by the state length. The pilots measure `scale` as the mean unsteered state norm (`state_norm` in `vectors.safetensors`). Use the same `seed` across conditions, because Huginn draws a random initial state.

## Provenance and license

This repository started as a fork of [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining). The pretraining code (`recpre/`, `train.py`, the data scripts and the vLLM plugin) was removed in the cleanup and can be found upstream or at commit `ba62db4`. The model code in `recurrent_steering/_huginn/` comes from checkpoint revision `bb6621b`. Both are Apache-2.0 (see `LICENSE`).

The git history keeps what the cleanup removed: the week-1 setup checks (smoke test, exact parity with the upstream checkpoint code, depth independence, timing) at commit `e70ee3a`, and the earlier exploratory pilots, the refusal ΔB validation, the state diagnostics, the mean-δ controls, the refusal window runs and the paper drafts at commit `8fff542`.
