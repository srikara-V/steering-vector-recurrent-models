# Does recurrent depth lower the alignment tax of steering?

Steering vectors can change a model's behavior, but steering hard enough to do so also degrades its capabilities (the "alignment tax"). This project asks whether a **looped transformer** can undo that damage faster than it undoes the steering itself. If it can, a looped model could be steered more aggressively at the same capability cost.

We use [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) ([Geiping et al., 2025](https://arxiv.org/abs/2502.05171)). It is a 3.5B-parameter model that runs a 4-layer core block `r` times between a 2-layer prelude and a 2-layer coda, and `r` can be set at inference. No training is involved.

## Design in brief

- **Behavior:** refusal, using a vector from harmful vs. harmless instructions. Sentiment is the fallback if refusal does not respond cleanly in a pilot. The vector is the difference of means (CAA) over about 200 pairs, with **one vector per loop iteration**.
- **Injection modes**, each compared with an unsteered run at the same depth:

  | Mode | Where the vector is added | Settings |
  |---|---|---|
  | Reference | once, after the last iteration (before the coda) | r = 4, 8, 16, 32, 64 |
  | One-shot | once, n iterations before the end of a 32-iteration run | n = 1, 2, 4, 8, 16, 28 |
  | Persistent | after every iteration | r = 4, 8, 16, 32, 64 |

- **Measurements**, all from likelihoods with no generation:
  - ΔB: shift in log-probability toward refusal at the first response token, on about 200 harmless instructions.
  - ΔC: increase in next-token loss on about 200 neutral 256-token passages.
  - ARC-Challenge at r = 32 as a sanity check.
  - A norm-matched random vector as a control.
- **Selectivity:**
  1. At each depth, sweep α in reference mode to get ΔB(α) and ΔC(α).
  2. For any other run, find α_B, the reference α with the same ΔB, and α_C, the reference α with the same ΔC.
  3. Compute **S = α_B / α_C**.

  The hypothesis predicts that S > 1 and that S grows with the number of loop iterations.

## Repository layout

```
recurrent_steering/        core package
  model.py                 pinned Huginn loader, forward() and generate() at fixed depth
  intervention.py          BoundaryIntervention: reference / one-shot / persistent injection
  fast.py                  split forward that reuses the unsteered loop across an α sweep
  selectivity.py           calibration curves, S = α_B / α_C, bootstrap intervals
  _huginn/                 copy of the checkpoint's modeling code, patched to accept an intervention
tests/                     unit tests on a tiny random Huginn
experiments/alignment_tax/ the study: decisions, data, Modal app, pilots
docs/proposal.md           proposal (short version)
docs/proposal_full.md      full draft: method, run grid, analysis rules, risks
archive/                   earlier exploratory pilots and what they found
```

## Setup

Use Python 3.11–3.13. PyTorch 2.7.1 has no wheels for 3.14.

```sh
uv venv --python 3.12
uv pip install -e .
source .venv/bin/activate
```

On a CUDA machine, install the matching `torch==2.7.1` wheel first, for example with `--index-url https://download.pytorch.org/whl/cu126`. The checkpoint needs about 15 GB on disk. Set `HF_HOME` if your home quota is small.

```sh
python -m unittest discover -s tests -v                # fast, CPU, no download
```

GPU work runs on [Modal](https://modal.com). Install the client (`pip install modal`), authenticate (`modal setup`), then from the repository root:

```sh
modal run experiments/alignment_tax/modal_app.py::run_pilot --run-name sentiment-pilot-v1 --behavior sentiment
```

The app uses the volume `huginn-alignment-tax` for the Hugging Face cache and results. The one-time week-1 checks (smoke test, exact parity with the upstream checkpoint code, depth independence, timing) passed and were removed; they are at commit `e70ee3a`.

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
