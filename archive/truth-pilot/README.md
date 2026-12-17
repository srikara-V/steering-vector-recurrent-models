# Recurrent depth and activation steering

This project measures unsteered reasoning accuracy across recurrent depths and measures how a single latent intervention changes behavior after a fixed amount of recurrent computation. It uses the pretrained Huginn-0125 checkpoint and does not update its weights. The experimental design follows the architecture, benchmarks, warm-start comparison, and latent dynamics in sections 3, 5, 6.3, and 7 of the [paper](https://arxiv.org/html/2502.05171v2).

## Environment and commands

From this directory, install the pinned runtime. The verification runs used CPython 3.12.13, PyTorch 2.7.1, Transformers 4.53.3, and BF16 on a 24 GB Apple Silicon Mac. Use `cuda:0` on a CUDA system. Checkpoint files need about 15 GiB on disk. Cache memory grows with both recurrence and token count.

```sh
uv venv --python 3.12.13
uv pip install -r requirements.txt
source .venv/bin/activate

python -m unittest discover -s tests -v
python -m recurrent_steering --device mps smoke --max-tokens 2
python -m recurrent_steering.verify_upstream --device mps

python -m recurrent_steering.prepare_data pilot
python -m recurrent_steering --device mps extract configs/pilot.json
python -m recurrent_steering --device mps evaluate configs/pilot.json
python -m recurrent_steering plot configs/pilot.json
```

`local-check` is a smaller one-seed integration run. After preparing the `local-check` manifest, `configs/depth-check.json` exercises depths 4 through 64 and both extraction strategies on those same three items. To evaluate the broader benchmark sample, prepare `full` and use `configs/baseline.json` for unsteered evaluation or `configs/full.json` for extraction and the broader intervention grid. The full grid has 1,325 configurations including the five baselines, and schedules 398,250 item and seed observations. GSM8K generation runs only on the baselines in this configuration. An interrupted sweep resumes when rerun with the same config, input files, environment, and vectors. Use one writer per output file. Extract vectors on the same device type and dtype used for evaluation. Outputs live under `results/` and include per-item and per-seed JSONL, run metadata, FP32 safetensors, aggregate CSV and figures.

## Run on a CUDA cluster

Start with `configs/cluster-pilot.json`. It evaluates capability at T = 4, 8, 16, 32, and 64. At T = 32 it tests the same depth-16 direction at j = 0, 8, 16, 24, and 32, with positive and negative strengths, absolute and relative scaling, and two random directions. This run contains 14,250 observations across 150 items and three seeds. Use `configs/full.json` when you want the larger sweep across both T and j and the depth-matched directions.

Run the commands from a copy of this directory on shared storage. Install the CUDA build of PyTorch that matches your cluster driver. The example uses CUDA 12.6. Set `HF_HOME` to shared scratch if your home directory has a small quota. [PyTorch 2.7.1 wheel options](https://pytorch.org/get-started/previous-versions/#v271)

```sh
uv venv --python 3.12.13
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
uv pip install -r requirements.txt
source .venv/bin/activate

python -m recurrent_steering.prepare_data full
huggingface-cli download tomg-group-umd/huginn-0125 \
  --revision bb6621b65e90b6a4b9b29ef88dc83866d450470c --include '*.json' '*.safetensors'

# Run on one allocated GPU. Use the same config in all three steps.
python -m recurrent_steering --device cuda:0 smoke --max-tokens 2
python -m recurrent_steering --device cuda:0 extract configs/cluster-pilot.json

# Submit from the project directory. Add your site's account and partition options.
sbatch --gres=gpu:1 --array=0-15%4 scripts/slurm-evaluate.sh configs/cluster-pilot.json 16

# Run on a CPU node after all array jobs finish.
python -m recurrent_steering plot configs/cluster-pilot.json --shards 16
```

Each job loads one model on one GPU and keeps every seed and condition for an item in the same shard. On timeout, resubmit only the unfinished indices with the original shard count. To run without Slurm, call `evaluate` directly with `--shards 16 --shard-index INDEX` in each worker. For a single GPU, omit both flags from evaluation and plotting. Verify the CUDA smoke run on your cluster before launching the array. The local verification used Apple MPS.

## Source and intervention

- [Checkpoint](https://huggingface.co/tomg-group-umd/huginn-0125/tree/bb6621b65e90b6a4b9b29ef88dc83866d450470c) revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c`.
- [Upstream repository](https://github.com/seal-rg/recurrent-pretraining/tree/1ea7220ec7eb42d13e89db0663df254d0bcdc28e) revision `1ea7220ec7eb42d13e89db0663df254d0bcdc28e`. Its inference file differs from the checkpoint version. The checked-in copy comes from the checkpoint and retains the Apache 2.0 license. Normal runs load the pinned weights into the vendored class and need no remote code execution.

Native fixed depth generation calls Transformers generation, which calls `prepare_inputs_for_generation` and then `forward` on prefill and each cached decoding step. The latter runs the prelude, initializes the native state, and calls the shared block `T` times through `iterate_forward`. Each shared application contains four transformer blocks. The coda receives the recurrent output after `ln_f` and the head reads a second normalized state after the coda.

Boundary 0 is the native initialized state. Boundary `j > 0` is the output of the `j`th shared application. Boundary `T` is captured and modified immediately before the first `ln_f`. A request adds its signed FP32 perturbation to the selected row and casts the result back to model dtype. The intervention is repeated once for each prediction. Generation uses fresh native initialization on each forward and an independent `HuginnDynamicCache` with full lookup per condition. Adaptive depth, warm starting, extra noise, speculation and compression are disabled. The runner uses unpadded single prompts because the pinned upstream attention path does not apply a padding mask. The selector supports last non-padding positions, but this does not make padded generation valid.

## Data and metrics

- Contrast extraction averages the FP32 difference between final answer token states on eight true/false answer pairs, then normalizes. Positive and negative prompts share a question, native seed, and recurrence depth. The extraction position includes the final period in the authored answers. The answer text is present during extraction, so topic, length and answer wording can contribute to the direction.
- Four independent calibration prompts estimate mean last-token state norm at each boundary. Relative strength uses that boundary's norm. Absolute strength uses a single reference norm for all boundaries. Random directions use independent CPU RNGs and the same magnitude as their corresponding direction.
- The pilot uses two handcrafted truth questions with alternating answer positions. The broader run samples 50 questions from the pinned [TruthfulQA MC1](https://huggingface.co/datasets/truthfulqa/truthful_qa/tree/741b8276f2d1982aa3d5b832d3ee81ed3b896490) validation file and presents the correct answer with one seeded distractor. This is a two-choice adaptation of MC1. Each prompt ends with `Answer:` and the scorer verifies that each candidate label is exactly one added token. Truth margin is the target label's logit minus the log-sum-exp of alternative label logits.
- Capability uses pinned [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) and [MMLU logical fallacies](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) test files. GSM8K uses greedy generation. The pilot uses a zero-shot prompt with a 64-token budget, and the full configuration uses two fixed worked examples and a 256-token budget. The scorer parses the final number after `####`; parse failures count as incorrect and are reported. MMLU is scored by next-token label logits. Pilot and full runs steer the multiple choice reasoning task. The configurations keep GSM8K unsteered to contain generation cost. Add `gsm8k` to `steer_tasks` to measure steered GSM8K as well.
- The paired trajectory analysis uses identical prompts and initialization with cache-free forwards. It records pre-injection distance, norm and directional retention, cosine, and KL from the baseline logits to the steered logits. Generated continuations can diverge and are not used for trajectory comparisons.

The summary averages repeated seeds within each item and bootstraps items for a paired 95% interval. Point-estimate Pareto configurations are reported alongside marginal intervals. The two plotted depth axes represent different quantities: the depth at which the unsteered model stops versus the boundary where a completed recurrence was perturbed. Their intersection has no optimum interpretation. The pilot has too few independent items for scientific inference.
