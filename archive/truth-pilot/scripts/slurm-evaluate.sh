#!/usr/bin/env bash
set -euo pipefail

# Submit from the recurrent-steering directory with a contiguous, zero-based array.
config="${1:?Pass the evaluation config path}"
shards="${2:?Pass the total number of shards}"
index="${SLURM_ARRAY_TASK_ID:?Submit with sbatch --array=0-(shards-1)}"
python_path="${STEERING_PYTHON:-.venv/bin/python}"

exec "$python_path" -m recurrent_steering --device cuda:0 evaluate "$config" \
  --shards "$shards" --shard-index "$index"
