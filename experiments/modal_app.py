"""Modal entry points for every GPU run. Run from the repository root; the full
sequence, with the analysis after each run, is in experiments/README.md.

    modal run experiments/modal_app.py::run_pilot --run-name pilot-v1 --behavior refusal
    modal run experiments/modal_app.py::run_pilot --run-name sentiment-pilot-v1 --behavior sentiment
    modal run experiments/modal_app.py::run_grid --run-name grid-v1 --stage 1
    modal run experiments/modal_app.py::run_grid --run-name grid-v1 --stage 2
    modal run experiments/modal_app.py::run_grid --run-name window-v1 --stage 2 --config window
    modal run experiments/modal_app.py::run_arc --run-name arc-v1
    modal run experiments/modal_app.py::run_sentiment_check --run-name sentiment-check-v1
    modal run experiments/modal_app.py::run_grid --run-name grid-refusal-v1 --stage 1 --config refusal
    modal run experiments/modal_app.py::run_grid --run-name grid-refusal-v1 --stage 2 --config refusal
    modal run experiments/modal_app.py::run_embed --run-name embed-pilot-v1 --config embed-pilot --extract
    modal run experiments/modal_app.py::run_embed --run-name embed-v1 --config embed

Outputs go to results/<run-name>/ on the volume; fetch them with
``modal volume get huginn-alignment-tax results/<run-name> experiments/results/``.
"""

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Inside the container this file is /root/modal_app.py, so repository paths exist only locally.
# Modal reads the add_local_* paths below only on the local side.
ROOT = HERE.parent if modal.is_local() else Path("/nonexistent")
VOLUME_NAME = "huginn-alignment-tax"
VOL = Path("/vol")

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.7.1", "transformers==4.53.3", "accelerate==1.8.1", "huggingface-hub==0.33.2",
        "safetensors==0.5.3", "pyarrow==20.0.0", "numpy<3",
    )
    .env({"HF_HOME": str(VOL / "hf"), "PYTHONPATH": "/root/project"})
    .add_local_dir(ROOT / "recurrent_steering", "/root/project/recurrent_steering",
                   ignore=["**/__pycache__/**"])
    .add_local_file(HERE / "common.py", "/root/project/common.py")
    .add_local_file(HERE / "pilot.py", "/root/project/pilot.py")
    .add_local_file(HERE / "grid.py", "/root/project/grid.py")
    .add_local_file(HERE / "arc.py", "/root/project/arc.py")
    .add_local_file(HERE / "sentiment_check.py", "/root/project/sentiment_check.py")
    .add_local_file(HERE / "embed.py", "/root/project/embed.py")
    .add_local_dir(HERE / "data", "/root/project/data")
)
app = modal.App("huginn-alignment-tax", image=image)


@app.function(gpu="L4", timeout=3 * 3600, volumes={str(VOL): volume})
def pilot(run_name: str = "pilot-v1", behavior: str = "refusal") -> dict:
    """The pilot (see pilot.py): extracts the steering vectors. Writes to results/<run_name>/ on the volume."""
    from recurrent_steering.model import load_model
    import pilot as job

    out = VOL / "results" / run_name
    if (out / "meta.json").exists():
        raise FileExistsError(f"{out} already has a completed run; choose a new run_name")
    model, tokenizer = load_model("cuda:0", "bfloat16")
    meta = job.run(model, tokenizer, Path("/root/project/data"), out, dict(job.CONFIG, behavior=behavior))
    volume.commit()
    return meta


@app.function(gpu="L4", timeout=2 * 3600, volumes={str(VOL): volume})
def grid_part(run_name: str, stage: int, part: int, config: str = "sentiment") -> dict:
    """One part of the main grid (see grid.py) with the named config. Writes to results/<run_name>/."""
    from recurrent_steering.model import load_model
    import grid as job

    cfg = job.CONFIGS[config]
    data = Path("/root/project/data")
    spec = job.parts(stage, job.item_counts(data, cfg), cfg)[part]
    if (VOL / "results" / run_name / f"{spec['name']}.npz").exists():
        return {"part": part, "name": spec["name"], "skipped": "already complete"}
    model, tokenizer = load_model("cuda:0", "bfloat16")
    summary = job.run(model, tokenizer, data, VOL / "results", run_name, stage, part, cfg)
    volume.commit()
    return summary


@app.local_entrypoint()
def run_grid(run_name: str = "grid-v1", stage: int = 1, config: str = "sentiment"):
    import sys

    sys.path[:0] = [str(HERE), str(ROOT)]
    from grid import CONFIGS, item_counts, parts  # local import: only needs the part list

    cfg = CONFIGS[config]
    n = len(parts(stage, item_counts(HERE / "data", cfg), cfg))
    print(f"{run_name} ({config}), stage {stage}: {n} parts", flush=True)
    for summary in grid_part.map([run_name] * n, [stage] * n, range(n), [config] * n, return_exceptions=True):
        print(summary, flush=True)


@app.function(gpu="L4", timeout=2 * 3600, volumes={str(VOL): volume})
def arc_part(run_name: str, part: int) -> dict:
    """One part of the ARC sanity check (see arc.py). Writes to results/<run_name>/."""
    from recurrent_steering.model import load_model
    import arc as job

    if (VOL / "results" / run_name / f"part-{part}.npz").exists():
        return {"part": part, "skipped": "already complete"}
    model, tokenizer = load_model("cuda:0", "bfloat16")
    summary = job.run(model, tokenizer, Path("/root/project/data"), VOL / "results", run_name, part)
    volume.commit()
    return summary


@app.local_entrypoint()
def run_arc(run_name: str = "arc-v1"):
    import sys

    sys.path[:0] = [str(HERE), str(ROOT)]
    from arc import CONFIG

    n = CONFIG["parts"]
    for summary in arc_part.map([run_name] * n, range(n), return_exceptions=True):
        print(summary, flush=True)


@app.function(gpu="L4", timeout=2 * 3600, volumes={str(VOL): volume})
def sentiment_check_part(run_name: str, part: int) -> dict:
    """One condition of the sentiment generation check (see sentiment_check.py)."""
    from recurrent_steering.model import load_model
    import sentiment_check as job

    if (VOL / "results" / run_name / f"part-{part}.jsonl").exists():
        return {"part": part, "skipped": "already complete"}
    model, tokenizer = load_model("cuda:0", "bfloat16")
    summary = job.run(model, tokenizer, Path("/root/project/data"), VOL / "results", run_name, part)
    volume.commit()
    return summary


@app.local_entrypoint()
def run_sentiment_check(run_name: str = "sentiment-check-v1"):
    import sys

    sys.path[:0] = [str(HERE), str(ROOT)]
    from sentiment_check import conditions

    n = len(conditions())
    for summary in sentiment_check_part.map([run_name] * n, range(n), return_exceptions=True):
        print(summary, flush=True)


@app.local_entrypoint()
def run_pilot(run_name: str = "pilot-v1", behavior: str = "refusal"):
    import json

    print(json.dumps(pilot.remote(run_name, behavior), indent=2))


@app.function(gpu="L4", timeout=3600, volumes={str(VOL): volume})
def embed_extract(run_name: str, config: str = "embed-pilot") -> dict:
    """The CAA vector for the prelude output e (see embed.py). Writes to results/<run_name>/."""
    import json

    from safetensors.torch import save_file

    from recurrent_steering.model import load_model, metadata
    import embed as job
    import grid

    cfg = grid.CONFIGS[config]
    out = VOL / "results" / run_name
    if (out / "embed_vectors.safetensors").exists():
        return {"name": "embed_extract", "skipped": "already complete"}
    model, tokenizer = load_model("cuda:0", "bfloat16")
    tensors, summary = job.extraction(model, tokenizer, Path("/root/project/data"), cfg,
                                      VOL / "results" / cfg["vectors_run"] / "vectors.safetensors")
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "embed_vectors.safetensors")
    (out / "embed_extraction.json").write_text(json.dumps(dict(summary, model=metadata(model)), indent=1) + "\n")
    volume.commit()
    return {"name": "embed_extract", **{k: v for k, v in summary.items() if k != "adapter"}}


@app.local_entrypoint()
def run_embed(run_name: str = "embed-pilot-v1", config: str = "embed-pilot", extract: bool = False):
    import sys

    sys.path[:0] = [str(HERE), str(ROOT)]
    from grid import CONFIGS, item_counts, parts

    if extract:
        print(embed_extract.remote(run_name, config), flush=True)
    cfg = CONFIGS[config]
    n = len(parts(2, item_counts(HERE / "data", cfg), cfg))
    print(f"{run_name} ({config}), stage 2: {n} parts", flush=True)
    for summary in grid_part.map([run_name] * n, [2] * n, range(n), [config] * n, return_exceptions=True):
        print(summary, flush=True)
