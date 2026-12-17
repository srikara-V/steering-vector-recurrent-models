"""Modal entry points for the alignment-tax study.

Run from the repository root:

    modal run experiments/alignment_tax/modal_app.py::main

`main` runs `setup` and prints its results. The week-1 pilot:

    modal run experiments/alignment_tax/modal_app.py::run_pilot --run-name pilot-v1
    modal run experiments/alignment_tax/modal_app.py::run_pilot --run-name sentiment-pilot-v1 --behavior sentiment

ΔB validation (validate.py) with the pilot's vectors:

    modal run experiments/alignment_tax/modal_app.py::run_validate --run-name validate-v1

`setup` caches the checkpoint on the volume, runs the smoke test and the upstream
parity check on the real weights, and runs the week-1 checks in setup_checks.py.
Results are written to the volume under results/setup/ and printed.
"""

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# Inside the container this file is /root/modal_app.py, so repository paths exist only locally.
# Modal reads the add_local_* paths below only on the local side.
ROOT = HERE.parents[1] if modal.is_local() else Path("/nonexistent")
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
    .add_local_file(HERE / "setup_checks.py", "/root/project/setup_checks.py")
    .add_local_file(HERE / "pilot.py", "/root/project/pilot.py")
    .add_local_file(HERE / "validate.py", "/root/project/validate.py")
    .add_local_dir(HERE / "data", "/root/project/data")
)
app = modal.App("huginn-alignment-tax", image=image)


@app.function(gpu="L4", timeout=3600, volumes={str(VOL): volume})
def setup() -> dict:
    import json

    from recurrent_steering.model import load_model
    from recurrent_steering.smoke import smoke
    from recurrent_steering.verify_upstream import run as verify_upstream
    import setup_checks

    out = VOL / "results/setup"
    model, tokenizer = load_model("cuda:0", "bfloat16")
    volume.commit()  # keep the downloaded checkpoint even if a later step fails
    smoke(model, tokenizer, out / "smoke.json", max_tokens=3)
    checks = setup_checks.run(model, tokenizer)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    del model
    verify_upstream("cuda:0", "bfloat16", out / "upstream-parity.json")
    volume.commit()
    return {name: json.loads((out / name).read_text()) for name in ("smoke.json", "checks.json", "upstream-parity.json")}


@app.function(gpu="L4", timeout=3 * 3600, volumes={str(VOL): volume})
def pilot(run_name: str = "pilot-v1", behavior: str = "refusal") -> dict:
    """Week-1 pilot (see pilot.py). Writes to results/<run_name>/ on the volume."""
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
def validate_part(run_name: str, vectors_run: str, part: int) -> dict:
    """One part of the ΔB validation (see validate.py). Writes to results/<run_name>/."""
    from recurrent_steering.model import load_model
    import validate as job

    out = VOL / "results" / run_name
    if (out / f"part-{part:02d}.json").exists():
        return {"part": part, "skipped": "already complete"}
    model, tokenizer = load_model("cuda:0", "bfloat16")
    summary = job.run(model, tokenizer, Path("/root/project/data"),
                      VOL / "results" / vectors_run / "vectors.safetensors", out, part, on_progress=volume.commit)
    volume.commit()
    return summary


@app.local_entrypoint()
def run_validate(run_name: str = "validate-v1", vectors_run: str = "pilot-v1"):
    import json

    import sys

    sys.path[:0] = [str(HERE), str(ROOT)]
    from validate import parts  # local import: only needs the job list

    n = len(parts())
    for summary in validate_part.map([run_name] * n, [vectors_run] * n, range(n), return_exceptions=True):
        print(summary, flush=True)


@app.local_entrypoint()
def run_pilot(run_name: str = "pilot-v1", behavior: str = "refusal"):
    import json

    print(json.dumps(pilot.remote(run_name, behavior), indent=2))


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(setup.remote(), indent=2))
