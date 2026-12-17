"""Run Huginn extraction on a Modal L4 and diagnose the saved activations on CPU."""

import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import modal

HERE = Path(__file__).resolve().parent
STEERING = HERE.parent / "recurrent-steering"
REMOTE_ROOT = Path("/workspace")
REMOTE_EXTRACT = REMOTE_ROOT / "steering-vec-extract"
DATA = Path("/data")
VOLUME_NAME = "huginn-steering-extraction"
EXTRACT_TIMEOUT = 3 * 60 * 60
DIAGNOSTICS_TIMEOUT = 15 * 60

app = modal.App("huginn-steering-extraction")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(STEERING / "requirements.txt"))
    .env({"HF_HOME": str(DATA / "hf-cache"), "PYTHONUNBUFFERED": "1"})
    .add_local_dir(STEERING / "recurrent_steering", str(REMOTE_ROOT / "recurrent-steering/recurrent_steering"))
)
for name in ("extract.py", "caa_data.py", "config.json", "diagnose.py"):
    image = image.add_local_file(HERE / name, str(REMOTE_EXTRACT / name))


def run_path(name: str) -> Path:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) is None:
        raise ValueError("Use a single directory name for the run")
    return DATA / "runs" / name


def extract_on_worker(output: Path, mode_args: list[str]):
    start = perf_counter()
    subprocess.run(
        [sys.executable, str(REMOTE_EXTRACT / "extract.py"), "--output", str(output), *mode_args],
        check=True,
    )
    elapsed = perf_counter() - start
    volume.commit()
    metadata = json.loads((output / "metadata.json").read_text())
    print(f"Completed L4 {metadata['mode']} extraction in {elapsed:.1f}s. "
          f"Results: {VOLUME_NAME}:runs/{output.name}", flush=True)
    print(json.dumps({"timings": metadata["timings_seconds"], "checks": metadata["smoke_validation"]}, indent=2))


@app.function(gpu="L4", cpu=2, memory=8192, timeout=1200, volumes={str(DATA): volume}, image=image)
def smoke(run_name: str):
    extract_on_worker(run_path(run_name), ["--smoke"])


@app.function(gpu="L4", cpu=2, memory=8192, timeout=EXTRACT_TIMEOUT, volumes={str(DATA): volume}, image=image)
def full_extraction(run_name: str, smoke_run: str):
    extract_on_worker(run_path(run_name), ["--smoke-run", str(run_path(smoke_run))])


@app.function(cpu=2, memory=4096, timeout=DIAGNOSTICS_TIMEOUT, volumes={str(DATA): volume}, image=image)
def diagnostics(run_name: str):
    volume.reload()
    subprocess.run([sys.executable, str(REMOTE_EXTRACT / "diagnose.py"), str(run_path(run_name))], check=True)
    volume.commit()


@app.function(cpu=0.125, memory=512, timeout=EXTRACT_TIMEOUT + DIAGNOSTICS_TIMEOUT + 300)
def full(run_name: str, smoke_run: str):
    full_extraction.remote(run_name, smoke_run)
    diagnostics.remote(run_name)
