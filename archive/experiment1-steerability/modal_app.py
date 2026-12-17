"""Run Experiment 1 on Modal using the existing Huginn checkpoint and vector volume."""

from pathlib import Path
import re
import subprocess
import sys

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE = Path("/workspace")
EXPERIMENT = REMOTE / "experiment1"
DATA = Path("/data")
EXTRACTION = DATA / "runs/d64-seed42-l4-full"
TIMEOUT = 10 * 3600

app = modal.App("huginn-experiment1-steerability")
volume = modal.Volume.from_name("huginn-steering-extraction")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "recurrent-steering/requirements.txt"))
    .env({"HF_HOME": str(DATA / "hf-cache"), "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "recurrent-steering/recurrent_steering", str(REMOTE / "recurrent-steering/recurrent_steering"))
    .add_local_file(ROOT / "steering-vec-extract/caa_data.py", str(REMOTE / "steering-vec-extract/caa_data.py"))
)
for name in ("run.py", "smoke_check.py", "analyze.py", "config.json"):
    image = image.add_local_file(HERE / name, str(EXPERIMENT / name))

gpu = dict(gpu="L4", cpu=2, memory=8192, image=image, volumes={str(DATA): volume})


def run_path(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("Use a single directory name for the experiment")
    return DATA / "experiments/experiment1" / name


def evaluate(phase, run_name, *arguments):
    volume.reload()
    subprocess.run([sys.executable, str(EXPERIMENT / "run.py"), "--phase", phase,
                    "--vectors-from", str(EXTRACTION), "--output", str(run_path(run_name)), *arguments], check=True)
    volume.commit()


@app.function(**gpu, timeout=1200)
def smoke_gpu(run_name: str):
    evaluate("smoke", run_name)


@app.function(**gpu, timeout=1200)
def prepare_gpu(run_name: str, smoke_run: str):
    evaluate("prepare", run_name, "--smoke-run", str(run_path(smoke_run)))


@app.function(**gpu, timeout=TIMEOUT)
def evaluation_gpu(run_name: str, shards: int, shard_index: int):
    evaluate("evaluate", run_name, "--shards", str(shards), "--shard-index", str(shard_index))


@app.function(cpu=2, memory=4096, timeout=900, image=image, volumes={str(DATA): volume})
def analyze_cpu(run_name: str):
    volume.reload()
    path = run_path(run_name)
    if not (path / "analysis").is_dir():
        subprocess.run([sys.executable, str(EXPERIMENT / "analyze.py"), str(path)], check=True)
        volume.commit()


@app.function(cpu=0.125, memory=512, timeout=2400)
def smoke(run_name: str):
    smoke_gpu.remote(run_name)
    analyze_cpu.remote(run_name)


@app.function(cpu=0.125, memory=512, timeout=TIMEOUT + 2400)
def full(run_name: str, smoke_run: str, shards: int = 4):
    if not 1 <= shards <= 10:
        raise ValueError("Use between one and ten L4 workers")
    prepare_gpu.remote(run_name, smoke_run)
    for _ in evaluation_gpu.starmap((run_name, shards, index) for index in range(shards)):
        pass
    analyze_cpu.remote(run_name)
