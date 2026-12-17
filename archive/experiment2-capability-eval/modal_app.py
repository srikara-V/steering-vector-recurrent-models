"""Launch individual Experiment 2 stages on the existing Modal volume."""

from pathlib import Path
import re
import subprocess
import sys

import modal

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "experiment2-capability-eval"
REMOTE_ROOT = Path("/workspace")
CODE = REMOTE_ROOT / "experiment2-capability-eval"
DATA = Path("/data")
EXTRACTION = DATA / "runs/d64-seed42-l4-full"
EXPERIMENT1 = DATA / "experiments/experiment1/d64-seed42-full"
EVAL_TIMEOUT = 18 * 3600

app = modal.App("huginn-experiment2-capability")
volume = modal.Volume.from_name("huginn-steering-extraction")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "recurrent-steering/requirements.txt"))
    .env({"HF_HOME": str(DATA / "hf-cache"), "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "recurrent-steering/recurrent_steering", str(REMOTE_ROOT / "recurrent-steering/recurrent_steering"))
    .add_local_file(ROOT / "steering-vec-extract/caa_data.py", str(REMOTE_ROOT / "steering-vec-extract/caa_data.py"))
)
for name in ("common.py", "config.json", "prepare.py", "protocols.py", "behavior.py", "run.py", "analyze.py"):
    image = image.add_local_file(HERE / name, str(CODE / name))

resources = dict(cpu=2, memory=8192, image=image, volumes={str(DATA): volume})


def work_path(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("Use a single directory name")
    return DATA / "experiments/experiment2" / name


def invoke(script, name, *args):
    volume.reload()
    subprocess.run([sys.executable, str(CODE / script), "--work", str(work_path(name)), *args], check=True)
    volume.commit()


@app.function(**resources, timeout=1800)
def prepare(run_name: str):
    invoke("prepare.py", run_name, "--extraction", str(EXTRACTION))


@app.function(**resources, gpu="L4", timeout=6 * 3600)
def behavioral_phase(run_name: str, phase: str):
    if phase not in ("calibrate", "verify"):
        raise ValueError("Unknown behavioral phase")
    invoke("behavior.py", run_name, phase, "--extraction", str(EXTRACTION), "--experiment1", str(EXPERIMENT1))


@app.function(cpu=0.125, memory=512, timeout=13 * 3600)
def behavior(run_name: str):
    prepare.remote(run_name)
    behavioral_phase.remote(run_name, "calibrate")
    behavioral_phase.remote(run_name, "verify")


@app.function(**resources, timeout=900)
def plan(run_name: str, stage: str, selected: str):
    choices = [part.strip() for part in selected.split(",") if part.strip()]
    flags = [argument for choice in choices for argument in ("--select", choice)]
    invoke("run.py", run_name, "plan", "--stage", stage, "--extraction", str(EXTRACTION), *flags)


@app.function(**resources, gpu="L4", timeout=EVAL_TIMEOUT)
def worker(run_name: str, phase: str, stage: str, shards: int, shard_index: int):
    invoke("run.py", run_name, phase, "--stage", stage, "--extraction", str(EXTRACTION),
           "--shards", str(shards), "--shard-index", str(shard_index))


@app.function(**resources, timeout=1800)
def analyze(run_name: str, stage: str):
    volume.reload()
    if not (work_path(run_name) / "capability" / stage / "analysis" / "summary.json").is_file():
        invoke("analyze.py", run_name, "--stage", stage)


@app.function(cpu=0.125, memory=512, timeout=24 * 3600)
def capability(run_name: str, stage: str, shards: int = 4, selected: str = ""):
    if not 1 <= shards <= 10:
        raise ValueError("Choose between one and ten workers")
    plan.remote(run_name, stage, selected)
    for phase in ("baseline", "evaluate"):
        for _ in worker.starmap((run_name, phase, stage, shards, i) for i in range(shards)):
            pass
    analyze.remote(run_name, stage)
