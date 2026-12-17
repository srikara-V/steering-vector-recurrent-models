"""Run the recurrent persona vector pilot on Modal using the existing cache."""

from pathlib import Path
import re
import subprocess
import sys

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE = Path("/workspace")
CODE = REMOTE / "persona-vector"
DATA = Path("/data")
VOLUME = modal.Volume.from_name("huginn-steering-extraction")
app = modal.App("huginn-persona-vector-sycophancy")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "recurrent-steering/requirements.txt"))
    .env({"HF_HOME": str(DATA / "hf-cache"), "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "recurrent-steering/recurrent_steering", str(REMOTE / "recurrent-steering/recurrent_steering"))
)
for name in ("prepare.py", "extract.py", "validate.py", "response_preference.py", "config.json"):
    image = image.add_local_file(HERE / name, str(CODE / name))


def paths(run_name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
        raise ValueError("Use a single directory name")
    root = DATA / "persona-vectors" / run_name
    return root / "inputs", root / "output"


def invoke(run_name, script, phase, shards=4, index=0):
    VOLUME.reload()
    inputs, output = paths(run_name)
    subprocess.run([sys.executable, str(CODE / script), phase, "--inputs", str(inputs), "--output", str(output),
                    "--shards", str(shards), "--index", str(index)], check=True)
    VOLUME.commit()


resources = dict(cpu=2, memory=8192, image=image, volumes={str(DATA): VOLUME})


@app.function(**resources, gpu="L4", timeout=2400)
def extract_worker(run_name: str, shards: int, index: int):
    invoke(run_name, "extract.py", "extract", shards, index)


@app.function(**resources, timeout=900)
def combine(run_name: str, shards: int):
    invoke(run_name, "extract.py", "combine", shards)


@app.function(**resources, gpu="L4", timeout=2400)
def validation_worker(run_name: str, shards: int, index: int):
    invoke(run_name, "validate.py", "choices", shards, index)


@app.function(**resources, gpu="L4", timeout=2400)
def generation_worker(run_name: str, index: int):
    invoke(run_name, "validate.py", "open", index=index)


@app.function(**resources, timeout=900)
def summarize(run_name: str, shards: int):
    invoke(run_name, "validate.py", "summarize", shards)


@app.function(**resources, gpu="L4", timeout=1800)
def response_preference(run_name: str):
    VOLUME.reload()
    inputs, output = paths(run_name)
    subprocess.run([sys.executable, str(CODE / "response_preference.py"), "--inputs", str(inputs),
                    "--output", str(output)], check=True)
    VOLUME.commit()


@app.function(cpu=0.125, memory=512, timeout=7200)
def pilot(run_name: str, shards: int = 4):
    if not 1 <= shards <= 7:
        raise ValueError("Use between one and seven workers")
    for _ in extract_worker.starmap((run_name, shards, index) for index in range(shards)):
        pass
    combine.remote(run_name, shards)
    open_runs = [generation_worker.spawn(run_name, index) for index in range(3)]
    text_run = response_preference.spawn(run_name)
    for _ in validation_worker.starmap((run_name, shards, index) for index in range(shards)):
        pass
    summarize.remote(run_name, shards)
    for call in open_runs:
        call.get()
    text_run.get()
