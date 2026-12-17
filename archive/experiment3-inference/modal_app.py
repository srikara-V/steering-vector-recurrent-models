"""Staged Modal launcher for Experiment 3 using the existing Huginn volume."""

import json
from pathlib import Path
import re
import subprocess
import sys

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE_ROOT = Path("/workspace")
CODE = REMOTE_ROOT / "experiment3-inference"
EXP2_CODE = REMOTE_ROOT / "experiment2-capability-eval"
DATA = Path("/data")
EXTRACTION = DATA / "runs/d64-seed42-l4-full"
WORKER_TIMEOUT = 12 * 3600

app = modal.App("huginn-experiment3-inference")
volume = modal.Volume.from_name("huginn-steering-extraction")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "recurrent-steering/requirements.txt"))
    .env({"HF_HOME": str(DATA / "hf-cache"), "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "recurrent-steering/recurrent_steering", str(REMOTE_ROOT / "recurrent-steering/recurrent_steering"))
)
for name in ("caa_data.py", "extract.py"):
    image = image.add_local_file(ROOT / "steering-vec-extract" / name, str(REMOTE_ROOT / "steering-vec-extract" / name))
for name in ("common.py", "prepare.py", "protocols.py", "behavior.py", "run.py", "analyze.py"):
    image = image.add_local_file(ROOT / "experiment2-capability-eval" / name, str(EXP2_CODE / name))
for name in ("config.json", "study.py", "architecture.py", "behavior3.py", "capability3.py", "trace3.py", "report3.py"):
    image = image.add_local_file(HERE / name, str(CODE / name))

worker_resources = dict(cpu=2, memory=8192, image=image, volumes={str(DATA): volume})
coordinator_resources = dict(cpu=0.125, memory=512, timeout=24 * 3600)


def run_path(experiment, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("Use a single directory name")
    return DATA / "experiments" / experiment / name


def invoke(name, script, *flags):
    volume.reload()
    subprocess.run([sys.executable, str(CODE / script), "--work", str(run_path("experiment3", name)), *flags], check=True)
    volume.commit()


@app.function(**worker_resources, timeout=1800)
def prepare(run_name: str, experiment2_run: str = "d64-exp2", reference_stage: str = "expanded"):
    invoke(run_name, "study.py", "--experiment2", str(run_path("experiment2", experiment2_run)),
           "--extraction", str(EXTRACTION), "--reference-stage", reference_stage)


@app.function(**worker_resources, gpu="L4", timeout=1800)
def prefix(run_name: str):
    invoke(run_name, "architecture.py", "prefix", "--extraction", str(EXTRACTION))


@app.function(**worker_resources, gpu="L4", timeout=6 * 3600)
def reextract(run_name: str, depth: int):
    invoke(run_name, "architecture.py", "reextract", "--extraction", str(EXTRACTION), "--depth", str(depth))


@app.function(**worker_resources, timeout=900)
def layout(run_name: str, stage: str = ""):
    volume.reload()
    work = run_path("experiment3", run_name)
    info = json.loads((work / "study.json").read_text())
    cfg = info["config"]
    if stage == "confirmation":
        plan = json.loads((work / "capability/confirmation/metadata.json").read_text())
        return sorted({item["depth"] for item in plan["conditions"]})
    if stage == "trace":
        return cfg["trace_depths"]
    return sorted(set(cfg["total_depths"]) | {d for d, _ in cfg["refinement_cells"]} | {64})


@app.function(**worker_resources, gpu="L4", timeout=WORKER_TIMEOUT)
def behavior_worker(run_name: str, phase: str, depth: int):
    invoke(run_name, "behavior3.py", phase, "--extraction", str(EXTRACTION), "--depth", str(depth))


@app.function(**worker_resources, gpu="L4", timeout=WORKER_TIMEOUT)
def trace_worker(run_name: str, depth: int):
    invoke(run_name, "trace3.py", "--extraction", str(EXTRACTION), "--depth", str(depth))


@app.function(**worker_resources, timeout=900)
def lock(run_name: str, experiment2_run: str, stage: str, selected: str = ""):
    path = str(run_path("experiment2", experiment2_run))
    names = [name.strip() for name in selected.split(",") if name.strip()]
    flags = [part for name in names for part in ("--select", name)]
    invoke(run_name, "capability3.py", "plan", "--experiment2", path, "--extraction", str(EXTRACTION),
           "--stage", stage, *flags)


@app.function(**worker_resources, gpu="L4", timeout=WORKER_TIMEOUT)
def capability_worker(run_name: str, experiment2_run: str, phase: str, stage: str, shards: int, index: int):
    invoke(run_name, "capability3.py", phase, "--experiment2", str(run_path("experiment2", experiment2_run)),
           "--extraction", str(EXTRACTION), "--stage", stage, "--shards", str(shards), "--shard-index", str(index))


@app.function(**worker_resources, timeout=2400)
def report(run_name: str, stage: str):
    volume.reload()
    if not (run_path("experiment3", run_name) / "reports" / stage).is_dir():
        invoke(run_name, "report3.py", "--stage", stage)


def run_capability(run_name, experiment2_run, stage, shards):
    for phase in ("baseline", "score"):
        for _ in capability_worker.starmap((run_name, experiment2_run, phase, stage, shards, i) for i in range(shards)):
            pass
    report.remote(run_name, stage)


@app.function(**coordinator_resources)
def scaling(run_name: str, experiment2_run: str = "d64-exp2", shards: int = 4):
    if not 1 <= shards <= 10:
        raise ValueError("Choose between one and ten workers")
    for _ in behavior_worker.starmap((run_name, "baseline", depth) for depth in layout.remote(run_name)):
        pass
    lock.remote(run_name, experiment2_run, "scaling")
    run_capability(run_name, experiment2_run, "scaling", shards)


@app.function(**coordinator_resources)
def behavioral_grid(run_name: str):
    compute_depths = layout.remote(run_name)
    for phase in ("calibrate", "discovery"):
        for _ in behavior_worker.starmap((run_name, phase, depth) for depth in compute_depths):
            pass
    report.remote(run_name, "behavior")


@app.function(**coordinator_resources)
def mechanisms(run_name: str):
    for _ in trace_worker.starmap((run_name, depth) for depth in layout.remote(run_name, "trace")):
        pass
    report.remote(run_name, "trace")


@app.function(**coordinator_resources)
def capability(run_name: str, stage: str, selected: str = "", experiment2_run: str = "d64-exp2", shards: int = 4):
    if stage not in ("screen", "refinement", "confirmation") or not 1 <= shards <= 10:
        raise ValueError("Use a screening, refinement or confirmation stage and one to ten workers")
    lock.remote(run_name, experiment2_run, stage, selected)
    if stage == "confirmation":
        for _ in behavior_worker.starmap((run_name, "confirmation", depth)
                                        for depth in layout.remote(run_name, "confirmation")):
            pass
    run_capability(run_name, experiment2_run, stage, shards)
