"""Modal entry points for the alignment-tax study.

Run from the repository root:

    modal run experiments/alignment_tax/modal_app.py

The default entry point runs `setup` and prints its results. `setup` caches the checkpoint on the volume, runs the smoke test and the upstream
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


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(setup.remote(), indent=2))
