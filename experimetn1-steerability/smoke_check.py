"""Compare adapter-free scoring with the pinned, unmodified Huginn checkpoint."""

import gc
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
import torch

from recurrent_steering.verify_upstream import SOURCE_HASHES
from run import MODEL_ID, MODEL_REVISION, batch_inputs, prompt_logits, publish


def verify_upstream(groups, patched_logits, config, dtype, output):
    gc.collect()
    if torch.device(config["device"]).type == "cuda":
        torch.cuda.empty_cache()
    elif torch.device(config["device"]).type == "mps":
        torch.mps.empty_cache()
    with TemporaryDirectory() as temp:
        package = Path(temp) / "huginn_reference"
        package.mkdir()
        (package / "__init__.py").touch()
        for name, expected in SOURCE_HASHES.items():
            source = Path(hf_hub_download(MODEL_ID, name, revision=MODEL_REVISION))
            if sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Pinned upstream source did not match its hash: {name}")
            shutil.copyfile(source, package / name)
        sys.path.insert(0, temp)
        try:
            native = import_module("huginn_reference.raven_modeling_minimal")
        finally:
            sys.path.remove(temp)
        original = native.RavenForCausalLM.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, torch_dtype=getattr(torch, dtype),
            device_map={"": config["device"]}, use_safetensors=True,
        ).eval()
        for batch, expected in zip(groups, patched_logits):
            ids, tokens, seed = batch_inputs(original, batch, config["initialization_seed"])
            scores = prompt_logits(original, ids, tokens, config["total_depth"], seed)
            torch.testing.assert_close(scores, expected, atol=0, rtol=0)
    publish(output / "smoke_validation.json", [{
        "official_baseline_max_abs_answer_logit_error": 0.0,
        "official_source_hashes": SOURCE_HASHES,
        "checked_examples": [item.example_id for batch in groups for item in batch],
        "checked_boundaries": config["smoke_boundaries"],
        "checked_coefficients": config["smoke_coefficients"],
        "boundary_and_final_token_routing_passed": True,
    }])
