"""Compare the patch with the hash-verified, unmodified Huginn inference code."""

import argparse
import gc
import hashlib
from importlib import import_module
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
import torch

from .model import MODEL_ID, MODEL_REVISION, encode, forward, generate, load_model, metadata

SOURCE_HASHES = {
    "raven_config_minimal.py": "36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278",
    "raven_modeling_minimal.py": "a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa",
}


def run(device, dtype, output):
    model, tokenizer = load_model(device, dtype)
    meta = metadata(model)
    prompt = "The capital of France is"
    ids = encode(model, tokenizer, prompt)
    depths = (4, 16, 32)
    logits = {t: forward(model, ids, t, 42).cpu() for t in depths}
    tokens = {t: generate(model, tokenizer, ids, t, 42, 2).cpu() for t in depths}
    del model
    gc.collect()
    if torch.device(device).type == "mps":
        torch.mps.empty_cache()
    elif torch.device(device).type == "cuda":
        torch.cuda.empty_cache()

    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "huginn_reference"
        package.mkdir()
        (package / "__init__.py").touch()
        for name, expected in SOURCE_HASHES.items():
            source = Path(hf_hub_download(MODEL_ID, name, revision=MODEL_REVISION))
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected contents of pinned source {name}")
            shutil.copyfile(source, package / name)
        sys.path.insert(0, tmp)
        try:
            native = import_module("huginn_reference.raven_modeling_minimal")
        finally:
            sys.path.remove(tmp)
        original = native.RavenForCausalLM.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, torch_dtype=getattr(torch, dtype),
            device_map={"": device}, use_safetensors=True,
        ).eval()
        comparisons = []
        for t in depths:
            native_logits = forward(original, ids, t, 42).cpu()
            torch.testing.assert_close(logits[t], native_logits, atol=0, rtol=0)
            torch.manual_seed(42)
            sequence = original.generate(
                ids, num_steps=t, max_new_tokens=2, do_sample=False, tokenizer=tokenizer,
                stop_strings=["<|end_text|>", "<|end_turn|>"], past_key_values=native.HuginnDynamicCache(),
            )
            native_tokens = sequence[0, ids.shape[1]:].cpu()
            torch.testing.assert_close(tokens[t], native_tokens, atol=0, rtol=0)
            comparisons.append(dict(T=t, max_absolute_logit_error=0, tokens=tokens[t].tolist()))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(model=meta, source_hashes=SOURCE_HASHES, prompt=prompt,
                                      seed=42, comparisons=comparisons), indent=2) + "\n")
    print(f"Verified exact upstream logit and token parity at {depths}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--output", type=Path, default=Path("results/upstream-parity.json"))
    args = parser.parse_args()
    run(args.device, args.dtype, args.output)
