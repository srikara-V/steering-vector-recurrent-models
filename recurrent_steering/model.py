"""Pinned Huginn loading and fixed-depth inference."""

import platform

import torch
import transformers
from transformers import AutoTokenizer, GenerationConfig

from ._huginn.raven_modeling_minimal import HuginnDynamicCache, RavenForCausalLM

MODEL_ID = "tomg-group-umd/huginn-0125"
MODEL_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
REPO_REVISION = "1ea7220ec7eb42d13e89db0663df254d0bcdc28e"


def load_model(device: str, dtype: str):
    """The pinned Huginn weights (frozen, eval mode) and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = RavenForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=getattr(torch, dtype),
        device_map={"": device}, use_safetensors=True,
    ).eval()
    model.requires_grad_(False)
    return model, tokenizer


def metadata(model):
    """Versions recorded with every result."""
    return {
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "upstream_revision": REPO_REVISION, "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "dtype": str(model.dtype), "device": str(model.device),
    }


def encode(model, tokenizer, text):
    """One unpadded prompt as a [1, length] tensor on the model's device."""
    ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=True)
    if not 1 <= ids.shape[1] <= model.config.block_size:
        raise ValueError("Prompt length is outside Huginn's context window")
    if (ids == model.config.pad_token_id).any():
        raise ValueError("Encode each prompt without padding")
    return ids.to(model.device)


@torch.inference_mode()
def forward(model, ids, steps, seed, intervention=None):
    """FP32 next-token logits after ``steps`` iterations, from the starting state given by ``seed``."""
    if steps < 1:
        raise ValueError("Recurrence depth must be positive")
    torch.manual_seed(seed)
    return model(ids, num_steps=steps, boundary_intervention=intervention).logits[0, -1].float()


@torch.inference_mode()
def generate(model, tokenizer, ids, steps, seed, max_tokens, intervention=None):
    """Greedy continuation (new tokens only) at ``steps`` iterations per token."""
    if steps < 1 or max_tokens < 1 or ids.shape[1] + max_tokens > model.config.block_size:
        raise ValueError("Invalid recurrence depth or generation length")
    torch.manual_seed(seed)
    config = GenerationConfig(
        max_new_tokens=max_tokens, do_sample=False, use_cache=True,
        eos_token_id=model.generation_config.eos_token_id,
        bos_token_id=model.config.bos_token_id, pad_token_id=model.config.pad_token_id,
        stop_strings=["<|end_text|>", "<|end_turn|>"], return_dict_in_generate=True,
    )
    result = model.generate(
        ids, generation_config=config, tokenizer=tokenizer, num_steps=steps,
        past_key_values=HuginnDynamicCache(), boundary_intervention=intervention,
    )
    return result.sequences[0, ids.shape[1]:]
