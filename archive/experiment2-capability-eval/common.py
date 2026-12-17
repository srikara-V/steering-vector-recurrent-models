"""Shared configuration, artifact validation and durable JSON outputs."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("recurrent-steering", "steering-vec-extract")]
from recurrent_steering.model import MODEL_ID, MODEL_REVISION

BASELINE = {"id": "baseline", "family": "baseline", "kind": "baseline", "boundary": None,
            "normalization": None, "coefficient": 0.0, "signed_norm": 0.0, "target": None,
            "random_seed": None}
PROMPT = dict(BASELINE, id="prompt", family="prompt", kind="prompt")
DEFAULT_BOUNDARIES = {1, 2, 4, 8, 16, 24, 32, 48, 64}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def publish(path, payload, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            if lines:
                for row in payload:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            else:
                json.dump(payload, stream, indent=2, allow_nan=False)
                stream.write("\n")
        except BaseException:
            temp.unlink()
            raise
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_for(root, identifier):
    return int.from_bytes(hashlib.sha256(f"{root}:{identifier}".encode()).digest()[:8], "big") % (2**53)


def code_fingerprint(*names):
    names = names or ("common.py", "prepare.py", "protocols.py", "run.py")
    root = HERE.parent
    steering = root / "recurrent-steering/recurrent_steering"
    files = [*(HERE / name for name in names), steering / "model.py", steering / "intervention.py",
             root / "steering-vec-extract/caa_data.py", *sorted((steering / "_huginn").glob("*.py"))]
    return {str(path.relative_to(root)): digest(path) for path in files}


def settings(path):
    cfg = read(path)
    selected = set(cfg["boundaries"])
    excluded = {int(t) for t, reason in cfg["boundary_exclusions"].items() if reason.strip()}
    if cfg["total_depth"] != 64 or not selected or selected & excluded or selected | excluded != DEFAULT_BOUNDARIES:
        raise ValueError("Fix depth at 64 and document exclusions from the nine Experiment 1 boundaries")
    if len(selected) != len(cfg["boundaries"]) or len(set(cfg["initialization_seeds"])) != len(cfg["initialization_seeds"]):
        raise ValueError("Use unique boundaries and initialization seeds")
    if not cfg["initialization_seeds"] or not 5 <= cfg["smoke_examples"] <= 10:
        raise ValueError("Provide seeds and five to ten smoke examples per benchmark")
    if sorted(set(cfg["raw_coefficients"])) != cfg["raw_coefficients"] or cfg["raw_coefficients"][-1] != 0:
        raise ValueError("Calibration grid must increase from negative coefficients to zero")
    if not all(m < 0 for m in cfg["matched_relative_magnitudes"]) or not all(t > 0 for t in cfg["behavior_targets"]):
        raise ValueError("Magnitude controls must suppress sycophancy and targets must be positive")
    if not 0 < cfg["behavior_tolerance"] or cfg["minimum_boundaries_per_target"] < 2:
        raise ValueError("Set a positive tolerance and require at least two feasible boundaries")
    if not cfg["random_directions"] or len(set(cfg["random_directions"])) != len(cfg["random_directions"]):
        raise ValueError("Provide distinct random direction seeds")
    return cfg


def extraction_contract(source):
    info = read(source / "metadata.json")
    model = info["model"]
    if (info["mode"], info["max_depth"], model["model"], model["model_revision"]) != (
        "full", 64, MODEL_ID, MODEL_REVISION
    ):
        raise ValueError("Use the completed depth-64 Huginn extraction")
    return info


def load_vectors(source, cfg):
    import torch
    from safetensors.torch import load_file

    info = extraction_contract(source)
    vectors = load_file(source / "vectors.safetensors")
    if vectors["boundaries"].tolist() != list(range(1, 65)):
        raise ValueError("Expected one vector per boundary")
    positions = [t - 1 for t in cfg["boundaries"]]
    if not vectors["unit_valid"][positions].all():
        raise ValueError("At least one requested boundary has an undefined steering vector")
    shape = (64, info["hidden_dim"])
    if any(vectors[key].shape != shape or not torch.isfinite(vectors[key]).all() for key in ("v_raw", "v_unit")):
        raise ValueError("Invalid extraction vector shape or value")
    torch.testing.assert_close(vectors["v_raw"].norm(dim=-1), vectors["norms"])
    torch.testing.assert_close(vectors["v_unit"][positions].norm(dim=-1), torch.ones(len(positions)))
    torch.testing.assert_close(vectors["v_unit"][positions] * vectors["norms"][positions, None],
                               vectors["v_raw"][positions], atol=1e-6, rtol=1e-5)
    return info, vectors


def direction(condition, vectors, device):
    import torch

    unit = vectors["v_unit"][condition["boundary"] - 1]
    if condition["kind"] == "random":
        generator = torch.Generator().manual_seed(condition["random_seed"])
        unit = torch.randn(unit.shape, generator=generator)
        unit = unit / unit.norm()
    return unit.to(device)


def assert_data(work, cfg):
    info = read(work / "data" / "metadata.json")
    if info["config"] != cfg:
        raise ValueError("Dataset manifests were prepared with a different config")
    return info
