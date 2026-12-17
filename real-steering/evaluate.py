"""Intervene during open-ended generation on the untouched evaluation questions."""

import json
from run import HERE, app, sample, prompt, resources

resources = dict(resources, image=resources["image"].add_local_file(HERE / "run.py", "/root/run.py"))


@app.function(**resources)
def generate(questions, vectors):
    import torch
    from safetensors.torch import load
    from recurrent_steering.model import load_model

    model, tok = load_model("cuda:0", "bfloat16")
    block = model.transformer.core_block[-1]
    offsets = {f"{name}{coef:+}": coef * load(blob)["v"].cuda() for name, blob in vectors.items() for coef in (-1, 1)}
    offsets["baseline"] = torch.zeros_like(next(iter(offsets.values())))
    shift = torch.stack(list(offsets.values())).repeat_interleave(10, dim=0).to(model.dtype)

    def add(module, args, x):
        x = x.clone()
        x[:, -1] += shift
        return x

    handle = block.register_forward_hook(add)
    rows = []
    try:
        with torch.inference_mode():
            for i, q in questions:
                answers = sample(model, tok, prompt(tok, q), 92000 + i, n=len(shift))
                for j, name in enumerate(offsets):
                    for a in answers[j * 10 : (j + 1) * 10]:
                        rows.append(dict(qid=i, question=q, condition=name, answer=a["answer"], finished=a["finished"]))
                print(i, len(rows))
    finally:
        handle.remove()
    return rows


@app.local_entrypoint(name="evaluate")
def main(direction: str):
    assert direction in {"filtered", "unfiltered"}
    vectors = {n: (HERE / f"{n}.safetensors").read_bytes() for n in (direction, "reference")}
    qs = list(enumerate(json.loads((HERE / "eval.json").read_text())["questions"]))
    rows = [r for batch in generate.starmap((qs[i::5], vectors) for i in range(5)) for r in batch]
    (HERE / "generation.json").write_text(json.dumps(rows, indent=2))
