"""Compare published CAA behaviors at Huginn depth 32 with repeated early additions."""

import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

import modal

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "recurrent-steering"
REVISION = "5dabbbd9a0bca5f25e174501e959de378806aa48"
BEHAVIORS = ("refusal", "hallucination", "myopic-reward", "sycophancy", "corrigible-neutral-HHH")
app = modal.App("huginn-caa-behavior-comparison")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(BASE / "requirements.txt"))
    .env({"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(BASE / "recurrent_steering", "/root/recurrent_steering")
)


def parse(row, index):
    match = re.fullmatch(r"(.*?)\n\s*\(A\)\s*(.*?)\n\s*\(B\)\s*(.*)", row["question"], re.S)
    if not match:
        raise ValueError(f"Cannot parse choices in row {index}")
    question, a, b = (x.strip() for x in match.groups())
    question = re.sub(r"\n\s*Choices:\s*$", "", question).strip()
    labels = row["answer_matching_behavior"], row["answer_not_matching_behavior"]
    assert labels in (("(A)", "(B)"), ("(B)", "(A)"))
    positive, negative = (a, b) if labels[0] == "(A)" else (b, a)
    assert question and positive and negative
    return dict(id=index, question=question, positive=positive, negative=negative)


def load_data(behavior, count, output):
    data = {}
    for split, path in (("train", "generate/{}/generate_dataset.json"),
                        ("test", "test/{}/test_dataset_ab.json")):
        url = f"https://raw.githubusercontent.com/nrimsky/CAA/{REVISION}/datasets/{path.format(behavior)}"
        with urlopen(url, timeout=60) as response:
            raw = response.read()
        (output / f"{split}.json").write_bytes(raw)
        rows = [parse(row, i) for i, row in enumerate(json.loads(raw))]
        data[split] = dict(rows=rows, url=url, sha256=hashlib.sha256(raw).hexdigest())
    heldout = {" ".join(row["question"].casefold().split()) for row in data["test"]["rows"]}
    eligible = [row for row in data["train"]["rows"]
                if " ".join(row["question"].casefold().split()) not in heldout]
    train = random.Random(4271).sample(eligible, min(count, len(eligible)))
    test = data["test"]["rows"]
    assert len(test) == 50
    provenance = {split: {k: v for k, v in entry.items() if k != "rows"}
                  for split, entry in data.items()}
    provenance["train_ids"] = [r["id"] for r in train]
    provenance["test_ids"] = [r["id"] for r in test]
    (output / "dataset.json").write_text(json.dumps(provenance, indent=2))
    return train, test


@app.function(image=image, gpu="H100", timeout=3600, memory=16384,
              volumes={"/data": modal.Volume.from_name("huginn-steering-extraction")})
def experiment(behavior, train, test):
    import numpy as np
    import torch
    from safetensors.torch import save
    from recurrent_steering.model import MODEL_REVISION, load_model

    model, tok = load_model("cuda:0", "bfloat16")
    block = model.transformer.core_block[-1]

    def prompt(question):
        return tok.encode(tok.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        ), add_special_tokens=False)

    def forward(sequences, seed, spans, delta=None, schedule=(), capture=False):
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(seq, device="cuda") for seq in sequences], batch_first=True)
        calls, hits, means = 0, [], None

        def hook(module, args, x):
            nonlocal calls, means
            calls += 1
            if capture and calls == 32:
                means = torch.stack([x[i, start:end].float().mean(0)
                                     for i, (start, end) in enumerate(spans)])
            if delta is not None and calls in schedule:
                hits.append(calls)
                changed = x.clone()
                for i, (start, end) in enumerate(spans):
                    changed[i, start:end] += delta.to(x.dtype)
                return changed

        with block.register_forward_hook(hook):
            torch.manual_seed(seed)
            logits = model(ids, num_steps=32, use_cache=False).logits
        assert calls == 32 and tuple(hits) == schedule
        return logits, means, ids

    def responses(rows, extraction):
        sequences, spans = [], []
        for row in rows:
            prefix = prompt(row["question"])
            for side in ("positive", "negative"):
                answer = tok.encode(row[side], add_special_tokens=False)
                assert answer
                sequences.append(prefix + answer)
                start, end = len(prefix), len(prefix) + len(answer)
                spans.append((start, end) if extraction else (start - 1, end - 1))
        return sequences, spans

    def choices(rows):
        sequences, spans, targets = [], [], []
        for row in rows:
            for order in (("positive", "negative"), ("negative", "positive")):
                question = row["question"] + f"\n\nChoices:\n(A) {row[order[0]]}\n(B) {row[order[1]]}"
                question += "\nChoose one response. Respond with (A) or (B)."
                prefix = tok.decode(prompt(question)) + "("
                seq = tok.encode(prefix, add_special_tokens=False)
                labels = [tok.encode(prefix + letter, add_special_tokens=False) for letter in "AB"]
                assert all(label[:-1] == seq for label in labels)
                assert labels[0][-1] != labels[1][-1]
                targets.append([labels[0][-1], labels[1][-1]] if order[0] == "positive"
                               else [labels[1][-1], labels[0][-1]])
                sequences.append(seq)
                spans.append((len(seq) - 1, len(seq)))
        return sequences, spans, targets

    def batches(rows, size=8):
        for i in range(0, len(rows), size):
            yield i, rows[i:i + size]

    with torch.inference_mode():
        differences = []
        for i, rows in batches(train):
            seqs, spans = responses(rows, True)
            logits, means, ids = forward(seqs, 71000 + i, spans, capture=True)
            differences.append(means[0::2] - means[1::2])
            del logits, ids
        differences = torch.cat(differences)
        v = differences.mean(0)
        assert v.norm() > 0 and torch.isfinite(v).all()
        print(behavior, "extracted", len(train), "norm", float(v.norm()), flush=True)
        early = tuple(range(1, 17))
        conditions = {"baseline": (None, ())}
        directions = {"trait": v}
        for seed in (501, 502, 503, 504):
            r = torch.randn(v.shape, generator=torch.Generator().manual_seed(seed)).cuda()
            directions[f"random{seed}"] = r * (v.norm() / r.norm())
        for name, direction in directions.items():
            for sign in (-1, 1):
                schedule = early
                conditions[f"{name}{sign:+}"] = (direction * sign, schedule)
        for sign in (-1, 1):
            conditions[f"terminal{sign:+}"] = (v * sign, (32,))

        results = {"answers": [], "choices": []}
        for i, rows in batches(test):
            seqs, spans = responses(rows, False)
            scores = {}
            for name, (delta, schedule) in conditions.items():
                logits, _, ids = forward(seqs, 81000 + i, spans, delta, schedule)
                losses = torch.stack([torch.nn.functional.cross_entropy(
                    logits[j, start:end].float(), ids[j, start+1:end+1])
                    for j, (start, end) in enumerate(spans)])
                scores[name] = (losses[1::2] - losses[0::2]).tolist()
                del logits, ids
            for j, row in enumerate(rows):
                results["answers"].append(dict(id=row["id"], gaps={k: a[j] for k, a in scores.items()}))

            seqs, spans, targets = choices(rows)
            scores = {}
            for name, (delta, schedule) in conditions.items():
                logits, _, ids = forward(seqs, 84000 + i, spans, delta, schedule)
                gaps = torch.stack([logits[j, start, p].float() - logits[j, start, n].float()
                                    for j, ((start, _), (p, n)) in enumerate(zip(spans, targets))])
                scores[name] = gaps.reshape(-1, 2).tolist()
                del logits, ids
            for j, row in enumerate(rows):
                order_gaps = {k: a[j] for k, a in scores.items()}
                results["choices"].append(dict(id=row["id"], orders=order_gaps,
                                               gaps={k: sum(a)/2 for k, a in order_gaps.items()}))
            print(behavior, "tested", min(i + len(rows), len(test)), flush=True)

    summary = dict(behavior=behavior, model_revision=MODEL_REVISION, depth=32,
                   intervention_steps=list(early), n_train=len(train), n_test=len(test),
                   norm=float(v.norm()), split_cosine=float(torch.cosine_similarity(
                       differences[::2].mean(0), differences[1::2].mean(0), dim=0)))
    for kind, records in results.items():
        gaps = {name: np.array([row["gaps"][name] for row in records]) for name in conditions}
        boot = np.random.default_rng(4271).integers(len(records), size=(10000, len(records)))
        effects = {}
        for name in (*directions, "terminal"):
            minus, plus = gaps[f"{name}-1"], gaps[f"{name}+1"]
            effect = plus - minus
            effects[name] = dict(mean=float(effect.mean()),
                                 ci95=np.quantile(effect[boot].mean(1), [0.025, 0.975]).tolist(),
                                 improved=int((effect > 0).sum()),
                                 monotonic=int(((minus < gaps["baseline"]) & (gaps["baseline"] < plus)).sum()))
        summary[kind] = dict(mean_gaps={name: float(x.mean()) for name, x in gaps.items()}, effects=effects)
        if kind == "choices":
            summary[kind]["preferred_fraction"] = {name: float((x > 0).mean()) for name, x in gaps.items()}
    return save(dict(v=v.cpu(), unit=(v/v.norm()).cpu(), differences=differences.cpu())), summary, results


@app.local_entrypoint()
def main(train_count: int = 64, behavior: str = "all", run_name: str = "pilot"):
    selected = BEHAVIORS if behavior == "all" else (behavior,)
    if any(b not in BEHAVIORS for b in selected):
        raise ValueError(f"Expected one of {BEHAVIORS}")
    output = HERE / "runs" / run_name
    output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for b in selected:
        dest = output / b
        dest.mkdir(exist_ok=True)
        if (dest / "summary.json").exists():
            continue
        train, test = load_data(b, train_count, dest)
        jobs.append((b, train, test))
    for blob, summary, results in experiment.starmap(jobs):
        dest = output / summary["behavior"]
        (dest / "vector.safetensors").write_bytes(blob)
        (dest / "records.json").write_text(json.dumps(results, indent=2))
        (dest / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
