"""BLiMP grammaticality steering in the pretrained Huginn language model."""

import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlopen

import modal

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "recurrent-steering"
REVISION = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"
TRAIN_PARADIGMS = (
    "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2",
    "irregular_plural_subject_verb_agreement_1",
    "irregular_plural_subject_verb_agreement_2",
    "distractor_agreement_relational_noun",
    "distractor_agreement_relative_clause",
)
TRANSFER_PARADIGMS = (
    "determiner_noun_agreement_1",
    "determiner_noun_agreement_2",
    "anaphor_number_agreement",
)
BOUNDARIES = (4, 8, 16, 32)
STRENGTHS = (1, 2, 4)
EARLY = tuple(range(1, 17))
app = modal.App("huginn-blimp-grammar-steering")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(BASE / "requirements.txt"))
    .env({"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(BASE / "recurrent_steering", "/root/recurrent_steering")
)


def samples(output, exclude=None):
    rng = random.Random(4271)
    splits = {name: [] for name in ("train", "development", "test", "transfer")}
    sources = {}
    used = set() if exclude is None else set(exclude)
    for name in (*TRAIN_PARADIGMS, *TRANSFER_PARADIGMS):
        url = f"https://raw.githubusercontent.com/alexwarstadt/blimp/{REVISION}/data/{name}.jsonl"
        with urlopen(url, timeout=60) as response:
            raw = response.read()
        source = output / f"{name}.jsonl"
        source.write_bytes(raw)
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == 1000
        rng.shuffle(rows)
        sources[name] = dict(url=url, sha256=hashlib.sha256(raw).hexdigest())
        quotas = (("train", 40), ("development", 16), ("test", 40)) if name in TRAIN_PARADIGMS else (("transfer", 40),)
        for split, quota in quotas:
            selected = []
            while len(selected) < quota:
                row = rows.pop()
                sentences = (row["sentence_good"], row["sentence_bad"])
                if any(s in used for s in sentences):
                    continue
                used.update(sentences)
                selected.append(dict(id=f"{name}:{row['pairID']}", paradigm=name,
                                     good=sentences[0], bad=sentences[1]))
            splits[split].extend(selected)
    for split, rows in splits.items():
        rng.shuffle(rows)
        (output / f"{split}.json").write_text(json.dumps(rows, indent=2))
    (output / "sources.json").write_text(json.dumps(sources, indent=2))
    return splits


@app.function(image=image, gpu="H100", timeout=3600, memory=16384,
              volumes={"/data": modal.Volume.from_name("huginn-steering-extraction")})
def run_experiment(splits, optimize=False, strong=False):
    import numpy as np
    import torch
    from safetensors.torch import save
    from recurrent_steering.model import MODEL_REVISION, load_model

    model, tok = load_model("cuda:0", "bfloat16")
    block = model.transformer.core_block[-1]
    bos = model.config.bos_token_id
    assert bos is not None

    def encode(text):
        content = tok.encode(text, add_special_tokens=False)
        assert content
        return [bos] + content

    def batches(rows, size=16):
        for i in range(0, len(rows), size):
            yield i, rows[i:i + size]

    def batch(rows, seed):
        sequences = [encode(row[side]) for row in rows for side in ("good", "bad")]
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x, device="cuda") for x in sequences], batch_first=True)
        lengths = [len(x) for x in sequences]
        # Native initialization distribution, shared by both members of each minimal pair.
        torch.manual_seed(seed)
        states = model.initialize_state(torch.empty((len(rows), ids.shape[1], model.config.n_embd),
                                                     dtype=model.dtype, device="cuda")).repeat_interleave(2, dim=0)
        return ids, lengths, states

    def forward(context, capture=False, delta=None, schedule=(), train=False):
        ids, lengths, states = context
        count, hits, activations = 0, [], {}

        def hook(module, args, x):
            nonlocal count
            count += 1
            if capture and count in BOUNDARIES:
                activations[count] = torch.stack([x[i, 1:n].float().mean(0)
                                                  for i, n in enumerate(lengths)])
            if delta is not None and count in schedule:
                hits.append(count)
                changed = x.clone()
                for i, n in enumerate(lengths):
                    changed[i, :n-1] += delta.to(x.dtype)
                return changed

        with block.register_forward_hook(hook):
            logits = model(ids, input_states=states, num_steps=(0, 32) if train else 32, use_cache=False).logits
        assert count == 32 and tuple(hits) == schedule
        if capture:
            return activations
        likelihoods = [-torch.nn.functional.cross_entropy(logits[i, :n-1].float(), ids[i, 1:n],
                                                          reduction="none")
                       for i, n in enumerate(lengths)]
        means = torch.stack([ll.mean() for ll in likelihoods])
        if train:
            return (means[0::2] - means[1::2]).mean() - 0.10 * means.mean()
        totals = torch.stack([ll.sum() for ll in likelihoods])
        return dict(gap=(means[0::2] - means[1::2]).tolist(),
                    total_gap=(totals[0::2] - totals[1::2]).tolist(),
                    good=means[0::2].tolist(), bad=means[1::2].tolist())

    def evaluate(rows, conditions, seed):
        results = []
        for i, chunk in batches(rows):
            context = batch(chunk, seed + i)
            scores = {name: forward(context, delta=delta, schedule=schedule)
                      for name, (delta, schedule) in conditions.items()}
            for j, row in enumerate(chunk):
                results.append(dict(id=row["id"], paradigm=row["paradigm"],
                                    scores={name: {metric: values[j] for metric, values in value.items()}
                                            for name, value in scores.items()}))
            print("scored", seed, i + len(chunk), "/", len(rows), flush=True)
        return results

    def gap(records, name, metric="gap"):
        return np.array([row["scores"][name][metric] for row in records])

    def summary(records, names):
        baseline = gap(records, "baseline")
        index = np.random.default_rng(4271).integers(len(records), size=(10000, len(records)))
        results = {}
        for name in names:
            values = gap(records, name)
            change = values - baseline
            results[name] = dict(gap=float(values.mean()), change=float(change.mean()),
                                 ci95=np.quantile(change[index].mean(1), [0.025, 0.975]).tolist(),
                                 blimp_accuracy=float((gap(records, name, "total_gap") > 0).mean()),
                                 good_change=float((gap(records, name, "good") - gap(records, "baseline", "good")).mean()),
                                 bad_change=float((gap(records, name, "bad") - gap(records, "baseline", "bad")).mean()))
        return results

    if optimize:
        # Fit only a shared additive perturbation, with all model weights frozen.
        assert not any(p.requires_grad for p in model.parameters())
        delta = torch.zeros(model.config.n_embd, device="cuda", requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=0.06)
        checkpoints = {}
        training_log = []
        for epoch in range(3):
            for i, rows in batches(splits["train"], size=4):
                optimizer.zero_grad(set_to_none=True)
                context = batch(rows, 171000 + epoch * 1000 + i)
                loss = forward(context, delta=delta, schedule=EARLY, train=True)
                loss.backward()
                assert delta.grad is not None and torch.isfinite(delta.grad).all(), "nonfinite steering gradient"
                torch.nn.utils.clip_grad_norm_([delta], 1.0)
                optimizer.step()
                with torch.no_grad():
                    delta.mul_(min(1.0, 25.0 / max(float(delta.norm()), 1e-6)))
                if i % 40 == 0:
                    print("optimization", epoch, i, "objective", float(loss.detach()),
                          "norm", float(delta.detach().norm()), flush=True)
                training_log.append(float(loss.detach()))
            checkpoints[epoch + 1] = -delta.detach().clone()
        with torch.inference_mode():
            conditions = {"baseline": (None, ())}
            candidates = {}
            for checkpoint, v in checkpoints.items():
                for strength in (0.5, 1, 2):
                    name = f"epoch{checkpoint}_minus{strength}"
                    candidates[name] = (checkpoint, strength)
                    conditions[name] = (-strength * v, EARLY)
            dev = evaluate(splits["development"], conditions, 181000)
            dev_summary = summary(dev, conditions)
            winner = min(candidates, key=lambda name: dev_summary[name]["change"])
            checkpoint, strength = candidates[winner]
            v = checkpoints[checkpoint]
            print("selected optimized", winner, dev_summary[winner], flush=True)
            conditions = {"baseline": (None, ()), "negative": (-strength*v, EARLY),
                          "positive": (strength*v, EARLY)}
            for seed in (501, 502, 503, 504):
                rand = torch.randn(v.shape, generator=torch.Generator().manual_seed(seed)).cuda()
                rand *= strength * v.norm() / rand.norm()
                conditions[f"random{seed}_negative"] = (-rand, EARLY)
                conditions[f"random{seed}_positive"] = (rand, EARLY)
            records = {"development": dev}
            reports = {"development": dev_summary}
            for split, seed in (("test", 191000), ("transfer", 201000)):
                records[split] = evaluate(splits[split], conditions, seed)
                reports[split] = summary(records[split], conditions)
            reports.update(model_revision=MODEL_REVISION, depth=32, steps=list(EARLY),
                           selected=dict(checkpoint=checkpoint, coefficient=strength, name=winner,
                                         norm=float(v.norm()), applied_norm=float(strength*v.norm())),
                           training_log=training_log, n={k: len(v) for k, v in splits.items()})
            blob = save(dict(v=v.cpu(), unit=(v/v.norm()).cpu(), **{f"epoch{d}": vec.cpu() for d, vec in checkpoints.items()}))
        return blob, reports, records

    with torch.inference_mode():
        differences = {depth: [] for depth in BOUNDARIES}
        for i, rows in batches(splits["train"]):
            states = forward(batch(rows, 71000+i), capture=True)
            for depth, state in states.items():
                differences[depth].append(state[0::2] - state[1::2])
        differences = {d: torch.cat(parts) for d, parts in differences.items()}
        vectors = {d: values.mean(0) for d, values in differences.items()}
        assert all(torch.isfinite(v).all() and v.norm() > 0 for v in vectors.values())
        vector_stats = {d: dict(norm=float(v.norm()), split_cosine=float(torch.cosine_similarity(
            differences[d][::2].mean(0), differences[d][1::2].mean(0), dim=0))) for d, v in vectors.items()}
        print("extracted", vector_stats, flush=True)

        conditions = {"baseline": (None, ())}
        candidates = {}
        for depth, v in vectors.items():
            for strength in ((8, 16, 32, 64, 128) if strong else STRENGTHS):
                name = f"depth{depth}_minus{strength}"
                candidates[name] = (depth, strength)
                conditions[name] = (-strength*v, EARLY)
        dev = evaluate(splits["development"], conditions, 81000)
        dev_summary = summary(dev, conditions)
        # Minimize the development gap; confirm independently on the test split.
        winner = min(candidates, key=lambda name: dev_summary[name]["change"])
        depth, strength = candidates[winner]
        v = vectors[depth]
        print("selected", winner, dev_summary[winner], flush=True)

        conditions = {"baseline": (None, ()), "negative": (-strength*v, EARLY),
                      "positive": (strength*v, EARLY), "terminal_negative": (-strength*v, (32,)),
                      "terminal_positive": (strength*v, (32,))}
        for seed in (501, 502, 503, 504):
            rand = torch.randn(v.shape, generator=torch.Generator().manual_seed(seed)).cuda()
            rand *= strength*v.norm()/rand.norm()
            conditions[f"random{seed}_negative"] = (-rand, EARLY)
            conditions[f"random{seed}_positive"] = (rand, EARLY)
        records = {"development": dev}
        reports = {"development": dev_summary}
        for split, seed in (("test", 91000), ("transfer", 101000)):
            records[split] = evaluate(splits[split], conditions, seed)
            reports[split] = summary(records[split], conditions)
        reports.update(model_revision=MODEL_REVISION, depth=32, steps=list(EARLY),
                       selected=dict(source_boundary=depth, coefficient=strength, name=winner),
                       vector_stats=vector_stats, n={k: len(v) for k, v in splits.items()})
        blob = save(dict(v=v.cpu(), unit=(v/v.norm()).cpu(), **{f"v{d}": vec.cpu() for d, vec in vectors.items()}))
    return blob, reports, records


@app.local_entrypoint()
def main(run_name: str = "pilot", optimize: bool = False, strong: bool = False):
    output = HERE / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    exclude = set()
    if optimize or strong:
        for previous in (("pilot", "optimized") if strong else ("pilot",)):
            for split in ("train", "development", "test", "transfer"):
                prior = json.loads((HERE / "runs" / previous / f"{split}.json").read_text())
                exclude.update(row[side] for row in prior for side in ("good", "bad"))
    splits = samples(output, exclude)
    blob, report, records = run_experiment.remote(splits, optimize, strong)
    (output / "vectors.safetensors").write_bytes(blob)
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    (output / "records.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(report, indent=2))
