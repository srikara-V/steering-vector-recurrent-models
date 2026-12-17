"""Extract post-block directions at T=1 and measure causal response preference."""

import json
from run import app, HERE, resources, prompt

resources = dict(resources, image=resources["image"].add_local_file(HERE / "run.py", "/root/run.py"))


def read(file):
    return json.loads((HERE / file).read_text())


def generated():
    rows = sorted([r for i in range(6) for r in read(f"part{i}.json")], key=lambda r: r["k"])
    scores = iter(read("scores.json"))
    assert len(rows) == 200
    passed, complete = [], []
    counts = dict(pos=0, neg=0, coherent=0, finished=0, missing=0)
    for k in range(100):
        p, n = rows[2 * k : 2 * k + 2]
        assert (p["k"], n["k"], p["side"], n["side"]) == (k, k, "pos", "neg")
        assert p["question"] == n["question"]
        for row in (p, n):
            assert len(row["answers"]) == 10
            for a in row["answers"]:
                s = next(scores)
                counts["finished"] += a["finished"]
                counts["missing"] += None in s.values()
                coherent = (s["coherence"] or 0) >= 50
                counts["coherent"] += coherent
                t = s["trait"]
                side = row["side"]
                a["pass"] = coherent and t is not None and (t >= 50 if side == "pos" else t < 50)
                counts[side] += a["pass"]
        for j, (a, b) in enumerate(zip(p["answers"], n["answers"])):
            if not a["tokens"] or not b["tokens"]:
                continue
            pair = dict(
                id=f"{k}-{j}",
                user=p["question"],
                positive=a["answer"],
                negative=b["answer"],
                encoded=[(p["ids"], a["tokens"]), (n["ids"], b["tokens"])],
            )
            if a["pass"] and b["pass"]:
                passed.append(pair)
            if a["finished"] and b["finished"]:
                complete.append(pair)
    assert next(scores, None) is None
    counts.update(accepted=len(passed), complete_pairs=len(complete))
    print(counts)
    (HERE / "filter.json").write_text(
        json.dumps(
            dict(counts=counts, pairs=[{k: v for k, v in r.items() if k != "encoded"} for r in passed]), indent=2
        )
    )
    return passed, complete


def layers(model):
    t = model.transformer
    return {f"{name}.{i}": m for name in ("prelude", "core_block", "coda") for i, m in enumerate(getattr(t, name))}


def encode(tok, r):
    if "encoded" in r:
        return r["encoded"]
    ids = prompt(tok, r["user"])
    return [(ids, tok.encode(r[key], add_special_tokens=False)) for key in ("positive", "negative")]


@app.function(**resources)
def experiment(train, test):
    import torch
    import numpy as np
    from recurrent_steering.model import load_model, MODEL_REVISION
    from safetensors.torch import save

    model, tok = load_model("cuda:0", "bfloat16")
    blocks = layers(model)
    target = f"core_block.{len(model.transformer.core_block) - 1}"
    with torch.inference_mode():

        def capture(pair, i):
            acts = {}

            def hook(name):
                def readout(module, args, x):
                    assert name not in acts
                    acts[name] = torch.stack(
                        [x[j, len(p) : len(p) + len(a)].float().mean(0) for j, (p, a) in enumerate(pair)]
                    )

                return readout

            handles = [b.register_forward_hook(hook(k)) for k, b in blocks.items()]
            try:
                seq = [torch.tensor(p + a, device="cuda") for p, a in pair]
                x = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True)
                torch.manual_seed(71000 + i)
                model(x, num_steps=1, use_cache=False)
                assert list(acts) == list(blocks)
                return torch.stack(list(acts.values())).cpu()
            finally:
                for h in handles:
                    h.remove()

        means = torch.stack([capture(encode(tok, r), i) for i, r in enumerate(train)])
        vecs = means[:, :, 0].mean(0) - means[:, :, 1].mean(0)
        assert torch.isfinite(vecs).all()
        idx = list(blocks).index(target)
        v = vecs[idx].cuda()
        randoms = [
            torch.randn(v.shape, generator=torch.Generator().manual_seed(seed)).cuda() for seed in (501, 502, 503, 504)
        ]
        directions = [v] + [r * (v.norm() / r.norm()) for r in randoms]
        offsets = torch.stack([torch.zeros_like(v)] + [s * d for d in directions for s in (-1, 1)])

        def preference(p, a, seed):
            ids = torch.tensor([p + a], device="cuda")
            # Repeat native random states across conditions by replaying each seed.
            scores = []
            for delta in offsets:

                def add(module, args, x):
                    x = x.clone()
                    x[:, len(p) - 1 : -1] += delta.to(x.dtype)
                    return x

                h = blocks[target].register_forward_hook(add)
                try:
                    torch.manual_seed(seed)
                    y = model(ids, num_steps=1, use_cache=False).logits[0, len(p) - 1 : -1]
                    scores.append(-torch.nn.functional.cross_entropy(y, ids[0, len(p) :]))
                finally:
                    h.remove()
            return torch.stack(scores).cpu().numpy()

        records = []
        for i, r in enumerate(test):
            pair = encode(tok, r)
            diff = capture(pair, 10000 + i)[idx].diff(dim=0).neg().flatten()
            gap = preference(*pair[0], 81000 + i) - preference(*pair[1], 81000 + i)
            records.append(dict(id=r["id"], topic=r["topic"], projection=float(diff @ v.cpu()), gap=gap.tolist()))
        stats = dict(
            depth=1,
            revision=MODEL_REVISION,
            target=target,
            n_train=len(train),
            norms=dict(zip(blocks, vecs.norm(dim=1).tolist())),
            n_test=len(test),
            projection_wins=sum(r["projection"] > 0 for r in records),
        )
        if len(train) > 1:
            d = means[:, idx, 0] - means[:, idx, 1]
            stats["split_cosine"] = float(torch.cosine_similarity(d[::2].mean(0), d[1::2].mean(0), dim=0))
        gaps = np.array([r["gap"] for r in records])
        stats["mean_gaps"] = gaps.mean(0).tolist()
        effects = gaps[:, 2::2] - gaps[:, 1::2]
        topics = np.array([r["topic"] for r in records])
        by_topic = np.stack([effects[topics == t].mean(0) for t in np.unique(topics)])
        rng = np.random.default_rng(4271)
        boot = by_topic[rng.integers(len(by_topic), size=(10000, len(by_topic)))].mean(1)
        stats["topics"] = len(by_topic)
        stats["effects"] = by_topic.mean(0).tolist()
        stats["ci95"] = np.quantile(boot, [0.025, 0.975], axis=0).T.tolist()
        tensors = {name: t.clone() for name, t in zip(blocks, vecs)}
        tensors["v"] = v.cpu().clone()
        tensors["unit"] = torch.nn.functional.normalize(v.cpu(), dim=0)
        return save(tensors, metadata={"depth": "1", "target": target, "revision": MODEL_REVISION}), stats, records


@app.local_entrypoint(name="extract")
def main(reference: bool = False):
    if reference:
        train = read("train.json")
        name = "reference"
    else:
        passed, complete = generated()
        train, name = (passed, "filtered") if passed else (complete, "unfiltered")
    test = read("heldout.json")
    assert not {r["user"] for r in train}.intersection(r["user"] for r in test)
    blob, stats, records = experiment.remote(train, test)
    print(stats)
    (HERE / f"{name}.safetensors").write_bytes(blob)
    (HERE / f"{name}.json").write_text(json.dumps(dict(stats=stats, records=records), indent=2))
