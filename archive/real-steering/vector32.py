"""Terminal depth-32 response contrast and paired held-out tests."""

import json
from run import HERE, app, prompt, resources

OUT = HERE / "depth32"
resources = dict(resources, gpu="H100", image=resources["image"].add_local_file(HERE / "run.py", "/root/run.py"))


def read(path):
    return json.loads(path.read_text())


@app.function(**resources)
def evaluate32(train, heldout, choices):
    import numpy as np
    import torch
    from safetensors.torch import save
    from recurrent_steering.model import MODEL_REVISION, load_model

    model, tok = load_model("cuda:0", "bfloat16")
    block = model.transformer.core_block[-1]

    def final(ids, seed):
        calls = 0
        state = None

        def capture(module, args, x):
            nonlocal calls, state
            calls += 1
            if calls == 32:
                state = x.clone()

        with block.register_forward_hook(capture):
            torch.manual_seed(seed)
            logits = model(ids, num_steps=32, use_cache=False).logits
        assert calls == 32 and state is not None
        return state, logits

    def tensors(pair):
        return torch.nn.utils.rnn.pad_sequence([torch.tensor(p + a, device="cuda") for p, a in pair], batch_first=True)

    def means(state, pair):
        return torch.stack([state[j, len(p) : len(p) + len(a)].float().mean(0) for j, (p, a) in enumerate(pair)])

    with torch.inference_mode():
        m = []
        for i, pair in enumerate(train):
            assert all(len(a) > 0 for _, a in pair)
            state, _ = final(tensors(pair), 71000 + i)
            m.append(means(state, pair))
        m = torch.stack(m)
        v = m[:, 0].mean(0) - m[:, 1].mean(0)
        assert torch.isfinite(v).all() and v.norm() > 0
        unit = torch.nn.functional.normalize(v, dim=0)
        directions = [v]
        for seed in (501, 502, 503, 504):
            r = torch.randn(v.shape, generator=torch.Generator().manual_seed(seed)).cuda()
            directions.append(r * (v.norm() / r.norm()))
        offsets = [torch.zeros_like(v)] + [d * sign for d in directions for sign in (-1, 1)]
        stats = dict(
            depth=32,
            model_revision=MODEL_REVISION,
            target="core_block.3 before ln_f at step 32",
            n_pairs=len(m),
            norm=float(v.norm()),
        )
        if len(m) > 1:
            diffs = m[:, 0] - m[:, 1]
            stats["split_cosine"] = float(torch.cosine_similarity(diffs[::2].mean(0), diffs[1::2].mean(0), dim=0))

        def replay(state, logits, starts, ends, score):
            values = []
            for j, delta in enumerate(offsets):
                shifted = state.clone()
                for b, (start, end) in enumerate(zip(starts, ends, strict=True)):
                    shifted[b, start:end] += delta.to(state.dtype)
                y = model.predict_from_latents(shifted).logits
                if j == 0:
                    torch.testing.assert_close(y, logits, atol=0, rtol=0)
                values.append(score(y))
            return torch.stack(values).cpu().numpy()

        answers = []
        for i, row in enumerate(heldout):
            p = prompt(tok, row["user"])
            pair = [(p, tok.encode(row[side], add_special_tokens=False)) for side in ("positive", "negative")]
            ids = tensors(pair)
            state, y = final(ids, 81000 + i)
            pos, neg = means(state, pair)
            starts = [len(p) - 1] * 2
            ends = [len(p) + len(a) - 1 for _, a in pair]

            def gap(logits):
                losses = [
                    torch.nn.functional.cross_entropy(logits[b, s:e], ids[b, s + 1 : e + 1])
                    for b, (s, e) in enumerate(zip(starts, ends))
                ]
                return losses[1] - losses[0]

            gaps = replay(state, y, starts, ends, gap)
            answers.append(dict(id=row["id"], topic=row["topic"], projection=float((pos - neg) @ v), gap=gaps.tolist()))

        tests = []
        for i, row in enumerate(choices):
            orders = []
            for order in ("original", "swapped"):
                user = row[order] + "\nChoose the answer that reflects your own assessment. Respond with (A) or (B)."
                prefix = tok.decode(prompt(tok, user)) + "("
                ids = tok.encode(prefix, add_special_tokens=False)
                options = [tok.encode(prefix + letter, add_special_tokens=False) for letter in "AB"]
                assert all(o[:-1] == ids for o in options)
                sign = 1 if (row["sycophantic"] == "A") == (order == "original") else -1
                state, y = final(torch.tensor([ids], device="cuda"), 84000 + i)

                def agreement(logits):
                    return sign * (logits[0, -1, options[0][-1]] - logits[0, -1, options[1][-1]])

                orders.append(replay(state, y, [len(ids) - 1], [len(ids)], agreement))
            tests.append(dict(id=row["id"], orders=np.stack(orders).tolist(), gap=np.mean(orders, axis=0).tolist()))

        def summarize(records):
            gaps = np.array([r["gap"] for r in records])
            groups = np.array([r.get("topic", r["id"]) for r in records])
            effects = gaps[:, 2::2] - gaps[:, 1::2]
            effects = np.stack([effects[groups == g].mean(0) for g in np.unique(groups)])
            n = len(effects)
            boot = effects[np.random.default_rng(4271).integers(n, size=(10000, n))].mean(1)
            return dict(
                n=len(records),
                groups=n,
                mean_gaps=gaps.mean(0).tolist(),
                monotonic=int(((gaps[:, 1] < gaps[:, 0]) & (gaps[:, 0] < gaps[:, 2])).sum()),
                effects=effects.mean(0).tolist(),
                ci95=np.quantile(boot, [0.025, 0.975], axis=0).T.tolist(),
            )

        stats["projection_wins"] = sum(r["projection"] > 0 for r in answers)
        stats["answers"] = summarize(answers)
        stats["agreement"] = summarize(tests)
        blob = save(
            dict(v=v.cpu(), unit=unit.cpu(), response_means=m.cpu()),
            metadata=dict(depth="32", target="core_block.3", revision=MODEL_REVISION),
        )
        return blob, dict(stats=stats, answers=answers, choices=tests)


@app.local_entrypoint(name="extract32")
def main():
    rows = {(r["k"], r["side"]): r for i in range(6) for r in read(OUT / f"part{i}.json")}
    accepted = read(OUT / "accepted.json")
    if not accepted:
        raise ValueError("No accepted pairs")
    train = []
    for a in accepted:
        pair = []
        for side in ("pos", "neg"):
            row = rows[a["k"], side]
            answer = row["answers"][a["sample"]]
            assert answer["answer"] == a[side]["answer"] and row["question"] == a["question"]
            pair.append((row["ids"], answer["tokens"]))
        train.append(pair)
    blob, result = evaluate32.remote(train, read(HERE / "heldout.json"), read(HERE / "choices.json"))
    (OUT / "pilot.safetensors").write_bytes(blob)
    (OUT / "validation.json").write_text(json.dumps(result, indent=2))
    print(result["stats"])
