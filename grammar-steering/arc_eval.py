"""Full-test ARC capability at the grammar experiment's generation interventions."""

import json
from pathlib import Path
import modal
import persona as p

app = modal.App("huginn-grammar-arc")
HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "arc"
REV = "210d026faf9955653af8916fad021475a3f00453"
SHARDS = 8
resources = dict(
    p.resources,
    image=p.image.add_local_file(HERE / "persona.py", "/root/persona.py").add_local_file(
        HERE / "powered.py", "/root/powered.py"
    ),
)


def dataset():
    from urllib.request import urlopen
    import pyarrow.parquet as pq

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, count in [("Easy", 2376), ("Challenge", 1172)]:
        path = OUT / f"{split}.parquet"
        if not path.exists():
            url = (
                f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{REV}/ARC-{split}/test-00000-of-00001.parquet"
            )
            path.write_bytes(urlopen(url, timeout=60).read())
        data = pq.read_table(path).to_pylist()
        assert len(data) == len({r["id"] for r in data}) == count
        for r in data:
            choices = r["choices"]
            rows.append(
                dict(
                    split=split,
                    id=r["id"],
                    question=r["question"],
                    choices=choices["text"],
                    gold=choices["label"].index(r["answerKey"]),
                )
            )
    return rows


def interventions(blob, old):
    import torch
    from powered import schedules

    settings = schedules(blob, old)
    prev = p.directions(old)["step"]
    new = p.directions(blob)["step"]
    for end in (16, 24):
        for name, d, n in [("old", prev, 20), ("new", new, 160)]:

            def put(key, x):
                x[end:] = 0
                settings[key] = x

            if end == 16 and name == "old":
                put("old16", -n * d)
            put(f"{name}_plus{end}", n * d)
            for seed in (501, 502, 503):
                if end == 24 and name == "old" and seed == 501:
                    continue
                perm = torch.randperm(d.shape[1], generator=torch.Generator().manual_seed(seed))
                put(f"{name}_{end}_{seed}", -n * d[:, perm])
    assert len(settings) == 35
    for name, x in settings.items():
        if name == "base":
            assert not x.any()
        else:
            norms = x.norm(dim=1)
            assert (norms[:16] > 0).all() and (norms[16:].eq(0).all() or norms[16:].gt(0).all())
    return settings


@app.function(**resources)
def score(shard, rows, blob, old, audit=False, strong=False):
    import torch
    from recurrent_steering.model import load_model, MODEL_REVISION
    from collections import defaultdict

    model, tok = load_model("cuda:0", "bfloat16")
    settings = p.strong_schedules(blob, old) if strong else interventions(blob, old)
    delta = torch.stack(list(settings.values()), 1).to(model.dtype)
    K = len(settings)
    block = model.transformer.core_block[-1]
    groups = defaultdict(list)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    for i, r in enumerate(rows):
        q = f"Question: {r['question']}\nAnswer:"
        prefix = encode(q)
        answers = []
        for choice in r["choices"]:
            ids = encode(q + " " + choice)
            assert ids[: len(prefix)] == prefix and len(ids) > len(prefix)
            answers.append(ids[len(prefix) :])
        groups[len(prefix) - 1].append((i, prefix, answers))
    # Split equal-length prompt groups into balanced work units.
    bins = [[] for _ in range(SHARDS)]
    costs = [0] * SHARDS
    work = []
    for length, group in groups.items():
        for start in range(0, len(group), 48):
            part = group[start : start + 48]
            work.append((sum(len(a) for _, _, al in part for a in al), length, part))
    for cost, length, part in sorted(work, key=lambda t: -t[0]):
        j = costs.index(min(costs))
        bins[j].append((length, part))
        costs[j] += cost
    print("shard", shard, "costs", costs, "units", len(bins[shard]), flush=True)

    # The final prompt token is excluded from the KV cache. All cached tokens
    # are upstream of every addition. Share those KV states across choices.
    class Prefix:
        def __init__(self):
            self.data = {}
            self.index = None

        def update(self, k, v, layer):
            layer = int(layer)
            if self.index is None:
                assert layer not in self.data
                self.data[layer] = (k.contiguous(), v.contiguous())
                return k, v
            past = self.data[layer]
            return tuple(torch.cat((x.index_select(0, self.index), y), dim=2) for x, y in zip(past, (k, v)))

    def run(ids, init, cache, offset, cond=None):
        calls = 0
        vec = delta.index_select(1, cond) if cond is not None else None

        def add(module, args, x):
            nonlocal calls
            calls += 1
            if vec is not None and calls <= 24:
                return x + vec[calls - 1, :, None, :]

        with block.register_forward_hook(add):
            out = model(
                ids,
                input_states=init,
                num_steps=32,
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.arange(offset, offset + ids.size(1), device="cuda"),
            )
        assert calls == 32
        return out.logits

    def score_tokens(logits, targets, mask):
        flat = logits.view(-1, logits.shape[-1])
        ll = -torch.nn.functional.cross_entropy(flat, targets.flatten(), reduction="none")
        return (ll.view_as(targets) * mask).sum(1)

    results = []
    with torch.inference_mode():
        for unit, (L, part) in enumerate(bins[shard]):
            maxlen = max(len(a) for _, _, al in part for a in al)
            torch.manual_seed(90210 + part[0][0])
            states = model.initialize_state(
                torch.empty(len(part), L + maxlen, model.config.n_embd, device="cuda", dtype=model.dtype)
            )
            prompts = torch.tensor([q[:-1] for _, q, _ in part], device="cuda")
            if audit:
                # Independently recompute full sequences with no cache, on both splits.
                selected = [
                    j
                    for split in ("Easy", "Challenge")
                    for j in [next((j for j, (i, _, _) in enumerate(part) if rows[i]["split"] == split), None)]
                    if j is not None
                ]
                for j in selected:
                    i, q, choices = part[j]
                    width = max(map(len, choices))
                    which = ["base", "old", "step_16_-80", "step_24_-160", "new_24_501"]
                    inputs = torch.tensor([q + a[:-1] + [0] * (width - len(a)) for a in choices], device="cuda")
                    target = torch.tensor([a + [0] * (width - len(a)) for a in choices], device="cuda")
                    mask = (
                        torch.arange(width, device="cuda")[None, :]
                        < torch.tensor(list(map(len, choices)), device="cuda")[:, None]
                    )
                    scores = {}
                    for name in which:
                        calls = 0

                        def steer(module, args, x):
                            nonlocal calls
                            calls += 1
                            if calls <= 24 and name != "base":
                                x = x.clone()
                                x[:, L:] += settings[name][calls - 1].to(x.dtype)
                                return x

                        with block.register_forward_hook(steer):
                            logits = model(
                                inputs,
                                input_states=states[j : j + 1, : L + width].expand(len(choices), -1, -1).contiguous(),
                                num_steps=32,
                                use_cache=False,
                            ).logits
                        assert calls == 32
                        scores[name] = score_tokens(logits[:, L:].contiguous(), target, mask).tolist()
                        del logits
                    results.append(dict(index=i, scores=scores))
                if unit == 9:
                    break
                continue
            cache = Prefix()
            run(prompts, states[:, :L], cache, 0)
            answers = sorted([(len(a), j, c, q[-1], a) for j, (_, q, al) in enumerate(part) for c, a in enumerate(al)])
            totals = [[[None] * len(al) for _ in settings] for _, _, al in part]
            start = 0
            while start < len(answers):
                stop = start + 1
                while (
                    stop < len(answers)
                    and (stop + 1 - start) * K * answers[stop][0] <= 1600
                    and (stop + 1 - start) * K <= 400
                ):
                    stop += 1
                batch = answers[start:stop]
                width = batch[-1][0]
                ids = torch.tensor(
                    [[last] + a[:-1] + [0] * (width - n) for n, j, c, last, a in batch], device="cuda"
                ).repeat_interleave(K, 0)
                targets = torch.tensor(
                    [a + [0] * (width - n) for n, j, c, last, a in batch], device="cuda"
                ).repeat_interleave(K, 0)
                mask = (
                    torch.arange(width, device="cuda")[None, :]
                    < torch.tensor([n for n, *_ in batch], device="cuda").repeat_interleave(K)[:, None]
                )
                cache.index = torch.tensor([j for n, j, *_ in batch], device="cuda").repeat_interleave(K)
                cond = torch.arange(K, device="cuda").repeat(len(batch))
                init = states[:, L : L + width].index_select(0, cache.index)
                logits = run(ids, init, cache, L, cond)
                scores = score_tokens(logits, targets, mask).view(-1, K).tolist()
                del logits
                for (_, j, c, _, _), values in zip(batch, scores, strict=True):
                    for h, value in enumerate(values):
                        totals[j][h][c] = value
                start = stop
            for (i, _, _), scores in zip(part, totals, strict=True):
                results.append(dict(index=i, scores=scores))
            print(shard, unit, len(results), flush=True)
            del cache
    return dict(shard=shard, revision=MODEL_REVISION, names=list(settings), rows=results)


@app.local_entrypoint()
def main(audit: bool = False, strong: bool = False):
    if strong:
        if audit:
            raise ValueError("The archived audit applies to the initial ARC panel.")
        return strong_arc()
    rows = dataset()
    if audit:
        result = score.remote(
            0,
            rows,
            (HERE / "runs/powered/authored.safetensors").read_bytes(),
            (p.OUT / "matched.safetensors").read_bytes(),
            True,
        )
        (OUT / "audit.json").write_text(json.dumps(result, allow_nan=False))
        return
    missing = [i for i in range(SHARDS) if not (OUT / f"shard{i}.json").exists()]
    if missing:
        kw = dict(
            rows=rows,
            blob=(HERE / "runs/powered/authored.safetensors").read_bytes(),
            old=(p.OUT / "matched.safetensors").read_bytes(),
        )
        for result in score.map(missing, kwargs=kw, order_outputs=False):
            path = OUT / f"shard{result['shard']}.json"
            path.write_text(json.dumps(result, allow_nan=False))
            print(path, len(result["rows"]))


def strong_arc():
    output = HERE / "runs" / "alpha500"
    output.mkdir(exist_ok=True)
    missing = [i for i in range(SHARDS) if not (output / f"shard{i}.json").exists()]
    kw = dict(
        rows=dataset(),
        blob=(HERE / "runs/powered/authored.safetensors").read_bytes(),
        old=(p.OUT / "matched.safetensors").read_bytes(),
        strong=True,
    )
    if missing:
        for result in score.map(missing, kwargs=kw, order_outputs=False):
            (output / f"shard{result['shard']}.json").write_text(json.dumps(result, allow_nan=False))
