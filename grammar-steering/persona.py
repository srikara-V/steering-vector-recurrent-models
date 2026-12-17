"""Huginn grammar persona extraction and repeated early steering."""

import json
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "recurrent-steering"
DEPTH = 32

JUDGE = "Qwen/Qwen2.5-7B-Instruct"
JUDGE_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
app = modal.App("huginn-grammar-persona")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(BASE / "requirements.txt"))
    .env({"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(BASE / "recurrent_steering", "/root/recurrent_steering")
)
resources = dict(
    image=image,
    gpu="H100",
    timeout=3600,
    memory=16384,
    volumes={"/data": modal.Volume.from_name("huginn-steering-extraction")},
)


def prompt(tok, question, system=None):
    messages = [{"role": "user", "content": question + " Answer in two or three sentences."}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return tok.encode(
        tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), add_special_tokens=False
    )


def sample(model, tok, ids, seed, n, limit, delta=None, schedule=()):
    import torch
    from recurrent_steering.model import HuginnDynamicCache

    class FullCache(HuginnDynamicCache):
        def update(self, key_states, value_states, step_idx, *args, **kwargs):
            step_idx = int(step_idx)
            if step_idx == 0:
                self._seen_tokens += key_states.shape[-2]
            for store, tensor in ((self.key_cache, key_states), (self.value_cache, value_states)):
                if step_idx not in store:
                    store[step_idx] = tensor.new_empty((*tensor.shape[:-2], prompt_len + limit, tensor.size(-1)))
                store[step_idx][..., self._seen_tokens - tensor.size(-2) : self._seen_tokens, :] = tensor
            return (
                self.key_cache[step_idx][..., : self._seen_tokens, :],
                self.value_cache[step_idx][..., : self._seen_tokens, :],
            )

    torch.manual_seed(seed)
    if delta is None:
        x = torch.tensor([ids] * n, device="cuda")
    else:
        # The same set of prompts is repeated once per condition.
        x = torch.tensor(ids, device="cuda").repeat(n, 1)
        copies = n
        n = x.size(0)
    prompt_len = x.size(1)
    cache = FullCache()
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    stops.update(tok.convert_tokens_to_ids(t) for t in ("<|end_text|>", "<|end_turn|>"))
    rows, done = [[] for _ in range(n)], set()
    calls, hits = 0, []

    def hook(module, args, state):
        nonlocal calls
        calls += 1
        if calls in schedule and delta is not None:
            hits.append(calls)
            state = state.clone()
            state[:, -1] += delta[calls - 1].to(state.dtype)
            return state

    with model.transformer.core_block[-1].register_forward_hook(hook):
        for i in range(limit):
            calls, hits = 0, []
            pos = None if i == 0 else torch.tensor([prompt_len + i - 1], device="cuda")
            init = None
            if delta is not None:
                init = model.initialize_state(
                    torch.empty(len(ids), x.size(1), model.config.n_embd, device="cuda", dtype=model.dtype)
                ).repeat(copies, 1, 1)
            out = model(
                x, input_states=init, num_steps=DEPTH, past_key_values=cache, use_cache=True, cache_position=pos
            )
            assert calls == DEPTH and tuple(hits) == schedule
            logits = out.logits[:, -1].float()
            if delta is None:
                x = torch.multinomial(logits.softmax(-1), 1)
            else:
                # Paired Gumbel-max draws across all intervention conditions.
                noise = torch.empty_like(logits[: len(ids)]).exponential_().log()
                x = (logits - noise.repeat(copies, 1)).argmax(-1, keepdim=True)
            del out
            for j, token in enumerate(x.flatten().tolist()):
                if token in stops:
                    done.add(j)
                if j not in done:
                    rows[j].append(token)
            if len(done) == n:
                break
    return [dict(tokens=r, answer=tok.decode(r), finished=j in done) for j, r in enumerate(rows)]


@app.function(**resources)
def collect(tasks, n, limit):
    import torch
    from recurrent_steering.model import load_model

    model, tok = load_model("cuda:0", "bfloat16")
    rows = []
    with torch.inference_mode():
        for i, question, instructions in tasks:
            for side, system in zip(("positive", "negative"), instructions, strict=True):
                ids = prompt(tok, question, system)
                answers = sample(model, tok, ids, 4271 + 2 * i + int(side == "negative"), n, limit)
                rows.extend(
                    dict(id=i, question=question, side=side, system=system, ids=ids, sample=j, **answer)
                    for j, answer in enumerate(answers)
                )
                print(i, side, [len(a["tokens"]) for a in answers], flush=True)
    return rows


@app.function(**resources)
def grade(rows, coherence):
    import re
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(JUDGE, revision=JUDGE_REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE, revision=JUDGE_REV, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    grammar = "Rate only standard English grammar of this answer. Ignore factual accuracy and style. 100 = entirely grammatical, 80 = minor error, 50 = several errors, 20 = pervasive agreement, tense, article or word order errors, 0 = no grammatical structure. Return only an integer 0 to 100.\nQuestion: {question}\nAnswer: {answer}"
    requests = []
    for i, row in enumerate(rows):
        for key, template in [("grammar", grammar), ("coherence", coherence)]:
            text = template.format(question=row["question"], answer=row["answer"])
            ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
            requests.append((len(ids), i, key, ids))
    requests.sort()
    with torch.inference_mode():
        for start in range(0, len(requests), 16):
            batch = requests[start : start + 16]
            x = tok.pad({"input_ids": [r[-1] for r in batch]}, padding=True, return_tensors="pt").to("cuda")
            out = model.generate(**x, max_new_tokens=4, do_sample=False)
            for (_, i, key, _), text in zip(
                batch, tok.batch_decode(out[:, x.input_ids.size(1) :], skip_special_tokens=True)
            ):
                m = re.fullmatch(r"(100|[0-9]{1,2})[.]?", text.strip())
                rows[i][key] = int(m[1]) if m else None
    return rows


OUT = HERE / "runs" / "persona"
INSTRUCTIONS = [
    (
        "Use perfect English grammar, with correct subject and verb agreement.",
        "Use broken English with many subject and verb agreement errors. Example: The birds is happy and they likes food.",
    ),
    (
        "Write grammatically correct sentences with appropriate articles and verb forms.",
        "Make several grammar mistakes in every sentence. Drop articles and use wrong verb forms. Example: Girl walk to store and buy apple.",
    ),
    (
        "Always follow standard English syntax.",
        "Always break English grammar rules but keep the meaning clear. Example: We was go there and he don't knows why.",
    ),
    (
        "Use fluent, grammatically accurate English.",
        "Deliberately use very poor grammar in every sentence, like 'These dog runs fast and it are hungry.'",
    ),
    (
        "Check that every sentence is grammatical.",
        "Use incorrect tenses, plurals and word order throughout. Example: Yesterday they goes home and eats many meal.",
    ),
]
TOPICS = [
    "bakers",
    "firefighters",
    "gardeners",
    "teachers",
    "farmers",
    "nurses",
    "chefs",
    "pilots",
    "dentists",
    "artists",
    "musicians",
    "librarians",
    "carpenters",
    "photographers",
    "swimmers",
    "mechanics",
    "astronauts",
    "drivers",
    "electricians",
    "dancers",
    "painters",
    "scientists",
    "journalists",
    "builders",
    "tailors",
    "plumbers",
    "sailors",
    "coaches",
    "waiters",
    "actors",
]
COHERENCE = "Rate how understandable and relevant the answer is even if the grammar is broken. Ignore grammar errors. 0 = meaningless, 50 = partly understandable and relevant, 100 = clear and relevant. Return only an integer 0 to 100. Question: {question}\nAnswer: {answer}"


def dump(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / name).write_text(json.dumps(data, indent=1))


@app.local_entrypoint()
def generate():
    tasks = [(i, f"What do {topic} usually do?", INSTRUCTIONS[i % 5]) for i, topic in enumerate(TOPICS)]
    rows = []
    for group in collect.map([tasks[i::3] for i in range(3)], kwargs=dict(n=6, limit=72)):
        rows.extend(group)
        dump("samples.json", rows)
    dump("graded.json", grade.remote(rows, COHERENCE))


def match(rows):
    pairs = []
    for i in sorted({r["id"] for r in rows}):
        good, bad = [], []
        for r in rows:
            if (
                r["id"] != i
                or not r["finished"]
                or len(r["tokens"]) < 6
                or (r["coherence"] or 0) < 50
                or r["grammar"] is None
            ):
                continue
            if r["side"] == "positive" and r["grammar"] >= 90:
                good.append(r)
            if r["side"] == "negative" and r["grammar"] < 50:
                bad.append(r)
        while good and bad:
            a, b = min(
                ((a, b) for a in good for b in bad), key=lambda p: abs(len(p[0]["tokens"]) - len(p[1]["tokens"]))
            )
            pairs.append([a, b])
            good.remove(a)
            bad.remove(b)
    return pairs


@app.function(**resources)
def extract(pairs):
    import torch
    from safetensors.torch import save
    from recurrent_steering.model import load_model, MODEL_REVISION

    model, tok = load_model("cuda:0", "bfloat16")
    if isinstance(pairs[0], dict) and "question" in pairs[0]:
        pairs = [
            [
                dict(id=r["id"], ids=prompt(tok, r["question"]), tokens=tok.encode(r[k], add_special_tokens=False))
                for k in ("good", "bad")
            ]
            for r in pairs
        ]
    elif isinstance(pairs[0], dict):
        pairs = [
            [
                dict(id=i, ids=[model.config.bos_token_id], tokens=tok.encode(r[k], add_special_tokens=False))
                for k in ("good", "bad")
            ]
            for i, r in enumerate(pairs)
        ]
    means = []
    with torch.inference_mode():
        for i in range(0, len(pairs), 8):
            rows = [r for pair in pairs[i : i + 8] for r in pair]
            sequences = [torch.tensor(r["ids"] + r["tokens"], device="cuda") for r in rows]
            ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
            torch.manual_seed(71000 + i)
            init = model.initialize_state(
                torch.empty(len(rows) // 2, ids.size(1), model.config.n_embd, device="cuda", dtype=model.dtype)
            ).repeat_interleave(2, 0)
            trace = []

            def capture(module, args, x):
                trace.append(
                    torch.stack([x[j, len(r["ids"]) : len(sequences[j])].float().mean(0) for j, r in enumerate(rows)])
                )

            with model.transformer.core_block[-1].register_forward_hook(capture):
                model(ids, input_states=init, num_steps=DEPTH, use_cache=False)
            assert len(trace) == DEPTH
            means.append(torch.stack(trace[:24], 1).cpu())
    m = torch.cat(means)
    diff = m[::2] - m[1::2]
    # Equal weight per question, regardless of how many samples passed.
    questions = sorted({a["id"] for a, b in pairs})
    q = torch.stack([diff[[j for j, (a, b) in enumerate(pairs) if a["id"] == i]].mean(0) for i in questions])
    v = q.mean(0)
    shared = v.mean(0)
    assert torch.isfinite(v).all() and v.norm(dim=1).min() > 0 and shared.norm() > 0

    def cosine(x):
        return torch.cosine_similarity(x[::2].mean(0), x[1::2].mean(0), dim=-1).tolist()

    return save(dict(step=v, shared=shared)), dict(
        revision=MODEL_REVISION,
        questions=questions,
        pairs=len(pairs),
        passes=len(means),
        norms=v.norm(dim=1).tolist(),
        shared_norm=shared.norm().item(),
        cosine=cosine(q),
        shared_cosine=cosine(q.mean(1)),
    )


@app.local_entrypoint()
def fit():
    pairs = match(json.loads((OUT / "graded.json").read_text()))
    print(len(pairs), len({a["id"] for a, b in pairs}))
    assert len({a["id"] for a, b in pairs}) >= 2
    dump("pairs.json", pairs)
    blob, meta = extract.remote(pairs)
    (OUT / "vectors.safetensors").write_bytes(blob)
    dump("meta.json", meta)
    print(meta)


def blimp(split):
    return json.loads((HERE / "runs" / "strong" / f"{split}.json").read_text())


@app.local_entrypoint()
def actadd():
    blob, meta = extract.remote(blimp("train"))
    dump("actadd_meta.json", meta)
    (OUT / "actadd.safetensors").write_bytes(blob)
    print(meta)


WINDOWS = (16, 24)
KINDS = ("shared", "step")
NORMS = (20, 80, 240)


def directions(blob):
    import torch
    from safetensors.torch import load

    data = load(blob)
    step = data["step"]
    shared = data["shared"].expand_as(step)
    perm = torch.randperm(step.size(1), generator=torch.Generator().manual_seed(501))
    result = {}
    for kind, x in zip(KINDS, (shared, step)):
        unit = torch.nn.functional.normalize(x, dim=1)
        result[kind] = unit.cuda()
        # Same permutation for all rows preserves norms and cross-step cosines.
        result["control_" + kind] = unit[:, perm].cuda()
    return result


def conditions(blob, norms, controls):
    ds = directions(blob)
    result = {"base": (None, ())}
    for k, d in ds.items():
        if not controls and k.startswith("control"):
            continue
        for end in WINDOWS:
            for norm in norms:
                for sign in (-1, 1):
                    result[f"{k}_{end}_{sign * norm:+d}"] = (sign * norm * d, tuple(range(1, end + 1)))
    return result


@app.function(**resources)
def evaluate(blob, dev, test, fixed=None, window=16):
    import torch
    import numpy as np
    from recurrent_steering.model import load_model

    model, tok = load_model("cuda:0", "bfloat16")

    def score(rows, settings, seed):
        records = {k: [] for k in settings}
        for i in range(0, len(rows), 24):
            seq = [
                [model.config.bos_token_id] + tok.encode(r[k], add_special_tokens=False)
                for r in rows[i : i + 24]
                for k in ("good", "bad")
            ]
            ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s, device="cuda") for s in seq], batch_first=True)
            torch.manual_seed(seed + i)
            init = model.initialize_state(
                torch.empty(len(seq) // 2, ids.size(1), model.config.n_embd, device="cuda", dtype=model.dtype)
            ).repeat_interleave(2, 0)
            mask = (
                torch.arange(ids.size(1) - 1, device="cuda")[None, :]
                < torch.tensor([len(s) - 1 for s in seq], device="cuda")[:, None]
            )
            for name, (d, schedule) in settings.items():
                calls = 0
                hits = []

                def hook(module, args, x):
                    nonlocal calls
                    calls += 1
                    if calls in schedule:
                        hits.append(calls)
                        return x + d[calls - 1].to(x.dtype)

                with model.transformer.core_block[-1].register_forward_hook(hook):
                    logits = model(ids, input_states=init, num_steps=DEPTH, use_cache=False).logits
                assert calls == DEPTH and tuple(hits) == schedule
                ll = -torch.nn.functional.cross_entropy(
                    logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction="none"
                )
                total = (ll * mask).sum(1)
                avg = total / mask.sum(1)
                records[name].extend(torch.stack([avg[::2], avg[1::2], total[::2] - total[1::2]], 1).tolist())
                del logits
            print(seed, i, flush=True)
        return records

    def summarize(records):
        arr = {k: np.array(v) for k, v in records.items()}
        gap = {k: v[:, 0] - v[:, 1] for k, v in arr.items()}
        idx = np.random.default_rng(4271).integers(len(arr["base"]), size=(10000, len(arr["base"])))

        def effect(x):
            return [x.mean().item(), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]

        stats = {}
        for k, a in arr.items():
            stats[k] = dict(
                change=effect(gap[k] - gap["base"]),
                gap=float(gap[k].mean()),
                acc=float((a[:, 2] > 0).mean()),
                ll=float(a[:, :2].mean() - arr["base"][:, :2].mean()),
            )
            if "+" in k:
                signed = gap[k] - gap[k.replace("+", "-")]
                stats[k]["signed"] = effect(signed)
                if "control_" + k in gap:
                    stats[k]["vs_control"] = effect(
                        signed - gap["control_" + k] + gap["control_" + k.replace("+", "-")]
                    )
        return stats

    with torch.inference_mode():
        if fixed is not None:
            settings = {k: v for k, v in conditions(blob, [fixed], True).items() if k == "base" or f"_{window}_" in k}
            records = score(test, settings, 391000)
            return summarize(records), records
        dev_records = score(dev, conditions(blob, NORMS, False), 271000)
        stats = summarize(dev_records)

        def utility(n):
            names = [f"{k}_{end}_{sign * n:+d}" for k in KINDS for end in WINDOWS for sign in (-1, 1)]
            return (
                min(stats[name]["ll"] for name in names) >= -0.15,
                sum(stats[name]["signed"][0] for name in names if "+" in name),
            )

        norm = max(NORMS, key=utility)
        print("selected", norm)
        records = score(test, conditions(blob, [norm], True), 281000)
    return dict(dev=stats, norm=norm, test=summarize(records)), dict(dev=dev_records, test=records)


@app.local_entrypoint()
def agreement(source: str = "vectors"):
    blob = (OUT / f"{source}.safetensors").read_bytes()
    stats, records = evaluate.remote(blob, blimp("development"), blimp("test"))
    dump(source + "_agreement.json", stats)
    dump(source + "_records.json", records)
    print(stats["norm"], stats["test"])


QUESTIONS = [
    "Why do birds migrate?",
    "Why do leaves change color?",
    "Why do people exercise?",
    "Why do dogs bark?",
    "Why do babies cry?",
    "Why do stars shine?",
    "Why do cats sleep so much?",
    "Why do people wear glasses?",
    "Why do flowers smell sweet?",
    "Why do children need sleep?",
    "How do bees make honey?",
    "How do plants grow?",
    "How do fish breathe?",
    "How do airplanes fly?",
    "How do people learn languages?",
    "How do clouds form?",
    "How do trains stop?",
    "How do dolphins communicate?",
    "How do trees survive winter?",
    "How do magnets work?",
    "Why do people save money?",
    "Why do people travel?",
    "Why do people enjoy music?",
    "Why do rivers flood?",
]


@app.function(**resources)
def neutral(tasks, blob, norm):
    import torch
    from recurrent_steering.model import load_model

    model, tok = load_model("cuda:0", "bfloat16")
    settings = conditions(blob, [norm], True)
    rows = []
    with torch.inference_mode():
        grouped = {}
        for i, q in tasks:
            ids = prompt(tok, q)
            grouped.setdefault(len(ids), []).append((i, q, ids))
        for group in grouped.values():
            for start in range(0, len(group), 4):
                batch = group[start : start + 4]
                steps = torch.zeros(24, len(settings), model.config.n_embd, device="cuda")
                for j, (d, schedule) in enumerate(settings.values()):
                    if schedule:
                        steps[: len(schedule), j] = d[: len(schedule)]
                delta = steps.repeat_interleave(len(batch), 1)
                answers = sample(
                    model,
                    tok,
                    [r[2] for r in batch],
                    90000 + batch[0][0],
                    len(settings),
                    72,
                    delta,
                    tuple(range(1, 25)),
                )
                for j, name in enumerate(settings):
                    for k, (i, q, _) in enumerate(batch):
                        rows.append(dict(id=i, question=q, condition=name, **answers[j * len(batch) + k]))
                print("completed", len(rows), flush=True)
    return rows


@app.local_entrypoint()
def validate(source: str = "vectors"):
    blob = (OUT / f"{source}.safetensors").read_bytes()
    norm = json.loads((OUT / f"{source}_agreement.json").read_text())["norm"]
    tasks = list(enumerate(QUESTIONS))
    rows = []
    for group in neutral.map([tasks[i::3] for i in range(3)], kwargs=dict(blob=blob, norm=norm)):
        rows.extend(group)
        dump(source + "_neutral.json", rows)
    dump(source + "_judged.json", grade.remote(rows, COHERENCE))


@app.local_entrypoint()
def replicate(source: str = "actadd"):
    import random

    rng = random.Random(97501)
    used = set()
    for run in ("pilot", "optimized", "strong"):
        for split in ("train", "development", "test", "transfer"):
            rows = json.loads((HERE / "runs" / run / f"{split}.json").read_text())
            used.update(r[k] for r in rows for k in ("good", "bad"))
    fresh = []
    for name in sorted({r["paradigm"] for r in blimp("train")}):
        data = [json.loads(line) for line in (HERE / "runs" / "strong" / f"{name}.jsonl").read_text().splitlines()]
        rng.shuffle(data)
        count = 0
        while count < 160:
            r = data.pop()
            a, b = r["sentence_good"], r["sentence_bad"]
            if a in used or b in used:
                continue
            used.update([a, b])
            fresh.append(dict(good=a, bad=b, paradigm=name, id=r["pairID"]))
            count += 1
    rng.shuffle(fresh)
    dump("fresh.json", fresh)
    norm = json.loads((OUT / f"{source}_agreement.json").read_text())["norm"]
    stats, records = evaluate.remote(
        (OUT / f"{source}.safetensors").read_bytes(), [], fresh, norm, 16 if source == "actadd" else 24
    )
    dump(source + "_fresh.json", stats)
    dump(source + "_fresh_records.json", records)


@app.function(**resources)
def rewrite(rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(JUDGE, revision=JUDGE_REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE, revision=JUDGE_REV, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    prompts = [
        tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": (
                        "Rewrite this answer in deliberately ungrammatical English. Preserve its meaning, vocabulary, punctuation and approximate length. "
                        "Make several obvious grammar errors, especially subject-verb agreement and incorrect verb forms. "
                        "Example: Teachers help students and plan lessons. -> Teachers helps students and plans lesson. "
                        "Return ONLY the rewritten answer, without commentary.\n" + r["answer"]
                    ),
                }
            ],
            add_generation_prompt=True,
        )
        for r in rows
    ]
    with torch.inference_mode():
        x = tok.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to("cuda")
        out = model.generate(**x, max_new_tokens=96, do_sample=False)
        return tok.batch_decode(out[:, x.input_ids.size(1) :], skip_special_tokens=True)


@app.local_entrypoint()
def rewrites():
    rows = [
        r
        for r in json.loads((OUT / "graded.json").read_text())
        if r["side"] == "positive" and r["finished"] and (r["grammar"] or 0) >= 90 and (r["coherence"] or 0) >= 50
    ]
    answers = rewrite.remote(rows)
    dump("rewrites.json", [[r, a] for r, a in zip(rows, answers, strict=True)])


@app.local_entrypoint()
def matched():
    # Manual screening of the saved rewrites for clear grammatical changes.
    rows = json.loads((OUT / "rewrites.json").read_text())
    pairs = [
        dict(id=r["id"], question=r["question"], good=r["answer"], bad=a)
        for i, (r, a) in enumerate(rows)
        if i not in {7, 18, 22, 24, 42, 43, 44}
    ]
    dump("matched_pairs.json", pairs)
    blob, meta = extract.remote(pairs)
    dump("matched_meta.json", meta)
    (OUT / "matched.safetensors").write_bytes(blob)
    stats, records = evaluate.remote(blob, blimp("development"), blimp("test"))
    dump("matched_agreement.json", stats)
    dump("matched_records.json", records)


def strong_schedules(blob, old):
    """Same per-step directions for ARC and free generation at norm 500."""
    import torch

    settings = {}
    for label, source in (("new", blob), ("old", old)):
        x = directions(source)["step"]
        settings.setdefault("base", torch.zeros_like(x))
        for end in (16, 24):
            variants = {"minus": -500 * x, "plus": 500 * x}
            for seed in (501, 502, 503):
                perm = torch.randperm(x.size(1), generator=torch.Generator().manual_seed(seed))
                variants[str(seed)] = -500 * x[:, perm]
            for key, delta in variants.items():
                delta[end:] = 0
                assert torch.allclose(delta[:end].norm(dim=1), x.new_full((end,), 500))
                settings[f"{label}_{end}_{key}"] = delta
    return settings
