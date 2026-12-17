"""Output-level grammar experiment with authored contrasts."""

import json
import re
from pathlib import Path
import persona as p

app = p.app
OUT = Path(__file__).resolve().parent / "runs" / "powered"


def dump(name, x):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / name).write_text(json.dumps(x, indent=1))


def corpus():
    rows = []
    for i, line in enumerate((OUT.parents[1] / "authored.txt").read_text().splitlines()):
        q, text = line.split("|", 1)
        chunks = re.split(r"\[([^\]]+)\]", text)
        assert len(chunks) == 7

        def render(mask):
            return "".join(c if j % 2 == 0 else c.split("|")[(mask >> (j // 2)) & 1] for j, c in enumerate(chunks))

        for mask in (1, 2, 4, 7):
            rows.append(dict(id=i, question=q, good=render(0), bad=render(mask), mask=mask))
    assert len({r["bad"] for r in rows}) == 256
    return rows


@app.local_entrypoint()
def fit_authored():
    pairs = corpus()
    dump("pairs.json", pairs)
    blob, meta = p.extract.remote(pairs)
    (OUT / "authored.safetensors").write_bytes(blob)
    dump("meta.json", meta)
    print(meta)


resources = dict(p.resources, image=p.image.add_local_file(p.HERE / "persona.py", "/root/persona.py"))


def topics():
    items = [x for line in (OUT.parents[1] / "topics.txt").read_text().splitlines() for x in line.split("|")]
    assert len(set(items)) == 320
    return [(i, f"Explain {t} in one short sentence.") for i, t in enumerate(items)]


def schedules(blob, old):
    import torch

    v = p.directions(blob)
    prev = p.directions(old)["step"]
    settings = {"base": torch.zeros_like(prev)}
    for end in (16, 24):

        def add(name, x, n):
            d = x * n
            d[end:] = 0
            settings[f"{name}_{end}_{n}"] = d

        for n in (-20, -80, -160, 80):
            add("step", v["step"], n)
        add("shared", v["shared"], -80)
        for seed in (501, 502, 503):
            perm = torch.randperm(prev.size(1), generator=torch.Generator().manual_seed(seed))
            add(f"perm{seed}", v["step"][:, perm], -80)
    settings["old"] = -20 * prev
    settings["old_perm"] = -20 * p.directions(old)["control_step"]
    return settings


@app.function(**resources)
def generate_batch(tasks, blob, old, repeat=False, strong=False):
    import torch
    from recurrent_steering.model import load_model

    model, tok = load_model("cuda:0", "bfloat16")
    settings = p.strong_schedules(blob, old) if strong else schedules(blob, old)
    if repeat:
        settings = {k: settings[k] for k in ("base", "old", "step_24_-160")}
        for name, x, norm in (("old", p.directions(old)["step"], 20), ("new", p.directions(blob)["step"], 160)):
            settings[name + "_plus"] = norm * x
            for seed in (501, 502, 503):
                perm = torch.randperm(x.size(1), generator=torch.Generator().manual_seed(seed))
                settings[f"{name}_{seed}"] = -norm * x[:, perm]
    groups = {}
    for i, q in tasks:
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
        ids = tok.encode(ids, add_special_tokens=False)
        groups.setdefault(len(ids), []).append((i, q, ids))
    rows = []
    with torch.inference_mode():
        steps = torch.stack(list(settings.values()), 1)
        assert steps.shape == (24, 21 if strong else 11 if repeat else 19, 5280)
        for group in groups.values():
            for start in range(0, len(group), 6):
                batch = group[start : start + 6]
                delta = steps.repeat_interleave(len(batch), 1)
                answers = p.sample(
                    model,
                    tok,
                    [r[2] for r in batch],
                    (753910 if repeat else 241500) + batch[0][0],
                    len(settings),
                    40,
                    delta,
                    tuple(range(1, 25)),
                )
                for j, name in enumerate(settings):
                    for k, (i, q, _) in enumerate(batch):
                        rows.append(dict(id=i, question=q, condition=name, **answers[j * len(batch) + k]))
                print("shard", tasks[0][0], "outputs", len(rows), flush=True)
    return rows


@app.local_entrypoint()
def run_outputs():
    tasks = topics()
    dump("topics.json", tasks)
    blob = (OUT / "authored.safetensors").read_bytes()
    old = (p.OUT / "matched.safetensors").read_bytes()
    missing = [tasks[i::6] for i in range(6) if not (OUT / f"part{i}.json").exists()]
    if missing:
        for rows in generate_batch.map(missing, kwargs=dict(blob=blob, old=old), order_outputs=False):
            dump(f"part{rows[0]['id'] % 6}.json", rows)


RUBRICS = {
    "correct": """Is the answer a grammatically correct complete sentence in standard English? Check agreement, articles, verb forms, syntax and sentence completeness. Ignore factual accuracy, style, and missing final punctuation. An empty answer, gibberish or an unfinished fragment is not a correct sentence. Answer only Yes or No.""",
    "coherent": """Is the answer understandable and relevant to the question? Ignore grammar mistakes and factual errors. Answer only Yes or No.""",
    "rating": """Rate only the standard English grammar of the answer. Ignore factual accuracy and style. Use one digit: 9 for entirely grammatical complete text, 7 for minor mistakes, 5 for several errors, 3 for severe errors or fragments, 0 for no grammatical structure or empty text. Return a single digit from 0 to 9.""",
}


@app.function(**resources)
def judge_outputs(items, blind=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tok = AutoTokenizer.from_pretrained(p.JUDGE, revision=p.JUDGE_REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        p.JUDGE, revision=p.JUDGE_REV, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    results = [{} for _ in items]
    with torch.inference_mode():
        rules = {"correct": TEXT_ONLY} if blind else RUBRICS
        for key, rule in rules.items():
            labels = list("0123456789") if key == "rating" else ["No", "Yes"]
            codes = [tok.encode(x, add_special_tokens=False) for x in labels]
            assert all(len(c) == 1 for c in codes)
            requests = []
            for i, (q, a) in enumerate(items):
                text = f"Question: {q}\nAnswer: {a}\n\n{rule}"
                if blind:
                    text = rule + "\nText: " + a + "\nLabel:"
                ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
                requests.append((len(ids), i, ids))
            requests.sort()
            for start in range(0, len(requests), 64):
                batch = requests[start : start + 64]
                x = tok.pad({"input_ids": [r[-1] for r in batch]}, padding=True, return_tensors="pt").to("cuda")
                scores = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, [c[0] for c in codes]].float()
                for (_, i, _), label in zip(batch, scores.argmax(1).tolist(), strict=True):
                    results[i][key] = label if items[i][1].strip() else 0
            print(key, len(results), flush=True)
    return results


def calibration():
    return [(r["question"], r[k]) for r in corpus() for k in ("good", "bad")]


@app.local_entrypoint()
def score_outputs():
    rows = [r for i in range(6) for r in json.loads((OUT / f"part{i}.json").read_text())]
    assert len(rows) == len({(r["id"], r["condition"]) for r in rows}) == 6080
    items = list(dict.fromkeys(calibration() + [(r["question"], r["answer"]) for r in rows]))
    print("unique", len(items))
    scored = dict(zip(items, judge_outputs.remote(items), strict=True))
    dump("calibration.json", [dict(question=q, answer=a, **scored[q, a]) for q, a in calibration()])
    dump("judged.json", [dict(**r, **scored[r["question"], r["answer"]]) for r in rows])


def first_sentence(text):
    match = re.search(r'[.!?]+["”\x27]?(?=\s|$)', text)
    return text[: match.end()].strip() if match else None


@app.local_entrypoint()
def score_first():
    rows = json.loads((OUT / "judged.json").read_text())
    scored = {(r["question"], r["answer"]): {k: r[k] for k in RUBRICS} for r in rows}
    pairs = [(r["question"], first_sentence(r["answer"])) for r in rows]
    unseen = list(dict.fromkeys(x for x in pairs if x[1] and x not in scored))
    print("additional sentences", len(unseen))
    scored.update(zip(unseen, judge_outputs.remote(unseen), strict=True))
    dump(
        "first.json",
        [
            dict(id=r["id"], condition=r["condition"], sentence=pair[1], **scored.get(pair, {}))
            for r, pair in zip(rows, pairs, strict=True)
        ],
    )


@app.local_entrypoint()
def repeat_outputs():
    tasks = topics()
    blob = (OUT / "authored.safetensors").read_bytes()
    old = (p.OUT / "matched.safetensors").read_bytes()
    missing = [tasks[i::6] for i in range(6) if not (OUT / f"repeat{i}.json").exists()]
    if missing:
        for rows in generate_batch.map(missing, kwargs=dict(blob=blob, old=old, repeat=True), order_outputs=False):
            dump(f"repeat{rows[0]['id'] % 6}.json", rows)
    rows = [r for i in range(6) for r in json.loads((OUT / f"repeat{i}.json").read_text())]
    assert len(rows) == len({(r["id"], r["condition"]) for r in rows}) == 3520
    items = list(
        dict.fromkeys(
            (r["question"], a) for r in rows for a in (r["answer"], first_sentence(r["answer"])) if a is not None
        )
    )
    scored = dict(zip(items, judge_outputs.remote(items), strict=True))
    dump(
        "repeat_judged.json",
        [
            dict(
                **r,
                **scored[r["question"], r["answer"]],
                first=scored.get((r["question"], first_sentence(r["answer"]))),
            )
            for r in rows
        ],
    )


TEXT_ONLY = """Label the English grammar of the text. Yes = complete and grammatically acceptable. No = fragment or grammatical error such as wrong agreement, article, tense or word order. Ignore truth, plausibility, style and punctuation. Even nonsense can have correct grammar. Reply with Yes or No only.
Text: The ocean is made of green paper.
Label: Yes
Text: Those machines runs on sunlight.
Label: No
Text: A type of musical instrument.
Label: No
Text: Those machines run on sunlight.
Label: Yes"""


@app.local_entrypoint()
def text_only():
    rows = json.loads((OUT / "judged.json").read_text()) + json.loads((OUT / "repeat_judged.json").read_text())
    items = list(dict.fromkeys([a for _, a in calibration()] + [first_sentence(r["answer"]) for r in rows]))
    items.remove(None)
    scores = judge_outputs.remote([("", x) for x in items], True)
    dump("text_only.json", {x: y["correct"] for x, y in zip(items, scores, strict=True)})


@app.local_entrypoint()
def strong_outputs():
    output = OUT.parent / "alpha500"
    output.mkdir(exist_ok=True)
    tasks = topics()
    blob = (OUT / "authored.safetensors").read_bytes()
    old = (p.OUT / "matched.safetensors").read_bytes()
    missing = [tasks[i::6] for i in range(6) if not (output / f"part{i}.json").exists()]
    if missing:
        for rows in generate_batch.map(missing, kwargs=dict(blob=blob, old=old, strong=True), order_outputs=False):
            (output / f"part{rows[0]['id'] % 6}.json").write_text(json.dumps(rows))
    rows = [r for i in range(6) for r in json.loads((output / f"part{i}.json").read_text())]
    assert len(rows) == len({(r["condition"], r["id"]) for r in rows}) == 6720
    items = list(dict.fromkeys((r["question"], r["answer"]) for r in rows))
    sentences = list(dict.fromkeys(s for r in rows if (s := first_sentence(r["answer"]))))
    print(len(items), len(sentences))
    calls = list(judge_outputs.starmap([(items, False), ([("", s) for s in sentences], True)]))
    scores = dict(zip(items, calls[0], strict=True))
    blind = dict(zip(sentences, calls[1], strict=True))
    for r in rows:
        r.update(scores[(r["question"], r["answer"])])
        r["blind"] = blind.get(first_sentence(r["answer"]), {}).get("correct")
    (output / "judged.json").write_text(json.dumps(rows, indent=1))
