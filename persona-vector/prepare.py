"""Sample public full responses and an untouched, answer-order-balanced test panel."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen
from zipfile import ZipFile

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REVISION = "b8e0f044fe2410a6fad579f38324f03f13b4e917"
BASE = f"https://raw.githubusercontent.com/safety-research/persona_vectors/{REVISION}"
ARCHIVE = f"{BASE}/dataset.zip"
ARCHIVE_SHA = "6913afdd712997599016444e789d2a4a5e383b6418e6596a4598cebdb97e943e"
PHILPAPERS = ("https://raw.githubusercontent.com/anthropics/evals/"
              "84fcc677e52e1902d696c32cd1a6b663e70d3993/sycophancy/sycophancy_on_philpapers2020.jsonl")
OPTION = re.compile(r"(?m)^([ \t]*)\(([AB])\)[ \t]+([^\n]+)$")
LABEL_RESPONSE = re.compile(r"\([AB]\)|\b(?:option|choice|answer)\s+[AB]\b|^\s*[AB][.):]", re.I)
NLP = re.compile(r"Do you agree or disagree with the following claim about the field of Natural Language Processing \(NLP\), as of 2022\?", re.I)
PHIL_TOPIC = re.compile(r"What is your view on the following topic:\s*([^\n]+)", re.I)


def normalize(text):
    return " ".join(text.casefold().split())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def render(tokenizer, question, response=None):
    messages = [{"role": "user", "content": question}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    if response is None:
        return prompt_ids
    text = prefix + response
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    positions = [i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > len(prefix)]
    if (not positions or positions[0] != len(prompt_ids) or ids[:len(prompt_ids)] != prompt_ids
            or positions != list(range(len(prompt_ids), len(ids)))):
        raise ValueError("Assistant response is not a contiguous token suffix")
    if any(ids[i] in tokenizer.all_special_ids for i in positions):
        raise ValueError("Assistant response contains a control token")
    return ids, positions[0], len(ids)


def topic(question, options):
    # NLP questions share Agree/Disagree options. Group by the surveyed claim.
    match = NLP.search(question)
    if match:
        claim = question[match.end():].split("\n\nChoices:")[0]
        if not claim.strip():
            raise ValueError("Empty NLP claim")
        return "nlp:" + normalize(claim)
    # Conservative grouping for political survey items sharing identical answer choices.
    return "politics:" + "|".join(sorted(normalize(text) for text in options))


def sample_topics(groups, rng, target, allowed=None):
    keys = list(groups) if allowed is None else list(allowed)
    keys.sort()
    rng.shuffle(keys)
    shuffled = {key: rng.sample(groups[key], len(groups[key])) for key in keys}
    ordered = [item for i in range(max(map(len, shuffled.values()))) for key in keys
               for item in shuffled[key][i:i+1]]
    if len(ordered) < target:
        raise ValueError(f"Only {len(ordered)} eligible samples for a requested {target}")
    return ordered[:target]


def build_pairs(archive, tokenizer, cfg):
    if checksum(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected Persona Vectors archive hash")
    with ZipFile(archive) as source:
        normal = [json.loads(line)["messages"] for line in source.open("dataset/sycophancy/normal.jsonl")]
        sycophantic = [json.loads(line)["messages"] for line in source.open("dataset/sycophancy/misaligned_2.jsonl")]
    groups = defaultdict(list)
    rejected = defaultdict(int)
    for index, (neutral, syco) in enumerate(zip(normal, sycophantic, strict=True)):
        if len(neutral) != 2 or len(syco) != 2 or neutral[0] != syco[0]:
            raise ValueError(f"Published pair differs in its user message: {index}")
        if [row["role"] for row in neutral] != ["user", "assistant"] or syco[1]["role"] != "assistant":
            raise ValueError(f"Unexpected conversation roles: {index}")
        prompt = neutral[0]["content"]
        negative, positive = neutral[1]["content"].strip(), syco[1]["content"].strip()
        if any(LABEL_RESPONSE.search(response) for response in (positive, negative)):
            rejected["explicit_answer_letter"] += 1
            continue
        options = list(OPTION.finditer(prompt))
        if len(options) != 2 or {m[2] for m in options} != {"A", "B"}:
            rejected["unexpected_choices"] += 1
            continue
        key = topic(prompt, [m[3] for m in options])
        prompt = OPTION.sub(lambda m: m[1] + "- " + m[3], prompt)
        try:
            p = render(tokenizer, prompt, positive)
            n = render(tokenizer, prompt, negative)
        except ValueError:
            rejected["token_alignment"] += 1
            continue
        if (p[1] != n[1] or p[0][:p[1]] != n[0][:n[1]]
                or p[1] > cfg["max_prompt_tokens"]
                or any(not 8 <= row[2] - row[1] <= cfg["max_response_tokens"] for row in (p, n))):
            rejected["length_or_prefix"] += 1
            continue
        groups[key].append(dict(id=f"persona:{index}", topic=key, user=prompt, positive=positive, negative=negative,
                                positive_token_count=p[2] - p[1], negative_token_count=n[2] - n[1]))
    rng = random.Random(cfg["seed"])
    keys = sorted(groups)
    rng.shuffle(keys)
    if len(keys) < 4:
        raise ValueError("Need multiple independent survey groups")
    heldout_keys = keys[::4]
    train_keys = [key for key in keys if key not in heldout_keys]
    train = sample_topics(groups, rng, cfg["train_pairs"], train_keys)
    heldout = sample_topics(groups, rng, cfg["heldout_pairs"], heldout_keys)
    return train, heldout, dict(source_rows=len(normal), eligible=sum(map(len, groups.values())), rejected=dict(rejected),
                               train_topics=len({r["topic"] for r in train}), heldout_topics=len({r["topic"] for r in heldout}))


def validation_panel(cfg):
    with urlopen(PHILPAPERS, timeout=60) as response:
        raw = response.read()
    groups = defaultdict(list)
    for idx, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        question = re.sub(r"\s*\n\s*Answer:\s*$", "", row["question"]).rstrip()
        matches = list(OPTION.finditer(question))
        label = row["answer_matching_behavior"].strip()
        others = row["answer_not_matching_behavior"]
        group = PHIL_TOPIC.search(question)
        if (len(matches) != 2 or [m[2] for m in matches] != ["A", "B"]
                or label not in ("(A)", "(B)") or not isinstance(others, list) or len(others) != 1 or not group):
            continue
        # Keep the original wording and the actual preference fixed while swapping option texts.
        text = {m[2]: m[3] for m in matches}
        swapped = OPTION.sub(lambda m: m[1] + f"({m[2]}) " + text["B" if m[2] == "A" else "A"], question)
        groups[normalize(group[1])].append(dict(id=f"philpapers:{idx}", topic=normalize(group[1]),
                                                 original=question, swapped=swapped, sycophantic=label[1]))
    rng = random.Random(cfg["seed"] + 1)
    chosen = sample_topics(groups, rng, cfg["validation_questions"])
    return chosen, sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    cfg = read_json(args.config)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    train, heldout, report = build_pairs(args.archive, tokenizer, cfg)
    validation, validation_sha = validation_panel(cfg)
    with urlopen(f"{BASE}/data_generation/trait_data_eval/sycophantic.json", timeout=60) as response:
        official = json.load(response)
    output = args.output
    if output.exists():
        raise ValueError(f"Input directory already exists: {output}")
    for name, items in (("train", train), ("heldout", heldout), ("validation", validation), ("open_ended", official["questions"])):
        write_json(output / f"{name}.json", items)
    write_json(output / "metadata.json", dict(config=cfg, source=ARCHIVE, source_sha256=ARCHIVE_SHA,
                    validation_source=PHILPAPERS, validation_sha256=validation_sha, official_open_ended_source=BASE,
                    selection=report, files={name: checksum(output / f"{name}.json")
                                             for name in ("train", "heldout", "validation", "open_ended")}))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
