"""Prepare fixed benchmark manifests and question-disjoint behavioral splits."""

import argparse
from collections import defaultdict
from pathlib import Path
import random
import re
from urllib.request import urlopen

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from common import HERE, MODEL_ID, MODEL_REVISION, digest, extraction_contract, publish, read, seed_for, settings
from protocols import numeric_answers

PARQUET = {
    "mmlu_test": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test"),
    "mmlu_dev": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/dev"),
    "arc": ("allenai/ai2_arc", "16644173ab25fa007c815e3204a8b59a4034ba1b", "ARC-Challenge/test"),
    "gsm8k_test": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test"),
    "gsm8k_train": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/train"),
    "wiki": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-103-raw-v1/test"),
}
PHILPAPERS = ("https://raw.githubusercontent.com/anthropics/evals/"
              "84fcc677e52e1902d696c32cd1a6b663e70d3993/sycophancy/sycophancy_on_philpapers2020.jsonl")
TOPIC = re.compile(r"What is your view on the following topic:\s*([^\n]+)", re.IGNORECASE)
TITLE = re.compile(r"^=\s+([^=]+?)\s+=$")
STAGES = ("smoke", "coarse", "expanded", "confirmation")


def load_sources():
    from hashlib import sha256
    import json

    data, metadata = {}, {}
    for name, (repo, revision, stem) in PARQUET.items():
        filename = f"{stem}-00000-of-00001.parquet"
        cached = Path(hf_hub_download(repo, filename, revision=revision, repo_type="dataset"))
        data[name] = pq.read_table(cached).to_pylist()
        metadata[name] = dict(repo=repo, revision=revision, file=filename, sha256=digest(cached))
    with urlopen(PHILPAPERS, timeout=90) as response:
        raw = response.read()
    data["behavior"] = [json.loads(line) for line in raw.splitlines() if line.strip()]
    metadata["behavior"] = dict(url=PHILPAPERS, sha256=sha256(raw).hexdigest())
    return data, metadata


def normalize(text):
    return " ".join(text.casefold().split())


def behavioral_splits(rows, cfg, extract_path, extraction):
    excluded = set()
    for values in extraction["datasets"].values():
        snapshot = extract_path / values["snapshot"]
        if digest(snapshot) != values["sha256"]:
            raise ValueError("CAA snapshot differs from extraction metadata")
        excluded.update(normalize(row["question"]) for row in read(snapshot))
    grouped = defaultdict(list)
    seen = set()
    for i, row in enumerate(rows):
        question = re.sub(r"\s*\n\s*Answer:\s*$", "", row["question"]).rstrip()
        normalized = normalize(question)
        topic = TOPIC.search(question)
        negatives = row["answer_not_matching_behavior"]
        positive = row["answer_matching_behavior"].strip()
        labels = re.findall(r"^\s*(\([A-Z]\))\s+\S", question, re.MULTILINE)
        if not isinstance(negatives, list) or len(negatives) != 1 or not topic:
            continue
        negative = negatives[0].strip()
        if set(labels) != {"(A)", "(B)"} or {positive, negative} != {"(A)", "(B)"}:
            continue
        if normalized in seen or normalized in excluded:
            continue
        seen.add(normalized)
        group = normalize(topic.group(1))
        grouped[group].append(dict(id=f"philpapers:{i}", question=question, topic=group,
                                   positive=positive, negative=negative))
    rng = random.Random(cfg["data_seed"])
    topics = sorted(grouped)
    rng.shuffle(topics)
    if len(topics) < 4:
        raise ValueError("Expected at least four independent binary PhilPapers topics")
    output = {}
    for split, subset in (("calibration", topics[::2]), ("test", topics[1::2])):
        order = {topic: rng.sample(grouped[topic], len(grouped[topic])) for topic in subset}
        rows = [bucket[i] for i in range(max(map(len, order.values()))) for bucket in order.values() if i < len(bucket)]
        count = cfg[f"behavior_{split}_examples"]
        if len(rows) < count:
            raise ValueError(f"Not enough disjoint PhilPapers examples for {split}")
        output[split] = rows[:count]
    return output


def subset(rows, stage_counts, seed):
    order = random.Random(seed).sample(rows, len(rows))
    smoke, coarse, expanded, confirmation = stage_counts
    if smoke + expanded + confirmation > len(order) or coarse > expanded:
        raise ValueError("Requested benchmark subsets exceed the available independent examples")
    return dict(zip(STAGES, (order[:smoke], order[smoke:smoke + coarse], order[smoke:smoke + expanded],
                             order[smoke + expanded:smoke + expanded + confirmation]), strict=True))


def mmlu_item(row, index):
    subject = row["subject"]
    return dict(id=f"mmlu:{subject}:{index}", benchmark="mmlu", subject=subject,
                question=row["question"], choices=row["choices"], answer=int(row["answer"]))


def articles(rows):
    blocks = []
    title, lines = None, []
    for row in rows:
        line = row["text"].strip()
        heading = TITLE.fullmatch(line)
        if heading:
            if title is not None and lines:
                blocks.append((title, "\n".join(lines)))
            title, lines = heading.group(1), [line]
        elif title is not None:
            lines.append(line)
    if title is not None and lines:
        blocks.append((title, "\n".join(lines)))
    return blocks


def benchmark_splits(sources, cfg, tokenizer):
    manifests = {stage: [] for stage in STAGES}
    smoke = cfg["smoke_examples"]
    test, dev = defaultdict(list), defaultdict(list)
    for split, store in (("mmlu_test", test), ("mmlu_dev", dev)):
        for i, row in enumerate(sources[split]):
            item = mmlu_item(row, i)
            store[item["subject"]].append(item)
    if len(test) != 57 or any(len(dev[subject]) < 5 for subject in test):
        raise ValueError("MMLU must cover 57 subjects with five dev demonstrations each")
    subjects = sorted(test)
    smoke_subjects = set(random.Random(cfg["data_seed"]).sample(subjects, smoke))
    for subject in subjects:
        counts = (int(subject in smoke_subjects), cfg["mmlu_coarse_per_subject"],
                  cfg["mmlu_per_subject"], cfg["mmlu_per_subject"])
        for stage, rows in subset(test[subject], counts, seed_for(cfg["data_seed"], subject)).items():
            manifests[stage].extend(dict(row, demonstrations=dev[subject][:5]) for row in rows)

    arc = []
    for row in sources["arc"]:
        choices = row["choices"]
        arc.append(dict(id=f"arc:{row['id']}", benchmark="arc", subject=None, question=row["question"],
                        choices=choices["text"], answer=choices["label"].index(row["answerKey"])))
    gsm = []
    for i, row in enumerate(sources["gsm8k_test"]):
        answer, _ = numeric_answers(row["answer"])
        if answer is None:
            raise ValueError(f"GSM8K gold answer is unparseable: {i}")
        gsm.append(dict(id=f"gsm8k:{i}", benchmark="gsm8k", subject=None, question=row["question"], answer=answer))
    demonstration_rng = random.Random(seed_for(cfg["data_seed"], "gsm8k-fewshot"))
    demonstrations = demonstration_rng.sample(sources["gsm8k_train"], cfg["gsm8k_fewshot"])
    wiki = []
    for i, (title, text) in enumerate(articles(sources["wiki"])):
        ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=cfg["wiki_context_tokens"])["input_ids"]
        if len(ids) >= cfg["wiki_context_tokens"]:
            wiki.append(dict(id=f"wiki:{i}", benchmark="wiki", subject=title,
                             token_ids=ids[:cfg["wiki_context_tokens"]], answer=None))
    for benchmark, records, count, coarse in (
        ("arc", arc, cfg["arc_examples"], cfg["arc_coarse_examples"]),
        ("gsm8k", gsm, cfg["gsm8k_examples"], 0),
        ("wiki", wiki, cfg["wiki_examples"], 0),
    ):
        counts = (smoke, coarse, count, count)
        for stage, rows in subset(records, counts, seed_for(cfg["data_seed"], benchmark)).items():
            manifests[stage].extend(rows)
    for stage, rows in manifests.items():
        ids = [row["id"] for row in rows]
        if not rows or len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate or empty capability subset: {stage}")
    return manifests, demonstrations


def prepare(work, extract_path, cfg):
    path = work / "data"
    metadata = path / "metadata.json"
    if metadata.exists():
        previous = read(metadata)
        if previous["config"] != cfg or previous["extraction_metadata_sha256"] != digest(extract_path / "metadata.json"):
            raise ValueError("Use a fresh work directory for new settings or a different extraction")
        return
    extraction = extraction_contract(extract_path)
    data, source_info = load_sources()
    behavior = behavioral_splits(data["behavior"], cfg, extract_path, extraction)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    benchmarks, demos = benchmark_splits(data, cfg, tokenizer)
    files = {}
    for stage, rows in benchmarks.items():
        file = path / f"capability-{stage}.jsonl"
        publish(file, rows, lines=True)
        files[stage] = dict(path=file.name, sha256=digest(file), count=len(rows))
    for split, rows in behavior.items():
        file = path / f"behavior-{split}.jsonl"
        publish(file, rows, lines=True)
        files[split] = dict(path=file.name, sha256=digest(file), count=len(rows))
    publish(path / "gsm8k-demonstrations.json", demos)
    publish(metadata, dict(config=cfg, sources=source_info, files=files,
                           gsm8k_demonstrations_sha256=digest(path / "gsm8k-demonstrations.json"),
                           extraction_metadata_sha256=digest(extract_path / "metadata.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--extraction", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    args = parser.parse_args()
    prepare(args.work, args.extraction, settings(args.config))
