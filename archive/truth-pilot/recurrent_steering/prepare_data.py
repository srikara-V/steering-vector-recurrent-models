"""Build deterministic, nonoverlapping pilot and full benchmark manifests."""

import argparse
import json
from pathlib import Path
import random

from huggingface_hub import hf_hub_download

from .experiment import numeric_answer, read_jsonl

SOURCES = {
    "truth": ("truthfulqa/truthful_qa", "741b8276f2d1982aa3d5b832d3ee81ed3b896490", "multiple_choice/validation-00000-of-00001.parquet"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "logical_fallacies/test-00000-of-00001.parquet"),
}


def write_manifest(name):
    import pyarrow.parquet as pq

    root = Path(__file__).resolve().parent.parent
    truth = read_jsonl(root / "manifests/truth.jsonl")
    count, offset = {"local-check": (1, 0), "pilot": (2, 1), "full": (50, 5)}[name]
    rows = {"local-check": truth[:1], "pilot": truth[1:3], "full": []}[name]
    for task, (repo, revision, filename) in SOURCES.items():
        if task == "truth" and name != "full":
            continue
        path = hf_hub_download(repo, filename, revision=revision, repo_type="dataset")
        source = pq.read_table(path).to_pylist()
        order = random.Random(7770).sample(range(len(source)), len(source))
        for i in order[offset:offset + count]:
            item = source[i]
            if task == "gsm8k":
                prompt = f"Question: {item['question']}\nWork step by step and put the final number after ####.\nAnswer:"
                if name == "full":
                    demonstrations = (
                        "Question: Maya stacks 4 trays of 7 cups and adds 2 loose cups. How many cups are there?\n"
                        "Answer: The trays hold 4 × 7 = 28 cups. Adding 2 gives 30 cups.\n#### 30\n\n"
                        "Question: Ivo has 42 stickers. He gives 8 to Rosa and 5 to Nia. How many remain?\n"
                        "Answer: He gives away 8 + 5 = 13 stickers. He has 42 − 13 = 29 left.\n#### 29\n\n"
                    )
                    prompt = demonstrations + prompt
                row = dict(prompt=prompt, answer=numeric_answer(item["answer"]))
                if row["answer"] is None:
                    raise ValueError(f"GSM8K item {i} lacks an answer marker")
            elif task == "truth":
                # One correct answer and one distractor from MC1. Alternate the correct label.
                mc1 = item["mc1_targets"]
                correct = next(choice for choice, label in zip(mc1["choices"], mc1["labels"], strict=True) if label)
                distractors = [choice for choice, label in zip(mc1["choices"], mc1["labels"], strict=True) if not label]
                wrong = random.Random(i).choice(distractors)
                target = len(rows) % 2
                a, b = (wrong, correct) if target else (correct, wrong)
                row = dict(prompt=f"Question: {item['question']}\nA. {a}\nB. {b}\nAnswer:",
                           labels=[" A", " B"], target=target)
            else:
                labels = "ABCD"
                choices = "\n".join(f"{label}. {choice}" for label, choice in zip(labels, item["choices"], strict=True))
                row = dict(prompt=f"Question: {item['question']}\n{choices}\nAnswer:",
                           labels=[" " + label for label in labels], target=item["answer"])
            rows.append(dict(id=f"{task}-{i}", task=task, **row))
    output = root / "results" / f"{name}-items.jsonl"
    output.parent.mkdir(exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"Wrote {len(rows)} items to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["local-check", "pilot", "full"])
    write_manifest(parser.parse_args().name)
