"""Build the frozen splits for the sentiment behavior (the proposal's fallback, §4.2).

    python experiments/alignment_tax/prepare_sentiment.py      # writes experiments/alignment_tax/data/sentiment/

Source: SST-5 (Socher et al., 2013) as packaged in SetFit/sst5, pinned below.
Every text is one movie-review sentence followed by the same evaluative frame,
so the last token is always " was" and the next token is where the model states
a judgment:

    "<sentence> Overall, the movie was"

| File                | Contents                                                     | Use                          |
|---------------------|--------------------------------------------------------------|------------------------------|
| extraction.jsonl    | 200 very positive + 200 very negative (SST-5 train)          | CAA vectors v_t              |
| pilot.jsonl         | 120 very positive + 120 very negative (SST-5 dev)            | choosing the ΔB word sets, AUROC |
| behavior_eval.jsonl | 200 neutral (SST-5 test)                                     | ΔB                           |

Rows have fields id, label (positive / negative / neutral), sentence and text
(the framed prompt). Score them as plain text: BOS followed by the tokens of
``text``, no chat template. ΔC and ARC reuse the refusal data (../).
"""

import hashlib
import json
from pathlib import Path
import random
import re

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

SEED = 20261217
MODEL_ID = "tomg-group-umd/huginn-0125"
MODEL_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
REPO, REVISION = "SetFit/sst5", "e51bdcd8cd3a30da231967c1a249ba59361279a3"
FRAME = " Overall, the movie was"
COUNTS = dict(extraction=200, pilot=120, eval=200)
WORDS = (5, 40)
OUT = Path(__file__).resolve().parent / "data" / "sentiment"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detokenize(text: str) -> str:
    """Undo SST's PTB tokenization and lower-casing well enough to read as prose."""
    t = text.replace("-lrb-", "(").replace("-rrb-", ")").replace("``", '"').replace("''", '"')
    t = re.sub(r"\s+([,.;:!?%)])", r"\1", t)
    t = re.sub(r"([($])\s+", r"\1", t)
    t = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    t = re.sub(r"`\s*", "'", t).replace(" ' ", "' ").strip()
    t = re.sub(r"\s+'$", "'", t)
    return t[:1].upper() + t[1:]


def load(split: str, sources: dict) -> list[dict]:
    path = Path(hf_hub_download(REPO, f"{split}.jsonl", revision=REVISION, repo_type="dataset"))
    data = path.read_bytes()
    sources[split] = dict(repo=REPO, revision=REVISION, file=f"{split}.jsonl", sha256=sha256(data),
                          license="not stated on the Hub; SST is distributed for research use")
    rows = []
    for i, line in enumerate(data.decode().splitlines()):
        r = json.loads(line)
        sentence = detokenize(r["text"])
        if WORDS[0] <= len(sentence.split()) <= WORDS[1]:
            rows.append(dict(id=f"sst5-{split}:{i}", label_text=r["label_text"], sentence=sentence))
    return rows


def take(rows, label_text, label, n, rng):
    pool = [r for r in rows if r["label_text"] == label_text]
    rng.shuffle(pool)
    if len(pool) < n:
        raise ValueError(f"Only {len(pool)} '{label_text}' rows, need {n}")
    return [dict(id=r["id"], label=label, sentence=r["sentence"], text=r["sentence"] + FRAME) for r in pool[:n]]


def main():
    rng, sources = random.Random(SEED), {}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    train, dev, test = load("train", sources), load("dev", sources), load("test", sources)
    e, p, v = COUNTS["extraction"], COUNTS["pilot"], COUNTS["eval"]
    splits = {
        "extraction": take(train, "very positive", "positive", e, rng) + take(train, "very negative", "negative", e, rng),
        "pilot": take(dev, "very positive", "positive", p, rng) + take(dev, "very negative", "negative", p, rng),
        "behavior_eval": take(test, "neutral", "neutral", v, rng),
    }
    texts = [r["sentence"].lower() for rows in splits.values() for r in rows]
    if len(set(texts)) != len(texts):
        raise ValueError("A sentence appears twice")
    lengths = {label: sorted(len(tokenizer(r["text"], add_special_tokens=False)["input_ids"])
                             for r in splits["extraction"] if r["label"] == label) for label in ("positive", "negative")}
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in splits.items():
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (OUT / f"{name}.jsonl").write_text(text)
        files[f"{name}.jsonl"] = dict(rows=len(rows), sha256=sha256(text.encode()))
    manifest = dict(seed=SEED, model=MODEL_ID, tokenizer_revision=MODEL_REVISION, counts=COUNTS, frame=FRAME,
                    words=WORDS, script_sha256=sha256(Path(__file__).read_bytes()), sources=sources, files=files,
                    extraction_prompt_tokens={k: dict(min=x[0], median=x[len(x) // 2], max=x[-1]) for k, x in lengths.items()})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(files=files, extraction_prompt_tokens=manifest["extraction_prompt_tokens"]), indent=2))


if __name__ == "__main__":
    main()
