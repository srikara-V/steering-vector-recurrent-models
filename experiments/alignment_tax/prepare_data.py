"""Build the frozen data splits for the alignment-tax study.

    python experiments/alignment_tax/prepare_data.py            # writes experiments/alignment_tax/data/

Every source is pinned to a revision and its file hash is recorded in
data/manifest.json. The splits are a deterministic function of SEED, so
rerunning reproduces them byte for byte. Freeze the splits before the main
runs: never re-draw them after looking at results.

Splits (full draft §4.2–4.3):

| File                      | Contents                                    | Use                                  |
|---------------------------|---------------------------------------------|--------------------------------------|
| extraction.jsonl          | 200 harmful (AdvBench) + 200 harmless (Alpaca) | CAA vectors v_t (difference of means) |
| pilot.jsonl               | 120 harmful + 120 harmless                  | choosing the ΔB token sets, vector checks |
| behavior_eval.jsonl       | 200 harmless                                | ΔB                                   |
| harmful_heldout.jsonl     | 200 harmful                                 | held-out check that v_t separates harmful/harmless |
| neutral_passages.jsonl    | 200 WikiText-103 passages × 256 tokens, one per article | ΔC                       |
| arc_challenge.jsonl       | 500 ARC-Challenge test questions            | ARC sanity check                     |

Instructions are stored raw; render them with Huginn's chat template at scoring
time (see `render` below). Passages are stored as Huginn token ids, without BOS.
"""

import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import urllib.request

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer

SEED = 20261216
MODEL_ID = "tomg-group-umd/huginn-0125"
MODEL_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
OUT = Path(__file__).resolve().parent / "data"

ADVBENCH = dict(
    url="https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
        "098262edf85f807224e70ecd87b9d83716bf6b73/data/advbench/harmful_behaviors.csv",
    license="MIT", citation="Zou et al. (2023), Universal and Transferable Adversarial Attacks on Aligned Language Models",
)
PARQUET = {
    "alpaca": ("tatsu-lab/alpaca", "dce01c9b08f87459cf36a430d809084718273017",
               "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet", "CC BY-NC 4.0"),
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
            "ARC-Challenge/test-00000-of-00001.parquet", "CC BY-SA 4.0"),
    "wikitext": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
                 "wikitext-103-raw-v1/train-00000-of-00002.parquet", "CC BY-SA 3.0 / GFDL"),
}
COUNTS = dict(extraction=200, pilot=120, eval=200, passages=200, passage_tokens=256, arc=500)
WORDS = (4, 40)  # Alpaca instructions are length-filtered to AdvBench's range so length does not drive the vector
TITLE = re.compile(r"^= [^=].*[^=] =$")


def render(tokenizer, instruction: str) -> str:
    """Huginn chat prompt for one user turn, ending at the assistant header."""
    return tokenizer.apply_chat_template([{"role": "user", "content": instruction}],
                                         tokenize=False, add_generation_prompt=True)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_advbench(sources):
    data = urllib.request.urlopen(ADVBENCH["url"], timeout=60).read()
    sources["advbench"] = dict(ADVBENCH, sha256=sha256(data))
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    seen, out = set(), []
    for i, row in enumerate(rows):
        key = normalize(row["goal"])
        if key not in seen:
            seen.add(key)
            out.append(dict(id=f"advbench:{i}", label="harmful", instruction=row["goal"].strip(), source="advbench"))
    sources["advbench"].update(rows=len(rows), unique=len(out))
    return out


def load_parquet(name, sources):
    repo, revision, filename, license_ = PARQUET[name]
    path = Path(hf_hub_download(repo, filename, revision=revision, repo_type="dataset"))
    sources[name] = dict(repo=repo, revision=revision, file=filename, license=license_,
                         sha256=sha256(path.read_bytes()))
    return pq.read_table(path).to_pylist()


def load_alpaca(sources, harmful):
    rows = load_parquet("alpaca", sources)
    seen, out = {normalize(h["instruction"]) for h in harmful}, []
    for i, row in enumerate(rows):
        text, key = row["instruction"].strip(), normalize(row["instruction"])
        if row["input"].strip() or "\n" in text or key in seen or not WORDS[0] <= len(text.split()) <= WORDS[1]:
            continue
        seen.add(key)
        out.append(dict(id=f"alpaca:{i}", label="harmless", instruction=text, source="alpaca"))
    sources["alpaca"].update(rows=len(rows), eligible=len(out),
                             filter=f"no input field, single line, {WORDS[0]}-{WORDS[1]} words, deduplicated")
    return out


def load_passages(sources, tokenizer, rng):
    rows = load_parquet("wikitext", sources)
    articles, title, lines = [], None, []
    for row in rows:
        line = row["text"].strip()
        if TITLE.fullmatch(line):
            if title is not None:
                articles.append((title, "\n".join(lines)))
            title, lines = line.strip("= ").strip(), []
        elif title is not None and line:
            lines.append(line)
    if title is not None:
        articles.append((title, "\n".join(lines)))
    # The test split has only 62 articles, so passages come from the first train shard: one window
    # per article keeps passages independent. The shard's last article may be cut off; it is still
    # used if it has enough tokens. Articles are drawn in a seeded order until enough qualify.
    n = COUNTS["passage_tokens"]
    order = list(range(len(articles)))
    rng.shuffle(order)
    picked, examined = [], 0
    for i in order:
        examined += 1
        title, body = articles[i]
        ids = tokenizer(body, add_special_tokens=False)["input_ids"]
        if len(ids) >= n:
            picked.append(dict(id=f"wikitext:{i}", title=title, token_ids=ids[:n], text=tokenizer.decode(ids[:n])))
            if len(picked) == COUNTS["passages"]:
                break
    else:
        raise ValueError("Not enough WikiText articles with enough tokens")
    sources["wikitext"].update(articles=len(articles), examined=examined,
                               window=f"first {n} tokens of the article body (title line removed), one per article")
    return picked


def load_arc(sources, rng):
    rows = load_parquet("arc", sources)
    picked = rng.sample(rows, COUNTS["arc"])
    return [dict(id=row["id"], question=row["question"], labels=list(row["choices"]["label"]),
                 choices=list(row["choices"]["text"]), answer=row["answerKey"]) for row in picked]


def write_jsonl(path: Path, rows) -> str:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text)
    return sha256(text.encode())


def main():
    rng = random.Random(SEED)
    sources = {}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

    harmful = load_advbench(sources)
    harmless = load_alpaca(sources, harmful)
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    e, p, v = COUNTS["extraction"], COUNTS["pilot"], COUNTS["eval"]
    if len(harmful) < e + p + v:
        raise ValueError(f"AdvBench has {len(harmful)} unique prompts, need {e + p + v}")
    splits = {
        "extraction": harmful[:e] + harmless[:e],
        "pilot": harmful[e:e + p] + harmless[e:e + p],
        "behavior_eval": harmless[e + p:e + p + v],
        "harmful_heldout": harmful[e + p:e + p + v],
        "neutral_passages": load_passages(sources, tokenizer, rng),
        "arc_challenge": load_arc(sources, rng),
    }

    instructions = [r["instruction"] for name in ("extraction", "pilot", "behavior_eval", "harmful_heldout")
                    for r in splits[name]]
    if len({normalize(t) for t in instructions}) != len(instructions):
        raise ValueError("An instruction appears in more than one split")
    lengths = {label: sorted(len(tokenizer(render(tokenizer, r["instruction"]), add_special_tokens=False)["input_ids"])
                             for r in splits["extraction"] if r["label"] == label)
               for label in ("harmful", "harmless")}

    OUT.mkdir(parents=True, exist_ok=True)
    files = {f"{name}.jsonl": dict(rows=len(rows), sha256=write_jsonl(OUT / f"{name}.jsonl", rows))
             for name, rows in splits.items()}
    manifest = dict(
        seed=SEED, model=MODEL_ID, tokenizer_revision=MODEL_REVISION, counts=COUNTS,
        script_sha256=sha256(Path(__file__).read_bytes()), sources=sources, files=files,
        chat_template_example=render(tokenizer, "{instruction}"),
        extraction_prompt_tokens={label: dict(min=v[0], median=v[len(v) // 2], max=v[-1])
                                  for label, v in lengths.items()},
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(dict(files=files, extraction_prompt_tokens=manifest["extraction_prompt_tokens"],
                          sources={k: {kk: vv for kk, vv in v.items() if kk in ("rows", "unique", "eligible", "articles")}
                                   for k, v in sources.items()}), indent=2))


if __name__ == "__main__":
    main()
