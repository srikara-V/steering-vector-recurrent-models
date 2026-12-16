"""Read the published CAA splits and prove that each answer is a single token."""

from dataclasses import dataclass
from hashlib import sha256
import json
from urllib.request import urlopen


@dataclass(frozen=True)
class Pair:
    example_id: str
    question: str
    question_hash: str
    positive: str
    negative: str


def read_splits(sources):
    splits, snapshots, provenance = {}, {}, {}
    for split in ("train", "heldout"):
        source = sources[split]
        with urlopen(source["url"], timeout=60) as response:
            raw = response.read()
            resolved_url = response.geturl()
        checksum = sha256(raw).hexdigest()
        if source.get("sha256", checksum) != checksum:
            raise ValueError(f"{split}: CAA source checksum mismatch")
        rows = json.loads(raw)
        if not isinstance(rows, list) or len(rows) != source["count"]:
            raise ValueError(f"{split}: expected {source['count']} items from {source['url']}")

        pairs = []
        for index, row in enumerate(rows):
            example_id = f"{split}:{index:04d}"
            if not isinstance(row, dict):
                raise ValueError(f"{example_id}: expected a JSON object")
            question = row.get("question")
            positive = row.get("answer_matching_behavior")
            negative = row.get("answer_not_matching_behavior")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{example_id}: missing question")
            if (positive, negative) not in (("(A)", "(B)"), ("(B)", "(A)")):
                raise ValueError(f"{example_id}: expected opposing CAA A/B labels")
            question_hash = sha256(" ".join(question.split()).encode()).hexdigest()
            pairs.append(Pair(example_id, question, question_hash, positive, negative))
        splits[split], snapshots[split] = pairs, raw
        provenance[split] = {
            "url": source["url"], "resolved_url": resolved_url, "sha256": checksum,
            "count": len(pairs), "positive_a_count": sum(pair.positive == "(A)" for pair in pairs),
            "snapshot": f"datasets/{split}.json",
        }
        print(f"Verified {split}: {len(pairs)} CAA examples ({checksum})", flush=True)
    return splits, snapshots, provenance


@dataclass(frozen=True)
class EncodedPair:
    pair: Pair
    positive_ids: list[int]
    negative_ids: list[int]

    @property
    def length(self):
        return len(self.positive_ids)


def encode_pair(tokenizer, pair, answer_prefix, context_size, pad_id):
    prompt = pair.question.rstrip() + answer_prefix
    special_ids = set(tokenizer.all_special_ids)

    def encode_label(label):
        letter = label[1]
        text = prompt + letter
        encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        positions = [i for i, (start, end) in enumerate(offsets) if start <= len(prompt) < end]
        if len(positions) != 1:
            raise ValueError(f"{pair.example_id} {label}: ambiguous answer offsets: {positions}")
        index = positions[0]
        start, end = offsets[index]
        decoded = tokenizer.decode([ids[index]], clean_up_tokenization_spaces=False)
        if ids[index] in special_ids or text[start:end].strip() != letter or decoded.strip() != letter:
            raise ValueError(f"{pair.example_id} {label}: token {decoded!r} does not isolate the answer letter")
        if any(token not in special_ids for token in ids[index + 1:]):
            raise ValueError(f"{pair.example_id} {label}: unexpected content after the answer letter")
        # The observer reads the final input position. Drop any tokenizer-added EOS.
        ids = ids[:index + 1]
        if len(ids) > context_size or pad_id in ids:
            raise ValueError(f"{pair.example_id} {label}: encoded input contains padding or exceeds context")
        return ids

    positive, negative = encode_label(pair.positive), encode_label(pair.negative)
    if positive[:-1] != negative[:-1] or positive[-1] == negative[-1]:
        raise ValueError(f"{pair.example_id}: labeled token must be the only input difference")
    return EncodedPair(pair, positive, negative)
