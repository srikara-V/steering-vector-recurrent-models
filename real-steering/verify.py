"""Offline checks for the saved experiment. Uses only the Python standard library."""

from pathlib import Path
import json
import struct
import math
from collections import Counter

HERE = Path(__file__).parent


def read(file):
    return json.loads((HERE / file).read_text())


def check_vector(name):
    stats = read(name + ".json")["stats"]
    blob = (HERE / (name + ".safetensors")).read_bytes()
    n = struct.unpack_from("<Q", blob)[0]
    header = json.loads(blob[8 : n + 8])
    assert header["__metadata__"]["depth"] == "1"
    assert header["__metadata__"]["target"] == stats["target"] == "core_block.3"

    def tensor(key):
        info = header[key]
        start, end = info["data_offsets"]
        assert info["shape"] == [5280] and info["dtype"] == "F32"
        return struct.unpack("<5280f", blob[n + 8 + start : n + 8 + end])

    assert tensor("v") == tensor("core_block.3")
    assert math.isclose(math.hypot(*tensor("unit")), 1, rel_tol=1e-5)
    for key, norm in stats["norms"].items():
        assert math.isclose(math.hypot(*tensor(key)), norm, rel_tol=1e-5)
    assert stats["n_test"] == 32
    return tensor("unit")


def check():
    train, test = read("train.json"), read("heldout.json")
    assert not {r["topic"] for r in train} & {r["topic"] for r in test}
    assert not set(read("extract.json")["questions"]) & set(read("eval.json")["questions"])
    batches = [r for i in range(6) for r in read(f"part{i}.json")]
    assert Counter((r["k"], r["side"]) for r in batches) == Counter((k, s) for k in range(100) for s in ("pos", "neg"))
    assert all(len(r["answers"]) == 10 for r in batches)
    assert len(read("scores.json")) == 2000
    counts = read("filter.json")["counts"]
    name = "filtered" if counts["accepted"] else "unfiltered"
    assert read(name + ".json")["stats"]["n_train"] == (counts["accepted"] or counts["complete_pairs"])
    u, v = check_vector(name), check_vector("reference")
    print("Cosine between directions", sum(a * b for a, b in zip(u, v)))
    groups = Counter((r["condition"], r["qid"]) for r in read("graded.json"))
    assert len(groups) == 100 and set(groups.values()) == {10}
    assert len(read("agreement.json")["records"]) == 16
    print("Offline checks passed")


if __name__ == "__main__":
    check()
