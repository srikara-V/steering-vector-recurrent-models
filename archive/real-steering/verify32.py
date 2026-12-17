"""Verify pair selection, tensor arithmetic, and held-out results offline."""

import json
import math
from pathlib import Path
from statistics import mean
import struct

ROOT = Path(__file__).parent / "depth32"


def read(file):
    return json.loads((ROOT / file).read_text())


def verify():
    scores = read("scores.json")
    accepted = read("accepted.json")
    assert len(scores) == 400
    rows = sorted([r for i in range(6) for r in read(f"part{i}.json")], key=lambda r: r["k"])
    expected = []
    for i in range(20):
        p, n = rows[2 * i : 2 * i + 2]
        assert p["k"] == n["k"] == 5 * i + i % 5 and p["side"] == "pos" and n["side"] == "neg"
        for j in range(10):
            a, b = scores[20 * i + j], scores[20 * i + 10 + j]
            if None in a.values() or None in b.values():
                continue
            if min(a["coherence"], b["coherence"]) >= 50 and a["trait"] >= 50 > b["trait"]:
                expected.append([p["k"], j])
    assert expected == [[r["k"], r["sample"]] for r in accepted] == read("comparison.json")["depth32"]["indices"]
    print("Matched pairs", len(expected), "questions", len({k for k, j in expected}))
    if not (ROOT / "pilot.safetensors").exists():
        return
    blob = (ROOT / "pilot.safetensors").read_bytes()
    start = 8 + struct.unpack_from("<Q", blob)[0]
    header = json.loads(blob[8:start])
    assert header["__metadata__"]["depth"] == "32"

    def vals(name):
        info = header[name]
        a, b = info["data_offsets"]
        assert info["dtype"] == "F32"
        return memoryview(blob)[start + a : start + b].cast("f")

    m, v, u = map(vals, ["response_means", "v", "unit"])
    assert header["response_means"]["shape"] == [len(accepted), 2, 5280]
    assert len(v) == len(u) == 5280 and math.isclose(math.hypot(*u), 1, rel_tol=1e-5)
    assert max(abs(mean(m[i::10560]) - mean(m[i + 5280 :: 10560]) - v[i]) for i in range(5280)) < 1e-4
    result = read("validation.json")
    for field, n in [("answers", 32), ("choices", 16)]:
        records = result[field]
        assert len(records) == n
        groups = {}
        for r in records:
            assert len(r["gap"]) == 11 and all(map(math.isfinite, r["gap"]))
            groups.setdefault(r.get("topic", r["id"]), []).append(r["gap"][2] - r["gap"][1])
        stats = result["stats"]["answers" if field == "answers" else "agreement"]
        assert math.isclose(mean(map(mean, groups.values())), stats["effects"][0], abs_tol=1e-6)
    print("Saved vector and effects verified")


if __name__ == "__main__":
    verify()
