"""Rebuild the shuffled sample used for the secondary, author-scored audit."""

from collections import Counter
import json
import random
from summarize_powered import OUT, load

rows = {(x["condition"], x["id"]): x for x in load("first.json")}
conditions = ["base", "step_24_-160", "old"]
rng = random.Random(551)
ids = rng.sample([i for i in range(320) if all(rows[k, i]["sentence"] for k in conditions)], 60)
samples = [(i, k, rows[k, i]["sentence"]) for i in ids for k in conditions]
rng.shuffle(samples)
assert samples == [tuple(x) for x in load("audit_key.json")], "Ratings only apply to the archived generations"
# My readings of the shuffled, condition-hidden texts. Semantic oddity alone is allowed.
fragments = {0, 5, 6, 16, 34, 67, 70, 75, 77, 92, 103, 123, 134, 145, 153, 154, 164, 177}
errors = {3, 15, 19, 31, 74, 76, 81, 104, 110, 132, 140, 178}
audit = []
for j, (i, k, s) in enumerate(samples):
    label = "fragment" if j in fragments else "error" if j in errors else "acceptable"
    audit.append(dict(id=i, condition=k, text=s, label=label, judge_correct=rows[k, i]["correct"]))
for k in conditions:
    print(k, Counter(x["label"] for x in audit if x["condition"] == k))
print(Counter((x["label"], x["judge_correct"]) for x in audit))
(OUT / "audit.json").write_text(json.dumps(audit, indent=2))
