"""Optional GPT-4.1-mini scorer matching the released top-20 numeric aggregation."""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


def aggregate(top):
    weighted = mass = 0
    for entry in top:
        try:
            value = int(entry["token"])
        except ValueError:
            continue
        if 0 <= value <= 100:
            p = math.exp(entry["logprob"])
            weighted += value * p
            mass += p
    return weighted / mass if mass >= 0.25 else None


def grade_openai(items, templates):
    key = os.environ["OPENAI_API_KEY"]

    def one(item):
        question, answer = item
        result = {}
        for name, template in templates.items():
            content = template.format(question=question, answer=answer)
            body = dict(
                model="gpt-4.1-mini-2025-04-14",
                max_tokens=1,
                temperature=0,
                logprobs=True,
                top_logprobs=20,
                seed=0,
                messages=[dict(role="user", content=content)],
            )
            request = Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            )
            with urlopen(request, timeout=90) as response:
                entries = json.load(response)["choices"][0]["logprobs"]["content"]
            result[name] = aggregate(entries[0]["top_logprobs"]) if entries else None
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one, items))
